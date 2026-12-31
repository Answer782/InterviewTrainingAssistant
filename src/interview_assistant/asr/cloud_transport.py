"""Single-owner asynchronous cloud speech task with explicit remote terminal."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

from .cloud_protocol import CloudAsrConfig, CloudAsrError, CloudEventDecoder, CloudSentence

_CLOSE_TIMEOUT_SECONDS = 6
# An established task has already joined its original opening. Its close can
# still observe socket.close(), socket.wait_closed() and the original receiver.
ESTABLISHED_ASR_CLOSE_BUDGET_SECONDS = 3 * _CLOSE_TIMEOUT_SECONDS
_START_CONFIRM_TIMEOUT_SECONDS = 10
_SEND_TIMEOUT_SECONDS = 5


class _ExactEndpointConnect(websocket_connect):
    def process_redirect(self, error: Exception) -> Exception:
        # Proxy routing is allowed. An HTTP redirect must not authorize a
        # different resource to receive project context or spoken audio.
        return error


class CloudAsrTask:
    """No automatic audio replay; reconnect decisions belong to the capture owner."""

    def __init__(self, config: CloudAsrConfig, key: str,
                 on_sentence: Callable[[CloudSentence], Awaitable[None]], *, connector=None,
                 pcm_is_current: Callable[[], bool] | None = None,
                 stop_requested: Callable[[], bool] = lambda: False,
                 require_open: Callable[[], None] | None = None,
                 on_failure: Callable[[CloudAsrError], None] | None = None):
        self.config = config
        self._key = key
        self._connector = connector
        self._on_sentence = on_sentence
        self._pcm_is_current = pcm_is_current
        self._stop_requested = stop_requested
        self._require_open = require_open
        self._on_failure = on_failure
        self._open_failure: CloudAsrError | None = None
        self.task_id = uuid4().hex
        self.decoder = CloudEventDecoder(self.task_id)
        self._socket = None
        self._opening_task: asyncio.Task | None = None
        self._socket_close_attempted = False
        self._socket_close_confirmed = False
        # All callers must share one close pair for one socket.  The boolean
        # above prevents a second attempt after the first one has started, but
        # it is not enough for concurrent owners because the first pair may
        # still be awaiting wait_closed().
        self._socket_close_lock = asyncio.Lock()
        self._socket_close_task: asyncio.Task | None = None
        self._receiver: asyncio.Task | None = None
        self._started = asyncio.Event()
        self._start_confirm_deadline: float | None = None
        self._finished = asyncio.Event()
        self._failure: CloudAsrError | None = None
        self._send_lock = asyncio.Lock()
        self._finishing = False
        self._closed = False
        self._close_task: asyncio.Task | None = None
        self._close_operations: list[asyncio.Task] = []
        self.close_confirmed = False
        self.last_network_stability = None
        self.opened_ns: int | None = None
        self.first_sent_ns: int | None = None
        self.sent_samples = 0
        self.on_usage = None
        self.on_observation = None

    def _observe_task(self, phase):
        try:
            if self.on_observation is not None:
                self.on_observation(phase)
        except Exception:
            pass  # Optional observation cannot affect an original resource owner.

    async def open(self) -> None:
        if self._socket is not None or self._opening_task is not None or self._closed:
            raise CloudAsrError("ASR-TASK-ALREADY-OPENED")
        if not self._key:
            raise CloudAsrError("ASR-CREDENTIAL-MISSING")
        if self._connector is None:
            self._connector = _ExactEndpointConnect
        self._observe_task("open_requested")
        try:
            self._opening_task = asyncio.create_task(self._open_owned(), name="cloud-asr-open")
            self._opening_task.add_done_callback(self._observe_close_operation)
            await asyncio.shield(self._opening_task)
            self._key = ""
            if self._closed:
                raise CloudAsrError("ASR-START-NOT-CONFIRMED")
        except asyncio.CancelledError as error:
            if self._opening_task is not None and not self._opening_task.done():
                self._opening_task.cancel()
            try:
                await self.close()
            except Exception as close_error:
                error.add_note("ASR open rollback: " + type(close_error).__name__)
            raise
        except CloudAsrError as original_error:
            try:
                await self.close()
            except BaseException as close_error:  # noqa: BLE001 - preserve the original open failure
                # When startup timed out and the same socket could not be
                # confirmed closed, resource retirement is the actionable
                # failure. Keep the startup timeout as its causal context so
                # diagnostics retain both facts without claiming a clean
                # rollback.
                if (isinstance(close_error, CloudAsrError)
                        and close_error.code == "ASR-CLOSE-UNCONFIRMED"
                        and original_error.code == "ASR-START-NOT-CONFIRMED"):
                    raise close_error from original_error
                # The transport failure is the causal result.  Cleanup is a
                # separate receipt and must not replace it with a timeout or
                # cancellation exception.
                original_error.add_note("ASR open cleanup: " + type(close_error).__name__)
            raise

    def _record_open_failure(self, error: CloudAsrError) -> None:
        if self._open_failure is not None or self._closed or self._stop_requested():
            return
        # Preserve the original result before awaiting rollback.
        self._open_failure = error
        self._notify_failure(error)

    def _notify_failure(self, error: CloudAsrError) -> None:
        if self._on_failure is not None and not self._closed and not self._stop_requested():
            try:
                self._on_failure(error)
            except Exception:
                pass  # Observation cannot interrupt original transport cleanup.

    async def _open_owned(self) -> None:
        try:
            await self._open_connection()
        except Exception as error:
            if self._stop_requested() and self._open_failure is None:
                raise asyncio.CancelledError from None
            if isinstance(error, CloudAsrError):
                self._record_open_failure(error)
                raise
            failure = self._classify_connect_error(error)
            self._record_open_failure(failure)
            raise failure from None

    @staticmethod
    def _classify_connect_error(error: Exception) -> CloudAsrError:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status in (401, 403):
            return CloudAsrError("ASR-AUTHORIZATION")
        if status in (400, 404, 405, 422):
            return CloudAsrError("ASR-PARAMETER")
        if status == 429:
            return CloudAsrError("ASR-RATE-LIMIT", retryable=True)
        if isinstance(status, int) and 300 <= status < 500 and status != 408:
            return CloudAsrError("ASR-REQUEST-REJECTED")
        return CloudAsrError("ASR-CONNECT", retryable=True)

    async def _open_connection(self) -> None:
        if self._stop_requested():
            raise asyncio.CancelledError
        if self._closed:
            return
        if self._require_open is not None:
            self._require_open()
        # Keep system routing for networks that return a proxy-managed DNS address.
        self._socket = await self._connector(
            self.config.endpoint,
            additional_headers={"Authorization": f"Bearer {self._key}"},
            open_timeout=10, close_timeout=5, max_size=524288,
            max_queue=8, ping_interval=20, ping_timeout=20, proxy=True,
        )
        # The original opening operation owns a socket returned after its
        # close observer timed out too. It must never send or lose that socket.
        if self._closed:
            await self._close_socket(self._socket)
            return
        if self._stop_requested():
            raise asyncio.CancelledError
        if self._require_open is not None:
            # A probe may lose its original capture while the connector awaits a socket.
            self._require_open()
        self._key = ""
        self.opened_ns = time.monotonic_ns()
        # The initial run-task must share the send lane with close.  This
        # prevents a close request from racing between the final closed check
        # and the first write, while still letting close interrupt a connector
        # that has not reached this point yet.
        async with self._send_lock:
            if self._closed or self._stop_requested():
                return
            await self._send_socket(json.dumps(self.config.run_task(self.task_id)))
        if self._closed:
            return
        self._start_confirm_deadline = asyncio.get_running_loop().time() + _START_CONFIRM_TIMEOUT_SECONDS
        self._receiver = asyncio.create_task(self._receive(), name="cloud-asr-receive")
        try:
            async with asyncio.timeout_at(self._start_confirm_deadline):
                await self._started.wait()
        except TimeoutError:
            self._check_failure()
            # The handshake and run-task send already succeeded. A missing
            # acknowledgement cannot count as a failed connection attempt.
            raise CloudAsrError("ASR-START-NOT-CONFIRMED") from None
        self._check_failure()
        if self._closed or not self.decoder.task_started:
            raise CloudAsrError("ASR-START-NOT-CONFIRMED")

    def _check_failure(self) -> None:
        if self._failure:
            raise self._failure

    def _connection_lost(self, direction: str, error: ConnectionClosed | None = None) -> CloudAsrError:
        failure = CloudAsrError("ASR-CONNECTION-LOST", retryable=True)
        details = {"direction": direction}
        if self.opened_ns is not None:
            details["connection_age_ms"] = (time.monotonic_ns() - self.opened_ns) // 1_000_000
        if error is None:
            if (code := getattr(self._socket, "close_code", None)) is not None:
                details["received_close_code"] = int(code)
        else:
            if error.rcvd is not None:
                details["received_close_code"] = int(error.rcvd.code)
            if error.sent is not None:
                details["sent_close_code"] = int(error.sent.code)
        failure.asr_disconnect = details
        return failure

    async def _send_socket(self, data: str | bytes) -> None:
        # Remain in the original task: there is no gap for another task to
        # revoke admission before the initial call into the socket.
        try:
            async with asyncio.timeout(_SEND_TIMEOUT_SECONDS):
                await self._socket.send(data)
        except Exception as error:
            if self._stop_requested():
                raise asyncio.CancelledError from None
            if isinstance(error, ConnectionClosed):
                raise self._connection_lost("send", error) from None
            raise CloudAsrError("ASR-SEND", retryable=True) from None

    def check_ready_to_send(self) -> None:
        self._check_failure()
        if (self._socket is None or self._finishing or self._closed
                or not self.decoder.task_started or self.decoder.task_finished):
            raise CloudAsrError("ASR-TASK-NOT-SENDING")

    async def send_pcm(
        self, pcm16: bytes, *, on_admitted: Callable[[], bool | None] | None = None,
    ) -> None:
        if not pcm16 or len(pcm16) % 2 or len(pcm16) > 16384:
            raise ValueError("ASR PCM frame must be even-sized and <=16KiB")
        async with self._send_lock:
            if self._stop_requested() or (self._pcm_is_current is not None and not self._pcm_is_current()):
                return
            self.check_ready_to_send()
            # Check the original frame once the send lock is held. A capture
            # refusal is a local decision and keeps its own error classification.
            if on_admitted is not None and on_admitted() is False:
                return
            if self.first_sent_ns is None:
                self.first_sent_ns = time.monotonic_ns()
            try:
                await self._send_socket(pcm16)
            except CloudAsrError:
                # The receiver can confirm a terminal failure while this
                # write yields. Its first cause owns the lane's retry decision.
                self._check_failure()
                raise
            self.sent_samples += len(pcm16) // 2
            self._check_failure()

    async def confirm_network_stability(self, *, current: Callable[[], bool] | None = None):
        """Two real remote pongs on one original socket; no ASR/source ACK."""
        if current is None:
            current = getattr(self, "_recheck_current", None)
        async with self._send_lock:
            socket, receiver = self._socket, self._receiver
            stamps = []
            for index in range(2):
                self._check_failure()
                if (socket is None or self._socket is not socket or self._receiver is not receiver
                        or receiver is None or receiver.done() or self._closed or self._finishing
                        or not self.decoder.task_started or self.decoder.task_finished):
                    raise CloudAsrError("ASR-NETWORK-PROBE-STALE")
                if current is None or current() is not True:
                    raise CloudAsrError("ASR-NETWORK-PROBE-STALE")
                try:
                    pong = await asyncio.wait_for(socket.ping(), timeout=2)
                    await asyncio.wait_for(pong, timeout=2)
                except (TimeoutError, OSError, ConnectionClosed):
                    raise CloudAsrError("ASR-NETWORK-UNSTABLE") from None
                self._check_failure()
                stamps.append(time.monotonic_ns())
                if index == 0:
                    next_ping_ns = stamps[0] + 2_000_000_000
                    # The event loop may wake slightly before a timer target.
                    while (remaining_ns := next_ping_ns - time.monotonic_ns()) > 0:
                        await asyncio.sleep(remaining_ns / 1_000_000_000)
            if (self._socket is not socket or self._receiver is not receiver or receiver.done()
                    or self._closed or current() is not True
                    or not 2_000_000_000 <= stamps[1] - stamps[0] <= 7_000_000_000):
                raise CloudAsrError("ASR-NETWORK-PROBE-STALE")
            self.last_network_stability = (self.task_id, socket, receiver, tuple(stamps))
            return self.last_network_stability

    async def finish(self, *, timeout: float = 20) -> None:
        async with self._send_lock:
            if self._stop_requested():
                return
            self._check_failure()
            if self._socket is None or self._closed:
                raise CloudAsrError("ASR-TASK-NOT-SENDING")
            if not self._finishing:
                self._finishing = True
                try:
                    await self._send_socket(json.dumps({
                        "header": {"action": "finish-task", "task_id": self.task_id,
                                   "streaming": "duplex"}, "payload": {"input": {}},
                    }))
                except CloudAsrError as error:
                    # Either observer may see the same loss first. Publish the
                    # first confirmed error and keep it through original close.
                    if self._failure is None:
                        self._failure = error
                        self._notify_failure(error)
                    raise self._failure from None
        try:
            await asyncio.wait_for(self._finished.wait(), timeout)
        except TimeoutError:
            if self._stop_requested():
                raise asyncio.CancelledError from None
            self._check_failure()
            error = CloudAsrError("ASR-FINISH-TIMEOUT", retryable=True)
            self._failure = error
            self._notify_failure(error)
            raise error from None
        self._check_failure()
        if not self.decoder.task_finished:
            raise CloudAsrError("ASR-TERMINAL-MISSING")

    async def _receive(self) -> None:
        loop = asyncio.get_running_loop()
        failure = None
        try:
            async for raw in self._socket:
                received_ns = time.monotonic_ns()
                if self._closed:
                    return
                # A ready iterator can run before the timeout callback in
                # the first turn after an event-loop stall.
                deadline = self._start_confirm_deadline
                if not self.decoder.task_started and deadline is not None and loop.time() >= deadline:
                    raise CloudAsrError("ASR-START-NOT-CONFIRMED")
                if not isinstance(raw, str):
                    raise CloudAsrError("ASR-EVENT-NOT-JSON")
                try:
                    event = json.loads(raw)
                except (ValueError, RecursionError):
                    raise CloudAsrError("ASR-EVENT-NOT-JSON") from None
                if not isinstance(event, dict):
                    raise CloudAsrError("ASR-EVENT-SHAPE")
                try:
                    sentence = self.decoder.accept(event, received_ns)
                finally:
                    if self.decoder.usage.observed and self.on_usage is not None:
                        # Preserve charged usage even if this result's local
                        # shape check fails; maxima prevent repeated counting.
                        self.on_usage(self.task_id, self.decoder.usage)
                if self._closed:
                    return
                if self.decoder.task_started:
                    self._observe_task("started")
                    self._started.set()
                if sentence is not None:
                    await self._on_sentence(sentence)
                if self._closed:
                    return
                if self.decoder.task_finished:
                    self._observe_task("remote_terminal")
                    # Only the client's original finish intent permits a
                    # successful terminal. Otherwise the sender must recover;
                    # a quiet receiver exit would leave PCM with no observer.
                    if not self._finishing:
                        raise CloudAsrError("ASR-REMOTE-TASK-FINISHED", retryable=True)
                    self._finished.set()
                    return
            if not self._closed and not self.decoder.task_finished:
                raise self._connection_lost("receive")
        except asyncio.CancelledError:
            raise
        except ConnectionClosed as error:
            # Abnormal WebSocket closes raise instead of ending the iterator.
            failure = self._connection_lost("receive", error)
        except Exception as error:
            failure = error if isinstance(error, CloudAsrError) else CloudAsrError(
                "ASR-RECEIVE", retryable=True)
        finally:
            if failure is not None and self._failure is None:
                self._failure = failure
                if not self.decoder.task_started:
                    self._record_open_failure(failure)
                else:
                    # Publish the receiver's error before a pending PCM write
                    # can unwind and race STOP at the original lane owner.
                    self._notify_failure(failure)
            self._started.set()
            self._finished.set()

    async def close(self) -> None:
        self._key = ""
        if self._close_task is None:
            # A cancellation-resistant connector can hand us its socket on the
            # next loop turn, before the close owner starts. Revoke the remote
            # run-task synchronously. The original owner still joins the
            # opening and checks the single socket release receipt.
            self._closed = True
            self._close_task = asyncio.create_task(self._close_owned(), name="cloud-asr-close")
        owner = self._close_task
        # One actual close owns its receipt. A cancelled waiter or later call
        # cannot hide the original failure by calling the socket a second time.
        try:
            await asyncio.shield(owner)
        except BaseException:
            # A timed-out owner deliberately keeps its underlying socket close
            # operations alive. Never clear the owner while those operations
            # are running. Once every old operation has finished, clear it so
            # the *next* explicit close call can retry the same socket. Keeping
            # the retry on a later call preserves the existing close receipt
            # contract and prevents a failed call from issuing two close pairs.
            if (owner is not None and owner.done()
                    and not self.close_confirmed and self._close_task is owner
                    and not any(not operation.done() for operation in self._close_operations)):
                self._close_task = None
                if not self._socket_close_confirmed:
                    self._socket_close_attempted = False
                    self._socket_close_task = None
            raise

    async def _close_owned(self) -> None:
        self._observe_task("close_requested")
        self._on_failure = None
        # Wake a startup observer even if its receiver was cancelled before
        # first execution. The decoder/closed checks still reject startup.
        self._started.set()
        # A send or startup wait may need this socket/receiver retired to
        # finish. Wake those operations before observing the original opening.
        if self._receiver is not None and not self._receiver.done():
            self._receiver.cancel()
        if self._socket is not None and not self._socket_close_attempted:
            async with self._send_lock:
                if self._socket is not None and not self._socket_close_attempted:
                    await self._close_socket(self._socket)
        opening_confirmed = True
        if self._opening_task is not None:
            done, _pending = await asyncio.wait(
                {self._opening_task}, timeout=_CLOSE_TIMEOUT_SECONDS)
            opening_confirmed = self._opening_task in done
            if opening_confirmed:
                # A failed/cancelled connection has no socket; retrieving its
                # result preserves the original open failure without leakage.
                await asyncio.gather(self._opening_task, return_exceptions=True)
        socket, receiver = self._socket, self._receiver
        # A receive cancellation can race inside the iterator. Its original
        # socket must still be closed before joining that same receiver.
        socket_confirmed = True
        if socket is not None:
            if not self._socket_close_attempted:
                async with self._send_lock:
                    if not self._socket_close_attempted:
                        await self._close_socket(socket)
            elif self._socket_close_task is not None:
                # A concurrent close owner may have started the pair and set
                # the attempted flag before its wait_closed() completed.
                # Join that single owner before reading the confirmation bit.
                await asyncio.shield(self._socket_close_task)
            socket_confirmed = self._socket_close_confirmed
        receiver_confirmed = True
        if receiver is not None:
            done, _pending = await asyncio.wait({receiver}, timeout=_CLOSE_TIMEOUT_SECONDS)
            receiver_confirmed = receiver in done
            if receiver_confirmed:
                await asyncio.gather(receiver, return_exceptions=True)
        self.close_confirmed = opening_confirmed and socket_confirmed and receiver_confirmed
        self._observe_task("close_confirmed" if self.close_confirmed else "close_unconfirmed")
        if not self.close_confirmed:
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED") from None

    async def _close_socket(self, socket) -> None:
        async with self._socket_close_lock:
            task = self._socket_close_task
            if task is None:
                self._socket_close_attempted = True
                task = asyncio.create_task(
                    self._close_socket_owned(socket), name="cloud-asr-socket-close-owned"
                )
                self._socket_close_task = task
        # Shielding keeps the one socket owner alive when a close waiter is
        # cancelled.  A later waiter joins this same task instead of issuing
        # a second close()/wait_closed() pair.
        await asyncio.shield(task)

    async def _close_socket_owned(self, socket) -> None:
        closed = await self._close_operation(socket.close)
        waited = await self._close_operation(socket.wait_closed)
        self._socket_close_confirmed = closed and waited

    async def _close_operation(self, operation) -> bool:
        self._close_operations[:] = [item for item in self._close_operations if not item.done()]
        try:
            pending = asyncio.create_task(operation(), name="cloud-asr-socket-close")
        except Exception:
            return False
        # Keep timed-out original operations reachable. asyncio.wait does not
        # cancel them or wait indefinitely for cancellation acknowledgement.
        self._close_operations.append(pending)
        pending.add_done_callback(self._observe_close_operation)
        done, _pending = await asyncio.wait({pending}, timeout=_CLOSE_TIMEOUT_SECONDS)
        self._close_operations[:] = [item for item in self._close_operations if not item.done()]
        if pending not in done or pending.cancelled():
            return False
        return pending.exception() is None

    @staticmethod
    def _observe_close_operation(operation: asyncio.Task) -> None:
        if not operation.cancelled():
            operation.exception()
