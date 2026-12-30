"""Bounded, cancellation-aware iteration for answer-provider streams.

The providers use different SDKs, but all of them eventually expose an async
stream.  Keeping the timeout and cancellation contract here prevents one
provider from leaving the GUI waiting forever or emitting a delta after the
user has stopped/replaced the answer.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from inspect import isawaitable
from typing import TypeVar

from ..domain import CancellationToken

T = TypeVar("T")

STREAM_CLEANUP_TIMEOUT_SECONDS = 8.0
_PENDING_STREAM_CLEANUP_TASKS: set[asyncio.Task] = set()


class ProviderStreamTimeout(RuntimeError):
    """A provider did not produce its first or next item within the policy window."""


class ProviderStreamCancelled(RuntimeError):
    """The user cancelled while a provider awaited its next stream item."""


class ProviderStreamCleanupError(RuntimeError):
    """The stream closed with one or more errors after its primary outcome.

    Cleanup evidence must remain inspectable without replacing the original
    timeout/provider exception.  ``primary_error`` may be ``None`` when the
    stream itself ended normally but its generator close failed.
    """

    code = "stream_cleanup_error"

    def __init__(
        self,
        primary_error: BaseException | None,
        cleanup_errors: tuple[BaseException, ...],
    ) -> None:
        self.primary_error = primary_error
        self.cleanup_errors = tuple(cleanup_errors)
        names = ",".join(type(error).__name__ for error in self.cleanup_errors)
        primary = type(primary_error).__name__ if primary_error is not None else "none"
        super().__init__(f"primary_error={primary};cleanup_errors={names}")


class ProviderStreamCleanupTimeoutError(RuntimeError):
    """A reader or generator close did not settle within the cleanup bound."""

    code = "stream_cleanup_timeout"


@dataclass(frozen=True, slots=True)
class _StreamCleanupOutcome:
    error: BaseException | None = None
    caller_cancelled: BaseException | None = None
    task_pending: bool = False


def pending_stream_cleanup_count() -> int:
    """Return the number of stream cleanup tasks still owned by this module."""

    return sum(1 for task in tuple(_PENDING_STREAM_CLEANUP_TASKS) if not task.done())


def _track_stream_cleanup_task(task: asyncio.Task) -> None:
    _PENDING_STREAM_CLEANUP_TASKS.add(task)

    def finished(done: asyncio.Task) -> None:
        _PENDING_STREAM_CLEANUP_TASKS.discard(done)
        try:
            done.exception()
        except BaseException:
            # The bounded owner already recorded the cleanup error. Consume
            # the late exception so it cannot become an unobserved task error.
            return

    task.add_done_callback(finished)


class ProviderStreamCompletionPhase:
    """Borrow the original bounded reader's live clock for verified native end.

    This capacity-one marker is not an answer, persistence or release owner.
    Only the native precommit boundary may call mark_verified_complete; an
    adapter's final DTO, quiet stream or diagnostic timeline cannot call it.
    """

    def __init__(self) -> None:
        self._verify: Callable[[], float] | None = None
        self._bound = False
        self._verified_at: float | None = None

    @property
    def verified_at(self) -> float | None:
        """Expose only the timestamp verified against the original reader clock."""
        return self._verified_at

    def _bind(self, verifier: Callable[[], float]) -> None:
        if self._bound:
            raise RuntimeError("stream_completion_clock_already_bound")
        self._bound = True
        self._verify = verifier

    def mark_verified_complete(self) -> None:
        verifier = self._verify
        if verifier is None or self.verified_at is not None:
            raise RuntimeError("stream_completion_clock_not_active")
        # Verification is synchronous and precedes any terminal SQL offer.
        # The verifier closes over the one existing reader clock: it must not
        # copy or extend a deadline using a new start time.
        self._verified_at = verifier()

    def _unbind(self) -> None:
        # A late callback cannot reuse this clock after its reader has closed.
        self._verify = None


async def iter_bounded_provider_stream(
    stream: AsyncIterator[T],
    cancel: CancellationToken,
    *,
    first_item_timeout_seconds: float,
    idle_timeout_seconds: float,
    cancellation_poll_seconds: float = 0.05,
    slow_first_item_seconds: float | None = None,
    on_slow_first_item: Callable[[], Awaitable[None] | None] | None = None,
    qualifying_first_item: Callable[[T], bool] | None = None,
    verified_completion: ProviderStreamCompletionPhase | None = None,
    cleanup_timeout_seconds: float = STREAM_CLEANUP_TIMEOUT_SECONDS,
) -> AsyncGenerator[T, None]:
    """Yield a provider stream while enforcing bounded first/idle waits.

    One reader task owns every ``__anext__`` call and the final ``aclose``.
    HTTPX/AnyIO streams may enter task-affine cancel scopes while reading; a
    different task must not close them. The consumer polls the cooperative
    cancellation token and cancels the reader only when the request ends.
    Nonvisible control items do not restart the first-content clock. An item
    available at its deadline is on time even if the consumer resumes later.
    An asynchronous slow notice is diagnostic. Stream shutdown requests its
    cancellation without waiting for the observer.
    """

    if first_item_timeout_seconds <= 0 or idle_timeout_seconds <= 0:
        raise ValueError("Provider stream timeout must be greater than zero.")
    if cancellation_poll_seconds <= 0:
        raise ValueError("Cancellation polling interval must be greater than zero.")
    if cleanup_timeout_seconds <= 0:
        raise ValueError("Stream cleanup timeout must be greater than zero.")

    iterator = stream.__aiter__()
    loop = asyncio.get_running_loop()
    first_started_at = loop.time()
    first_deadline = first_started_at + first_item_timeout_seconds
    received_item = False
    slow_notice_sent = False
    slow_notice: asyncio.Future[None] | None = None
    demand = asyncio.Event()
    ready = asyncio.Event()
    no_item = object()
    item: T | object = no_item
    reader_done = False
    reader_closing = False
    reader_error: BaseException | None = None
    read_deadline_error: ProviderStreamTimeout | TimeoutError | None = None
    reader_close_error: BaseException | None = None
    reader_ready_at: float | None = None
    stop_requested = False
    # These remain the original consumer clock variables. The marker borrows
    # a synchronous verifier; it owns no second deadline or timer task.
    timeout = first_item_timeout_seconds
    deadline = first_deadline

    def verify_normal_end() -> float:
        observed_at = loop.time()
        if cancel.cancelled:
            raise ProviderStreamCancelled("用户已取消回答。")
        if observed_at > deadline:
            phase = "首段" if not received_item else "后续内容"
            raise ProviderStreamTimeout(f"Provider 在 {timeout:.1f} 秒内未返回{phase}。")
        return observed_at

    if verified_completion is not None:
        verified_completion._bind(verify_normal_end)

    async def read_and_close() -> None:
        nonlocal item, reader_done, reader_closing, reader_error, reader_close_error, reader_ready_at
        nonlocal read_deadline_error
        try:
            while True:
                if stop_requested:
                    break
                await demand.wait()
                demand.clear()
                if stop_requested:
                    break
                try:
                    item = await iterator.__anext__()
                except StopAsyncIteration:
                    break
                # A provider can swallow CancelledError and yield one last
                # terminal. Once the caller has fenced this request, never
                # wait for another demand or delay the replacement answer.
                if stop_requested:
                    break
                # The consumer may resume well after this event under CPU load.
                # Judge content and slow-notice timing at the reader.
                reader_ready_at = loop.time()
                ready.set()
        except asyncio.CancelledError as exc:
            # Only an intentional consumer shutdown can end this reader
            # silently. A source that cancels itself did not supply EOF.
            if not stop_requested:
                reader_error = exc
        except BaseException as exc:
            reader_error = exc
            # Once the original read has reported its timeout, a later
            # cancellation can stop publication while the same reader closes.
            if (isinstance(exc, (ProviderStreamTimeout, TimeoutError))
                    and not stop_requested and not cancel.cancelled):
                read_deadline_error = exc
        finally:
            # EOF or a read failure can enter this close before the consumer
            # sees STOP. Only pending reads can be interrupted by that STOP.
            reader_closing = True
            closer = getattr(iterator, "aclose", None)
            if closer is not None:
                try:
                    async with asyncio.timeout(cleanup_timeout_seconds):
                        await closer()
                except TimeoutError as exc:
                    reader_close_error = ProviderStreamCleanupTimeoutError(
                        "stream resource cleanup exceeded its bounded deadline"
                    )
                    reader_close_error.__cause__ = exc
                except BaseException as exc:
                    reader_close_error = exc
            reader_done = True
            ready.set()

    def observe_slow_notice_result(notice: asyncio.Future[None]) -> None:
        if not notice.cancelled():
            notice.exception()

    def maybe_notify_slow_first(observed_at: float) -> None:
        nonlocal slow_notice_sent, slow_notice
        if verified_completion is not None and verified_completion.verified_at is not None:
            # Local ACK/close latency must not manufacture a slow-first notice.
            observed_at = verified_completion.verified_at
        if (
            received_item
            or slow_notice_sent
            or slow_first_item_seconds is None
            or observed_at - first_started_at < max(0.0, float(slow_first_item_seconds))
        ):
            return
        slow_notice_sent = True
        if on_slow_first_item is not None:
            notice = on_slow_first_item()
            if isawaitable(notice):
                # The observer has no ownership of the provider deadline or
                # its reader. Give it one cancellable task within this stream.
                slow_notice = asyncio.ensure_future(notice)
                slow_notice.add_done_callback(observe_slow_notice_result)

    reader = asyncio.create_task(read_and_close())
    primary_error: BaseException | None = None
    try:
        while True:
            if cancel.cancelled:
                raise read_deadline_error or ProviderStreamCancelled("用户已取消回答。")
            timeout = first_item_timeout_seconds if not received_item else idle_timeout_seconds
            item = no_item
            reader_ready_at = None
            ready.clear()
            demand.set()
            deadline = first_deadline if not received_item else loop.time() + timeout
            while not ready.is_set():
                if cancel.cancelled:
                    raise read_deadline_error or ProviderStreamCancelled("用户已取消回答。")
                content_ended = (
                    verified_completion is not None
                    and verified_completion.verified_at is not None
                )
                # Protocol/content validation has synchronously crossed the
                # original deadline. ACK and source close retain their owner
                # total/cleanup bounds and the original cancellation polling.
                remaining = cancellation_poll_seconds if content_ended else deadline - loop.time()
                if remaining <= 0:
                    phase = "首段" if not received_item else "后续内容"
                    raise read_deadline_error or ProviderStreamTimeout(f"Provider 在 {timeout:.1f} 秒内未返回{phase}。")
                maybe_notify_slow_first(loop.time())
                try:
                    await asyncio.wait_for(
                        ready.wait(), timeout=min(cancellation_poll_seconds, remaining)
                    )
                except TimeoutError:
                    pass

            if not cancel.cancelled and reader_ready_at is not None:
                maybe_notify_slow_first(reader_ready_at)
            if cancel.cancelled:
                raise read_deadline_error or ProviderStreamCancelled("用户已取消回答。")
            if reader_error is not None:
                raise reader_error
            if reader_done and item is no_item:
                return
            if item is no_item:
                raise RuntimeError("Provider reader signalled without an item or terminal state")
            # Verified protocol completion is timed before its local ACK.
            # Otherwise the original reader must have produced the item on time.
            verified_at = verified_completion.verified_at if verified_completion is not None else None
            available_at = verified_at if verified_at is not None else reader_ready_at
            if available_at is not None and available_at > deadline:
                phase = "首段" if not received_item else "后续内容"
                raise ProviderStreamTimeout(f"Provider 在 {timeout:.1f} 秒内未返回{phase}。")
            if not received_item:
                received_item = (
                    qualifying_first_item(item)
                    if qualifying_first_item is not None else True
                )
            yield item
    except BaseException as exc:
        primary_error = exc
        if isinstance(exc, asyncio.CancelledError) and read_deadline_error is not None:
            primary_error = read_deadline_error
            raise primary_error
        raise
    finally:
        cleanup_errors: list[BaseException] = []
        stop_requested = True
        if slow_notice is not None and not slow_notice.done():
            slow_notice.cancel()
        if verified_completion is not None:
            verified_completion._unbind()
        if not reader.done() and not reader_closing:
            reader.cancel()
        close_outcome = await _await_stream_cleanup(
            reader, timeout_seconds=cleanup_timeout_seconds
        )
        if close_outcome.error is not None:
            cleanup_errors.append(close_outcome.error)
        if reader_close_error is not None:
            cleanup_errors.append(reader_close_error)
        if primary_error is None and close_outcome.caller_cancelled is not None:
            primary_error = close_outcome.caller_cancelled
        if cleanup_errors:
            # Preserve cancellation and the established ProviderStreamCancelled
            # routing semantics.  Attach the cleanup evidence directly so the
            # outer controller still sees the original cancellation class.
            if isinstance(primary_error, (asyncio.CancelledError, ProviderStreamCancelled)):
                primary_error.cleanup_errors = tuple(cleanup_errors)
                primary_error.add_note(
                    "stream_cleanup_errors="
                    + ",".join(type(error).__name__ for error in cleanup_errors)
                )
            else:
                raise ProviderStreamCleanupError(
                    primary_error,
                    tuple(cleanup_errors),
                ) from (primary_error or cleanup_errors[0])


async def _await_stream_cleanup(
    awaitable: object,
    *,
    timeout_seconds: float,
) -> _StreamCleanupOutcome:
    """Run one shielded cleanup owner with a monotonic bounded deadline."""

    try:
        task = asyncio.ensure_future(awaitable)  # type: ignore[arg-type]
    except (TypeError, RuntimeError) as exc:
        return _StreamCleanupOutcome(error=exc)
    _track_stream_cleanup_task(task)
    try:
        timeout = float(timeout_seconds)
    except (TypeError, ValueError):
        timeout = 0.0
    if timeout <= 0:
        if not task.done():
            task.cancel()
        return _StreamCleanupOutcome(
            error=ProviderStreamCleanupTimeoutError("stream cleanup timeout is invalid"),
            task_pending=not task.done(),
        )

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    caller_cancelled: BaseException | None = None
    current = asyncio.current_task()
    while not task.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            if not task.done():
                task.cancel()
            return _StreamCleanupOutcome(
                error=ProviderStreamCleanupTimeoutError(
                    "stream resource cleanup exceeded its bounded deadline"
                ),
                caller_cancelled=caller_cancelled,
                task_pending=not task.done(),
            )
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
        except asyncio.CancelledError as exc:
            if task.done():
                continue
            caller_cancelled = caller_cancelled or exc
            if current is not None:
                uncancel = getattr(current, "uncancel", None)
                if callable(uncancel):
                    while current.cancelling():
                        uncancel()
        except TimeoutError:
            if not task.done():
                task.cancel()
            return _StreamCleanupOutcome(
                error=ProviderStreamCleanupTimeoutError(
                    "stream resource cleanup exceeded its bounded deadline"
                ),
                caller_cancelled=caller_cancelled,
                task_pending=not task.done(),
            )
        except BaseException as exc:
            if task.done():
                continue
            return _StreamCleanupOutcome(error=exc, caller_cancelled=caller_cancelled)
    try:
        task.result()
    except StopAsyncIteration:
        return _StreamCleanupOutcome(caller_cancelled=caller_cancelled)
    except asyncio.CancelledError:
        return _StreamCleanupOutcome(caller_cancelled=caller_cancelled)
    except BaseException as exc:
        return _StreamCleanupOutcome(error=exc, caller_cancelled=caller_cancelled)
    return _StreamCleanupOutcome(caller_cancelled=caller_cancelled)


async def _cancel_pending(
    task: asyncio.Future[object],
    *,
    timeout_seconds: float = STREAM_CLEANUP_TIMEOUT_SECONDS,
) -> _StreamCleanupOutcome:
    if not task.done():
        task.cancel()
    return await _await_stream_cleanup(task, timeout_seconds=timeout_seconds)
