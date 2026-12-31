"""Cancellable native-async DeepSeek HTTP transport.

The application deliberately keeps the DeepSeek credential at the transport
boundary.  It is read only when a user-approved request is sent, never copied
to settings, logs, audit rows, prompts, or exception messages.  The transport
uses one explicitly selected origin per bounded ``httpx`` connection pool.
Cancelling the consuming task
closes the active response stream instead of leaving a blocking worker thread
reading in the background.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import re
import threading
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from hashlib import sha256
from time import monotonic
from weakref import WeakKeyDictionary

import httpx

from ..domain import ResponseByteLimit
from ..native_http_budget import flush_response_usage, observe_response_usage
from ..security import DeepSeekKeyStoreError
from .native_compatible_routes import native_chat_route
from .openai_ultrafast_route import openai_ultrafast_route
from .request_usage import UsageTotals, probe_totals
from .service_profile import normalize_answer_endpoint


def native_answer_route(base_url: str, path: str, payload: dict[str, object]):
    return native_chat_route(base_url, path, payload) or openai_ultrafast_route(base_url, path, payload)

DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"
DEEPSEEK_API_BASE_URL = "https://api.deepseek.com"
MAX_SSE_LINE_BYTES = 64 * 1024
MAX_SSE_EVENT_BYTES = 256 * 1024
MAX_SSE_RESPONSE_BYTES = 1024 * 1024
# Official web-assisted screenshots stream per-step reasoning and tool results
# in addition to the answer. Keep the broader raw allowance on that route only.
SCREENSHOT_WEB_MAX_SSE_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_REQUEST_LIFETIME_SECONDS = 180.0
CONNECT_TIMEOUT_SECONDS = 15.0
# These native-read limits are the inner guard beneath the controller's
# provider-stream timeout.  The user-facing contract aims for a first useful
# character at about three seconds and treats ten seconds as the hard
# first-content boundary.  Keeping the native guard equal to that boundary
# prevents a direct transport caller from waiting indefinitely on a dead
# stream while retaining the separate ten-second post-content idle limit.
FIRST_CONTENT_TIMEOUT_SECONDS = 10.0
IDLE_TIMEOUT_SECONDS = 10.0
# One interactive answer normally owns one wire request.  A new ASR revision
# can briefly overlap a cancelled predecessor, and startup/recovery may need
# one additional request.  Four sockets provide that bounded headroom without
# turning a transport fault into an unbounded fan-out or hiding a lease leak.
MAX_CONNECTIONS = 4
MAX_KEEPALIVE_CONNECTIONS = 1
# The FIFO is a retained admission boundary, not a hidden unbounded task
# queue.  This covers every client entry point (foreground answer, summary,
# startup probe and optional web research) before it can allocate another
# owner/task.  A full queue returns a retryable receipt so the caller's
# durable logical-question state can enter recovery/intervention; it never
# silently creates a ninth waiting transport owner.
MAX_ADMISSION_WAITERS = 8
# A native response/generator close must never make a caller wait forever.
# The lease is released after this bounded attempt, but the owner is marked
# uncertain and blocks pool recovery until explicit close evidence arrives.
CLEANUP_TIMEOUT_SECONDS = 8.0
# HTTPX wraps the native socket in several async generators.  On early close,
# give those layers one short read in their original task so a bounded timeout
# can unwind them before GC sees a suspended inner generator.
NATIVE_EARLY_CLOSE_DRAIN_SECONDS = 0.1
# Keep enough bounded history to audit an answer owner after summary/probe
# traffic has completed, without retaining prompts, responses, or credentials.
LEASE_RELEASE_RECEIPT_HISTORY_LIMIT = 256

# These states mean that a request is temporarily unable to acquire a safe
# transport slot.  They must remain in the FIFO admission queue instead of
# being surfaced as a dropped interview question.  Permanent lifecycle
# boundaries (for example ``client_closing``) are deliberately not included:
# shutdown owns those waiters and rejects them explicitly.
_TEMPORARY_ADMISSION_CODES = frozenset({
    "lease_limit",
    "transport_recycling",
    "retired_pool_limit",
    "lease_release_unconfirmed",
})


class DeepSeekCleanupTimeoutError(RuntimeError):
    """A response/generator close did not complete within its safety bound."""

    code = "resource_close_timeout"


@dataclass(frozen=True, slots=True)
class LeaseReleaseReceipt:
    """Proof that one response/generator lease was released."""

    owner_id: str
    pool_generation: int
    response_closed: bool
    generator_closed: bool
    lease_released: bool
    active_leases_after: int
    close_error: str = ""
    already_released: bool = False


@dataclass(frozen=True, slots=True)
class TransportRecoveryReceipt:
    """Proof of one serialized transport recycle attempt."""

    old_generation: int
    new_generation: int
    active_leases_before: int
    active_leases_after: int
    old_pool_closed: bool
    new_pool_created: bool
    recovery_confirmed: bool
    elapsed_ms: int
    error_code: str = ""
    error_message_redacted: str = ""
    # A recovery may be retried against the same old generation after a
    # transient close/drain failure.  This is diagnostic only; it never
    # licenses creation of a second successor pool.
    recovery_attempt: int = 1


@dataclass(frozen=True, slots=True)
class RequestAdmissionReceipt:
    """Proof that one request was admitted to (or rejected by) the pool.

    Admission is intentionally separate from lease release.  A request can
    wait behind four healthy owners without being a failed/dropped question;
    the receipt records that wait and the eventual generation without storing
    a prompt, response body or credential.
    """

    owner_id: str
    purpose: str
    pool_generation: int
    admitted: bool
    queued: bool
    wait_ms: int
    error_code: str = ""


class _CompatibilityClient:
    """No-network client identity used when both transport seams are injected.

    Tests and offline callers still exercise the exact lease/admission state
    machine.  A small explicit identity is safer than silently bypassing the
    registry or opening a real HTTPX socket merely because a callback was
    injected.
    """

    def __init__(self) -> None:
        self.is_closed = False

    async def aclose(self) -> None:
        self.is_closed = True


@dataclass(slots=True)
class _AdmissionWaiter:
    owner_id: str
    purpose: str
    enqueued_at: float
    future: asyncio.Future
    receipt: RequestAdmissionReceipt
    cancelled: bool = False


_MAX_TRANSPORT_OWNER_LENGTH = 512
_MAX_OWNER_PART_LENGTH = 160
_OWNER_TOKEN = re.compile(r"[A-Za-z0-9_.:-]+")
_OWNER_NUMERIC_FIELDS = frozenset({"revision", "attempt", "merge_generation"})


@dataclass(frozen=True, slots=True)
class RequestOwnerIdentity:
    """Credential-free identity carried by every transport lease.

    The request owner is intentionally explicit instead of using a method name
    such as ``stream_events``.  That makes a pool-timeout trace attributable to
    one session/answer/revision/attempt while keeping prompts, headers and
    answer text out of the transport registry.
    """

    session_id: str
    answer_id: str
    revision: int
    attempt: int
    purpose: str
    request_id: str
    bundle_id: str = ""
    merge_generation: int = 0

    @property
    def owner_id(self) -> str:
        values = (
            ("session", self.session_id),
            ("answer", self.answer_id),
            ("revision", str(int(self.revision))),
            ("attempt", str(int(self.attempt))),
            ("purpose", self.purpose),
            ("request", self.request_id),
        )
        values = (
            *values,
            *((
                ("bundle", self.bundle_id),
                ("merge_generation", str(int(self.merge_generation))),
            ) if self.bundle_id else ()),
        )
        owner = ";".join(
            f"{key}={value if key in _OWNER_NUMERIC_FIELDS else _safe_owner_part(value)}"
            for key, value in values
        )
        if len(owner) <= _MAX_TRANSPORT_OWNER_LENGTH and all(
            len(value) <= _MAX_OWNER_PART_LENGTH for key, value in values if key in _OWNER_NUMERIC_FIELDS
        ):
            return owner
        # Part-wise bounds do not bound the whole label. Bind the complete
        # tuple before native admission can discard a distinguishing suffix.
        identity = json.dumps(values, separators=(",", ":"), ensure_ascii=True)
        return "owner-sha256:" + sha256(identity.encode("ascii")).hexdigest()


def build_transport_owner_id(
    *,
    session_id: object = "",
    answer_id: object = "",
    revision: int = 0,
    attempt: int = 0,
    purpose: str = "request",
    request_id: object = "",
    bundle_id: object = "",
    merge_generation: int = 0,
) -> str:
    """Build one bounded, non-secret owner identity for transport diagnostics."""

    return RequestOwnerIdentity(
        session_id=str(session_id or "none"),
        answer_id=str(answer_id or "none"),
        revision=int(revision or 0),
        attempt=int(attempt or 0),
        purpose=str(purpose or "request")[:32],
        request_id=str(request_id or "request"),
        bundle_id=str(bundle_id or ""),
        merge_generation=int(merge_generation or 0),
    ).owner_id


class DeepSeekApiUnavailable(RuntimeError):
    """A DeepSeek request cannot be made or returned a usable response."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        code: str = "",
        response_byte_limit: ResponseByteLimit | None = None,
    ) -> None:
        super().__init__(message)
        # Keep retry policy explicit at the transport boundary. Authentication,
        # payload and context errors must not be replayed, while a broken
        # socket/timeout can safely be retried once by the answer coordinator.
        self.retryable = bool(retryable)
        # This is deliberately a small, credential-free classifier suitable
        # for SQLite audit rows and user-facing recovery state.  Do not carry
        # response bodies here: some gateways echo request metadata.
        self.code = str(code or "deepseek_unavailable")[:64]
        self.response_byte_limit = response_byte_limit


class DeepSeekDispatchSuperseded(DeepSeekApiUnavailable):
    """The caller retired the prepared payload before HTTP dispatch."""

    def __init__(self, *, history_changed: bool = False) -> None:
        super().__init__("答题上下文已变更，本次请求未发送。", code="dispatch_superseded")
        self.history_changed = history_changed


class DeepSeekTransportCleanupError(DeepSeekApiUnavailable):
    """A request failed together with one or more resource-close failures.

    ``httpx`` normally hides response-context cleanup behind an async context
    manager.  The application cannot safely retry when that cleanup is
    uncertain, so preserve both the primary request error and each cleanup
    failure on a credential-free exception object.
    """

    def __init__(
        self,
        primary_error: BaseException | None,
        cleanup_errors: tuple[tuple[str, BaseException], ...],
    ) -> None:
        self.primary_error = primary_error
        self.cleanup_errors = cleanup_errors
        self.close_error = cleanup_errors[0][1] if cleanup_errors else None
        if primary_error is not None:
            code = str(getattr(primary_error, "code", "") or "transport_cleanup_failed")
            retryable = bool(getattr(primary_error, "retryable", False))
            message = str(primary_error)
        else:
            stage = cleanup_errors[0][0] if cleanup_errors else "transport"
            code = f"{stage}_close_failed"
            retryable = False
            message = "答题连接资源关闭失败，已停止本次请求。"
        super().__init__(message, retryable=retryable, code=code)

    @classmethod
    def from_cancellation(cls, error: BaseException) -> DeepSeekTransportCleanupError | None:
        """Expose failed physical cleanup when an owner would otherwise retire a cancellation."""
        cancellation = error if isinstance(error, asyncio.CancelledError) else error.__cause__
        if not isinstance(cancellation, asyncio.CancelledError):
            return None
        failures = getattr(cancellation, "cleanup_errors", ())
        return cls(None, tuple(failures)) if failures else None


@dataclass(slots=True)
class _CleanupTracker:
    usage_response: httpx.Response | None = None
    response_created: bool = False
    response_closed: bool = False
    generator_created: bool = False
    generator_closed: bool = False
    errors: list[tuple[str, BaseException]] = field(default_factory=list)
    pending_tasks: list[
        tuple[str, asyncio.Task, Callable[[], bool] | None]
    ] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _CleanupOutcome:
    error: BaseException | None = None
    caller_cancelled: BaseException | None = None
    timed_out: bool = False
    task_pending: bool = False
    task: asyncio.Task | None = None


_NATIVE_RESPONSE_CLOSE_FAILED_EVENTS = frozenset({
    "http11.response_closed.failed", "http2.response_closed.failed",
})
_NATIVE_RESPONSE_CLOSE_TRACE_EVENTS = frozenset({
    "http11.response_closed.started", "http11.response_closed.complete",
    "http11.response_closed.failed", "http2.response_closed.started",
    "http2.response_closed.complete", "http2.response_closed.failed",
})


class _ResponseCloseWitness(httpx.AsyncByteStream):
    """Confirm successful return of the original stream close, in its owner task."""

    def __init__(
        self, stream: httpx.AsyncByteStream, *, defer_physical_close: bool = False,
    ) -> None:
        self._stream: httpx.AsyncByteStream | None = stream
        self.defer_physical_close = defer_physical_close
        self.close_requested = False
        self.close_started = False
        self.close_completed = False
        self.close_error: BaseException | None = None
        self.native_close_veto = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        if self._stream is None:
            raise httpx.StreamClosed()
        return self._stream.__aiter__()

    async def aclose(self) -> None:
        self.close_requested = True
        if not self.defer_physical_close:
            await self.close_original()

    async def close_original(self) -> None:
        # Native HTTPX EOF runs inside the short read/drain budget. Its close
        # intent must not start the physical close until ManagedResponse's
        # resource-cleanup boundary, in this same request-owner task.
        if self.native_close_veto:
            raise RuntimeError("response_close_unconfirmed") from self.close_error
        if self.close_completed:
            return
        if self.close_started:
            # An interrupted original close cannot be retried or credited from
            # HTTPX's eagerly-set is_closed flag.
            raise RuntimeError("response_close_unconfirmed") from self.close_error
        self.close_started = True
        assert self._stream is not None
        try:
            await self._stream.aclose()
        except BaseException as exc:
            self.close_error = exc
            raise
        if self.native_close_veto:
            raise RuntimeError("response_close_unconfirmed") from self.close_error
        self.close_completed = True


class _ManagedResponse:
    """Track the result of the ``AsyncClient.stream`` context exit."""

    def __init__(
        self,
        context_manager: object,
        *,
        cleanup_timeout_seconds: float | None = None,
        cleanup_task_registry: set[asyncio.Task] | None = None,
        task_affine: bool = True,
        defer_physical_close: bool = False,
    ) -> None:
        if defer_physical_close and not task_affine:
            raise ValueError("deferred_native_close_requires_owner_task")
        self.context_manager = context_manager
        self.cleanup_timeout_seconds = cleanup_timeout_seconds
        self.cleanup_task_registry = cleanup_task_registry
        self.task_affine = task_affine
        self.defer_physical_close = defer_physical_close
        self.response: httpx.Response | None = None
        self.entered = False
        self.close_attempted = False
        self.response_closed = False
        self._close_witness: _ResponseCloseWitness | None = None
        self.native_close_veto = False

    def veto_native_close(self) -> None:
        # Failure is sticky for this response only. No trace completion event
        # may authorize or restore a successful original-stream witness.
        self.native_close_veto = True
        if self._close_witness is not None:
            self._close_witness.native_close_veto = True
            self._close_witness.close_completed = False

    @property
    def original_stream_close_completed(self) -> bool:
        witness = self._close_witness
        return (witness is not None and witness.close_completed
                and not self.native_close_veto)

    async def enter(self) -> httpx.Response:
        response = await self.context_manager.__aenter__()  # type: ignore[attr-defined]
        self.response = response
        # Install before the caller can consume any response body. Wrapping
        # the public stream preserves its original close and task ownership.
        self._close_witness = _ResponseCloseWitness(
            response.stream, defer_physical_close=self.defer_physical_close,
        )
        self._close_witness.native_close_veto = self.native_close_veto
        response.stream = self._close_witness
        self.entered = True
        return response

    async def aclose(self) -> _CleanupOutcome:
        if self.close_attempted:
            # Context-manager close is idempotent at this boundary. If the
            # first close timed out, do not invoke a second native close while
            # the first close task may still be running; report the remaining
            # uncertainty to the lease registry instead.
            if self.response_closed:
                return _CleanupOutcome()
            return _CleanupOutcome(error=RuntimeError("response_close_unconfirmed"))
        self.close_attempted = True
        if not self.entered:
            if self.native_close_veto:
                return _CleanupOutcome(error=RuntimeError("response_close_unconfirmed"))
            # No response context was entered, so there is no response owner to
            # close. The request opener still owns cancellation cleanup.
            self.response_closed = True
            return _CleanupOutcome()
        deadline = None
        if self.defer_physical_close:
            configured = self.cleanup_timeout_seconds
            if configured is None:
                configured = CLEANUP_TIMEOUT_SECONDS
            try:
                seconds = float(configured)
                if isinstance(configured, bool) or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError("invalid_cleanup_timeout")
            except (TypeError, ValueError) as exc:
                return _CleanupOutcome(error=exc)
            deadline = asyncio.get_running_loop().time() + seconds
        outcome = await _close_async_resource(
            self.context_manager,
            method="__aexit__",
            args=(None, None, None),
            timeout_seconds=self.cleanup_timeout_seconds,
            deadline=deadline,
            task_registry=self.cleanup_task_registry,
            task_affine=self.task_affine,
        )
        if self.defer_physical_close and self._close_witness is not None:
            # Context exit may only have acknowledged HTTPX's close intent.
            # Always retain its error, and use the SAME absolute cleanup
            # deadline for the one original physical close. No child task.
            assert deadline is not None
            if self.native_close_veto:
                # An audited native close failure or close-observer error
                # vetoed success. A later raw-stream aclose may be a no-op
                # after httpcore's eager flag; never retry or credit that no-op.
                physical = _CleanupOutcome(error=RuntimeError("response_close_unconfirmed"))
            elif asyncio.get_running_loop().time() >= deadline:
                physical = _CleanupOutcome(
                    error=DeepSeekCleanupTimeoutError("答题服务资源关闭超出有界等待时间。"),
                    timed_out=True,
                )
            else:
                physical = await _close_async_resource(
                    self._close_witness,
                    method="close_original",
                    timeout_seconds=self.cleanup_timeout_seconds,
                    deadline=deadline,
                    task_affine=True,
                )
            errors = (("response", physical.error),) if physical.error is not None else ()
            outcome = _CleanupOutcome(
                error=(physical.error if outcome.error is None
                       else _merge_cleanup_error(outcome.error, errors)),
                caller_cancelled=(outcome.caller_cancelled or physical.caller_cancelled),
                timed_out=outcome.timed_out or physical.timed_out,
            )
        if outcome.error is None:
            if self.original_stream_close_completed:
                self.response_closed = True
                # The HTTPX bound stream and request trace both lead back to
                # the response. Keep the close receipt, not the upload bytes.
                assert self._close_witness is not None
                self._close_witness._stream = None
                self.response = None
            else:
                outcome = _CleanupOutcome(
                    error=RuntimeError("response_close_unconfirmed"),
                    caller_cancelled=outcome.caller_cancelled,
                    timed_out=outcome.timed_out,
                    task_pending=outcome.task_pending,
                    task=outcome.task,
                )
        if outcome.error is not None:
            self.response_closed = False
        return outcome


class DeepSeekApiClient:
    """Async facade over DeepSeek JSON and SSE endpoints.

    ``post_json`` and ``stream_events`` are injectable for tests.  Production
    DeepSeek defaults to its official HTTPS origin. Compatible instances use
    the separately selected base and must provide their own credential reader.
    """

    def __init__(
        self,
        *,
        base_url: str = DEEPSEEK_API_BASE_URL,
        compatible_endpoint: str | None = None,
        timeout_seconds: float = 30.0,
        cleanup_timeout_seconds: float = CLEANUP_TIMEOUT_SECONDS,
        key_getter: Callable[[], str] | None = None,
        post_json: Callable[[str, dict[str, object], str, float], object] | None = None,
        stream_events: Callable[[str, dict[str, object], str, float], object] | None = None,
        on_native_request_dispatch: Callable[[], object] | None = None,
        usage_totals: UsageTotals | None = None,
        observe_answer_refusal: Callable[[str | None], bool] | None = None,
        permit_optional_research: Callable[[], bool] | None = None,
        stop_requested: Callable[[], bool] | None = None,
    ) -> None:
        normalized = base_url.rstrip("/")
        if normalized != DEEPSEEK_API_BASE_URL:
            raise ValueError("DeepSeek API 只允许使用官方 https://api.deepseek.com 端点。")
        if compatible_endpoint is not None and key_getter is None:
            raise ValueError("ANSWER-SERVICE-CREDENTIAL-REQUIRED")
        if timeout_seconds <= 0:
            raise ValueError("答题服务超时必须大于 0。")
        if (
            isinstance(cleanup_timeout_seconds, bool)
            or not math.isfinite(float(cleanup_timeout_seconds))
            or cleanup_timeout_seconds <= 0
        ):
            raise ValueError("答题服务资源清理超时必须是有限正数。")
        self.base_url = (normalized if compatible_endpoint is None
                         else normalize_answer_endpoint(compatible_endpoint))
        self._compatible = compatible_endpoint is not None
        self.timeout_seconds = float(timeout_seconds)
        self.cleanup_timeout_seconds = float(cleanup_timeout_seconds)
        self._key_getter = key_getter or (lambda: os.environ.get(DEEPSEEK_API_KEY_ENV, ""))
        self._post_json_override = post_json
        self._stream_events_override = stream_events
        self._on_native_request_dispatch = on_native_request_dispatch
        self.usage_totals = usage_totals
        self._observe_answer_refusal = observe_answer_refusal
        self._permit_optional_research = permit_optional_research
        self._stop_requested = stop_requested
        self._client: httpx.AsyncClient | None = None
        self._pool_build_task: asyncio.Task[None] | None = None
        self._active_streams = 0
        self._leases: dict[httpx.AsyncClient, int] = {}
        self._idle: dict[httpx.AsyncClient, asyncio.Event] = {}
        self._close_jobs: WeakKeyDictionary[httpx.AsyncClient, asyncio.Task] = WeakKeyDictionary()
        self._closing_task: asyncio.Task | None = None
        self._pool_generation = 0
        self._pool_generations: WeakKeyDictionary[httpx.AsyncClient, int] = WeakKeyDictionary()
        self._compatibility_clients: set[httpx.AsyncClient] = set()
        self._lease_owner_ids: dict[httpx.AsyncClient, dict[str, int]] = {}
        self._lease_order: dict[httpx.AsyncClient, list[str]] = {}
        self._lease_sequence = 0
        self._last_lease_release_receipt: LeaseReleaseReceipt | None = None
        self._lease_release_receipts: list[LeaseReleaseReceipt] = []
        # A released lease is not proof that the response/generator actually
        # closed.  Keep that uncertainty separate from the numeric lease
        # count: recovery must not create a successor generation while an
        # owner still has an unconfirmed native resource close.
        self._uncertain_release_owners: dict[str, LeaseReleaseReceipt] = {}
        self._uncertain_release_clients: dict[str, object] = {}
        self._transport_state = "ACTIVE"
        self._transport_unavailable_code = ""
        self._recycling_client: httpx.AsyncClient | None = None
        self._recycle_task: asyncio.Task[TransportRecoveryReceipt] | None = None
        self._last_recovery_receipt: TransportRecoveryReceipt | None = None
        self._recovery_attempt = 0
        # All registry mutations, including legacy synchronous test seams,
        # share one lock.  Async admission never waits while holding it; the
        # lock only protects the short state transition and future resolution.
        self._registry_lock = threading.RLock()
        self._admission_waiters: list[_AdmissionWaiter] = []
        self._admission_receipts: list[RequestAdmissionReceipt] = []
        self._compatibility_client: _CompatibilityClient | None = None
        self._cleanup_tasks: set[asyncio.Task] = set()
        self._late_cleanup_bindings: dict[
            asyncio.Task,
            tuple[object, str, int, str, Callable[[], bool] | None],
        ] = {}

    @property
    def pool_generation(self) -> int:
        return int(self._pool_generations.get(self._client, self._pool_generation)
                   if self._client is not None else self._pool_generation)

    @property
    def transport_state(self) -> str:
        return self._transport_state

    @property
    def active_leases(self) -> int:
        with self._registry_lock:
            return int(self._active_streams)

    @property
    def active_lease_owners(self) -> tuple[str, ...]:
        """Return active owner identities without exposing request contents."""

        with self._registry_lock:
            return tuple(
                owner_id
                for client in tuple(self._lease_order)
                for owner_id in tuple(self._lease_order.get(client, ()))
                if self._leases.get(client, 0) > 0
            )

    @property
    def last_lease_release_receipt(self) -> LeaseReleaseReceipt | None:
        with self._registry_lock:
            return self._last_lease_release_receipt

    @property
    def lease_release_receipts(self) -> tuple[LeaseReleaseReceipt, ...]:
        """Return bounded release evidence in completion order.

        ``last_lease_release_receipt`` is useful for compatibility, but it is
        not sufficient when a foreground answer and a background probe finish
        close together.  The history is intentionally bounded and contains
        only owner/generation/boolean/error diagnostics.
        """

        with self._registry_lock:
            return tuple(self._lease_release_receipts)

    def release_receipt_for_owner(
        self,
        owner_id: str,
        *,
        pool_generation: int | None = None,
    ) -> LeaseReleaseReceipt | None:
        """Find the newest release receipt for one exact owner identity."""

        wanted = str(owner_id or "").strip()[:_MAX_TRANSPORT_OWNER_LENGTH]
        generation = None if pool_generation is None else int(pool_generation)
        with self._registry_lock:
            for receipt in reversed(self._lease_release_receipts):
                if receipt.owner_id != wanted:
                    continue
                if generation is not None and receipt.pool_generation != generation:
                    continue
                return receipt
        return None

    @property
    def uncertain_release_owners(self) -> tuple[str, ...]:
        """Owners whose native response/generator close was not confirmed."""

        with self._registry_lock:
            return tuple(self._uncertain_release_owners)

    @property
    def uncertain_release_receipts(self) -> tuple[LeaseReleaseReceipt, ...]:
        """Return the bounded release evidence that still blocks recovery."""

        with self._registry_lock:
            return tuple(self._uncertain_release_owners.values())

    @property
    def admission_waiter_count(self) -> int:
        """Number of requests retained behind a full/unavailable transport."""

        with self._registry_lock:
            return len(self._admission_waiters)

    @property
    def admission_waiter_limit(self) -> int:
        """One shared upper bound for all pre-lease FIFO waiters."""

        return MAX_ADMISSION_WAITERS

    @property
    def last_recovery_receipt(self) -> TransportRecoveryReceipt | None:
        return self._last_recovery_receipt

    @property
    def last_admission_receipt(self) -> RequestAdmissionReceipt | None:
        return self._admission_receipts[-1] if self._admission_receipts else None

    @property
    def admission_receipts(self) -> tuple[RequestAdmissionReceipt, ...]:
        return tuple(self._admission_receipts)

    @property
    def pending_cleanup_count(self) -> int:
        """Number of close tasks still running after a bounded timeout."""

        return sum(1 for task in tuple(self._cleanup_tasks) if not task.done())

    @property
    def pending_cleanup_tasks(self) -> tuple[asyncio.Task, ...]:
        """Diagnostic view of tracked cleanup work; never exposes payloads."""

        return tuple(task for task in tuple(self._cleanup_tasks) if not task.done())

    def _bind_late_cleanup_task(
        self,
        task: asyncio.Task,
        *,
        client: object,
        owner_id: str,
        pool_generation: int,
        stage: str,
        probe: Callable[[], bool] | None = None,
    ) -> None:
        """Bind one delayed native close to the exact released owner.

        A cleanup task may finish after the request has returned a bounded
        timeout. Its completion is useful only when it still refers to the same
        client, pool generation and owner; a late callback from an old pool is
        never allowed to clear a newer uncertain owner.
        """

        normalized_stage = str(stage or "resource")[:32]
        binding = (
            client,
            str(owner_id or "")[:_MAX_TRANSPORT_OWNER_LENGTH],
            int(pool_generation),
            normalized_stage,
            probe,
        )
        self._late_cleanup_bindings[task] = binding

        def finished(done: asyncio.Task) -> None:
            current = self._late_cleanup_bindings.pop(done, None)
            if current is not None:
                self._apply_late_cleanup_binding(done, current)

        if task.done():
            finished(task)
        else:
            task.add_done_callback(finished)

    def _apply_late_cleanup_binding(
        self,
        task: asyncio.Task,
        binding: tuple[object, str, int, str, Callable[[], bool] | None],
    ) -> None:
        client, owner_id, generation, stage, probe = binding
        try:
            task_exception = task.exception()
        except asyncio.CancelledError as exc:
            task_exception = exc
        success = task_exception is None and not task.cancelled()
        if success and probe is not None:
            try:
                success = bool(probe())
            except BaseException:
                success = False

        with self._registry_lock:
            previous = self._uncertain_release_owners.get(owner_id)
            if previous is None:
                return
            if int(previous.pool_generation) != int(generation):
                return
            if self._uncertain_release_clients.get(owner_id) is not client:
                return

            response_closed = bool(previous.response_closed)
            generator_closed = bool(previous.generator_closed)
            if success and stage == "response":
                response_closed = True
            elif success and stage == "generator":
                generator_closed = True

            if success:
                # A late success proves only this exact stage.  Do not erase a
                # previously recorded error for the other resource (or an
                # error from this stage that was observed through another
                # cleanup path).  Recovery may clear the uncertain owner only
                # after both stage flags and all stage evidence agree.
                stage_error = _cleanup_stage_error(previous.close_error, stage)
                can_confirm_stage = (
                    probe is not None
                    or stage_error is None
                    or stage_error in {"resource_close_timeout", "resource_close_unconfirmed"}
                )
                close_error = (
                    _remove_cleanup_stage_error(previous.close_error, stage)
                    if can_confirm_stage
                    else previous.close_error
                )
                if not close_error and not (response_closed and generator_closed):
                    close_error = "resource_close_unconfirmed"
            else:
                close_error = previous.close_error
                if task_exception is not None:
                    close_error = _replace_cleanup_stage_error(
                        close_error, stage, _exception_code(task_exception)
                    )
                elif not close_error:
                    close_error = f"{stage}:resource_close_unconfirmed"

            updated = replace(
                previous,
                response_closed=response_closed,
                generator_closed=generator_closed,
                lease_released=True,
                close_error=close_error,
                already_released=True,
            )
            self._record_lease_release_locked(updated)
            if response_closed and generator_closed and not close_error:
                self._uncertain_release_owners.pop(owner_id, None)
                self._uncertain_release_clients.pop(owner_id, None)
                self._grant_admission_waiters_locked()
            else:
                self._uncertain_release_owners[owner_id] = updated

    def _bind_cleanup_tracker_tasks(
        self,
        cleanup: _CleanupTracker,
        *,
        client: object,
        owner_id: str,
    ) -> None:
        generation = int(self._pool_generations.get(client, self.pool_generation))
        for stage, task, probe in tuple(cleanup.pending_tasks):
            self._bind_late_cleanup_task(
                task,
                client=client,
                owner_id=owner_id,
                pool_generation=generation,
                stage=stage,
                probe=probe,
            )

    def has_configured_key(self) -> bool:
        """Return only a boolean; never expose the credential value."""

        return bool(self._key_getter().strip())

    @property
    def requires_finish_reason(self) -> bool:
        """Real wire streams need an explicit successful completion marker."""
        return self._stream_events_override is None

    async def post_json(
        self,
        path: str,
        payload: dict[str, object],
        *,
        owner_id: str | None = None,
        purpose: str = "json",
        before_request_dispatch: Callable[[], object] | None = None,
        on_request_dispatch: Callable[[], object] | None = None,
        on_first_content: Callable[[], object] | None = None,
        first_content_timeout_seconds: float | None = None,
    ) -> dict[str, object]:
        """Send one bounded JSON request and optionally report its wire phases.

        The dispatch gate runs after lease admission and before HTTP I/O.
        The observer callbacks are deliberately best-effort diagnostics. They receive
        no request data, response data, credentials, or exception objects, and
        an observer failure must never change the request result.  An injected
        test transport may invoke the same callbacks, but that only proves the
        fixture reached its dispatch boundary; it is not evidence of a real
        public DeepSeek call.
        """

        first_content_timeout_seconds = _validated_first_content_timeout(first_content_timeout_seconds)
        key = self._validated_key()
        lease_owner = self._lease_owner(owner_id, purpose=purpose)
        client, lease_owner, _admission = await self._acquire_client(
            owner_id=lease_owner,
            purpose=purpose,
        )
        cleanup = _CleanupTracker(generator_closed=True, response_closed=True)
        primary_error: BaseException | None = None
        result: dict[str, object] | None = None
        try:
            await _run_dispatch_gate(before_request_dispatch)
            if purpose == "web_research":
                # The session can stop or reach the usage threshold while
                # this owner waits for the shared HTTP lease.
                if self._stop_requested is not None and self._stop_requested():
                    raise asyncio.CancelledError("session_web_research_retired")
                if self._permit_optional_research is not None and not self._permit_optional_research():
                    raise DeepSeekApiUnavailable("研究需确认。", code="web_research_confirmation_required")
            if self._post_json_override is not None:
                _notify(on_request_dispatch)
                value = self._post_json_override(
                    path, payload, key, self.timeout_seconds
                )
                if inspect.isawaitable(value):
                    value = await value
                result = _require_object(value)
                if _has_json_body_content(result):
                    _notify(on_first_content)
            else:
                cleanup.generator_closed = cleanup.response_closed = False
                result = await self._post_json_native(
                    client,
                    path,
                    payload,
                    key,
                    cleanup=cleanup,
                    usage_purpose=purpose,
                    on_request_dispatch=on_request_dispatch,
                    on_first_content=on_first_content,
                    first_content_timeout_seconds=first_content_timeout_seconds,
                )
        except BaseException as exc:
            # The callback seam is used by offline and MockTransport tests,
            # but it still models the same provider boundary.  In particular,
            # a fixture may raise the real HTTPX PoolTimeout.  Do not let the
            # seam bypass the stable, credential-free classifier used by the
            # native path.
            primary_error = _classify_native_error(exc, stream=False)
        finally:
            usage_cancel = await flush_response_usage(cleanup.usage_response)
            receipt = self.release_lease(
                client,
                owner_id=lease_owner,
                response_closed=cleanup.response_closed,
                generator_closed=cleanup.generator_closed,
                close_error=_format_cleanup_errors(cleanup.errors),
            )
            self._bind_cleanup_tracker_tasks(
                cleanup, client=client, owner_id=lease_owner
            )
            if not receipt.lease_released:
                cleanup.errors.append(("lease", RuntimeError(receipt.close_error or "lease_release_failed")))
            primary_error = _merge_cleanup_error(primary_error, cleanup.errors)
            if primary_error is None and usage_cancel is not None:
                primary_error = usage_cancel
        if primary_error is not None:
            raise primary_error
        assert result is not None
        return result

    async def _post_json_native(
        self,
        client,
        path,
        payload,
        key,
        *,
        cleanup: _CleanupTracker,
        usage_purpose: str,
        on_request_dispatch: Callable[[], object] | None = None,
        on_first_content: Callable[[], object] | None = None,
        first_content_timeout_seconds: float | None = None,
    ) -> dict[str, object]:
        budget = _ResponseBudget(
            first_content_timeout_seconds=first_content_timeout_seconds,
        )
        task_affine = _task_affine_transport(client)
        route = native_answer_route(self.base_url, path, payload) if self._compatible else None
        attempt = self.usage_totals and self.usage_totals.start(
            usage_purpose, model=payload.get("model"), official=not self._compatible)

        def native_dispatch():
            _notify(self._on_native_request_dispatch)
            if attempt:
                attempt.dispatch()

        response_handle: _ManagedResponse | None = None
        chunks: AsyncIterator[bytes] | None = None
        body = bytearray()
        result: dict[str, object] | None = None
        primary_error: BaseException | None = None
        try:
            try:
                async with asyncio.timeout(MAX_REQUEST_LIFETIME_SECONDS):
                    # This is immediately before entering the native HTTP
                    # response context. It marks attempted dispatch, not
                    # server receipt or billing.
                    _notify(on_request_dispatch)
                    url, body_payload, headers = (route.wire_request(payload, key) if route else
                                                   (self._url(path), payload, self._headers(key)))
                    response_handle = await _enter_response(
                        client, url, body_payload, headers, budget,
                        cleanup_timeout_seconds=self.cleanup_timeout_seconds,
                        cleanup_task_registry=self._cleanup_tasks,
                        on_native_request_dispatch=native_dispatch,
                    )
                    cleanup.response_created = True
                    response = response_handle.response
                    cleanup.usage_response = response
                    if response.status_code < 200 or response.status_code >= 300:
                        raise DeepSeekApiUnavailable(
                            _http_error_message(response.status_code),
                            retryable=_retryable_http_status(response.status_code),
                            code=f"http_{response.status_code}",
                        )
                    _require_identity_encoding(response)
                    chunks = _iter_deadline_bytes(
                        response,
                        budget=budget,
                        cleanup_timeout_seconds=self.cleanup_timeout_seconds,
                        cleanup_task_registry=self._cleanup_tasks,
                        cleanup_tracker=cleanup,
                        task_affine=task_affine,
                    )
                    cleanup.generator_created = True
                    try:
                        async for chunk in chunks:
                            if len(body) + len(chunk) > MAX_SSE_RESPONSE_BYTES:
                                raise DeepSeekApiUnavailable(
                                    '答题服务 JSON 响应超出安全上限。',
                                    code='json_response_too_large',
                                )
                            body.extend(chunk)
                            if chunk.strip():
                                budget.content_received()
                    finally:
                        outcome = await _close_async_resource(
                            chunks,
                            timeout_seconds=self.cleanup_timeout_seconds,
                            task_registry=self._cleanup_tasks,
                            cleanup_tracker=cleanup,
                            cleanup_stage="generator",
                            task_affine=task_affine,
                        )
                        cleanup.generator_closed = outcome.error is None and not any(
                            stage == "generator" for stage, _ in cleanup.errors)
                        if outcome.error is not None:
                            cleanup.errors.append(("generator", outcome.error))
                        if primary_error is None and outcome.caller_cancelled is not None:
                            primary_error = outcome.caller_cancelled
                    try:
                        result = _require_object(json.loads(body))
                        if attempt:
                            attempt.observe(result)
                        if route:
                            result = route.response(result)
                        observe_response_usage(response, result)
                    except (ValueError, RecursionError) as exc:
                        raise DeepSeekApiUnavailable(
                            "答题服务返回了无法解析的 JSON。",
                            code="invalid_json",
                        ) from exc
                    if _has_json_body_content(result):
                        _notify(on_first_content)
            except BaseException as exc:
                primary_error = _classify_native_error(exc, stream=False)
        finally:
            if attempt:
                _notify(attempt.finish)
            if chunks is None:
                cleanup.generator_closed = True
            if response_handle is None:
                entry_closed = getattr(primary_error, "response_closed", None)
                cleanup.response_closed = bool(
                    entry_closed
                    if entry_closed is not None
                    else not (
                        isinstance(primary_error, DeepSeekTransportCleanupError)
                        and any(
                            stage == "response"
                            for stage, _error in primary_error.cleanup_errors
                        )
                    )
                )
            else:
                outcome = await response_handle.aclose()
                cleanup.response_closed = response_handle.response_closed
                if outcome.task is not None:
                    cleanup.pending_tasks.append(
                        (
                            "response",
                            outcome.task,
                            lambda handle=response_handle: (
                                handle.original_stream_close_completed
                            ),
                        )
                    )
                if outcome.error is not None:
                    cleanup.errors.append(("response", outcome.error))
                if primary_error is None and outcome.caller_cancelled is not None:
                    primary_error = outcome.caller_cancelled
        primary_error = _merge_cleanup_error(primary_error, cleanup.errors)
        if primary_error is not None:
            raise primary_error
        assert result is not None
        return result

    async def stream_events(
        self,
        path: str,
        payload: dict[str, object],
        *,
        owner_id: str | None = None,
        purpose: str = "stream",
        usage_kind: str | None = None,
        first_content_timeout_seconds: float | None = None,
        idle_timeout_seconds: float | None = None,
        use_first_content_read_timeout: bool = False,
        sse_response_limit_bytes: int = MAX_SSE_RESPONSE_BYTES,
        before_request_dispatch: Callable[[], object] | None = None,
        on_request_dispatch: Callable[[], object] | None = None,
        on_native_request_dispatch: Callable[[], object] | None = None,
        event_has_body: Callable[[dict[str, object]], bool] | None = None,
        on_first_content: Callable[[], object] | None = None,
        on_response_headers: Callable[[], object] | None = None,
        on_done: Callable[[], object] | None = None,
        on_generator_closed: Callable[[], object] | None = None,
        on_response_closed: Callable[[], object] | None = None,
        on_lease_released: Callable[[], object] | None = None,
        answer_refusal_current: Callable[[], bool] | None = None,
        read_cancelled: Callable[[], bool] | None = None,
        on_pre_body_failure: Callable[[], None] | None = None,
    ) -> AsyncIterator[dict[str, object]]:
        # Run the request's classifier on each parsed event before the
        # existing first-content and idle deadlines observe that event.
        has_body = event_has_body if event_has_body is not None else _has_body_content
        first_content_timeout_seconds = _validated_first_content_timeout(first_content_timeout_seconds)
        idle_timeout_seconds = _validated_idle_timeout(idle_timeout_seconds)
        key = self._validated_key()
        lease_owner = self._lease_owner(owner_id, purpose=purpose)
        client, lease_owner, _admission = await self._acquire_client(
            owner_id=lease_owner,
            purpose=purpose,
        )
        if self._stream_events_override is not None:
            first_content = False
            emitted = False
            override_events = None
            primary_error: BaseException | None = None
            cleanup_errors: list[tuple[str, BaseException]] = []
            try:
                await _run_dispatch_gate(before_request_dispatch)
                _notify(on_request_dispatch)
                result = self._stream_events_override(
                    path, payload, key, self.timeout_seconds
                )
                if inspect.isawaitable(result):
                    result = await result
                override_events = _as_async_events(
                    result,
                    cleanup_timeout_seconds=self.cleanup_timeout_seconds,
                    cleanup_task_registry=self._cleanup_tasks,
                )
                async for event in override_events:
                    checked = _require_object(event)
                    emitted = True
                    if has_body(checked) and not first_content:
                        first_content = True
                        _notify(on_first_content)
                    yield checked
            except GeneratorExit:
                # An explicit ``stream.aclose()`` is a normal consumer-side
                # shutdown, not a failed DeepSeek request.  The finally block
                # still closes the adapter and releases its lease.
                primary_error = None
            except BaseException as exc:
                # Keep the injected seam observationally identical to the
                # native HTTPX path.  This is especially important for a
                # native httpx.PoolTimeout raised by a deterministic fixture:
                # callers must receive code=pool_timeout, never the raw
                # exception type or an exception message that could contain
                # transport metadata.
                primary_error = _classify_native_error(
                    exc, stream=True, emitted=emitted
                )
            finally:
                if override_events is not None:
                    outcome = await _close_async_resource(
                        override_events,
                        timeout_seconds=self.cleanup_timeout_seconds,
                        task_registry=self._cleanup_tasks,
                        task_affine=False,
                    )
                    if outcome.error is not None:
                        cleanup_errors.append(("generator", outcome.error))
                    if primary_error is None and outcome.caller_cancelled is not None:
                        primary_error = outcome.caller_cancelled
                # The adapter may already have closed its underlying
                # generator before raising.  Preserve that inner cleanup
                # evidence in the lease receipt; closing the adapter a
                # second time can legitimately be a no-op.
                evidence_errors = list(cleanup_errors)
                if isinstance(primary_error, DeepSeekTransportCleanupError):
                    for item in primary_error.cleanup_errors:
                        if item not in evidence_errors:
                            evidence_errors.append(item)
                else:
                    for item in tuple(getattr(primary_error, "cleanup_errors", ())):
                        if item not in evidence_errors:
                            evidence_errors.append(item)
                receipt = self.release_lease(
                    client,
                    owner_id=lease_owner,
                    response_closed=True,
                    generator_closed=not any(
                        stage == "generator" for stage, _ in evidence_errors
                    ),
                    close_error=_format_cleanup_errors(evidence_errors),
                )
                if not receipt.lease_released:
                    cleanup_errors.append((
                        "lease", RuntimeError(receipt.close_error or "lease_release_failed")
                    ))
                if receipt.generator_closed:
                    _notify(on_generator_closed)
                if receipt.response_closed:
                    _notify(on_response_closed)
                if (receipt.lease_released and receipt.response_closed
                        and receipt.generator_closed and not receipt.close_error):
                    _notify(on_lease_released)
                primary_error = _merge_cleanup_error(primary_error, cleanup_errors)
            if primary_error is not None:
                raise primary_error
            return

        cleanup = _CleanupTracker(generator_created=True)
        emitted = False
        done = False
        first_content = False
        budget = _ResponseBudget(
            first_content_timeout_seconds=first_content_timeout_seconds,
            idle_timeout_seconds=idle_timeout_seconds,
        )
        task_affine = _task_affine_transport(client)
        response_handle: _ManagedResponse | None = None
        lines: AsyncIterator[str] | None = None
        primary_error: BaseException | None = None
        observe_refusal = self._observe_answer_refusal if purpose == "answer" else None
        refusal_recorded = False

        def before_failure_cleanup(error: BaseException) -> None:
            nonlocal on_pre_body_failure
            if (on_pre_body_failure is not None and not first_content and not cleanup.errors
                    and isinstance(error, Exception) and not isinstance(error, (
                        DeepSeekDispatchSuperseded, DeepSeekTransportCleanupError, DeepSeekCleanupTimeoutError,
                    ))):
                notify, on_pre_body_failure = on_pre_body_failure, None
                _notify(notify)

        def remember_refusal(code: str, retryable: bool) -> None:
            nonlocal refusal_recorded
            if (observe_refusal is not None and not retryable and not refusal_recorded
                    and answer_refusal_current is not None and answer_refusal_current()
                    and (self._stop_requested is None or not self._stop_requested())):
                refusal_recorded = observe_refusal(code)

        def observe_event(event: dict[str, object]) -> bool:
            if observe_refusal is not None and event.get("error") is not None:
                remember_refusal(*classify_sse_error(event))
            return has_body(event)

        def native_dispatch() -> None:
            _notify(on_native_request_dispatch)
            _notify(self._on_native_request_dispatch)
            if attempt:
                attempt.dispatch()

        totals = probe_totals.get() if purpose == "settings_probe" else self.usage_totals
        if purpose == "settings_probe" and totals and not self._compatible:
            payload = dict(payload, stream_options={"include_usage": True})
        attempt = totals and totals.start(
            usage_kind or purpose, model=payload.get("model"), official=not self._compatible)
        route = native_answer_route(self.base_url, path, payload) if self._compatible else None
        translator = route.stream() if route else None

        def decode_event(data):
            if data == "[DONE]":
                return None, translator is None
            event = _parse_sse_event(data)
            if attempt:
                attempt.observe(event)
            return translator.receive(event) if translator else (event, False)

        try:
            try:
                # Never keep asyncio.timeout active across a yield: it would
                # cancel the consumer while that task is doing unrelated work.
                await _run_dispatch_gate(before_request_dispatch)
                _notify(on_request_dispatch)
                url, body_payload, headers = (route.wire_request(payload, key) if route else
                                               (self._url(path), payload, self._headers(key)))
                response_handle = await _enter_response(
                    client, url, body_payload, headers, budget,
                    read_timeout_seconds=(
                        first_content_timeout_seconds if use_first_content_read_timeout else None
                    ),
                    cleanup_timeout_seconds=self.cleanup_timeout_seconds,
                    cleanup_task_registry=self._cleanup_tasks,
                    on_native_request_dispatch=native_dispatch,
                )
                cleanup.response_created = True
                # ``_enter_response`` has completed the native response
                # headers boundary.  This callback is deliberately content
                # free: it proves only that the local HTTP transport exposed
                # a response, never that the remote service accepted billing.
                _notify(on_response_headers)
                response = response_handle.response
                cleanup.usage_response = response
                # Check retirement only after the stream owns the response.
                # A failed physical close must still reach its lease receipt.
                if read_cancelled is not None:
                    budget.read_cancelled = read_cancelled
                    budget.remaining()
                status = response.status_code
                if status < 200 or status >= 300:
                    retryable = _retryable_http_status(status)
                    remember_refusal(f"http_{status}", retryable)
                    raise DeepSeekApiUnavailable(
                        _http_error_message(status),
                        retryable=retryable,
                        code=f"http_{status}",
                    )
                _require_identity_encoding(response)
                event_data: list[str] = []
                lines = _iter_bounded_sse_lines(
                    response,
                    budget=budget,
                    response_limit_bytes=sse_response_limit_bytes,
                    cleanup_timeout_seconds=self.cleanup_timeout_seconds,
                    cleanup_task_registry=self._cleanup_tasks,
                    cleanup_tracker=cleanup,
                    task_affine=task_affine,
                )
                try:
                    async for line in lines:
                        if line.startswith("data:"):
                            # SSE removes at most one optional ASCII space.
                            value = line[5:]
                            event_data.append(value[1:] if value.startswith(" ") else value)
                            continue
                        if line or not event_data:
                            continue
                        data = "\n".join(event_data).strip()
                        event_data.clear()
                        if not data:
                            continue
                        event, terminal = decode_event(data)
                        if event is not None:
                            observe_response_usage(response, event)
                            if observe_event(event):
                                budget.content_received()
                                if not first_content:
                                    first_content = True
                                    _notify(on_first_content)
                            emitted = True
                            yield event
                        if terminal:
                            done = True
                            _notify(on_done)
                            if task_affine:
                                # HTTPX nests byte generators above httpcore's
                                # task-affine AnyIO scope. Closing only the
                                # outer SSE iterator while the native response
                                # is suspended can defer inner GeneratorExit to
                                # qasync GC in a different task. Let the stack
                                # reach EOF, or cancel one bounded read in its
                                # original owner task so every layer unwinds.
                                budget.begin_terminal_drain()
                                try:
                                    async with asyncio.timeout(0.2):
                                        await anext(lines, None)
                                except TimeoutError:
                                    pass
                                budget.remaining()
                            # Leave the nested try normally so the outer
                            # post-finally error check can surface a response
                            # or generator cleanup failure. A direct ``return``
                            # would execute ``finally`` but skip the check
                            # after the surrounding try, silently reporting a
                            # successful stream with an uncertain lease.
                            break
                    if event_data and not done:
                        data = "\n".join(event_data).strip()
                        if data:
                            event, done = decode_event(data)
                            if event is not None:
                                observe_response_usage(response, event)
                                if observe_event(event):
                                    budget.content_received()
                                    if not first_content:
                                        first_content = True
                                        _notify(on_first_content)
                                emitted = True
                                yield event
                            if done:
                                _notify(on_done)
                except Exception as exc:
                    # A malformed frame may still owe a bounded byte drain.
                    before_failure_cleanup(exc)
                    raise
                finally:
                    outcome = await _close_async_resource(
                        lines,
                        timeout_seconds=self.cleanup_timeout_seconds,
                        task_registry=self._cleanup_tasks,
                        cleanup_tracker=cleanup,
                        cleanup_stage="generator",
                        task_affine=task_affine,
                    )
                    cleanup.generator_closed = outcome.error is None and not any(
                        stage == "generator" for stage, _ in cleanup.errors)
                    if cleanup.generator_closed:
                        _notify(on_generator_closed)
                    if outcome.error is not None:
                        cleanup.errors.append(("generator", outcome.error))
                    if primary_error is None and outcome.caller_cancelled is not None:
                        primary_error = outcome.caller_cancelled
                # A clean DeepSeek SSE response terminates with [DONE]. Treat a
                # socket that merely reaches EOF as a broken stream so the
                # controller can replace the partial answer.
                if not done:
                    raise DeepSeekApiUnavailable(
                        "答题服务流式连接中断。",
                        retryable=True,
                        code="stream_eof",
                    )
            except GeneratorExit:
                # ``aclose()`` injects GeneratorExit while the consumer is
                # intentionally abandoning a partial stream.  Do not turn
                # that protocol signal into ``stream_error``; cleanup and
                # lease evidence in the finally block remain authoritative.
                primary_error = None
            except BaseException as exc:
                before_failure_cleanup(exc)
                primary_error = _classify_native_error(exc, stream=True, emitted=emitted)
        finally:
            if lines is None:
                cleanup.generator_closed = True
            if response_handle is None:
                entry_closed = getattr(primary_error, "response_closed", None)
                cleanup.response_closed = bool(
                    entry_closed
                    if entry_closed is not None
                    else not (
                        isinstance(primary_error, DeepSeekTransportCleanupError)
                        and any(
                            stage == "response"
                            for stage, _error in primary_error.cleanup_errors
                        )
                    )
                )
            else:
                outcome = await response_handle.aclose()
                cleanup.response_closed = response_handle.response_closed
                if outcome.task is not None:
                    cleanup.pending_tasks.append(
                        (
                            "response",
                            outcome.task,
                            lambda handle=response_handle: (
                                handle.original_stream_close_completed
                            ),
                        )
                    )
                if outcome.error is not None:
                    cleanup.errors.append(("response", outcome.error))
                if cleanup.response_closed:
                    _notify(on_response_closed)
                if primary_error is None and outcome.caller_cancelled is not None:
                    primary_error = outcome.caller_cancelled
            if attempt:
                _notify(attempt.finish)
            usage_cancel = await flush_response_usage(cleanup.usage_response)
            receipt = self.release_lease(
                client,
                owner_id=lease_owner,
                response_closed=cleanup.response_closed,
                generator_closed=cleanup.generator_closed,
                close_error=_format_cleanup_errors(cleanup.errors),
            )
            self._bind_cleanup_tracker_tasks(
                cleanup, client=client, owner_id=lease_owner
            )
            if not receipt.lease_released:
                cleanup.errors.append(("lease", RuntimeError(receipt.close_error or "lease_release_failed")))
            if (receipt.lease_released and receipt.response_closed
                    and receipt.generator_closed and not receipt.close_error):
                if refusal_recorded and observe_refusal is not None:
                    # Only the same lease's full release can withdraw the
                    # interim refusal used by the worker retirement path.
                    observe_refusal(None)
                _notify(on_lease_released)
            primary_error = _merge_cleanup_error(primary_error, cleanup.errors)
            if primary_error is None and usage_cancel is not None:
                primary_error = usage_cancel
        if primary_error is not None:
            try:
                raise primary_error
            finally:
                # The retired lane may consume a cancellation without a
                # caller. Avoid a self-reference through this stream frame.
                del primary_error

    async def aclose(self) -> None:
        """Close every owned pool without abandoning an in-flight lease."""
        # Install the single close task while holding the same registry lock
        # used by recycle/admission.  The old check-then-assign sequence let
        # two simultaneous shutdown callers each snapshot and close the same
        # pool, and gave recycle a small window to create a successor between
        # the shutdown state change and task publication.
        with self._registry_lock:
            task = self._closing_task
            if task is None:
                self._transport_state = "RECYCLING"
                self._reject_admission_waiters_locked("client_closing")

                async def close_all():
                    failures: list[BaseException] = []
                    building = self._pool_build_task
                    if building is not None:
                        result = await asyncio.gather(building, return_exceptions=True)
                        failures.extend(item for item in result if isinstance(item, BaseException))
                    # A recycle job owns the old/new generation transition.
                    # It must finish before this final close snapshots clients;
                    # doing otherwise can create a successor pool after
                    # shutdown has already returned and leak that pool.
                    recycle = self._recycle_task
                    if recycle is not None and not recycle.done():
                        result = await asyncio.gather(
                            recycle, return_exceptions=True
                        )
                        failures.extend(
                            item for item in result if isinstance(item, BaseException)
                        )
                    clients = (
                        set(self._leases)
                        | set(self._close_jobs)
                        | set(self._pool_generations)
                        | set(self._compatibility_clients)
                    )
                    if self._client is not None:
                        clients.add(self._client)
                    if self._compatibility_client is not None:
                        clients.add(self._compatibility_client)
                    current_client = self._client
                    jobs = []
                    for client in clients:
                        try:
                            jobs.append(self._close_job(client))
                        except BaseException as exc:
                            # A later capacity refusal cannot abandon close
                            # owners already created for this same shutdown.
                            failures.append(exc)
                            with self._registry_lock:
                                if not self._leases.get(client, 0):
                                    self._idle.setdefault(client, asyncio.Event())
                    # Detach current only after its original close owner was
                    # registered. A refused current retains its existing owner.
                    if current_client is None or current_client in self._close_jobs:
                        self._client = None
                    if jobs:
                        results = await asyncio.gather(*jobs, return_exceptions=True)
                        failures.extend(
                            item for item in results if isinstance(item, BaseException)
                        )
                    unclosed = tuple(
                        client for client in clients if not _client_is_closed(client)
                    )
                    if unclosed:
                        failures.append(RuntimeError("transport_close_unconfirmed"))
                    with self._registry_lock:
                        if self._uncertain_release_owners:
                            failures.append(RuntimeError("lease_release_unconfirmed"))
                    if self.pending_cleanup_count:
                        failures.append(RuntimeError("resource_close_unconfirmed"))
                    if failures:
                        self._transport_state = "UNAVAILABLE"
                        self._transport_unavailable_code = _exception_code(failures[0])
                        raise failures[0]
                    self._transport_state = "ACTIVE"
                    self._transport_unavailable_code = ""

                task = asyncio.create_task(close_all(), name='deepseek-close-pools')
                self._closing_task = task

                def finished(done):
                    if not done.cancelled():
                        done.exception()

                task.add_done_callback(finished)
        # Caller cancellation never abandons pool ownership. The shutdown
        # coordinator cancels request owners and then awaits this same job.
        if task.done():
            task.result()
            return
        await asyncio.wait_for(asyncio.shield(task), timeout=45.0)

    async def recycle_connections(
        self, *, retry_unavailable: bool = False,
    ) -> TransportRecoveryReceipt:
        """Serialize pool recovery and never overlap active generations.

        ``retry_unavailable`` is an explicit, upper-layer recovery attempt.
        It retries the *same* old client close/drain barrier and can therefore
        never create a second successor behind an unconfirmed first one.
        Ordinary repeated calls remain idempotent and return the original
        receipt, which is important for shutdown and duplicate error paths.
        """

        with self._registry_lock:
            if (
                self._transport_state == "UNAVAILABLE"
                and self._last_recovery_receipt is not None
                and not retry_unavailable
            ):
                return self._last_recovery_receipt
            closing = self._closing_task
            # A completed *failed* shutdown is not an ordinary unavailable
            # transport that an upper-layer retry may recycle.  ``aclose`` has
            # already detached ``_client`` before awaiting every owned close
            # job, so treating that empty pointer as a successfully retired
            # generation here could manufacture a successor beside an
            # unconfirmed old socket.  Keep the terminal close task installed
            # (so direct request paths retain its original failure), and give
            # recovery callers one stable, content-free receipt instead.
            if closing is not None and closing.done():
                shutdown_error: BaseException | None
                try:
                    shutdown_error = closing.exception()
                except asyncio.CancelledError:
                    shutdown_error = asyncio.CancelledError()
                if shutdown_error is not None:
                    receipt = TransportRecoveryReceipt(
                        old_generation=self.pool_generation,
                        new_generation=self.pool_generation,
                        active_leases_before=int(self._active_streams),
                        active_leases_after=int(self._active_streams),
                        old_pool_closed=False,
                        new_pool_created=False,
                        recovery_confirmed=False,
                        elapsed_ms=0,
                        error_code="shutdown_close_unconfirmed",
                        error_message_redacted="shutdown_close_unconfirmed",
                        recovery_attempt=self._recovery_attempt,
                    )
                    self._last_recovery_receipt = receipt
                    self._transport_state = "UNAVAILABLE"
                    self._transport_unavailable_code = receipt.error_code
                    return receipt
                self._closing_task = None
            if closing is not None and not closing.done():
                receipt = TransportRecoveryReceipt(
                    old_generation=self.pool_generation,
                    new_generation=self.pool_generation,
                    active_leases_before=int(self._active_streams),
                    active_leases_after=int(self._active_streams),
                    old_pool_closed=False,
                    new_pool_created=False,
                    recovery_confirmed=False,
                    elapsed_ms=0,
                    error_code="client_closing",
                    error_message_redacted="client_closing",
                    recovery_attempt=self._recovery_attempt + 1,
                )
                self._last_recovery_receipt = receipt
                self._transport_state = "UNAVAILABLE"
                self._transport_unavailable_code = receipt.error_code
                return receipt
            task = self._recycle_task
            if task is None:
                # Fully injected requests have their own concrete lease pool.
                old_client = self._compatibility_client or self._client
                old_generation = int(
                    self._pool_generations.get(old_client, self._pool_generation)
                    if old_client is not None else self._pool_generation
                )
                active_before = int(self._active_streams)
                self._transport_state = "RECYCLING"
                self._recycling_client = old_client
                self._recovery_attempt += 1
                recovery_attempt = self._recovery_attempt
                task = asyncio.create_task(
                    self._recycle_owned(
                        old_client, old_generation, active_before,
                        recovery_attempt=recovery_attempt,
                    ),
                    name="deepseek-transport-recycle",
                )
                self._recycle_task = task

                def finished(done):
                    if self._recycle_task is done:
                        self._recycle_task = None
                    if not done.cancelled():
                        try:
                            self._last_recovery_receipt = done.result()
                        except BaseException:
                            # The owned task always converts lifecycle failures
                            # to a receipt; this branch only prevents an
                            # unobserved exception if a future implementation
                            # regresses.
                            done.exception()

                task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _recycle_owned(
        self,
        old_client: object | None,
        old_generation: int,
        active_before: int,
        *,
        recovery_attempt: int = 1,
    ) -> TransportRecoveryReceipt:
        started = monotonic()
        old_closed = old_client is None
        error_code = ""
        new_created = False
        compatibility_successor = False
        try:
            # First drain the exact old generation.  In production the old
            # generation is the only possible client, so this is equivalent to
            # the provider-wide lease barrier.  The compatibility successor
            # exception is limited to the explicit direct-client test seam; it
            # lets old-pool retirement be tested without allowing production
            # admission to bypass this gate.
            drain_deadline = started + 8.0
            building = self._pool_build_task
            if building is not None:
                # The current build closes its detached client once it sees
                # RECYCLING. Do not overlap that owner with a successor.
                try:
                    await asyncio.wait_for(asyncio.shield(building),
                                           timeout=max(0.001, drain_deadline - monotonic()))
                except TimeoutError:
                    error_code = "transport_recovery_timeout"
            while not error_code:
                with self._registry_lock:
                    old_leases = int(self._leases.get(old_client, 0)) if old_client is not None else 0
                    active = int(self._active_streams)
                    compatibility_successor = bool(
                        old_client is not None
                        and old_client is not self._compatibility_client
                        and self._client is not old_client
                        and self._compatibility_clients
                    )
                drained = old_leases == 0 if compatibility_successor else active == 0
                if drained:
                    break
                remaining = drain_deadline - monotonic()
                if remaining <= 0:
                    error_code = "active_lease_drain_timeout"
                    break
                await asyncio.sleep(min(0.05, remaining))

            with self._registry_lock:
                registry_ok = self._registry_consistent_locked()
                uncertain_release = bool(self._uncertain_release_owners)
            if not registry_ok:
                error_code = error_code or "lease_registry_inconsistent"
            elif uncertain_release:
                # A zero counter is not enough: the response or generator may
                # still own a native socket after its logical lease was
                # released.  Stop before creating a successor generation.
                error_code = "lease_release_unconfirmed"

            if not error_code and old_client is not None:
                close_task = self._close_job(old_client)
                try:
                    await asyncio.wait_for(
                        asyncio.shield(close_task),
                        timeout=max(0.001, drain_deadline - monotonic()),
                    )
                    old_closed = _client_is_closed(old_client)
                except TimeoutError:
                    error_code = "transport_recovery_timeout"
                except BaseException as exc:
                    error_code = f"old_pool_{_exception_code(exc)}"[:64]
                if not old_closed and not error_code:
                    error_code = "old_pool_close_unconfirmed"

            if error_code or not old_closed:
                self._transport_state = "UNAVAILABLE"
                self._transport_unavailable_code = error_code or "transport_recovery_failed"
            else:
                # A compatibility test may have explicitly replaced _client
                # while the old pool drained. Respect that injected seam and
                # do not close or replace its new pool. Production never
                # mutates _client during RECYCLING, so it reaches this branch
                # only after the old pool is fully closed.
                if old_client is not None and old_client is self._compatibility_client:
                    self._compatibility_client = None
                    self._transport_state = "ACTIVE"
                elif self._client is old_client or self._client is None:
                    self._client = None
                    # A fully injected/offline client has no native HTTPX
                    # transport to recover. Do not manufacture a real pool
                    # during a compatibility retry. If either operation still
                    # uses native HTTPX, create exactly one successor after
                    # the old pool and every lease have been confirmed closed.
                    native_transport = (
                        self._post_json_override is None
                        or self._stream_events_override is None
                    )
                    if native_transport:
                        with self._registry_lock:
                            revoked = self._pool_creation_revoked_locked()
                            at_retirement_limit = self._unconfirmed_close_job_count() >= 2
                        if revoked:
                            error_code = "client_closing"
                        elif at_retirement_limit:
                            error_code = "retired_pool_limit"
                        else:
                            candidate = await asyncio.to_thread(self._new_httpx_client)
                            with self._registry_lock:
                                revoked = self._pool_creation_revoked_locked()
                                conflicted = self._client is not None
                                if not revoked and not conflicted:
                                    self._install_http_client_locked(candidate)
                                    self._transport_state = "ACTIVE"
                                    new_created = True
                            if not new_created:
                                await asyncio.shield(self._close_job(candidate))
                                error_code = "client_closing" if revoked else "transport_generation_conflict"
                    else:
                        self._transport_state = "ACTIVE"
                elif compatibility_successor:
                    self._transport_state = "ACTIVE"
                else:
                    error_code = "transport_generation_conflict"
                if error_code:
                    self._transport_state = "UNAVAILABLE"
                    self._transport_unavailable_code = error_code

            after = self.active_leases
            receipt = TransportRecoveryReceipt(
                old_generation=old_generation,
                new_generation=self.pool_generation,
                active_leases_before=active_before,
                active_leases_after=after,
                old_pool_closed=old_closed,
                new_pool_created=new_created,
                recovery_confirmed=bool(
                    old_closed and not error_code and after == 0
                    and self._transport_state == "ACTIVE"
                ),
                elapsed_ms=max(0, round((monotonic() - started) * 1000)),
                error_code=error_code,
                error_message_redacted=error_code,
                recovery_attempt=recovery_attempt,
            )
            self._last_recovery_receipt = receipt
            with self._registry_lock:
                if receipt.recovery_confirmed:
                    self._grant_admission_waiters_locked()
                # Do not reject queued interview requests on a recovery
                # failure. They remain durable bundle work and are either
                # admitted by an explicitly controlled later recovery attempt
                # or cancelled by the owning session/shutdown boundary.
            return receipt
        except asyncio.CancelledError:
            self._transport_state = "UNAVAILABLE"
            self._transport_unavailable_code = "transport_recovery_cancelled"
            receipt = TransportRecoveryReceipt(
                old_generation=old_generation,
                new_generation=self.pool_generation,
                active_leases_before=active_before,
                active_leases_after=self.active_leases,
                old_pool_closed=old_closed,
                new_pool_created=False,
                recovery_confirmed=False,
                elapsed_ms=max(0, round((monotonic() - started) * 1000)),
                error_code="transport_recovery_cancelled",
                error_message_redacted="transport_recovery_cancelled",
                recovery_attempt=recovery_attempt,
            )
            self._last_recovery_receipt = receipt
            return receipt
        except BaseException as exc:
            self._transport_state = "UNAVAILABLE"
            error_code = _exception_code(exc) or "transport_recovery_failed"
            self._transport_unavailable_code = error_code
            receipt = TransportRecoveryReceipt(
                old_generation=old_generation,
                new_generation=self.pool_generation,
                active_leases_before=active_before,
                active_leases_after=int(self._active_streams),
                old_pool_closed=old_closed,
                new_pool_created=False,
                recovery_confirmed=False,
                elapsed_ms=max(0, round((monotonic() - started) * 1000)),
                error_code=error_code,
                error_message_redacted=error_code,
                recovery_attempt=recovery_attempt,
            )
            self._last_recovery_receipt = receipt
            return receipt
        finally:
            self._recycling_client = None

    async def _acquire_client(
        self,
        *,
        owner_id: str | None = None,
        purpose: str = "request",
    ) -> tuple[object, str, RequestAdmissionReceipt]:
        """Admit one request through a provider-wide FIFO lease queue.

        The old synchronous guard is intentionally retained for compatibility
        callers, but real async requests never fail merely because four other
        owners are active.  They wait in arrival order and are removed
        atomically when their caller is cancelled.  A waiter that wins the
        cancellation/grant race releases the just-granted lease immediately,
        preventing a ghost owner.
        """

        lease_owner = self._lease_owner(owner_id, purpose=purpose)
        loop = asyncio.get_running_loop()
        with self._registry_lock:
            self._raise_if_admission_closed_locked()
            if self._transport_state == "UNAVAILABLE":
                # ``RECYCLING`` owns a live singleflight transition and may
                # legitimately retain FIFO waiters.  ``UNAVAILABLE`` means
                # that transition has already ended without a confirmed pool;
                # leaving a new request queued here gives it no future grant
                # owner.  Surface the stable retryable code so the answer
                # coordinator can retain the logical question in its explicit
                # recovery/intervention state and start the one allowed retry
                # path instead of deadlocking this admission future.
                raise DeepSeekApiUnavailable(
                    "答题连接当前不可用，等待受控恢复。",
                    retryable=True,
                    code=self._transport_unavailable_code or "transport_unavailable",
                )
            if self._owner_is_active_locked(lease_owner):
                raise DeepSeekApiUnavailable(
                    "答题请求所有者 identity 已被占用。",
                    retryable=False,
                    code="lease_owner_conflict",
                )
            # Preserve strict FIFO: once somebody has queued, later requests
            # may not bypass it even if one slot happens to be available.
            if (not self._admission_waiters and self._transport_state == "ACTIVE"
                    and not self._needs_http_client_locked()):
                try:
                    client = self._borrow_active_client_locked(lease_owner)
                except DeepSeekApiUnavailable as exc:
                    if exc.code not in _TEMPORARY_ADMISSION_CODES:
                        raise
                else:
                    receipt = self._admission_receipt_locked(
                        lease_owner,
                        purpose,
                        client,
                        queued=False,
                        started=monotonic(),
                    )
                    return client, lease_owner, receipt

            if len(self._admission_waiters) >= MAX_ADMISSION_WAITERS:
                receipt = RequestAdmissionReceipt(
                    owner_id=lease_owner,
                    purpose=str(purpose or "request")[:32],
                    pool_generation=self.pool_generation,
                    admitted=False,
                    queued=False,
                    wait_ms=0,
                    error_code="admission_queue_full",
                )
                self._record_admission_locked(receipt)
                raise DeepSeekApiUnavailable(
                    "答题服务连接池等待队列已达安全上限；原请求已保留，等待恢复。",
                    retryable=True,
                    code="admission_queue_full",
                )

            future = loop.create_future()
            future.add_done_callback(_consume_future_exception)
            waiter = _AdmissionWaiter(
                owner_id=lease_owner,
                purpose=str(purpose or "request")[:32],
                enqueued_at=monotonic(),
                future=future,
                receipt=RequestAdmissionReceipt(
                    owner_id=lease_owner,
                    purpose=str(purpose or "request")[:32],
                    pool_generation=self.pool_generation,
                    admitted=False,
                    queued=True,
                    wait_ms=0,
                ),
            )
            self._admission_waiters.append(waiter)
            self._grant_admission_waiters_locked()

        granted: object | None = None
        try:
            granted = await asyncio.shield(future)
        except asyncio.CancelledError:
            # The future may already contain a client when cancellation and a
            # grant happen in the same event-loop turn.  Remove the waiter or
            # release that exact client, never both.
            with self._registry_lock:
                removed = False
                try:
                    self._admission_waiters.remove(waiter)
                    removed = True
                except ValueError:
                    pass
                waiter.cancelled = True
                if not removed and future.done() and not future.cancelled():
                    try:
                        granted = future.result()
                    except BaseException:
                        granted = None
                self._grant_admission_waiters_locked()
            if granted is not None:
                self.release_lease(
                    granted,
                    owner_id=lease_owner,
                    response_closed=True,
                    generator_closed=True,
                    # No response or generator exists at admission time.  The
                    # lease is therefore fully released; recording the race as
                    # ``close_error`` would incorrectly mark a known release
                    # uncertain and permanently block transport recovery.
                    close_error="",
                )
            with self._registry_lock:
                self._record_admission_locked(
                    RequestAdmissionReceipt(
                        owner_id=lease_owner,
                        purpose=str(purpose or "request")[:32],
                        pool_generation=self._pool_generations.get(granted, self.pool_generation)
                        if granted is not None else self.pool_generation,
                        admitted=False,
                        queued=True,
                        wait_ms=max(0, round((monotonic() - waiter.enqueued_at) * 1000)),
                        error_code="admission_cancelled",
                    )
                )
            raise
        return granted, lease_owner, self._admission_receipt_for_waiter(waiter)

    def _admission_receipt_for_waiter(
        self, waiter: _AdmissionWaiter,
    ) -> RequestAdmissionReceipt:
        # The grant path stores the final receipt on the waiter without
        # replacing the immutable queued identity visible to diagnostics.
        return waiter.receipt

    def _raise_if_admission_closed_locked(self) -> None:
        closing = self._closing_task
        if closing is not None and not closing.done():
            raise DeepSeekApiUnavailable(
                "答题服务正在关闭连接。", retryable=False, code="client_closing"
            )
        if closing is not None and closing.done():
            try:
                shutdown_error = closing.exception()
            except asyncio.CancelledError:
                shutdown_error = asyncio.CancelledError()
            if shutdown_error is not None:
                # Do not enqueue a new foreground request behind a terminal
                # shutdown failure: there is no safe in-instance recovery task
                # left that can grant it, and a permanently queued caller would
                # violate the retained-question/explicit-intervention contract.
                raise DeepSeekApiUnavailable(
                    "答题服务关闭未确认，当前实例不能再接收请求。",
                    retryable=False,
                    code="shutdown_close_unconfirmed",
                )
            # Retire a successful close at new admission, including the
            # compatibility client that bypasses the HTTPX pool constructor.
            self._closing_task = None

    def _owner_is_active_locked(self, owner_id: str) -> bool:
        return any(
            owners.get(owner_id, 0) > 0
            for owners in self._lease_owner_ids.values()
        ) or owner_id in self._uncertain_release_owners or any(
            waiter.owner_id == owner_id and not waiter.cancelled
            for waiter in self._admission_waiters
        )

    def _registry_consistent_locked(self) -> bool:
        """Check global lease, per-client owners and order as one snapshot."""

        total = 0
        for client, count in self._leases.items():
            if type(count) is not int or count <= 0:
                return False
            owners = self._lease_owner_ids.get(client)
            order = self._lease_order.get(client)
            if not owners or not order:
                return False
            if sum(int(value) for value in owners.values()) != count:
                return False
            if len(order) != count or len(set(order)) != len(order):
                return False
            if set(order) != set(owners):
                return False
            total += count
        for client in set(self._lease_owner_ids) | set(self._lease_order):
            if client not in self._leases:
                return False
        return total == self._active_streams and total <= MAX_CONNECTIONS

    def _needs_http_client_locked(self) -> bool:
        native = self._post_json_override is None or self._stream_events_override is None
        return native and (self._client is None or _client_is_closed(self._client))

    def _pool_creation_revoked_locked(self) -> bool:
        return self._closing_task is not None or (
            self._stop_requested is not None and self._stop_requested())

    def _start_pool_for_waiters_locked(self) -> None:
        if self._pool_build_task is not None or self._unconfirmed_close_job_count() >= 2:
            return
        if self._pool_creation_revoked_locked():
            self._reject_admission_waiters_locked("client_closing")
            return
        task = asyncio.create_task(self._build_pool_for_waiters(), name="deepseek-open-pool")
        self._pool_build_task = task
        task.add_done_callback(_consume_future_exception)

    async def _build_pool_for_waiters(self) -> None:
        """Construct only local transport state off-loop; publish on the registry owner."""
        try:
            try:
                client = await asyncio.to_thread(self._new_httpx_client)
            except Exception:
                # TLS setup can fail before any transport exists. The current
                # FIFO receives a finite outcome unless recovery owns it.
                with self._registry_lock:
                    if self._transport_state == "ACTIVE" and not self._pool_creation_revoked_locked():
                        self._reject_admission_waiters_locked("transport_unavailable", retryable=True)
                return
            with self._registry_lock:
                revoked = self._pool_creation_revoked_locked()
                if (not revoked and self._transport_state == "ACTIVE"
                        and not self._uncertain_release_owners and self._admission_waiters
                        and self._needs_http_client_locked()):
                    self._install_http_client_locked(client)
                    return
            # Native construction cannot be interrupted. The original job
            # closes the result when its last waiter or scene has retired.
            try:
                await asyncio.shield(self._close_job(client))
            except Exception:
                with self._registry_lock:
                    self._transport_state = "UNAVAILABLE"
                    self._transport_unavailable_code = "transport_close_unconfirmed"
                    self._reject_admission_waiters_locked("transport_close_unconfirmed")
                raise
        finally:
            with self._registry_lock:
                self._pool_build_task = None
                self._grant_admission_waiters_locked()

    def _borrow_active_client_locked(self, owner_id: str) -> object:
        # A zero numeric lease is not proof that the native response/generator
        # is gone.  Freeze all new admission until the exact close evidence is
        # confirmed; otherwise a hanging predecessor can coexist with a full
        # successor pool and recreate the original pool_timeout failure.
        if self._uncertain_release_owners:
            raise DeepSeekApiUnavailable(
                "答题服务上一个请求的资源关闭尚未确认。",
                retryable=True,
                code="lease_release_unconfirmed",
            )
        if self._transport_state not in {"ACTIVE", "RECYCLING"}:
            raise DeepSeekApiUnavailable(
                "答题服务正在回收旧连接。",
                retryable=True,
                code="transport_recycling",
            )
        if self._transport_state == "RECYCLING":
            # Only a direct injected client that is not known to the
            # production generation registry may use this branch. Native
            # callers are held in the FIFO queue until the old generation is
            # closed and the recovery receipt is confirmed.
            client = self._client
            if (
                client is None
                or client is self._recycling_client
                or client in self._pool_generations
            ):
                raise DeepSeekApiUnavailable(
                    "答题服务正在回收旧连接。",
                    retryable=True,
                    code="transport_recycling",
                )
            self._compatibility_clients.add(client)
            return self._lease_client_locked(client, owner_id)
        if self._active_streams >= MAX_CONNECTIONS:
            raise DeepSeekApiUnavailable(
                "答题服务全局活动请求已达上限。",
                retryable=True,
                code="lease_limit",
            )
        if (
            self._post_json_override is not None
            and self._stream_events_override is not None
        ):
            client = self._compatibility_client
            if client is None or client.is_closed:
                client = _CompatibilityClient()
                self._compatibility_client = client
        else:
            client = self._client
            if client is None or _client_is_closed(client):
                raise DeepSeekApiUnavailable(
                    "答题服务本地连接池正在准备。", retryable=True, code="transport_recycling",
                )
        return self._lease_client_locked(client, owner_id)

    def _lease_client_locked(self, client: object, owner_id: str) -> object:
        if client not in self._pool_generations:
            self._pool_generation = max(self._pool_generation, 0) + 1
            self._pool_generations[client] = self._pool_generation  # type: ignore[index]
        count = self._leases.get(client, 0)
        if count >= MAX_CONNECTIONS or self._active_streams >= MAX_CONNECTIONS:
            raise DeepSeekApiUnavailable(
                "答题服务全局活动请求已达上限。",
                retryable=True,
                code="lease_limit",
            )
        owners = self._lease_owner_ids.setdefault(client, {})
        if owners.get(owner_id, 0):
            raise DeepSeekApiUnavailable(
                "答题请求所有者 identity 已被占用。",
                retryable=False,
                code="lease_owner_conflict",
            )
        order = self._lease_order.setdefault(client, [])
        if owner_id in order:
            raise DeepSeekApiUnavailable(
                "答题服务连接租约 owner registry 不一致。",
                retryable=False,
                code="lease_registry_inconsistent",
            )
        self._leases[client] = count + 1
        owners[owner_id] = 1
        order.append(owner_id)
        idle = self._idle.setdefault(client, asyncio.Event())
        idle.clear()
        self._active_streams += 1
        return client

    def _record_admission_locked(self, receipt: RequestAdmissionReceipt) -> None:
        self._admission_receipts.append(receipt)
        del self._admission_receipts[:-128]

    def _record_lease_release_locked(self, receipt: LeaseReleaseReceipt) -> None:
        """Record every receipt while holding the registry lock."""

        self._last_lease_release_receipt = receipt
        self._lease_release_receipts.append(receipt)
        del self._lease_release_receipts[:-LEASE_RELEASE_RECEIPT_HISTORY_LIMIT]

    def _admission_receipt_locked(
        self,
        owner_id: str,
        purpose: str,
        client: object,
        *,
        queued: bool,
        started: float,
    ) -> RequestAdmissionReceipt:
        receipt = RequestAdmissionReceipt(
            owner_id=owner_id,
            purpose=str(purpose or "request")[:32],
            pool_generation=int(self._pool_generations.get(client, self.pool_generation)),
            admitted=True,
            queued=queued,
            wait_ms=max(0, round((monotonic() - started) * 1000)),
        )
        self._record_admission_locked(receipt)
        return receipt

    def _grant_admission_waiters_locked(self) -> None:
        """Grant only the head waiter while transport is ACTIVE."""

        while self._admission_waiters:
            waiter = self._admission_waiters[0]
            if waiter.cancelled or waiter.future.cancelled():
                self._admission_waiters.pop(0)
                continue
            if self._closing_task is not None and not self._closing_task.done():
                return
            if self._transport_state == "UNAVAILABLE":
                # UNAVAILABLE is a recovery barrier, not a question-rejection
                # result. Keep the waiter at the head of the FIFO until an
                # explicit recovery confirms a successor, or until aclose()
                # / caller cancellation owns the final rejection.
                return
            if self._uncertain_release_owners:
                # The queued request is retained.  confirm_uncertain_release
                # calls this method again after the native close evidence is
                # available, so no polling task or dropped question is needed.
                return
            if self._transport_state not in {"ACTIVE", "RECYCLING"}:
                return
            if self._transport_state == "RECYCLING":
                compatibility_client = self._client
                if (
                    compatibility_client is None
                    or compatibility_client is self._recycling_client
                    or compatibility_client in self._pool_generations
                ):
                    return
            if self._active_streams >= MAX_CONNECTIONS:
                return
            if self._transport_state == "ACTIVE" and self._needs_http_client_locked():
                self._start_pool_for_waiters_locked()
                return
            try:
                client = self._borrow_active_client_locked(waiter.owner_id)
            except DeepSeekApiUnavailable as exc:
                if exc.code in _TEMPORARY_ADMISSION_CODES:
                    return
                self._admission_waiters.pop(0)
                waiter.receipt = replace(
                    waiter.receipt,
                    error_code=exc.code,
                    wait_ms=max(0, round((monotonic() - waiter.enqueued_at) * 1000)),
                )
                self._record_admission_locked(waiter.receipt)
                waiter.future.set_exception(exc)
                continue
            self._admission_waiters.pop(0)
            waiter.receipt = replace(
                waiter.receipt,
                pool_generation=int(self._pool_generations.get(client, self.pool_generation)),
                admitted=True,
                wait_ms=max(0, round((monotonic() - waiter.enqueued_at) * 1000)),
            )
            self._record_admission_locked(waiter.receipt)
            waiter.future.set_result(client)

    def _reject_admission_waiters_locked(self, error_code: str, *, retryable: bool = False) -> None:
        code = str(error_code or "transport_unavailable")[:64]
        pending = tuple(self._admission_waiters)
        self._admission_waiters.clear()
        for waiter in pending:
            waiter.cancelled = True
            waiter.receipt = replace(
                waiter.receipt,
                error_code=code,
                wait_ms=max(0, round((monotonic() - waiter.enqueued_at) * 1000)),
            )
            self._record_admission_locked(waiter.receipt)
            if not waiter.future.done():
                waiter.future.set_exception(
                    DeepSeekApiUnavailable(
                        "答题请求未能进入连接池。",
                        retryable=retryable,
                        code=code,
                    )
                )

    def _borrow_client(self, *, owner_id: str | None = None) -> httpx.AsyncClient:
        """Lease one concrete pool so recycling cannot close an active stream.

        Leases are per client because a retired pool may still drain while a
        retry creates its successor. The cap is a fail-closed concurrency
        guard, not a throughput target.
        """
        # Direct _client injection is a documented test seam retained for
        # MockTransport tests.  It is not used by the production composition
        # root and is allowed to model an externally supplied successor while
        # an old pool drains.
        with self._registry_lock:
            # Keep the historical direct-injection seam usable for tests that
            # model a successor manually during a recycle.  Real async
            # requests use _acquire_client and are hard-blocked until recovery
            # has confirmed the old generation is closed.
            if (
                self._transport_state == "RECYCLING"
                and self._client is not None
                and self._client is not self._recycling_client
                and self._client not in self._pool_generations
            ):
                client = self._client
                self._compatibility_clients.add(client)
            else:
                client = self._http_client()
            lease_owner = self._lease_owner(owner_id, purpose="request")
            return self._lease_client_locked(client, lease_owner)  # type: ignore[return-value]

    def _release_client(
        self,
        client: object,
        *,
        owner_id: str = "",
        response_closed: bool = True,
        generator_closed: bool = True,
        close_error: str = "",
    ) -> LeaseReleaseReceipt:
        with self._registry_lock:
            count = self._leases.get(client, 0)
            if count <= 0:
                # Do not silently clamp a double release.  It corrupts the
                # relationship between active streams and pool retirement and
                # can make a later request appear to have capacity while an
                # old response is still alive.
                raise DeepSeekApiUnavailable(
                    '答题服务连接租约释放不匹配。',
                    retryable=False,
                    code='lease_double_release',
                )
            owners = self._lease_owner_ids.get(client, {})
            order = self._lease_order.get(client, [])
            requested_owner = str(owner_id or "").strip()
            if requested_owner:
                lease_owner = requested_owner
            elif order:
                # Private compatibility seams historically released a client
                # without carrying its generated owner id. Keep that seam
                # deterministic while all application calls pass explicit ids.
                lease_owner = order[0]
            else:
                raise DeepSeekApiUnavailable(
                    '答题服务连接租约 owner registry 不一致。',
                    retryable=False,
                    code='lease_registry_inconsistent',
                )
            if owners.get(lease_owner, 0) <= 0 or order.count(lease_owner) != 1:
                raise DeepSeekApiUnavailable(
                    '答题服务连接租约 owner 不匹配。',
                    retryable=False,
                    code='lease_owner_mismatch',
                )
            if self._active_streams <= 0:
                raise DeepSeekApiUnavailable(
                    '答题服务全局租约计数不一致。',
                    retryable=False,
                    code='lease_registry_inconsistent',
                )
            # Validate every related structure before changing any of them.
            # A malformed registry therefore fails closed without producing a
            # half-released client.
            if sum(int(value) for value in owners.values()) != count:
                raise DeepSeekApiUnavailable(
                    '答题服务连接租约计数与 owner registry 不一致。',
                    retryable=False,
                    code='lease_registry_inconsistent',
                )
            remaining = count - 1
            owners.pop(lease_owner, None)
            order.remove(lease_owner)
            if remaining:
                self._leases[client] = remaining
            else:
                self._leases.pop(client, None)
            self._active_streams -= 1
            if not owners:
                self._lease_owner_ids.pop(client, None)
            if not order:
                self._lease_order.pop(client, None)
            idle = self._idle.get(client)
            if remaining == 0 and idle is not None:
                idle.set()
            receipt = LeaseReleaseReceipt(
                owner_id=lease_owner,
                pool_generation=int(self._pool_generations.get(client, 0)),
                response_closed=bool(response_closed),
                generator_closed=bool(generator_closed),
                lease_released=True,
                active_leases_after=int(self._active_streams),
                close_error=str(close_error or "")[:256],
            )
            self._record_lease_release_locked(receipt)
            if (
                not receipt.response_closed
                or not receipt.generator_closed
                or bool(receipt.close_error)
            ):
                self._uncertain_release_owners[lease_owner] = receipt
                self._uncertain_release_clients[lease_owner] = client
            else:
                self._uncertain_release_owners.pop(lease_owner, None)
                self._uncertain_release_clients.pop(lease_owner, None)
            self._grant_admission_waiters_locked()
            return receipt

    def release_lease(
        self,
        client: object,
        *,
        owner_id: str = "",
        response_closed: bool = True,
        generator_closed: bool = True,
        close_error: str = "",
    ) -> LeaseReleaseReceipt:
        """Idempotent internal release used by response/generator finally blocks."""

        try:
            return self._release_client(
                client,
                owner_id=owner_id,
                response_closed=response_closed,
                generator_closed=generator_closed,
                close_error=close_error,
            )
        except DeepSeekApiUnavailable as exc:
            if exc.code not in {
                "lease_double_release",
                "lease_owner_mismatch",
                "lease_registry_inconsistent",
            }:
                raise
            receipt = LeaseReleaseReceipt(
                owner_id=str(owner_id or "anonymous"),
                pool_generation=int(self._pool_generations.get(client, 0)),
                response_closed=bool(response_closed),
                generator_closed=bool(generator_closed),
                lease_released=False,
                active_leases_after=int(self._active_streams),
                close_error=str(close_error or exc.code)[:256],
                already_released=exc.code == "lease_double_release",
            )
            with self._registry_lock:
                self._record_lease_release_locked(receipt)
            return receipt

    def confirm_uncertain_release(
        self,
        owner_id: str,
        *,
        pool_generation: int,
        response_closed: bool,
        generator_closed: bool,
        client_closed: bool | None = None,
    ) -> LeaseReleaseReceipt:
        """Confirm a previously uncertain close without changing lease counts.

        Numeric lease zero is intentionally insufficient evidence. The caller
        must identify the same owner and pool generation and provide explicit
        response/generator close evidence. A shared pool normally remains open,
        so ``client_closed`` is optional; when supplied, ``False`` keeps the
        owner uncertain and blocks recovery.
        """

        requested = str(owner_id or "").strip()[:_MAX_TRANSPORT_OWNER_LENGTH]
        with self._registry_lock:
            previous = self._uncertain_release_owners.get(requested)
            if previous is None:
                receipt = LeaseReleaseReceipt(
                    owner_id=requested or "anonymous",
                    pool_generation=int(pool_generation or 0),
                    response_closed=bool(response_closed),
                    generator_closed=bool(generator_closed),
                    lease_released=False,
                    active_leases_after=int(self._active_streams),
                    close_error="lease_release_not_uncertain",
                    already_released=True,
                )
                self._record_lease_release_locked(receipt)
                return receipt
            if int(pool_generation) != int(previous.pool_generation):
                receipt = replace(
                    previous,
                    response_closed=bool(response_closed),
                    generator_closed=bool(generator_closed),
                    lease_released=False,
                    active_leases_after=int(self._active_streams),
                    close_error="lease_generation_mismatch",
                    already_released=True,
                )
                self._record_lease_release_locked(receipt)
                return receipt
            # A shared pool is expected to remain open while an individual
            # response closes. Only an explicitly supplied client flag is
            # considered a client-close assertion.
            observed_client_closed = client_closed
            if (
                not response_closed
                or not generator_closed
                or observed_client_closed is False
            ):
                receipt = replace(
                    previous,
                    response_closed=bool(response_closed),
                    generator_closed=bool(generator_closed),
                    lease_released=False,
                    active_leases_after=int(self._active_streams),
                    close_error=(
                        "client_close_unconfirmed"
                        if observed_client_closed is False
                        else "resource_close_unconfirmed"
                    ),
                    already_released=True,
                )
                self._uncertain_release_owners[requested] = receipt
                self._record_lease_release_locked(receipt)
                return receipt
            receipt = replace(
                previous,
                response_closed=True,
                generator_closed=True,
                lease_released=True,
                active_leases_after=int(self._active_streams),
                close_error="",
                already_released=True,
            )
            self._uncertain_release_owners.pop(requested, None)
            self._uncertain_release_clients.pop(requested, None)
            self._record_lease_release_locked(receipt)
            self._grant_admission_waiters_locked()
            return receipt

    def _unconfirmed_close_job_count(self) -> int:
        """Count live or failed owners; completed successful history is evidence."""
        with self._registry_lock:
            return sum(
                not job.done() or job.cancelled() or job.exception() is not None
                for job in tuple(self._close_jobs.values())
            )

    def _close_job(self, client: object) -> asyncio.Task:
        """Reuse the original close task for the lifetime of its concrete client."""
        async def close_when_idle():
            with self._registry_lock:
                lease_count = self._leases.get(client, 0)
                idle = self._idle.get(client)
            if lease_count:
                if idle is None:
                    raise RuntimeError("lease_registry_inconsistent")
                await idle.wait()
            # A pre-set HTTPX flag without this client's original task is not
            # proof that the original transport close returned successfully.
            if _client_is_closed(client):
                raise RuntimeError("transport_close_unconfirmed")
            await client.aclose()
            if not _client_is_closed(client):
                raise RuntimeError("transport_close_unconfirmed")
            with self._registry_lock:
                if self._leases.get(client, 0):
                    raise RuntimeError("transport_close_with_active_lease")
                self._leases.pop(client, None)
                self._idle.pop(client, None)
                self._lease_owner_ids.pop(client, None)
                self._lease_order.pop(client, None)
                self._compatibility_clients.discard(client)

        with self._registry_lock:
            existing = self._close_jobs.get(client)
            if existing is not None:
                return existing
            if self._unconfirmed_close_job_count() >= 2:
                raise DeepSeekApiUnavailable(
                    "答题服务旧连接关闭未确认。", retryable=False,
                    code="retired_pool_limit",
                )
            # The existing idle registry owns an unconfirmed retired client,
            # including cancellation after its exception has been consumed.
            # Successful original close removes this strong key above; the
            # two weak registries retain only externally-live client evidence.
            if not self._leases.get(client, 0):
                self._idle.setdefault(client, asyncio.Event())
            task = asyncio.create_task(close_when_idle(), name='deepseek-retire-pool')
            self._close_jobs[client] = task

        def finished(done):
            # Do not capture client here. A completed successful coroutine has
            # no live frame, so the weak key can expire when its client does.
            if not done.cancelled():
                done.exception()
        task.add_done_callback(finished)
        return task

    def _http_client(self) -> httpx.AsyncClient:
        if self._closing_task is not None and self._closing_task.done():
            self._closing_task.result()
            self._closing_task = None
        if self._closing_task is not None and not self._closing_task.done():
            raise DeepSeekApiUnavailable('答题服务正在关闭连接。', code='client_closing')
        if self._transport_state == "UNAVAILABLE":
            raise DeepSeekApiUnavailable(
                '答题连接当前不可用，恢复未确认。',
                retryable=False,
                code=self._transport_unavailable_code or 'transport_unavailable',
            )
        client = self._client
        if self._transport_state == "RECYCLING":
            if client is self._recycling_client or client is None:
                raise DeepSeekApiUnavailable(
                    '答题服务正在回收旧连接。',
                    retryable=True,
                    code=('retired_pool_limit' if client is self._recycling_client
                          else 'transport_recycling'),
                )
            # A caller that explicitly injected a new client is a compatibility
            # seam for offline tests. Production never reaches this branch.
            if client in self._pool_generations:
                raise DeepSeekApiUnavailable(
                    '答题服务正在回收旧连接。',
                    retryable=True,
                    # The caller has already supplied/borrowed a successor
                    # while the current recycle job is still draining the
                    # retired pool.  It must not be mistaken for an active
                    # production generation: accepting another lease here
                    # would let compatibility callers bypass the retirement
                    # gate and would make the next pool-timeout retry stack a
                    # third owner.  Keep the stable retirement-limit code for
                    # both the old pool and an already-known successor.
                    code='retired_pool_limit',
                )
        if self._recycling_client is not None and client is self._recycling_client:
            raise DeepSeekApiUnavailable(
                '答题服务旧连接正在回收。', retryable=True, code='retired_pool_limit'
            )
        if client is not None and not _client_is_closed(client):
            return client
        if self._unconfirmed_close_job_count() >= 2:
            raise DeepSeekApiUnavailable('答题服务正在回收旧连接，请稍后重试。', retryable=True, code='retired_pool_limit')
        if self._pool_build_task is not None:
            raise DeepSeekApiUnavailable(
                "答题服务本地连接池正在准备。", retryable=True, code="transport_recycling",
            )
        client = self._new_httpx_client()
        self._install_http_client_locked(client)
        return client

    def _new_httpx_client(self) -> httpx.AsyncClient:
        """Build a detached, unbound client without mutating pool ownership."""
        timeout = httpx.Timeout(
            connect=min(CONNECT_TIMEOUT_SECONDS, self.timeout_seconds),
            # The controller gives a stream a visible notice around the
            # three-second ideal target and fails the first-content attempt at
            # ten seconds.  The HTTP read timeout is deliberately longer so
            # the application-level first-content deadline remains the source
            # of truth for a stalled stream.
            read=max(IDLE_TIMEOUT_SECONDS, self.timeout_seconds) if self._compatible else IDLE_TIMEOUT_SECONDS,
            write=min(8.0, self.timeout_seconds),
            # Pool contention is an internal lifecycle failure, not a user
            # visible five-second first-token budget.  Keep it below the
            # 15-second first-token policy and report it separately.
            pool=min(8.0, self.timeout_seconds),
        )
        return httpx.AsyncClient(
            timeout=timeout,
            # The product permits one interactive answer at a time.  Four
            # connections cover the normal answer plus a short-lived old/new
            # revision and startup/recovery overlap.  This is a bounded
            # contention margin, not a throughput target; response-close and
            # connection-release failures must still be diagnosed separately
            # instead of being hidden by a larger pool.
            limits=httpx.Limits(
                max_connections=MAX_CONNECTIONS,
                max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS,
            ),
            follow_redirects=False,
            trust_env=True,
        )

    def _install_http_client_locked(self, client: httpx.AsyncClient) -> None:
        self._pool_generation += 1
        self._pool_generations[client] = self._pool_generation
        self._client = client

    def _lease_owner(self, owner_id: str | None, *, purpose: str) -> str:
        value = str(owner_id or "").strip()
        if value:
            return value[:_MAX_TRANSPORT_OWNER_LENGTH]
        self._lease_sequence += 1
        return f"purpose={purpose};request=anonymous-{self._lease_sequence}"

    def _url(self, path: str) -> str:
        if self._compatible and path != "/chat/completions":
            raise DeepSeekApiUnavailable("所选服务仅用于答题请求。", code="provider_failed")
        return f"{self.base_url}/{path.lstrip('/')}"

    @staticmethod
    def _headers(key: str) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    def _validated_key(self) -> str:
        try:
            key = self._key_getter().strip()
        except DeepSeekKeyStoreError:
            raise DeepSeekApiUnavailable(
                "已保存的答题服务密钥无法读取。", code="key_read_failed",
            ) from None
        if not key:
            raise DeepSeekApiUnavailable(
                "未配置当前答题服务的密钥。", code="key_missing"
            )
        return key


_PENDING_CLEANUP_TASKS: set[asyncio.Task] = set()
_TASK_AFFINE_CLOSERS: set[asyncio.Task] = set()


def task_affine_cleanup_in_progress(task: asyncio.Task) -> bool:
    """Whether the original request task is already closing a native resource."""
    return task in _TASK_AFFINE_CLOSERS


def cancel_open_request_task(task: asyncio.Task | None, *, message: str | None = None) -> bool:
    """Interrupt request work only before its original task starts native close."""
    if (task is None or task.done() or task.cancelling()
            or task_affine_cleanup_in_progress(task)):
        return False
    return task.cancel(message)


def _track_cleanup_task(
    task: asyncio.Task,
    task_registry: set[asyncio.Task] | None = None,
) -> None:
    """Keep timed-out close work observable until it actually settles."""

    _PENDING_CLEANUP_TASKS.add(task)
    if task_registry is not None:
        task_registry.add(task)

    def finished(done: asyncio.Task) -> None:
        _PENDING_CLEANUP_TASKS.discard(done)
        if task_registry is not None:
            task_registry.discard(done)
        try:
            done.exception()
        except BaseException:
            # Consume late close failures. The synchronous caller already has
            # the bounded receipt; retaining the task exception would create a
            # second unobserved failure during event-loop shutdown.
            return

    task.add_done_callback(finished)


async def _as_async_events(
    value: object,
    *,
    cleanup_timeout_seconds: float | None = None,
    cleanup_task_registry: set[asyncio.Task] | None = None,
) -> AsyncIterator[object]:
    if hasattr(value, "__aiter__"):
        iterator = value.__aiter__()  # type: ignore[union-attr]
        primary_error: BaseException | None = None
        emitted = False
        try:
            while True:
                try:
                    item = await anext(iterator)
                    emitted = True
                    yield item
                except StopAsyncIteration:
                    break
        except GeneratorExit:
            # Explicit consumer close is normal.  The outer stream owner will
            # still record any close failure from the finally block; do not
            # turn the protocol signal into a transport error.
            primary_error = None
        except BaseException as exc:
            primary_error = exc
        finally:
            outcome = await _close_async_resource(
                iterator,
                timeout_seconds=cleanup_timeout_seconds,
                task_registry=cleanup_task_registry,
                task_affine=False,
            )
            cleanup_errors: list[tuple[str, BaseException]] = []
            if outcome.error is not None:
                cleanup_errors.append(("generator", outcome.error))
            if primary_error is None and outcome.caller_cancelled is not None:
                primary_error = outcome.caller_cancelled
            if primary_error is not None:
                # An injected adapter can raise a native HTTPX exception just
                # like the real transport.  Classify it before wrapping a
                # generator-close failure so the stable primary code (most
                # importantly ``pool_timeout``) survives combined errors.
                primary_error = _classify_native_error(
                    primary_error,
                    stream=True,
                    emitted=emitted,
                )
            primary_error = _merge_cleanup_error(primary_error, cleanup_errors)
        if primary_error is not None:
            raise primary_error
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield item
        return
    raise DeepSeekApiUnavailable("测试传输未返回可迭代的答题服务事件流。")


def _require_identity_encoding(response: httpx.Response) -> None:
    """Reject encoded success bodies before HTTPX creates a decoder or reads.

    Missing Content-Encoding means identity. Only one explicit identity token
    is accepted; combined/duplicate/empty/unknown encodings fail closed. Call
    after HTTP status classification so error bodies never need decoding.
    """
    encoding = response.headers.get('content-encoding')
    if encoding is not None and encoding.strip(' \t').lower() != 'identity':
        raise DeepSeekApiUnavailable(
            '答题服务未遵守 identity 响应编码要求，已拒绝读取正文。',
            retryable=False, code='unsupported_content_encoding',
        )


def _retryable_http_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def _http_error_message(status: int) -> str:
    if status in {401, 403}:
        return "答题服务拒绝请求，请检查密钥是否有效并已获授权。"
    if status == 402:
        return "答题服务账户余额或计费状态不可用，已拒绝本次请求。"
    if status == 429:
        return "答题服务当前限流，本次请求未完成。"
    if status >= 500:
        return "答题服务暂时不可用，本次请求未完成。"
    return f"答题服务请求被拒绝（HTTP {status}）。"


def _safe_owner_part(value: str) -> str:
    """Preserve short owner tokens and digest fields that need escaping."""

    if (len(value) <= _MAX_OWNER_PART_LENGTH and _OWNER_TOKEN.fullmatch(value) is not None
            and not value.startswith("sha256:")):
        return value
    # Lossy substitutions and truncation can alias a real token. Reserve the
    # digest prefix so a literal identifier cannot impersonate the encoding.
    return "sha256:" + sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def _client_is_closed(client: object) -> bool:
    """Read an HTTPX/test-client close flag without assuming a concrete type."""

    return bool(getattr(client, "is_closed", False))


def _exception_code(error: BaseException) -> str:
    code = str(getattr(error, "code", "") or "").strip()
    if code:
        return code[:64]
    # Internal lifecycle failures are intentionally represented by stable
    # markers so recovery receipts remain comparable across client
    # implementations.  Arbitrary errors still fall back to their bounded
    # class name, but these markers must not be erased.
    marker = str(error).strip()
    if marker in {
        "lease_registry_inconsistent",
        "transport_close_unconfirmed",
        "transport_close_with_active_lease",
        "resource_close_unconfirmed",
        "lease_release_unconfirmed",
        "response_close_unconfirmed",
    }:
        return marker[:64]
    return type(error).__name__[:64]


def _format_cleanup_errors(errors: Sequence[tuple[str, BaseException]]) -> str:
    if not errors:
        return ""
    return ";".join(
        f"{stage}:{_exception_code(error)}" for stage, error in errors
    )[:256]


def _remove_cleanup_stage_error(close_error: str, stage: str) -> str:
    """Remove only one stage's stable cleanup marker from a receipt."""

    prefix = f"{str(stage or 'resource')[:32]}:"
    parts = [part.strip() for part in str(close_error or "").split(";") if part.strip()]
    return ";".join(part for part in parts if not part.startswith(prefix))[:256]


def _cleanup_stage_error(close_error: str, stage: str) -> str | None:
    prefix = f"{str(stage or 'resource')[:32]}:"
    for part in (item.strip() for item in str(close_error or "").split(";")):
        if part.startswith(prefix):
            return part[len(prefix) :].strip() or "resource_close_unconfirmed"
    return None


def _replace_cleanup_stage_error(close_error: str, stage: str, marker: str) -> str:
    """Replace one stage marker while preserving evidence from other stages."""

    remaining = _remove_cleanup_stage_error(close_error, stage)
    value = f"{str(stage or 'resource')[:32]}:{str(marker or 'cleanup_failed')[:64]}"
    return ";".join(part for part in (remaining, value) if part)[:256]


def _merge_cleanup_error(
    primary: BaseException | None,
    errors: Sequence[tuple[str, BaseException]],
) -> BaseException | None:
    if not errors:
        return primary
    if isinstance(primary, DeepSeekTransportCleanupError):
        # A response close can fail after the body iterator close already
        # produced a cleanup error. Preserve both stages instead of silently
        # returning the first wrapper and losing the second receipt.
        extra = tuple(item for item in errors if item not in primary.cleanup_errors)
        if not extra:
            return primary
        return DeepSeekTransportCleanupError(primary.primary_error, (*primary.cleanup_errors, *extra))
    if isinstance(primary, (asyncio.CancelledError, GeneratorExit)):
        # Preserve cancellation/close semantics for the caller. The lease
        # receipt remains the authoritative evidence for the cleanup errors.
        try:
            retained = tuple(getattr(primary, "cleanup_errors", ()))
            primary.cleanup_errors = retained + tuple(item for item in errors if item not in retained)
        except Exception:
            pass
        return primary
    return DeepSeekTransportCleanupError(primary, tuple(errors))


def _classify_native_error(
    error: BaseException, *, stream: bool, emitted: bool = False,
) -> BaseException:
    """Map native HTTP errors while retaining cancellation and safe causes."""

    if isinstance(error, (asyncio.CancelledError, DeepSeekApiUnavailable)):
        return error
    if isinstance(error, httpx.PoolTimeout):
        return DeepSeekApiUnavailable(
            "答题服务连接池等待超时，正在回收旧连接。",
            retryable=True,
            code="pool_timeout",
        )
    if isinstance(error, TimeoutError):
        return DeepSeekApiUnavailable(
            '答题请求总时限已到。', retryable=True, code='request_timeout'
        )
    if isinstance(error, httpx.ConnectTimeout):
        return DeepSeekApiUnavailable(
            "答题服务连接超时。", retryable=True, code="connect_timeout"
        )
    if isinstance(error, httpx.ReadTimeout):
        return DeepSeekApiUnavailable(
            "答题服务首字或流式读取超时。" if stream else "答题服务响应超时。",
            retryable=True,
            code="read_timeout",
        )
    if isinstance(error, httpx.HTTPError):
        if stream and emitted:
            return DeepSeekApiUnavailable(
                "答题服务流式连接中断。",
                retryable=True,
                code="stream_network_error",
            )
        return DeepSeekApiUnavailable(
            "答题服务流式请求失败。" if stream else "答题服务网络请求失败。",
            retryable=True,
            code="network_error",
        )
    # A custom/native stream may raise a non-HTTP exception while it is
    # unwinding (for example a platform adapter's close error). Do not leak its
    # message or type through the provider boundary; keep it retryable but
    # distinguish it from PoolTimeout and HTTP classification.
    if stream:
        return DeepSeekApiUnavailable(
            "答题服务流式请求失败。", retryable=True, code="stream_error"
        )
    return DeepSeekApiUnavailable(
        "答题服务网络请求失败。", retryable=True, code="network_error"
    )


async def _await_cleanup(
    awaitable: object,
    *,
    timeout_seconds: float | None = None,
    deadline: float | None = None,
    task_registry: set[asyncio.Task] | None = None,
) -> _CleanupOutcome:
    """Wait for cleanup with a hard bound while preserving caller cancellation.

    The close task is shielded from cancellation of its caller. If it does not
    settle before the deadline, it is cancelled once and remains in an
    explicit registry until it really finishes. The caller receives a stable
    ``resource_close_timeout`` error immediately, and the associated lease is
    marked uncertain instead of being reused by a successor pool.
    """

    try:
        task = asyncio.ensure_future(awaitable)  # type: ignore[arg-type]
    except (TypeError, RuntimeError) as exc:
        return _CleanupOutcome(error=exc)
    _track_cleanup_task(task, task_registry)

    configured_timeout = (
        CLEANUP_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    )
    try:
        configured_timeout = float(configured_timeout)
    except (TypeError, ValueError):
        configured_timeout = 0.0
    if (
        isinstance(configured_timeout, bool)
        or not math.isfinite(configured_timeout)
        or configured_timeout <= 0
    ):
        if not task.done():
            task.cancel()
        return _CleanupOutcome(
            error=RuntimeError("invalid_cleanup_timeout"),
            task_pending=not task.done(),
            task=task,
        )

    loop = asyncio.get_running_loop()
    cleanup_deadline = (
        loop.time() + configured_timeout if deadline is None else float(deadline)
    )
    caller_cancelled: BaseException | None = None
    while not task.done():
        remaining = cleanup_deadline - loop.time()
        if remaining <= 0:
            if not task.done():
                task.cancel()
            return _CleanupOutcome(
                error=DeepSeekCleanupTimeoutError(
                    "答题服务资源关闭超出有界等待时间。"
                ),
                caller_cancelled=caller_cancelled,
                timed_out=True,
                task_pending=not task.done(),
                task=task,
            )
        try:
            # asyncio.wait never cancels this child. Only the owner's own
            # cancellation can interrupt the wait, even when the child also
            # finishes in the same loop turn. Read child failures below.
            await asyncio.wait((task,), timeout=remaining)
        except asyncio.CancelledError as exc:
            caller_cancelled = caller_cancelled or exc
        except BaseException as exc:
            # If the child finished at the same time, task.result() below is
            # authoritative. Otherwise preserve an unexpected waiter error.
            if task.done():
                continue
            return _CleanupOutcome(error=exc, caller_cancelled=caller_cancelled, task=task)
    try:
        task.result()
    except TimeoutError:
        return _CleanupOutcome(
            error=DeepSeekCleanupTimeoutError("答题服务资源关闭超出有界等待时间。"),
            caller_cancelled=caller_cancelled, timed_out=True, task=task,
        )
    except BaseException as exc:
        return _CleanupOutcome(error=exc, caller_cancelled=caller_cancelled, task=task)
    return _CleanupOutcome(caller_cancelled=caller_cancelled, task=task)


async def _close_async_resource(
    resource: object,
    *,
    method: str = "aclose",
    args: tuple[object, ...] = (),
    timeout_seconds: float | None = None,
    deadline: float | None = None,
    task_registry: set[asyncio.Task] | None = None,
    cleanup_tracker: _CleanupTracker | None = None,
    cleanup_stage: str | None = None,
    task_affine: bool = False,
) -> _CleanupOutcome:
    closer = getattr(resource, method, None)
    if closer is None:
        return _CleanupOutcome()
    try:
        result = closer(*args)
    except BaseException as exc:
        return _CleanupOutcome(error=exc)
    if not inspect.isawaitable(result):
        return _CleanupOutcome()
    if task_affine:
        # HTTPX/AnyIO response streams enter a cancel scope while reading.
        # Its __aexit__ and generator close must execute in that same task;
        # _await_cleanup creates a new task and made real streams fail close
        # even after their answer was committed. The request owner remains
        # registered while this cooperative bounded close runs.
        configured_timeout = (
            CLEANUP_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        task = asyncio.current_task()
        outer_close = task is not None and task not in _TASK_AFFINE_CLOSERS
        if outer_close:
            _TASK_AFFINE_CLOSERS.add(task)
        try:
            remaining = float(configured_timeout)
            if deadline is not None:
                remaining = min(remaining, float(deadline) - asyncio.get_running_loop().time())
            if isinstance(configured_timeout, bool) or not math.isfinite(remaining) or remaining <= 0:
                raise ValueError("invalid_cleanup_timeout")
            async with asyncio.timeout(remaining):
                await result
            outcome = _CleanupOutcome()
        except TimeoutError:
            outcome = _CleanupOutcome(
                error=DeepSeekCleanupTimeoutError("答题服务资源关闭超出有界等待时间。"),
                timed_out=True,
            )
        except asyncio.CancelledError as exc:
            outcome = _CleanupOutcome(
                error=DeepSeekCleanupTimeoutError("答题服务资源关闭被中断。"),
                caller_cancelled=exc,
            )
        except BaseException as exc:
            outcome = _CleanupOutcome(error=exc)
        finally:
            if outer_close:
                _TASK_AFFINE_CLOSERS.remove(task)
    else:
        outcome = await _await_cleanup(
            result,
            timeout_seconds=timeout_seconds,
            deadline=deadline,
            task_registry=task_registry,
        )
    # A successful outer generator close cannot settle an inner close that
    # already failed in the same stage. Only outstanding original tasks bind.
    if cleanup_tracker is not None and outcome.task_pending and outcome.task is not None and cleanup_stage:
        cleanup_tracker.pending_tasks.append(
            (cleanup_stage, outcome.task, None)
        )
    return outcome


def _validated_first_content_timeout(value: float | None) -> float:
    """Validate local deadline input before a transport owner is admitted."""
    timeout = FIRST_CONTENT_TIMEOUT_SECONDS if value is None else float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("首内容超时必须是有限正数。")
    return timeout


def _validated_idle_timeout(value: float | None) -> float:
    """Validate the useful-body idle deadline before a transport owner starts."""
    timeout = IDLE_TIMEOUT_SECONDS if value is None else float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("流式空闲期限必须是有限正数。")
    return timeout


class _ResponseBudget:
    """Absolute request and useful-body deadlines; heartbeats do not renew them."""

    def __init__(
        self,
        deadline: float | None = None,
        *,
        first_content_timeout_seconds: float | None = None,
        idle_timeout_seconds: float | None = None,
    ) -> None:
        now = monotonic()
        self.deadline = now + MAX_REQUEST_LIFETIME_SECONDS if deadline is None else deadline
        self.first_content_timeout_seconds = _validated_first_content_timeout(first_content_timeout_seconds)
        self.idle_timeout_seconds = _validated_idle_timeout(idle_timeout_seconds)
        # The first-content clock starts at the actual HTTP dispatch boundary,
        # after the admission/dispatch gate.  Before that point no response
        # deadline has been consumed by local queueing or preparation work.
        self.progress_deadline = math.inf
        self.dispatch_started = False
        self.has_content = False
        self.terminal_drain = False
        self.read_cancelled: Callable[[], bool] | None = None

    def content_received(self) -> None:
        self.has_content = True
        self.progress_deadline = monotonic() + self.idle_timeout_seconds

    def start_dispatch(self) -> None:
        """Anchor the first-content deadline at the native HTTP boundary."""
        if self.dispatch_started:
            return
        self.dispatch_started = True
        self.progress_deadline = monotonic() + self.first_content_timeout_seconds

    def begin_terminal_drain(self) -> None:
        # A delimited DONE was checked against the progress deadline on read.
        # Draining is bounded by the caller and the original request deadline.
        self.progress_deadline = math.inf
        self.terminal_drain = True

    def remaining(self) -> tuple[float, str]:
        # A transport can return headers or a heartbeat after consuming task
        # cancellation. Do not let a retired lane start its next network wait.
        if self.read_cancelled is not None and self.read_cancelled():
            raise asyncio.CancelledError
        progress = self.progress_deadline
        code = 'read_timeout' if self.has_content else 'first_content_timeout'
        # A caller may inspect a budget before dispatch while constructing a
        # request. Keep that observation bounded by the total lifetime without
        # falsely consuming the first-content budget.
        if not self.dispatch_started:
            progress = math.inf
        deadline, code = min((self.deadline, 'request_timeout'), (progress, code))
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _deadline_error(code)
        return remaining, code


def _deadline_error(code: str) -> DeepSeekApiUnavailable:
    return DeepSeekApiUnavailable('答题请求读取期限已到。', retryable=True, code=code)


def _task_affine_transport(client: httpx.AsyncClient) -> bool:
    """Keep native AnyIO reads and closes on one task.

    MockTransport's injected byte streams are synthetic and may deliberately
    ignore cancellation. Its close runs in a tracked child task so the direct
    transport API can return a bounded uncertain-release receipt. The native
    network transport owns AnyIO cancel scopes and must close on its reader.
    """

    return not isinstance(getattr(client, "_transport", None), httpx.MockTransport)


async def _enter_response(
    client: httpx.AsyncClient, url: str,
    payload: dict[str, object], headers: dict[str, str], budget: _ResponseBudget,
    *,
    read_timeout_seconds: float | None = None,
    cleanup_timeout_seconds: float | None = None,
    cleanup_task_registry: set[asyncio.Task] | None = None,
    request_extensions: dict[str, object] | None = None,
    on_native_request_dispatch: Callable[[], object] | None = None,
) -> _ManagedResponse:
    # The dispatch gate has already completed. Start the response budget only
    # now, immediately before HTTPX opens the native request.
    budget.start_dispatch()
    remaining, code = budget.remaining()
    task_affine = _task_affine_transport(client)
    extensions = dict(request_extensions or {})
    previous_trace = extensions.get("trace")
    handle: _ManagedResponse

    async def native_close_trace(name: str, info: dict[str, object]) -> None:
        # This request-scoped extension is a negative veto only. Never retain
        # info/exception strings and never use *.complete as release proof.
        if name in _NATIVE_RESPONSE_CLOSE_FAILED_EVENTS:
            handle.veto_native_close()
        if previous_trace is None:
            return
        try:
            if not callable(previous_trace):
                raise TypeError("native_trace_observer_not_callable")
            await previous_trace(name, info)
        except BaseException as exc:
            if name not in _NATIVE_RESPONSE_CLOSE_TRACE_EVENTS:
                raise
            # Ordinary observer errors must not prevent original physical
            # cleanup inside Trace.__aenter__/__aexit__. Cancellation must
            # propagate: it may be the surrounding drain/cleanup deadline,
            # and swallowing its one cancel can make later cleanup unbounded.
            handle.veto_native_close()
            if not isinstance(exc, Exception):
                raise

    if task_affine:
        extensions["trace"] = native_close_trace
    timeout_options = {}
    if read_timeout_seconds is not None:
        # The useful-body budget still enforces the shorter idle deadline after
        # the first body. This request-local override lets the first body arrive.
        default = client.timeout
        timeout_options["timeout"] = httpx.Timeout(
            connect=default.connect, read=read_timeout_seconds, write=default.write, pool=default.pool,
        )
    handle = _ManagedResponse(
        # Normalize headers before the native dispatch observation. HTTPX can
        # reject a locally stored non-ASCII key without starting a request.
        client.stream('POST', url, json=payload, headers=httpx.Headers(headers),
                      **timeout_options,
                      **({"extensions": extensions} if extensions else {})),
        cleanup_timeout_seconds=cleanup_timeout_seconds,
        cleanup_task_registry=cleanup_task_registry,
        task_affine=task_affine,
        defer_physical_close=task_affine,
    )
    try:
        async with asyncio.timeout(remaining):
            _notify(on_native_request_dispatch)
            await handle.enter()
    except BaseException as exc:
        error = _deadline_error(code) if isinstance(exc, TimeoutError) else exc
        if handle.native_close_veto:
            error = _merge_cleanup_error(
                error, (("response", RuntimeError("response_close_unconfirmed")),),
            )
            error.response_closed = False
        if error is exc:
            # The HTTP error owns its request. Drop our extra reference before
            # re-raising, so its own traceback cannot keep the upload alive.
            del error
            raise
        raise error from exc
    try:
        budget.remaining()
    except BaseException as primary_error:
        # ``handle.enter()`` has already transferred the native response
        # ownership to this function.  A deadline failure at this point must
        # close that exact handle before the caller sees the error; otherwise
        # the outer ``response_handle is None`` branch can falsely report a
        # released lease.
        outcome = await handle.aclose()
        if outcome.error is not None:
            merged = _merge_cleanup_error(
                primary_error,
                (("response", outcome.error),),
            )
            merged.response_closed = False
            raise merged from primary_error
        primary_error.response_closed = True
        raise
    return handle


def _parse_sse_event(data: str) -> dict[str, object]:
    try:
        value = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise DeepSeekApiUnavailable(
            '答题服务流式事件不是有效 JSON。', retryable=True, code='invalid_sse_json',
        ) from exc
    if not isinstance(value, dict):
        raise DeepSeekApiUnavailable(
            '答题服务流式事件不是 JSON 对象。', retryable=True, code='invalid_sse_json',
        )
    return value


def wire_choices(event) -> tuple[tuple[str | None, str], ...]:
    choices = event.get("choices")
    if choices is None:
        return ()  # Usage-only events can omit the choice list.
    if not isinstance(choices, list) or len(choices) > 1:
        raise DeepSeekApiUnavailable("回答事件结构无效。", code="invalid_sse_choices")
    decoded = []
    for choice in choices:
        if not isinstance(choice, dict):
            raise DeepSeekApiUnavailable("回答事件结构无效。", code="invalid_sse_choices")
        # The request has one answer. Older streams may omit its index.
        index = choice.get("index", 0)
        if type(index) is not int or index != 0:
            raise DeepSeekApiUnavailable("回答事件结构无效。", code="invalid_sse_choices")
        reason = choice.get("finish_reason")
        if reason is not None and not isinstance(reason, str):
            raise DeepSeekApiUnavailable(
                "回答终态格式无效。", code="invalid_sse_finish_reason",
            )
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            raise DeepSeekApiUnavailable("回答事件结构无效。", code="invalid_sse_choices")
        content = delta.get("content")
        # An unreadable tail cannot count as an empty, complete answer fragment.
        if content is not None and not isinstance(content, str):
            raise DeepSeekApiUnavailable("回答事件结构无效。", code="invalid_sse_choices")
        if delta.get("role") not in (None, "assistant"):
            raise DeepSeekApiUnavailable("回答事件结构无效。", code="invalid_sse_choices")
        if delta.get("refusal"):
            raise DeepSeekApiUnavailable("答题服务停止返回正文。", code="finish_content_filter")
        # Server-side search can report tool-only progress before the answer.
        # It cannot certify usable text or a successful stop on that frame.
        if (content or reason == "stop") and (delta.get("tool_calls") or delta.get("function_call")):
            code = "finish_tool_calls" if delta.get("tool_calls") else "finish_function_call"
            raise DeepSeekApiUnavailable("答题服务返回了非答题终态。", code=code)
        decoded.append((reason, content or ""))
    return tuple(decoded)


def classify_sse_error(event: dict[str, object]) -> tuple[str, bool]:
    """Return a credential-free code for an in-band OpenAI-compatible error.

    Some gateways send a successful HTTP/SSE handshake and report the actual
    failure in an ``error`` event.  Collapsing that event into the old generic
    ``deepseek_unavailable`` label made a rate limit, a remote 5xx and a
    malformed stream indistinguishable to the recovery policy.  Deliberately
    keep only status/type/code classification here: error messages can echo
    request metadata and must not reach audit rows.
    """

    raw = event.get("error")
    if not isinstance(raw, dict):
        return "remote_error", True
    status = raw.get("status") or raw.get("status_code")
    if isinstance(status, str) and re.fullmatch(r"[45][0-9]{2}", status):
        status = int(status)
    if type(status) is int and 400 <= status <= 599:
        return ("http_5xx" if status >= 500 else f"http_{status}"), _retryable_http_status(status)

    code = raw.get("code") or raw.get("type")
    if not isinstance(code, str) or len(code) > 64:
        return "remote_error_code", False
    code = code.strip().lower()
    if code in {"429", "http_429", "rate_limit", "rate_limit_error",
                "rate_limit_exceeded", "too_many_requests"}:
        return "http_429", True
    if code in {"server_error", "internal_server_error", "overloaded", "server_overloaded",
                "service_unavailable", "http_5xx", "5xx"}:
        return "http_5xx", True
    if code in {"context_limit", "context_length_exceeded", "context_window_exceeded",
                "token_limit", "token_limit_exceeded", "max_tokens_exceeded"}:
        return "context_limit", False
    if code in {"authentication_error", "invalid_api_key", "unauthorized"}:
        return "http_401", False
    if code in {"permission_denied", "permission_error", "forbidden"}:
        return "http_403", False
    if code in {"insufficient_balance", "insufficient_quota", "billing_error", "payment_required"}:
        return "http_402", False
    # An unresolved provider category is not positive evidence for retry.
    return "remote_error_code", False


_DEEPSEEK_FAILURE_MESSAGES = {
    "answer_truncated": "当前模型达到输出上限，已保留收到的正文片段。",
    "http_401": "答题服务拒绝认证，请核对已保存的密钥。",
    "http_402": "答题服务账户余额或计费状态不可用，请检查账户。",
    "http_403": "答题服务拒绝访问，请核对密钥权限和账户状态。",
    "http_429": "答题服务限流，请稍后重试。",
    "http_5xx": "答题服务暂时不可用，请稍后重试。",
    "http_400": "答题服务拒绝请求，请核对当前模型与请求参数。",
    "http_404": "答题服务未找到请求的模型或接口，请检查当前模型设置。",
    "http_408": "答题服务等待请求处理超时，请稍后重试。",
    "http_413": "请求体超过服务限制，请缩减本题发送的内容后重试。",
    "http_415": "本次请求的媒体类型不受支持，请核对服务接口与请求格式。",
    "http_431": "请求头超过服务限制，请检查代理或网关的请求头设置。",
    "context_limit": "本题的输入或输出超出模型容量，请缩短问题或资料。",
    "key_missing": "请先保存当前答题服务的密钥。",
    "key_read_failed": "已保存的答题服务密钥无法读取，请在设置中重新保存。",
    "first_content_timeout": "等待首段正文超时，请检查网络后重试。",
    "request_timeout": "答题请求超时，请检查网络后重试。",
    "read_timeout": "读取答题服务响应超时，请检查网络后重试。",
    "connect_timeout": "连接答题服务超时，请检查网络后重试。",
    "pool_timeout": "答题服务连接暂不可用，请稍后重试。",
    "network_error": "连接答题服务失败，请检查网络后重试。",
    "stream_network_error": "回答连接中断，请检查网络后重试。",
    "stream_eof": "答题服务连接在确认完整答案前中断，请重试。",
    "stream_error": "回答流出现异常，请重试。",
    "invalid_json": "答题服务响应不是有效 JSON，请重试。",
    "invalid_sse_json": "回答事件的 JSON 格式无效，请重试。",
    "invalid_sse_encoding": "回答事件的编码无效，请重试。",
    "invalid_sse_choices": "回答事件结构无效，请重试。",
    "invalid_sse_finish_reason": "回答终态的格式无效，请重试。",
    "sse_line_too_large": "回答的事件行超出大小上限，请缩小本题作答范围后重试。",
    "sse_event_too_large": "回答的单个事件超出大小上限，请缩小本题作答范围后重试。",
    "sse_response_too_large": "回答总数据超出大小上限，请缩小本题作答范围后重试。",
    "unsupported_content_encoding": "答题服务响应编码不受支持，请检查服务状态。",
    "missing_finish_reason": "答题服务未确认答案完整，请重试。",
    "normal_completion_missing": "本次回答未确认完整正文，请重试。",
    "dispatch_superseded": "答题上下文再次变更，本次请求未发送，请重试。",
    "answer_event_after_terminal": "答题服务返回了重复终态或迟到正文，请重试。",
    "empty_response": "答题服务未返回可用正文，请重试。",
    "finish_content_filter": "答题服务停止返回正文，请调整本题内容后重试。",
    "finish_tool_calls": "答题服务返回了非答题终态，请核对当前模型。",
    "finish_function_call": "答题服务返回了非答题终态，请核对当前模型。",
    "finish_unexpected": "答题服务返回了未知的答题终态，请核对当前模型。",
    "remote_error": "答题服务发生故障，请检查服务状态。",
    "remote_error_code": "答题服务拒绝本次请求，请核对密钥、模型与服务状态。",
    "resource_close_unconfirmed": "原连接或响应清理未确认，请检查网络后重试。",
    "provider_failed": "答题服务调用失败，请核对密钥、模型与服务状态。",
}


def safe_deepseek_failure_code(code: object) -> str:
    """Allow only local classifications when projecting provider failures."""
    if isinstance(code, str) and (
        code in _DEEPSEEK_FAILURE_MESSAGES or re.fullmatch(r"http_[345][0-9]{2}", code)
    ):
        return code
    return "provider_failed"


def deepseek_failure_message(code: object) -> str:
    """Give operators bounded guidance without displaying a provider payload."""
    safe = safe_deepseek_failure_code(code)
    if safe in _DEEPSEEK_FAILURE_MESSAGES:
        return _DEEPSEEK_FAILURE_MESSAGES[safe]
    if safe.startswith("http_5"):
        return _DEEPSEEK_FAILURE_MESSAGES["http_5xx"]
    return _DEEPSEEK_FAILURE_MESSAGES["http_400"]


def _has_body_content(event: dict[str, object]) -> bool:
    choices = event.get('choices')
    if not isinstance(choices, list):
        return False
    for choice in choices:
        delta = choice.get('delta') if isinstance(choice, dict) else None
        content = delta.get('content') if isinstance(delta, dict) else None
        if isinstance(content, str) and content.strip():
            return True
    return False


def _has_json_body_content(value: dict[str, object]) -> bool:
    """Return whether a decoded JSON response contains useful text content.

    Bootstrap and summary requests use the non-streaming Chat Completions
    shape.  Do not treat a usage-only or metadata-only response as first
    content; the phase callback is intended to describe useful model text.
    ``output`` is included for the compatible Responses-shaped web adapter.
    """

    choices = value.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return True
            content = choice.get("text")
            if isinstance(content, str) and content.strip():
                return True
    output = value.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                return True
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        return True
    return False


def _notify(callback: Callable[[], object] | None) -> None:
    """Invoke one content-free diagnostic observer without affecting I/O."""

    if callback is None:
        return
    try:
        callback()
    except Exception:
        # Timeline collection is deliberately non-critical.  In particular,
        # an exhausted SQLite writer or a test observer must not convert a
        # valid paid request into a failed answer.
        return


async def _run_dispatch_gate(callback: Callable[[], object] | None) -> None:
    """Run a mandatory dispatch check before attempting HTTP I/O."""

    if callback is None:
        return
    result = callback()
    if inspect.isawaitable(result):
        await result


def _consume_future_exception(future: asyncio.Future) -> None:
    """Prevent rejected admission futures from becoming unobserved errors."""

    if future.cancelled():
        return
    try:
        future.exception()
    except BaseException:
        return


async def _iter_deadline_bytes(
    response: httpx.Response, deadline: float | None = None, *,
    budget: _ResponseBudget | None = None,
    cleanup_timeout_seconds: float | None = None,
    cleanup_task_registry: set[asyncio.Task] | None = None,
    cleanup_tracker: _CleanupTracker | None = None,
    task_affine: bool = False,
) -> AsyncIterator[bytes]:
    budget = budget or _ResponseBudget(deadline)
    # Native entry points reject non-identity encoding before reaching here.
    # The transport's already-allocated single chunk is still outside our
    # accumulation bounds; never present chunk_size as an allocation limit.
    iterator = response.aiter_bytes().__aiter__()
    primary_error: BaseException | None = None
    closed_early = False
    try:
        while True:
            remaining, code = budget.remaining()
            try:
                if task_affine:
                    # wait_for creates a child task; native AnyIO response
                    # scopes require read and close in the request-owner task.
                    async with asyncio.timeout(remaining):
                        chunk = await anext(iterator)
                else:
                    chunk = await asyncio.wait_for(anext(iterator), timeout=remaining)
            except StopAsyncIteration:
                # EOF still owes the original byte iterator's close receipt.
                budget.remaining()
                break
            except TimeoutError as exc:
                raise _deadline_error(code) from exc
            except (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError):
                if not budget.terminal_drain:
                    raise
                # The protocol is already complete. The explicit close below
                # still owns the original iterator, response and lease proof.
                budget.remaining()
                break
            budget.remaining()
            yield chunk
    except GeneratorExit:
        # ``aclose()`` on an async generator injects GeneratorExit into this
        # frame.  That is the normal protocol for an early consumer close
        # (including the [DONE] fast path), not a native transport failure.
        # The underlying byte iterator is still closed in ``finally`` below;
        # do not turn the protocol exception into an uncertain lease.
        primary_error = None
        closed_early = True
    except BaseException as exc:
        primary_error = exc
        closed_early = isinstance(exc, asyncio.CancelledError)
        if cleanup_tracker is not None:
            if isinstance(exc, DeepSeekTransportCleanupError):
                cleanup_tracker.errors.extend(exc.cleanup_errors)
            elif not isinstance(exc, (asyncio.CancelledError, httpx.HTTPError, DeepSeekApiUnavailable)):
                # HTTPX can raise an adapter's close exception from inside
                # ``aiter_bytes`` before our explicit response ``__aexit__``
                # runs. Retain it as generator cleanup evidence as well as the
                # classified primary stream error.
                cleanup_tracker.errors.append(("generator", exc))
    finally:
        if task_affine and closed_early:
            try:
                # A pending native read is interrupted by this same task's
                # timeout.  Merely calling aclose() on aiter_bytes leaves
                # HTTPX's nested aiter_raw/pool iterators at their yield site.
                async with asyncio.timeout(NATIVE_EARLY_CLOSE_DRAIN_SECONDS):
                    while True:
                        try:
                            await anext(iterator)
                        except StopAsyncIteration:
                            break
                        await asyncio.sleep(0)
            except (TimeoutError, httpx.HTTPError):
                pass
            except BaseException as exc:
                # A second caller cancellation or a malformed native stream
                # must not bypass the explicit generator close below.
                if primary_error is None:
                    primary_error = exc
        outcome = await _close_async_resource(
            iterator,
            timeout_seconds=cleanup_timeout_seconds,
            task_registry=cleanup_task_registry,
            cleanup_tracker=cleanup_tracker,
            cleanup_stage="generator",
            task_affine=task_affine,
        )
        cleanup_errors: list[tuple[str, BaseException]] = []
        if outcome.error is not None:
            cleanup_errors.append(("generator", outcome.error))
            if cleanup_tracker is not None:
                cleanup_tracker.errors.extend(cleanup_errors)
        if primary_error is None and outcome.caller_cancelled is not None:
            primary_error = outcome.caller_cancelled
        primary_error = _merge_cleanup_error(primary_error, cleanup_errors)
    if primary_error is not None:
        try:
            raise primary_error
        finally:
            # Preserve the exception and its traceback for the owner without
            # leaving a cycle through this iterator's response and request.
            del primary_error


async def _iter_bounded_sse_lines(
    response: httpx.Response, *, deadline: float | None = None,
    budget: _ResponseBudget | None = None,
    response_limit_bytes: int = MAX_SSE_RESPONSE_BYTES,
    cleanup_timeout_seconds: float | None = None,
    cleanup_task_registry: set[asyncio.Task] | None = None,
    cleanup_tracker: _CleanupTracker | None = None,
    task_affine: bool = False,
) -> AsyncIterator[str]:
    """Bound bytes *before* line decoding, including an unterminated line.

    Do not use aiter_lines (unbounded until newline) or a large fixed chunk
    size (which can withhold small [DONE] frames until EOF). UTF-8 codepoints
    and CRLF may straddle network chunks. Invalid encoding fails closed.
    """
    buffer = bytearray()
    total = 0
    event_bytes = 0
    event_ended = False
    lines_since_yield = 0
    skip_lf = False
    first_line = True
    budget = budget or _ResponseBudget(deadline)

    def decode(raw: bytearray) -> str:
        try:
            return raw.decode('utf-8', errors='strict')
        except UnicodeDecodeError as exc:
            raise DeepSeekApiUnavailable(
                '答题服务流式事件编码无效。', retryable=True,
                code='invalid_sse_encoding',
            ) from exc

    async with aclosing(
        _iter_deadline_bytes(
            response,
            budget=budget,
            cleanup_timeout_seconds=cleanup_timeout_seconds,
            cleanup_task_registry=cleanup_task_registry,
            cleanup_tracker=cleanup_tracker,
            task_affine=task_affine,
        )
    ) as chunks:
        async for chunk in chunks:
            total += len(chunk)
            if total > response_limit_bytes:
                raise DeepSeekApiUnavailable(
                    '回答数据超出安全上限。', code='sse_response_too_large',
                    response_byte_limit=ResponseByteLimit(total, response_limit_bytes),
                )
            for byte in chunk:
                # The optional LF belongs to the preceding CR, including the
                # terminating empty line. Defer the reset until it is consumed.
                if event_ended and not (skip_lf and byte == 10):
                    event_bytes = 0
                    event_ended = False
                event_bytes += 1
                if event_bytes > MAX_SSE_EVENT_BYTES:
                    raise DeepSeekApiUnavailable(
                        '答题服务流式事件超出安全上限。', retryable=True,
                        code='sse_event_too_large',
                    )
                if skip_lf:
                    skip_lf = False
                    if byte == 10:
                        continue
                if byte in (10, 13):
                    # A buffered burst of empty lines or reasoning events can
                    # otherwise monopolize the loop until the entire SSE cap.
                    lines_since_yield += 1
                    if lines_since_yield >= 512:
                        lines_since_yield = 0
                        await asyncio.sleep(0)
                    budget.remaining()
                    line = decode(buffer)
                    buffer.clear()
                    skip_lf = byte == 13
                    if first_line:
                        line = line.removeprefix('\ufeff')
                        first_line = False
                    event_ended = not line
                    yield line
                    if budget.terminal_drain:
                        # Ignore the same-chunk suffix and drain only bytes on
                        # the original task, without parsing more SSE frames.
                        async for _ in chunks:
                            await asyncio.sleep(0)
                        return
                else:
                    if len(buffer) >= MAX_SSE_LINE_BYTES:
                        raise DeepSeekApiUnavailable(
                            '答题服务流式事件行超出安全上限。', retryable=True,
                            code='sse_line_too_large',
                        )
                    buffer.append(byte)
    if buffer:
        line = decode(buffer)
        yield line.removeprefix('\ufeff') if first_line else line


def _require_object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise DeepSeekApiUnavailable("答题服务返回结构不是 JSON 对象。")
    return value
