"""One desktop-owned session process; END and EXIT share one stop path.

The desktop calls ``tick`` from its event loop. Normal END can use a longer
grace period for established services. No worker operation can extend the deadline.
The process adapter must include its children and listening ports in
``released``; a cleared screen alone is never evidence of released resources.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, IntFlag
from time import monotonic
from typing import Protocol

from ..asr.cloud_protocol import SAFE_ASR_CODES
from ..session.process_owner import ProcessSpawnRollbackPending


class SessionProcess(Protocol):
    def request_stop(self) -> None: ...
    def released(self) -> bool: ...
    def terminate(self) -> None: ...
    def close(self) -> None: ...


class ProcessState(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    FAILED = "failed"
    EXITED = "exited"


class WorkerFault(str, Enum):
    OWNER = "owner"
    NETWORK = "network"
    RATE_LIMIT = "rate_limit"
    AUDIO_CONTINUITY = "audio_continuity"
    ACTION_REQUIRED = "action_required"


RECENT_ASR_PROGRESS_SECONDS = 15.0
PROCESS_STOP_GRACE_SECONDS = 2.0
# A live ASR task can spend up to 18 seconds joining its opening, socket
# close operations and receiver.  Normal END must cover that full budget plus
# a small scheduling margin, otherwise a healthy close is mistaken for a
# leaked process and is force-terminated.
ESTABLISHED_SESSION_STOP_GRACE_SECONDS = 20.0
PROCESS_RELEASE_CHECK_SECONDS = 1.0
# A failed force-stop may be explicitly rechecked once.  Further calls are
# retained as a diagnosed terminal state instead of repeatedly touching the
# same native owner.
MAX_STOP_ATTEMPTS = 2
# Handle close can fail transiently after the native owner has already
# released.  Permit a small, explicit recheck budget for that narrow case,
# while keeping force-stop retries capped separately.
MAX_HANDLE_CLOSE_ATTEMPTS = 4


ASR_TRANSPORT_FAULT_CODES = frozenset({
    "ASR-CONNECT", "ASR-CONNECTION-LOST", "ASR-RECEIVE", "ASR-SEND",
})


_NETWORK_FAULTS = ASR_TRANSPORT_FAULT_CODES | frozenset({
    "ASR-START-NOT-CONFIRMED", "ASR-NETWORK-PROBE-STALE", "ASR-FINISH-TIMEOUT",
    "ASR-REMOTE-TASK-FINISHED", "ASR-REMOTE-REQUEST-TIMEOUT",
})
_OWNER_FAULTS = frozenset({"WORKER-NO-PROGRESS", "WORKER-COMMAND-PIPE", "WORKER-COMMAND-TIMEOUT",
                           "ANSWER-OWNER-FAILED", "SCREEN-CAPTURE-RELEASE"})
_AUDIO_CONTINUITY_FAULTS = frozenset({
    "ASR-AUDIO-QUEUE-FULL", "ASR-AUDIO-CLOCK", "ASR-AUDIO-UTTERANCE-LIMIT", "ASR-AUDIO-GAP",
})


def classify_worker_fault(code: str, retryable: bool) -> WorkerFault:
    if retryable:
        if code in _NETWORK_FAULTS:
            return WorkerFault.NETWORK
        if code == "ASR-RATE-LIMIT":
            return WorkerFault.RATE_LIMIT
        if code in _OWNER_FAULTS:
            return WorkerFault.OWNER
        if code in _AUDIO_CONTINUITY_FAULTS:
            return WorkerFault.AUDIO_CONTINUITY
    return WorkerFault.ACTION_REQUIRED


def worker_reopen_delay(fault: WorkerFault, mode: str, *, recent_network_ok: bool) -> float | None:
    """One possible reopen. Confirm provider readiness in that fresh worker."""
    if mode == "prompt_only" or fault is WorkerFault.ACTION_REQUIRED:
        return None
    if fault is WorkerFault.RATE_LIMIT:
        return 5.0 if mode == "try_more" else None
    if fault is WorkerFault.NETWORK:
        # Without a recent handshake or ASR message, wait longer before the
        # sole next real provider connection attempt confirms readiness.
        return 2.0 if recent_network_ok else 3.0
    return 0.0


class WorkerCleanupFailure(IntFlag):
    """Finite service-close stages carried by the worker's native exit code."""

    PHONE = 1
    AUDIO = 2
    ANSWER = 4
    PROVIDER = 8
    IPC = 16
    CAPTURE = 32


class WorkerStopStage(IntFlag):
    """Operations still running in the original worker at the stop deadline."""

    PHONE = WorkerCleanupFailure.PHONE
    AUDIO = WorkerCleanupFailure.AUDIO
    ANSWER = WorkerCleanupFailure.ANSWER
    PROVIDER = WorkerCleanupFailure.PROVIDER
    IPC = WorkerCleanupFailure.IPC
    CAPTURE = WorkerCleanupFailure.CAPTURE
    PREPARING = 1 << 6
    STARTUP = 1 << 7
    COMMANDS = 1 << 8
    SEMANTIC = 1 << 9
    TEARDOWN = 1 << 10
    OBSERVED = 1 << 15


def read_worker_stop_stages(slot) -> tuple[str, ...] | None:
    value = slot.value if slot is not None else 0
    if not value & WorkerStopStage.OBSERVED or value & ~sum(WorkerStopStage):
        return None
    return tuple(stage.name.lower() for stage in WorkerStopStage
                 if stage != WorkerStopStage.OBSERVED and value & stage)


# Keep typed worker failures distinguishable from ordinary Python crashes and
# TerminateJobObject's exit code. The OS observation survives revoked IPC.
WORKER_CLEANUP_UNCONFIRMED_EXIT_CODE = 64
_WORKER_CLEANUP_EXIT_BASE = WORKER_CLEANUP_UNCONFIRMED_EXIT_CODE
_WORKER_CLEANUP_EXIT_MAX = _WORKER_CLEANUP_EXIT_BASE + sum(WorkerCleanupFailure)
# The low byte retains the existing close flags and the desktop's local-data
# flag. Higher values carry a bounded startup stage, with no exception text.
_WORKER_STARTUP_EXIT_STRIDE = 256
_WORKER_STARTUP_STAGES = ("SESSION-START", "START-PACK", "START-ANSWER-CONTEXT", "START-AUDIO", "SESSION-RUNTIME")


# Low 12 bits keep the startup stage, service flags and both desktop cleanup
# flags. An audio cause uses a bounded index in the upper bits.
_AUDIO_CAUSE_EXIT_STRIDE = 4096
_PROBE_SPEAKERS = ("INTERVIEWER", "CANDIDATE")
_AUDIO_FAILURE_CODES = tuple(code for code in SAFE_ASR_CODES if code != "ASR-CLOSE-UNCONFIRMED")
_DESKTOP_STOP_STATUSES = ("confirmed", "unconfirmed", "forced", "failed")
# Above the finite probe indices and below the audio startup cause range.
_DESKTOP_STARTUP_EXIT_BASE = 128
# The desktop's formal startup summary has its own high-bit range. Preserve
# the existing probe indices, cleanup flags and two desktop cleanup bits.
_AUDIO_START_EXIT_BASE = 256
_WORKER_FAILURE_RETRYABLE = 1 << 15
_AUDIO_DEVICE_LOSS_BASE = 1 << 16
_LIVE_AUDIO_FAILURE = 1 << 17
_OTHER_WORKER_FAILURE = 1 << 18
_AUDIO_DEVICE_LOSS_CODES = ("ASR-AUDIO-SOURCE", "ASR-AUDIO-ORIGINAL-UNAVAILABLE")
AUDIO_ENDPOINT_RECEIPT_BYTES = 4096
_ANSWER_TERMINAL_FAILURES = ("http_401", "http_402", "http_403", "key_missing", "key_read_failed")
_OTHER_WORKER_FAILURES = (
    *((code, code) for code in (*_WORKER_STARTUP_STAGES, "ANSWER-OWNER-FAILED",
                                "WORKER-COMMAND-TIMEOUT", "SCREEN-CAPTURE-RELEASE")),
    ("START-DEEPSEEK-KEY-MISSING", "START-ANSWER-CONTEXT"),
    ("START-DEEPSEEK-KEY-READ", "START-ANSWER-CONTEXT"),
    ("START-FULL-PACK-CAPACITY", "START-ANSWER-CONTEXT"),
)


@dataclass(frozen=True)
class AudioProbeFailure:
    speaker: str
    code: str


@dataclass(frozen=True)
class WorkerFailure:
    code: str
    stage: str
    retryable: bool = False
    lost_speaker: str | None = None


@dataclass(frozen=True)
class CleanupReceipt:
    """Bounded, owner-level evidence from one close attempt.

    ``confirmed`` describes the owner's own close acknowledgement.  ``drained``
    describes whether queued work was consumed before close.  These values are
    intentionally independent from the process-tree receipt because a worker
    can disappear after its owner failed.  ``late_owner`` records completion
    observed only after the normal stop deadline or force request.
    """

    owner: str = ""
    attempt: int = 1
    confirmed: bool = False
    drained: bool = False
    stopped: bool = False
    error_code: str = ""
    late_owner: bool = False
    first_failure: str | None = None


def safe_audio_probe_failure(speaker, code) -> AudioProbeFailure | None:
    if (type(speaker) is str and speaker in _PROBE_SPEAKERS
            and type(code) is str and code in _AUDIO_FAILURE_CODES):
        return AudioProbeFailure(speaker, code)
    return None


def audio_probe_failure_index(failure: AudioProbeFailure) -> int:
    role_index = _PROBE_SPEAKERS.index(failure.speaker)
    code_index = _AUDIO_FAILURE_CODES.index(failure.code)
    return 1 + role_index * len(_AUDIO_FAILURE_CODES) + code_index


def _audio_probe_failure_at(index: int) -> AudioProbeFailure | None:
    if not 0 < index <= len(_PROBE_SPEAKERS) * len(_AUDIO_FAILURE_CODES):
        return None
    role_index, code_index = divmod(index - 1, len(_AUDIO_FAILURE_CODES))
    return AudioProbeFailure(_PROBE_SPEAKERS[role_index], _AUDIO_FAILURE_CODES[code_index])


def remember_audio_start_failure(slot, code: str, *, retryable: bool = False) -> None:
    remember_worker_failure(slot, "START-AUDIO", code, retryable=retryable)


def remember_worker_failure(slot, stage: str, code: str, *, retryable: bool = False) -> None:
    if slot is None or slot.value != 0:
        return
    retry_flag = _WORKER_FAILURE_RETRYABLE if retryable else 0
    if code in _AUDIO_FAILURE_CODES:
        phase = 0 if stage == "START-AUDIO" else _LIVE_AUDIO_FAILURE
        slot.value = (_AUDIO_FAILURE_CODES.index(code) + 1) | phase | retry_flag
    elif (code, stage) in _OTHER_WORKER_FAILURES:
        slot.value = (_OTHER_WORKER_FAILURE + _OTHER_WORKER_FAILURES.index((code, stage)) + 1) | retry_flag


def remember_audio_device_loss(slot, speaker: str, code: str, *, endpoint_slot=None, endpoint: str = "") -> None:
    if (slot is not None and slot.value == 0 and speaker in _PROBE_SPEAKERS
            and code in _AUDIO_DEVICE_LOSS_CODES):
        if endpoint_slot is not None:
            encoded = endpoint.encode("utf-8")
            if len(encoded) <= len(endpoint_slot):
                endpoint_slot.value = encoded
        # Publish the fault index after its endpoint, so readers see one fact.
        role_index = _PROBE_SPEAKERS.index(speaker)
        code_index = _AUDIO_DEVICE_LOSS_CODES.index(code)
        slot.value = _AUDIO_DEVICE_LOSS_BASE + 1 + role_index * len(_AUDIO_DEVICE_LOSS_CODES) + code_index


def read_worker_failure(slot) -> WorkerFailure | None:
    """Read the exact worker's bounded first fault in one snapshot."""
    if slot is None:
        return None
    value = slot.value
    retryable = bool(value & _WORKER_FAILURE_RETRYABLE)
    value &= ~_WORKER_FAILURE_RETRYABLE
    code_count = len(_AUDIO_DEVICE_LOSS_CODES)
    if _AUDIO_DEVICE_LOSS_BASE < value <= _AUDIO_DEVICE_LOSS_BASE + len(_PROBE_SPEAKERS) * code_count:
        role, code = divmod(value - _AUDIO_DEVICE_LOSS_BASE - 1, code_count)
        return WorkerFailure(_AUDIO_DEVICE_LOSS_CODES[code], "SESSION-RUNTIME", lost_speaker=_PROBE_SPEAKERS[role])
    if _OTHER_WORKER_FAILURE < value <= _OTHER_WORKER_FAILURE + len(_OTHER_WORKER_FAILURES):
        code, stage = _OTHER_WORKER_FAILURES[value - _OTHER_WORKER_FAILURE - 1]
        return WorkerFailure(code, stage, retryable)
    code = _audio_start_failure_at(value & ~_LIVE_AUDIO_FAILURE)
    stage = "SESSION-RUNTIME" if value & _LIVE_AUDIO_FAILURE else "START-AUDIO"
    return WorkerFailure(code, stage, retryable) if code is not None else None


def is_answer_terminal_failure(code: str) -> bool:
    return code in _ANSWER_TERMINAL_FAILURES


def remember_answer_worker_failure(slot, code: str) -> None:
    if slot is not None and slot.value <= 0:
        slot.value = _ANSWER_TERMINAL_FAILURES.index(code) + 1


def observe_answer_refusal_before_release(slot, code: str | None) -> bool:
    # The portable answer pump has one active wire lease; its clean release
    # clears only this tentative value. A confirmed failure stays latched.
    if slot is None or slot.value > 0:
        return False
    if code is None:
        slot.value = 0
    elif slot.value == 0 and is_answer_terminal_failure(code):
        slot.value = -(_ANSWER_TERMINAL_FAILURES.index(code) + 1)
        return True
    return False


def read_answer_worker_failure(slot, *, retired: bool = False) -> str | None:
    index = slot.value if slot is not None else 0
    if retired:
        # A dead worker cannot finish the same lease and clear its refusal.
        index = abs(index)
    return answer_failure_at(index)


def answer_failure_index(code: str) -> int:
    return _ANSWER_TERMINAL_FAILURES.index(code) + 1


def answer_failure_at(index: int) -> str | None:
    return _ANSWER_TERMINAL_FAILURES[index - 1] if 0 < index <= len(_ANSWER_TERMINAL_FAILURES) else None


def _audio_start_failure_at(index: int) -> str | None:
    return _AUDIO_FAILURE_CODES[index - 1] if 0 < index <= len(_AUDIO_FAILURE_CODES) else None


def _desktop_cause_exit_code(cause_index: int, stop: StopReceipt) -> int:
    status_index = _DESKTOP_STOP_STATUSES.index(stop.service_cleanup) + 1
    flags = sum(flag for flag in WorkerCleanupFailure if flag.name.lower() in stop.cleanup_failures)
    return (cause_index * _AUDIO_CAUSE_EXIT_STRIDE + status_index * _WORKER_STARTUP_EXIT_STRIDE
            + _WORKER_CLEANUP_EXIT_BASE + flags)


def desktop_probe_exit_code(stop: StopReceipt) -> int:
    """Carry a probe cause together with the original worker cleanup status."""
    assert stop.probe_failure is not None
    return _desktop_cause_exit_code(audio_probe_failure_index(stop.probe_failure), stop)


def desktop_audio_start_exit_code(stop: StopReceipt) -> int:
    """Carry the confirmed startup cause and the separate service-close result."""
    cause_index = _AUDIO_START_EXIT_BASE + 1 + _AUDIO_FAILURE_CODES.index(stop.startup_failure_code)
    return _desktop_cause_exit_code(cause_index, stop)


def desktop_startup_exit_code(stop: StopReceipt) -> int:
    """Carry a startup stage learned separately from the native exit code."""
    cause_index = _DESKTOP_STARTUP_EXIT_BASE + 1 + _WORKER_STARTUP_STAGES.index(stop.startup_failure)
    return _desktop_cause_exit_code(cause_index, stop)


def _worker_exit_details(
    exit_code: int | None,
) -> tuple[str | None, tuple[str, ...], AudioProbeFailure | None, str | None]:
    unknown = (None, (), None, None)
    if exit_code is None or exit_code < _WORKER_CLEANUP_EXIT_BASE:
        return unknown
    cause_index, base_exit_code = divmod(exit_code, _AUDIO_CAUSE_EXIT_STRIDE)
    stage_index, cleanup_code = divmod(base_exit_code, _WORKER_STARTUP_EXIT_STRIDE)
    if stage_index > len(_WORKER_STARTUP_STAGES) or not (
        _WORKER_CLEANUP_EXIT_BASE <= cleanup_code <= _WORKER_CLEANUP_EXIT_MAX
    ):
        return unknown
    flags = WorkerCleanupFailure(cleanup_code - _WORKER_CLEANUP_EXIT_BASE)
    failures = tuple(flag.name.lower() for flag in WorkerCleanupFailure if flag & flags)
    if cause_index and stage_index:
        if (stage_index > len(_DESKTOP_STOP_STATUSES)
                or (_DESKTOP_STOP_STATUSES[stage_index - 1] == "failed") != bool(flags)):
            return unknown
    if cause_index > _AUDIO_START_EXIT_BASE:
        cause = _audio_start_failure_at(cause_index - _AUDIO_START_EXIT_BASE)
        if cause is None or not stage_index:
            return unknown
        return "START-AUDIO", failures, None, cause
    if _DESKTOP_STARTUP_EXIT_BASE < cause_index <= _DESKTOP_STARTUP_EXIT_BASE + len(_WORKER_STARTUP_STAGES):
        stage = _WORKER_STARTUP_STAGES[cause_index - _DESKTOP_STARTUP_EXIT_BASE - 1]
        return (stage, failures, None, None) if stage_index else unknown
    if cause_index:
        # The worker's native failure carries cleanup flags. A desktop-only
        # summary uses otherwise unused startup-stage bits for a probe stop.
        if not stage_index and not flags & WorkerCleanupFailure.PROVIDER:
            return unknown
        probe_failure = _audio_probe_failure_at(cause_index)
        if probe_failure is None:
            return unknown
        return None, failures, probe_failure, None
    startup_failure = _WORKER_STARTUP_STAGES[stage_index - 1] if stage_index else None
    return startup_failure, failures, None, None


def worker_cleanup_failures(exit_code: int | None) -> tuple[str, ...]:
    return _worker_exit_details(exit_code)[1]


def worker_startup_failure(exit_code: int | None) -> str | None:
    return _worker_exit_details(exit_code)[0]


def worker_audio_probe_failure(exit_code: int | None) -> AudioProbeFailure | None:
    return _worker_exit_details(exit_code)[2]


def worker_audio_start_failure(exit_code: int | None) -> str | None:
    return _worker_exit_details(exit_code)[3]


def desktop_audio_start_cleanup_status(exit_code: int | None) -> str | None:
    if exit_code is not None and worker_audio_start_failure(exit_code) is not None:
        index = (exit_code % _AUDIO_CAUSE_EXIT_STRIDE) // _WORKER_STARTUP_EXIT_STRIDE
        return _DESKTOP_STOP_STATUSES[index - 1]
    return None


def desktop_startup_cleanup_status(exit_code: int | None) -> str | None:
    if exit_code is not None and worker_startup_failure(exit_code) is not None:
        cause, remainder = divmod(exit_code, _AUDIO_CAUSE_EXIT_STRIDE)
        if _DESKTOP_STARTUP_EXIT_BASE < cause <= _DESKTOP_STARTUP_EXIT_BASE + len(_WORKER_STARTUP_STAGES):
            return _DESKTOP_STOP_STATUSES[remainder // _WORKER_STARTUP_EXIT_STRIDE - 1]
    return None


def desktop_probe_cleanup_status(exit_code: int | None) -> str | None:
    if exit_code is not None and worker_audio_probe_failure(exit_code) is not None:
        index = (exit_code % _AUDIO_CAUSE_EXIT_STRIDE) // _WORKER_STARTUP_EXIT_STRIDE
        if index:
            return _DESKTOP_STOP_STATUSES[index - 1]
    return None


class WorkerCleanupError(RuntimeError):
    def __init__(self, failures: WorkerCleanupFailure, *, startup_failure: str | None = None,
                 probe_failure: AudioProbeFailure | None = None,
                 cleanup_receipts: tuple[CleanupReceipt, ...] = ()):
        super().__init__(startup_failure if startup_failure is not None and not failures
                         else "SESSION-CLOSE-UNCONFIRMED")
        self.failures = failures
        self.startup_failure = startup_failure
        self.probe_failure = probe_failure
        self.cleanup_receipts = tuple(cleanup_receipts)

    @property
    def exit_code(self) -> int:
        startup_code = 0
        if self.startup_failure is not None:
            startup_code = (_WORKER_STARTUP_STAGES.index(self.startup_failure) + 1) * _WORKER_STARTUP_EXIT_STRIDE
        probe_code = 0
        if self.probe_failure is not None:
            probe_code = audio_probe_failure_index(self.probe_failure) * _AUDIO_CAUSE_EXIT_STRIDE
        return probe_code + startup_code + _WORKER_CLEANUP_EXIT_BASE + int(self.failures)


@dataclass(frozen=True)
class StopReceipt:
    """Physical release and service-close results from the exact retained owner."""

    elapsed_ms: int
    stop_signal: str
    force: str
    process_tree: str
    listening_ports: str
    handles: str
    error_code: str
    worker_exit_code: int | None = None
    service_cleanup: str = "not_reported"
    cleanup_failures: tuple[str, ...] = ()
    worker_pid: int | None = None
    startup_failure: str | None = None
    probe_failure: AudioProbeFailure | None = None
    startup_failure_code: str | None = None
    answer_request_code: str | None = None
    retired_after_fault: bool = False
    worker_failure: WorkerFailure | None = None
    cleanup_pending_at_force: tuple[str, ...] | None = None
    # P0 close diagnostics. Appended with defaults so existing positional
    # consumers remain source-compatible.
    attempt: int = 1
    confirmed: bool = False
    drained: bool = False
    late_owner: bool = False
    first_failure: str | None = None
    cleanup_receipts: tuple[CleanupReceipt, ...] = ()


class SessionProcessLifecycle:
    """Single-threaded owner of start/stop; adapters never own business state.

    A retained process object identifies its callbacks. Repeated END does not
    reset the deadline; EXIT latches before any resource action, including a
    concurrent fault/reopen. A failed forced stop stays visible and blocks
    another start until explicit retry actually releases the old resources.
    """

    def __init__(self, spawn: Callable[[], SessionProcess], *,
                 clock: Callable[[], float] = monotonic,
                 can_reopen: Callable[[], bool] | None = None,
                 revise_reopen_delay: Callable[[SessionProcess, float | None], float | None] | None = None,
                 retire_transport: Callable[[SessionProcess], bool] | None = None,
                 reports_service_cleanup: bool | Callable[[], bool] = False) -> None:
        self._spawn = spawn
        self._clock = clock
        self._can_reopen = can_reopen
        self._revise_reopen_delay = revise_reopen_delay
        self._retire_transport = retire_transport
        self._reports_service_cleanup = reports_service_cleanup
        self._worker_reports_cleanup = False
        self.worker: SessionProcess | None = None
        self.state = ProcessState.IDLE
        self.error_code = ""
        self.exit_requested = False
        self._reopen_at: float | None = None
        self._fault_retiring = False
        self._checking_reopen = False
        self._stop_during_spawn = False
        self._deadline: float | None = None
        self._release_deadline: float | None = None
        self._stop_started = 0.0
        self._force_attempted = False
        self._stop_attempt = 0
        self._cleanup_pending_at_force: tuple[str, ...] | None = None
        self.forced = False
        self.last_stop: StopReceipt | None = None

    @property
    def spawn_cancelled(self) -> bool:
        return self.state is ProcessState.STARTING and self._stop_during_spawn

    def accepts(self, worker: SessionProcess) -> bool:
        return (worker is not None and worker is self.worker
                and self.state in (ProcessState.STARTING, ProcessState.RUNNING)
                and not self.exit_requested)

    def start(self) -> bool:
        if self.state is not ProcessState.IDLE or self.exit_requested:
            return False
        self.state = ProcessState.STARTING
        self._stop_during_spawn = False
        self.error_code = ""
        self._cleanup_pending_at_force = None
        self.forced = False
        try:
            reports_cleanup = self._reports_service_cleanup
            self._worker_reports_cleanup = reports_cleanup() if callable(reports_cleanup) else reports_cleanup
            self.worker = self._spawn()
        except ProcessSpawnRollbackPending as error:
            # The gate never opened. Keep the partial owner and retry only its
            # remaining cleanup, with no second graceful interval.
            self.worker = error.owner
            self._stop_started = self._deadline = self._clock()
            self._stop_attempt = 1
            self._release_deadline = self._deadline + PROCESS_RELEASE_CHECK_SECONDS
            self._stop_signal = "not_needed"
            self._force_result = error.force
            self._force_attempted = self.forced = error.force == "sent"
            self._tree, self._ports = error.owner.release_status
            self._handles = "failed"
            self._worker_reports_cleanup = False
            self._stop_failed("PROCESS-START-CLEANUP")
            return False
        except Exception:
            # Spawn errors without a retained owner have finished rollback.
            if self._stop_during_spawn:
                self.state = ProcessState.EXITED if self.exit_requested else ProcessState.IDLE
                return False
            self.error_code = "PROCESS-START"
            self.state = ProcessState.FAILED
            return False
        if self._stop_during_spawn:
            # A nested END/EXIT had no handle to signal until the spawn returned.
            self._stop()
            return False
        return True

    def ready(self, worker: SessionProcess) -> bool:
        if not self.accepts(worker):
            return False
        self.state = ProcessState.RUNNING
        return True

    def end_session(self, *, stop_grace_seconds: float = PROCESS_STOP_GRACE_SECONDS) -> None:
        """Revoke this session and signal STOP. The owner observes release on tick."""
        self._fault_retiring = False
        self._reopen_at = None
        self._stop(stop_grace_seconds=stop_grace_seconds)

    def recover(self, worker: SessionProcess, *, delay: float | None = 0.0) -> bool:
        """Retire an observed fault, with an optional provisional reopen."""
        if not self.accepts(worker):
            return False
        self._fault_retiring = True
        self._reopen_at = self._clock() + delay if delay is not None else None
        self._stop()
        self.tick()
        return True

    def full_exit(self, *, stop_grace_seconds: float = PROCESS_STOP_GRACE_SECONDS) -> None:
        """Latch terminal exit before requesting the same STOP as END."""
        if self.exit_requested:
            return
        self.exit_requested = True
        self._fault_retiring = False
        self._reopen_at = None
        if self.state is ProcessState.STOPPING and not self._force_attempted and self._deadline is not None:
            # EXIT must fit the desktop guardian's own shorter stop window.
            exit_deadline = self._clock() + stop_grace_seconds
            if exit_deadline < self._deadline:
                self._deadline = exit_deadline
                self._release_deadline = exit_deadline + PROCESS_RELEASE_CHECK_SECONDS
        self._stop(stop_grace_seconds=stop_grace_seconds)

    def _stop(self, *, stop_grace_seconds: float = PROCESS_STOP_GRACE_SECONDS) -> None:
        if self.state is ProcessState.EXITED:
            return
        if self.worker is None:
            if self.state is ProcessState.STARTING:
                self._stop_during_spawn = True
                return
            self.state = ProcessState.EXITED if self.exit_requested else ProcessState.IDLE
            return
        if self.state is ProcessState.STOPPING:
            return
        self.state = ProcessState.STOPPING  # Revoke callbacks before sending STOP.
        if self._deadline is None:
            self._stop_started = self._clock()
            self._deadline = self._stop_started + stop_grace_seconds
            self._release_deadline = self._deadline + PROCESS_RELEASE_CHECK_SECONDS
            self._stop_signal = "sent"
            self._force_result = "not_needed"
            self._tree = self._ports = "unchecked"
            self._handles = "retained"
            self._stop_attempt = 1
            try:
                self.worker.request_stop()
            except Exception:
                self._stop_signal = "failed"
                self.error_code = "PROCESS-STOP-SEND"
        elif self._force_result == "failed":
            self._force_attempted = False

    def retry_stop(self) -> None:
        """Explicit resource recheck; does not grant another graceful interval."""
        if self.state is ProcessState.FAILED:
            # A force attempt may have completed asynchronously after the
            # bounded observation window.  If the owner now proves released,
            # finalize that same owner without issuing another native force.
            if self.worker is not None and self._force_result in {"failed", "sent"}:
                if self._released(self.worker):
                    self._finish_stop(self.worker)
                    return
            if self._force_result == "not_needed" and self._handles == "failed":
                if self._stop_attempt >= MAX_HANDLE_CLOSE_ATTEMPTS:
                    self.error_code = self.error_code or "PROCESS-HANDLE-CLOSE-RETRY-EXHAUSTED"
                    return
                self._stop_attempt += 1
                self._reopen_at = None
                self._stop()
                self.tick()
                return
            if self._stop_attempt >= MAX_STOP_ATTEMPTS:
                # Retain the original owner and failure without an unbounded
                # sequence of native force attempts.
                self.error_code = self.error_code or "PROCESS-STOP-RETRY-EXHAUSTED"
                return
            self._stop_attempt += 1
            self._reopen_at = None
            self._stop()
            self.tick()

    def retire_after_observation(self, wait: Callable[[float], None]) -> None:
        """Finish the guardian's original owner after observation ends."""
        failed_stop = self.last_stop if self.state is ProcessState.FAILED else None
        self.exit_requested = True
        self._reopen_at = None
        # With no observer left, a new STOP goes straight to its force window.
        # An existing STOP keeps its deadlines and any accepted force action.
        self._stop(stop_grace_seconds=0)
        self.tick()
        while self.state is ProcessState.STOPPING:
            assert self._release_deadline is not None
            remaining = self._release_deadline - self._clock()
            if remaining > 0:
                wait(min(0.01, remaining))
            self.tick()
        if failed_stop is not None and self.last_stop is not None and self.last_stop.handles == "closed":
            # Retrying a refused force can prove release, while the original
            # failed STOP still explains why the guardian exited unsuccessfully.
            self.last_stop = replace(self.last_stop, error_code=failed_stop.error_code)

    def tick(self) -> None:
        worker = self.worker
        if self.state is not ProcessState.STOPPING:
            return
        if worker is None:
            if not self._checking_reopen:
                self._maybe_reopen()
            return
        if self._released(worker):
            self._finish_stop(worker)
            return
        if self._deadline is not None and self._clock() >= self._deadline:
            if not self._force_attempted:
                self._force_attempted = True
                self.forced = True
                pending_at_force = read_worker_stop_stages(getattr(worker, "cleanup_progress_slot", None))
                try:
                    worker.terminate()
                except Exception:
                    self._force_result = "failed"
                    self._stop_failed("PROCESS-STOP-FORCE")
                    return
                self._force_result = "sent"
                self._cleanup_pending_at_force = pending_at_force
                # Windows termination is asynchronous. Only this accepted
                # force starts a release window, even if the first tick was late.
                self._release_deadline = self._clock() + PROCESS_RELEASE_CHECK_SECONDS
            if self._released(worker):
                self._finish_stop(worker)
            else:
                self._fail_expired_release_check()

    def _released(self, worker: SessionProcess) -> bool:
        try:
            released = worker.released()
        except Exception:
            self._tree, self._ports = getattr(worker, "release_status", ("unchecked", "unchecked"))
            if self._tree == "released":
                self._ports = "check_failed"
            else:
                self._tree = "check_failed"
            self.error_code = "PROCESS-RELEASE-CHECK"
            return False
        default = ("released", "not_tracked") if released else ("unconfirmed", "unchecked")
        self._tree, self._ports = getattr(worker, "release_status", default)
        return released

    def _record_stop(self) -> None:
        # Record the retained identity before _finish_stop can admit a successor.
        pid = getattr(self.worker, "pid", None)
        try:
            observed = getattr(self.worker, "exit_code", None)
        except (OSError, ValueError):
            observed = None
        exit_code = observed if type(observed) is int else None
        cleanup_failures = ()
        startup_failure = None
        probe_failure = None
        startup_failure_code = None
        answer_request_code = None
        worker_failure = None
        service_cleanup = "not_reported"
        cleanup_receipts: tuple[CleanupReceipt, ...] = ()
        if self._worker_reports_cleanup:
            startup_failure, cleanup_failures, probe_failure, startup_failure_code = _worker_exit_details(exit_code)
            flags = WorkerCleanupFailure(0)
            for name in cleanup_failures:
                try:
                    flags |= WorkerCleanupFailure[name.upper()]
                except KeyError:
                    # Exit-code decoding already bounds this list.  Keep the
                    # receipt conservative if a future flag is unknown here.
                    pass
            # The exact probe owner can publish its safe first cause before
            # the original provider close and without business IPC delivery.
            probe_slot = getattr(self.worker, "audio_probe_failure_slot", None)
            if probe_slot is not None:
                probe_failure = probe_failure or _audio_probe_failure_at(probe_slot.value)
            if cleanup_failures:
                service_cleanup = "failed"
            elif (desktop_status := (desktop_startup_cleanup_status(exit_code)
                                    or desktop_audio_start_cleanup_status(exit_code)
                                    or desktop_probe_cleanup_status(exit_code))) is not None:
                service_cleanup = desktop_status
            elif exit_code == 0 or startup_failure is not None:
                # The Job may still contain descendants after this exact
                # worker has confirmed its own service shutdown.
                service_cleanup = "confirmed"
            elif self._force_result == "sent":
                service_cleanup = "forced"
            else:
                service_cleanup = "unconfirmed"
            # A surviving startup registration proves a cause, never the
            # physical state of the original service or native process.
            worker_failure = read_worker_failure(getattr(self.worker, "worker_failure_slot", None))
            answer_request_code = read_answer_worker_failure(
                getattr(self.worker, "answer_failure_slot", None), retired=self._handles == "closed",
            )
            if (worker_failure is not None and worker_failure.stage in _WORKER_STARTUP_STAGES[:-1]
                    and startup_failure in (None, worker_failure.stage)):
                startup_failure = worker_failure.stage
                if startup_failure == "START-AUDIO" and worker_failure.code in _AUDIO_FAILURE_CODES:
                    startup_failure_code = startup_failure_code or worker_failure.code
            if service_cleanup != "confirmed":
                self.error_code = self.error_code or "SESSION-CLOSE-UNCONFIRMED"
            # Preserve a stable owner-level view even when the worker exited
            # before it could send a richer close report.  This is diagnostic
            # evidence and never drives another retry by itself.
            late_owner = self._force_result == "sent"
            stopped = service_cleanup in {"confirmed", "failed", "forced"}
            cleanup_receipts = tuple(
                CleanupReceipt(
                    owner=flag.name.lower(),
                    attempt=max(1, self._stop_attempt),
                    confirmed=service_cleanup == "confirmed" and not bool(flags & flag),
                    drained=service_cleanup == "confirmed" and not bool(flags & flag),
                    stopped=stopped,
                    error_code=(f"WORKER-CLEANUP-{flag.name}" if bool(flags & flag) else ""),
                    late_owner=late_owner,
                    first_failure=(f"WORKER-CLEANUP-{flag.name}" if bool(flags & flag) else None),
                )
                for flag in WorkerCleanupFailure
            )
        else:
            late_owner = False
        confirmed = service_cleanup == "confirmed" and self._handles == "closed"
        drained = self._tree == "released" and self._ports in {"released", "not_tracked"}
        first_failure = next((item.first_failure for item in cleanup_receipts if item.first_failure), None)
        if first_failure is None and self.error_code:
            first_failure = self.error_code
        self.last_stop = StopReceipt(
            round((self._clock() - self._stop_started) * 1000), self._stop_signal,
            self._force_result, self._tree, self._ports, self._handles, self.error_code,
            exit_code, service_cleanup, cleanup_failures,
            worker_pid=pid if type(pid) is int and pid > 0 else None,
            startup_failure=startup_failure, probe_failure=probe_failure,
            startup_failure_code=startup_failure_code,
            answer_request_code=answer_request_code,
            retired_after_fault=self._fault_retiring,
            worker_failure=worker_failure,
            cleanup_pending_at_force=self._cleanup_pending_at_force,
            attempt=max(1, self._stop_attempt), confirmed=confirmed, drained=drained,
            late_owner=late_owner, first_failure=first_failure,
            cleanup_receipts=cleanup_receipts,
        )

    def _stop_failed(self, code: str) -> None:
        self.error_code = code
        self._fault_retiring = False
        self._reopen_at = None
        self.state = ProcessState.FAILED
        self._record_stop()

    def _fail_expired_release_check(self) -> None:
        if self._release_deadline is not None and self._clock() >= self._release_deadline:
            code = ("PROCESS-RELEASE-CHECK" if "check_failed" in (self._tree, self._ports)
                    else "PROCESS-RESOURCES-BUSY")
            self._stop_failed(code)

    def _finish_stop(self, worker: SessionProcess) -> None:
        try:
            if self._retire_transport is not None:
                transport_retired = self._retire_transport(worker)
                # The original transport can contribute port receipts after
                # the first release check. Include them before closing handles.
                if not self._released(worker):
                    self._fail_expired_release_check()
                    return
                if not transport_retired:
                    if self._release_deadline is not None and self._clock() >= self._release_deadline:
                        self._handles = "failed"
                        self._stop_failed("PROCESS-HANDLE-CLOSE")
                    return
            worker.close()
        except Exception:
            self._tree, self._ports = getattr(worker, "release_status", (self._tree, self._ports))
            self._handles = "failed"
            self._stop_failed("PROCESS-HANDLE-CLOSE")
            return
        self._handles = "closed"
        self.error_code = "PROCESS-STOP-SEND" if self._stop_signal == "failed" else ""
        self._record_stop()
        self.worker = None
        self._deadline = self._release_deadline = None
        self._force_attempted = False
        fault_retiring, self._fault_retiring = self._fault_retiring, False
        if fault_retiring and self._revise_reopen_delay is not None:
            # The original worker may have recorded a fault before STOP but
            # after the parent classified its missing progress or broken pipe.
            # Explicit END and FULL_EXIT cancel this reconsideration entirely.
            proposed = None if self._reopen_at is None else self._reopen_at - self._stop_started
            revised = self._revise_reopen_delay(worker, proposed)
            if revised != proposed:
                self._reopen_at = None if revised is None else self._stop_started + revised
        self._maybe_reopen()

    def _maybe_reopen(self) -> None:
        if self.exit_requested or self._reopen_at is None:
            self.state = ProcessState.EXITED if self.exit_requested else ProcessState.IDLE
            return
        if self._clock() < self._reopen_at:
            return
        self._reopen_at = None
        # Revalidating capture protection can run a nested Qt event loop.
        # Keep the handoff pending so END can revoke it and a nested tick
        # cannot treat the old scene as finished or start another worker.
        self._checking_reopen = True
        try:
            allowed = self._can_reopen is None or self._can_reopen()
        finally:
            self._checking_reopen = False
        if self.state is not ProcessState.STOPPING or self.worker is not None or self._reopen_at is not None:
            return
        self.state = ProcessState.IDLE
        if allowed:
            self.start()
