"""Bounded, metadata-only diagnostics; never an owner of interview state.

``emit`` only validates an already typed event and enqueues it. One background
writer owns disk operations. A directory-wide OS lock serializes quota changes
across processes; a leased current segment cannot be removed by another writer.
No arbitrary payload, exception, text, path or URL fields are accepted.
"""

from __future__ import annotations

import asyncio
import errno
import heapq
import json
import math
import os
import re
import stat
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

MIB = 1024 * 1024
MAX_EVENT_BYTES = 16 * 1024
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}\Z")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,95}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_SECRET = re.compile(r"(?i)(?:^(?:sk|key|token)-.{8,}$|^eyJ[^.]*\.[^.]+\.[^.]+$)")
SEGMENT_NAME = re.compile(
    r"diag-v1-(?P<run>[A-Za-z0-9][A-Za-z0-9_-]{0,63})-"
    r"(?P<pid>[0-9]+)-(?P<instance>[a-f0-9]{32})-(?P<part>[0-9]{8})\.jsonl\Z"
)
MAX_DIRECTORY_ENTRIES = 16_384

if TYPE_CHECKING:
    from .diagnostic_records import ValidatedDiagnosticRecord


def _identifier(value: str, *, empty: bool = True) -> None:
    if type(value) is not str or (not value and not empty):
        raise ValueError("diagnostic_identifier_invalid")
    if value and (not _IDENTIFIER.fullmatch(value) or _SECRET.search(value)):
        raise ValueError("diagnostic_identifier_invalid")


def _symbol(value: str, *, empty: bool = False) -> None:
    if type(value) is not str or (not value and not empty):
        raise ValueError("diagnostic_symbol_invalid")
    if value and (not _SYMBOL.fullmatch(value) or _SECRET.search(value)):
        raise ValueError("diagnostic_symbol_invalid")


def _integer(value: int | None, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ValueError("diagnostic_integer_invalid")


def _signed_integer(value: int | None) -> None:
    """Bound invalid acoustic timestamps without normalizing their values."""
    if value is not None and (type(value) is not int or not -(2**63) <= value <= 2**63 - 1):
        raise ValueError('diagnostic_signed_integer_invalid')


class DiagnosticStage(str, Enum):
    STARTUP = "startup"
    AUDIO = "audio"
    ASR = "asr"
    QUESTION = "question"
    RETRIEVAL = "retrieval"
    REQUEST = "request"
    PERSISTENCE = "persistence"
    PRESENTATION = "presentation"
    SHUTDOWN = "shutdown"
    RELEASE = "release"
    DIAGNOSTICS = "diagnostics"


class DiagnosticState(str, Enum):
    STARTED = "started"
    ACCEPTED = "accepted"
    WAITING = "waiting"
    CONFIRMED = "confirmed"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DROPPED = "dropped"
    INCOMPLETE = "incomplete"


class DiagnosticLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class DiagnosticScope:
    """A copied identity projection; this type cannot assign a revision."""

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int

    def __post_init__(self) -> None:
        for value in (self.project_id, self.pack_epoch, self.session_id, self.question_id):
            _identifier(value, empty=False)
        _integer(self.revision)


@dataclass(frozen=True, slots=True)
class AsrDiagnosticIdentity:
    """Source identity before logical-question assignment.

    The first four positional fields preserve the original diagnostic schema.
    Current capture owners provide a real capture ID and source scope, rather
    than a fabricated integer generation or a not-yet-assigned question scope.
    """

    stream_id: str
    utterance_id: str
    segment_revision: int
    capture_generation: int | None
    capture_id: str = ""
    project_id: str = ""
    pack_epoch: str = ""
    session_id: str = ""
    start_sample: int | None = None
    end_sample: int | None = None
    start_monotonic_ms: int | None = None
    end_monotonic_ms: int | None = None
    observed_monotonic_ms: int | None = None

    def __post_init__(self) -> None:
        _identifier(self.stream_id, empty=False)
        _identifier(self.utterance_id, empty=False)
        _integer(self.segment_revision)
        _integer(self.capture_generation, optional=True)
        source_owner = (self.capture_id, self.project_id, self.pack_epoch, self.session_id)
        for value in source_owner:
            _identifier(value)
        if any(source_owner):
            for value in source_owner:
                _identifier(value, empty=False)
        elif self.capture_generation is None:
            raise ValueError("diagnostic_asr_capture_identity_missing")
        acoustic = (
            self.start_sample, self.end_sample, self.start_monotonic_ms,
            self.end_monotonic_ms, self.observed_monotonic_ms,
        )
        for sample_or_observation in (self.start_sample, self.end_sample, self.observed_monotonic_ms):
            _integer(sample_or_observation, optional=True)
        for clock_ms in (self.start_monotonic_ms, self.end_monotonic_ms):
            _signed_integer(clock_ms)
        if any(value is not None for value in acoustic):
            if any(value is None for value in acoustic) or not all(source_owner):
                raise ValueError('diagnostic_asr_acoustic_identity_incomplete')


@dataclass(frozen=True, slots=True)
class RuntimeDiagnosticMetrics:
    """Fixed legacy health/timing projection, including cached GPU counters."""

    stream_id: str = ""
    model_loaded: bool | None = None
    cuda_warmed: bool | None = None
    engine_healthy: bool | None = None
    engine_failed: bool | None = None
    active_streams: int | None = None
    service_error_count: int | None = None
    pcm_samples: int | None = None
    stream_sequence: int | None = None
    owners_attempted: int | None = None
    owners_confirmed: int | None = None
    owners_remaining: int | None = None
    owners_retired: int | None = None
    recovery_probes: int | None = None
    audio_duration_ms: float | None = None
    timeout_ms: float | None = None
    gpu_used_mib: float | None = None
    gpu_free_mib: float | None = None
    gpu_total_mib: float | None = None
    gpu_utilization_pct: float | None = None
    task_generation: int | None = None
    capture_generation: int | None = None
    clock_spans: int | None = None
    pinned_clocks: int | None = None
    pending_finals: int | None = None
    sent_samples: int | None = None
    capture_samples: int | None = None
    wire_samples: int | None = None
    sender_done: bool | None = None
    receiver_done: bool | None = None
    send_locked: bool | None = None

    def __post_init__(self) -> None:
        _identifier(self.stream_id)
        for flag in (self.model_loaded, self.cuda_warmed, self.engine_healthy, self.engine_failed,
                     self.sender_done, self.receiver_done, self.send_locked):
            if flag is not None and type(flag) is not bool:
                raise ValueError("diagnostic_flag_invalid")
        for count in (self.active_streams, self.service_error_count, self.pcm_samples,
                      self.stream_sequence, self.owners_attempted, self.owners_confirmed,
                      self.owners_remaining, self.owners_retired, self.recovery_probes,
                      self.task_generation, self.capture_generation, self.clock_spans,
                      self.pinned_clocks, self.pending_finals, self.sent_samples,
                      self.capture_samples, self.wire_samples):
            _integer(count, optional=True)
        for number in (self.audio_duration_ms, self.timeout_ms, self.gpu_used_mib,
                       self.gpu_free_mib, self.gpu_total_mib, self.gpu_utilization_pct):
            if number is not None and (type(number) not in (int, float)
                                      or not math.isfinite(number) or not 0 <= number <= 1e12):
                raise ValueError("diagnostic_number_invalid")
        if self.gpu_utilization_pct is not None and self.gpu_utilization_pct > 100:
            raise ValueError("diagnostic_gpu_utilization_invalid")


@dataclass(frozen=True, slots=True)
class CloudUsageMetrics:
    """Optional original-task facts; absent dimensions are never charged zero."""

    lane: str
    model: str
    generation: int
    phases: tuple[str, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_seconds: float | None = None
    observed_fields: tuple[str, ...] = ()
    coverage_lost: bool = False
    provenance_conflict: bool = False

    def __post_init__(self):
        from .asr.cloud_protocol import SUPPORTED_MODELS
        if (type(self.lane) is not str or type(self.model) is not str
                or self.lane not in {"interviewer", "candidate"}
                or self.model not in SUPPORTED_MODELS | {"unknown"}):
            raise ValueError("diagnostic_cloud_usage_identity")
        _integer(self.generation)
        allowed = {"discovered", "open_requested", "started", "remote_terminal",
                   "close_requested", "close_confirmed", "close_unconfirmed"}
        if (type(self.phases) is not tuple or len(self.phases) > len(allowed)
                or any(type(value) is not str for value in self.phases)
                or len(set(self.phases)) != len(self.phases) or set(self.phases) - allowed):
            raise ValueError("diagnostic_cloud_usage_phases")
        if (type(self.observed_fields) is not tuple or len(self.observed_fields) > 3
                or any(type(value) is not str for value in self.observed_fields)
                or len(set(self.observed_fields)) != len(self.observed_fields)
                or set(self.observed_fields) - {"input_tokens", "output_tokens", "duration"}):
            raise ValueError("diagnostic_cloud_usage_fields")
        for name, value in (("input_tokens", self.input_tokens),
                            ("output_tokens", self.output_tokens), ("duration", self.duration_seconds)):
            if (name in self.observed_fields) != (value is not None):
                raise ValueError("diagnostic_cloud_usage_missing_dimension")
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                                      or value < 0 or value > 2**63 - 1):
                raise ValueError("diagnostic_cloud_usage_number")
            if name != "duration" and value is not None and type(value) is not int:
                raise ValueError("diagnostic_cloud_usage_tokens")
        if type(self.coverage_lost) is not bool or type(self.provenance_conflict) is not bool:
            raise ValueError("diagnostic_cloud_usage_coverage")


@dataclass(frozen=True, slots=True)
class DiagnosticEvent:
    """Closed metadata envelope. Never pass user text as an identifier/code."""

    name: str
    stage: DiagnosticStage
    state: DiagnosticState
    level: DiagnosticLevel = DiagnosticLevel.INFO
    scope: DiagnosticScope | None = None
    asr: AsrDiagnosticIdentity | None = None
    runtime: RuntimeDiagnosticMetrics | None = None
    cloud_usage: CloudUsageMetrics | None = None
    answer_id: str = ""
    attempt_id: str = ""
    request_id: str = ""
    operation_id: str = ""
    parent_operation_id: str = ""
    cause_event_id: str = ""
    error_code: str = ""
    cause_error_code: str = ""
    error_type: str = ""
    elapsed_ms: float | None = None
    queue_depth: int | None = None
    byte_count: int | None = None
    character_count: int | None = None
    content_sha256: str = ""
    receipt_sha256: str = ""
    event_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        _symbol(self.name)
        if type(self.event_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", self.event_id):
            raise ValueError("diagnostic_event_id_invalid")
        if not isinstance(self.stage, DiagnosticStage):
            raise ValueError("diagnostic_stage_invalid")
        if not isinstance(self.state, DiagnosticState):
            raise ValueError("diagnostic_state_invalid")
        if not isinstance(self.level, DiagnosticLevel):
            raise ValueError("diagnostic_level_invalid")
        if self.scope is not None and type(self.scope) is not DiagnosticScope:
            raise ValueError("diagnostic_scope_invalid")
        if self.asr is not None and type(self.asr) is not AsrDiagnosticIdentity:
            raise ValueError("diagnostic_asr_identity_invalid")
        if self.runtime is not None and type(self.runtime) is not RuntimeDiagnosticMetrics:
            raise ValueError("diagnostic_runtime_metrics_invalid")
        if self.cloud_usage is not None and type(self.cloud_usage) is not CloudUsageMetrics:
            raise ValueError("diagnostic_cloud_usage_invalid")
        if self.cloud_usage is not None and (
                self.name != "asr.task.observed" or self.stage is not DiagnosticStage.ASR
                or self.state is not DiagnosticState.ACCEPTED
                or not re.fullmatch(r"[a-f0-9]{32}", self.request_id)):
            raise ValueError("diagnostic_cloud_usage_observation_semantics")
        for value in (self.answer_id, self.attempt_id, self.request_id, self.operation_id,
                      self.parent_operation_id, self.cause_event_id):
            _identifier(value)
        for value in (self.error_code, self.cause_error_code, self.error_type):
            _symbol(value, empty=True)
        for value in (self.content_sha256, self.receipt_sha256):
            if type(value) is not str or (value and not _HASH.fullmatch(value)):
                raise ValueError("diagnostic_hash_invalid")
        for count in (self.queue_depth, self.byte_count, self.character_count):
            _integer(count, optional=True)
        if self.elapsed_ms is not None and (
            type(self.elapsed_ms) not in (int, float)
            or not math.isfinite(self.elapsed_ms) or not 0 <= self.elapsed_ms <= 1e12
        ):
            raise ValueError("diagnostic_elapsed_invalid")

    def coalescing_key(self) -> tuple[object, ...]:
        return tuple(getattr(self, item.name) for item in fields(self) if item.name != "event_id")


@dataclass(frozen=True, slots=True)
class DiagnosticStats:
    accepted: int = 0
    written: int = 0
    dropped_normal: int = 0
    dropped_error: int = 0
    dropped_duplicate: int = 0
    rejected_invalid: int = 0
    rejected_closed: int = 0
    write_failures: int = 0
    retention_segments: int = 0
    retention_bytes: int = 0
    quota_rejections: int = 0
    queued: int = 0
    writer_alive: bool = False
    last_error_code: str = ""


@dataclass(frozen=True, slots=True)
class DiagnosticFault:
    """Latest observed failure metadata; admission is not a durable receipt."""

    event_id: str
    stage: DiagnosticStage
    error_code: str
    cause_error_code: str
    admitted: bool
    observed_utc: str = ""
    scope: DiagnosticScope | None = None
    asr: AsrDiagnosticIdentity | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticCloseReceipt:
    accepting: bool
    queue_drained: bool
    writer_stopped: bool
    close_confirmed: bool
    final_summary_written: bool
    stats: DiagnosticStats
    segment_close_error_code: str = ""


def checked_path(path: Path, *, require_file: bool = False) -> Path:
    """Reject links/junctions in every existing ancestor; never follow them."""
    path = Path(os.path.abspath(path))
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("diagnostic_reparse_path")
        if part != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError("diagnostic_parent_not_directory")
    if require_file:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("diagnostic_file_not_exclusive_regular")
    return path


def _open_regular(path: Path, flags: int) -> BinaryIO:
    checked_path(path)
    descriptor = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(descriptor)
        current = checked_path(path, require_file=True).stat()
        if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("diagnostic_file_changed")
        return os.fdopen(descriptor, "r+b", buffering=0)
    except BaseException:
        os.close(descriptor)
        raise


class _FileLease:
    """One-byte OS lock; stale files are harmless and PID reuse is irrelevant."""

    def __init__(self, path: Path, *, timeout: float = 0.0) -> None:
        self.path = path
        self.file = _open_regular(path, os.O_RDWR | os.O_CREAT)
        self._close_unconfirmed = False
        try:
            if os.fstat(self.file.fileno()).st_size == 0:
                self.file.write(b"0")
            deadline = time.monotonic() + timeout
            while True:
                try:
                    self.file.seek(0)
                    if sys.platform == "win32":
                        import msvcrt
                        msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError("diagnostic_writer_busy") from None
                    time.sleep(0.005)
        except BaseException:
            self.file.close()
            raise

    def close(self) -> None:
        if self._close_unconfirmed:
            raise OSError("diagnostic_segment_close_unconfirmed")
        try:
            self.file.close()  # Closing the only handle releases the OS lock.
        except BaseException:
            # A detached wrapper has nothing left to close on a recheck.
            self._close_unconfirmed = self.file.closed
            raise

    def __enter__(self) -> _FileLease:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class _QueuedEvent:
    event: DiagnosticEvent
    event_id: str
    utc: str
    monotonic_ns: int
    process_sequence: int


class DiagnosticSink:
    """Non-blocking producer, bounded queues, and one asynchronous disk owner.

    All application processes MUST use the same ``root`` for the global quota.
    Different roots are intentionally separate stores, not a hidden global scan.
    """

    def __init__(
        self, root: Path, *, run_id: str, release_version: str = "",
        generation: str = "", source_sha256: str = "", normal_capacity: int = 1024,
        error_capacity: int = 64, segment_bytes: int = 8 * MIB,
        total_bytes: int = 100 * MIB, retention_seconds: float = 7 * 86400,
    ) -> None:
        if type(run_id) is not str or not _RUN_ID.fullmatch(run_id) or _SECRET.search(run_id):
            raise ValueError("diagnostic_run_id_invalid")
        _identifier(release_version)
        _identifier(generation)
        if type(source_sha256) is not str or (source_sha256 and not _HASH.fullmatch(source_sha256)):
            raise ValueError("diagnostic_source_hash_invalid")
        if (type(normal_capacity) is not int or type(error_capacity) is not int
                or not (1 <= normal_capacity <= 65536 and 1 <= error_capacity <= 1024)):
            raise ValueError("diagnostic_capacity_invalid")
        if (type(segment_bytes) is not int or type(total_bytes) is not int
                or not (2048 <= segment_bytes <= 8 * MIB and segment_bytes <= total_bytes <= 100 * MIB)):
            raise ValueError("diagnostic_quota_invalid")
        if (type(retention_seconds) not in (int, float) or not math.isfinite(retention_seconds)
                or not 0 < retention_seconds <= 7 * 86400):
            raise ValueError("diagnostic_retention_invalid")
        self.root = Path(os.path.abspath(root))  # No filesystem work on construction/emit.
        self.run_id = run_id
        self.release_version = release_version
        self.generation = generation
        self.source_sha256 = source_sha256
        self.normal_capacity = normal_capacity
        self.error_capacity = error_capacity
        self.segment_bytes = segment_bytes
        self.total_bytes = total_bytes
        self.retention_seconds = retention_seconds
        self.instance_id = uuid4().hex
        self._pid = os.getpid()
        self._condition = threading.Condition()
        self._normal: deque[_QueuedEvent] = deque()
        self._errors: deque[_QueuedEvent] = deque()
        self._normal_keys: Counter[tuple[object, ...]] = Counter()
        self._counts: Counter[str] = Counter()
        self._last_error = ""
        self._last_fault: DiagnosticFault | None = None
        self._sequence = 0
        self._accepting = True
        self._stop = False
        self._writing = False
        self._flush_request = 0
        self._flush_completed = 0
        self._summary_written = False
        self._final_summary_written = False
        self._part = 0
        self._segment: Path | None = None
        self._segment_lease: _FileLease | None = None
        self._segment_retiring = False
        self._segment_close_error_code = ""
        self._segment_close_waiting = False
        self._writer_exiting = False
        self._async_close: asyncio.Task[DiagnosticCloseReceipt] | None = None
        self._thread = threading.Thread(target=self._run, name="diagnostic-writer", daemon=True)
        self._writer_started = False
        try:
            self._thread.start()
            self._writer_started = True
        except (RuntimeError, OSError):
            # Lack of diagnostic resources must not prevent an interview.
            # Keep this failed sink as the sole route; never fall back to an
            # unbounded synchronous writer or pretend a summary was saved.
            self._accepting = False
            self._stop = True
            self._counts["write_failures"] += 1
            self._last_error = "diagnostic_writer_start_failed"

    def _queued(self, event: DiagnosticEvent) -> _QueuedEvent:
        self._sequence += 1
        return _QueuedEvent(event, event.event_id, datetime.now(UTC).isoformat(),
                            time.monotonic_ns(), self._sequence)

    def emit(self, event: DiagnosticEvent) -> bool:
        """Return admission only. False never means the interview operation failed."""
        with self._condition:
            if type(event) is DiagnosticEvent and (
                event.state is DiagnosticState.FAILED or event.level is DiagnosticLevel.ERROR
            ):
                # Keep one bounded observation even if a full queue loses the
                # record. The UI must distinguish this ID from a saved event.
                self._last_fault = DiagnosticFault(
                    event.event_id, event.stage, event.error_code, event.cause_error_code, False,
                    observed_utc=datetime.now(UTC).isoformat(),
                    scope=replace(event.scope) if event.scope is not None else None,
                    asr=replace(event.asr) if event.asr is not None else None,
                )
            if not self._accepting:
                self._counts["rejected_closed"] += 1
                return False
            if type(event) is not DiagnosticEvent:
                self._counts["rejected_invalid"] += 1
                return False
            if event.level is DiagnosticLevel.ERROR:
                if len(self._errors) >= self.error_capacity:
                    self._counts["dropped_error"] += 1
                    return False
                self._errors.append(self._queued(event))
            else:
                key = event.coalescing_key()
                if len(self._normal) >= self.normal_capacity:
                    if self._normal_keys[key]:
                        self._counts["dropped_duplicate"] += 1
                        return False
                    duplicate = next((item for item in self._normal
                                      if self._normal_keys[item.event.coalescing_key()] > 1), None)
                    if duplicate is None:
                        self._counts["dropped_normal"] += 1
                        return False
                    self._normal.remove(duplicate)
                    self._normal_keys[duplicate.event.coalescing_key()] -= 1
                    self._counts["dropped_duplicate"] += 1
                self._normal.append(self._queued(event))
                self._normal_keys[key] += 1
            self._counts["accepted"] += 1
            if self._last_fault is not None and self._last_fault.event_id == event.event_id:
                self._last_fault = replace(self._last_fault, admitted=True)
            self._condition.notify()
            return True

    def latest_fault(self) -> DiagnosticFault | None:
        """Read the diagnostic projection without any disk or business access."""
        with self._condition:
            return self._last_fault

    def stats(self) -> DiagnosticStats:
        with self._condition:
            counts = {f.name: self._counts[f.name] for f in fields(DiagnosticStats)
                      if f.name not in {"queued", "writer_alive", "last_error_code"}}
            return DiagnosticStats(**counts, queued=len(self._normal) + len(self._errors),
                                   writer_alive=self._thread.is_alive(), last_error_code=self._last_error)

    def reject_invalid(self) -> None:
        """Count an adapter validation failure without emitting unsafe data."""
        with self._condition:
            self._counts["rejected_invalid"] += 1

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait for queued writes and an on-disk loss summary; never an interview gate."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            if not self._thread.is_alive():
                return self._summary_written
            if not self._stop:
                self._flush_request += 1
                self._condition.notify()
            target = self._flush_request
            while self._flush_completed < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return self._summary_written

    def close(self, timeout: float = 2.0) -> DiagnosticCloseReceipt:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            if not self._stop:
                self._accepting = False
                self._stop = True
                self._flush_request += 1
                self._condition.notify_all()
            elif self._segment_close_waiting:
                # Recheck the original lease on its own writer, without
                # repeating the close summary or starting a second writer.
                self._segment_close_waiting = False
                self._condition.notify_all()
            if self._writer_started:
                self._condition.wait_for(
                    lambda: self._writer_exiting or self._segment_close_waiting,
                    max(0.0, deadline - time.monotonic()),
                )
            exiting = self._writer_exiting
        if exiting:
            self._thread.join(max(0.0, deadline - time.monotonic()))
        with self._condition:
            snapshot = self.stats()
            drained = not snapshot.queued and not self._writing
            stopped = not snapshot.writer_alive
            confirmed = drained and stopped and self._segment_lease is None
            return DiagnosticCloseReceipt(False, drained, stopped, confirmed,
                                          self._final_summary_written, snapshot,
                                          self._segment_close_error_code)

    async def aclose(self, timeout: float = 2.0) -> DiagnosticCloseReceipt:
        """A cancelled observer leaves the same close owner running."""
        if (self._async_close is None or (self._async_close.done()
                                        and not self._async_close.result().close_confirmed)):
            # A timed-out observation is not a permanent terminal receipt. Once
            # that observer finishes, another wait may observe the same writer
            # stopping; no second writer or resource owner is created.
            self._async_close = asyncio.create_task(asyncio.to_thread(self.close, timeout))
        return await asyncio.shield(self._async_close)

    def _run(self) -> None:
        error_burst = 0
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: bool(self._normal or self._errors)
                                             or self._flush_request > self._flush_completed or self._stop)
                    if self._errors and (error_burst < 8 or not self._normal):
                        item = self._errors.popleft()
                        error_burst += 1
                    elif self._normal:
                        item = self._normal.popleft()
                        key = item.event.coalescing_key()
                        self._normal_keys[key] -= 1
                        if not self._normal_keys[key]:
                            del self._normal_keys[key]
                        error_burst = 0
                    else:
                        item = None
                    self._writing = True
                    flush_target = self._flush_request
                    summary = item is None
                    closing_summary = summary and self._stop
                    if item is None:
                        name = "diagnostic.close_summary" if closing_summary else "diagnostic.summary"
                        item = self._queued(DiagnosticEvent(name, DiagnosticStage.DIAGNOSTICS,
                                                            DiagnosticState.CONFIRMED))
                written = self._write_safely(item)
                with self._condition:
                    self._writing = False
                    if summary:
                        self._summary_written = written
                        self._flush_completed = flush_target
                        if closing_summary:
                            self._final_summary_written = written
                    elif written:
                        self._counts["written"] += 1
                    self._condition.notify_all()
                    if closing_summary:
                        return
        finally:
            while not self._release_segment():
                if (lease := self._segment_lease) is not None and lease._close_unconfirmed:
                    # Keep the original lease and receipt. There is no
                    # descriptor left for a later writer-thread recheck.
                    break
                with self._condition:
                    self._writing = False
                    self._segment_close_waiting = True
                    self._condition.notify_all()
                    self._condition.wait_for(lambda: not self._segment_close_waiting)
            with self._condition:
                self._writing = False
                self._writer_exiting = True
                self._condition.notify_all()

    def _write_safely(self, item: _QueuedEvent) -> bool:
        try:
            data = asdict(item.event)
            record = {
                "schema_version": 1, "event_id": item.event_id, "utc": item.utc,
                "monotonic_ns": item.monotonic_ns, "process_sequence": item.process_sequence,
                "process_id": self._pid, "instance_id": self.instance_id, "run_id": self.run_id,
                "release_version": self.release_version, "generation": self.generation,
                "source_sha256": self.source_sha256, "event": data,
                "sink_counters": {key: value for key, value in asdict(self.stats()).items()
                                  if key not in {"queued", "writer_alive", "last_error_code"}},
            }
            payload = (json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n").encode()
            if len(payload) > min(MAX_EVENT_BYTES, self.segment_bytes):
                raise ValueError("diagnostic_event_too_large")
            checked_path(self.root)
            self.root.mkdir(parents=True, exist_ok=True)
            checked_path(self.root)
            with _FileLease(self.root / "diagnostic-v1.writer.lock", timeout=0.2):
                current_size = (self._segment.stat().st_size
                                if self._segment is not None and self._segment.exists() else 0)
                if (self._segment_retiring or self._segment is None
                        or current_size + len(payload) > self.segment_bytes):
                    if not self._release_segment():
                        with self._condition:
                            self._counts["write_failures"] += 1
                        return False
                    self._part += 1
                    self._segment = self.root / (
                        f"diag-v1-{self.run_id}-{self._pid}-{self.instance_id}-{self._part:08d}.jsonl")
                    self._segment_lease = _FileLease(self._segment.with_suffix(".lease"))
                self._retain(len(payload))
                with _open_regular(self._segment, os.O_RDWR | os.O_CREAT | os.O_APPEND) as output:
                    pending = memoryview(payload)
                    while pending:
                        count = output.write(pending)
                        if count is None or count <= 0:
                            raise OSError("diagnostic_short_write")
                        pending = pending[count:]
            return True
        except Exception as exc:
            # Never format the exception: paths, URLs and credentials can be in it.
            code = "diagnostic_write_failed"
            if isinstance(exc, TimeoutError):
                code = "diagnostic_writer_busy"
            elif isinstance(exc, ValueError) and str(exc) in {
                "diagnostic_reparse_path", "diagnostic_file_not_exclusive_regular",
                "diagnostic_quota_protected", "diagnostic_event_too_large", "diagnostic_file_changed",
                "diagnostic_directory_limit",
            }:
                code = str(exc)
            with self._condition:
                self._counts["write_failures"] += 1
                if code == "diagnostic_quota_protected":
                    self._counts["quota_rejections"] += 1
                self._last_error = code
            # A partial line cannot be reused. Keep a failed lease release
            # separate from the original write fault.
            self._release_segment()
            return False

    def _release_segment(self) -> bool:
        lease = self._segment_lease
        if lease is not None:
            try:
                lease.close()
            except Exception:
                self._segment_retiring = True
                with self._condition:
                    self._segment_close_error_code = "diagnostic_segment_close_unconfirmed"
                    if not self._last_error:
                        self._last_error = self._segment_close_error_code
                return False
            # Do not unlink after releasing the lock.  A new writer can acquire
            # the same lease path between close() and unlink(), and Windows
            # cannot safely unlink while the old handle is still locked.  Lease
            # files are intentionally harmless stale markers and are ignored by
            # segment retention and liveness checks.
            self._segment_lease = None
        self._segment = None
        self._segment_retiring = False
        return True

    def _retain(self, incoming: int) -> None:
        segments: list[tuple[float, Path, int]] = []
        total = 0
        with os.scandir(self.root) as entries:
            for index, entry in enumerate(entries):
                if index >= MAX_DIRECTORY_ENTRIES:
                    # Retention can safely use the quota only after a complete scan.
                    raise ValueError("diagnostic_directory_limit")
                if not SEGMENT_NAME.fullmatch(entry.name):
                    continue
                path = self.root / entry.name
                checked_path(path, require_file=True)
                info = path.stat()
                total += info.st_size
                # Negative mtime keeps the oldest 512 entries in bounded memory.
                item = (-info.st_mtime, path, info.st_size)
                if len(segments) < 512:
                    heapq.heappush(segments, item)
                elif item > segments[0]:
                    heapq.heapreplace(segments, item)
        cutoff = time.time() - self.retention_seconds
        for negative_modified, path, size in sorted(segments, reverse=True):
            modified = -negative_modified
            if modified >= cutoff and total + incoming <= self.total_bytes:
                continue
            if path == self._segment:
                continue
            lease_path = path.with_suffix(".lease")
            try:
                lease = _FileLease(lease_path)
            except TimeoutError:
                continue  # A live writer owns this exact segment, regardless of PID reuse.
            try:
                checked_path(path, require_file=True).unlink()
                total -= size
                with self._condition:
                    self._counts["retention_segments"] += 1
                    self._counts["retention_bytes"] += size
            finally:
                lease.close()
            # Keep the marker. Closing the old lease releases its OS lock, but
            # a new writer may acquire the same path before this pass returns.
            # Deleting by name here could remove that new owner's marker.
        if total + incoming > self.total_bytes:
            raise ValueError("diagnostic_quota_protected")


def validate_record(value: object) -> ValidatedDiagnosticRecord:
    """Validate raw JSON into a closed, typed record before export."""
    from .diagnostic_records import parse_record
    return parse_record(value)
