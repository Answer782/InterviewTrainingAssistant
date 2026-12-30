"""Desktop transport for one disposable worker; no interview business state."""
from __future__ import annotations

import asyncio
import logging
import math
import pickle
import queue
import re
import sys
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

from ..answer.deepseek_api import safe_deepseek_failure_code
from ..answer_preferences import AnswerExpressionPreferences, AnswerPreferenceSlot
from ..asr.cloud_protocol import SAFE_ASR_CODES
from ..audio.backends import native_audio_operation_active
from ..config import (
    CONSENT_STATEMENT,
    LIVE_ANSWER_SETTINGS,
    LIVE_DISPLAY_SETTINGS,
    PHONE_READER_FIELDS,
    SETTINGS_WRITE_LOCK_SECONDS,
    PhoneReaderPreferences,
    SettingsLoadState,
    SettingsStore,
)
from ..screen_capture.windows import WINDOW_CAPTURE_ERRORS
from ..session.process_owner import ProcessSpawnRollbackPending, spawn_process
from ..session.speaker_transcripts import TranscriptSpeaker
from ..web.session_phone_server import RECEIPT_COMMANDS, RECENT_ANSWERS_LIMIT
from .audio_probe import run_audio_probe_process
from .gte_preparation import GteIndexPreparation
from .gui_guardian import (
    GUI_FIRST_PROGRESS_SECONDS,
    GUI_STEADY_PROGRESS_SECONDS,
    GuiProgressWatchdog,
    valid_progress_time,
)
from .index_priority import IndexPriority
from .process_lifecycle import (
    ASR_TRANSPORT_FAULT_CODES,
    AUDIO_ENDPOINT_RECEIPT_BYTES,
    ESTABLISHED_SESSION_STOP_GRACE_SECONDS,
    PROCESS_RELEASE_CHECK_SECONDS,
    PROCESS_STOP_GRACE_SECONDS,
    RECENT_ASR_PROGRESS_SECONDS,
    ProcessState,
    SessionProcessLifecycle,
    StopReceipt,
    classify_worker_fault,
    is_answer_terminal_failure,
    read_answer_worker_failure,
    read_worker_failure,
    safe_audio_probe_failure,
    worker_reopen_delay,
)
from .qwen_warmup import QwenWarmup
from .session_audio import find_capture_endpoint
from .session_diagnostics import (
    ACTION_LABELS,
    ACTION_STATUSES,
    AUDIO_FAILURE_CATEGORY,
    DETAIL_CATEGORY,
    DETAIL_SECONDS,
    MATERIAL_MISMATCH_CATEGORY,
    REPORT_CATEGORIES,
    SCREENSHOT_BACKEND_LABELS,
    SESSION_STATUS_CATEGORY,
    AutomaticDiagnosticWriter,
    automatic_diagnostic_path,
    diagnostic_overview,
    recent_automatic_diagnostics,
    reproduction_report,
    reproduction_step,
    safe_application_frames,
    safe_asr_disconnect,
    safe_audio_queue,
    safe_audio_startup,
    safe_capture_failure,
    safe_capture_gap,
    safe_label,
    safe_response_byte_limit,
    write_diagnostic_report,
)
from .session_host import run_session_process
from .session_standby import SessionStandby, same_worker_settings
from .transcript_archive import TranscriptArchive

# Undo restores only ordinary preferences. Cloud, phone and capture authority
# keep their latest explicit settings even if they changed in the same save.
_UNDOABLE_PREFERENCES = (
    "interviewer_final_delay_ms", "audio_recovery_buffer_seconds",
    "show_candidate_transcript", "reading_font_size", "reading_line_height", "reading_theme", "reading_layout",
    "window_shortcuts",
    "desktop_color_scheme", "active_project_id", "microphone_device_id", "loopback_device_id", "recovery_mode",
    "answer_detail_level", "answer_tone", "answer_structure", "answer_language_preference",
    "answer_project_code_languages", "answer_project_overrides", "answer_oral_duration",
    "strict_unverified_personal_facts", "cloud_asr_project_vocabulary", "cloud_asr_project_languages",
    "screen_capture_display_id", *PHONE_READER_FIELDS,
)


_AUDIO_RETURN_CHECK_SECONDS = 3.0
_TRANSCRIPT_EXIT_NOTICE_SECONDS = 3.0
_SETTINGS_WRITE_RETRY_SECONDS = 0.1
_WORKER_READ_LIMIT = 64
# Cover local preparation, the cloud open and task handshake, and device startup.
# The replacement may also need two stability probes on its new connection.
_SESSION_START_SECONDS = 60.0
_NETWORK_RECHECK_START_SECONDS = 75.0
_NETWORK_RECHECK_DELAY_SECONDS = 25.0
_SESSION_PREPARATION_STAGES = ("START-PACK", "START-ANSWER-CONTEXT", "START-AUDIO")
_AUDIO_DEVICE_FIELDS = {
    TranscriptSpeaker.INTERVIEWER: "loopback_device_id",
    TranscriptSpeaker.CANDIDATE: "microphone_device_id",
}
_AUDIO_ROLES = {speaker.value for speaker in _AUDIO_DEVICE_FIELDS}
_AUDIO_ACTIVITY_STATES = {"waiting_pcm", "quiet", "sound_sent", "waiting_final"}
_AUDIO_GAP_CODES = ("ASR-CONNECTION-LOST", "ASR-AUDIO-GAP", "ASR-AUDIO-QUEUE-FULL",
                    "ASR-AUDIO-SOURCE", "ASR-LANE-RECOVERY-FAILED")
_PHONE_WLAN_FAILURES = {
    "address_unavailable": "PHONE-WLAN-ADDRESS-UNAVAILABLE",
    "reachability_failed": "PHONE-WLAN-REACHABILITY",
}
_REPORTED_COMMAND_FAILURES = {
    "phone_stop": {"PHONE-STOP"},
    "screenshot_capture": {"SCREEN-CAPTURE-FACTORY", "SCREEN-CAPTURE-FAILED", "SCREEN-CAPTURE-DISPLAY-ENUM",
                           "SCREEN-CAPTURE-DISPLAY-UNAVAILABLE", *WINDOW_CAPTURE_ERRORS},
    "screenshot_submit_batch": {"SCREEN-QUESTION-CAPACITY"},
    "set_interviewer_paused": {"original_endpoint_unavailable"},
}
_WORKER_EVENT_KINDS = frozenset({
    "phase", "ready", "devices", "question", "question_submitted", "previous_question_corrected",
    "automatic_topic", "transcript", "transcript_partial", "transcript_empty", "audio_state", "audio_gap",
    "candidate_audio_state", "material_strategy_downgraded",
    "audio_probe_ready", "audio_probe_levels", "audio_probe_cloud", "screenshot_pending",
    "screenshot_voice", "answer_delta", "answer_result", "answer_retry", "phone", "phone_ports",
    "application_phone_reply",
    "command_result", "diagnostic", "phone_screenshot_action", "fatal", "error",
})


def _valid_capture_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def _worker_message_kind(event) -> str | None:
    if isinstance(event, tuple):
        if not (len(event) in (2, 3, 4) and event[0] == "progress" and type(event[1]) is int and event[1] > 0):
            return None
        if len(event) == 4 and not valid_progress_time(event[3]):
            return None
        if len(event) == 3 or (len(event) == 4 and event[2] is not None):
            from ..answer.request_usage import valid_usage_rows
            usage = event[2]
            if (not isinstance(usage, dict) or usage.get("kind") != "cloud_usage"
                    or not valid_usage_rows(usage.get("token_usage", {}))
                    or any(type(usage.get(k, 0)) is not int for k in ("asr_started_tasks", "asr_tasks_with_duration"))
                    or not isinstance(usage.get("session_id"), str)
                    or type(usage.get("deepseek_requests")) is not int
                    or type(usage.get("asr_reported_seconds")) not in (type(None), int, float)
                    or not {"asr_reported_seconds", "requests_limit_reached", "asr_limit_reached",
                            "research_confirmation"} <= usage.keys()):
                return None
            if "audio_activity" in usage:
                activity = usage["audio_activity"]
                if (not isinstance(activity, dict)
                        or not activity.keys() <= _AUDIO_ROLES
                        or not all(isinstance(item, tuple) and len(item) == 2
                                   and _valid_capture_id(item[0])
                                   and isinstance(item[1], str) and item[1] in _AUDIO_ACTIVITY_STATES
                                   for item in activity.values())):
                    return None
        return "progress"
    if not isinstance(event, dict) or not isinstance(kind := event.get("kind"), str):
        return None
    if kind not in _WORKER_EVENT_KINDS:
        return None
    if kind == "fatal" and not isinstance(event.get("code", "WORKER-FAILED"), str):
        return None
    if kind in {"phone", "phone_ports"}:
        endpoints = event.get("endpoints", ())
        if not isinstance(endpoints, (list, tuple)) or not all(
            isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str)
            and type(item[1]) is int and 0 < item[1] <= 65535 for item in endpoints
        ):
            return None
    if kind == "ready":
        topics = event.get("topics", ())
        captures = event.get("audio_capture_ids", {})
        if (not isinstance(event.get("session_id"), str) or not event["session_id"]
                or not isinstance(topics, (list, tuple)) or not all(
                    isinstance(topic, dict) or isinstance(topic, (list, tuple)) and len(topic) == 2
                    for topic in topics)
                or not isinstance(captures, dict) or not captures.keys() <= _AUDIO_ROLES
                or not all(_valid_capture_id(value) for value in captures.values())):
            return None
    if kind in {"audio_state", "audio_gap"} and "capture_id" in event and not _valid_capture_id(event["capture_id"]):
        return None
    if kind in {"ready", "devices"} and not isinstance(event.get("device_options", {}), dict):
        return None
    if kind == "answer_result" and (
        not isinstance(event.get("snapshot", {}), dict) or not isinstance(event.get("latency_ms", {}), dict)
    ):
        return None
    if kind == "transcript_partial" and not all(isinstance(event.get(key), str) for key in ("utterance_id", "text")):
        return None
    return kind


def _worker_scope(value) -> tuple[str, str, str] | None:
    if not isinstance(value, dict):
        return None
    keys = ("project_id", "pack_epoch", "session_id")
    parts = tuple(value.get(key) for key in keys)
    return parts if all(type(part) is str and 0 < len(part) <= 128 for part in parts) else None


def _run_admitted_worker(target, guardian_stop_event, user_exit_event, stop_event, connection, *args,
                         session_ended=None):
    # The child reaches this entry after Job assignment. A desktop paused
    # during spawn cannot admit work after its guardian has withdrawn it.
    def stop_requested():
        return stop_event.is_set() or guardian_stop_event.is_set() or user_exit_event.is_set()

    def user_ended():
        return user_exit_event.is_set() or (session_ended is not None and bool(session_ended.value))

    if not stop_requested():
        target(SimpleNamespace(is_set=stop_requested, user_ended=user_ended), connection, *args)


@dataclass(slots=True)
class _AudioDeviceReturn:
    speaker: TranscriptSpeaker
    endpoint: str
    configured_id: str | None
    saw_absence: bool = False
    offer_name: str = ""
    next_check: float = 0.0

    def confirms_replacement(self, device, options) -> bool:
        # A mismatched READY alone cannot replace an endpoint. Require this
        # worker's actual inventory to prove both absence and the new choice.
        mic = self.speaker is TranscriptSpeaker.CANDIDATE
        devices = options.get("microphones" if mic else "loopbacks")
        if not isinstance(devices, (list, tuple)) or not all(
            isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[0], str) for row in devices
        ):
            return False
        if not devices:
            return mic and device == ""
        return (self.endpoint not in (row[0] for row in devices)
                and any(row[0] == device for row in devices))


@dataclass(slots=True)
class _CaptureActivity:
    capture_id: str | None = None
    active: bool = False
    reconnecting: bool = False
    recovery_started_ms: int | None = None
    recovery_ms: int | None = None
    state: str | None = None
    leading: tuple[str, str] | None = None
    reconnects: int = 0
    last_gap: dict | None = None
    last_sound_elapsed_ms: int | None = None

    def observe(self, sample: tuple[str, str] | None) -> None:
        if sample is None:
            self.state = None
            self.leading = None
        elif sample[0] == self.capture_id:
            if self.active:
                self.state = sample[1]
        else:
            # Progress can pass an ordered confirmation in the Outbox. Keep
            # one sample until READY/resume names this exact capture.
            self.leading = sample

    def retire(self) -> None:
        self.active = False
        self.reconnecting = False
        self.recovery_started_ms = None
        self.state = None

    def confirm(self, capture_id: str) -> None:
        if self.active and capture_id == self.capture_id:
            return
        self.capture_id = capture_id
        self.active = True
        self.reconnecting = False
        self.recovery_started_ms = None
        self.state = self.leading[1] if self.leading is not None and self.leading[0] == capture_id else None
        self.leading = None


@dataclass(slots=True)
class _CommandWriter:
    owner: object
    outgoing: queue.Queue
    stopping: threading.Event
    thread: threading.Thread


@dataclass(frozen=True, slots=True)
class _StartAdmission:
    audio_probe: bool
    clicked_at: float


@dataclass(slots=True)
class _PendingSettingsWrite:
    operation: str
    attempt: Callable[[Callable[[], bool] | None], object]
    complete: Callable[[object], bool]
    validate: Callable[[], bool]
    scope: tuple
    deadline: float
    retry_at: float
    receipt: object = None
    future: Future | None = None
    retired: bool = False
    reading: bool = False


def _measure_saved_recovery_cloud(store, paths, expected, limit, cancelled, progress):
    """A probe loses permission at the first change of owner, settings or key."""
    from ..asr.cloud_key_store import CloudAsrKeyStore, CloudCredentialError
    from .audio_recovery_probe import measure_audio_recovery

    # The real store replaces files atomically. Pin all three *before*
    # reading them, not after a potentially racing read. Checking the file
    # generation on every admission avoids parsing YAML for each 20 ms frame.
    on_disk = type(store) is SettingsStore
    def version(path):
        info = path.stat()
        return (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)

    def saved():
        return (store._read_authoritative_settings(store.paths.settings_file)
                if on_disk else store.load_result())

    denied = "已保存的设置、语音识别密钥或授权已变更，请核对后重试。"
    invalid = False
    try:
        if cancelled():
            return "检测已取消。"
        grant_files = (store.paths.consent_file, store.paths.settings_file) if on_disk else ()
        versions = tuple(version(path) for path in grant_files)
        grant = store.load_consent()
        if not grant.accepted:
            return "请先在「使用授权」确认用途。"
        current = saved()
        if (current.state is not SettingsLoadState.VALID or current.settings != expected
                or getattr(current, "repair_error_code", "")):
            return denied
        if not expected.asr_enabled or not expected.cloud_asr_endpoint:
            return "请先启用云端语音识别并保存服务地址。"
        if on_disk:
            key_path = paths.config / CloudAsrKeyStore.filename
            try:
                versions += (version(key_path),)
            except FileNotFoundError:
                return "请先保存语音识别密钥。"
            grant_files += (key_path,)
    except (OSError, ValueError):
        return denied

    def stopped(*, full=False):
        nonlocal invalid
        if invalid or cancelled():
            return True
        try:
            if on_disk and any(version(p) != v for p, v in zip(grant_files, versions)):
                invalid = True
            if not invalid and (full or not on_disk):
                current = saved()
                invalid = (current.state is not SettingsLoadState.VALID or current.settings != expected
                           or bool(getattr(current, "repair_error_code", "")) or store.load_consent() != grant)
        except (OSError, ValueError):
            invalid = True
        return invalid or cancelled()

    def report(event):
        try:
            progress(event)
        finally:
            # External progress observers can re-enter a settings write.
            stopped(full=True)

    if stopped():
        return denied
    try:
        key = CloudAsrKeyStore(paths.config).read()
    except (CloudCredentialError, OSError):
        return "无法读取语音识别密钥，请检查已保存的设置。"
    if not key:
        return "请先保存语音识别密钥。"
    try:
        if stopped(full=True):
            return denied if invalid else "检测已取消。"
        neutral = replace(expected, cloud_asr_context="", cloud_asr_vocabulary=(),
                          cloud_asr_project_vocabulary={})
        result = asyncio.run(measure_audio_recovery(
            neutral, key, max_seconds=limit, stop_requested=stopped, on_progress=report))
    except asyncio.CancelledError:
        return "检测已取消。"
    finally:
        key = None
    if result.close_confirmed and stopped(full=True):
        return denied if invalid else "检测已取消。"
    return result


class SessionDesktopRuntime:
    """Qt calls tick; only a retained worker may update the current window.

    Pipe writes run off the GUI thread. STOP uses a kernel
    event, so a full data pipe never blocks END or FULL_EXIT. The one automatic
    worker replacement budget resets only on an explicit new start.
    """

    _diagnostic_read: tuple[str, Future] | None = None
    _diagnostic_write: tuple[str, Path, Future] | None = None

    def __init__(self, window, paths, settings_store, guardian_connection, exit_event,
                 *, guardian_stop_event=None, spawn=spawn_process, on_closed=None,
                 diagnostic_build=None, session_ended=None, candidate_mute_intent=None,
                 background_transcripts=False):
        self.window, self.paths, self.settings_store = window, paths, settings_store
        self.window.material_paths = paths
        self.window.audio_buffer_cloud_check = partial(_measure_saved_recovery_cloud, settings_store, paths)
        self._index_priority = IndexPriority()
        self._qwen_warmup = QwenWarmup(paths, priority=self._index_priority)
        self.window.qwen_preparation = self._qwen_warmup
        self._gte_indexing = self.window.gte_preparation = GteIndexPreparation(
            paths, priority=self._index_priority, isolate=sys.platform == "win32",
        )
        self._gte_cleanup_retry = None
        self._gte_cleanup_retry_failed = False
        self.window.release_qwen_before_delete = self._qwen_warmup.stop
        if signal := getattr(window, "qwen_assets_changed", None):
            signal.connect(self._refresh_qwen_warmup)
        self.guardian_connection, self.exit_event = guardian_connection, exit_event
        self._session_ended = session_ended
        self._scene_transcript = None
        self._transcript_once_pending = False
        self._ready_owner = None
        self._pending_transcript_exports = []
        self._failed_export_count = 0
        self._background_transcripts = background_transcripts
        self._transcript_write = None
        self._exit_after_transcript = False
        self._transcript_exit_notice_at = 0.0
        self._transcript_dialog = None
        self._candidate_mute_intent = candidate_mute_intent
        self._guardian_stop_event = guardian_stop_event
        self._spawn_process = spawn
        self._on_closed = on_closed
        self._start_admission = None
        self._standby = None
        self._standby_check_at = 0.0
        self._cloud_dialog = None
        self._cloud_page = None
        self._balance_results = queue.SimpleQueue()
        self._balance_request = None
        from ..answer.request_usage import UsageTotals
        self._probe_totals = UsageTotals()
        self._balance_thread = None
        self._balance_task = None
        self._balance_cleanup_failed = False
        from ..answer.compatible_service import AnswerServiceChecks

        self._answer_service_checks = AnswerServiceChecks(paths)
        self._overview_checks = getattr(window, "preflight_checks", None)
        self._overview_asr_request = None
        if self._overview_checks is not None:
            self._overview_checks.compatible_answer = self._overview_compatible_answer
        self._preflight_results = queue.SimpleQueue()
        self._preflight_request = None
        self._local_preflight_thread = None
        self._preflight_stop_deadline = None
        self._phone_preflight = None
        self._preference_undo: dict[str, tuple[object, object]] = {}
        self._pending_settings_write: _PendingSettingsWrite | None = None
        self._refresh_retired_settings = False
        self._opened_audio: dict[TranscriptSpeaker, tuple[str, str | None]] = {}
        self._scene_microphone_id: str | None = None
        self._interviewer_endpoint = ""
        self._interviewer_paused = False
        self._interviewer_pause_request: tuple[str, bool] | None = None
        self._candidate_muted = False
        self._candidate_mute_request: tuple[str, bool] | None = None
        self._audio_return: _AudioDeviceReturn | None = None
        self._audio_return_results = queue.SimpleQueue()
        self._audio_return_checking = False
        self._audio_return_thread = None
        self._session_id = ""
        self._session_scope = None
        self._recovery_proof = None
        self._command_writer: _CommandWriter | None = None
        self._write_faults = deque(maxlen=4)
        self._observed = None
        self._reopened = False
        self._scene_broad_after_capacity = False
        self._network_recheck_used = self._network_recheck_pending = False
        self._worker_reopen_count = 0
        self._lane_recovery_used = None
        self._watchdog = GuiProgressWatchdog()
        self._worker_start_deadline: float | None = None
        self._worker_start_stage = "SESSION-START"
        self._progress_sequence = 0
        self._last_heartbeat = 0.0
        self._last_state = ProcessState.IDLE
        self._last_stop = None
        self._recovery_mode = window.settings.recovery_mode
        self._safe_events = deque(maxlen=40)
        self._diagnostic_clock = monotonic
        self._diagnostic_build = diagnostic_build or {"kind": "source_unconfirmed"}
        self._diagnostic_steps = deque(maxlen=24)
        self._last_fault_steps = ()
        self._diagnostic_detail = None
        self._diagnostic_preview = None
        # Fence diagnostic preview/export callbacks across END -> START scenes.
        self._diagnostic_scene = uuid4().hex
        self._automatic_diagnostics = AutomaticDiagnosticWriter()
        self._diagnostic_logs = getattr(paths, "logs", None)
        self._worker_diagnostic = None
        self._diagnostic_worker_generation = 0
        self._reported_startup_pcm: set[str] = set()
        self._started_at = monotonic()
        self._last_worker_fault = None
        self._last_worker_fault_context = None
        self._worker_fault_history = deque(maxlen=4)
        self._last_worker_event = None
        self._last_cloud_usage = None
        self._audio_captures = {speaker: _CaptureActivity() for speaker in _AUDIO_ROLES}
        self._session_ready_elapsed_ms: int | None = None
        self._last_asr_progress = None
        self._worker_phase = ""
        self._worker_pipe_error = None
        self._phone = {}
        self._application_phone = None
        self._application_phone_settings = None
        self._application_phone_status = None
        self._application_phone_failure = ""
        self._application_phone_calls = {}
        self._phone_browser_activity: tuple[str, dict[str, tuple[int, bool]]] = ("", {})
        self._phone_open_request: tuple[str, str] | None = None
        self._phone_dialog = None
        self._phone_mutation: tuple[str, str, str] | None = None
        self._phone_rotation_until = 0.0
        self._audio_probe = False
        self._audio_probe_panel = None
        self.local_data_cleanup = "not_requested"
        self.phone_preflight_cleanup = "not_requested"
        self.preflight_cleanup = "not_requested"
        self._desktop_closed = False
        self.lifecycle = SessionProcessLifecycle(
            self._spawn, can_reopen=self._can_reopen, retire_transport=self._retire_worker_transport,
            revise_reopen_delay=self._retired_worker_reopen_delay,
            reports_service_cleanup=True,
        )
        window.start_requested.connect(self.start)
        if signal := getattr(window, "automatic_start_requested", None):
            signal.connect(self.start_automatic)
        window.end_requested.connect(self.end)
        window.exit_requested.connect(self.full_exit)
        window.command_requested.connect(self.command)
        window.settings_changed.connect(self.save_settings)
        if signal := getattr(window, "capacity_profile_save_requested", None):
            signal.connect(self._save_capacity_profile)
        if signal := getattr(window, "settings_opening", None):
            signal.connect(self._reload_idle_settings)
            signal.connect(self._refresh_audio_inventory)
        if signal := getattr(window, "cloud_page_requested", None):
            signal.connect(self._show_cloud_credentials)
        if signal := getattr(window, "audio_devices_refresh_requested", None):
            signal.connect(self._refresh_audio_inventory)
        if signal := getattr(window, "settings_repair_requested", None):
            signal.connect(self.repair_settings)
        if signal := getattr(window, "settings_write_cancelled", None):
            signal.connect(self._retire_settings_write)
        if signal := getattr(window, "local_error", None):
            signal.connect(self._record_local_error)

    def _spawn(self):
        self._worker_start_deadline = None
        self._worker_start_stage = "SESSION-START"
        self._session_id = ""
        self._reset_audio_activity()
        self._session_ready_elapsed_ms = None
        self._opened_audio.clear()
        # A replacement can fail before READY. Keep the original scene's
        # confirmed device through every worker in the same recovery chain.
        if not self._reopened:
            self._scene_microphone_id = None
        self._session_scope = None
        self._clear_phone()
        settings = deepcopy(self.window.settings)
        # A replacement stays in the admitted scene. Its worker must
        # number finals even after the next-scene preference was reset.
        if self._reopened and self._scene_transcript is not None:
            settings.save_session_transcript = True
        # Refreshing a visible phone dialog can itself run an END handler.
        if getattr(self.lifecycle, "spawn_cancelled", False):
            raise InterruptedError("session_stop_requested")
        settings.recovery_mode = self._recovery_mode
        if self._reopened and self._scene_broad_after_capacity:
            settings.answer_material_strategy = "broad"
        args = (self.paths, settings)
        if self._audio_probe:
            self._worker_start_stage = "START-AUDIO"
            self._worker_start_deadline = monotonic() + _SESSION_START_SECONDS
            # One lock-free safe failure index for this probe worker's latest
            # accepted request. Force can retire the child during any write.
            failure_slot = get_context("spawn").RawValue("I", 0)
            try:
                owner = self._spawn_worker(run_audio_probe_process, *args, failure_slot)
            except ProcessSpawnRollbackPending as error:
                error.owner.audio_probe_failure_slot = failure_slot
                raise
            owner.audio_probe_failure_slot = failure_slot
            return owner
        # A queued pause survives a lost receipt. A queued resume cannot
        # authorize a replacement to open a lane before it is confirmed.
        self._interviewer_paused |= bool(self._interviewer_pause_request and self._interviewer_pause_request[1])
        self._interviewer_pause_request = None
        self._candidate_muted |= bool(self._candidate_mute_request and self._candidate_mute_request[1])
        if self._candidate_mute_intent is not None:
            self._candidate_muted |= bool(self._candidate_mute_intent.value)
        self._candidate_mute_request = None
        pending = self._audio_return
        endpoint = (pending.speaker, pending.endpoint) if pending is not None else None
        # Only the original worker can spend the lane recovery. Its single
        # byte has no lock for a terminated child to leave held.
        self._lane_recovery_used = (get_context("spawn").RawValue("b", 0)
                                    if not self._reopened and self._standby is None else None)
        args = (*args, self._recovery_proof if self._reopened else None, endpoint, self._lane_recovery_used)
        recheck = self._network_recheck_pending
        if recheck or self._interviewer_paused:
            args = (*args, recheck)
            if self._interviewer_paused:
                args = (*args, self._interviewer_endpoint)
        self._network_recheck_pending = False
        allowance = _NETWORK_RECHECK_START_SECONDS if recheck else _SESSION_START_SECONDS
        self._worker_start_deadline = monotonic() + allowance
        if not self._reopened and self._standby is not None:
            owner = self._standby.take(settings, self._standby_endpoint(settings),
                                       muted=self._candidate_muted, phone=self._application_phone is not None)
            self._lane_recovery_used = owner.lane_recovery_used
            self._bind_start_diagnostic(owner)
            return owner
        owner = self._new_session_owner(settings, args)
        if self._reopened:
            self._worker_reopen_count += 1
        return owner

    def _prepare_worker(self, settings, standby):
        recovery = get_context("spawn").RawValue("b", 0)
        pending = self._audio_return
        endpoint = (pending.speaker, pending.endpoint) if pending is not None else None
        owner = self._new_session_owner(settings, (self.paths, settings, None, endpoint, recovery), standby=standby)
        owner.lane_recovery_used = recovery
        return owner

    def _new_session_owner(self, settings, args, *, standby=None):
        # These facts belong to this worker even if its business pipe closes.
        context = get_context("spawn")
        startup_failure_slot = context.RawValue("I", 0)
        lost_audio_endpoint = context.RawArray("c", AUDIO_ENDPOINT_RECEIPT_BYTES)
        answer_failure_slot = context.RawValue("b", 0)
        cleanup_progress_slot = context.RawValue("I", 0)
        transcript_count = context.RawValue("I", 0) if settings.save_session_transcript else None
        answer_preference_slot = AnswerPreferenceSlot(
            context, AnswerExpressionPreferences.from_settings(settings),
            final_delay_ms=settings.interviewer_final_delay_ms,
            recovery_buffer_seconds=settings.audio_recovery_buffer_seconds)
        self._qwen_warmup.sync(settings)
        qwen_options = (dict(qwen_endpoint=self._qwen_warmup.endpoint, qwen_app_managed=True)
                        if settings.semantic_retrieval_model == "qwen4b" else {})
        if standby is not None:
            qwen_options["standby"] = standby
        recovering = standby is None and self._reopened
        target = partial(run_session_process, startup_failure_slot=startup_failure_slot,
                         recovering_scene=recovering,
                         scene_microphone_id=self._scene_microphone_id if recovering else None,
                         transcript_count=transcript_count,
                         lost_audio_endpoint=lost_audio_endpoint, answer_failure_slot=answer_failure_slot,
                         cleanup_progress_slot=cleanup_progress_slot, candidate_muted=self._candidate_muted,
                         candidate_mute_intent=self._candidate_mute_intent,
                         answer_preference_slot=answer_preference_slot,
                         application_phone=self._application_phone is not None, **qwen_options)
        owner = self._spawn_worker(target, *args)
        owner.worker_failure_slot = startup_failure_slot
        owner.lost_audio_endpoint = lost_audio_endpoint
        owner.audio_configured_ids = (settings.loopback_device_id, settings.microphone_device_id)
        owner.phone_reader_preferences = PhoneReaderPreferences.from_settings(settings)
        owner.answer_failure_slot = answer_failure_slot
        owner.cleanup_progress_slot = cleanup_progress_slot
        owner.transcript_count = transcript_count
        owner.transcript_received = 0
        owner.answer_preference_slot = answer_preference_slot
        return owner

    def _spawn_worker(self, target, *args):
        if self._shutdown_requested() or getattr(self.lifecycle, "spawn_cancelled", False):
            raise InterruptedError("desktop_stop_requested")
        if self._guardian_stop_event is not None:
            target = partial(_run_admitted_worker, target, self._guardian_stop_event, self.exit_event,
                             session_ended=self._session_ended)
        owner = self._spawn_process(target, *args)
        self._diagnostic_worker_generation += 1
        owner.diagnostic_generation = self._diagnostic_worker_generation
        self._bind_start_diagnostic(owner)
        return owner

    def _bind_start_diagnostic(self, owner):
        self._reported_startup_pcm.clear()
        if (admission := self._start_admission) is not None:
            action = "audio_probe" if admission.audio_probe else "start_session"
            started = next((event for event in reversed(self._safe_events) if event.get("action") == action), None)
            if started is not None:
                started["_worker_generation"] = owner.diagnostic_generation

    def _shutdown_requested(self) -> bool:
        return self.exit_event.is_set() or (
            self._guardian_stop_event is not None and self._guardian_stop_event.is_set())

    def _stop_if_shutdown_requested(self) -> bool:
        if self._shutdown_requested():
            self.guardian_stop()
            return True
        return False

    def _lane_recovery_spent(self) -> bool:
        return self._lane_recovery_used is not None and self._lane_recovery_used.value != 0

    def _can_reopen(self) -> bool:
        # Lifecycle calls this after the old owner has physically released.
        if self._shutdown_requested():
            return False
        if self._network_recheck_pending:
            allowed = self.lifecycle.last_stop.service_cleanup == "confirmed"
        else:
            allowed = not self._lane_recovery_spent()
        # A native protection check may run a nested event loop. A replacement
        # cannot reopen on an earlier grant or an outdated device selection.
        if allowed and self._capture_ready() and not self._shutdown_requested():
            current = self.settings_store.load_result()
            if (current.state is not SettingsLoadState.VALID or current.settings != self.window.settings
                    or getattr(current, "repair_error_code", "")):
                self._error("START-CONFIG-CHANGED")
            elif current.settings.asr_enabled is not True:
                self._error("START-ASR-DISABLED")
            elif not self.settings_store.load_consent().accepted:
                self._error("START-CONSENT-REQUIRED")
            elif not self._shutdown_requested():
                return True
        self._network_recheck_pending = False
        self._recovery_proof = None
        return False

    def _reconcile_retired_fault(self, stop: StopReceipt) -> bool | None:
        """Confirm the original fault independently of the decision to reopen."""
        last = self._last_worker_fault
        if last is None or stop.worker_pid is None or last["worker_pid"] != stop.worker_pid:
            return None
        code, retryable = last["code"], last["retryable"]
        confirmed = stop.worker_failure
        if stop.answer_request_code is not None:
            code, retryable = "ANSWER-OWNER-FAILED", False
            self._last_worker_fault_context["answer_request_code"] = stop.answer_request_code
        elif confirmed is not None:
            code, retryable = confirmed.code, confirmed.retryable
            self._last_worker_fault_context["worker_stage"] = confirmed.stage
            if confirmed.lost_speaker is not None:
                self._last_worker_fault_context["audio_speaker"] = confirmed.lost_speaker
        elif stop.startup_failure is not None and stop.startup_failure != "SESSION-RUNTIME":
            code, retryable = stop.startup_failure, False
        changed = (code, retryable) != (last["code"], last["retryable"])
        if changed:
            last.update(code=code, retryable=retryable)
            self._last_worker_fault_context["fault_class"] = classify_worker_fault(code, retryable).value
        self._worker_fault_history[-1] = {**last, **self._last_worker_fault_context}
        return changed

    def _retired_worker_reopen_delay(self, owner, proposed: float | None) -> float | None:
        stop = self.lifecycle.last_stop
        if stop is None or stop.worker_pid != owner.pid:
            return proposed
        changed = self._reconcile_retired_fault(stop)
        if changed is None:
            return proposed
        last = self._last_worker_fault
        code, retryable = last["code"], last["retryable"]
        delay, stability_recheck = self._recovery_plan(code, retryable)
        if delay is None or (stability_recheck and stop.service_cleanup != "confirmed"):
            self._recovery_proof = None
            return None
        if stability_recheck:
            self._network_recheck_used = self._network_recheck_pending = True
        self._reopened = True
        return proposed if proposed is not None and not changed else delay

    def _recovery_plan(self, code: str, retryable: bool) -> tuple[float | None, bool]:
        if self._audio_probe:
            return None, False
        spent = self._reopened or self._lane_recovery_spent()
        stability_recheck = (spent and retryable and code in ASR_TRANSPORT_FAULT_CODES
                             and not self._network_recheck_used)
        if spent and not stability_recheck:
            return None, False
        delay = self._worker_reopen_delay(classify_worker_fault(code, retryable))
        if stability_recheck and delay is not None:
            # Let a Wi-Fi reconnect settle before spending the one verified recheck.
            return _NETWORK_RECHECK_DELAY_SECONDS, True
        return delay, False

    def _worker_reopen_delay(self, fault) -> float | None:
        recent_network_ok = (self._last_asr_progress is not None
                             and monotonic() - self._last_asr_progress <= RECENT_ASR_PROGRESS_SECONDS)
        return worker_reopen_delay(fault, self._recovery_mode, recent_network_ok=recent_network_ok)

    @staticmethod
    def _writer(owner, outgoing, stopping, report_failure):
        while not stopping.is_set():
            try:
                if owner.stop_event.is_set():
                    return
                try:
                    message = outgoing.get(timeout=0.1)
                except queue.Empty:
                    continue
                if stopping.is_set() or owner.stop_event.is_set():
                    return
                owner.connection.send(message)
            except (OSError, EOFError) as error:
                report_failure((owner, type(error).__name__))
                return

    @staticmethod
    def _track_worker_ports(owner, event) -> None:
        for host, port in event.get("endpoints", ()):
            owner.track_port(host, port)

    def _retire_worker_transport(self, owner) -> bool:
        # Lifecycle may see the original process exit before the GUI has
        # drained all of its buffered endpoint announcements.
        confirmed = read_worker_failure(getattr(owner, "worker_failure_slot", None))
        if confirmed is not None and confirmed.lost_speaker is not None:
            self._remember_audio_return(confirmed.lost_speaker, owner)
        connection = owner.connection
        if connection is not None and not getattr(connection, "closed", False):
            for _ in range(_WORKER_READ_LIMIT):
                try:
                    if not connection.poll():
                        break
                    event = connection.recv()
                except pickle.UnpicklingError:
                    continue
                except (EOFError, BrokenPipeError):
                    break  # The original peer is already gone.
                except OSError:
                    # A failed poll or read is not evidence that the original
                    # pipe has finished delivering endpoint registrations.
                    return False
                kind = _worker_message_kind(event)
                if kind in {"phone", "phone_ports"}:
                    self._track_worker_ports(owner, event)
                elif kind == "transcript":
                    self._archive_transcript(owner, event)
            else:
                return False  # Keep the reader for the next bounded drain.
        writer = self._command_writer
        if writer is not None:
            if writer.owner is not owner:
                raise RuntimeError("session_command_writer_owner_changed")
            if not writer.stopping.is_set():
                writer.stopping.set()
                try:
                    writer.outgoing.put_nowait(None)  # Wake an idle sender.
                except queue.Full:
                    pass  # A nonempty queue also wakes the sender.
            # The original peer has exited. Keep the local pipe alive until
            # its writer has returned, including a send already in native I/O.
            writer.thread.join(0.02)
            if writer.thread.is_alive():
                return False
            self._command_writer = None
        count = getattr(owner, "transcript_count", None)
        if count is not None and self._scene_transcript is not None and count.value != owner.transcript_received:
            self._scene_transcript.incomplete = True
        return True

    def _send(self, message, *, owner=None) -> bool:
        owner = self.lifecycle.worker if owner is None else owner
        writer = self._command_writer
        if not self.lifecycle.accepts(owner) or writer is None or writer.owner is not owner:
            return False
        if (self._candidate_mute_intent is not None and message.get("command") == "set_candidate_muted"
                and message.get("muted") is True):
            if writer.outgoing.full():
                self._error("COMMAND-QUEUE-FULL")
                return False
            # Only the desktop thread enqueues. The writer can only free space,
            # so the privacy fence can become final just before the command.
            self._candidate_mute_intent.value = True
            writer.outgoing.put_nowait(message)
            return True
        try:
            writer.outgoing.put_nowait(message)
            return True
        except queue.Full:
            self._error("COMMAND-QUEUE-FULL")
            return False

    def start(self) -> None:
        self._start(audio_probe=False)

    def start_automatic(self) -> None:
        if self._standby is not None and not self._standby_ready(self.window.settings):
            if self._standby.settings is not None and not self._standby.failure:
                self._standby.automatic = (not self._shutdown_requested()
                                           and self.window.settings.auto_start_training)
                self._event({"kind": "phase", "phase": "stopped"})
                return
        self._start(audio_probe=False, automatic=True)

    def _start_current(self, admission) -> bool:
        return (self._start_admission is admission and self.lifecycle.state is ProcessState.IDLE
                and not self.lifecycle.exit_requested and not self._shutdown_requested())

    def _start_settings_current(self, admission, loaded, automatic) -> bool:
        current = self.settings_store.load_result()
        if not self._start_current(admission):
            return False
        if (automatic and current.state is SettingsLoadState.VALID and current.settings is not None
                and current.settings.auto_start_training is not True):
            self._apply_loaded_settings(current.settings)
            if self._start_current(admission):
                self._event({"kind": "phase", "phase": "stopped"})
            return False
        if (current.state is not SettingsLoadState.VALID or current.settings != loaded.settings
                or any(getattr(current, attr, None) != getattr(loaded, attr, None)
                       for attr in ("source_hash", "source_path", "repair_error_code"))):
            if current.state is SettingsLoadState.VALID and current.settings is not None:
                self._apply_loaded_settings(current.settings)
            self._event({"kind": "phase", "phase": "stopped"})
            self._error("START-CONFIG-CHANGED")
            return False
        return True

    def _start(self, *, audio_probe: bool, automatic: bool = False) -> bool:
        clicked_at = monotonic()
        if self._exit_after_transcript:
            return False
        pending = self._pending_settings_write
        if (self._start_admission is not None
                or (pending is not None and pending.future is not None)):
            return False
        admission = self._start_admission = _StartAdmission(audio_probe, clicked_at)
        try:
            if not self._start_current(admission):
                return False
            self._retire_settings_write()
            return self._start_owned(admission, audio_probe=audio_probe, automatic=automatic)
        finally:
            if self._start_admission is admission:
                self._start_admission = None

    def _start_use_authorized(self, admission) -> bool:
        allowed = self.settings_store.load_consent().accepted
        if not self._start_current(admission):
            return False
        if not allowed:
            self._event({"kind": "phase", "phase": "stopped"})
            self._error("START-CONSENT-REQUIRED")
        return allowed

    def _start_owned(self, admission, *, audio_probe: bool, automatic: bool) -> bool:
        self._diagnostic_steps.clear()
        self._record_diagnostic({"kind": "diagnostic_action",
                                 "action": "audio_probe" if audio_probe else "start_session"})
        loaded = self.settings_store.load_result()
        if automatic and not self._start_current(admission):
            return False
        if getattr(loaded, "repair_error_code", ""):
            self._event({"kind": "phase", "phase": "stopped"})
            self._show_settings_read_error(loaded, "START-CONFIG-INVALID")
            return False
        if loaded.state is not SettingsLoadState.VALID or loaded.settings is None:
            self._event({"kind": "phase", "phase": "stopped"})
            if loaded.state is SettingsLoadState.MISSING and self._is_portable_setup():
                self._error(self._portable_setup_code())
            else:
                self._show_settings_read_error(loaded, "START-CONFIG-INVALID")
            return False
        # A repaired configuration can still need an ASR address or project
        # before opening the worker. Retire any stale repair draft first.
        self._apply_loaded_settings(loaded.settings)
        if automatic:
            if not self._start_current(admission):
                return False
            if loaded.settings.auto_start_training is not True:
                self._event({"kind": "phase", "phase": "stopped"})
                return False
        if loaded.settings.active_project_id in getattr(self.window, "unavailable_projects", ()):
            self._event({"kind": "phase", "phase": "stopped"})
            self._error("START-PROJECT-UNAVAILABLE")
            return False
        if not audio_probe and loaded.settings.asr_enabled is not True:
            self._event({"kind": "phase", "phase": "stopped"})
            self._error("START-ASR-DISABLED")
            return False
        if (getattr(self.paths, "portable", False) and not audio_probe
                and not loaded.settings.cloud_asr_endpoint):
            self._event({"kind": "phase", "phase": "stopped"})
            self._error("START-PORTABLE-ASR-REQUIRED")
            return False
        if not self._start_use_authorized(admission):
            return False
        capture_ready = self._capture_ready()
        if not self._start_current(admission):
            return False
        if not capture_ready:
            self._event({"kind": "phase", "phase": "stopped"})
            return False
        settings = loaded.settings
        if not audio_probe and self._standby is not None:
            if not self._standby_ready(settings):
                self._event({"kind": "phase", "phase": "stopped"})
                self._standby.automatic = automatic and not self._standby.failure
                self._standby_check_at = 0.0
                if settings.active_project_id not in dict(self.window.project_options):
                    self._standby.automatic = False
                    self._error("START-PROJECT-UNAVAILABLE")
                return False
        self._reopened = False
        self._scene_broad_after_capacity = False
        self._network_recheck_used = self._network_recheck_pending = False
        self._worker_reopen_count = 0
        self._interviewer_endpoint = ""
        self._interviewer_paused = False
        self._interviewer_pause_request = None
        self._candidate_muted = bool(automatic and not audio_probe and self._candidate_mute_intent is not None
                                     and self._candidate_mute_intent.value)
        self._candidate_mute_request = None
        self._session_scope = None
        self._recovery_proof = None
        self._recovery_mode = loaded.settings.recovery_mode
        self._last_state = None
        pending = self._keep_audio_return(loaded.settings)
        if pending is not None:
            # Invalidate any enumeration started before this explicit attempt.
            self._audio_return = replace(pending, offer_name="", next_check=0.0)
        self._event({"kind": "phase", "phase": "preparing"})
        if not self._start_current(admission):
            return False
        if not self._start_settings_current(admission, loaded, automatic):
            return False
        # Capture and index preparation may have yielded to a separate settings writer.
        if not self._start_use_authorized(admission):
            return False
        self._audio_probe = audio_probe
        if not (audio_probe or automatic) and self._candidate_mute_intent is not None:
            # Only an explicit new scene clears the guardian's privacy choice.
            # At this point the old process has already reached IDLE.
            self._candidate_mute_intent.value = False
        archive = TranscriptArchive() if not audio_probe and loaded.settings.save_session_transcript else None
        started = self.lifecycle.start()
        if started and not audio_probe:
            if not automatic and self._session_ended is not None:
                self._session_ended.value = False
            if self._standby is not None:
                # The Job must be owned by the live lifecycle before any
                # capture or network request can escape the standby gate.
                if self._shutdown_requested():
                    self.guardian_stop()
                    return False
                self.lifecycle.worker.standby.clicked_at.value = admission.clicked_at
                self.lifecycle.worker.standby.start.value = 1
                self._standby.show("idle")
            self._finish_transcript_archive()
            self._scene_transcript = archive
            self._transcript_once_pending = loaded.settings.save_session_transcript == "once"
        # A successful spawn must be retained by lifecycle before STOP runs.
        if self._stop_if_shutdown_requested():
            return False
        if not started:
            self._audio_probe = False
            if self.lifecycle.error_code:
                self._error(self.lifecycle.error_code)
            return False
        return True

    def _keep_audio_return(self, settings) -> _AudioDeviceReturn | None:
        pending = self._audio_return
        if pending is not None and (
            getattr(settings, _AUDIO_DEVICE_FIELDS[pending.speaker]) != pending.configured_id
            or (pending.speaker is TranscriptSpeaker.CANDIDATE and settings.effective_candidate_context_mode == "off")
        ):
            self._audio_return = None
            self.window.apply_event({"kind": "audio_device_return", "name": ""})
        return self._audio_return

    def _remember_audio_return(self, speaker: str | None, owner) -> None:
        for index, role in enumerate(_AUDIO_DEVICE_FIELDS):
            if speaker != role.value:
                continue
            opened = self._opened_audio.get(role)
            if opened is None and (slot := getattr(owner, "lost_audio_endpoint", None)) is not None and slot.value:
                # READY may have been withdrawn. Retain the original device
                # for the next start without saving an unprojected setting.
                opened = (slot.value.decode("utf-8"), owner.audio_configured_ids[index])
            if opened is not None:
                endpoint, configured_id = opened
                pending = self._audio_return
                if pending is None or (pending.speaker, pending.endpoint, pending.configured_id) != (
                        role, endpoint, configured_id):
                    self._audio_return = _AudioDeviceReturn(role, endpoint, configured_id)
            return

    def _poll_audio_return(self, now: float) -> None:
        if self._shutdown_requested():
            return
        idle = self.lifecycle.state is ProcessState.IDLE and not self.lifecycle.exit_requested
        pending = self._keep_audio_return(self.window.settings) if idle else None
        if not self._audio_return_results.empty():
            observed, name = self._audio_return_results.get_nowait()
            self._audio_return_checking = False
            if pending is not None and observed is pending:
                if name == "":
                    pending.saw_absence = True
                offer = name[:160] if name else ""
                if offer != pending.offer_name:
                    pending.offer_name = offer
                    self.window.apply_event({"kind": "audio_device_return", "name": offer,
                                             "reappeared": pending.saw_absence})
        stop = self.lifecycle.last_stop
        if (pending is None or self._audio_return_checking or now < pending.next_check
                or stop is None or stop.handles != "closed" or stop.process_tree != "released"):
            return
        pending.next_check = now + _AUDIO_RETURN_CHECK_SECONDS
        self._audio_return_checking = True

        def check():
            import asyncio

            if self._shutdown_requested():
                return
            try:
                name = asyncio.run(find_capture_endpoint(pending.speaker, pending.endpoint))
            except Exception:
                name = None  # Failed inventory cannot prove either disappearance or return.
            self._audio_return_results.put((pending, name))

        try:
            thread = threading.Thread(target=check, daemon=True, name="audio-endpoint-inventory")
            thread.start()
            self._audio_return_thread = thread
        except (OSError, RuntimeError):
            self._audio_return_checking = False

    def end(self) -> None:
        if self.lifecycle.exit_requested or self._stop_if_shutdown_requested():
            return
        # The microphone test shares STOP, including a failed probe Job's
        # later cleanup retry. It does not change a real session's intent.
        probe = self._audio_probe or self._audio_probe_in_progress()
        if self._session_ended is not None and not probe:
            self._session_ended.value = True
        self._stop_session(exiting=False)
        if not probe and self.lifecycle.worker is None:
            self._finish_transcript_archive()

    def _archive_transcript(self, owner, event) -> None:
        archive = self._scene_transcript
        if archive is None or owner is not self.lifecycle.worker:
            return
        sequence = event.get("archive_sequence")
        if sequence is not None:
            if type(sequence) is not int or sequence != owner.transcript_received + 1:
                archive.incomplete = True
                if type(sequence) is not int or sequence <= owner.transcript_received:
                    return
            owner.transcript_received = sequence
        if not archive.add(event, generation=getattr(owner, "diagnostic_generation", 0)):
            archive.incomplete = True

    def _consume_transcript_once(self, owner, event) -> None:
        # The worker is still STARTING. Reset its one-shot grant without
        # blocking the GUI and never restore a grant over a later revocation.
        displayed = deepcopy(self.window.settings)
        consumed = replace(displayed, save_session_transcript=False)
        authorized = False

        def attempt(can_write):
            nonlocal authorized
            observed = self.settings_store.load_result()
            if (observed.state is not SettingsLoadState.VALID or observed.settings is None
                    or observed.settings.save_session_transcript != "once"
                    or observed.settings != displayed or getattr(observed, "repair_error_code", "")):
                return None
            grant = self.settings_store.load_consent()
            if not grant.accepted:
                return None
            receipt = self._save_observed_settings(consumed, observed, can_write=can_write)
            if receipt:
                # Preserve the commit receipt even when consent is no longer readable.
                try:
                    authorized = self.settings_store.load_consent() == grant
                except OSError:
                    authorized = False
            return receipt

        def complete(receipt):
            if not receipt or not authorized or self.window.settings != displayed:
                if self.lifecycle.accepts(owner) and not self._stop_if_shutdown_requested():
                    self._stop_session(exiting=False)
                    self._error("START-TRANSCRIPT-ONCE" if not receipt else
                                "START-CONSENT-REQUIRED" if not authorized else "START-CONFIG-CHANGED")
            elif self._publish_ready(owner, event, consumed=consumed):
                return True
            if receipt:
                self._once_not_started()
            return False

        self._submit_settings_write("transcript_once", attempt, complete)

    def _once_not_started(self) -> None:
        if self._shutdown_requested():
            return
        # A fault racing the commit may have scheduled a replacement worker.
        # The grant is gone and the scene was never admitted.
        if self._transcript_once_pending:
            self.lifecycle.end_session()
        self._refresh_retired_settings = True
        if self.window.settings.save_session_transcript == "once":
            self.window.settings = replace(self.window.settings, save_session_transcript=False)
        self._error("START-TRANSCRIPT-UNUSED")

    def _finish_transcript_archive(self) -> None:
        archive, self._scene_transcript = self._scene_transcript, None
        if self._transcript_once_pending:
            # Retiring the pipe must never export provisional speech.
            self._transcript_once_pending = False
            return
        if archive:
            self._pending_transcript_exports.append(archive)
            self._save_transcript_archives(automatic=True)

    def _save_transcript_archives(self, directory=None, *, automatic=False) -> bool | None:
        """Return None while the desktop writer owns the pending prefix."""
        if self._transcript_write is not None:
            return None
        if not self._pending_transcript_exports:
            return True
        batch = tuple(self._pending_transcript_exports)
        previous = self._failed_export_count if automatic else 0
        target = directory or self.paths.root / "transcripts"
        written = set()
        result = {"kind": "transcript_export", "path": ""}

        def write():
            # Only retired, immutable archives reach this thread. A later END
            # can append another scene, never change the batch being written.
            # Try new scenes first. A successful write signals that the
            # destination can accept the older failed exports again. Explicit
            # retry and Save As always process every outstanding scene.
            for index in range(previous, len(batch)):
                save_one(index)
            if written and previous:
                latest = result["path"]
                for index in range(previous):
                    save_one(index)
                result["path"] = latest

        def save_one(index):
            archive = batch[index]
            try:
                result["path"] = str(archive.save(target))
            except Exception:
                return
            written.add(index)
            if archive.incomplete:
                result["incomplete"] = True

        def settle():
            # Retain every item without a successful write receipt, including
            # those never reached if the writer could not run to completion.
            remaining = [archive for i, archive in enumerate(batch) if i not in written]
            self._pending_transcript_exports[:len(batch)] = remaining
            self._failed_export_count = len(remaining)
            self.window.apply_event({**result, "pending": bool(remaining)})
            return not remaining

        if not self._background_transcripts:
            write()
            return settle()
        try:
            thread = threading.Thread(target=write, name="desktop-transcript-export", daemon=True)
            thread.start()
        except (RuntimeError, OSError):
            return settle()
        self._transcript_write = thread, settle, len(batch)
        return None

    def _poll_transcript_write(self):
        pending = self._transcript_write
        if pending is None or pending[0].is_alive():
            return
        self._transcript_write = None
        _, settle, count = pending
        # A slow initial write can acquire an exit prompt after it starts.
        # Only the prompt still waiting for this single writer may settle.
        dialog = self._transcript_dialog
        more = len(self._pending_transcript_exports) > count
        saved = settle()
        if more:
            # Coalesce subsequent scenes into one new batch at the default
            # path. The user's alternate path applied only to the first batch.
            saved = self._save_transcript_archives(automatic=True)
        if saved is not None and dialog is not None and self._transcript_dialog is dialog:
            dialog.complete_save(saved)

    def _stop_session(self, *, exiting: bool) -> None:
        if self._standby is not None:
            self._standby.automatic = False
            if exiting:
                self._standby.invalidate()
        owner = self.lifecycle.worker
        established = (not exiting and self.lifecycle.state is ProcessState.RUNNING and owner is not None
                       and not self._audio_probe and not self._audio_probe_in_progress()
                       and owner.process.is_alive())
        self._retire_settings_write()
        self._start_admission = None
        if exiting:
            self._gte_indexing.cancel_indexing()
        self._network_recheck_pending = False
        self._session_id = ""
        self._scene_microphone_id = None
        self._reset_audio_activity()
        self._session_ready_elapsed_ms = None
        self._session_scope = None
        self._recovery_proof = None
        self._interviewer_endpoint = ""
        self._interviewer_paused = False
        self._interviewer_pause_request = None
        self._candidate_muted = False
        self._candidate_mute_request = None
        self._audio_probe = False
        self._last_state = None
        if exiting:
            self.lifecycle.full_exit()
        else:
            self.lifecycle.end_session(stop_grace_seconds=(
                ESTABLISHED_SESSION_STOP_GRACE_SECONDS if established else PROCESS_STOP_GRACE_SECONDS
            ))
        # Clear the scene before retirement inspects the pipe, ports or handles.
        self._diagnostic_scene = uuid4().hex
        self._event({"kind": "phase", "phase": "exiting" if exiting else "stopping"})
        # Invalidate a default-scope preview as well as an active detailed scope.
        self._end_diagnostic_detail(force=True)
        if exiting:
            self._diagnostic_preview = None
            if self.exit_event.is_set():
                self._record_diagnostic({"kind": "diagnostic_action", "action": "full_exit"})
        else:
            self._record_diagnostic({"kind": "diagnostic_action", "action": "end_session"})
        self._clear_phone()
        if exiting:
            self._qwen_warmup.request_close()
            self.stop_application_phone()
        self._close_audio_probe()

    def _audio_probe_in_progress(self) -> bool:
        # STOP revokes probe commands before the original worker's cleanup finishes.
        admission = self._start_admission
        return ((admission is not None and admission.audio_probe)
                or getattr(self.lifecycle.worker, "audio_probe_failure_slot", None) is not None)

    def full_exit(self) -> None:
        if self._exit_after_transcript:
            return
        if not self._shutdown_requested() and (self._scene_transcript is not None or self._pending_transcript_exports):
            # The guardian starts a hard deadline on FULL_EXIT. Finish END and
            # any user-directed file recovery before committing that latch.
            self._exit_after_transcript = self.window.transcript_exit_deferred = True
            self._transcript_exit_notice_at = monotonic() + _TRANSCRIPT_EXIT_NOTICE_SECONDS
            self.end()
            self._continue_transcript_exit()
            return
        self.exit_event.set()  # Permanent exit wins even if the data pipe is blocked.
        self.guardian_stop()

    def _continue_transcript_exit(self) -> None:
        if (not self._exit_after_transcript or self._transcript_dialog is not None
                or self.lifecycle.state not in (ProcessState.IDLE, ProcessState.FAILED)
                or self._shutdown_requested()):
            return
        if self.lifecycle.worker is not None and self._scene_transcript is not None:
            # The original cleanup budget expired. Do not promise a complete
            # archive or keep the user waiting for an inaccessible pipe.
            self._scene_transcript.incomplete = True
        self._finish_transcript_archive()
        # This deadline only reveals a cancel-exit action. It never grants
        # permission to discard a batch or interrupt an atomic file write.
        if self._transcript_write is not None and monotonic() < self._transcript_exit_notice_at:
            return
        if self._pending_transcript_exports:
            self._transcript_dialog = self._open_transcript_dialog()
            if self._transcript_dialog is None:
                self._resolve_transcript_exit("cancel")
        else:
            self._resolve_transcript_exit("saved")

    def _open_transcript_dialog(self):
        from ..ui.transcript_recovery import open_transcript_recovery

        return open_transcript_recovery(self.window, self._save_transcript_archives,
                                        self._resolve_transcript_exit, self._shutdown_requested,
                                        writing=self._transcript_write is not None)

    def _resolve_transcript_exit(self, decision) -> None:
        self._transcript_dialog = None
        self._exit_after_transcript = self.window.transcript_exit_deferred = False
        if decision == "discard":
            self._pending_transcript_exports.clear()
            self._failed_export_count = 0
        if decision in {"saved", "discard"}:
            self.full_exit()

    def guardian_stop(self) -> None:
        # An outer recovery STOP may reach a desktop that just resumed. Its
        # local shutdown must not set the separate user FULL_EXIT latch.
        self._start_admission = None
        if self.lifecycle.exit_requested:
            return
        # Start the same bounded stop interval before asking the original owners to retire.
        self._preflight_stop_deadline = monotonic() + PROCESS_STOP_GRACE_SECONDS + PROCESS_RELEASE_CHECK_SECONDS
        request_local_data_stop = getattr(self.window, "request_local_data_stop", None)
        try:
            # The local flags are set before the UI can dispatch another callback.
            if request_local_data_stop is not None:
                request_local_data_stop()
        finally:
            self._stop_session(exiting=True)
        if self.lifecycle.worker is None:
            self._finish_transcript_archive()
        if self._balance_task is not None:
            loop, task = self._balance_task
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # The original loop may have closed before cancellation was queued.
        if self._phone_preflight is not None:
            self._phone_preflight.request_close()
        for dialog in (self._cloud_dialog, self._cloud_page):
            if dialog is not None:
                dialog.setEnabled(False)
                dialog.reject()

    def command(self, payload: dict) -> None:
        if self.lifecycle.exit_requested or self._shutdown_requested():
            return
        name = payload.get("command")
        if name == "audio_probe":
            self._record_diagnostic({"kind": "diagnostic_action", "action": name})
            speaker = payload.get("speaker")
            if speaker in ("CANDIDATE", "INTERVIEWER"):
                self._show_audio_probe(initial_speaker=speaker)
            else:
                self._show_audio_probe()
            return
        if name in ("cloud_credentials", "deepseek_balance"):
            self._show_cloud_credentials(query_now=name == "deepseek_balance")
            return
        if name == "settings_undo":
            self._undo_settings()
            return
        if name == "retry_transcript_export":
            if not self._exit_after_transcript:
                self._save_transcript_archives()
            return
        if name == "phone_connection":
            if self._shutdown_requested():
                return
            self._record_diagnostic({"kind": "diagnostic_action", "action": name})
            if self._application_phone is not None:
                self._show_phone(raise_existing=True)
                self._application_phone.command(name)
                return
            if self._phone_dialog is not None:
                self._show_phone(raise_existing=True)
                self._request_phone_refresh()
            elif self._phone_open_request is None:
                self._phone_open_request = self._request_phone_refresh()
                if self._phone_open_request is None:
                    self._show_phone()
            return
        if name == "phone_rotate_tokens" and self._phone_rotation_until > monotonic():
            return
        if self._application_phone is not None and name in {"phone_start", "phone_stop", "phone_rotate_tokens"}:
            if name == "phone_rotate_tokens":
                self._start_phone_rotation_cooldown()
            self._application_phone.command(name)
            return
        if name == "diagnostic":
            self._preview_diagnostic()
            return
        if name == "diagnostic_detail":
            self._set_diagnostic_detail(payload.get("enabled") is True)
            self._preview_diagnostic()
            return
        if name == "diagnostic_export":
            self._export_diagnostic(payload.get("preview_id"), background=True)
            return
        if name == "diagnostic_closed":
            if self._diagnostic_preview is not None and payload.get("preview_id") == self._diagnostic_preview[0]:
                self._diagnostic_preview = None
            return
        if self._audio_probe:
            return  # Only the dedicated checker dialog sends probe commands.
        request_id = payload.get("request_id") or uuid4().hex
        phone_mutation = name in ("phone_stop", "phone_rotate_tokens")
        if (phone_mutation or name == "phone_start") and (not self._session_id or self._phone_mutation is not None):
            return
        audio_toggle = name == "set_interviewer_paused"
        paused = payload.get("paused")
        if audio_toggle and (not self._session_id or self._interviewer_pause_request is not None
                             or type(paused) is not bool):
            return
        candidate_toggle = name == "set_candidate_muted"
        muted = payload.get("muted")
        if candidate_toggle and (not self._session_id or self._candidate_mute_request is not None
                                 or type(muted) is not bool):
            return
        accepted = self._send({"kind": "command", **payload, "request_id": request_id,
                               "session_id": self._session_id})
        if accepted and audio_toggle:
            self._interviewer_pause_request = (request_id, paused)
            # Give the desktop an immediate, scene-fenced receipt.  The worker
            # still owns the final audio_state acknowledgement, but local UI
            # and controls no longer wait for cloud/socket close confirmation.
            self.window.apply_event({"kind": "interviewer_audio_pending",
                                     "session_id": self._session_id,
                                     "request_id": request_id, "paused": paused})
        if accepted and candidate_toggle:
            self._candidate_muted |= muted
            self._candidate_mute_request = (request_id, muted)
            self.window.apply_event({"kind": "candidate_audio_pending", "muted": muted,
                                     "session_id": self._session_id})
        if accepted and phone_mutation:
            if name == "phone_rotate_tokens":
                self._start_phone_rotation_cooldown()
            self._phone_mutation = (self._session_id, request_id, name)
            self._event({"kind": "phone", "session_id": self._session_id,
                         "status": "stopping" if name == "phone_stop" else "rotating"})
            if self._phone_dialog is not None:
                self._show_phone()
        action = name
        if name == "set_interviewer_paused":
            if payload.get("paused") is True:
                action = "pause_interviewer"
            elif payload.get("paused") is False:
                action = "resume_interviewer"
        if isinstance(action, str) and action in ACTION_LABELS:
            self._record_diagnostic({"kind": "diagnostic_action", "action": action, "queued": accepted})
        if not accepted:
            if name == "phone_rotate_tokens":
                self._error("PHONE-NOT-READY")
            self._event({"kind": "command_result", "command": name,
                         "session_id": self._session_id, "request_id": request_id, "accepted": False})

    def _show_audio_probe(self, *, initial_speaker=None) -> None:
        if self._audio_probe_panel is not None and self._audio_probe:
            self.window.audio_probe_section()
            return
        if self._start_admission is not None or self.lifecycle.exit_requested or self.exit_event.is_set():
            return
        if self.lifecycle.state is not ProcessState.IDLE:
            self._error("AUDIO-PROBE-BUSY")
            return
        from ..ui.audio_probe_dialog import AudioProbePanel

        self._close_audio_probe()
        parent = self.window.audio_probe_section()
        if parent is None:
            return
        # Reuse capture protection, exact Job ownership and STOP.
        if not self._start(audio_probe=True):
            return
        owner = self.lifecycle.worker
        if self.window._dialog is not parent or not self.lifecycle.accepts(owner):
            if self.lifecycle.accepts(owner):
                self.end()
            return
        settings = self.window.settings
        terms = settings.cloud_asr_project_vocabulary.get(settings.active_project_id, settings.cloud_asr_vocabulary)
        panel = self._audio_probe_panel = AudioProbePanel(parent, terms=terms[:4], initial_speaker=initial_speaker)
        panel.stop_requested.connect(lambda: self._audio_probe_closed(panel))
        parent.finished.connect(panel.stop_requested)
        panel.cloud_requested.connect(self._test_probe_cloud)
        parent.audio_probe_area.addWidget(panel)
        panel.show()
        self._event({"kind": "phase", "phase": "audio_probe"})

    def _test_probe_cloud(self, speaker) -> None:
        panel = self._audio_probe_panel
        if panel is None:
            return
        if self.window.settings.asr_enabled is not True:
            panel.set_error("START-ASR-DISABLED")
            return
        if isinstance(self.settings_store, SettingsStore):
            current = self.settings_store.load_result()
            if (current.state is not SettingsLoadState.VALID or current.settings is None
                    or current.repair_error_code or current.settings != self.window.settings):
                panel.set_error("START-ASR-DISABLED" if current.settings is not None
                                and current.settings.asr_enabled is False else "START-CONFIG-CHANGED")
                return
        if not self.settings_store.load_consent().accepted:
            panel.set_error("START-CONSENT-REQUIRED")
            return
        if not self._send({"kind": "audio_probe_cloud", "speaker": speaker}):
            panel.set_error("AUDIO-PROBE-NOT-READY")
            return
        if self._overview_checks is not None:
            row = f"asr_{speaker.lower()}"
            inputs = self._overview_checks.audio_request(row, self.window.settings)
            self._overview_asr_request = speaker, row, inputs

    def _audio_probe_closed(self, panel) -> None:
        if self._audio_probe_panel is panel:
            self._close_audio_probe()
            if self._audio_probe_in_progress():
                self.end()

    def _close_audio_probe(self) -> None:
        panel, self._audio_probe_panel = self._audio_probe_panel, None
        self._overview_asr_request = None
        if panel is not None:
            panel.hide()
            panel.deleteLater()

    def _portable_setup_code(self) -> str:
        return "START-PORTABLE-SETUP" if self.window.project_options else "START-PORTABLE-PROJECT-REQUIRED"

    def _is_portable_setup(self) -> bool:
        return (getattr(self.paths, "portable", False) and not self.window.settings.active_project_id
                and self.lifecycle.state is ProcessState.IDLE)

    def _apply_loaded_settings(self, settings) -> None:
        if getattr(self.window, "settings_repair_hash", ""):
            self.window.set_settings_repair("", settings)
        else:
            self.window.apply_settings(settings)
        self._qwen_warmup.sync(settings)

    def _show_settings_read_error(self, loaded, fallback: str) -> None:
        from ..config import SettingsLoadState

        code = getattr(loaded, "repair_error_code", "")
        if hasattr(self.window, "set_settings_repair"):
            can_repair = code == "APP-CONFIG-OVERSIZED" or (
                not code and loaded.state in {SettingsLoadState.INVALID, SettingsLoadState.UNSUPPORTED_SCHEMA})
            source_hash = getattr(loaded, "source_hash", "") if can_repair else ""
            if source_hash or self.window.settings_repair_hash:
                draft = loaded.settings or self.settings_store.repair_settings_defaults()
                self.window.set_settings_repair(source_hash, draft)
        self._error(code or fallback)

    def _reload_idle_settings(self) -> None:
        from ..config import SettingsLoadState

        if (self._pending_settings_write is not None or self.lifecycle.state is not ProcessState.IDLE
                or self.lifecycle.exit_requested
                or self._shutdown_requested()):
            return
        loaded = self.settings_store.load_result()
        if (loaded.state is SettingsLoadState.VALID and loaded.settings is not None
                and not getattr(loaded, "repair_error_code", "")):
            self._apply_loaded_settings(loaded.settings)
        elif loaded.state is not SettingsLoadState.MISSING or not self._is_portable_setup():
            self._show_settings_read_error(loaded, "SETTINGS-REPAIR-REQUIRED")

    def _save_observed_settings(self, settings, observed, *, repair=None, can_write=None):
        from ..config import SettingsLoadResult, SettingsLoadState

        if self.lifecycle.exit_requested or self._shutdown_requested():
            return None
        options = {"wait_for_lock": False} if isinstance(self.settings_store, SettingsStore) else {}
        if can_write is not None:
            options["can_write"] = can_write
        if isinstance(observed, SettingsLoadResult):
            if observed.state is SettingsLoadState.VALID and not observed.source_hash:
                return None
            if repair is not None:
                return self.settings_store.save(settings, expected_source_hash=observed.source_hash,
                                                repair=repair, **options)
            return self.settings_store.save(settings, expected_source_hash=observed.source_hash, **options)
        return self.settings_store.save(settings, **options)

    def _settings_write_scope(self) -> tuple:
        return self.lifecycle.state, self.lifecycle.worker, self._session_id, self._start_admission

    def _read_settings_for_write(self, operation, complete, *, validate=None, on_failure=None) -> bool:
        if not isinstance(self.settings_store, SettingsStore):
            return complete(self.settings_store.load_result())

        def read_complete(loaded):
            if loaded is None:
                self._error("SETTINGS-SAVE")
            elif complete(loaded):
                return True
            if on_failure is not None:
                on_failure(False)
            return False

        self._submit_settings_write(operation, lambda _: self.settings_store.load_result(), read_complete,
                                    validate=validate, reading=True)
        return True

    def _submit_settings_write(self, operation, attempt, complete, *, validate=None, reading=False) -> None:
        started = monotonic()
        get_dialog_guard = getattr(self.window, "settings_write_guard", None)
        dialog_guard = (get_dialog_guard(operation) if get_dialog_guard is not None
                        and operation != "transcript_once" else None)

        def still_current():
            return (dialog_guard is None or dialog_guard()) and (validate is None or validate())

        pending = _PendingSettingsWrite(
            operation, attempt, complete, still_current, self._settings_write_scope(),
            started + SETTINGS_WRITE_LOCK_SECONDS, started, reading=reading,
        )
        if isinstance(self.settings_store, SettingsStore):
            self._pending_settings_write = pending
            self._launch_settings_write(pending)
        else:
            receipt = attempt(None)
            if getattr(receipt, "lock_contended", False):
                self._pending_settings_write = pending
                self._wait_for_settings_lock(pending, receipt)
            elif complete(receipt) and operation != "undo":
                self._event({"kind": "settings_write", "operation": operation, "status": "saved"})

    def _launch_settings_write(self, pending: _PendingSettingsWrite) -> None:
        future = pending.future = Future()

        def can_write():
            return not pending.retired and not self._shutdown_requested()

        def write():
            try:
                # The store checks again after acquiring its disk lock.
                future.set_result(pending.attempt(can_write) if can_write() else None)
            except Exception as exc:
                future.set_exception(exc)

        self._event({"kind": "settings_write", "operation": pending.operation, "status": "writing"})
        try:
            threading.Thread(target=write, name="desktop-settings-write", daemon=True).start()
        except RuntimeError as exc:
            future.set_exception(exc)

    def _wait_for_settings_lock(self, pending: _PendingSettingsWrite, receipt) -> None:
        pending.receipt = receipt
        pending.retry_at = monotonic() + _SETTINGS_WRITE_RETRY_SECONDS
        self._event({"kind": "settings_write", "operation": pending.operation, "status": "pending"})

    def _retire_settings_write(self) -> None:
        pending = self._pending_settings_write
        if pending is None or pending.retired:
            return
        if pending.future is not None:
            # An admitted write owns its disk outcome even after its scene ends.
            # Keep the slot occupied until that transaction settles.
            pending.retired = True
            return
        self._pending_settings_write = None
        self._event({"kind": "settings_write", "operation": pending.operation, "status": "retired"})

    def _retry_settings_write(self) -> None:
        pending = self._pending_settings_write
        if pending is None:
            if self._refresh_retired_settings and self.lifecycle.state is ProcessState.IDLE:
                self._refresh_retired_settings = False
                self._reload_idle_settings()
            return
        state, worker, session_id, admission = self._settings_write_scope()
        original_state, original_worker, original_session_id, original_admission = pending.scope
        if (self.lifecycle.exit_requested or self._shutdown_requested()
                or state is not original_state or worker is not original_worker
                or session_id != original_session_id or admission is not original_admission):
            self._retire_settings_write()
        if (pending.operation == "transcript_once" and not pending.retired
                and monotonic() >= pending.deadline):
            # The pipe is ordered behind READY. Bound this wait independently
            # of the worker watchdog, preserving ownership of any in-flight save.
            self._stop_session(exiting=False)
            self._error("START-TRANSCRIPT-ONCE")
        if self._pending_settings_write is None:
            return
        if pending.future is not None:
            if not pending.future.done():
                return
            future, pending.future = pending.future, None
            receipt = future.result() if future.exception() is None else None
            if pending.retired:
                self._pending_settings_write = None
                committed = bool(getattr(receipt, "committed", False))
                self._refresh_retired_settings = committed and not self._shutdown_requested()
                if committed and pending.operation == "transcript_once":
                    self._once_not_started()
                self._event({"kind": "settings_write", "operation": pending.operation,
                             "status": "settled" if committed else "retired"})
                return
            if pending.reading and not pending.validate():
                self._retire_settings_write()
                return
            if getattr(receipt, "lock_contended", False):
                self._wait_for_settings_lock(pending, receipt)
                return
            self._finish_settings_write(pending, receipt)
            return
        now = monotonic()
        if now < pending.deadline:
            if now < pending.retry_at:
                return
            if not pending.validate():
                self._retire_settings_write()
                return
            if isinstance(self.settings_store, SettingsStore):
                self._launch_settings_write(pending)
                return
            receipt = pending.attempt(None)
            if getattr(receipt, "lock_contended", False):
                self._wait_for_settings_lock(pending, receipt)
                return
        else:
            receipt = pending.receipt
        self._finish_settings_write(pending, receipt)

    def _finish_settings_write(self, pending: _PendingSettingsWrite, receipt) -> None:
        self._pending_settings_write = None
        committed = pending.complete(receipt)
        if pending.reading and self._pending_settings_write is not None:
            # The read handed off to a write on this tick. Keep the UI busy
            # until that transaction, including any lock retries, settles.
            return
        # An undo read can open a review without committing a disk change.
        status = "saved" if committed else "failed"
        if pending.reading and pending.operation == "undo" and committed:
            status = "preview"
        self._event({"kind": "settings_write", "operation": pending.operation, "status": status})

    @staticmethod
    def _settings_commit_error(receipt, fallback="SETTINGS-SAVE") -> str:
        from ..config import SettingsCommitReceipt, SettingsCommitState

        if not isinstance(receipt, SettingsCommitReceipt):
            return fallback
        if receipt.error_code in {"APP-CONFIG-CURRENT-CHANGED", "APP-CONFIG-READBACK-UNAVAILABLE",
                                  "APP-CONFIG-WRITE-LOCK", "APP-CONFIG-PREIMAGE-READ",
                                  "APP-CONFIG-REPAIR-SIZE-LIMIT", "APP-CONFIG-REPAIR-ARCHIVE-CHANGED"}:
            return receipt.error_code
        return {
            SettingsCommitState.ROLLED_BACK: "SETTINGS-SAVE-ROLLED-BACK",
            SettingsCommitState.INDETERMINATE: "SETTINGS-SAVE-UNCONFIRMED",
        }.get(receipt.state, fallback)

    def repair_settings(self, settings, expected_source_hash: str) -> None:
        if (self._pending_settings_write is not None or self.lifecycle.exit_requested
                or self._shutdown_requested() or self.lifecycle.state is not ProcessState.IDLE
                or not expected_source_hash or self.window.settings_repair_hash != expected_source_hash
                or settings.active_project_id not in dict(self.window.project_options)):
            return
        settings = deepcopy(settings)
        self._read_settings_for_write("repair", lambda observed: self._repair_observed_settings(
            settings, expected_source_hash, observed))

    def _repair_observed_settings(self, settings, expected_source_hash: str, observed) -> bool:
        from ..config import SettingsLoadState

        if self._shutdown_requested():
            return False
        oversized = getattr(observed, "repair_error_code", "") == "APP-CONFIG-OVERSIZED"
        if (not oversized and observed.state not in {SettingsLoadState.INVALID, SettingsLoadState.UNSUPPORTED_SCHEMA}
                or observed.source_hash != expected_source_hash):
            self._error("SETTINGS-REPAIR-CHANGED")
            return False
        archive = None

        def attempt(can_write):
            nonlocal archive
            if archive is None or getattr(archive, "lock_contended", False):
                options = {"wait_for_lock": False} if isinstance(self.settings_store, SettingsStore) else {}
                if can_write is not None:
                    options["can_write"] = can_write
                archive = self.settings_store.prepare_invalid_settings_repair(
                    expected_source_hash=expected_source_hash, retain_primary=True, **options)
                if not archive.prepared:
                    return archive
            # Once archiving succeeds, any later lock contention retries
            # against the same retained backup and the first observed hash.
            return self._save_observed_settings(settings, observed, repair=archive, can_write=can_write)

        def complete(receipt):
            if self._shutdown_requested():
                return False
            if archive is not None and receipt is archive:
                self._error(archive.error_code if archive.error_code in {
                    "APP-CONFIG-CURRENT-CHANGED", "APP-CONFIG-WRITE-LOCK", "APP-CONFIG-PREIMAGE-READ",
                    "APP-CONFIG-READBACK-UNAVAILABLE"} else "SETTINGS-SAVE")
                return False
            if not receipt:
                self._error(self._settings_commit_error(receipt))
                return False
            self._preference_undo.clear()
            self.window.settings_repair_hash = ""
            self._apply_loaded_settings(settings)
            return True

        self._submit_settings_write("repair", attempt, complete)
        return True

    def _save_capacity_profile(self, settings, on_commit, current) -> None:
        if not self.save_settings(settings, on_commit=on_commit, current=current):
            on_commit(False)

    def save_settings(self, settings, *, on_commit=None, current=None, operation="save") -> bool:
        if (self._pending_settings_write is not None or self.lifecycle.exit_requested
                or self._shutdown_requested() or self._audio_probe_in_progress()):
            return False
        settings = deepcopy(settings)
        return self._read_settings_for_write(
            operation, lambda previous: self._save_loaded_settings(
                settings, previous, on_commit=on_commit, current=current, operation=operation),
            validate=current, on_failure=on_commit,
        )

    def _save_loaded_settings(self, settings, previous, *, on_commit, current, operation) -> bool:
        from ..config import SettingsLoadState

        if self._shutdown_requested():
            return False
        displayed = self.window.settings
        live_changes = {name: getattr(settings, name) for name in (*LIVE_DISPLAY_SETTINGS, *LIVE_ANSWER_SETTINGS)
                        if getattr(settings, name) != getattr(displayed, name)}
        live_only = replace(settings, **{name: getattr(displayed, name) for name in live_changes}) == displayed
        answer_changed = any(name in live_changes for name in LIVE_ANSWER_SETTINGS)
        phone_changed = any(name in live_changes for name in PHONE_READER_FIELDS)
        idle = self.lifecycle.state is ProcessState.IDLE
        running = self.lifecycle.state is ProcessState.RUNNING and not self._audio_probe
        first_run = previous.state is SettingsLoadState.MISSING and self._is_portable_setup()
        if first_run:
            if live_only and not answer_changed:
                # Display shortcuts work before setup without creating settings authority.
                self.window.apply_settings(settings, persisted=False)
                return True
            if settings.active_project_id not in dict(self.window.project_options):
                self._error(self._portable_setup_code())
                return False
        elif (previous.state is not SettingsLoadState.VALID or previous.settings is None
              or getattr(previous, "repair_error_code", "")):
            self._show_settings_read_error(previous, "SETTINGS-REPAIR-REQUIRED")
            return False
        before = None if first_run else previous.settings
        if not live_only and not idle:
            self._error("SETTINGS-NEXT-SESSION")
            return False
        if (not live_only or answer_changed) and before is not None and before != displayed:
            # A full dialog draft may contain a permission since withdrawn
            # on disk. Only display shortcuts can safely merge their delta.
            self._error("APP-CONFIG-CURRENT-CHANGED")
            return False
        pending_commands = int(phone_changed and running)
        if (answer_changed and not idle or pending_commands) and not self._scene_settings_writable(pending_commands):
            return False
        candidate = deepcopy(replace(before, **live_changes)) if live_only and before is not None else settings

        def complete(receipt):
            committed = self._complete_settings_save(receipt, before, candidate, displayed, live_changes,
                                                      idle, answer_changed, phone_changed and running)
            if on_commit is not None:
                on_commit(committed)
            return committed

        self._submit_settings_write(
            operation, lambda can_write: self._save_observed_settings(candidate, previous, can_write=can_write),
            complete,
            validate=lambda: (current is None or current()) and (
                not (answer_changed and not idle or pending_commands)
                or self._scene_settings_writable(pending_commands)),
        )
        return True

    def _complete_settings_save(self, receipt, before, candidate, displayed, live_changes,
                                idle, answer_changed, publish_phone):
        if self._shutdown_requested():
            return False
        if not receipt:
            self._error(self._settings_commit_error(receipt))
            return False
        if before is not None:
            changes = {name: (getattr(before, name), getattr(candidate, name)) for name in _UNDOABLE_PREFERENCES
                       if getattr(before, name) != getattr(candidate, name)}
            if "active_project_id" in changes:
                # Undo must restore the pair and reject a replaced generation,
                # but a material update in the same project is not a preference.
                changes["project_pack_epoch"] = (before.project_pack_epoch, candidate.project_pack_epoch)
            if before.screen_capture_window_id or candidate.screen_capture_window_id:
                # A window choice is outside undo. Its empty display id cannot
                # be replayed alone: that would capture the primary desktop.
                changes.pop("screen_capture_display_id", None)
                if "screen_capture_display_id" in self._preference_undo:
                    self._preference_undo = {name: pair for name, pair in self._preference_undo.items()
                                             if name != "screen_capture_display_id"}
            if changes:
                self._preference_undo = deepcopy(changes)
        updated = candidate if idle else replace(displayed, **live_changes)
        if answer_changed and not idle:
            self._publish_answer_preferences(updated)
        self.window.apply_settings(updated)
        if idle and not same_worker_settings(displayed, updated):
            self._qwen_warmup.sync(updated)
        if publish_phone:
            self._send_phone_reader_preferences(updated)
        return True

    def _scene_settings_writable(self, pending_commands: int) -> bool:
        writer = self._command_writer
        if (self.lifecycle.state is not ProcessState.RUNNING or self._audio_probe
                or not self._session_id or writer is None):
            self._error("SETTINGS-NEXT-SESSION")
            return False
        if writer.outgoing.qsize() + pending_commands > writer.outgoing.maxsize:
            self._error("COMMAND-QUEUE-FULL")
            return False
        return True

    def _publish_answer_preferences(self, settings) -> None:
        # The next question may be admitted while command IPC is still busy.
        self.lifecycle.worker.answer_preference_slot.write(
            AnswerExpressionPreferences.from_settings(settings),
            final_delay_ms=settings.interviewer_final_delay_ms,
            recovery_buffer_seconds=settings.audio_recovery_buffer_seconds)

    def _send_phone_reader_preferences(self, settings) -> None:
        if not self._send({"kind": "command", "command": "set_phone_reader_preferences",
                           "request_id": uuid4().hex, "session_id": self._session_id,
                           "preferences": PhoneReaderPreferences.from_settings(settings)}):
            self._error("SETTINGS-PHONE-READER-UNAPPLIED")

    def _observe_loopback_route(self, event):
        endpoint = event.get("loopback_endpoint")
        if isinstance(endpoint, str) and endpoint.startswith("soundcard-loopback:"):
            self._interviewer_endpoint = endpoint
            self._opened_audio[TranscriptSpeaker.INTERVIEWER] = endpoint, self.window.settings.loopback_device_id

    def _remember_opened_audio(self, opened, *, temporary_loopback=False) -> None:
        from ..config import SettingsLoadState

        displayed = self.window.settings
        updates = {name: opened[speaker] for speaker, name in _AUDIO_DEVICE_FIELDS.items()
                   if not (temporary_loopback and speaker is TranscriptSpeaker.INTERVIEWER)
                   if opened[speaker] and opened[speaker] != getattr(displayed, name)}
        if updates and self._pending_settings_write is None:
            observed = self.settings_store.load_result()
            current = observed.settings
            receipt = None
            if (observed.state is SettingsLoadState.VALID and current is not None
                    and replace(current, **{name: getattr(displayed, name) for name in LIVE_DISPLAY_SETTINGS}) == displayed):
                receipt = self._save_observed_settings(replace(current, **updates), observed)
            if receipt:
                self.window.settings = displayed = replace(displayed, **updates)
            else:
                self._error(self._settings_commit_error(receipt, "SETTINGS-DEVICE-SAVE"))
        self._opened_audio = {
            speaker: (endpoint, getattr(displayed, _AUDIO_DEVICE_FIELDS[speaker]))
            for speaker, endpoint in opened.items()
            if endpoint
        }
        self._audio_return = None

    def _undo_settings(self) -> None:
        if (self._pending_settings_write is not None or self.lifecycle.exit_requested
                or self._shutdown_requested() or self._audio_probe_in_progress()):
            return
        changes = self._preference_undo
        if not changes:
            self._event({"kind": "settings_undo", "accepted": False, "reason": "unavailable"})
            return
        idle = self.lifecycle.state is ProcessState.IDLE
        if not idle and any(name not in (*LIVE_DISPLAY_SETTINGS, *LIVE_ANSWER_SETTINGS) for name in changes):
            self._event({"kind": "settings_undo", "accepted": False, "reason": "wait_for_idle"})
            return
        confirm = getattr(self.window, "_confirm_settings_undo", None)
        self._read_settings_for_write(
            "undo", lambda loaded: self._undo_loaded_settings(loaded, changes, idle, confirm=confirm))

    def _undo_loaded_settings(self, loaded, changes, idle, *, confirm=None) -> bool:
        from ..config import SettingsLoadResult, SettingsLoadState

        current = loaded.settings
        if loaded.state is not SettingsLoadState.VALID or current is None:
            self._error("SETTINGS-REPAIR-REQUIRED")
            self._event({"kind": "settings_undo", "accepted": False, "reason": "invalid"})
            return False
        if (("screen_capture_display_id" in changes and current.screen_capture_window_id)
                or any(getattr(current, name) != applied for name, (_, applied) in changes.items())):
            self._preference_undo = {}
            self._event({"kind": "settings_undo", "accepted": False, "reason": "stale"})
            return False
        values = {name: previous for name, (previous, _) in changes.items()}
        projected = (self.window.project_answer_order(current, values["active_project_id"])
                     if "active_project_id" in values else current)
        restored = replace(projected, **values)
        answer_changed = any(name in values for name in LIVE_ANSWER_SETTINGS)
        phone_changed = any(name in values for name in PHONE_READER_FIELDS)
        running = self.lifecycle.state is ProcessState.RUNNING and not self._audio_probe
        pending_commands = int(phone_changed and running)
        if (answer_changed and not idle or pending_commands) and not self._scene_settings_writable(pending_commands):
            return False
        source_hash = getattr(loaded, "source_hash", "")
        if isinstance(loaded, SettingsLoadResult) and (not source_hash or loaded.recovery_source):
            self._event({"kind": "settings_undo", "accepted": False, "reason": "readback_unavailable"})
            return False

        def writable():
            return not (answer_changed and not idle or pending_commands) or self._scene_settings_writable(pending_commands)

        def submit():
            # Retain the very same disk preimage across the review. The store
            # checks its hash again under the write lock, including on retry.
            self._submit_settings_write(
                "undo", lambda can_write: self._save_observed_settings(restored, loaded, can_write=can_write),
                lambda receipt: self._complete_settings_undo(receipt, restored, values, idle, answer_changed,
                                                             phone_changed and running),
                validate=writable,
            )

        if confirm is not None:
            scope = self._settings_write_scope()
            guard = self.window.settings_write_guard("undo")

            def approved():
                if self.lifecycle.exit_requested or self._shutdown_requested():
                    return
                if (self._pending_settings_write is not None or changes is not self._preference_undo
                        or self._audio_probe_in_progress() or scope != self._settings_write_scope()
                        or guard is None or not guard()):
                    self._event({"kind": "settings_undo", "accepted": False, "reason": "stale"})
                    return
                if writable():
                    submit()

            return confirm(current, restored, changes, approved)
        submit()
        return True

    def _complete_settings_undo(self, receipt, restored, values, idle, answer_changed, publish_phone):
        if self._shutdown_requested():
            return False
        if getattr(receipt, "error_code", "") == "APP-CONFIG-CURRENT-CHANGED":
            self._preference_undo = {}
            self._event({"kind": "settings_undo", "accepted": False, "reason": "stale"})
            return False
        if not receipt:
            code = self._settings_commit_error(receipt)
            reason = {
                "APP-CONFIG-READBACK-UNAVAILABLE": "readback_unavailable",
                "APP-CONFIG-PREIMAGE-READ": "readback_unavailable",
                "SETTINGS-SAVE-UNCONFIRMED": "readback_unavailable",
                "SETTINGS-SAVE-ROLLED-BACK": "rolled_back",
            }.get(code, "save_failed")
            self._error(code)
            self._event({"kind": "settings_undo", "accepted": False, "reason": reason})
            return False
        self._preference_undo = {}
        # Undoing a live display preference must preserve the running scene's
        # settings even if the on-disk next scene changed in the meantime.
        displayed = self.window.settings
        updated = restored if idle else replace(displayed, **values)
        if answer_changed and not idle:
            self._publish_answer_preferences(updated)
        self.window.apply_settings(updated)
        if idle and not same_worker_settings(displayed, updated):
            self._qwen_warmup.sync(updated)
        if publish_phone:
            self._send_phone_reader_preferences(self.window.settings)
        self._event({"kind": "settings_undo", "accepted": True})
        return True

    def _event(self, event: dict, *, stop: StopReceipt | None = None, save_diagnostic: bool = True,
               publish: bool = True, stop_generation: int | None = None) -> None:
        self._record_diagnostic(event, stop=stop, stop_generation=stop_generation)
        kind = event.get("kind")
        self._index_priority.observe(event)
        if kind == "phase" and event.get("phase") != "stopped" and self._audio_probe_in_progress():
            event = {**event, "audio_probe_locked": True}
        if kind == "phase" and event.get("phase") in {"stopping", "exiting", "recovering", "failed", "stopped"}:
            if (dialog := self._cloud_dialog) is not None and getattr(dialog, "session_usage", None) is not None:
                dialog.reject()
        code = safe_label(event.get("code"))
        if kind == "command_result" and event.get("accepted") is False:
            code = safe_label(event.get("error"))
            command = safe_label(event.get("command"))
            # These receipts follow an ordered error from the worker or the
            # local phone-mutation handler. Keep their UI and action updates.
            if (command == "phone_rotate_tokens" or code == "SESSION-COMMAND"
                    or code in _REPORTED_COMMAND_FAILURES.get(command, ())):
                save_diagnostic = False
        if save_diagnostic and code and (kind == "error"
                     or kind == "answer_result" and event.get("status") in {"failed", "truncated"}
                      or kind == "audio_gap" and event.get("status") in {"reconnecting", "suspended"}
                     or kind == "command_result" and event.get("accepted") is False
                     or kind == "phone" and code in _PHONE_WLAN_FAILURES.values()):
            self._save_automatic_diagnostic(code, kind, stop=stop,
                                            worker_pid=stop.worker_pid if stop is not None else None,
                                            worker_generation=stop_generation)
        if publish:
            self.window.apply_event(event)

    def _record_diagnostic(self, event: dict, *, stop: StopReceipt | None = None,
                           stop_generation: int | None = None) -> None:
        kind = safe_label(event.get("kind"))
        if kind is None or (kind.startswith("diagnostic") and kind != "diagnostic_action"):
            return
        if kind == "stop_result" and type(stop) is not StopReceipt:
            return  # Only the desktop lifecycle owner supplies a STOP receipt.
        safe = {"kind": kind}
        for key in ("code", "type", "phase", "status", "stage", "cleanup_code"):
            label = safe_label(event.get(key))
            if label is not None:
                safe[key] = label
        if kind == "error" and (frames := safe_application_frames(event.get("frames"))):
            safe["application_frames"] = frames
        if type(event.get("revision")) is int:
            safe["revision"] = event["revision"]
        if kind == "diagnostic_action":
            action = event.get("action")
            if not isinstance(action, str) or action not in ACTION_LABELS:
                return
            status = safe.get("status")
            if type(event.get("queued")) is bool:
                status = "queued" if event["queued"] else "refused"
            safe["action"] = action
            safe["status"] = status if status in ACTION_STATUSES else "requested"
            safe["origin"] = "phone_b" if event.get("origin") == "phone_b" else "desktop"
        if kind == "phase" and safe.get("stage") == "START-AUDIO":
            safe.update(safe_audio_startup(event))
            self._reported_startup_pcm.update(key for key in safe.get("audio_startup_ms", {})
                                              if key.endswith("_first_pcm"))
        if kind == "audio_gap":
            speaker = event.get("speaker")
            if (type(speaker) is not str or speaker not in ("INTERVIEWER", "CANDIDATE")
                    or safe.get("status") not in ("reconnecting", "resumed", "suspended", "padded")
                    or safe.get("code") not in _AUDIO_GAP_CODES):
                return
            safe["speaker"] = speaker
            if safe["status"] in {"resumed", "suspended"}:
                duration = self._audio_captures[speaker].recovery_ms
                if type(duration) is int and 0 <= duration <= 600_000:
                    safe["recovery_ms"] = duration
                if (speaker == "INTERVIEWER" and safe["status"] == "resumed"
                        and event.get("temporary_loopback_name")):
                    safe["temporary_output"] = True
            if safe["status"] in ("reconnecting", "suspended"):
                # An automatic gap report must use this notice's location and time.
                safe.setdefault("stage", "SESSION-RUNTIME")
                safe["recorded_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            if ((safe.get("code") == "ASR-AUDIO-GAP" or safe["status"] == "resumed")
                    and (gap := safe_capture_gap(event.get("audio_capture_gap")))):
                safe["audio_capture_gap"] = gap
        if kind == "audio_probe_cloud":
            speaker = event.get("speaker")
            if speaker in (TranscriptSpeaker.INTERVIEWER, TranscriptSpeaker.CANDIDATE):
                safe["speaker"] = str(speaker)
        if kind in {"error", "fatal", "audio_probe_cloud"}:
            if capture := safe_capture_failure(event.get("audio_capture_failure")):
                safe["audio_capture_failure"] = capture
            if event.get("audio_capture_speaker") in ("INTERVIEWER", "CANDIDATE"):
                safe["speaker"] = event["audio_capture_speaker"]
        if kind in {"error", "fatal", "audio_gap"} and safe.get("code") == "ASR-CONNECTION-LOST":
            if disconnect := safe_asr_disconnect(event.get("asr_disconnect")):
                safe["asr_disconnect"] = disconnect
        if (kind == "audio_gap" and safe.get("code") == "ASR-AUDIO-QUEUE-FULL"
                and safe.get("status") in {"reconnecting", "suspended"}
                and (queue := safe_audio_queue(event.get("audio_queue")))):
            safe["audio_queue"] = queue
        if kind in {"error", "fatal", "answer_result", "audio_probe_cloud"} and "code" in safe:
            safe["recorded_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        if kind == "phone" and safe.get("code") == "PHONE-WLAN-REACHABILITY":
            for key in ("viewer_ready", "controller_ready"):
                if type(event.get(key)) is bool:
                    safe[key] = event[key]
        if kind in {"screenshot_pending", "error", "fatal"}:
            backend = event.get("screenshot_backend")
            if isinstance(backend, str) and backend in SCREENSHOT_BACKEND_LABELS:
                safe["screenshot_backend"] = backend
        safe["elapsed_ms"] = self._diagnostic_elapsed()
        safe["state"] = self.lifecycle.state.value
        owner = self.lifecycle.worker
        safe["worker_pid"] = owner.pid if owner is not None else None
        safe["_worker_generation"] = getattr(owner, "diagnostic_generation", None)
        if kind == "answer_result":
            timing = event.get("latency_ms", {})
            safe["latency_ms"] = {name: timing[name] for name in (
                "capture_end_to_final_ms", "final_to_dispatch_ms", "dispatch_to_first_body_ms",
                "first_body_to_result_ms", "dispatch_to_result_ms")
                if isinstance(timing, dict) and type(timing.get(name)) is int}
            if (safe.get("code") == "sse_response_too_large" and safe.get("status") == "failed"
                    and (size := safe_response_byte_limit(event.get("response_byte_limit")))):
                safe["response_byte_limit"] = size
        if stop is not None:
            safe["worker_pid"] = stop.worker_pid
            safe["_worker_generation"] = stop_generation
            if kind == "stop_result":
                safe["result"] = asdict(stop)
                if stop.probe_failure is not None:
                    safe["code"] = stop.probe_failure.code
                safe["state"] = "stopping" if stop.handles == "closed" else "failed"
        step = reproduction_step(safe)
        # Export failures are visible and can be retried, but should not
        # supersede the incident that the user is trying to reproduce.
        if step and safe.get("code") != "DIAGNOSTIC-WRITE":
            self._diagnostic_steps.append(step)
            if (kind in {"fatal", "error"} and safe.get("code") != "START-PORTABLE-PROJECT-REQUIRED"
                    or kind == "answer_result" and safe.get("status") in {"failed", "truncated"}):
                self._last_fault_steps = tuple(self._diagnostic_steps)
            if self._diagnostic_detail_active():
                detail = {"heartbeat_sequence": self._watchdog.last_sequence,
                          "milliseconds_since_progress": round(self._watchdog.seconds_without_progress * 1000)}
                safe["detail"] = detail
        self._safe_events.append(safe)

    def _error(self, code: str, *, save_diagnostic: bool = True, stop: StopReceipt | None = None,
               stop_generation: int | None = None, **details) -> None:
        self._event({"kind": "error", "code": code, **details}, save_diagnostic=save_diagnostic,
                    stop=stop, stop_generation=stop_generation)

    def _record_local_error(self, code: str) -> None:
        self._record_diagnostic({"kind": "error", "code": code})
        self._save_automatic_diagnostic(code, "error")

    def _capture_ready(self) -> bool:
        code = self.window.recheck_capture_protection()
        if code:
            self._error(code)
        return not code

    def _opening_index_progress(self, model):
        project = self.window.settings.active_project_id
        if model == "qwen4b":
            if getattr(self._qwen_warmup, "first_project", project) != project:
                return "draft", 0, 0, None
            return self._qwen_warmup.preparation_progress()
        gte = self._gte_indexing
        if getattr(gte, "first_project", project) not in (None, project):
            # A settings draft owns this batch. Its progress cannot certify or
            # invalidate the saved project. A verified GTE index is reusable.
            if gte.ready_for(project):
                return "ready", 1, 1, 0.0
            return ("draft" if gte.status()[4] else "superseded"), 0, 0, None
        return gte.preparation_progress()

    def _standby_endpoint(self, settings):
        return self._qwen_warmup.endpoint if settings.semantic_retrieval_model == "qwen4b" else None

    def _standby_ready(self, settings):
        return (self._standby.ready(settings, self._standby_endpoint(settings))
                and self._opening_index_progress(settings.semantic_retrieval_model)[0] == "ready")

    def _retry_standby(self):
        if self._standby is not None and not self._shutdown_requested():
            self._standby.refresh = True
            self._standby.automatic = False
            self._standby.invalidate()
            self._standby_check_at = 0.0
            self._poll_standby()

    def _poll_standby(self):
        pending = self._standby
        if (not pending.drain() or self.lifecycle.state is not ProcessState.IDLE
                or self.lifecycle.exit_requested or self._shutdown_requested()
                or self._exit_after_transcript or self._start_admission is not None
                or self._pending_settings_write is not None):
            return
        now = monotonic()
        if now < self._standby_check_at:
            return
        self._standby_check_at = now + 0.10
        settings = self.window.settings
        project, model = settings.active_project_id, settings.semantic_retrieval_model
        if not settings.auto_start_training or (self._session_ended is not None and self._session_ended.value):
            pending.automatic = False
        projects = tuple(key for key, _ in self.window.project_options)
        if (not project or project not in projects or project in getattr(self.window, "unavailable_projects", ())
                or getattr(self.window, "settings_repair_hash", "")
                or (getattr(self.paths, "portable", False) and not settings.cloud_asr_endpoint)):
            pending.automatic = False
            pending.invalidate()
            pending.show("idle")
            return
        if model == "qwen4b":
            setup = getattr(getattr(self.window, "_dialog", None), "qwen_setup", None)
            operation = getattr(self.window, "_qwen_operation", None)
            if (setup is not None and setup.testing) or (operation is not None and not operation.done()):
                # A timing test may outlive its settings dialog and borrow the running service.
                pending.show("loading", "正在检测 Qwen 性能")
                return
            # Closing settings re-syncs the saved Qwen selection. A draft
            # cancellation can already have withdrawn the previous endpoint.
            if setup is not None and self._opening_index_progress(model)[0] == "draft":
                pending.show("loading", "正在使用设置中的项目，关闭设置后恢复当前项目准备")
                return
            if not pending.failure and pending.matches(settings, self._qwen_warmup.endpoint):
                self._qwen_warmup.recover_standby(settings)
        endpoint = self._standby_endpoint(settings)
        if (model == "qwen4b" and endpoint is None and same_worker_settings(pending.settings, settings)
                and not pending.failure and self._opening_index_progress(model)[0] == "cancelled"):
            # Cancelling an unpublished Qwen index also retires its endpoint.
            # Do not treat that withdrawal as a request to start indexing again.
            pending.fail("建立索引已终止，请在准备好后重试。")
            pending.endpoint = None
            return
        if model == "gte":
            stage = self._opening_index_progress(model)[0]
            if stage == "draft":
                pending.show("loading", "正在等待其他项目完成索引")
                return
            if stage == "superseded" and pending.matches(settings, endpoint) and not pending.failure:
                # A different project preempted the original build before it
                # published anything. Resume the saved one only after it drains.
                self._gte_indexing.prepare_all(project, (project,))
        if not pending.matches(settings, endpoint):
            pending.invalidate()
            pending.show("loading", "正在准备当前项目")
            if not pending.drain():
                return
            if model == "qwen4b":
                if pending.refresh:
                    self._qwen_warmup.sync(settings, refresh=True)
                self._qwen_warmup.prepare_all(settings, (project,))
            else:
                if pending.refresh:
                    self._gte_indexing.invalidate(project)
                self._gte_indexing.prepare_all(project, (project,))
            pending.refresh = False
            pending.begin(settings, self._standby_endpoint(settings))
        if pending.failure:
            return
        progress = self._opening_index_progress(model)
        state = progress[0]
        if state in {"failed", "cancelled", "idle"}:
            pending.fail("本地索引准备已停止，请检查项目或重试。")
            return
        if state != "ready":
            pending.show("loading", progress)
            return
        pending.advance()
        if pending.automatic and self._standby_ready(settings):
            pending.automatic = False
            # Re-enter the regular start path to recheck settings, consent,
            # screen protection, voice privacy and shutdown immediately.
            self._start(audio_probe=False, automatic=True)

    def tick(self) -> None:
        self._stop_if_shutdown_requested()
        if self._standby is not None:
            self._poll_standby()
        self._poll_application_phone()
        self._retry_settings_write()
        self._poll_transcript_write()
        self._expire_diagnostic_detail()
        self._poll_diagnostic_io()
        if (not self._balance_results.empty()
                and (self._balance_thread is None or not self._balance_thread.is_alive())):
            request, result = self._balance_results.get_nowait()
            self._show_balance_result(request, result)
        if (not self._preflight_results.empty()
                and (self._local_preflight_thread is None or not self._local_preflight_thread.is_alive())):
            request, results = self._preflight_results.get_nowait()
            self._show_preflight_result(request, results)
        now = monotonic()
        if now - self._last_heartbeat >= 0.5:
            self._last_heartbeat = now
            self._progress_sequence += 1
            try:
                self.guardian_connection.send(("progress", self._progress_sequence, float(now)))
            except (OSError, EOFError):
                self.guardian_stop()
        owner = self.lifecycle.worker
        if owner is not self._observed:
            self._observed = owner
            self._watchdog.attach()
            self._last_worker_event = None
            self._last_cloud_usage = None
            self._reset_audio_activity()
            self._last_asr_progress = None
            self._worker_phase = ""
            self._worker_pipe_error = None
            if owner is not None and self.lifecycle.accepts(owner):
                # Retain the Job in lifecycle before starting the pipe writer.
                # If thread creation fails, normal STOP still owns that Job.
                try:
                    outgoing = queue.Queue(maxsize=32)
                    stopping = threading.Event()
                    thread = threading.Thread(
                        target=self._writer, args=(owner, outgoing, stopping, self._write_faults.append),
                        name="session-command-pipe", daemon=True,
                    )
                    thread.start()
                except (OSError, RuntimeError) as error:
                    self._worker_event(owner, {"kind": "fatal", "code": "WORKER-COMMAND-WRITER",
                                               "type": type(error).__name__, "retryable": False})
                    owner = self.lifecycle.worker
                else:
                    self._command_writer = _CommandWriter(owner, outgoing, stopping, thread)
        while self._write_faults:
            failed, error_type = self._write_faults.popleft()
            if self.lifecycle.accepts(failed):
                self._worker_event(failed, {"kind": "fatal", "code": "WORKER-COMMAND-PIPE",
                                            "type": error_type, "retryable": True,
                                            "detection": "worker_pipe_write", "stage": "worker_pipe_write"})
        if owner is not None and owner.connection is not None:
            try:
                for _ in range(_WORKER_READ_LIMIT):
                    # Keep events after READY ordered in the bounded worker
                    # pipe. STOP still drains its final transcripts and ports.
                    if self.lifecycle.accepts(owner) and self._ready_waiting(owner):
                        break
                    if not owner.connection.poll():
                        break
                    try:
                        event = owner.connection.recv()
                    except pickle.UnpicklingError:
                        if not self.lifecycle.accepts(owner):
                            continue
                        self._worker_event(owner, {"kind": "fatal", "code": "WORKER-IPC-INVALID",
                                                   "type": "UnpicklingError", "retryable": False,
                                                   "detection": "worker_pipe_decode", "stage": "worker_pipe_decode"})
                        break
                    kind = _worker_message_kind(event)
                    if kind is None:
                        if not self.lifecycle.accepts(owner):
                            continue  # Still drain valid port ownership announcements after STOP.
                        self._worker_event(owner, {"kind": "fatal", "code": "WORKER-IPC-INVALID",
                                                   "retryable": False, "detection": "worker_pipe_shape",
                                                   "stage": "worker_pipe_shape"})
                        break
                    if kind in {"phone", "phone_ports"}:
                        self._track_worker_ports(owner, event)
                        if kind == "phone_ports":
                            continue
                    if not self.lifecycle.accepts(owner):
                        if kind == "transcript":
                            self._archive_transcript(owner, event)
                        continue
                    if kind == "progress":
                        advanced = self._watchdog.progress(event[1], event[3] if len(event) == 4 else None)
                        if advanced and len(event) >= 3 and event[2] is not None:
                            self._show_cloud_usage(event[2])
                    else:
                        self._last_worker_event = kind
                        if kind in {"transcript", "transcript_partial", "transcript_empty"}:
                            self._last_asr_progress = now
                        if kind in {"phase", "question", "question_submitted", "answer_delta"}:
                            self._worker_phase = event.get("phase") or kind
                        self._worker_event(owner, event)
            except (EOFError, OSError) as error:
                if self.lifecycle.accepts(owner):
                    self._worker_pipe_error = type(error).__name__
                    detection = "worker_pipe_read" if owner.process.is_alive() else "process_exited"
                    self._worker_event(owner, {"kind": "fatal", "code": "WORKER-NO-PROGRESS",
                                               "type": self._worker_pipe_error, "retryable": True,
                                               "detection": detection, "stage": "worker_pipe_read"})
            if self.lifecycle.accepts(owner) and not self._expire_worker_start(owner):
                alive = owner.process.is_alive()
                detection = self._watchdog.stall_stage if alive else "process_exited"
                if alive and self._ready_waiting(owner):
                    # Progress is queued behind the bounded permission check.
                    detection = None
                # A dead or stalled worker cannot deliver its own fault.
                if detection:
                    self._worker_event(owner, {"kind": "fatal", "code": "WORKER-NO-PROGRESS",
                                               "retryable": True, "detection": detection})
        forced_before = self.lifecycle.forced
        self.lifecycle.tick()
        if (not forced_before and self.lifecycle.forced
                and self.lifecycle.state is ProcessState.STOPPING):
            self.window.apply_event({"kind": "cleanup_progress", "detail": "正在核对进程和端口是否释放"})
        self._stop_if_shutdown_requested()
        self._expire_diagnostic_detail()
        stop = self.lifecycle.last_stop
        incident = None
        if stop is not None and stop is not self._last_stop:
            self._last_stop = stop
            generation = getattr(owner, "diagnostic_generation", None)
            if self._worker_diagnostic is not None and self._worker_diagnostic[0] == stop.worker_pid:
                incident = self._worker_diagnostic
                generation = incident[3]
                self._reconcile_retired_fault(stop)
            self._event({"kind": "stop_result", "result": asdict(stop)}, stop=stop, stop_generation=generation)
            if (incident is None and stop.handles == "closed" and not stop.retired_after_fault
                    and stop.worker_failure is not None and stop.worker_failure.lost_speaker is not None):
                # An explicit END or EXIT never re-admits the old scene.
                # Its exact worker can still confirm the preceding audio fault.
                self._save_automatic_diagnostic(stop.worker_failure.code, "audio_capture_stop",
                                                stop=stop, worker_pid=stop.worker_pid, worker_generation=generation)
            if self._network_recheck_pending and self.lifecycle.worker is None:
                self._event({"kind": "phase", "phase": "recovering", "recovery_proof": self._recovery_proof})
            if stop.retired_after_fault and stop.answer_request_code is not None:
                self._error("ANSWER-OWNER-FAILED", save_diagnostic=incident is None,
                            answer_request_code=stop.answer_request_code,
                            cleanup_code=stop.error_code)
            # STOP clears the active probe state before its owner retires.
            elif (self.lifecycle.state is ProcessState.IDLE and not stop.retired_after_fault
                    and getattr(owner, "audio_probe_failure_slot", None) is None
                    and stop.error_code == "SESSION-CLOSE-UNCONFIRMED" and stop.service_cleanup == "forced"
                    and stop.process_tree == "released" and stop.listening_ports in {"released", "not_tracked"}
                    and stop.handles == "closed"):
                self._error(stop.error_code, save_diagnostic=incident is None, stop=stop,
                            stop_generation=generation, local_session_force_cleared=True)
            elif (stop.handles == "closed" and stop.error_code
                    and stop.service_cleanup in {"failed", "forced", "unconfirmed"}):
                # A retired worker can report a service-close failure even
                # when the Job and local handles have physically released.
                failure = stop.worker_failure
                if stop.retired_after_fault and failure is not None:
                    self._error(failure.code, save_diagnostic=incident is None, cleanup_code=stop.error_code)
                else:
                    self._error(stop.error_code, save_diagnostic=incident is None, stop=stop,
                                stop_generation=generation)
            elif stop.retired_after_fault and stop.worker_failure is not None:
                self._error(stop.worker_failure.code, save_diagnostic=incident is None)
        state = self.lifecycle.state
        if (self._scene_transcript is not None and self.lifecycle.worker is None
                and state in (ProcessState.IDLE, ProcessState.FAILED, ProcessState.EXITED)):
            self._finish_transcript_archive()
        if state is not self._last_state:
            self._last_state = state
            if state in (ProcessState.IDLE, ProcessState.FAILED) and self._application_phone is not None:
                # Failed admission or cancelled recovery must retire the hidden cache, too.
                self._application_phone.set_scene("")
            if state is ProcessState.IDLE:
                self._audio_probe = False
                self._event({"kind": "phase", "phase": "stopped"})
            elif state is ProcessState.FAILED:
                self._recovery_proof = None
                self._event({"kind": "phase", "phase": "failed",
                             "detail": "本场清场未完成" if self.lifecycle.worker is not None else "本场启动失败"})
                self._error(self.lifecycle.error_code, save_diagnostic=incident is None)
        if incident is not None:
            worker_pid, detected_code, target, generation = incident
            code = self._last_worker_fault["code"]
            pending = stop.handles != "closed"
            self._save_automatic_diagnostic(code, "worker_fault", target=target, stop=stop,
                                            cleanup_pending=pending, worker_pid=worker_pid,
                                            detected_code=detected_code, worker_generation=generation)
            if not pending:
                self._worker_diagnostic = None
        if self._exit_after_transcript:
            self._continue_transcript_exit()
        if state is ProcessState.EXITED and not self._desktop_closed:
            if self._standby is not None and not self._standby.drain():
                if self._preflight_stop_deadline is not None and monotonic() < self._preflight_stop_deadline:
                    return
                self.local_data_cleanup = "unconfirmed"
            if self._phone_preflight is not None:
                self.phone_preflight_cleanup = self._phone_preflight.stop_status()
            if self._application_phone is not None:
                status = self._application_phone.stop_status(self._preflight_stop_deadline)
                if status == "pending":
                    return
                if status == "unconfirmed":
                    self.phone_preflight_cleanup = "unconfirmed"
            self._poll_preflight_stop(monotonic())
            local_data_stop_status = getattr(self.window, "local_data_stop_status", None)
            # An index failure must not release a separate outstanding timing
            # operation early. Observe it independently within the same budget.
            local_status = local_data_stop_status() if local_data_stop_status is not None else "not_requested"
            if self.local_data_cleanup != "unconfirmed":
                self.local_data_cleanup = local_status
            if (self._transcript_write is not None or self._diagnostic_write is not None
                    or self._diagnostic_read is not None
                    or (self._pending_settings_write is not None and self._pending_settings_write.future is not None)):
                if self._preflight_stop_deadline is not None and monotonic() < self._preflight_stop_deadline:
                    return
                self.local_data_cleanup = "unconfirmed"
            index_cleanup = self._index_stop_status()
            if index_cleanup == "pending":
                return
            if index_cleanup == "unconfirmed":
                self.local_data_cleanup = "unconfirmed"
            if not self._qwen_warmup.close(timeout=0.0):
                if self._preflight_stop_deadline is not None and monotonic() < self._preflight_stop_deadline:
                    return
                self.local_data_cleanup = "unconfirmed"
            if local_status == "pending":
                if self._preflight_stop_deadline is not None and monotonic() < self._preflight_stop_deadline:
                    return
                self.local_data_cleanup = "unconfirmed"
            if "pending" in {self.phone_preflight_cleanup, self.preflight_cleanup}:
                return
            if self.local_data_cleanup == "unconfirmed":
                self._error("LOCAL-DATA-CLEANUP-UNCONFIRMED")
            if self.phone_preflight_cleanup == "unconfirmed":
                self._error("PHONE-PREFLIGHT-CLOSE-UNCONFIRMED")
            if self.preflight_cleanup == "unconfirmed":
                self._error("PREFLIGHT-CLOSE-UNCONFIRMED")
            if not self._automatic_diagnostics.wait(0.1):
                logging.getLogger(__name__).warning("Automatic diagnostic save not confirmed at desktop exit")
            self._desktop_closed = True
            self.window.finish_close()
            if self._on_closed:
                self._on_closed()
        self._poll_audio_return(now)

    def _index_stop_status(self) -> str:
        """Verify the process receipt, not just the Python preparation thread."""
        owner = self._gte_indexing
        running = owner.status()[4]
        if not running and not getattr(owner, "cleanup_unconfirmed", False):
            return "closed"
        if self._preflight_stop_deadline is None or monotonic() >= self._preflight_stop_deadline:
            return "unconfirmed"
        if running:
            return "pending"
        if getattr(self, "_gte_cleanup_retry_failed", False):
            return "unconfirmed"
        retry = self._gte_cleanup_retry
        if retry is None:
            try:
                retry = threading.Thread(target=owner.retry_cleanup, name="gte-exit-check", daemon=True)
                retry.start()
            except (MemoryError, OSError, RuntimeError):
                self._gte_cleanup_retry_failed = True
                return "unconfirmed"
            self._gte_cleanup_retry = retry
        return "pending" if retry.is_alive() else (
            "unconfirmed" if owner.cleanup_unconfirmed else "closed")

    def _show_cloud_usage(self, status) -> None:
        if (self._session_id and isinstance(status, dict) and status.get("kind") == "cloud_usage"
                and status.get("session_id") == self._session_id):
            usage = dict(status)
            activity = usage.pop("audio_activity", {})
            timings = usage.pop("audio_startup_ms", None)
            if timings:
                # A silent endpoint can produce its first block after READY.
                # Publish once per original capture, not on every heartbeat.
                receipt = safe_audio_startup({"audio_step": "first_pcm", "audio_startup_ms": timings})
                first = {}
                for role, capture in self._audio_captures.items():
                    key = f"{role.lower()}_first_pcm"
                    ms = receipt.get("audio_startup_ms", {}).get(key)
                    if (ms is not None and key not in self._reported_startup_pcm and capture.active
                            and role in activity and activity[role][0] == capture.capture_id):
                        first[key] = ms
                if first:
                    self._record_diagnostic({"kind": "phase", "stage": "START-AUDIO", "audio_step": "first_pcm",
                                             "audio_startup_ms": first})
            phone_activity = usage.pop("phone_browser_activity", {})
            if self._application_phone is None:
                self._update_phone_browser_activity(phone_activity)
            if usage != self._last_cloud_usage:
                self._last_cloud_usage = usage
                self.window.apply_event(usage)
                if (dialog := self._cloud_dialog) is not None and getattr(dialog, "session_usage", None) is not None:
                    from ..ui.cloud_usage import usage_text
                    dialog.session_usage.setText(usage_text(usage, detail=True))
            previous = self._audio_activity_view()
            for speaker, capture in self._audio_captures.items():
                capture.observe(activity.get(speaker))
                if (self._session_ready_elapsed_ms is not None and capture.state == "sound_sent"
                        and activity.get(speaker) == (capture.capture_id, "sound_sent")):
                    capture.last_sound_elapsed_ms = self._diagnostic_elapsed() - self._session_ready_elapsed_ms
            self._publish_audio_activity(previous)

    def _reset_audio_activity(self) -> None:
        self._audio_captures = {speaker: _CaptureActivity() for speaker in _AUDIO_ROLES}

    def _update_phone_browser_activity(self, activity) -> None:
        link_identity = self._phone_link_identity()
        snapshot = link_identity, activity
        if not isinstance(activity, dict) or snapshot == self._phone_browser_activity:
            return
        self._phone_browser_activity = snapshot
        dialog = self._phone_dialog
        if dialog is not None and dialog.link_session_id == link_identity and self._phone_mutation is None:
            self._show_phone_browser_activity(dialog)

    def _show_phone_browser_activity(self, dialog) -> None:
        session_id, activity = self._phone_browser_activity
        current = (dialog.link_session_id and session_id == dialog.link_session_id
                   and self._phone_mutation is None and not dialog.rotation_waiting)
        for role, label in dialog.browser_activity.items():
            observation = activity.get(role) if current else None
            text = "尚无浏览器通信"
            if (isinstance(observation, tuple) and len(observation) == 2
                    and type(observation[0]) is int and 0 < observation[0] < 32_503_680_000):
                seen_at, recent = observation
                seen = datetime.fromtimestamp(seen_at).strftime("%H:%M:%S")
                text = f"最近通信 · {seen}" if recent is True else f"最近未通信 · 最后 {seen}"
            if label.text() != text:
                label.setText(text)

    def _audio_activity_view(self) -> dict[str, str]:
        return {speaker: capture.state for speaker, capture in self._audio_captures.items()
                if capture.state is not None}

    def _publish_audio_activity(self, previous: dict[str, str]) -> None:
        current = self._audio_activity_view()
        if self._session_id and current != previous:
            self.window.apply_event({"kind": "audio_activity", "session_id": self._session_id, "lanes": current})

    def _expire_worker_start(self, owner) -> bool:
        deadline = self._worker_start_deadline
        if (deadline is None or self.lifecycle.state is not ProcessState.STARTING
                or not self.lifecycle.accepts(owner) or monotonic() < deadline):
            return False
        self._worker_event(owner, {"kind": "fatal", "code": "START-SESSION-TIMEOUT",
                                   "type": "TimeoutError", "retryable": False,
                                   "detection": "business_startup_timeout", "stage": self._worker_start_stage})
        return True

    def _ready_waiting(self, owner) -> bool:
        pending = self._pending_settings_write
        return (self._ready_owner is owner or (pending is not None and pending.operation == "transcript_once"
                and not pending.retired and pending.scope[1] is owner))

    def _ready_current(self, owner) -> bool:
        return (not self._stop_if_shutdown_requested() and self.lifecycle.accepts(owner)
                and self.lifecycle.state is ProcessState.STARTING and not self._session_id
                and not self._expire_worker_start(owner))

    def _publish_ready(self, owner, event, *, consumed=None) -> bool:
        # The native capture check and device refresh can enter a nested
        # event loop. Bind this admission to just one worker and one scene.
        if not self._ready_current(owner):
            return False
        self._ready_owner = owner
        try:
            capture_ready = self._capture_ready()
            if not self._ready_current(owner):
                return False
            if not capture_ready:
                self._recovery_proof = None
                self.lifecycle.end_session()
                self._event({"kind": "phase", "phase": "failed", "detail": "本场启动失败"})
                return False
            opened = {}
            devices = event.get("devices")
            if (isinstance(devices, (tuple, list)) and len(devices) == 2
                    and all(isinstance(value, str) for value in devices)):
                opened = dict(zip(_AUDIO_DEVICE_FIELDS, devices, strict=True))
            microphone = opened.get(TranscriptSpeaker.CANDIDATE)
            if self._reopened and microphone and microphone != self._scene_microphone_id:
                self._worker_event(owner, {"kind": "fatal", "code": "ASR-AUDIO-ORIGINAL-UNAVAILABLE",
                                           "stage": "START-AUDIO", "lost_audio_speaker": "CANDIDATE"})
                return False
            pending = self._audio_return
            if (pending is not None and opened.get(pending.speaker) != pending.endpoint
                    and not (self._interviewer_paused and pending.speaker is TranscriptSpeaker.INTERVIEWER)
                    and (self._reopened or not pending.confirms_replacement(
                        opened.get(pending.speaker), event.get("device_options", {})))):
                self._worker_event(owner, {"kind": "fatal", "code": "ASR-AUDIO-ORIGINAL-UNAVAILABLE",
                                           "stage": "START-AUDIO"})
                return False
            if self._transcript_once_pending and consumed is None:
                if self._pending_settings_write is None:
                    self._consume_transcript_once(owner, event)
                else:
                    self._stop_session(exiting=False)
                    self._error("START-TRANSCRIPT-ONCE")
                return False
            options = event.get("device_options", {})
            if options:
                self.window.update_devices(microphones=options.get("microphones"),
                                           loopbacks=options.get("loopbacks"))
            if not self._ready_current(owner):
                return False
            if not owner.process.is_alive():
                self._worker_event(owner, {"kind": "fatal", "code": "WORKER-NO-PROGRESS",
                                           "retryable": True, "detection": "process_exited"})
                return False
            if not self.lifecycle.ready(owner):
                return False
            if consumed is not None:
                self.window.settings = consumed
                self._transcript_once_pending = False
            if self._scene_transcript is not None and self.window.settings.save_session_transcript is False:
                event = {**event, "transcript_once_active": True}
            self._worker_start_deadline = None
            self._worker_phase = event.get("phase") or "ready"
            if event.get("interviewer_paused") is not True or opened.get(TranscriptSpeaker.CANDIDATE):
                self._last_asr_progress = monotonic()
            if event["session_id"] != self._session_id:
                self._end_diagnostic_detail()
                self._reset_audio_activity()
                self._session_ready_elapsed_ms = self._diagnostic_elapsed()
            self._session_id = event["session_id"]
            self._scene_broad_after_capacity |= event.get("material_strategy_downgraded") is True
            if self._scene_broad_after_capacity:
                event = {**event, "material_strategy_downgraded": True}
            if self._application_phone is not None:
                self._application_phone.set_scene(self._session_id)
                if self._phone_dialog is not None:
                    self._show_phone()
            self._candidate_muted = event.get("candidate_muted") is True
            if owner.phone_reader_preferences != PhoneReaderPreferences.from_settings(self.window.settings):
                self._send_phone_reader_preferences(self.window.settings)
            for speaker, capture_id in event.get("audio_capture_ids", {}).items():
                self._audio_captures[speaker].confirm(capture_id)
            scope = _worker_scope(event.get("scope"))
            self._session_scope = scope if scope and scope[2] == self._session_id else None
            proof, self._recovery_proof = self._recovery_proof, None
            if (proof is not None and self._session_scope is not None
                    and proof[:2] == self._session_scope[:2] and proof[2] != self._session_id):
                event = {**event, "recovery_proof": proof}
            if self._reopened and self._last_worker_fault:
                event = {**event, "resolved_error": self._last_worker_fault["code"]}
            if opened:
                if microphone:
                    self._scene_microphone_id = microphone
                if opened[TranscriptSpeaker.INTERVIEWER]:
                    self._interviewer_endpoint = opened[TranscriptSpeaker.INTERVIEWER]
                self._remember_opened_audio(opened, temporary_loopback=bool(event.get("temporary_loopback_name")))
            self._event(event)
            return True
        finally:
            if self._ready_owner is owner:
                self._ready_owner = None

    def _worker_event(self, owner, event) -> None:
        if not self.lifecycle.accepts(owner) or self._stop_if_shutdown_requested():
            return
        local_fields = {"recovery_proof", "resolved_error", "resolved_errors", "audio_probe_locked",
                        "transcript_once_active"}
        if local_fields & event.keys():
            # Only this adapter validates recovery and warning resolution.
            event = {key: value for key, value in event.items() if key not in local_fields}
        kind = event.get("kind")
        if kind == "fatal" and self.lifecycle.state is ProcessState.STARTING:
            gate = getattr(owner, "standby", None)
            if gate is not None and gate.stage.value < 0:
                # The preloaded inputs changed at the click boundary. No live
                # session exists and crash recovery must never bypass admission.
                self._standby.refresh = True
                self._standby.show("loading", "本地资料或模型有变化，正在重新准备")
                self.lifecycle.end_session()
                self._last_state = None
                self._event({"kind": "phase", "phase": "stopping"})
                return
        if kind == "material_strategy_downgraded":
            if event.get("session_id") == self._session_id and self._session_id:
                self._scene_broad_after_capacity = True
                self._event(event)
            return
        if kind == "application_phone_reply":
            request_id = event.get("request_id")
            if type(request_id) is str and event.get("session_id") == self._session_id:
                call = self._application_phone_calls.pop(request_id, None)
                if call is not None and isinstance(event.get("result"), dict):
                    self._complete_application_phone_call(call, event["result"])
            return
        save_diagnostic = True
        previous_activity = None
        if (kind == "phase" and self.lifecycle.state is ProcessState.STARTING
                and event.get("stage") in _SESSION_PREPARATION_STAGES):
            self._worker_start_stage = event["stage"]
        if kind == "candidate_audio_state" or (
                kind == "command_result" and event.get("command") == "set_candidate_muted"):
            pending = self._candidate_mute_request
            if (pending is None or event.get("session_id") != self._session_id
                    or event.get("request_id") != pending[0]):
                return
            if kind == "candidate_audio_state":
                if not pending[1] or event.get("muted") is not True:
                    return
                self._candidate_muted = True
            else:
                self._candidate_mute_request = None
                if event.get("accepted") is True and event.get("muted") is pending[1]:
                    self._candidate_muted = pending[1]
                    if self._candidate_mute_intent is not None:
                        self._candidate_mute_intent.value = pending[1]
                    if not pending[1] and _valid_capture_id(capture_id := event.get("capture_id")):
                        # A close can finish a lane recovery without emitting
                        # an ASR resume. Only the explicit new unmute can
                        # confirm that successor's activity in this scene.
                        previous_activity = self._audio_activity_view()
                        self._audio_captures[TranscriptSpeaker.CANDIDATE].confirm(capture_id)
                        # A microphone absent at startup can first open on
                        # explicit unmute. Only the matching ACK may bind it.
                        endpoint = event.get("microphone_endpoint")
                        if type(endpoint) is str and endpoint:
                            self._scene_microphone_id = endpoint
                            self._opened_audio[TranscriptSpeaker.CANDIDATE] = (
                                endpoint, self.window.settings.microphone_device_id)
                    event = {**event, "resolved_error": "ASR-CANDIDATE-NOT-READY"}
                    event.pop("microphone_endpoint", None)
                elif event.get("error") == "audio_not_ready":
                    self._error("ASR-CANDIDATE-NOT-READY")
                event = {**event, "muted": self._candidate_muted}
        if kind == "audio_state" or (kind == "command_result" and event.get("command") == "set_interviewer_paused"):
            pending = self._interviewer_pause_request
            matches = (pending is not None and event.get("session_id") == self._session_id
                       and event.get("request_id") == pending[0])
            if kind == "audio_state" and (not matches or event.get("interviewer_paused") is not pending[1]):
                return
            if matches:
                _, paused = pending
                if event.get("interviewer_paused") is paused and (
                    kind == "audio_state" or event.get("accepted") is True
                ):
                    previous_activity = self._audio_activity_view()
                    capture = self._audio_captures[TranscriptSpeaker.INTERVIEWER]
                    if paused:
                        capture.retire()
                    elif kind == "audio_state" and _valid_capture_id(capture_id := event.get("capture_id")):
                        capture.confirm(capture_id)
                        self._observe_loopback_route(event)
                    self._interviewer_paused = paused
                    self._interviewer_pause_request = None
                    event = {**event, "resolved_error": "ASR-INTERVIEWER-NOT-READY"}
                    if not paused:
                        event["resolved_errors"] = ("ASR-AUDIO-ORIGINAL-UNAVAILABLE",)
                    if not paused and self._interviewer_endpoint:
                        self._opened_audio[TranscriptSpeaker.INTERVIEWER] = (
                            self._interviewer_endpoint, self.window.settings.loopback_device_id)
                        self._last_asr_progress = monotonic()
                elif (kind == "command_result" and event.get("accepted") is False
                        and event.get("error") != "SESSION-COMMAND"):
                    self._interviewer_pause_request = None
                    if event.get("error") == "audio_not_ready":
                        self._error("ASR-INTERVIEWER-NOT-READY")
        if kind == "phone_screenshot_action":
            action, status = event.get("action"), event.get("status")
            if (self._can_enable_diagnostic_detail() and event.get("session_id") == self._session_id
                    and isinstance(action, str) and action in RECEIPT_COMMANDS
                    and status in ("executed", "refused", "cancelled")):
                self._record_diagnostic({"kind": "diagnostic_action", "action": action,
                                         "status": status, "origin": "phone_b"})
            return
        if (kind == "command_result" and event.get("command") == "set_phone_reader_preferences"
                and self._session_id and event.get("session_id") == self._session_id
                and event.get("accepted") is False):
            self._error("SETTINGS-PHONE-READER-UNAPPLIED")
        if kind == "command_result" and self._session_id:
            action = event.get("command")
            if (isinstance(action, str) and action in ACTION_LABELS and type(event.get("accepted")) is bool
                    and action not in ("phone_stop", "phone_rotate_tokens")):
                if action == "set_interviewer_paused" and type(event.get("interviewer_paused")) is bool:
                    action = "pause_interviewer" if event["interviewer_paused"] else "resume_interviewer"
                self._record_diagnostic({"kind": "diagnostic_action", "action": action,
                                         "status": "executed" if event["accepted"] else "refused"})
        if self._audio_probe and kind == "error" and event.get("stage") == "audio_probe_capture":
            code = event.get("code")
            if code in ("ASR-AUDIO-SOURCE", "ASR-AUDIO-DEVICE-MISSING"):
                self._record_diagnostic(event)
                self._save_automatic_diagnostic(code, "audio_probe_capture")
            return
        if self._audio_probe and kind in {"audio_probe_ready", "audio_probe_levels", "audio_probe_cloud"}:
            if kind == "audio_probe_ready":
                if self._expire_worker_start(owner):
                    return
                capture_ready = self._capture_ready()
                if (self._stop_if_shutdown_requested() or not self.lifecycle.accepts(owner)
                        or self._expire_worker_start(owner)):
                    return
                if not capture_ready:
                    self.end()
                    return
                if not self.lifecycle.ready(owner):
                    return
                self._worker_start_deadline = None
            if kind == "audio_probe_cloud":
                status = event.get("status")
                if status == "failed":
                    code = event.get("code")
                    if type(code) is not str or code not in SAFE_ASR_CODES:
                        code = "AUDIO-PROBE-CLOUD"
                    event = {**event, "code": code}
                    self._record_diagnostic({**event, "stage": "audio_probe_cloud"})
                    self._save_automatic_diagnostic(code, kind)
                elif status == "complete" and not event.get("text"):
                    self._record_diagnostic({"kind": kind, "speaker": event.get("speaker"), "status": "empty",
                                             "stage": "audio_probe_cloud", "code": "AUDIO-PROBE-NO-FINAL"})
                    self._save_automatic_diagnostic("AUDIO-PROBE-NO-FINAL", kind)
                request = self._overview_asr_request
                if request is not None and request[0] == event.get("speaker") and status in {"complete", "failed"}:
                    self._overview_asr_request = None
                    passed = status == "complete" and bool(event.get("text"))
                    message = ("云试音已返回文字" if passed else
                               "云端未返回文字" if status == "complete" else "云试音未通过")
                    self._overview_checks.complete_audio(
                        request[1], request[2], self.window.settings, event.get("device_id"), passed, message,
                    )
            if self._audio_probe_panel is not None:
                self._audio_probe_panel.apply_event(event)
            return
        if kind == "ready":
            if not self._ready_waiting(owner):
                self._publish_ready(owner, event)
            return
        if kind == "devices":
            options = event.get("device_options", {})
            if options:
                self.window.update_devices(microphones=options.get("microphones"),
                                           loopbacks=options.get("loopbacks"))
        elif kind == "phone":
            # A retiring scene can still announce ports for cleanup, but only
            # the owner of the live listener supplies status and links.
            if (self._application_phone is not None or not self._session_id
                    or event.get("session_id") != self._session_id):
                return
            event, save_diagnostic = self._apply_phone_status(event)
            if self._phone_mutation is not None:
                self._event(event, save_diagnostic=save_diagnostic, publish=False)
                return  # The desktop has withdrawn links until the ordered receipt.
        elif kind == "command_result" and event.get("command") == "phone_connection":
            identity = (event.get("session_id"), event.get("request_id"))
            if (identity == self._phone_open_request and identity[0] == self._session_id
                    and type(event.get("accepted")) is bool):
                self._phone_open_request = None
                # The worker sends its refreshed phone projection before this
                # receipt. Unsolicited status updates cannot open a dialog.
                self._show_phone()
            return
        elif kind == "command_result" and event.get("command") in ("phone_stop", "phone_rotate_tokens"):
            identity = (event.get("session_id"), event.get("request_id"), event["command"])
            accepted = event.get("accepted")
            if identity != self._phone_mutation or identity[0] != self._session_id or type(accepted) is not bool:
                return
            self._phone_mutation = None
            self._record_diagnostic({"kind": "diagnostic_action", "action": identity[2],
                                     "status": "executed" if accepted else "refused"})
            if identity[2] == "phone_stop":
                status = self._phone.get("status")
                if not accepted or status not in {"disabled", "stopped"}:
                    # A refused or incomplete stop must never restore a pre-stop address.
                    self._phone = {"kind": "phone", "session_id": self._session_id,
                                   "status": "stopped" if accepted else "error"}
            if self._phone_dialog is not None:
                self._show_phone()
            if self._phone:
                self.window.apply_event(self._phone)
            if not accepted and identity[2] == "phone_rotate_tokens":
                code = event.get("error") or "PHONE-NOT-READY"
                if code not in {"PHONE-TOKEN-SAVE", "SESSION-COMMAND"}:
                    self._error(code)
        elif kind == "audio_gap":
            status = event.get("status")
            speaker = event.get("speaker")
            code = event.get("code")
            capture_id = event.get("capture_id")
            if (not self._session_id or event.get("session_id") != self._session_id
                    or speaker not in (TranscriptSpeaker.INTERVIEWER, TranscriptSpeaker.CANDIDATE)
                    or status not in ("reconnecting", "resumed", "suspended", "padded")
                    or code not in _AUDIO_GAP_CODES):
                return
            if status in {"suspended", "padded"} and (
                    status == "padded" and code != "ASR-AUDIO-GAP"
                    or not _valid_capture_id(capture_id)):
                return
            capture = self._audio_captures[speaker]
            if status == "padded":
                if capture.active and capture.capture_id == capture_id:
                    self._record_diagnostic(event)
                    if safe_capture_gap(event.get("audio_capture_gap")).get("quality_warning") is True:
                        self.window.apply_event({"kind": "candidate_capture_quality_warning", "session_id": self._session_id})
                return
            if _valid_capture_id(capture_id):
                previous_activity = self._audio_activity_view()
                started = capture.recovery_started_ms
                if status in {"reconnecting", "suspended"}:
                    settling = status == "suspended" and capture.reconnecting
                    if (not capture.active and not settling) or capture.capture_id != capture_id:
                        return
                    capture.retire()
                    capture.reconnecting = status == "reconnecting"
                    if capture.reconnecting:
                        capture.recovery_started_ms = self._diagnostic_elapsed()
                else:
                    if not capture.reconnecting or capture.active or capture.capture_id == capture_id:
                        return
                    capture.confirm(capture_id)
                    if speaker == TranscriptSpeaker.INTERVIEWER:
                        self._observe_loopback_route(event)
                capture.recovery_ms = (max(0, self._diagnostic_elapsed() - started)
                                       if started is not None and status in {"resumed", "suspended"} else None)
                if status == "resumed" and capture.recovery_ms is not None:
                    event = {**event, "recovery_ms": capture.recovery_ms}
            if status == "suspended" and speaker == TranscriptSpeaker.CANDIDATE:
                self._candidate_muted = True
                if self._candidate_mute_intent is not None:
                    self._candidate_mute_intent.value = True
            if self._session_ready_elapsed_ms is not None:
                if status in {"reconnecting", "suspended"}:
                    capture.last_gap = {
                        "elapsed_ms": self._diagnostic_elapsed() - self._session_ready_elapsed_ms,
                        "code": code,
                    }
                else:
                    capture.reconnects += 1
        elif kind == "transcript":
            # A final accepted before a mute can still be travelling to the
            # desktop. Keep that numbered record, never revive the muted UI.
            visible = self._session_id and not (self._candidate_muted and event.get("speaker") == TranscriptSpeaker.CANDIDATE)
            if visible or "archive_sequence" in event:
                self._archive_transcript(owner, event)
            if not visible:
                return
        elif kind == "answer_result":
            snapshot = event.get("snapshot") or {}
            if not self._session_id or snapshot.get("session_id", self._session_id) != self._session_id:
                return
            self._worker_phase = snapshot.get("phase") or "answer_result"
            if event.get("status") in ("failed", "truncated"):
                event = {**event, "code": safe_deepseek_failure_code(event.get("code"))}
        elif kind == "fatal":
            confirmed = read_worker_failure(getattr(owner, "worker_failure_slot", None))
            request_failure = read_answer_worker_failure(getattr(owner, "answer_failure_slot", None))
            if request_failure is not None:
                event = {**event, "code": "ANSWER-OWNER-FAILED", "retryable": False,
                         "answer_request_code": request_failure}
            elif confirmed is not None:
                event = {**event, "code": confirmed.code, "stage": confirmed.stage, "retryable": confirmed.retryable}
                if confirmed.lost_speaker is not None:
                    event["lost_audio_speaker"] = confirmed.lost_speaker
            scope = _worker_scope(event.get("recovery_scope"))
            answer_ids = event.get("recovery_answer_ids")
            proof = None
            if (scope is not None and scope == self._session_scope and scope[2] == self._session_id
                    and isinstance(answer_ids, tuple) and len(answer_ids) <= RECENT_ANSWERS_LIMIT
                    and all(type(value) is str and 0 < len(value) <= 128 for value in answer_ids)):
                proof = (*scope, answer_ids)
            self._session_scope = None
            diagnostic_status = self._session_diagnostic_status()
            previous = self._audio_activity_view()
            self._reset_audio_activity()
            self._publish_audio_activity(previous)
            self._session_id = ""
            self._session_ready_elapsed_ms = None
            self._end_diagnostic_detail()
            self._clear_phone(recovery_proof=proof)
            code = event.get("code", "WORKER-FAILED")
            probe_failure = None
            if self._audio_probe and code == "AUDIO-PROBE-CLOSE-UNCONFIRMED":
                probe_failure = safe_audio_probe_failure(event.get("speaker"), event.get("probe_primary_code"))
                if probe_failure is not None:
                    self._record_diagnostic({"kind": "audio_probe_cloud", "stage": "audio_probe_cloud",
                                             "speaker": probe_failure.speaker, "status": "failed",
                                             "code": probe_failure.code})
            if code in {"ASR-AUDIO-SOURCE", "ASR-AUDIO-ORIGINAL-UNAVAILABLE"}:
                self._remember_audio_return(event.get("lost_audio_speaker"), owner)
            retryable = event.get("retryable") is True
            fault = classify_worker_fault(code, retryable)
            # Recovery and subsequent answer deltas may replace the recent event history.
            self._last_worker_fault = {"worker_pid": owner.pid, "code": safe_label(code) or "WORKER-FAILED",
                                       "type": safe_label(event.get("type")), "retryable": retryable}
            detection = safe_label(event.get("detection")) or "worker_reported"
            self._last_worker_fault_context = {
                "recorded_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "elapsed_ms": self._diagnostic_elapsed(),
                "location": "SessionDesktopRuntime.tick" if detection != "worker_reported"
                            else "SessionDesktopRuntime._worker_event",
                "detection": detection,
                "fault_class": fault.value,
                "state": self.lifecycle.state.value,
                "last_worker_event": safe_label(self._last_worker_event),
                "worker_phase": safe_label(self._worker_phase) or "",
                "last_heartbeat_sequence": self._watchdog.last_sequence,
                "milliseconds_since_progress": round(self._watchdog.seconds_without_progress * 1000),
                "worker_exit_code": getattr(owner.process, "exitcode", None) if detection == "process_exited" else None,
                "pipe_error_type": self._worker_pipe_error,
                "worker_stage": safe_label(event.get("stage")),
                "previous_worker_reopens": self._worker_reopen_count,
                "application_frames": safe_application_frames(event.get("frames")),
            }
            if diagnostic_status is not None:
                self._last_worker_fault_context["session_status"] = diagnostic_status
            answer_request_code = None
            capture_failure = safe_capture_failure(event.get("audio_capture_failure"))
            if capture_failure or code in {
                "ASR-CONNECTION-LOST", "ASR-AUDIO-SOURCE", "ASR-AUDIO-ORIGINAL-UNAVAILABLE",
                "ASR-AUDIO-GAP", "ASR-AUDIO-QUEUE-FULL",
            }:
                speaker = event.get("audio_capture_speaker") or event.get("lost_audio_speaker")
                if speaker in ("INTERVIEWER", "CANDIDATE"):
                    self._last_worker_fault_context["audio_speaker"] = speaker
                if capture_failure:
                    self._last_worker_fault_context["audio_capture_failure"] = capture_failure
            if code == "ASR-CONNECTION-LOST" and (disconnect := safe_asr_disconnect(event.get("asr_disconnect"))):
                self._last_worker_fault_context["asr_disconnect"] = disconnect
            if code == "ASR-AUDIO-QUEUE-FULL" and isinstance(queue := event.get("audio_queue"), dict):
                self._last_worker_fault_context["audio_queue"] = safe_audio_queue(queue)
            if code == "ASR-AUDIO-GAP" and (gap := safe_capture_gap(event.get("audio_capture_gap"))):
                self._last_worker_fault_context["audio_capture_gap"] = gap
            if code == "ANSWER-OWNER-FAILED" and isinstance(event.get("answer_request_code"), str):
                answer_request_code = safe_deepseek_failure_code(event["answer_request_code"])
                self._last_worker_fault_context["answer_request_code"] = answer_request_code
            mismatch = event.get("material_mismatch")
            if (code == "START-PACK" and isinstance(mismatch, dict)
                    and isinstance(mismatch.get("project_id"), str)
                    and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", mismatch["project_id"])
                    and mismatch.get("index_name") == "semantic_index.npz"):
                self._last_worker_fault_context["material_mismatch"] = {
                    "project_id": mismatch["project_id"], "index_name": mismatch["index_name"]}
            self._worker_fault_history.append({**self._last_worker_fault, **self._last_worker_fault_context})
            self._record_diagnostic({**event, "phase": self._worker_phase})
            if self._diagnostic_logs is not None:
                target = automatic_diagnostic_path(Path(self._diagnostic_logs))
                generation = getattr(owner, "diagnostic_generation", None)
                self._worker_diagnostic = owner.pid, self._last_worker_fault["code"], target, generation
                self._save_automatic_diagnostic(self._last_worker_fault["code"], "worker_fault",
                                                target=target, cleanup_pending=True, worker_pid=owner.pid,
                                                worker_generation=generation)
            delay, _ = self._recovery_plan(code, retryable)
            self._retire_fault(owner, delay, proof)
            location = {event_key: self._last_worker_fault_context[key]
                        for event_key, key in (("audio_capture_speaker", "audio_speaker"), ("stage", "worker_stage"))
                        if self._last_worker_fault_context.get(key) is not None}
            if not retryable and answer_request_code is not None and is_answer_terminal_failure(answer_request_code):
                self._error(code, save_diagnostic=False, answer_request_code=answer_request_code, **location)
            else:
                self._error(code, save_diagnostic=False, **location)
            if self._audio_probe and self._audio_probe_panel is not None:
                details = {"primary_code": probe_failure.code} if probe_failure is not None else {}
                self._audio_probe_panel.set_error(code, terminal=True, **details)
            return
        self._event(event, save_diagnostic=save_diagnostic)
        if previous_activity is not None:
            self._publish_audio_activity(previous_activity)

    def _retire_fault(self, owner, delay: float | None, proof) -> None:
        starting = self.lifecycle.state is ProcessState.STARTING
        if starting and self._reopened and proof is None:
            # A failed replacement never became ready and cannot revoke the origin's proof.
            proof = self._recovery_proof
        self._last_state = None
        self._recovery_proof = proof
        if not self.lifecycle.recover(owner, delay=delay) or self._stop_if_shutdown_requested():
            return
        if delay is not None and self.lifecycle.state in (ProcessState.STOPPING, ProcessState.STARTING):
            self._event({"kind": "phase", "phase": "recovering", "recovery_proof": self._recovery_proof})
        else:
            self._event({"kind": "phase", "phase": "failed", "recovery_proof": proof,
                         **({"detail": "本场启动失败"} if starting else {})})

    def _clear_phone(self, *, recovery_proof=None) -> None:
        if self._application_phone is not None:
            # Re-entering _spawn must preserve a pending recovery through
            # startup. Explicit stop withdraws _recovery_proof before this call.
            proof = recovery_proof or getattr(self, "_recovery_proof", None)
            if proof and proof[3]:
                self._application_phone.set_scene("", recovering_session_id=proof[2])
            else:
                self._application_phone.set_scene("")
            for call in self._application_phone_calls.values():
                self._complete_application_phone_call(call, None)
            self._application_phone_calls.clear()
            if self._phone_dialog is not None:
                if self.lifecycle.exit_requested:
                    self._phone_dialog.reject()
                else:
                    self._show_phone()
            return
        self._phone = {}
        if self._overview_checks is not None:
            self._overview_checks.set_phone()
        self._phone_open_request = None
        self._phone_mutation = None
        if self._phone_dialog is not None:
            self._phone_dialog.reject()

    def _application_phone_preferences(self):
        settings = self.window.settings
        # A saved authority always has a project selection, including the
        # legacy placeholder. The portable first-use draft has none, even
        # when its editable startup choice says "auto".
        if not settings.active_project_id or getattr(self.window, "settings_repair_hash", ""):
            return replace(settings, phone_start_mode="disabled", mobile_web_enabled=False)
        return settings

    def start_application_phone(self, *, factory=None) -> None:
        if self._application_phone is None and not self._shutdown_requested():
            if factory is None:
                from .session_phone_application import ApplicationPhone

                factory = ApplicationPhone
            settings = self._application_phone_preferences()
            self._application_phone = factory(self.paths, settings)
            self._application_phone_settings = settings.effective_phone_start_mode

    def start_qwen_warmup(self) -> None:
        if not self._shutdown_requested():
            self._qwen_warmup.sync(self.window.settings)
            if self._standby is None and hasattr(self.window, "set_start_preparation"):
                self._standby = SessionStandby(self._prepare_worker, self.window.set_start_preparation)
                self.window.start_preparation_retry_requested.connect(self._retry_standby)
                self._poll_standby()

    def _refresh_qwen_warmup(self) -> None:
        if not self._shutdown_requested():
            if self._standby is not None:
                self._standby.invalidate()
            self._qwen_warmup.sync(self.window.settings, refresh=True)

    def stop_qwen_warmup(self) -> None:
        if self._standby is not None and not self._standby.close():
            self.local_data_cleanup = "unconfirmed"
        if not self._qwen_warmup.close(timeout=2.0):
            self.local_data_cleanup = "unconfirmed"

    def stop_application_phone(self) -> None:
        if self._application_phone is not None:
            self._application_phone.request_close()

    def _phone_link_identity(self) -> str:
        return "application" if self._application_phone is not None else self._session_id

    def _apply_phone_status(self, event: dict) -> tuple[dict, bool]:
        status = event.get("status")
        expected = _PHONE_WLAN_FAILURES.get(status) if isinstance(status, str) else None
        save_diagnostic = True
        if expected is not None and expected == event.get("error"):
            event = {**event, "code": expected}
            save_diagnostic = any(self._phone.get(key) != event.get(key) for key in (
                "code", "address", "viewer_ready", "controller_ready",
            ))
        elif "code" in event:
            event = {key: value for key, value in event.items() if key != "code"}
        self._phone = event
        if self._overview_checks is not None:
            self._overview_checks.set_phone(status, event.get("viewer_ready") is True,
                                            event.get("controller_ready") is True)
        if not event.get("endpoints") or event.get("reason") == "tokens_rotated":
            self._phone_browser_activity = (self._phone_link_identity(), {})
        if self._phone_dialog is not None:
            self._show_phone()
        return event, save_diagnostic

    @staticmethod
    def _complete_application_phone_call(call, result) -> None:
        try:
            call.response.set_result(result)
        except InvalidStateError:
            pass  # The original HTTP waiter may already have closed.

    def _poll_application_phone(self) -> None:
        owner = self._application_phone
        if owner is None or self.lifecycle.exit_requested:
            return
        settings = self._application_phone_preferences()
        mode = settings.effective_phone_start_mode
        if mode != self._application_phone_settings:
            self._application_phone_settings = mode
            owner.configure(settings)
        status = owner.status
        if status is not self._application_phone_status:
            self._application_phone_status = status
            event, save_diagnostic = self._apply_phone_status(status)
            self._event(event, save_diagnostic=save_diagnostic)
        self._update_phone_browser_activity(owner.activity)
        if owner.failure and owner.failure != self._application_phone_failure:
            self._application_phone_failure = owner.failure
            self._error(owner.failure)
        for request_id, call in tuple(self._application_phone_calls.items()):
            if call.response.done():
                self._application_phone_calls.pop(request_id, None)
        for _ in range(8 - len(self._application_phone_calls)):
            call = owner.next_request()
            if call is None:
                break
            if call.response.done():
                continue
            if (not call.session_id or call.session_id != self._session_id
                    or not self._send({"kind": "application_phone_request", "operation": call.operation,
                                       "request_id": call.request_id, "session_id": call.session_id,
                                       "payload": call.payload})):
                self._complete_application_phone_call(call, None)
            else:
                self._application_phone_calls[call.request_id] = call

    def _request_phone_refresh(self) -> tuple[str, str] | None:
        if self._application_phone is not None:
            self._application_phone.command("phone_connection")
            return None
        if not self._session_id or self._shutdown_requested():
            return None
        session_id, request_id = self._session_id, uuid4().hex
        if self._send({"kind": "command", "command": "phone_connection",
                       "session_id": session_id, "request_id": request_id}):
            return session_id, request_id
        return None

    def _start_phone_rotation_cooldown(self) -> None:
        self._phone_rotation_until = monotonic() + 5
        if self._phone_dialog is not None:
            self._update_phone_rotation(self._phone_dialog)

    def _update_phone_rotation(self, dialog) -> None:
        remaining = max(0, math.ceil(self._phone_rotation_until - monotonic()))
        status = self._phone.get("status")
        button = dialog.rotate_tokens
        text = f"更换令牌（{remaining} 秒）" if remaining else "更换令牌"
        if button.text() != text:
            button.setText(text)
        button.setEnabled(not remaining and self._phone_mutation is None
                          and bool(dialog.link_session_id and self._phone.get("endpoints"))
                          and status in {"listening", "reachability_failed"})
        if remaining and not dialog.rotation_timer.isActive():
            dialog.rotation_timer.start(1000)
        elif not remaining:
            dialog.rotation_timer.stop()

    def _show_phone(self, *, raise_existing=False) -> None:
        from io import BytesIO

        import segno
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtGui import QGuiApplication, QPixmap
        from PySide6.QtWidgets import (
            QGridLayout,
            QGroupBox,
            QLabel,
            QLineEdit,
            QPushButton,
            QSizePolicy,
            QVBoxLayout,
        )

        from ..ui.dialog_geometry import (
            ActionRows,
            ReadableColumn,
            WorkAreaDialog,
            scroll_dialog_body,
        )

        rotated_help = "A/B 令牌已更换，旧链接已失效。请使用当前链接或新二维码。"

        def make_code(url):
            png = BytesIO()
            qr = segno.make_qr(url)
            scale = max(1, 144 // qr.symbol_size(scale=1)[0])
            qr.save(png, kind="png", scale=scale)
            pixmap = QPixmap()
            pixmap.loadFromData(png.getvalue(), "PNG")
            return pixmap

        dialog = self._phone_dialog
        if dialog is None:
            class LinkCaption(QLabel):
                """Reserve room for recurring captions at the current font and width."""

                def __init__(self, sample):
                    super().__init__()
                    self._sample = sample
                    self.setWordWrap(True)

                def heightForWidth(self, width):  # noqa: N802 - Qt API
                    reserved = self.fontMetrics().boundingRect(
                        0, 0, width, 0, Qt.TextFlag.TextWordWrap, self._sample,
                    ).height()
                    return max(reserved, super().heightForWidth(width))

            class PhoneDialog(WorkAreaDialog):
                compact = False

                def resizeEvent(self, event):  # noqa: N802 - Qt lifecycle hook
                    super().resizeEvent(event)
                    compact = event.size().width() < 520 or (
                        self._work_area is not None and self._work_area.height() < 460)
                    if compact == self.compact:
                        return
                    self.compact = compact
                    edge = 3 if compact else 9
                    for layout in (self.layout(), self.fitted_scroll.widget().layout()):
                        layout.setContentsMargins(edge, edge, edge, edge)
                        layout.setSpacing(3 if compact else 6)
                    # Keep a stable two-row footer even during the token countdown.
                    self.start_phone.setText("开启服务" if compact else "开启手机服务")
                    self.stop_phone.setText("关闭服务" if compact else "关闭手机服务")
                    self.refresh_phone.setText("刷新" if compact else "刷新连接")
                    for _, copy, scan, _ in self.rows.values():
                        card = copy.parentWidget()
                        title = card.accessibleName()
                        card.setTitle(title.removeprefix("手机 ").replace(" · ", " ") if compact else title)
                        card.layout().setContentsMargins(edge, edge, edge, edge)
                        card.layout().setSpacing(3 if compact else 6)
                        copy.setText("复制" if compact else "复制链接")
                        for button in (copy, scan):
                            button.setStyleSheet("padding: 3px;" if compact else "")
                        self.update_scan_caption(scan)

                def reveal_code(self):
                    for _, _, _, image in self.rows.values():
                        if image.isVisible() and not image.pixmap().isNull():
                            self.fitted_scroll.ensureWidgetVisible(image, 0, 0)
                            break

                def update_scan_caption(self, scan):
                    action = "收起" if scan.isChecked() else "显示"
                    scan.setText(action if self.compact else action + "二维码")

            dialog = PhoneDialog(self.window)
            self._phone_dialog = dialog
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.setWindowTitle("手机连接")
            dialog.preferred_size = (760, 440)
            layout = QVBoxLayout(dialog)
            body_layout = ReadableColumn(scroll_dialog_body(layout, fit_dialog=dialog))
            dialog.status = LinkCaption(rotated_help)
            body_layout.addWidget(dialog.status)
            dialog.service = LinkCaption("手机服务正在监听 · 当前网络地址 255.255.255.255")
            body_layout.addWidget(dialog.service)
            dialog.rows = {}
            dialog.browser_activity = {}
            dialog.rotation_waiting = False

            def links_current():
                return (self._phone_dialog is dialog and dialog.link_session_id == self._phone_link_identity()
                        and self._phone_mutation is None)

            phones = QGridLayout()
            body_layout.addLayout(phones)
            for column, (key, role, title) in enumerate((
                    ("viewer_url", "a", "手机 A · 阅读"), ("controller_url", "b", "手机 B · 控制"))):
                card = QGroupBox(title)
                card.setAccessibleName(title)
                card_layout = QVBoxLayout(card)
                phones.addWidget(card, 0, column)
                phones.setColumnStretch(column, 1)
                row = ActionRows(fill_width=True)
                activity = LinkCaption("最近未通信 · 最后 00:00:00")
                dialog.browser_activity[role] = activity
                address = QLineEdit()
                address.setReadOnly(True)
                address.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                address.setAccessibleName(title + "地址")
                copy = QPushButton("复制链接")
                copy.setAccessibleName("复制" + title + "链接")
                copy.setToolTip(copy.accessibleName())
                scan = QPushButton("显示二维码")
                scan.setCheckable(True)
                scan.setChecked(True)
                scan.setText("收起二维码")
                scan.setAccessibleName(title + "二维码")
                scan.setToolTip(scan.accessibleName())
                for control in (copy, scan):
                    row.addWidget(control)
                card_layout.addLayout(row)
                image = QLabel()
                image.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                image.setFixedHeight(144)
                image.hide()
                card_layout.addWidget(image)
                card_layout.addWidget(activity)
                card_layout.addWidget(address)
                dialog.rows[key] = (address, copy, scan, image)

                def copy_address(*, key=key, address=address, title=title):
                    link = self._phone.get(key)
                    if not links_current() or not link or link != address.text():
                        return
                    clipboard = QGuiApplication.clipboard()
                    clipboard.setText(link)
                    if clipboard.text() == link:
                        dialog.status.setText(f"已复制{title}链接")
                    else:
                        address.selectAll()
                        address.setFocus()
                        dialog.status.setText("复制失败。链接已选中，可按 Ctrl+C 重试。")
                def toggle_code(checked, *, key=key, address=address, scan=scan, image=image):
                    dialog.update_scan_caption(scan)
                    url = address.text()
                    show = checked and url and links_current() and self._phone.get(key) == url
                    if show:
                        image.setPixmap(make_code(url))
                    else:
                        image.clear()
                    image.setVisible(bool(show))
                    QTimer.singleShot(0, dialog, dialog.fit_content_height)
                    if show:
                        QTimer.singleShot(0, dialog, dialog.reveal_code)

                copy.clicked.connect(copy_address)
                scan.toggled.connect(toggle_code)

            actions = ActionRows(fill_width=True, balance=True)
            layout.addLayout(actions)
            dialog.start_phone = QPushButton("开启手机服务")
            dialog.stop_phone = QPushButton("关闭手机服务")
            dialog.refresh_phone = QPushButton("刷新连接")
            dialog.rotate_tokens = QPushButton("更换令牌（5 秒）")
            dialog.rotate_tokens.setMinimumWidth(dialog.rotate_tokens.sizeHint().width())
            dialog.rotate_tokens.setToolTip("更换后，旧链接和二维码失效。再次更换需等待 5 秒。")
            dialog.rotation_timer = QTimer(dialog)
            dialog.rotation_timer.setSingleShot(True)
            dialog.rotation_timer.timeout.connect(lambda: self._update_phone_rotation(dialog))
            # Withdraw credentials immediately. Avoid flashing a short-lived
            # intermediate caption while the same listener probes its new pair.
            dialog.rotation_notice = QTimer(dialog)
            dialog.rotation_notice.setSingleShot(True)
            dialog.rotation_notice.timeout.connect(
                lambda: dialog.status.setText("正在更换 A/B 令牌，请稍候。")
                if dialog.rotation_waiting else None)
            for button in (dialog.start_phone, dialog.stop_phone, dialog.refresh_phone, dialog.rotate_tokens):
                button.setAutoDefault(False)
                actions.addWidget(button)
            dialog.start_phone.clicked.connect(lambda: self.command({"command": "phone_start"}))
            dialog.stop_phone.clicked.connect(lambda: self.command({"command": "phone_stop"}))
            dialog.refresh_phone.clicked.connect(
                lambda: self._request_phone_refresh() if self._phone_dialog is dialog else None)

            def rotate_if_current():
                if dialog.link_session_id and links_current():
                    self.command({"command": "phone_rotate_tokens"})

            dialog.rotate_tokens.clicked.connect(rotate_if_current)
            def dismiss():
                if self._phone_dialog is dialog:
                    self._phone_dialog = None

            dialog.finished.connect(dismiss)

        link_session_id = self._phone_link_identity()
        status = self._phone.get("status")
        mutation = self._phone_mutation
        reason = self._phone.get("reason")
        # A persisted pair is still pending until its new links pass probes.
        rotating = (status == "rotating" or (status == "starting" and reason == "tokens_rotated")
                    or (mutation is not None and mutation[2] == "phone_rotate_tokens"))
        if (rotating and dialog.rotation_waiting and dialog.isVisible() and not raise_existing
                and dialog.link_session_id == link_session_id):
            return
        if not self.window.admit_sensitive_popup(dialog):
            dialog.reject()
            return
        labels = {
            "disabled": "设置已停用手机服务", "stopped": "手机服务已关闭", "starting": "手机服务正在启动",
            "stopping": "手机服务正在关闭", "listening": "手机服务正在监听",
            "address_unavailable": "暂未取得本机网络地址",
            "reachability_failed": "本机未能验证手机页面", "error": "手机服务出现错误",
        }
        status_label = labels.get(status, "等待手机服务状态" if link_session_id else "")
        if status == "listening" and all(self._phone.get(k) is True for k in ("viewer_ready", "controller_ready")):
            status_label = "手机服务已就绪"
        code = self._phone.get("error" if status == "error" else "code")
        if code == "PHONE-WLAN-REACHABILITY":
            unavailable = [name for name, key in (("手机 A", "viewer_ready"), ("手机 B", "controller_ready"))
                           if self._phone.get(key) is not True]
            status_label = "、".join(unavailable) + " 页面未通过本机验证" if unavailable else status_label
        if code:
            status_label += f"（{code}）"
        if rotating:
            status_label = "正在更换 A/B 令牌"
        elif mutation is not None:
            status_label = "正在关闭手机服务"
        address_ip = self._phone.get("address") if link_session_id and mutation is None and not rotating else ""
        service_text = f"{status_label} · 当前网络地址 {address_ip}" if address_ip else status_label
        can_manage = bool(link_session_id and mutation is None and not rotating)
        addresses = {
            key: (self._phone.get(key) or "") if (can_manage and status in {"listening", "reachability_failed"}
                                                 and self._phone.get(ready) is True) else ""
            for key, ready in (("viewer_url", "viewer_ready"), ("controller_url", "controller_ready"))
        }
        if not link_session_id:
            status_text = "本场尚未就绪。开始本场后可连接手机 A 和手机 B。"
        elif rotating:
            status_text = "连接链接已撤回，等待新令牌就绪。"
        elif mutation is not None:
            status_text = "连接链接已撤回，等待手机服务返回结果。"
        elif reason == "tokens_rotated":
            status_text = (rotated_help if any(addresses.values())
                           else "A/B 令牌已更换，旧链接已失效。等待新链接可用后重新连接。")
        elif reason == "address_changed":
            status_text = ("局域网地址已更新，A/B 令牌保持原样。"
                           + ("旧地址未通过本机复核，请使用当前链接或新二维码。" if any(addresses.values())
                              else "暂无可用链接，可点击「刷新连接」复查。"))
        elif not any(addresses.values()):
            messages = {
                "disabled": ("可在设置中开启手机服务。" if self._application_phone is not None
                             else "可在设置中开启手机服务，下次开始本场时生效。"),
                "stopped": "点击「开启手机服务」生成 A/B 链接。",
                "starting": "正在检查本机地址和手机页面，请稍候。",
                "stopping": "正在关闭手机服务。",
                "address_unavailable": "暂无可用链接。请确认电脑已通过 Wi-Fi 或网线接入局域网，再刷新连接。",
                "reachability_failed": "已找到电脑地址，但本机打不开手机页面。可点击「刷新连接」复查。",
                "error": "手机服务未确认关闭。可点击「关闭手机服务」重试。" if code == "PHONE-STOP"
                else "手机服务未能启动。可点击「开启手机服务」重试。",
            }
            status_text = messages.get(status, "等待本场手机服务返回连接信息。")
        elif self._application_phone is not None and not self._session_id:
            status_text = "手机页面可先打开。开始本场后，手机 B 的操作会启用。"
        elif self._application_phone is not None or any(
                dialog.rows[key][0].text() != value for key, value in addresses.items()):
            status_text = "请让手机和电脑接入同一个局域网，再打开链接或扫描二维码。"
        else:
            status_text = dialog.status.text()

        if (rotating and dialog.isVisible() and dialog.link_session_id == link_session_id
                and dialog.service.text().startswith(("手机服务正在监听", "手机服务已就绪"))):
            # The listener is still bound. Its current address and the stable
            # instructions need not be repainted as token contents change.
            service_text = dialog.service.text()
            status_text = dialog.status.text()
            if not dialog.rotation_waiting:
                dialog.rotation_notice.start(350)
        else:
            dialog.rotation_notice.stop()

        # Complete both encodes before exposing either new URL or image.
        codes = {
            key: make_code(value)
            for key, value in addresses.items()
            if value and dialog.rows[key][2].isChecked()
            and (dialog.rows[key][0].text() != value or dialog.rows[key][3].pixmap().isNull())
        }
        dialog.setUpdatesEnabled(False)
        try:
            dialog.link_session_id = link_session_id
            dialog.rotation_waiting = rotating
            self._show_phone_browser_activity(dialog)
            if dialog.status.text() != status_text:
                dialog.status.setText(status_text)
            if dialog.service.text() != service_text:
                dialog.service.setText(service_text)
            dialog.service.setVisible(bool(status_label))
            dialog.refresh_phone.setEnabled(can_manage)
            dialog.start_phone.setEnabled(can_manage and status in {"stopped", "error"})
            dialog.stop_phone.setEnabled(can_manage and status in {
                "listening", "starting", "address_unavailable", "reachability_failed", "error"})
            dialog.stop_phone.setVisible(self._application_phone is None or self._phone.get("mode") == "manual")
            for key, (address, copy, scan, image) in dialog.rows.items():
                value = addresses[key]
                if address.text() != value:
                    address.setText(value)
                    address.setCursorPosition(0)
                show_code = bool(value) and scan.isChecked()
                if key in codes:
                    image.setPixmap(codes[key])
                elif not show_code and not image.pixmap().isNull():
                    image.clear()
                image.setVisible(show_code or (rotating and not image.isHidden()))
                address.setVisible(bool(value) or (rotating and not address.isHidden()))
                copy.setEnabled(bool(value))
                scan.setEnabled(bool(value))
            dialog.rotate_tokens.setVisible(bool(link_session_id and (rotating or self._phone.get("endpoints"))))
            self._update_phone_rotation(dialog)
        finally:
            dialog.setUpdatesEnabled(True)
        if not dialog.isVisible():
            dialog.open()
        elif raise_existing:
            dialog.raise_()
        if codes:
            QTimer.singleShot(0, dialog, dialog.reveal_code)

    def _preflight_stopping(self) -> bool:
        return self._preflight_stop_deadline is not None or self._shutdown_requested()

    def _poll_preflight_stop(self, now: float) -> None:
        if self.preflight_cleanup == "unconfirmed":
            return
        owners = (self._local_preflight_thread, self._balance_thread, self._audio_return_thread)
        audio_active = native_audio_operation_active()
        if not audio_active and not any(owner is not None for owner in owners) and self.preflight_cleanup != "pending":
            return
        if audio_active or any(owner is not None and owner.is_alive() for owner in owners):
            self.preflight_cleanup = "pending" if now < self._preflight_stop_deadline else "unconfirmed"
        else:
            self.preflight_cleanup = "unconfirmed" if self._balance_cleanup_failed else "confirmed"

    def _refresh_audio_inventory(self) -> None:
        import asyncio

        from .session_preflight import AudioInventory, inspect_audio_inventory

        if (self.lifecycle.state is not ProcessState.IDLE or self._preflight_stopping()
                or self._preflight_request is not None or not hasattr(self.window, "update_audio_inventory")):
            return
        request = self._preflight_request = uuid4().hex
        self._run_local_preflight(
            request,
            lambda: {"audio_inventory": asyncio.run(inspect_audio_inventory(self._preflight_stopping))},
            {"audio_inventory": AudioInventory()},
        )

    def _run_local_preflight(self, request: str, check, failure: dict) -> None:
        def run():
            if self._preflight_stopping():
                return
            try:
                results = check()
            except Exception:
                results = failure
            self._preflight_results.put((request, results))

        try:
            thread = threading.Thread(target=run, daemon=True, name="session-preflight")
            thread.start()
            self._local_preflight_thread = thread
        except (OSError, RuntimeError):
            self._show_preflight_result(request, failure)

    def _run_preflight(self, dialog, rows: tuple[str, ...]) -> None:
        from .session_preflight import (
            LOCAL_ROWS,
            PHONE_ROWS,
            PREFLIGHT_ROWS,
            PhonePreflight,
            check_saved_scene,
        )

        if self.lifecycle.state is not ProcessState.IDLE or self._preflight_stopping():
            return
        if self._preflight_request is not None:
            if dialog.preflight_request != self._preflight_request:
                # Only an explicit initial check may wait for this slot. A guided
                # mount also has an empty request, even after skipping the guide.
                if rows == PREFLIGHT_ROWS and not dialog.preflight_request:
                    dialog.auto_preflight_waiting_for = self._preflight_request
                for row in rows:
                    dialog.preflight_rows[row][0].setText("上一次检查仍在收尾，请稍后复查。")
            return
        if rows == PREFLIGHT_ROWS:
            dialog.auto_answer_check()
            dialog.preflight_phone_after_local = True
            rows = LOCAL_ROWS
        request = uuid4().hex
        self._preflight_request = dialog.preflight_request = request
        dialog.preflight_project_id = self.window.settings.active_project_id
        for row in rows:
            dialog.preflight_rows[row][0].setText("正在本机检查…")
        for _, button in dialog.preflight_rows.values():
            button.setEnabled(False)

        if all(row in PHONE_ROWS for row in rows):
            try:
                if self._phone_preflight is None:
                    self._phone_preflight = PhonePreflight(self._preflight_results)
                self._phone_preflight.submit(request, rows)
            except (OSError, RuntimeError, queue.Full):
                self._show_preflight_result(request, {row: "无法启动检查。请重试。" for row in rows})
            return
        self._run_local_preflight(
            request,
            partial(check_saved_scene, self.settings_store, self.paths, rows,
                    stop_requested=self._preflight_stopping, expected_project=dialog.preflight_project_id),
            {row: "本机检查失败。请重试。" for row in rows},
        )

    def _show_preflight_result(self, request, results) -> None:
        from .session_preflight import (
            PHONE_PREFLIGHT_READY,
            PHONE_ROUTE_NOT_CHECKED,
            PHONE_ROWS,
            PREFLIGHT_ROWS,
            PROJECT_PREFLIGHT_READY,
            AudioPreflightResult,
            PhoneRouteResult,
        )

        if request is None or self._preflight_request != request:
            return
        self._preflight_request = None
        if "audio_inventory" in results:
            if self.lifecycle.state is not ProcessState.IDLE or self._preflight_stopping():
                return
            self.window.update_audio_inventory(results["audio_inventory"])
        audio = results.get("audio")
        if isinstance(audio, AudioPreflightResult):
            self._save_automatic_diagnostic("PREFLIGHT-AUDIO-ENUMERATION", "audio_preflight",
                                            audio_roles=audio.failed_roles, preflight_request=request)
        dialog = self._cloud_page or self._cloud_dialog
        if dialog is None or self.lifecycle.exit_requested:
            return
        if "audio_inventory" in results or dialog.preflight_request != request:
            # Consume the current window's wait before dispatch. Inventory updates
            # can re-enter Qt; never carry permission over to a different slot.
            if getattr(dialog, "auto_preflight_waiting_for", None) != request:
                return
            dialog.auto_preflight_waiting_for = None
            if self._preflight_request is None and not dialog.preflight_request:
                self._start_cloud_preflight(dialog, PREFLIGHT_ROWS)
            return
        for row, message in results.items():
            if self._overview_checks is not None and row == "project":
                project = dialog.preflight_project_id
                if project == self.window.settings.active_project_id:
                    passed = message == PROJECT_PREFLIGHT_READY
                    self._overview_checks.record(row, (project,), passed, "资料已核验" if passed else str(message))
            if isinstance(message, AudioPreflightResult):
                message = message.message
            elif isinstance(message, PhoneRouteResult):
                if message.close_pending is False:
                    # A/B share one temporary server. Retire its warnings in
                    # both rows while preserving independent page results.
                    for warned in dialog.phone_close_warnings - {row}:
                        dialog.preflight_rows[warned][0].setText(PHONE_ROUTE_NOT_CHECKED)
                        if self._overview_checks is not None:
                            self._overview_checks.invalidate(warned)
                    dialog.phone_close_warnings.clear()
                elif message.close_pending is True:
                    dialog.phone_close_warnings.add(row)
                message = message.message
            if self._overview_checks is not None and row in {"phone_a", "phone_b"}:
                passed = message == PHONE_PREFLIGHT_READY
                self._overview_checks.record(row, (), passed, "本机页面可访问" if passed else str(message))
            dialog.preflight_rows[row][0].setText(message)
        for _, button in dialog.preflight_rows.values():
            button.setEnabled(True)
        if getattr(dialog, "preflight_phone_after_local", False):
            dialog.preflight_phone_after_local = False
            self._start_cloud_preflight(dialog, PHONE_ROWS)

    def _start_cloud_check(self, dialog, check, status, pending, *, on_result=None, balance_only=False) -> None:
        from ..ui.theme import refresh_widget_property

        refresh_widget_property(status, "state", "")
        active_balance = balance_only and self.lifecycle.state is ProcessState.RUNNING and self._session_id
        if (self.lifecycle.state is not ProcessState.IDLE and not active_balance) or self._preflight_stopping():
            status.setText("请在待开始时运行会前自测。")
            return
        if self._balance_cleanup_failed:
            self._show_unconfirmed_balance_cleanup(dialog)
            status.setText("上一次云服务检查尚未确认清理，请完全退出后重新打开。")
            return
        grant = None if balance_only else self.settings_store.load_consent()
        if grant is not None and not grant.accepted:
            status.setText("请在「使用授权」确认用途后自测。")
            return
        if self._balance_request is not None:
            status.setText("已有云服务检查正在进行。")
            return
        request = dialog.balance_request = self._balance_request = uuid4().hex
        dialog.cloud_check_result = on_result
        dialog.cloud_check_grant = grant
        status.setText(pending)

        def cleanup_failed():
            self._balance_cleanup_failed = True

        def run_query():
            async def owned_check():
                self._balance_task = (asyncio.get_running_loop(), asyncio.current_task())
                def stopped():
                    # Reconfirming after revocation does not revive a queued probe.
                    return (self._preflight_stopping()
                            or grant is not None and self.settings_store.load_consent() != grant)

                if stopped():
                    return "云服务检查已撤销。"
                from ..answer.request_usage import probe_totals
                owner = probe_totals.set(self._probe_totals)
                try:
                    return await check(stop_requested=stopped, on_cleanup_failure=cleanup_failed)
                finally:
                    probe_totals.reset(owner)

            try:
                result = asyncio.run(owned_check())
            except (Exception, asyncio.CancelledError):
                result = "云服务检查未完成，请重试。"
            finally:
                self._balance_task = None
            self._balance_results.put((request, result))

        try:
            thread = threading.Thread(target=run_query, daemon=True, name="cloud-settings-check")
            thread.start()
            self._balance_thread = thread
        except (OSError, RuntimeError):
            self._show_balance_result(request, "无法启动云服务检查，请重试。")

    def _show_cloud_credentials(self, settings_dialog=None, *, query_now=False) -> None:
        """Build the cloud page without exposing a blank or stale shell."""
        from contextlib import ExitStack
        from .session_preflight import PREFLIGHT_ROWS

        if settings_dialog is not None:
            if getattr(settings_dialog, "_cloud_mounting", False):
                return
            settings_dialog._cloud_mounting = True
        try:
            with ExitStack() as rollback:
                check = self._build_cloud_credentials(settings_dialog, query_now=query_now, rollback=rollback)
                rollback.pop_all()
        except Exception as error:
            owner = "_cloud_page" if settings_dialog is not None else "_cloud_dialog"
            active_dialog = getattr(self, owner, None)
            if active_dialog is settings_dialog or (settings_dialog is None and active_dialog is not None):
                setattr(self, owner, None)
            dialog = settings_dialog
            if dialog is not None:
                panel = getattr(dialog, "cloud_panel", None)
                if panel is not None:
                    layout = panel.layout()

                    def clear_layout(current):
                        while current is not None and current.count():
                            item = current.takeAt(0)
                            child = item.layout()
                            widget = item.widget()
                            if child is not None:
                                clear_layout(child)
                                child.deleteLater()
                            elif widget is not None:
                                widget.deleteLater()

                    clear_layout(layout)
                    panel.hide()
                placeholder = getattr(dialog, "cloud_placeholder", None)
                if placeholder is not None:
                    placeholder.setText("云服务与模型页面加载失败，请切换其他分类后重试。")
                    placeholder.show()
                dialog.cloud_page_mounted = False
            else:
                if active_dialog is not None:
                    active_dialog.reject()
                    active_dialog.deleteLater()
            logging.getLogger(__name__).error("cloud settings page build failed: %s", type(error).__name__)
            self._record_local_error("UI-RENDER-002")
            return
        finally:
            if settings_dialog is not None:
                settings_dialog._cloud_mounting = False
        if check is not None:
            self._start_cloud_preflight(check, PREFLIGHT_ROWS)

    def _start_cloud_preflight(self, dialog, rows):
        # An unavailable check must not tear down a complete form or its unsaved edits.
        previous = getattr(self, "_preflight_request", None)
        try:
            self._run_preflight(dialog, rows)
        except Exception as error:
            logging.getLogger(__name__).error("cloud preflight failed: %s", type(error).__name__)
            if dialog is self._cloud_page or dialog is self._cloud_dialog:
                request = dialog.preflight_request
                if not previous and request and request == self._preflight_request:
                    self._preflight_request = None
                    dialog.preflight_request = ""
                    dialog.preflight_phone_after_local = False
                for key, (label, button) in dialog.preflight_rows.items():
                    if key in rows:
                        label.setText("检查未能完成，请稍后复查。")
                    if not getattr(self, "_preflight_request", None):
                        button.setEnabled(True)
            self._record_local_error("UI-RENDER-002")

    def _build_cloud_credentials(self, settings_dialog=None, *, query_now=False, rollback):
        from PySide6.QtCore import Qt, QUrl
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import (
            QFormLayout,
            QGridLayout,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QPushButton,
            QScrollArea,
            QSizePolicy,
            QVBoxLayout,
            QWidget,
        )

        from ..answer.compatible_service import probe_compatible_answer
        from ..answer.service_presets import DEEPSEEK_FLASH_PRESET
        from ..asr.cloud_key_store import CloudAsrKeyStore, CloudCredentialError
        from ..security import DeepSeekKeyStore, DeepSeekKeyStoreError
        from ..ui.account_balances import AccountBalances
        from ..ui.answer_service_settings import add_answer_service_settings
        from ..ui.dialog_geometry import ActionRows, WorkAreaDialog, scroll_dialog_body
        from ..ui.saved_model_checks import SavedModelChecks, check_saved_models
        from ..ui.settings_controls import ServiceKeyEdit, settings_note
        from ..ui.settings_drafts import answer_service_saved_message
        from ..ui.theme import refresh_widget_property
        from .provider_balance import cloud_asr_balance, probe_deepseek_model
        from .session_preflight import LOCAL_ROWS, PHONE_ROUTE_NOT_CHECKED

        in_session = self.lifecycle.state is ProcessState.RUNNING and bool(self._session_id)
        if (self.lifecycle.state is not ProcessState.IDLE and not in_session) or self._preflight_stopping():
            return
        if settings_dialog is not None and in_session:
            return
        owner = "_cloud_page" if settings_dialog is not None else "_cloud_dialog"
        existing = getattr(self, owner)
        if existing is not None:
            if settings_dialog is not None:
                return
            if (existing.session_usage is not None) != in_session:
                existing.reject()
            else:
                if self.window.reveal_sensitive_popup(existing) and query_now:
                    existing.query_deepseek_balance()
                return
        if settings_dialog is None and not in_session and self._cloud_page is not None:
            page = self._cloud_page
            if self.window.reveal_sensitive_popup(page):
                page.navigation.setCurrentRow(page.cloud_index)
            return
        if settings_dialog is not None and self._cloud_dialog is not None:
            self._cloud_dialog.reject()
        new_popup = settings_dialog is None
        if settings_dialog is None:
            dialog = WorkAreaDialog(self.window)
            dialog.preferred_size = (560, 320) if in_session else (630, 590)
            # The dialog is deliberately kept update-silent while the full
            # cloud form is assembled.  Capture admission materializes the
            # native handle, so doing it here would expose an empty shell.
            dialog.setUpdatesEnabled(False)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.setWindowTitle("本场用量" if in_session else "会前检查与云服务")
            surface = dialog
        else:
            dialog = settings_dialog
            surface = dialog.cloud_panel
        if new_popup:
            setattr(self, owner, dialog)
        dialog.session_usage = None
        dialog.balance_request = ""
        dialog.cloud_check_result = None
        dialog.overview_legacy_probe = None
        dialog.preflight_request = ""
        dialog.auto_preflight_waiting_for = None
        dialog.preflight_rows = {}
        dialog.phone_close_warnings = set()
        layout = surface.layout()
        if layout is None:
            layout = QVBoxLayout(surface)
        else:
            while layout.count():
                item = layout.takeAt(0)
                child = item.layout()
                widget = item.widget()
                if child is not None:
                    child.deleteLater()
                elif widget is not None:
                    widget.deleteLater()
        if settings_dialog is not None:
            layout.setContentsMargins(0, 0, 0, 0)
        route_header = QFormLayout()
        route_header.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        route_header.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(route_header)
        if settings_dialog is None:
            panel = scroll_dialog_body(layout, fit_dialog=dialog)
            scroll = dialog.fitted_scroll
        else:
            scroll = dialog.pages.widget(dialog.cloud_index).findChild(QScrollArea)
            # Populate the form before attaching it to the themed window so
            # each row does not trigger style and size changes up the stack.
            panel = QWidget()
            # A failed detached build may still be referenced by the dialog's fields.
            rollback.callback(panel.deleteLater)
            rollback.callback(panel.hide)
        body = QVBoxLayout(panel)
        body.setSpacing(10)
        if settings_dialog is not None:
            body.setContentsMargins(0, 0, 0, 0)

        def add_note(text):
            body.addWidget(settings_note(text))

        answer_store = DeepSeekKeyStore(self.paths)

        def editable():
            return self.lifecycle.state is ProcessState.IDLE and not self._preflight_stopping()

        balances = dialog.account_balances = AccountBalances(
            self.paths, lambda: self.window.settings, lambda: not self._preflight_stopping(),
        )
        dialog.query_deepseek_balance = lambda: balances.request(self._start_cloud_check, dialog, direct=True)
        balances.query.clicked.connect(lambda: balances.request(self._start_cloud_check, dialog))
        dialog.balance_status = balances.status
        dialog.balance_actions = (balances.query,)
        from ..ui.cloud_usage import probe_line, usage_text
        dialog.probe_usage = QLabel(probe_line(self._probe_totals.snapshot()), panel)
        dialog.probe_usage.setWordWrap(True)
        dialog.probe_usage.setVisible(bool(dialog.probe_usage.text()))
        dialog.probe_usage.setToolTip("自测单独统计，不计入本场费用。仅估算官方 DeepSeek 已报告的 Token。")

        def add_account_console():
            asr = cloud_asr_balance()
            add_note(asr.console_hint)
            console = QPushButton("打开阿里云资金账户")
            console.clicked.connect(lambda: not self._preflight_stopping() and QDesktopServices.openUrl(QUrl(asr.console_url)))
            body.addWidget(console, alignment=Qt.AlignmentFlag.AlignLeft)

        if self._balance_cleanup_failed:
            self._show_unconfirmed_balance_cleanup(dialog)
        def release_dialog():
            if getattr(self, owner) is dialog:
                setattr(self, owner, None)

        if new_popup:
            dialog.finished.connect(release_dialog)

        def admit_completed_popup() -> bool:
            if not new_popup:
                return True
            if not self.window.admit_sensitive_popup(dialog):
                if getattr(self, owner) is dialog:
                    setattr(self, owner, None)
                dialog.deleteLater()
                return False
            dialog.setUpdatesEnabled(True)
            return True

        if in_session:
            dialog.session_usage = QLabel(usage_text(self._last_cloud_usage, detail=True)
                                          if self._last_cloud_usage else "尚未收到本场用量")
            dialog.session_usage.setWordWrap(True)
            body.addWidget(dialog.session_usage)
            body.addWidget(dialog.probe_usage)
            add_note("重试按实际发出的请求另计。仅按 2026-12-12 官方 DeepSeek 峰时 Token 价格估算，"
                     "不含语音、工具费和自测，以服务商账单为准。")
            body.addWidget(balances)
            add_account_console()
            body.addStretch(1)
            if not admit_completed_popup():
                return
            dialog.open()
            if query_now:
                dialog.query_deepseek_balance()
            return

        test = QPushButton("自测文字")
        test.setObjectName("probeDeepSeekModel")
        test.setAccessibleName("自测首选和待命文字模型" if self.window.settings.backup_answer_provider_profile
                               else "自测首选文字模型")
        test.setToolTip("向已保存的首选和待命模型分别发送一条测试消息，可能计费。")
        test_image = QPushButton("自测看图")
        test_image.setObjectName("probeDeepSeekImage")
        test_image.setAccessibleName("自测首选、待命和指定截图模型的看图能力")
        test_image.setToolTip("分别发送本机合成的色块图，不截屏。仅当请求和密钥都相同时合并自测，可能计费。")
        from ..ui.saved_model_checks import CheckStatus
        dialog.balance_status = CheckStatus()
        dialog.balance_actions += (test, test_image)
        model_group = QGroupBox("已保存模型自测")
        if not self.window.settings.answer_provider_profile and self.window.settings.deepseek_model == DEEPSEEK_FLASH_PRESET.model:
            model_group.setToolTip(DEEPSEEK_FLASH_PRESET.capability_hint)
        model_layout = QVBoxLayout(model_group)
        model_actions = ActionRows(fill_width=True)
        for button in (test, test_image):
            button.setAutoDefault(False)
            model_actions.addWidget(button)
        model_layout.addLayout(model_actions)
        dialog.saved_model_checks = SavedModelChecks(self.paths, self._answer_service_checks)
        model_layout.addWidget(dialog.saved_model_checks)
        dialog.saved_model_checks.refresh(self.window.settings)
        model_layout.addWidget(dialog.balance_status)
        if self._balance_cleanup_failed:
            self._show_unconfirmed_balance_cleanup(dialog)

        def refresh(*, automatic=False, image=False):
            from ..answer.service_profile import official_deepseek_model

            active = self.window.settings
            if automatic and (not active.deepseek_external_enabled
                              or not self.settings_store.load_consent().accepted):
                return
            if not editable():
                dialog.balance_status.setText("请在待开始时运行会前自测。")
                return
            if (active.answer_provider_profile or active.backup_answer_provider_profile
                    or active.screenshot_answer_provider_profile):
                checks = dialog.saved_model_checks
                batch = checks.prepare(active, image, automatic)
                if automatic:
                    target, _, version = batch[0]
                    inputs = target.profile, version
                    if not version or dialog.auto_answer_inputs == inputs or self._balance_request is not None:
                        return
                    dialog.auto_answer_inputs = inputs

                def completed(reports):
                    if not isinstance(reports, list) or self._balance_cleanup_failed:
                        dialog.balance_status.setText("自测未完成，请重试。")
                        return
                    if active != self.window.settings or any(
                        version != store.credential_version() for _, store, version in batch
                    ):
                        checks.refresh(self.window.settings)
                        dialog.balance_status.setText("配置已变更，请重新自测。")
                        return
                    checks.complete(active, batch, reports, image)
                    # Results stay visible when another mode or the account balance is checked.
                    dialog.balance_status.clear()
                    if self._overview_checks is not None:
                        self._overview_checks.changed.emit()
                    from ..ui.answer_service_settings import _ServiceRoutes
                    routes = dialog.findChild(_ServiceRoutes)
                    if routes is not None and routes.editor is not None:
                        routes.editor.restore_results()
                        routes.editor._refresh_preset_status()

                action = partial(check_saved_models, batch, probe_compatible_answer, image=image)
                roles = "、".join(target.role for target, _, _ in batch)
                mode = "看图" if image else "文字"
                self._start_cloud_check(dialog, action, dialog.balance_status, f"正在自测{roles}的{mode}能力…",
                                        on_result=completed)
                return
            try:
                key = answer_store.read()
            except DeepSeekKeyStoreError:
                dialog.balance_status.setText("读取 DeepSeek 密钥失败")
                return
            model = official_deepseek_model(active.deepseek_model)
            effort = active.deepseek_answer_thinking_mode
            if image and not active.screenshot_follow_answer_options:
                effort = active.screenshot_reasoning_effort or effort
            if automatic:
                if not key or self._balance_request is not None:
                    return
                inputs = model, effort, sha256(key.encode()).digest()
                if dialog.auto_answer_inputs == inputs:
                    return
                dialog.auto_answer_inputs = inputs
            options = {"image": True} if image else {}
            if effort and effort != "none":
                options["reasoning_effort"] = effort
            check = partial(probe_deepseek_model, key, model, **options)
            previous = self._balance_request
            self._start_cloud_check(dialog, check, dialog.balance_status, "正在测试当前模型")
            if self._balance_request is not None and self._balance_request != previous:
                from ..ui.settings_overview import check_inputs

                row = "answer_image" if image else "answer"
                dialog.overview_legacy_probe = self._balance_request, check_inputs(row, active), model, row

        dialog.auto_answer_inputs = None
        dialog.auto_answer_check = lambda: refresh(automatic=True)
        test.clicked.connect(lambda: refresh())
        test_image.clicked.connect(lambda: refresh(image=True))
        authorization = QGroupBox("使用授权")
        authorization_layout = QVBoxLayout(authorization)
        authorization_layout.addWidget(settings_note(CONSENT_STATEMENT, authorization))
        authorization_status = QLabel(authorization)
        authorization_status.setObjectName("useAuthorizationStatus")
        authorization_status.setWordWrap(True)
        authorization_layout.addWidget(authorization_status)
        actions = QHBoxLayout()
        approve = QPushButton("确认用途")
        approve.setObjectName("approveUseAuthorization")
        revoke = QPushButton("撤回授权")
        revoke.setObjectName("revokeUseAuthorization")
        for button in (approve, revoke):
            button.setAutoDefault(False)
            actions.addWidget(button)
        actions.addStretch(1)
        authorization_layout.addLayout(actions)
        body.addWidget(authorization)

        def show_authorization(message=""):
            allowed = self.settings_store.load_consent().accepted
            approve.setEnabled(not allowed and editable())
            revoke.setEnabled(allowed and editable())
            state = "已确认用途" if allowed else "尚未确认用途。开场、会前试音和模型自测均需先确认。"
            authorization_status.setText(f"{state}\n{message}" if message else state)

        def save_authorization(accepted):
            if not editable():
                show_authorization("请在待开始时修改使用授权。")
                return
            self.settings_store.save_consent(accepted)
            receipt = self.settings_store.last_receipt
            if not receipt.committed:
                show_authorization(self.settings_store.last_error)
                return
            if not accepted:
                dialog.auto_answer_inputs = None
                if self._overview_checks is not None:
                    self._overview_checks.invalidate("answer", "answer_image", "asr_candidate", "asr_interviewer")
            show_authorization()

        approve.clicked.connect(lambda: save_authorization(True))
        revoke.clicked.connect(lambda: save_authorization(False))
        show_authorization()

        checks_group = QGroupBox("本机检查")
        # Direct grid cells keep wrapped text and buttons in the height calculation.
        checks_layout = QGridLayout(checks_group)
        checks_layout.setHorizontalSpacing(12)
        checks_layout.setVerticalSpacing(8)
        checks_layout.setColumnStretch(1, 1)
        guided = settings_dialog is not None and not settings_dialog.guide.isHidden()
        message = settings_note(
            "引导不会自动检查。点「复查」检查单项，点「自测文字」或「自测看图」会发送测试请求，可能计费。"
            if guided else
            "此页自动检查本机。已确认用途、允许云端答题并保存密钥后，会向首选模型发送一次文字自测请求，可能计费。"
            "手动自测分别检查首选和待命，看图还会检查指定的截图模型，只发合成图。每路都可能计费。")
        checks_layout.addWidget(message, 0, 0, 1, 3)
        rows = (("config", "本地设置"), ("project", "项目资料"), ("audio", "音频设备"),
                ("phone_a", "手机 A"), ("phone_b", "手机 B"))
        for index, (row, title) in enumerate(rows, start=1):
            status = QLabel("待检查" if row in LOCAL_ROWS else PHONE_ROUTE_NOT_CHECKED)
            status.setTextFormat(Qt.TextFormat.PlainText)
            status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            status.setWordWrap(True)
            action = QPushButton("复查")
            action.setAccessibleName(f"检查{title}")
            action.setAutoDefault(False)
            action.clicked.connect(lambda _checked=False, row=row: self._start_cloud_preflight(dialog, (row,)))
            checks_layout.addWidget(QLabel(title), index, 0, Qt.AlignmentFlag.AlignVCenter)
            checks_layout.addWidget(status, index, 1)
            checks_layout.addWidget(action, index, 2, Qt.AlignmentFlag.AlignVCenter)
            dialog.preflight_rows[row] = status, action
        body.addWidget(checks_group)
        credentials = QGroupBox("服务密钥")
        key_form = QFormLayout(credentials)
        key_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        key_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        body.addWidget(credentials)
        key_form.addRow(settings_note("服务密钥只保存在本机。"))
        speech_store = CloudAsrKeyStore(self.paths.config)
        try:
            status = "已配置" if speech_store.read() else "未配置"
            if getattr(speech_store, "last_error", ""):
                status = "请检查本机密钥存储状态"
        except CloudCredentialError:
            status = "读取失败"
        field = ServiceKeyEdit("cloudAsrApiKey", 4096)
        saved = QLabel(status)
        saved.setWordWrap(True)
        action = QPushButton("保存")
        row = ActionRows(fill_width=True)
        for widget in (field, action, saved):
            row.addWidget(widget)
        key_form.addRow("阿里云 ASR", row)
        label = key_form.labelForField(row)
        label.setBuddy(field)
        if settings_dialog is not None:
            dialog.drafts.watch(dialog.cloud_index, lambda: bool(field.text().strip()),
                                field.textChanged, field="credential_draft", widgets=(field,), rollback=rollback)
        else:
            def mark_new_key(value):
                for widget in (field, label):
                    refresh_widget_property(widget, "unsaved", bool(value.strip()))

            field.textChanged.connect(mark_new_key)

        def save_key():
            if not editable():
                saved.setText("请在待开始时修改")
                return
            key = field.text().strip()
            if not key:
                saved.setText("请输入密钥")
                return
            try:
                speech_store.write(key)
            except CloudCredentialError:
                saved.setText("保存失败")
                return
            field.setText("")
            saved.setText("已保存")
            if self._overview_checks is not None:
                self._overview_checks.invalidate("asr_candidate", "asr_interviewer")

        action.clicked.connect(save_key)
        body.addWidget(model_group)
        body.addWidget(dialog.probe_usage)
        body.addWidget(balances)

        def run_profile_probe(profile, key, image, status, show_result):
            check = partial(probe_compatible_answer, profile, key, image=image)

            def completed(result):
                show_result(result)
                dialog.saved_model_checks.refresh(self.window.settings)
                if self._overview_checks is not None:
                    self._overview_checks.changed.emit()

            self._start_cloud_check(dialog, check, status, "正在发送一条合成测试请求…", on_result=completed)

        opened_profiles = (
            self.window.settings.answer_provider_profile,
            self.window.settings.screenshot_answer_provider_profile,
            self.window.settings.backup_answer_provider_profile,
            self.window.settings.answer_failover_seconds,
            self.window.settings.additional_answer_provider_profiles,
        )

        def save_profiles(answer_profile, screenshot_profile, backup_profile, seconds, additional_profiles,
                          current, set_result):
            nonlocal opened_profiles
            if not editable():
                set_result("请在待开始时修改答题服务。")
                return
            before = self.window.settings
            changes = {
                "answer_provider_profile": answer_profile,
                "screenshot_answer_provider_profile": screenshot_profile,
                "backup_answer_provider_profile": backup_profile,
                "answer_failover_seconds": seconds,
                "additional_answer_provider_profiles": additional_profiles,
            }
            if tuple(getattr(before, name) for name in changes) != opened_profiles:
                set_result("答题服务已从其他位置更新，请重新打开此页。")
                return
            next_profiles = tuple(changes.values())
            image_draft = dialog.screenshot_draft() if settings_dialog is not None else {}
            changes.update(image_draft)
            if all(getattr(before, name) == value for name, value in changes.items()):
                set_result("答题服务配置已是当前值。")
                return
            candidate = replace(before, **changes)

            def completed(ok):
                nonlocal opened_profiles
                if getattr(self, owner) is dialog:
                    set_result(answer_service_saved_message(before, changes) if ok else "保存未完成，请查看设置提示。")
                if ok:
                    opened_profiles = next_profiles
                    if getattr(self, owner) is dialog:
                        credentials_changed()
                        model_group.setToolTip("")
                    main_settings = getattr(self.window, "_dialog", None)
                    if main_settings is not None and all(
                        getattr(main_settings.settings_baseline, name) == getattr(before, name) for name in changes
                    ):
                        # This popup only commits its route fields. Preserve the rest of the main draft.
                        main_settings.settings_baseline = replace(main_settings.settings_baseline, **changes)
                        main_settings.drafts.refresh()

            def draft_current():
                if getattr(self, owner) is not dialog:
                    return False
                if not current() or (image_draft and dialog.screenshot_draft() != image_draft):
                    set_result("答题服务配置已有修改，请重新点击保存。")
                    return False
                return True

            set_result("正在保存答题服务配置…")
            operation = "profile" if settings_dialog is not None else "save"
            if not self.save_settings(candidate, on_commit=completed, current=draft_current, operation=operation):
                set_result("保存未完成，请核对当前设置后重试。")

        def credentials_changed():
            # A previously admitted request still owns its transport, but its
            # result cannot be associated with the replacement credential.
            dialog.auto_answer_inputs = None
            dialog.saved_model_checks.refresh(self.window.settings)
            balances.refresh()
            dialog.balance_request = ""
            dialog.overview_legacy_probe = None
            if self._overview_checks is not None:
                self._overview_checks.invalidate("answer", "answer_image")
            if self._balance_cleanup_failed:
                self._show_unconfirmed_balance_cleanup(dialog)
            else:
                dialog.balance_status.clear()

        add_answer_service_settings(
            route_header, body, scroll, lambda: self.window.settings, paths=self.paths, editable=editable,
            save_profiles=save_profiles, run_probe=run_profile_probe, results=self._answer_service_checks,
            credentials_changed=credentials_changed, image_dialog=settings_dialog, rollback=rollback,
            drafts=dialog.drafts if settings_dialog is not None else None,
            draft_row=dialog.cloud_index if settings_dialog is not None else None,
        )
        add_note("ASR 试音默认只看本机电平。选择某路云试音时可能计费。"
                 "若连接失败，核对密钥、云 ASR 地址和网络；若没有转写，检查所选一路是否有电平。")
        asr_test = QPushButton("前往会前试音")

        def open_asr_test():
            if settings_dialog is None:
                dialog.reject()
            self.command({"command": "audio_probe"})

        asr_test.clicked.connect(open_asr_test)
        body.addWidget(asr_test, alignment=Qt.AlignmentFlag.AlignLeft)
        add_account_console()
        body.addStretch(1)
        if settings_dialog is not None:
            setattr(self, owner, dialog)
            dialog.cloud_page_mounted = True
            placeholder = getattr(dialog, "cloud_placeholder", None)
            layout.addWidget(panel)
            if placeholder is not None:
                placeholder.hide()
            surface.show()
            dialog.finished.connect(release_dialog)
        if self._overview_checks is not None:
            dialog.finished.connect(lambda _result: self._overview_checks.changed.emit())
        if settings_dialog is None:
            if not admit_completed_popup():
                return
            dialog.open()
        # A walkthrough mounts these controls for reference. The usual full
        # preflight can send a paid model request with a saved key.
        if not guided:
            return dialog

    def _overview_compatible_answer(self, settings) -> tuple[bool, str]:
        from ..ui.saved_model_checks import overview_status

        return overview_status(settings, self.paths, self._answer_service_checks)

    def _show_balance_result(self, request, result) -> None:
        from ..ui.theme import refresh_widget_property
        from .provider_balance import DEEPSEEK_MODEL_PROBE_READY, BalanceResult

        if request != self._balance_request:
            return
        self._balance_request = None
        if self._preflight_stopping():
            return
        owners = (self._cloud_dialog, self._cloud_page)
        dialog = next((item for item in owners if item is not None and item.balance_request == request), None)
        if dialog is None:
            if self._balance_cleanup_failed:
                for item in owners:
                    if item is not None:
                        self._show_unconfirmed_balance_cleanup(item)
            return
        if hasattr(dialog, "probe_usage"):
            from ..ui.cloud_usage import probe_line
            dialog.probe_usage.setText(probe_line(self._probe_totals.snapshot()))
            dialog.probe_usage.setVisible(bool(dialog.probe_usage.text()))
        show_result, dialog.cloud_check_result = getattr(dialog, "cloud_check_result", None), None
        grant = getattr(dialog, "cloud_check_grant", None)
        if grant is not None and self.settings_store.load_consent() != grant:
            if self._balance_cleanup_failed:
                self._show_unconfirmed_balance_cleanup(dialog)
            else:
                dialog.balance_status.setText("用途授权已变更，请重新自测。")
            return
        if isinstance(result, BalanceResult):
            if not result.cleanup_confirmed:
                self._balance_cleanup_failed = True
            elif self._balance_cleanup_failed:
                result = replace(result, cleanup_confirmed=False)
        if show_result is not None:
            show_result(result)
            if self._balance_cleanup_failed:
                self._show_unconfirmed_balance_cleanup(dialog)
            return
        if isinstance(result, str):
            passed = result == DEEPSEEK_MODEL_PROBE_READY and not self._balance_cleanup_failed
            previous = getattr(dialog, "overview_legacy_probe", None)
            if previous is not None and previous[0] == request:
                _, tested, model, row = previous
                if self._overview_checks is not None:
                    self._overview_checks.record(row, tested, passed,
                                                 f"{model} · {'自测通过' if passed else '自测未通过'}")
                if row == "answer_image":
                    result = "看图自测通过" if passed else f"看图自测未通过。{result}"
            if self._balance_cleanup_failed:
                self._show_unconfirmed_balance_cleanup(dialog, outcome=result)
            else:
                dialog.balance_status.setText(result)
                refresh_widget_property(dialog.balance_status, "state", "success" if passed else "danger")
            return
        from ..ui.account_balances import describe_balance

        text, state = describe_balance("DeepSeek", result)
        if self._balance_cleanup_failed or not result.cleanup_confirmed:
            self._show_unconfirmed_balance_cleanup(dialog, outcome=text)
        else:
            checked_at = datetime.now().astimezone().strftime("%H:%M:%S")
            dialog.balance_status.setText(f"DeepSeek 账户 · {text} · 查询于 {checked_at}")
            refresh_widget_property(dialog.balance_status, "state", state)

    @staticmethod
    def _show_unconfirmed_balance_cleanup(dialog, *, outcome: str = "") -> None:
        from ..ui.theme import refresh_widget_property

        text = outcome or "上一次云服务检查尚未确认清理。"
        dialog.balance_status.setText(text.removesuffix("请完全退出后重新打开") + "请完全退出后重新打开。")
        refresh_widget_property(dialog.balance_status, "state", "danger")
        for button in dialog.balance_actions:
            button.setEnabled(False)

    def _diagnostic_elapsed(self) -> int:
        return max(0, int((self._diagnostic_clock() - self._started_at) * 1000))

    def _diagnostic_detail_active(self) -> bool:
        detail = self._diagnostic_detail
        return (detail is not None and self._can_enable_diagnostic_detail()
                and detail[0] is self.lifecycle.worker and detail[1] == self._session_id
                and self._diagnostic_clock() < detail[2])

    def _end_diagnostic_detail(self, *, force: bool = False) -> None:
        if self._diagnostic_detail is None and self._diagnostic_preview is None and not force:
            return
        self._diagnostic_detail = None
        for event in self._safe_events:
            event.pop("detail", None)
        self._diagnostic_preview = None
        self.window.apply_event({"kind": "diagnostic_scope_changed",
                                 "diagnostic_scene": self._diagnostic_scene})

    def _expire_diagnostic_detail(self) -> None:
        # A normal preview has no expiring detail lease. A tick or the
        # export command must not invalidate the very snapshot being read.
        if self._diagnostic_detail is not None and not self._diagnostic_detail_active():
            self._end_diagnostic_detail()

    def _can_enable_diagnostic_detail(self) -> bool:
        return bool(self._session_id and self.lifecycle.state is ProcessState.RUNNING and not self._audio_probe
                    and self.lifecycle.accepts(self.lifecycle.worker))

    def _set_diagnostic_detail(self, enabled: bool) -> None:
        self._expire_diagnostic_detail()
        if not enabled:
            self._end_diagnostic_detail()
        elif self._diagnostic_detail is None and self._can_enable_diagnostic_detail():
            self._diagnostic_detail = (
                self.lifecycle.worker, self._session_id, self._diagnostic_clock() + DETAIL_SECONDS,
            )

    def _session_diagnostic_status(self) -> dict | None:
        if self._session_ready_elapsed_ms is None:
            return None
        audio = {}
        for speaker, capture in self._audio_captures.items():
            paused = (self._interviewer_paused if speaker == "INTERVIEWER" else
                      self._candidate_muted or self.window.settings.effective_candidate_context_mode == "off")
            state = capture.state
            if paused:
                state = "paused"
            elif not capture.active and capture.last_gap is not None:
                state = "reconnecting"
            audio[speaker] = {"state": state, "reconnects": capture.reconnects,
                              "last_sound_elapsed_ms": capture.last_sound_elapsed_ms, "last_gap": capture.last_gap}
        return {"elapsed_ms": self._diagnostic_elapsed() - self._session_ready_elapsed_ms, "audio": audio}

    def _diagnostic_report(self, *, events=None, include_worker_fault=True, include_session_status=True) -> dict:
        owner = self.lifecycle.worker
        detail = self._diagnostic_detail is not None
        automatic = events is not None
        if automatic:
            steps = tuple(step for event in events if (step := reproduction_step(event)))[-24:]
            detail = any("detail" in event for event in events)
        else:
            events = self._safe_events
            steps = self._last_fault_steps or tuple(self._diagnostic_steps)
        fault = self._last_worker_fault if include_worker_fault else None
        context = self._last_worker_fault_context if include_worker_fault else None
        history = list(self._worker_fault_history) if include_worker_fault else []
        if automatic:
            history = history[-1:]
        summary = reproduction_report(self._diagnostic_build, steps, fault=automatic or bool(self._last_fault_steps))
        request_code = safe_label((context or {}).get("answer_request_code"))
        if request_code is not None:
            summary += "\n答题原请求错误代码：" + request_code
        categories = REPORT_CATEGORIES + ((DETAIL_CATEGORY,) if detail else ())
        if any("material_mismatch" in item for item in history):
            categories += (MATERIAL_MISMATCH_CATEGORY,)
        if any(item.keys() & {"audio_speaker", "audio_capture_failure", "asr_disconnect"} for item in history):
            categories += (AUDIO_FAILURE_CATEGORY,)
        session_status = None
        if include_session_status:
            session_status = self._session_diagnostic_status()
            if session_status is None and context is not None:
                session_status = context.get("session_status")
        if session_status is not None:
            categories += (SESSION_STATUS_CATEGORY,)
        latest_issue = next((event for event in reversed(events)
                             if event.get("recorded_at") and event.get("code") not in {
                                 "DIAGNOSTIC-WRITE", "START-PORTABLE-PROJECT-REQUIRED"}), None)
        return deepcopy({
            "schema_version": 2,
            "build": self._diagnostic_build,
            "scope_categories": categories,
            "detailed": detail,
            "state": self.lifecycle.state.value,
            "error_code": safe_label(self.lifecycle.error_code),
            "worker_pid": owner.pid if owner else None,
            "exit_requested": self.lifecycle.exit_requested,
            "automatic_worker_reopens": self._worker_reopen_count,
            "last_worker_fault": fault,
            "last_worker_fault_context": context,
            "worker_fault_history": history,
            "latest_issue": ({key: latest_issue[key] for key in ("code", "stage", "speaker", "recorded_at")
                              if key in latest_issue} if latest_issue is not None else None),
            "latest_stop": asdict(self._last_stop) if self._last_stop is not None and not automatic else None,
            "session_status": session_status,
            "gui_guardian": {
                "steady_deadline_seconds": GUI_STEADY_PROGRESS_SECONDS,
                "first_progress_deadline_seconds": GUI_FIRST_PROGRESS_SECONDS,
            } if self.guardian_connection is not None else None,
            "events": [{key: value for key, value in event.items() if key != "_worker_generation"}
                       for event in events],
            "reproduction_timeline": steps,
            "reproduction_report": summary,
        })

    def _save_automatic_diagnostic(self, code: str, kind: str, *, target: Path | None = None,
                                   cleanup_pending: bool = False, stop: StopReceipt | None = None,
                                   worker_pid: int | None = None, detected_code: str | None = None,
                                   audio_roles: tuple[str, ...] = (), worker_generation: int | None = None,
                                   preflight_request: str | None = None) -> None:
        if self._diagnostic_logs is None or code in {"START-PORTABLE-PROJECT-REQUIRED", "DIAGNOSTIC-WRITE"}:
            return
        if worker_pid is None and preflight_request is None:
            worker_generation = getattr(self.lifecycle.worker, "diagnostic_generation", None)
        # Reused PIDs do not make two workers the same diagnostic owner.
        if preflight_request is not None:
            events = []
        elif worker_generation is not None:
            events = [event for event in self._safe_events if event.get("_worker_generation") == worker_generation]
        else:
            latest = self._safe_events[-1] if self._safe_events else {}
            events = [latest] if (latest.get("_worker_generation") is None and latest.get("code") == code) else []
        report = self._diagnostic_report(events=events, include_worker_fault=kind == "worker_fault",
                                         include_session_status=preflight_request is None)
        if kind == "audio_capture_stop" and stop is not None and stop.worker_failure is not None:
            failure = stop.worker_failure
            fault = {"worker_pid": stop.worker_pid, "code": failure.code, "type": None, "retryable": failure.retryable}
            context = {"audio_speaker": failure.lost_speaker, "worker_stage": failure.stage,
                       "detection": "stop_receipt"}
            report.update(last_worker_fault=fault, last_worker_fault_context=context,
                          worker_fault_history=[{**fault, **context}])
            if AUDIO_FAILURE_CATEGORY not in report["scope_categories"]:
                report["scope_categories"] += (AUDIO_FAILURE_CATEGORY,)
        report["exported_at"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
        report["incident"] = {"code": code, "kind": kind, "cleanup_pending": cleanup_pending}
        if preflight_request is not None:
            # Enumeration was admitted in IDLE and had no session worker.
            report.update(state=ProcessState.IDLE.value, worker_pid=None, error_code=code,
                          automatic_worker_reopens=0, exit_requested=False)
            report["incident"]["preflight_request"] = preflight_request
        if audio_roles:
            report["incident"]["audio_roles"] = audio_roles
        if worker_pid is not None:
            report["worker_pid"] = worker_pid
            report["incident"]["worker_pid"] = worker_pid
        if detected_code is not None and detected_code != code:
            report["incident"]["detected_code"] = detected_code
        if stop is not None:
            report["incident"]["cleanup_result"] = asdict(stop)
        report["diagnostic_overview"] = diagnostic_overview(report)
        self._automatic_diagnostics.submit(target or automatic_diagnostic_path(Path(self._diagnostic_logs)), report,
                                           retention=self.window.settings.diagnostic_report_retention)

    def _preview_diagnostic(self) -> None:
        self._expire_diagnostic_detail()
        detail = self._diagnostic_detail
        preview_id = uuid4().hex
        # Bind the preflight to exactly the data the local export will write.
        report = self._diagnostic_report()
        report["diagnostic_overview"] = diagnostic_overview(report)
        self._diagnostic_preview = preview_id, report, self._diagnostic_scene, self._session_id
        self.window.apply_event({
            "kind": "diagnostic_preview", "preview_id": preview_id,
            "diagnostic_scene": self._diagnostic_scene, "session_id": self._session_id,
            "categories": report["scope_categories"],
            "reproduction": report["reproduction_report"], "detailed": detail is not None,
            "detail_minutes": DETAIL_SECONDS // 60,
            "detail_seconds_remaining": max(0, round(detail[2] - self._diagnostic_clock())) if detail else 0,
            "detail_available": self._can_enable_diagnostic_detail(),
            "overview": report["diagnostic_overview"],
            "reading": self._diagnostic_logs is not None,
            "writing": self._diagnostic_write is not None,
        })
        if self._diagnostic_read is None and self._diagnostic_logs is not None:
            self._read_diagnostic_history(preview_id)

    @staticmethod
    def _diagnostic_job(name, operation, *args, background=True) -> Future:
        # Background operations receive only paths and detached report data.
        result = Future()

        def run():
            try:
                result.set_result(operation(*args))
            except Exception as exc:
                result.set_exception(exc)

        if not background:
            run()
        else:
            try:
                threading.Thread(target=run, daemon=True, name=name).start()
            except (RuntimeError, OSError) as exc:
                result.set_exception(exc)
        return result

    def _read_diagnostic_history(self, preview_id):
        directory = Path(self._diagnostic_logs) / "automatic-diagnostics"
        self._diagnostic_read = preview_id, self._diagnostic_job(
            "desktop-diagnostic-read", recent_automatic_diagnostics, directory)

    def _update_diagnostic_preview(self, **fields):
        prepared = self._diagnostic_preview
        if prepared is not None and prepared[2:] == (self._diagnostic_scene, self._session_id):
            self.window.apply_event({
                "kind": "diagnostic_update", "preview_id": prepared[0],
                "diagnostic_scene": prepared[2], "session_id": prepared[3], **fields,
            })

    def _poll_diagnostic_io(self):
        writing = self._diagnostic_write
        if writing is not None and writing[2].done():
            self._diagnostic_write = None
            key, target, job = writing
            prepared = self._diagnostic_preview
            if (prepared is not None and key == prepared[0]
                    and prepared[2:] == (self._diagnostic_scene, self._session_id)):
                if job.exception() is None:
                    self._diagnostic_preview = None
                    self.window.apply_event({
                        "kind": "diagnostic", "path": str(target), "timeline": prepared[1]["reproduction_report"],
                        "preview_id": key, "diagnostic_scene": prepared[2], "session_id": prepared[3],
                    })
                else:
                    self._error("DIAGNOSTIC-WRITE")
            # A successor may now submit its own export. Never forward an old receipt.
            self._update_diagnostic_preview(writing=False)

        reading = self._diagnostic_read
        if reading is None or not reading[1].done():
            return
        key, job = reading
        if self._diagnostic_write is not None and self._diagnostic_write[0] == key:
            return  # Freeze the visible report until this export settles.
        self._diagnostic_read = None
        prepared = self._diagnostic_preview
        if prepared is None or prepared[2:] != (self._diagnostic_scene, self._session_id):
            return
        if prepared[0] != key:
            # One active read and only the newest still-open preview waiting.
            self._read_diagnostic_history(prepared[0])
            return
        recent, guardian = job.result() if job.exception() is None else ((), None)
        report = prepared[1]
        report["diagnostic_overview"] = diagnostic_overview(report, guardian)
        self._update_diagnostic_preview(
            overview=report["diagnostic_overview"], reproduction=report["reproduction_report"],
            recent_reports=tuple(str(path) for path in recent),
            report_directory=str(recent[0].parent) if recent else "",
        )

    def _export_diagnostic(self, preview_id: object, *, background: bool = False) -> None:
        self._expire_diagnostic_detail()
        prepared = self._diagnostic_preview
        if (self._diagnostic_write is not None or prepared is None
                or type(preview_id) is not str or prepared[0] != preview_id):
            return
        if len(prepared) >= 4:
            prepared_scene, prepared_session = prepared[2], prepared[3]
            if (prepared_scene != self._diagnostic_scene
                    or prepared_session != self._session_id):
                self._diagnostic_preview = None
                self.window.apply_event({"kind": "diagnostic_scope_changed",
                                         "diagnostic_scene": self._diagnostic_scene})
                return
        report = {**prepared[1], "exported_at": datetime.now().astimezone().isoformat(timespec="milliseconds")}
        target = Path(self.paths.logs) / ("session-diagnostic-" + uuid4().hex + ".json")
        self._diagnostic_write = preview_id, target, self._diagnostic_job(
            "desktop-diagnostic-write", write_diagnostic_report, target, report, background=background)
        self._update_diagnostic_preview(writing=True)
        if not background:
            self._poll_diagnostic_io()
