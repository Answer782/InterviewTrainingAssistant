"""User-editable local settings with atomic YAML persistence."""

from __future__ import annotations

import errno
import math
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from datetime import UTC, datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml

from .answer.service_profile import (
    DEFAULT_DEEPSEEK_MODEL,
    normalize_additional_profiles,
    normalize_answer_profile,
    normalize_service_option,
    primary_answer_profile,
    route_identity,
)
from .audio.buffer_limits import whole_buffer_seconds
from .answer_preferences import (
    ANSWER_ORAL_DURATIONS,
    ANSWER_PROJECT_OVERRIDE_CHOICES,
    DEFAULT_ANSWER_LANGUAGE_PREFERENCE,
    AnswerExpressionPreferences,
    is_answer_code_language,
)
from .asr.cloud_protocol import MESSAGE_MODEL, SUPPORTED_MODELS, CloudAsrConfig
from .configuration_compat import (
    PHONE_READER_FIELDS,
    flatten_grouped_settings,
    retired_configuration_keys,
)
from .desktop_palettes import (
    DEFAULT_CHINESE_FONT,
    DEFAULT_FONT_SIZE,
    DESKTOP_CHINESE_FONTS,
    DESKTOP_ENGLISH_FONTS,
    DESKTOP_PALETTE_LABELS,
    DESKTOP_TYPOGRAPHY_FIELDS,
    DESKTOP_UI_FONT_SIZES,
    current_desktop_scheme,
)
from .domain import ConsentRecord, SessionMode, normalize_session_mode
from .mobile.auto_scroll import DEFAULT_AUTO_SCROLL_SPEED, normalize_auto_scroll_speed
from .paths import MAX_REGISTERED_PROJECTS, RuntimePaths, is_portable_project_id
from .window_shortcut_preferences import DEFAULT_WINDOW_SHORTCUTS, normalize_window_shortcuts

CONSENT_STATEMENT = (
    "我确认本次仅用于个人学习和练习。涉及真实活动时，我已取得组织方对本次 AI 辅助的明确许可。"
    "使用语音采集、转写、截图或云服务前，我已就实际启用的功能取得相关许可与同意。"
)
CONSENT_VERSION = "2026-12-09"
MAX_SETTINGS_BYTES = 1024 * 1024
MAX_SETTINGS_REPAIR_BYTES = 8 * MAX_SETTINGS_BYTES
SETTINGS_WRITE_LOCK_SECONDS = 3.0
_SETTINGS_REPAIR_CHUNK_BYTES = 64 * 1024
RECOVERY_MODES = ("standard", "prompt_only", "try_more")
PHONE_START_MODES = ("auto", "manual", "disabled")
CANDIDATE_CONTEXT_MODES = ("participate", "transcript_only", "off")
SEMANTIC_QUERY_CHARACTER_LIMITS = tuple(range(500, 6001, 500))
QWEN_QUERY_CHARACTER_LIMITS = SEMANTIC_QUERY_CHARACTER_LIMITS
DEFAULT_GTE_RECOMMENDATION_SECONDS = 1.2
DEFAULT_QWEN_RECOMMENDATION_SECONDS = 1.2
DEFAULT_QWEN_WAIT_SECONDS = 1.5
MAX_CLOUD_USAGE_LIMIT = 2**31 - 1


def _validate_cloud_usage_limits(requests: object, seconds: object, confirm: object) -> None:
    if (type(requests) is not int or not 0 <= requests <= MAX_CLOUD_USAGE_LIMIT
            or type(seconds) is not int or not 0 <= seconds <= MAX_CLOUD_USAGE_LIMIT
            or type(confirm) is not bool):
        raise ValueError("CLOUD-USAGE-LIMIT-INVALID")


def _settings_projection_matches(value: object, loaded: object) -> bool:
    """Check persisted values without treating a number as a boolean."""
    if isinstance(value, dict) and isinstance(loaded, dict):
        return value.keys() == loaded.keys() and all(
            _settings_projection_matches(item, loaded[key]) for key, item in value.items()
        )
    if isinstance(value, list) and isinstance(loaded, list):
        return len(value) == len(loaded) and all(
            _settings_projection_matches(item, restored) for item, restored in zip(value, loaded, strict=True)
        )
    # The loader accepts an integer spelling of a setting with a float range.
    same_type = type(value) is type(loaded) or (type(value) is int and type(loaded) is float)
    return same_type and value == loaded


def _read_bounded_yaml_bytes(
    path: Path, *, expected_identity: tuple[int, int, int] | None = None,
) -> bytes:
    """Bound actual file reads, including growth after a metadata check."""
    with path.open("rb") as stream:
        payload = stream.read(MAX_SETTINGS_BYTES + 1)
        if expected_identity is not None or len(payload) > MAX_SETTINGS_BYTES:
            identity = _settings_file_identity(os.fstat(stream.fileno()))
            if expected_identity is not None and identity != expected_identity:
                raise _SettingsAuthorityChanged
            if len(payload) > MAX_SETTINGS_BYTES:
                raise _SettingsDocumentTooLarge(identity)
    return payload


def _read_settings_repair_bytes(
    path: Path, *, expected_identity: tuple[int, int, int] | None = None,
) -> tuple[bytes, tuple[int, int, int]]:
    """Snapshot one repair file without applying the larger quota to YAML."""
    original = path.lstat()
    identity = _settings_file_identity(original)
    if (identity is None or not stat.S_ISREG(original.st_mode)
            or getattr(original, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise _SettingsAuthorityUnreadable
    if expected_identity is not None and identity != expected_identity:
        raise _SettingsAuthorityChanged
    if original.st_size > MAX_SETTINGS_REPAIR_BYTES:
        raise _SettingsRepairSizeLimit
    payload = bytearray()
    with path.open("rb") as stream:
        if _settings_file_identity(os.fstat(stream.fileno())) != identity:
            raise _SettingsAuthorityChanged
        while chunk := stream.read(min(_SETTINGS_REPAIR_CHUNK_BYTES, MAX_SETTINGS_REPAIR_BYTES + 1 - len(payload))):
            payload.extend(chunk)
            if len(payload) > MAX_SETTINGS_REPAIR_BYTES:
                raise _SettingsRepairSizeLimit
        opened = os.fstat(stream.fileno())
        current = path.lstat()
        if (len(payload) != original.st_size
                or any((_settings_file_identity(item), item.st_size, item.st_mtime_ns)
                       != (identity, original.st_size, original.st_mtime_ns) for item in (opened, current))):
            raise _SettingsAuthorityChanged
    return bytes(payload), identity


class _DuplicateSettingsKey(yaml.YAMLError):
    """A settings mapping contains more than one value for a key."""


class _UniqueSettingsLoader(yaml.SafeLoader):
    """Reject ambiguous settings, including conflicting merged mappings."""

    def construct_object(self, node, deep=False):
        try:
            return super().construct_object(node, deep=deep)
        except (AttributeError, IndexError, KeyError, OverflowError, TypeError) as exc:
            # Explicit YAML tags bypass scalar inference. PyYAML can raise
            # ordinary Python exceptions on malformed timestamps, booleans
            # and empty numbers. Keep settings and consent on the invalid path.
            raise yaml.YAMLError("invalid_settings_value") from exc

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        # SafeLoader expands YAML merges before constructing the mapping.
        # A duplicate at either level would silently choose a grant by order.
        if len(mapping) != len(node.value):
            raise _DuplicateSettingsKey
        return mapping


def _yaml_mapping_value(node: yaml.Node | None, key: str) -> yaml.Node | None:
    if isinstance(node, yaml.MappingNode):
        return next((value for name, value in node.value
                     if isinstance(name, yaml.ScalarNode) and name.value == key), None)
    return None


def _decode_settings_yaml(content: str, *, legacy_empty_epoch: bool = False) -> object:
    """Decode once with the settings owner's unique-key YAML loader."""
    if not legacy_empty_epoch:
        return yaml.load(content, Loader=_UniqueSettingsLoader)

    loader = _UniqueSettingsLoader(content)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        document = loader.construct_document(node)
    finally:
        loader.dispose()

    session = document.get("session") if isinstance(document, dict) else None
    if isinstance(session, dict) and session.get("project_pack_epoch") is None:
        session_node = _yaml_mapping_value(node, "session")
        epoch = _yaml_mapping_value(session_node, "project_pack_epoch")
        # The empty scalar has no characters in the source. Explicit nulls,
        # including tagged empty strings, must keep their decoded null type.
        if (isinstance(epoch, yaml.ScalarNode) and epoch.tag == "tag:yaml.org,2002:null"
                and epoch.start_mark.index == epoch.end_mark.index):
            document["session"] = {**session, "project_pack_epoch": ""}
    return document


class _SettingsWriteBusy(TimeoutError):
    """A zero-wait lock attempt met another writer."""


@contextmanager
def _settings_write_lock(path: Path, *, wait: bool = True):
    """Own a settings target across processes through verification and rollback."""
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # The empty sidecar stays in place so every waiter locks the same file.
    # Closing the handle releases the lock even when the writer aborts.
    with lock_path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            # Let the desktop surface a busy write before its progress watchdog expires.
            deadline = time.monotonic() + SETTINGS_WRITE_LOCK_SECONDS
            while True:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if not wait:
                        raise _SettingsWriteBusy("settings_write_lock_busy") from exc
                    if time.monotonic() >= deadline:
                        raise TimeoutError("settings_write_lock_timeout") from exc
                    time.sleep(0.02)
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                if wait:
                    raise
                raise _SettingsWriteBusy("settings_write_lock_busy") from exc
        yield


def _settings_file_state(path: Path) -> tuple[bool, bytes]:
    try:
        return True, _read_bounded_yaml_bytes(path)
    except FileNotFoundError:
        return False, b""


def _settings_file_identity(info: os.stat_result) -> tuple[int, int, int] | None:
    if not info.st_ino:
        return None
    # On Windows Python 3.12, stat(path) and fstat(handle) can report different
    # ctimes after an atomic rename. Creation time is consistent for both views.
    stamp = info.st_birthtime_ns if os.name == "nt" and hasattr(info, "st_birthtime_ns") else info.st_ctime_ns
    return info.st_dev, info.st_ino, stamp


# Retained local-model identities decode old settings; they do not authorize
# loading Qwen or another recognizer in the current cloud candidate.
QWEN_ONLY_ASR_MODEL = "qwen3-asr-0.6b"
# Shared configuration identity; the GUI must not import the ASR owner
# merely to display the unchanged formal model directory.
QWEN_MODEL_DIR = Path("D:/InterviewTrainingAssistant/models/qwen/Qwen3-ASR-0.6B")

_HIGH_RISK_SETTINGS_FIELDS = (
    "deepseek_external_enabled",
    "web_research_enabled",
    "auto_start_training",
    "mobile_web_enabled",
    "save_raw_audio",
    "active_project_id",
)


class SettingsLoadState(str, Enum):
    MISSING = "MISSING"
    VALID = "VALID"
    INVALID = "INVALID"
    UNSUPPORTED_SCHEMA = "UNSUPPORTED_SCHEMA"


class SettingsCommitState(str, Enum):
    """The proof state of one settings/consent file commit attempt."""

    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    INDETERMINATE = "indeterminate"


class _SettingsAuthorityChanged(Exception):
    """The active file was observed to differ from this transaction's bytes."""


class SettingsRevisionSuperseded(Exception):
    """The expected settings file or its original commit is no longer current."""


class _SettingsAuthorityUnreadable(Exception):
    """The active file could not be verified before a write or rollback."""


class _SettingsDocumentTooLarge(ValueError):
    """YAML parsing is bounded independently of byte-preserving repair."""

    def __init__(self, identity: tuple[int, int, int] | None) -> None:
        super().__init__("settings_document_too_large")
        self.identity = identity


class _SettingsRepairSizeLimit(ValueError):
    """An original too large to read and archive in the app."""


class _SettingsRepairArchiveChanged(Exception):
    """The retained repair archive is absent or no longer matches its receipt."""


@dataclass(frozen=True, slots=True)
class SettingsCommitReceipt:
    """Content-free proof returned by every settings file write.

    ``committed`` means that the replacement file was read back and parsed as
    the exact semantic payload requested by the caller.  On Windows a
    directory handle may not support ``fsync``; that limitation is retained in
    ``directory_fsync_confirmed`` and ``error_code`` instead of being hidden.
    ``lock_release_error_type`` records a failure after the write returned its
    proof. It does not change the file outcome or the original write error.
    ``write_started`` records entry into the authoritative write transaction.
    ``None`` means the writer failed to return evidence of its stage.
    ``lock_contended`` marks a zero-wait attempt stopped before that transaction.
    The receipt records the file identity when the platform supplies it. It
    contains hashes, paths and error classes without settings or credentials.
    """

    operation_id: str
    preimage_sha256: str
    postimage_sha256: str
    target_path: Path
    state: SettingsCommitState
    temp_fsync_confirmed: bool = False
    replace_confirmed: bool = False
    readback_confirmed: bool = False
    semantic_equal: bool = False
    directory_fsync_confirmed: bool = False
    rollback_confirmed: bool = False
    temp_cleanup_confirmed: bool = True
    preimage_exists: bool = False
    postimage_exists: bool = False
    error_code: str = ""
    error_type: str = ""
    elapsed_ms: float = 0.0
    postimage_identity: tuple[int, int, int] | None = None
    lock_release_error_type: str = ""
    expected_source_hash: str | None = None
    write_started: bool | None = False
    lock_contended: bool = False

    @property
    def committed(self) -> bool:
        return self.state is SettingsCommitState.COMMITTED

    def __bool__(self) -> bool:
        """Keep old ``if not store.save(...)`` callers fail-closed."""

        return self.committed


@dataclass(frozen=True, slots=True)
class SettingsLoadResult:
    state: SettingsLoadState
    settings: "AppSettings | None"
    source_path: Path
    source_hash: str = ""
    schema_version: int | None = None
    error_code: str = ""
    recovery_source: str = ""
    backup_hash: str = ""
    compatibility_keys: tuple[str, ...] = ()
    repair_error_code: str = ""


@dataclass(frozen=True, slots=True)
class SettingsRepairResult:
    """Outcome of a user-authorized invalid-settings repair preparation."""

    prepared: bool
    prior_state: SettingsLoadState
    source_hash: str = ""
    archived_path: Path | None = None
    error_code: str = "APP-CONFIG-001"
    archive_error_type: str = ""
    archive_readback_error_type: str = ""
    lock_release_error_type: str = ""
    source_identity: tuple[int, int, int] | None = None
    archived_identity: tuple[int, int, int] | None = None
    lock_contended: bool = False


DESKTOP_COLOR_SCHEMES = tuple(DESKTOP_PALETTE_LABELS)

LIVE_DISPLAY_SETTINGS = (
    "show_candidate_transcript", "exclude_from_capture", "reading_font_size",
    "reading_line_height", "reading_theme", "reading_layout", "desktop_color_scheme",
    *DESKTOP_TYPOGRAPHY_FIELDS, *PHONE_READER_FIELDS,
    "transcript_lines", "transcript_hold_when_scrolled", "window_shortcuts", "reading_wrap_code",
    "close_window_exits",
)
LIVE_ANSWER_SETTINGS = (
    "interviewer_final_delay_ms", "audio_recovery_buffer_seconds",
    "answer_detail_level", "answer_tone", "answer_structure",
    "answer_language_preference", "answer_project_code_languages", "answer_project_overrides", "answer_oral_duration",
)

PHONE_READER_FONT_SIZES = tuple(range(12, 29))
PHONE_READER_LINE_HEIGHTS = (116, 135, 155)
PHONE_READER_THEMES = ("system", "light", "dark")


@dataclass(frozen=True, slots=True)
class PhoneReaderPreferences:
    """Desktop-owned presentation settings shared with the active phone reader."""

    font_size: int = DEFAULT_FONT_SIZE
    line_height: int = 116
    theme: str = "system"
    show_transcripts: bool = False
    update_mode: str = "hold"
    wrap_code: bool = True

    def __post_init__(self) -> None:
        if (type(self.font_size) is not int or self.font_size not in PHONE_READER_FONT_SIZES
                or type(self.line_height) is not int or self.line_height not in PHONE_READER_LINE_HEIGHTS
                or self.theme not in PHONE_READER_THEMES or type(self.show_transcripts) is not bool
                or self.update_mode not in ("follow", "hold") or type(self.wrap_code) is not bool):
            raise ValueError("PHONE-READER-PREFERENCES-INVALID")

    @classmethod
    def from_settings(cls, settings: AppSettings) -> PhoneReaderPreferences:
        return cls(*(getattr(settings, field) for field in PHONE_READER_FIELDS))


@dataclass(slots=True)
class AppSettings:
    # Versioned persistence is written in grouped YAML.  The flat dataclass
    # fields remain temporarily as a source-compatible adapter while the UI
    # and controller are migrated to subsystem settings.
    schema_version: int = 2
    # A standing product policy: saved preferences cannot disable exclusion.
    exclude_from_capture: bool = True
    language: str = "zh_CN"
    session_text_persistence: bool = True
    save_raw_audio: bool = False
    preferred_provider: str = "deepseek_api"
    # Legacy engine identifiers are not provider selection. The active model
    # and optional standby are defined by the explicit profiles below.
    fallback_providers: tuple[str, ...] = ()
    question_auto_trigger_threshold: float = 0.80
    question_confirmation_threshold: float = 0.55
    endpoint_pause_ms: int = 800
    interviewer_final_delay_ms: int = 500
    # During a transient ASR outage, keep the native recorder open and retain
    # this many seconds of verified frames for ordered replay after reconnect.
    # Normal recognition remains streaming and does not wait for this window.
    audio_recovery_buffer_seconds: float = 10.0
    unfinished_pause_ms: int = 1200
    # Supplement bounds are shared by the ASR/session workers.  They are
    # persisted with the audio group and snapshotted at session start.
    interviewer_supplement_min_wait_ms: int = 1000
    interviewer_supplement_max_wait_ms: int = 10000
    maximum_turn_wait_ms: int = 2500
    asr_chunk_target_ms: int = 13000
    asr_chunk_max_ms: int = 20000
    asr_chunk_overlap_ms: int = 300
    # Deprecated source attribute for old trusted diagnostics. SettingsStore
    # drops saved values from retired local models and speaker profiles.
    model_directory: str = ""
    # Public searches are limited to the selected service's supported routes.
    web_research_enabled: bool = True
    web_research_provider: str = "deepseek"
    web_research_model: str = DEFAULT_DEEPSEEK_MODEL
    # Keep the long transport ceiling at 20 s.  The fast opener is a separate
    # streaming request and does not wait for this ceiling.
    web_research_timeout_seconds: float = 20.0
    web_research_max_wait_seconds: float = 3.0
    # A standing local consent avoids a modal dialog during a session.  The
    # key itself is kept in the separate local key file, never in settings.
    deepseek_external_enabled: bool = True
    # Zero means the user has disabled that reminder. The thresholds do not
    # stop primary answer or speech requests.
    cloud_usage_deepseek_request_limit: int = 0
    cloud_usage_asr_seconds_limit: int = 0
    # Only an explicit in-process request/duration guard can ask for approval.
    # Never reactivate the retired reminder switch from saved preferences.
    cloud_usage_confirm_research: bool = False
    deepseek_model: str = DEFAULT_DEEPSEEK_MODEL
    deepseek_answer_thinking_mode: str = "none"
    answer_provider_profile: dict[str, str] = field(default_factory=dict)
    backup_answer_provider_profile: dict[str, str] = field(default_factory=dict)
    additional_answer_provider_profiles: list[dict[str, str]] = field(default_factory=list)
    answer_failover_seconds: float = 8.0
    screenshot_answer_provider_profile: dict[str, str] = field(default_factory=dict)
    screenshot_follow_answer_options: bool = True
    screenshot_reasoning_effort: str = ""
    screenshot_service_tier: str = ""
    deepseek_retry_count: int = 3
    deepseek_context_history_turns: int = 4
    deepseek_spoken_summary_enabled: bool = True
    # DeepSeek does not expose a portable remaining-context API.  Keep a
    # conservative model budget locally and compact old turns before the
    # server can reject a request.  The value can be updated when the model
    # documentation changes without touching the stored conversation.
    deepseek_context_window_tokens: int = 196_608
    deepseek_context_trigger_ratio: float = 0.72
    deepseek_context_safety_tokens: int = 2_048
    answer_model: str = ""
    answer_detail_level: str = "standard"
    answer_material_strategy: str = "broad"
    semantic_retrieval_model: str = "gte"
    gte_query_character_limit: int = 0
    gte_recommendation_seconds: float = DEFAULT_GTE_RECOMMENDATION_SECONDS
    qwen_use_gpu: bool = True
    qwen_query_character_limit: int = 500
    qwen_recommendation_seconds: float = DEFAULT_QWEN_RECOMMENDATION_SECONDS
    qwen_wait_seconds: float = DEFAULT_QWEN_WAIT_SECONDS
    qwen_keep_project_indexes: bool = False
    answer_tone: str = "natural"
    answer_structure: str = "conclusion_first"
    strict_unverified_personal_facts: bool = False
    answer_language_preference: str = DEFAULT_ANSWER_LANGUAGE_PREFERENCE
    answer_project_code_languages: dict[str, str] = field(default_factory=dict)
    answer_project_overrides: dict[str, dict[str, str]] = field(default_factory=dict)
    answer_oral_duration: str = "auto"
    # This is the normal first-content deadline. The separate standby setting
    # controls switching only when a second provider has been selected.
    answer_first_delta_timeout_seconds: float = 10.0
    answer_idle_timeout_seconds: float = 10.0
    asr_enabled: bool = True
    # The candidate uses the measured cloud model and segmentation settings.
    asr_model: str = MESSAGE_MODEL
    cloud_asr_endpoint: str = ""
    cloud_asr_silence_ms: int = 800
    cloud_asr_vad_model: str = "near_meeting_16k"
    cloud_asr_context: str = ""
    cloud_asr_vocabulary: tuple[str, ...] = ()
    cloud_asr_project_vocabulary: dict[str, tuple[str, ...]] = field(default_factory=dict)
    cloud_asr_project_languages: dict[str, str] = field(default_factory=dict)
    # Cloud decoding has no local GPU warmup or CPU ASR fallback.
    asr_device: str = "cloud"
    asr_compute_type: str = "auto"
    asr_beam_size: int = 1
    asr_allow_download: bool = False
    asr_fallback_enabled: bool = False
    asr_fallback_model: str = ""
    asr_fallback_device: str = ""
    asr_fallback_compute_type: str = ""
    # Optional CPU Silero ONNX VAD.  An empty value deliberately uses the
    # deterministic local fallback chain (WebRTC, then energy VAD); the
    # application never downloads a VAD model implicitly.
    vad_model_path: str = ""
    microphone_device_id: str = ""
    candidate_microphone_enabled: bool = True
    candidate_context_mode: str = ""
    # This controls presentation only; candidate recognition and independent
    # progress processing remain owned by the pipeline when text is hidden.
    show_candidate_transcript: bool = False
    reading_font_size: int = DEFAULT_FONT_SIZE
    reading_line_height: int = 120
    desktop_color_scheme: str = "warm"
    desktop_chinese_font: str = DEFAULT_CHINESE_FONT
    desktop_english_font: str = ""
    desktop_ui_font_size: int = DEFAULT_FONT_SIZE
    close_window_exits: bool | Literal["confirm"] = False
    transcript_lines: int = 2
    transcript_hold_when_scrolled: bool = True
    reading_wrap_code: bool = True
    reading_theme: str = "system"
    reading_layout: str = "normal"
    window_shortcuts: dict[str, str] = field(default_factory=DEFAULT_WINDOW_SHORTCUTS.copy)
    phone_reader_font_size: int = DEFAULT_FONT_SIZE
    phone_reader_line_height: int = 116
    phone_reader_theme: str = "system"
    phone_reader_show_transcripts: bool = False
    phone_reader_update_mode: str = "hold"
    phone_reader_wrap_code: bool = True
    screen_capture_display_id: str = ""
    screen_capture_window_id: str = ""
    capacity_profile: str = "standard"
    diagnostic_report_retention: str = "latest_10"
    loopback_device_id: str = ""
    speaker_profile_id: str = ""
    speaker_model_path: str = ""
    speaker_model_manifest_path: str = ""
    # Loopback remains the interviewer source. The independently confirmed
    # microphone endpoint carries only the candidate's own speech.
    training_mode: str = SessionMode.REMOTE_DUAL_CHANNEL.value
    active_project_id: str = "default"
    project_pack_epoch: str = ""
    # A durable cross-file handoff intent lets startup distinguish an
    # interrupted pack switch from an unapproved settings/pack mismatch.
    pack_handoff_intent: str = ""
    # Keep the LAN page enabled across a full application restart.  The user
    # can explicitly stop it from the desktop settings; the pairing token is
    # stored separately in RuntimePaths.mobile_web_token_file.
    mobile_web_enabled: bool = False
    # An empty value preserves the effective behavior of an existing setting.
    phone_start_mode: str = ""

    @property
    def effective_phone_start_mode(self) -> str:
        if self.phone_start_mode in PHONE_START_MODES:
            return self.phone_start_mode
        if self.phone_start_mode == "" and self.mobile_web_enabled is True:
            return "auto"
        return "disabled"

    # The phone viewer waits two rendered lines, then advances at this fixed
    # rate.  The browser converts lines/sec using its current CSS line height.
    mobile_auto_scroll_speed: str = DEFAULT_AUTO_SCROLL_SPEED
    # After the startup health gates pass, open the configured training session
    # automatically. An explicit “结束本场” still ends only that session; a
    # later full restart creates a fresh configured session.
    auto_start_training: bool = False
    save_session_transcript: bool | Literal["once"] = False
    recovery_mode: str = "standard"
    guardian_max_reopens: int = 1
    heartbeat_interval_seconds: float = 1.0
    heartbeat_miss_limit: int = 3
    qwen_failure_confirm_seconds: float = 3.0
    qwen_recovery_grace_seconds: float = 5.0
    asr_switch_deadline_seconds: float = 8.0

    @property
    def effective_candidate_context_mode(self) -> str:
        if not self.candidate_microphone_enabled:
            return "off"
        if self.candidate_context_mode in CANDIDATE_CONTEXT_MODES:
            return self.candidate_context_mode
        return "participate"

    @property
    def screenshot_wire_options(self) -> dict[str, str | None]:
        follows = self.screenshot_follow_answer_options
        return {
            "screenshot_reasoning_effort": None if follows else self.screenshot_reasoning_effort,
            "screenshot_service_tier": None if follows else self.screenshot_service_tier,
        }

    def _normalize_candidate_microphone(self) -> None:
        # A legacy boolean or a current mode can explicitly close the mic.
        mode = self.effective_candidate_context_mode
        self.candidate_microphone_enabled = mode != "off"
        if self.candidate_context_mode:
            self.candidate_context_mode = mode


class SettingsStore:
    def __init__(self, paths: RuntimePaths) -> None:
        self.paths = paths
        # A settings write is useful but must never prevent the GUI from
        # starting.  Windows can temporarily deny ``os.replace`` when an
        # older instance, antivirus, or a backup/indexer still has the target
        # file open.  Callers surface this value in the status bar instead of
        # allowing a PyInstaller GUI exception dialog to appear.
        self.last_error = ""
        self.last_receipt: SettingsCommitReceipt | None = None

    @staticmethod
    def _safe_onboarding_settings() -> AppSettings:
        settings = AppSettings()
        settings.deepseek_external_enabled = False
        settings.web_research_enabled = False
        settings.auto_start_training = False
        settings.mobile_web_enabled = False
        settings.active_project_id = ""
        settings.save_raw_audio = False
        return settings

    @classmethod
    def repair_settings_defaults(cls) -> AppSettings:
        settings = cls._safe_onboarding_settings()
        settings.candidate_microphone_enabled = False
        settings.candidate_context_mode = "off"
        return settings

    @classmethod
    def _settings_from_values(cls, values: dict[str, Any]) -> AppSettings:
        settings = cls._validated_settings(values)
        settings._normalize_candidate_microphone()
        settings.training_mode = normalize_session_mode(settings.training_mode).value
        if settings.asr_model not in SUPPORTED_MODELS:
            settings.asr_model = MESSAGE_MODEL
        settings.asr_device = "cloud"
        settings.asr_compute_type = "auto"
        settings.asr_beam_size = 1
        settings.asr_allow_download = False
        settings.asr_fallback_enabled = False
        settings.asr_fallback_model = ""
        settings.asr_fallback_device = ""
        settings.asr_fallback_compute_type = ""
        settings.mobile_auto_scroll_speed = normalize_auto_scroll_speed(settings.mobile_auto_scroll_speed)
        return settings

    def initialize_first_install(
        self,
        *,
        project_id: str,
        deepseek_external_enabled: bool,
        auto_start_training: bool,
    ) -> SettingsLoadResult:
        """Persist the first authority only after explicit local choices.

        This deliberately has no provider, audio, Qwen, mobile, database or
        project-pack dependency. The caller must present and collect the
        choices locally, then separately validate/bind the chosen project
        before normal composition is admitted.
        """

        current = self.load_result()
        if current.state is not SettingsLoadState.MISSING:
            self.last_error = "[APP-CONFIG-001] 已存在设置，拒绝用首装流程覆盖。"
            return current
        normalized_project = str(project_id).strip()
        if not normalized_project or not isinstance(deepseek_external_enabled, bool) or not isinstance(auto_start_training, bool):
            self.last_error = "[APP-CONFIG-001] 首装设置缺少明确项目或授权选择。"
            return SettingsLoadResult(
                SettingsLoadState.INVALID,
                None,
                self.paths.settings_file,
                error_code="APP-CONFIG-001",
            )
        settings = self._safe_onboarding_settings()
        settings.active_project_id = normalized_project
        settings.deepseek_external_enabled = deepseek_external_enabled
        settings.auto_start_training = auto_start_training
        # Web/mobile/audio remain opt-in on later settings pages; first setup
        # cannot grant them implicitly alongside a DeepSeek choice.
        receipt = self.save(settings, expected_source_hash="")
        if not receipt:
            return SettingsLoadResult(
                SettingsLoadState.INVALID,
                None,
                self.paths.settings_file,
                error_code="APP-CONFIG-001",
            )
        result = self.load_result()
        if result.state is not SettingsLoadState.VALID:
            self.last_error = "[APP-CONFIG-001] 首装设置写入后未通过权限校验。"
        return result

    def _read_revision(self, digest: str, identity: tuple[int, int, int]) -> bytes:
        path = self.paths.settings_file
        try:
            payload = _read_bounded_yaml_bytes(path, expected_identity=identity)
            published = _settings_file_identity(path.stat(follow_symlinks=False))
        except (FileNotFoundError, _SettingsAuthorityChanged) as error:
            raise SettingsRevisionSuperseded from error
        if published != identity or sha256(payload).hexdigest() != digest:
            raise SettingsRevisionSuperseded
        return payload

    def load_revision(self, digest: str, identity: tuple[int, int, int]) -> SettingsLoadResult:
        """Parse the exact published settings revision without recovery fallback."""
        return self._parse_authoritative_settings(self.paths.settings_file, self._read_revision(digest, identity))

    def load_result(self) -> SettingsLoadResult:
        """Read settings without conflating absence, corruption and authority."""

        path = self.paths.settings_file
        try:
            path.lstat()
        except FileNotFoundError:
            self.last_error = ""
            return SettingsLoadResult(SettingsLoadState.MISSING, self._safe_onboarding_settings(), path)
        except OSError:
            code = "APP-CONFIG-PREIMAGE-READ"
            primary = SettingsLoadResult(SettingsLoadState.INVALID, None, path, error_code=code, repair_error_code=code)
        else:
            primary = self._read_authoritative_settings(path, probe_oversize=True)
        if primary.state is SettingsLoadState.VALID:
            self.last_error = ""
            return primary

        # A previous file proves its own contents, not that its grants are
        # still current.  The damaged primary may be the user's latest
        # explicit opt-out.  Restore a previous file only when every
        # permission-like switch in it is already off; otherwise require a
        # fresh choice before constructing any runtime owner.
        if primary.state is SettingsLoadState.UNSUPPORTED_SCHEMA:
            self.last_error = "[APP-CONFIG-001] 设置版本过新，请使用对应版本。"
            return primary
        backup = path.with_suffix(path.suffix + ".previous")
        try:
            backup_exists = backup.exists()
        except OSError:
            backup_exists = False
        if backup_exists:
            recovered = self._read_authoritative_settings(backup)
            if recovered.state is SettingsLoadState.VALID and recovered.settings is not None:
                old = recovered.settings
                if any((
                    old.deepseek_external_enabled,
                    old.web_research_enabled,
                    old.auto_start_training,
                    # A previous route must not revive a revoked cloud speech grant.
                    # A legacy default without an endpoint cannot open a cloud task.
                    old.asr_enabled and bool(old.cloud_asr_endpoint),
                    old.effective_phone_start_mode == "auto",
                    old.save_raw_audio,
                    old.save_session_transcript is not False,
                    old.exclude_from_capture is not True,
                    old.effective_candidate_context_mode != "off",
                )):
                    self.last_error = (
                        "[APP-CONFIG-RECOVERY-RECONFIRM] 主设置无效，上一版设置包含可能已撤回的授权；"
                        "已阻止外发与自动开始，请重新选择设置。"
                    )
                    return SettingsLoadResult(
                        SettingsLoadState.INVALID,
                        None,
                        path,
                        primary.source_hash,
                        primary.schema_version,
                        "APP-CONFIG-RECOVERY-RECONFIRM",
                        "previous_requires_reconfirmation",
                        recovered.source_hash,
                        repair_error_code=primary.repair_error_code,
                    )
                self.last_error = (
                    f"{self._repair_error_text(primary.repair_error_code)} 当前显示上一版已关闭授权的设置。"
                    if primary.repair_error_code else "[APP-CONFIG-001] 主设置无效，已从上一已知良好设置恢复且保持原授权。"
                )
                return SettingsLoadResult(
                    SettingsLoadState.VALID,
                    recovered.settings,
                    path,
                    primary.source_hash,
                    recovered.schema_version,
                    "",
                    "previous",
                    recovered.source_hash,
                    compatibility_keys=recovered.compatibility_keys,
                    repair_error_code=primary.repair_error_code,
                )

        if primary.repair_error_code:
            self.last_error = self._repair_error_text(primary.repair_error_code)
        elif primary.error_code == "APP-CONFIG-002":
            self.last_error = "[APP-CONFIG-002] 设置含重复键，已禁用联网和自动开始。"
        else:
            self.last_error = "[APP-CONFIG-001] 设置文件无效，已禁用联网和自动开始。"
        return primary

    @staticmethod
    def _repair_error_text(code: str) -> str:
        detail = {
            "APP-CONFIG-OVERSIZED": "设置文件超过 1 MiB，须先保留原设置再修复。",
            "APP-CONFIG-REPAIR-SIZE-LIMIT": "设置文件超过归档上限 8 MiB，请先在文件管理器中核对并备份原设置。",
            "APP-CONFIG-PREIMAGE-READ": "无法读取原设置或确认文件身份，请检查原设置的读取权限。",
            "APP-CONFIG-CURRENT-CHANGED": "设置已变更，请重新打开修复设置。",
        }[code]
        return f"[{code}] {detail}"

    def _read_authoritative_settings(self, path: Path, *, probe_oversize: bool = False) -> SettingsLoadResult:
        """Parse one existing authority candidate without any permissive fallback."""

        try:
            payload = _read_bounded_yaml_bytes(path)
        except _SettingsDocumentTooLarge as exc:
            if not probe_oversize:
                return SettingsLoadResult(SettingsLoadState.INVALID, None, path, error_code="APP-CONFIG-001")
            try:
                payload, _ = _read_settings_repair_bytes(path, expected_identity=exc.identity)
            except _SettingsRepairSizeLimit:
                code = "APP-CONFIG-REPAIR-SIZE-LIMIT"
            except (FileNotFoundError, _SettingsAuthorityChanged):
                code = "APP-CONFIG-CURRENT-CHANGED"
            except (OSError, _SettingsAuthorityUnreadable):
                code = "APP-CONFIG-PREIMAGE-READ"
            else:
                return self._parse_authoritative_settings(path, payload)
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, error_code=code, repair_error_code=code)
        except OSError:
            code = "APP-CONFIG-PREIMAGE-READ" if probe_oversize else ""
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, error_code=code or "APP-CONFIG-001",
                                      repair_error_code=code)
        except ValueError:
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, error_code="APP-CONFIG-001")
        return self._parse_authoritative_settings(path, payload)

    @classmethod
    def _parse_authoritative_settings(cls, path: Path, payload: bytes) -> SettingsLoadResult:
        source_hash = sha256(payload).hexdigest()
        if len(payload) > MAX_SETTINGS_BYTES:
            code = "APP-CONFIG-OVERSIZED"
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, source_hash,
                                      error_code=code, repair_error_code=code)
        try:
            raw = _decode_settings_yaml(payload.decode("utf-8"))
        except _DuplicateSettingsKey:
            return SettingsLoadResult(
                SettingsLoadState.INVALID, None, path, source_hash,
                error_code="APP-CONFIG-002",
            )
        except (UnicodeError, yaml.YAMLError, ValueError, RecursionError):
            return SettingsLoadResult(
                SettingsLoadState.INVALID,
                None,
                path,
                source_hash,
                error_code="APP-CONFIG-001",
            )

        return cls._validate_decoded_settings(path, source_hash, raw)

    @classmethod
    def _validate_decoded_settings(
        cls, path: Path, source_hash: str, raw: object, *, allow_selection_projection: bool = False,
    ) -> SettingsLoadResult:
        """Validate settings decoded once by the original reader."""
        if not isinstance(raw, dict):
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, source_hash, error_code="APP-CONFIG-001")
        schema = raw.get("schema_version", 1)
        if isinstance(schema, bool) or not isinstance(schema, int) or schema < 1:
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, source_hash, error_code="APP-CONFIG-001")
        if schema > 2:
            return SettingsLoadResult(
                SettingsLoadState.UNSUPPORTED_SCHEMA,
                None,
                path,
                source_hash,
                schema,
                "APP-CONFIG-001",
            )
        session = raw.get("session")
        # Old generation metadata can carry only the session selection. Any
        # settings it does declare still go through the usual field checks.
        selection_only = (allow_selection_projection and isinstance(session, dict)
                          and raw.keys() <= {"schema_version", "session"})
        try:
            values = session if selection_only else cls._flatten_grouped_settings(raw)
        except ValueError:
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, source_hash,
                                      schema, "APP-CONFIG-001")
        compatibility_keys = retired_configuration_keys(raw)
        missing_or_invalid = any(
            name not in values
            or (
                not isinstance(values[name], str) or not values[name].strip()
                if name == "active_project_id"
                else not isinstance(values[name], bool)
            )
            for name in _HIGH_RISK_SETTINGS_FIELDS
            if not selection_only or name in values
        )
        candidate_microphone = values.get("candidate_microphone_enabled", True)
        candidate_context = values.get("candidate_context_mode", "")
        if (missing_or_invalid or type(candidate_microphone) is not bool
                or ("asr_enabled" in values and type(values["asr_enabled"]) is not bool)
                or type(candidate_context) is not str
                or candidate_context not in ("", *CANDIDATE_CONTEXT_MODES)):
            return SettingsLoadResult(
                SettingsLoadState.INVALID,
                None,
                path,
                source_hash,
                schema,
                "APP-CONFIG-001",
                compatibility_keys=compatibility_keys,
            )
        try:
            settings = cls._settings_from_values(values)
        except (ValueError, TypeError, OverflowError):
            return SettingsLoadResult(SettingsLoadState.INVALID, None, path, source_hash,
                                      schema, 'APP-CONFIG-001')
        return SettingsLoadResult(
            SettingsLoadState.VALID,
            settings,
            path,
            source_hash,
            schema,
            compatibility_keys=compatibility_keys,
        )

    @staticmethod
    def _read_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            raw = yaml.load(_read_bounded_yaml_bytes(path).decode("utf-8"), Loader=_UniqueSettingsLoader)
        except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError):
            # A hand-edited, partially-written file must not crash startup or
            # resurrect a permissive setting.  Callers receive defaults and
            # can explicitly save a corrected file later.
            return {}
        return raw if isinstance(raw, dict) else {}

    @staticmethod
    def _payload_bytes(value: dict[str, Any]) -> bytes:
        return yaml.safe_dump(value, allow_unicode=True, sort_keys=False).encode("utf-8")

    @staticmethod
    def _sha256_bytes(payload: bytes) -> str:
        return sha256(payload).hexdigest()

    @staticmethod
    def _read_error_type(exc: BaseException) -> str:
        cause = exc.__cause__ or exc
        return "ValueError" if isinstance(cause, _SettingsDocumentTooLarge) else type(cause).__name__

    @staticmethod
    def _preimage_matches(path: Path, payload: bytes, existed: bool) -> bool:
        try:
            if existed and len(payload) > MAX_SETTINGS_BYTES:
                current, _ = _read_settings_repair_bytes(path)
                return current == payload
            return _settings_file_state(path) == (existed, payload)
        except (OSError, ValueError, _SettingsAuthorityChanged, _SettingsAuthorityUnreadable):
            return False

    @staticmethod
    def _require_authority(
        path: Path, payload: bytes, existed: bool,
        *, expected_identity: tuple[int, int, int] | None = None,
    ) -> None:
        try:
            if existed and len(payload) > MAX_SETTINGS_BYTES:
                content, _ = _read_settings_repair_bytes(path, expected_identity=expected_identity)
                current = True, content
            elif expected_identity is None:
                current = _settings_file_state(path)
            else:
                current = True, _read_bounded_yaml_bytes(path, expected_identity=expected_identity)
                if _settings_file_identity(path.stat()) != expected_identity:
                    raise _SettingsAuthorityChanged
        except FileNotFoundError as exc:
            raise _SettingsAuthorityChanged from exc
        except (OSError, ValueError) as exc:
            raise _SettingsAuthorityUnreadable from exc
        if current != (existed, payload):
            raise _SettingsAuthorityChanged

    @staticmethod
    def _require_repair_archive(path: Path, repair: SettingsRepairResult, payload: bytes) -> None:
        archive = repair.archived_path
        if (archive is None or archive.parent != path.parent
                or not archive.name.startswith(f"{path.name}.invalid-") or repair.archived_identity is None):
            raise _SettingsRepairArchiveChanged
        try:
            observed, _ = _read_settings_repair_bytes(archive, expected_identity=repair.archived_identity)
        except (OSError, ValueError, _SettingsAuthorityChanged, _SettingsAuthorityUnreadable) as exc:
            raise _SettingsRepairArchiveChanged from exc
        if observed != payload:
            raise _SettingsRepairArchiveChanged

    @staticmethod
    def _restore_preimage(
        path: Path, payload: bytes, existed: bool, *, expected_current: bytes,
        expected_identity: tuple[int, int, int] | None = None,
    ) -> bool:
        """Restore the exact preimage and prove it without trusting a flag."""

        if existed and payload == expected_current:
            SettingsStore._require_authority(path, expected_current, True, expected_identity=expected_identity)
            return True
        if not existed:
            try:
                SettingsStore._require_authority(path, expected_current, True, expected_identity=expected_identity)
                path.unlink()
                return not path.exists()
            except FileNotFoundError as exc:
                raise _SettingsAuthorityChanged from exc
            except OSError:
                return False
        temporary: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{path.name}.restore.",
                suffix=".tmp",
                dir=path.parent,
            )
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            SettingsStore._require_authority(path, expected_current, True, expected_identity=expected_identity)
            os.replace(temporary, path)
            temporary = None
            return SettingsStore._preimage_matches(path, payload, True)
        except (OSError, ValueError):
            return False
        finally:
            if temporary is not None:
                try:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                except OSError:
                    pass

    @staticmethod
    def _fsync_directory(path: Path) -> bool:
        """Best-effort directory durability proof with an explicit false path."""

        descriptor: int | None = None
        try:
            flags = os.O_RDONLY | int(getattr(os, "O_DIRECTORY", 0))
            descriptor = os.open(str(path), flags)
            os.fsync(descriptor)
            return True
        except (OSError, ValueError):
            # Windows commonly rejects opening a directory for fsync.  The
            # file-level replace/readback proof remains useful, but callers
            # must see that directory durability was not proven.
            return False
        finally:
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass

    @staticmethod
    def _receipt_for_failure(
        path: Path,
        value: dict[str, Any],
        *,
        error_code: str,
        error_type: str = "",
        started: float | None = None,
        before_write: bool = True,
        expected_source_hash: str | None = None,
        write_started: bool | None = False,
    ) -> SettingsCommitReceipt:
        preimage_exists = False
        preimage_read = False
        preimage = b""
        if before_write:
            try:
                preimage_exists = path.exists()
                preimage = _read_bounded_yaml_bytes(path) if preimage_exists else b""
                preimage_read = True
            except (OSError, ValueError):
                pass
        try:
            postimage = SettingsStore._payload_bytes(value)
        except Exception:
            postimage = b""
        preimage_hash = SettingsStore._sha256_bytes(preimage) if preimage_read else ""
        preimage_changed = (preimage_read and expected_source_hash is not None
                            and expected_source_hash != (preimage_hash if preimage_exists else ""))
        rollback_confirmed = (
            preimage_read
            and not preimage_changed
            and SettingsStore._preimage_matches(path, preimage, preimage_exists)
        )
        if preimage_changed and error_code == "APP-CONFIG-CANDIDATE-INVALID":
            error_code = "APP-CONFIG-CURRENT-CHANGED"
        state = (
            SettingsCommitState.ROLLED_BACK
            if rollback_confirmed
            else SettingsCommitState.INDETERMINATE
        )
        try:
            postimage_exists = path.exists()
        except OSError:
            postimage_exists = preimage_exists
        return SettingsCommitReceipt(
            operation_id=uuid4().hex,
            preimage_sha256=preimage_hash,
            postimage_sha256=SettingsStore._sha256_bytes(postimage),
            target_path=path,
            state=state,
            rollback_confirmed=rollback_confirmed,
            preimage_exists=preimage_exists,
            postimage_exists=postimage_exists,
            error_code=error_code,
            error_type=error_type,
            elapsed_ms=round((time.monotonic() - started) * 1000, 3) if started is not None else 0.0,
            expected_source_hash=expected_source_hash,
            write_started=write_started,
        )

    @staticmethod
    def _atomic_write(
        path: Path, value: dict[str, Any], *, expected_source_hash: str | None = None,
        settings_document: bool = False, repair: SettingsRepairResult | None = None,
        wait_for_lock: bool = True, can_write: Callable[[], bool] | None = None,
    ) -> SettingsCommitReceipt:
        """Write one settings document and return proof for every outcome."""

        started = time.monotonic()
        path = Path(path)
        receipt = None
        write_started = False
        try:
            options = {} if wait_for_lock else {"wait": False}
            with _settings_write_lock(path, **options):
                if can_write is not None and not can_write():
                    return SettingsStore._receipt_for_failure(
                        path, value, error_code="APP-CONFIG-WRITE-RETIRED", started=started,
                        expected_source_hash=expected_source_hash, write_started=False,
                    )
                write_started = True
                receipt = SettingsStore._write_with_authority(
                    path, value, expected_source_hash, settings_document, started, repair=repair,
                )
                receipt = replace(receipt, expected_source_hash=expected_source_hash, write_started=True)
        except OSError as exc:
            if receipt is not None:
                # The lock's exit cannot undo the write or substitute the
                # current file for the preimage observed by the transaction.
                return replace(receipt, lock_release_error_type=type(exc).__name__)
            failed = SettingsStore._receipt_for_failure(
                path, value,
                error_code="APP-CONFIG-ATOMIC-WRITE" if write_started else "APP-CONFIG-WRITE-LOCK",
                error_type=type(exc).__name__, started=started,
                before_write=not write_started, expected_source_hash=expected_source_hash,
                write_started=write_started,
            )
            return replace(failed, lock_contended=True) if isinstance(exc, _SettingsWriteBusy) else failed
        return receipt

    @staticmethod
    def _write_with_authority(
        path: Path, value: dict[str, Any], expected_source_hash: str | None,
        settings_document: bool, started: float, *, repair: SettingsRepairResult | None = None,
    ) -> SettingsCommitReceipt:
        operation_id = uuid4().hex
        preimage_identity = None
        try:
            if repair is None:
                preimage_exists, preimage = _settings_file_state(path)
            else:
                if (not settings_document or not repair.prepared or not expected_source_hash
                        or repair.source_hash != expected_source_hash or repair.source_identity is None):
                    raise _SettingsRepairArchiveChanged
                preimage, preimage_identity = _read_settings_repair_bytes(path, expected_identity=repair.source_identity)
                preimage_exists = True
        except (OSError, ValueError, _SettingsAuthorityChanged, _SettingsAuthorityUnreadable,
                _SettingsRepairArchiveChanged) as exc:
            preimage_exists = isinstance(exc, (_SettingsDocumentTooLarge, _SettingsRepairSizeLimit))
            if isinstance(exc, _SettingsRepairArchiveChanged):
                code = "APP-CONFIG-REPAIR-ARCHIVE-CHANGED"
            elif repair is not None and isinstance(exc, (FileNotFoundError, _SettingsAuthorityChanged)):
                code = "APP-CONFIG-CURRENT-CHANGED"
            elif isinstance(exc, _SettingsRepairSizeLimit):
                code = "APP-CONFIG-REPAIR-SIZE-LIMIT"
            else:
                code = "APP-CONFIG-PREIMAGE-READ"
            return SettingsCommitReceipt(
                operation_id=operation_id,
                preimage_sha256="",
                postimage_sha256="",
                target_path=path,
                state=SettingsCommitState.INDETERMINATE,
                preimage_exists=preimage_exists,
                postimage_exists=preimage_exists,
                error_code=code,
                error_type=SettingsStore._read_error_type(exc),
                elapsed_ms=round((time.monotonic() - started) * 1000, 3),
            )
        preimage_hash = SettingsStore._sha256_bytes(preimage)
        if expected_source_hash is not None and expected_source_hash != (preimage_hash if preimage_exists else ""):
            return SettingsCommitReceipt(
                operation_id=operation_id, preimage_sha256=preimage_hash, postimage_sha256="", target_path=path,
                state=SettingsCommitState.INDETERMINATE, preimage_exists=preimage_exists,
                postimage_exists=preimage_exists, error_code="APP-CONFIG-CURRENT-CHANGED",
                elapsed_ms=round((time.monotonic() - started) * 1000, 3),
            )
        try:
            postimage = SettingsStore._payload_bytes(value)
            if len(postimage) > MAX_SETTINGS_BYTES:
                raise ValueError("settings_document_too_large")
        except Exception as exc:
            rollback_confirmed = SettingsStore._preimage_matches(path, preimage, preimage_exists)
            return SettingsCommitReceipt(
                operation_id=operation_id,
                preimage_sha256=SettingsStore._sha256_bytes(preimage),
                postimage_sha256="",
                target_path=path,
                state=(SettingsCommitState.ROLLED_BACK if rollback_confirmed else
                       SettingsCommitState.INDETERMINATE),
                rollback_confirmed=rollback_confirmed,
                preimage_exists=preimage_exists,
                postimage_exists=preimage_exists,
                error_code="APP-CONFIG-SERIALIZE",
                error_type=type(exc).__name__,
                elapsed_ms=round((time.monotonic() - started) * 1000, 3),
            )

        temporary: str | None = None
        staged_previous: str | None = None
        temp_fsync_confirmed = False
        replace_confirmed = False
        readback_confirmed = False
        semantic_equal = False
        directory_fsync_confirmed = False
        temp_cleanup_confirmed = True
        postimage_exists = preimage_exists
        postimage_identity = None
        success = False
        failure_code = ""
        failure_type = ""

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=path.parent,
            )
            with os.fdopen(fd, "wb") as handle:
                handle.write(postimage)
                handle.flush()
                os.fsync(handle.fileno())
                temp_fsync_confirmed = True
                staged_identity = _settings_file_identity(os.fstat(handle.fileno()))
            backup = path.with_suffix(path.suffix + ".previous")
            # A malformed primary is never a replacement for the last valid
            # recovery copy. Stage a valid preimage and publish it only after
            # verification of the new primary.
            if preimage_exists and (not settings_document or (
                len(preimage) <= MAX_SETTINGS_BYTES
                and SettingsStore._parse_authoritative_settings(path, preimage).state is SettingsLoadState.VALID
            )):
                backup_fd, staged_previous = tempfile.mkstemp(
                    prefix=f".{backup.name}.", suffix=".tmp", dir=path.parent,
                )
                with os.fdopen(backup_fd, "wb") as handle:
                    handle.write(preimage)
                    handle.flush()
                    os.fsync(handle.fileno())
            if repair is not None:
                SettingsStore._require_repair_archive(path, repair, preimage)
            SettingsStore._require_authority(path, preimage, preimage_exists, expected_identity=preimage_identity)
            if not preimage_exists:
                # Both operations publish the flushed file only at a vacant name.
                try:
                    if os.name == "nt":
                        os.rename(temporary, path)
                        temporary = None
                    else:
                        os.link(temporary, path)
                except FileExistsError as exc:
                    raise _SettingsAuthorityChanged from exc
            else:
                os.replace(temporary, path)
                temporary = None
            replace_confirmed = True
            postimage_exists = True
            try:
                if temporary is not None:
                    # Removing the extra link can change the file's ctime.
                    os.unlink(temporary)
                    temporary = None
                published_identity = _settings_file_identity(path.stat())
                if staged_identity is not None and (
                    published_identity is None or staged_identity[:2] != published_identity[:2]
                ):
                    raise _SettingsAuthorityChanged
                if staged_identity is not None:
                    postimage_identity = published_identity
                readback = _read_bounded_yaml_bytes(path, expected_identity=postimage_identity)
            except FileNotFoundError as exc:
                postimage_exists = False
                raise _SettingsAuthorityChanged from exc
            except (OSError, ValueError) as exc:
                raise _SettingsAuthorityUnreadable from exc
            readback_confirmed = True
            if readback != postimage:
                raise _SettingsAuthorityChanged
            try:
                parsed = yaml.load(readback.decode("utf-8"), Loader=_UniqueSettingsLoader)
            except (UnicodeError, yaml.YAMLError, RecursionError):
                failure_code = "APP-CONFIG-READBACK-PARSE"
                raise
            semantic_equal = parsed == value
            if not semantic_equal:
                failure_code = "APP-CONFIG-SEMANTIC-MISMATCH"
                raise ValueError("readback semantic value differs")
            SettingsStore._require_authority(path, postimage, True, expected_identity=postimage_identity)
            if staged_previous is not None:
                os.replace(staged_previous, backup)
                staged_previous = None
            directory_fsync_confirmed = SettingsStore._fsync_directory(path.parent)
            success = True
        except _SettingsAuthorityChanged as exc:
            failure_code = "APP-CONFIG-CURRENT-CHANGED"
            failure_type = type(exc.__cause__).__name__ if exc.__cause__ is not None else ""
        except _SettingsAuthorityUnreadable as exc:
            failure_code = "APP-CONFIG-READBACK-UNAVAILABLE" if replace_confirmed else "APP-CONFIG-PREIMAGE-READ"
            failure_type = SettingsStore._read_error_type(exc)
        except _SettingsRepairArchiveChanged as exc:
            failure_code = "APP-CONFIG-REPAIR-ARCHIVE-CHANGED"
            failure_type = type(exc.__cause__ or exc).__name__
        except (OSError, TypeError, ValueError, yaml.YAMLError, RecursionError) as exc:
            failure_type = type(exc).__name__
            if not failure_code:
                failure_code = "APP-CONFIG-ATOMIC-WRITE"
        finally:
            for pending in (temporary, staged_previous):
                try:
                    if pending is not None and os.path.exists(pending):
                        os.unlink(pending)
                except OSError:
                    temp_cleanup_confirmed = False

        elapsed_ms = round((time.monotonic() - started) * 1000, 3)
        postimage_hash = SettingsStore._sha256_bytes(postimage)
        if success and temp_cleanup_confirmed:
            return SettingsCommitReceipt(
                operation_id=operation_id,
                preimage_sha256=preimage_hash,
                postimage_sha256=postimage_hash,
                target_path=path,
                state=SettingsCommitState.COMMITTED,
                temp_fsync_confirmed=temp_fsync_confirmed,
                replace_confirmed=replace_confirmed,
                readback_confirmed=readback_confirmed,
                semantic_equal=semantic_equal,
                directory_fsync_confirmed=directory_fsync_confirmed,
                temp_cleanup_confirmed=temp_cleanup_confirmed,
                preimage_exists=preimage_exists,
                postimage_exists=postimage_exists,
                postimage_identity=postimage_identity,
                error_code=(
                    "APP-CONFIG-DIRECTORY-DURABILITY-UNPROVEN"
                    if not directory_fsync_confirmed
                    else ""
                ),
                elapsed_ms=elapsed_ms,
            )

        if not replace_confirmed:
            # A failed publication only proves we did not replace the path.
            # Confirm the original bytes independently, and never undo a
            # known authority conflict even if a later read happens to match.
            rollback_confirmed = (
                failure_code not in {"APP-CONFIG-CURRENT-CHANGED", "APP-CONFIG-PREIMAGE-READ"}
                and SettingsStore._preimage_matches(path, preimage, preimage_exists)
            )
        elif failure_code in {"APP-CONFIG-CURRENT-CHANGED", "APP-CONFIG-READBACK-UNAVAILABLE"}:
            rollback_confirmed = False
        else:
            try:
                SettingsStore._require_authority(path, postimage, True, expected_identity=postimage_identity)
                rollback_confirmed = SettingsStore._restore_preimage(
                    path, preimage, preimage_exists, expected_current=postimage,
                    expected_identity=postimage_identity,
                )
            except _SettingsAuthorityChanged:
                rollback_confirmed = False
                failure_code = "APP-CONFIG-CURRENT-CHANGED"
            except _SettingsAuthorityUnreadable as exc:
                rollback_confirmed = False
                failure_code = "APP-CONFIG-READBACK-UNAVAILABLE"
                failure_type = SettingsStore._read_error_type(exc)
            if not rollback_confirmed and failure_code not in {
                "APP-CONFIG-CURRENT-CHANGED", "APP-CONFIG-READBACK-UNAVAILABLE",
            }:
                failure_code = "APP-CONFIG-ROLLBACK-UNCONFIRMED"
        if not temp_cleanup_confirmed and not failure_code:
            failure_code = "APP-CONFIG-TEMP-CLEANUP"
        try:
            postimage_exists = path.exists()
        except OSError:
            pass
        return SettingsCommitReceipt(
            operation_id=operation_id,
            preimage_sha256=preimage_hash,
            postimage_sha256=postimage_hash,
            target_path=path,
            state=(
                SettingsCommitState.ROLLED_BACK
                if rollback_confirmed
                else SettingsCommitState.INDETERMINATE
            ),
            temp_fsync_confirmed=temp_fsync_confirmed,
            replace_confirmed=replace_confirmed,
            readback_confirmed=readback_confirmed,
            semantic_equal=semantic_equal,
            directory_fsync_confirmed=directory_fsync_confirmed,
            rollback_confirmed=rollback_confirmed,
            temp_cleanup_confirmed=temp_cleanup_confirmed,
            preimage_exists=preimage_exists,
            postimage_exists=postimage_exists,
            error_code=failure_code or "APP-CONFIG-ATOMIC-WRITE",
            error_type=failure_type,
            elapsed_ms=elapsed_ms,
        )

    def load(self) -> AppSettings:
        result = self.load_result()
        # Compatibility callers that have not yet been migrated receive only
        # a safe local-onboarding shape.  They can never turn a damaged file
        # into an implicit DeepSeek, mobile, audio, or auto-session grant.
        return result.settings if result.settings is not None else self.repair_settings_defaults()

    def prepare_invalid_settings_repair(
        self, *, expected_source_hash: str | None = None, retain_primary: bool = False,
        wait_for_lock: bool = True, can_write: Callable[[], bool] | None = None,
    ) -> SettingsRepairResult:
        """Preserve an unsafe primary file before explicit fresh onboarding.

        This is deliberately a button-triggered operation.  It never reads
        invalid content into the UI or moves a valid primary. The desktop
        keeps the primary until the normal conditional writer replaces it.
        """

        path = self.paths.settings_file
        result = None
        entered = False
        try:
            options = {} if wait_for_lock else {"wait": False}
            with _settings_write_lock(path, **options):
                if can_write is not None and not can_write():
                    return SettingsRepairResult(False, SettingsLoadState.INVALID,
                                                error_code="APP-CONFIG-WRITE-RETIRED")
                entered = True
                result = self._prepare_repair_with_authority(path, expected_source_hash, retain_primary)
        except OSError as exc:
            if result is not None:
                # Closing the lock cannot undo the byte and identity proof
                # produced inside it, or replace an earlier archive failure.
                return replace(result, lock_release_error_type=type(exc).__name__)
            if entered:
                self.last_error = f"[APP-CONFIG-001] 设置归档尚未确认（{type(exc).__name__}）。"
                return SettingsRepairResult(False, SettingsLoadState.INVALID, archive_error_type=type(exc).__name__)
            self.last_error = f"[APP-CONFIG-WRITE-LOCK] 无法锁定设置文件（{type(exc).__name__}）。"
            return SettingsRepairResult(False, SettingsLoadState.INVALID, error_code="APP-CONFIG-WRITE-LOCK",
                                        lock_contended=isinstance(exc, _SettingsWriteBusy))
        return result

    def _prepare_repair_with_authority(
        self, path: Path, expected_source_hash: str | None, retain_primary: bool,
    ) -> SettingsRepairResult:
        try:
            source_identity = _settings_file_identity(path.lstat())
            try:
                payload = _read_bounded_yaml_bytes(path, expected_identity=source_identity)
            except _SettingsDocumentTooLarge:
                payload, source_identity = _read_settings_repair_bytes(path, expected_identity=source_identity)
        except FileNotFoundError:
            self.last_error = "[APP-CONFIG-001] 当前没有需要修复的设置文件。"
            return SettingsRepairResult(False, SettingsLoadState.MISSING)
        except (OSError, ValueError, _SettingsAuthorityChanged, _SettingsAuthorityUnreadable) as exc:
            code = "APP-CONFIG-PREIMAGE-READ"
            if isinstance(exc, _SettingsAuthorityChanged):
                code = "APP-CONFIG-CURRENT-CHANGED"
            elif isinstance(exc, _SettingsRepairSizeLimit):
                code = "APP-CONFIG-REPAIR-SIZE-LIMIT"
            self.last_error = self._repair_error_text(code)
            return SettingsRepairResult(False, SettingsLoadState.INVALID, error_code=code,
                                        archive_error_type=type(exc).__name__)
        primary = self._parse_authoritative_settings(path, payload)
        if ((retain_primary and not expected_source_hash) or
                (expected_source_hash is not None and primary.source_hash != expected_source_hash)):
            self.last_error = "[APP-CONFIG-CURRENT-CHANGED] 设置已变更，请重新打开修复设置。"
            return SettingsRepairResult(False, primary.state, primary.source_hash,
                                        error_code="APP-CONFIG-CURRENT-CHANGED")
        if primary.state not in {
            SettingsLoadState.INVALID,
            SettingsLoadState.UNSUPPORTED_SCHEMA,
        }:
            self.last_error = "[APP-CONFIG-001] 当前设置并非损坏或未来版本，拒绝覆盖。"
            return SettingsRepairResult(False, primary.state, primary.source_hash)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        digest = (primary.source_hash or "unreadable")[:16]
        archived: Path | None = None
        archive_error_type = ""
        for ordinal in range(100):
            suffix = "" if ordinal == 0 else f"-{ordinal}"
            candidate = path.with_name(f"{path.name}.invalid-{stamp}-{digest}{suffix}")
            if candidate.exists():
                continue
            identity = None if retain_primary else source_identity
            copy_flushed = False
            move_attempted = False
            try:
                if source_identity is None:
                    raise _SettingsAuthorityUnreadable
                SettingsStore._require_authority(path, payload, True, expected_identity=source_identity)
                if retain_primary:
                    with candidate.open("xb") as handle:
                        identity = _settings_file_identity(os.fstat(handle.fileno()))
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                        copy_flushed = True
                else:
                    move_attempted = True
                    if os.name == "nt":
                        # Windows rename rejects a destination claimed after exists().
                        os.rename(path, candidate)
                    else:
                        os.replace(path, candidate)
            except _SettingsAuthorityChanged:
                self.last_error = "[APP-CONFIG-CURRENT-CHANGED] 设置已变更，请重新打开修复设置。"
                return SettingsRepairResult(False, primary.state, primary.source_hash,
                                            error_code="APP-CONFIG-CURRENT-CHANGED")
            except _SettingsAuthorityUnreadable:
                self.last_error = "[APP-CONFIG-PREIMAGE-READ] 无法读取原设置，未保留副本。"
                return SettingsRepairResult(False, primary.state, primary.source_hash,
                                            error_code="APP-CONFIG-PREIMAGE-READ")
            except (OSError, ValueError) as exc:
                if retain_primary and identity is None and isinstance(exc, FileExistsError):
                    continue
                if move_attempted and isinstance(exc, FileExistsError):
                    # Only retry while the exact original still owns the source
                    # name. An ambiguous outcome still needs archive readback.
                    try:
                        self._require_authority(path, payload, True, expected_identity=identity)
                    except (_SettingsAuthorityChanged, _SettingsAuthorityUnreadable):
                        pass
                    else:
                        continue
                archive_error_type = type(exc).__name__
                if not copy_flushed and not move_attempted:
                    try:
                        observed = _settings_file_identity(candidate.lstat()) if identity is not None else None
                        if observed is not None and identity[:2] == observed[:2]:
                            candidate.unlink()
                    except OSError:
                        pass
                    self.last_error = f"[APP-CONFIG-001] 无法保留损坏设置副本（{archive_error_type}）。"
                    return SettingsRepairResult(False, primary.state, primary.source_hash,
                                                archive_error_type=archive_error_type)
            try:
                # Rename can update ctime. Match the original file ID, then
                # use the observed full identity for the bounded byte read.
                observed = _settings_file_identity(candidate.lstat())
                if identity is None or observed is None or identity[:2] != observed[:2]:
                    raise _SettingsAuthorityChanged
                SettingsStore._require_authority(candidate, payload, True, expected_identity=observed)
            except (OSError, _SettingsAuthorityChanged, _SettingsAuthorityUnreadable) as exc:
                # A failing move with its exact source still present and no
                # destination is an ordinary pre-publication failure.
                code = "APP-CONFIG-READBACK-UNAVAILABLE"
                if isinstance(exc, FileNotFoundError) and archive_error_type and move_attempted:
                    try:
                        self._require_authority(path, payload, True, expected_identity=identity)
                    except (_SettingsAuthorityChanged, _SettingsAuthorityUnreadable):
                        pass
                    else:
                        code = "APP-CONFIG-001"
                self.last_error = f"[{code}] 损坏设置副本未确认。"
                return SettingsRepairResult(
                    False, primary.state, primary.source_hash, error_code=code,
                    archive_error_type=archive_error_type,
                    archive_readback_error_type=type(exc.__cause__ or exc).__name__,
                )
            archived = candidate
            break
        if archived is None:
            self.last_error = "[APP-CONFIG-001] 无法分配损坏设置副本名称，原设置未覆盖。"
            return SettingsRepairResult(False, primary.state, primary.source_hash)
        # The legacy move starts onboarding. The copy path leaves authority
        # unchanged until the explicit repair save reads it back.
        if not retain_primary:
            try:
                path.lstat()
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.last_error = "[APP-CONFIG-READBACK-UNAVAILABLE] 设置副本已保留，原设置路径状态未确认。"
                return SettingsRepairResult(
                    False, primary.state, primary.source_hash, archived,
                    error_code="APP-CONFIG-READBACK-UNAVAILABLE", archive_error_type=archive_error_type,
                    archive_readback_error_type=type(exc).__name__,
                )
            else:
                self.last_error = "[APP-CONFIG-001] 设置副本已保留，但未进入安全首装状态。"
                return SettingsRepairResult(False, primary.state, primary.source_hash, archived,
                                            archive_error_type=archive_error_type)
        self.last_error = ""
        return SettingsRepairResult(True, primary.state, primary.source_hash, archived,
                                    archive_error_type=archive_error_type, source_identity=source_identity,
                                    archived_identity=observed)

    @staticmethod
    def _copy_settings_values(source: AppSettings, target: AppSettings) -> None:
        for item in dataclass_fields(AppSettings):
            setattr(target, item.name, getattr(source, item.name))

    @staticmethod
    def _receipt_error_text(receipt: SettingsCommitReceipt) -> str:
        code = receipt.error_code or "APP-CONFIG-COMMIT-UNKNOWN"
        message = ""
        if code == "APP-CONFIG-CURRENT-CHANGED":
            message = f"当前设置文件已变更，请重新核对后再保存（{code}）。"
        elif code == "APP-CONFIG-REPAIR-ARCHIVE-CHANGED":
            message = f"无法确认损坏设置的归档，请重新打开修复设置（{code}）。"
        elif receipt.state is SettingsCommitState.ROLLED_BACK:
            disposition = "原设置已恢复" if receipt.replace_confirmed else "已核对原设置保持原样"
            message = f"设置暂未保存，{disposition}（{code}）。"
        elif receipt.state is SettingsCommitState.INDETERMINATE:
            message = f"设置保存状态未确认（{code}），需要重新核对后再继续。"
        elif code == "APP-CONFIG-DIRECTORY-DURABILITY-UNPROVEN":
            message = "设置文件已写入并读回验证，但当前系统未能证明目录 durability。"
        if receipt.lock_release_error_type:
            if receipt.committed and not message:
                message = "设置文件已写入并读回验证。"
            message += f"写入锁释放未确认（{receipt.lock_release_error_type}）。"
        return message

    def save(
        self, settings: AppSettings, *, expected_source_hash: str | None = None,
        repair: SettingsRepairResult | None = None, wait_for_lock: bool = True,
        can_write: Callable[[], bool] | None = None,
    ) -> SettingsCommitReceipt:
        """Persist settings, binding repair to its archive and checking admission under the write lock."""

        # Normalisation is performed on a detached candidate.  A failed write
        # must not leave the live controller pointing at values that never
        # became file authority.
        candidate = copy(settings)
        try:
            # Reject an unsupported mode before any replacement is visible;
            # readback rollback must not be its first validation boundary.
            if (type(candidate.deepseek_answer_thinking_mode) is not str
                    or candidate.deepseek_answer_thinking_mode not in ("none", "low")):
                raise ValueError("DEEPSEEK-ANSWER-THINKING-MODE")
            AnswerExpressionPreferences.from_settings(candidate)
            whole_buffer_seconds(candidate.audio_recovery_buffer_seconds)
            _validate_cloud_usage_limits(
                candidate.cloud_usage_deepseek_request_limit, candidate.cloud_usage_asr_seconds_limit,
                candidate.cloud_usage_confirm_research,
            )
            candidate.answer_project_code_languages = self._project_code_languages(
                candidate.answer_project_code_languages)
            if type(candidate.exclude_from_capture) is not bool:
                raise ValueError("capture protection preference must be boolean")
            if (type(candidate.candidate_microphone_enabled) is not bool
                    or type(candidate.show_candidate_transcript) is not bool):
                raise ValueError("candidate microphone preferences must be boolean")
            if (type(candidate.candidate_context_mode) is not str
                    or candidate.candidate_context_mode not in ("", *CANDIDATE_CONTEXT_MODES)):
                raise ValueError("candidate context mode invalid")
            candidate._normalize_candidate_microphone()
            if candidate.recovery_mode not in RECOVERY_MODES:
                raise ValueError("RECOVERY-MODE-INVALID")
            if candidate.phone_start_mode not in ("", *PHONE_START_MODES):
                raise ValueError("PHONE-START-MODE-INVALID")
            if candidate.phone_start_mode == "" and type(candidate.mobile_web_enabled) is not bool:
                raise ValueError("legacy mobile startup permission must be boolean")
            PhoneReaderPreferences.from_settings(candidate)
            # Persist only supported session topologies.  This also upgrades an
            # old grouped/flat settings file the next time the user saves it.
            candidate.training_mode = normalize_session_mode(candidate.training_mode).value
            # Keep the persisted configuration aligned with the one-provider
            # product boundary even if an older caller still writes legacy ASR
            # values directly.
            if candidate.asr_model not in SUPPORTED_MODELS:
                candidate.asr_model = MESSAGE_MODEL
            candidate.asr_device = "cloud"
            if (type(candidate.interviewer_final_delay_ms) is not int
                    or candidate.interviewer_final_delay_ms not in range(100, 10001, 100)):
                raise ValueError("Invalid interviewer final delay")
            if (type(candidate.unfinished_pause_ms) is not int
                    or candidate.unfinished_pause_ms not in range(200, 5001, 100)):
                raise ValueError("Invalid unfinished pause")
            if (type(candidate.interviewer_supplement_min_wait_ms) is not int
                    or candidate.interviewer_supplement_min_wait_ms not in range(1000, 10001, 100)
                    or type(candidate.interviewer_supplement_max_wait_ms) is not int
                    or candidate.interviewer_supplement_max_wait_ms not in range(1000, 10001, 100)
                    or candidate.interviewer_supplement_min_wait_ms > candidate.interviewer_supplement_max_wait_ms):
                raise ValueError("Invalid interviewer supplement window")
            asr_options = dict(model=candidate.asr_model, silence_ms=candidate.cloud_asr_silence_ms,
                               vad_model=candidate.cloud_asr_vad_model, context=candidate.cloud_asr_context,
                               vocabulary=tuple((term, 3) for term in candidate.cloud_asr_vocabulary))
            if candidate.cloud_asr_endpoint == "":
                CloudAsrConfig.validate_options(**asr_options)
            else:
                CloudAsrConfig(candidate.cloud_asr_endpoint, **asr_options)
            candidate.cloud_asr_project_vocabulary = self._project_vocabulary(
                candidate.cloud_asr_project_vocabulary)
            candidate.asr_compute_type = "auto"
            candidate.asr_beam_size = 1
            candidate.asr_allow_download = False
            candidate.asr_fallback_enabled = False
            candidate.asr_fallback_model = ""
            candidate.asr_fallback_device = ""
            candidate.asr_fallback_compute_type = ""
            candidate.mobile_auto_scroll_speed = normalize_auto_scroll_speed(
                candidate.mobile_auto_scroll_speed, strict=True
            )
            value = self._grouped_settings(candidate)
            decoded = self._validate_decoded_settings(self.paths.settings_file, "", value)
            normalized = decoded.settings
            if decoded.state is not SettingsLoadState.VALID or normalized is None:
                raise ValueError("canonical settings document invalid")
            projected = self._grouped_settings(normalized)
            # Legacy reads can fall back to defaults. A new write must prove
            # the values it requests are the values the runtime will read.
            if not _settings_projection_matches(value, projected):
                raise ValueError("canonical settings values differ on reload")
            value = projected
        except Exception as exc:
            receipt = self._receipt_for_failure(
                self.paths.settings_file,
                {},
                error_code="APP-CONFIG-CANDIDATE-INVALID",
                error_type=type(exc).__name__,
                expected_source_hash=expected_source_hash,
            )
            self.last_receipt = receipt
            self.last_error = self._receipt_error_text(receipt)
            return receipt

        try:
            options = {} if wait_for_lock else {"wait_for_lock": False}
            if can_write is not None:
                options["can_write"] = can_write
            receipt = self._atomic_write(self.paths.settings_file, value,
                                          expected_source_hash=expected_source_hash, settings_document=True,
                                          repair=repair, **options)
        except Exception as exc:  # noqa: BLE001 - the receipt is the boundary
            receipt = self._receipt_for_failure(
                self.paths.settings_file,
                value,
                error_code="APP-CONFIG-ATOMIC-WRITE",
                error_type=type(exc).__name__,
                before_write=False, expected_source_hash=expected_source_hash, write_started=None,
            )
        if not isinstance(receipt, SettingsCommitReceipt):
            # A third-party/test seam that returns a bare boolean is not proof
            # of a durable commit.  Preserve the fail-closed contract rather
            # than treating truthiness as readback evidence.
            receipt = self._receipt_for_failure(
                self.paths.settings_file,
                value,
                error_code="APP-CONFIG-RECEIPT-MISSING",
                error_type=type(receipt).__name__,
                before_write=False, expected_source_hash=expected_source_hash, write_started=None,
            )
        self.last_receipt = receipt
        if receipt.committed:
            self._copy_settings_values(normalized, settings)
            self.last_error = self._receipt_error_text(receipt)
        else:
            self.last_error = self._receipt_error_text(receipt)
        return receipt

    def load_consent(self) -> ConsentRecord:
        values = self._read_yaml(self.paths.consent_file)
        accepted_at = values.get("accepted_at")
        try:
            parsed = datetime.fromisoformat(accepted_at) if isinstance(accepted_at, str) else None
        except ValueError:
            parsed = None
        statement_version = (
            values["statement_version"]
            if isinstance(values.get("statement_version"), str)
            else ""
        )
        # Consent is tied to the exact displayed statement and to a recorded
        # acceptance time.  A stale declaration, a hand-edited truthy value,
        # or a partial write must prompt again rather than silently enabling
        # recording/network-adjacent capabilities on startup.
        accepted = (
            values.get("accepted") is True
            and statement_version == CONSENT_VERSION
            and parsed is not None
        )
        return ConsentRecord(
            accepted=accepted,
            statement_version=statement_version if accepted else "",
            accepted_at=parsed,
        )

    @staticmethod
    def _project_vocabulary(value: object) -> dict[str, tuple[str, ...]]:
        """Validate bounded project-owned edits, without sharing mutable maps."""
        if not isinstance(value, dict) or len(value) > MAX_REGISTERED_PROJECTS:
            raise ValueError('ASR-HOTWORDS-CONFIG')
        result = {}
        for project_id, terms in value.items():
            if (not isinstance(project_id, str) or not project_id.strip()
                    or len(project_id) > 128 or not isinstance(terms, (list, tuple))
                    or len(terms) > 64):
                raise ValueError('ASR-HOTWORDS-CONFIG')
            normalized = []
            for term in terms:
                if (not isinstance(term, str) or not 1 < len(term.strip()) <= 32
                        or any(char in term for char in ('\n', '\r', '@', '\ufffd'))):
                    raise ValueError('ASR-HOTWORDS-TERM')
                if term.strip() not in normalized:
                    normalized.append(term.strip())
            result[project_id] = tuple(normalized)
        return result

    @staticmethod
    def _preference_project_id(project_id: object) -> bool:
        return (is_portable_project_id(project_id)
                or isinstance(project_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", project_id) is not None)

    @staticmethod
    def _project_code_languages(value: Any) -> dict[str, str]:
        # Existing preference keys need no path access. Keep accepting their
        # original grammar alongside all project IDs admitted by portable import.
        if (type(value) is not dict or len(value) > MAX_REGISTERED_PROJECTS or any(
            not SettingsStore._preference_project_id(project_id)
            or not is_answer_code_language(language)
            for project_id, language in value.items()
        )):
            raise ValueError("ANSWER-PROJECT-CODE-LANGUAGE-INVALID")
        return dict(value)

    @staticmethod
    def _project_answer_overrides(value: object) -> dict[str, dict[str, str]]:
        if not isinstance(value, dict) or len(value) > MAX_REGISTERED_PROJECTS:
            raise ValueError("ANSWER-PROJECT-PREFERENCES")
        normalized = {}
        for project, overrides in value.items():
            if not SettingsStore._preference_project_id(project) or not isinstance(overrides, dict):
                raise ValueError("ANSWER-PROJECT-PREFERENCES")
            if any(key not in ANSWER_PROJECT_OVERRIDE_CHOICES or item not in ANSWER_PROJECT_OVERRIDE_CHOICES[key]
                   for key, item in overrides.items()):
                raise ValueError("ANSWER-PROJECT-PREFERENCES")
            if overrides:
                normalized[project] = dict(overrides)
        return normalized

    @staticmethod
    def _validated_settings(values: dict[str, Any]) -> AppSettings:
        """Deserialize user-editable YAML using strict, fail-closed types.

        YAML is not a trusted configuration API.  In particular, bool is an
        ``int`` subclass, numeric strings silently coerce in many callers, and
        NaN/Infinity defeat ordinary range comparisons.  Invalid values fall
        back to the dataclass default instead of accidentally enabling audio,
        network, consent-adjacent behaviour, or an unbounded timeout.
        """

        defaults = AppSettings()
        _validate_cloud_usage_limits(
            values.get("cloud_usage_deepseek_request_limit", defaults.cloud_usage_deepseek_request_limit),
            values.get("cloud_usage_asr_seconds_limit", defaults.cloud_usage_asr_seconds_limit),
            values.get("cloud_usage_confirm_research", defaults.cloud_usage_confirm_research),
        )
        thinking_mode = values.get("deepseek_answer_thinking_mode", defaults.deepseek_answer_thinking_mode)
        if type(thinking_mode) is not str or thinking_mode not in ("none", "low"):
            raise ValueError("DEEPSEEK-ANSWER-THINKING-MODE")
        if values.get("recovery_mode", defaults.recovery_mode) not in RECOVERY_MODES:
            raise ValueError("RECOVERY-MODE-INVALID")
        if values.get("phone_start_mode", defaults.phone_start_mode) not in ("", *PHONE_START_MODES):
            raise ValueError("PHONE-START-MODE-INVALID")
        PhoneReaderPreferences(*(values.get(field, getattr(defaults, field)) for field in PHONE_READER_FIELDS))
        accepted: dict[str, Any] = {}
        named_choices = {
            "desktop_chinese_font": DESKTOP_CHINESE_FONTS,
            "desktop_english_font": DESKTOP_ENGLISH_FONTS,
            "desktop_ui_font_size": DESKTOP_UI_FONT_SIZES,
            "answer_oral_duration": ANSWER_ORAL_DURATIONS,
            "answer_material_strategy": ("local", "broad", "full_pack"),
            "semantic_retrieval_model": ("gte", "qwen4b"),
            "gte_query_character_limit": (0, *SEMANTIC_QUERY_CHARACTER_LIMITS),
            "qwen_query_character_limit": QWEN_QUERY_CHARACTER_LIMITS,
            "transcript_lines": (2, 4),
            "capacity_profile": ("large", "standard", "balanced", "compact"),
            "diagnostic_report_retention": ("latest_10", "days_30"),
        }
        ranges: dict[str, tuple[float, float]] = {
            # Older desktop settings may use custom sizes outside the current
            # presets. Bound the values reaching Qt without snapping to a preset.
            "reading_font_size": (1, 256),
            "reading_line_height": (1, 400),
            "question_auto_trigger_threshold": (0.0, 1.0),
            "question_confirmation_threshold": (0.0, 1.0),
            "endpoint_pause_ms": (0, 600_000),
            "unfinished_pause_ms": (200, 5_000),
            "interviewer_supplement_min_wait_ms": (1_000, 10_000),
            "interviewer_supplement_max_wait_ms": (1_000, 10_000),
            "cloud_asr_silence_ms": (200, 6000),
            "maximum_turn_wait_ms": (0, 600_000),
            "asr_chunk_target_ms": (1, 600_000),
            "asr_chunk_max_ms": (1, 600_000),
            "asr_chunk_overlap_ms": (0, 600_000),
            "cloud_usage_deepseek_request_limit": (0, MAX_CLOUD_USAGE_LIMIT),
            "cloud_usage_asr_seconds_limit": (0, MAX_CLOUD_USAGE_LIMIT),
            "web_research_timeout_seconds": (0.0, 3_600.0),
            "web_research_max_wait_seconds": (0.0, 60.0),
            "deepseek_retry_count": (0, 3),
            "deepseek_context_history_turns": (0, 4),
            "guardian_max_reopens": (0, 5),
            "deepseek_context_window_tokens": (4_096, 196_608),
            "deepseek_context_trigger_ratio": (0.0, 0.95),
            "deepseek_context_safety_tokens": (0, 65_536),
            # A configured foreground first-content deadline below five
            # seconds would violate the public latency contract; callers that
            # need faster deterministic unit tests set the controller field
            # directly after loading validated production settings.
            "answer_first_delta_timeout_seconds": (5.0, 180.0),
            "answer_idle_timeout_seconds": (0.01, 180.0),
            "heartbeat_interval_seconds": (0.05, 60.0),
            "heartbeat_miss_limit": (1, 100),
            "qwen_failure_confirm_seconds": (0.05, 300.0),
            "qwen_recovery_grace_seconds": (0.05, 300.0),
            "gte_recommendation_seconds": (0.1, 60.0),
            "qwen_recommendation_seconds": (0.1, 60.0),
            "qwen_wait_seconds": (0.1, 60.0),
            "asr_switch_deadline_seconds": (0.05, 300.0),
        }
        for name, default in ((name, getattr(defaults, name)) for name in AppSettings.__dataclass_fields__):
            if name == "cloud_usage_confirm_research":
                continue
            value = values.get(name, default)
            if name == 'cloud_asr_project_vocabulary':
                # A malformed per-project authority must not silently become a
                # global vocabulary or a truncated, apparently saved word list.
                accepted[name] = SettingsStore._project_vocabulary(value)
                continue
            if name == "answer_project_code_languages":
                accepted[name] = SettingsStore._project_code_languages(value)
                continue
            if name == "answer_project_overrides":
                accepted[name] = SettingsStore._project_answer_overrides(value)
                continue
            if name == "window_shortcuts":
                accepted[name] = normalize_window_shortcuts(value)
                continue
            if name in ("screenshot_reasoning_effort", "screenshot_service_tier"):
                code = "ANSWER-SERVICE-EFFORT" if name == "screenshot_reasoning_effort" else "ANSWER-SERVICE-TIER"
                accepted[name] = normalize_service_option(value, code=code)
                continue
            if name in ("answer_provider_profile", "backup_answer_provider_profile", "screenshot_answer_provider_profile"):
                accepted[name] = normalize_answer_profile(value)
                continue
            if name == "additional_answer_provider_profiles":
                accepted[name] = normalize_additional_profiles(value)
                continue
            if name == "answer_failover_seconds":
                if type(value) not in (int, float) or not 0.1 <= value <= 60 or round(value, 1) != value:
                    raise ValueError("ANSWER-FAILOVER-SECONDS")
                accepted[name] = float(value)
                continue
            if name == "audio_recovery_buffer_seconds":
                # Only previously valid whole-second values can be migrated.
                # Reading a legacy document never rewrites the file.
                try:
                    accepted[name] = float(whole_buffer_seconds(value, legacy=True))
                except ValueError as exc:
                    raise ValueError("AUDIO-RECOVERY-BUFFER-SECONDS") from exc
                continue
            if name == "cloud_asr_project_languages":
                if (not isinstance(value, dict) or len(value) > MAX_REGISTERED_PROJECTS
                        or any(not SettingsStore._preference_project_id(key) or mode not in ("zh_en", "zh", "en")
                               for key, mode in value.items())):
                    raise ValueError("ASR-PROJECT-LANGUAGES")
                accepted[name] = dict(value)
                continue
            if name in named_choices:
                if type(value) is not type(default) or value not in named_choices[name]:
                    raise ValueError(f"Unsupported settings value for {name}")
                accepted[name] = value
                continue
            # Preserve the two existing YAML booleans exactly. Unknown strings,
            # numbers and wrong-mode values must not enable an exit or export.
            if ((name == "save_session_transcript" and value == "once")
                    or (name == "close_window_exits" and value == "confirm")):
                accepted[name] = value
                continue
            if isinstance(default, bool):
                if isinstance(value, bool):
                    accepted[name] = value
                continue
            if isinstance(default, int):
                if name == "interviewer_final_delay_ms":
                    if type(value) is int and value in range(100, 10001, 100):
                        accepted[name] = value
                    continue
                if name in ("unfinished_pause_ms", "interviewer_supplement_min_wait_ms",
                            "interviewer_supplement_max_wait_ms"):
                    step = 100
                    low, high = ranges[name]
                    if type(value) is int and value % step == 0 and low <= value <= high:
                        accepted[name] = value
                    continue
                if isinstance(value, int) and not isinstance(value, bool):
                    low, high = ranges.get(name, (-2**31, 2**31 - 1))
                    if low <= value <= high:
                        accepted[name] = value
                continue
            if isinstance(default, float):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric = float(value)
                    low, high = ranges.get(name, (-1e100, 1e100))
                    if math.isfinite(numeric) and low <= numeric <= high:
                        accepted[name] = numeric
                continue
            if isinstance(default, str):
                if isinstance(value, str) and len(value) <= 4096:
                    if name == "reading_theme" and value not in ("system", "light", "dark"):
                        continue
                    if name == "reading_layout" and value not in ("normal", "compact", "top", "answer"):
                        continue
                    if name == "desktop_color_scheme":
                        value = current_desktop_scheme(value)
                        if value not in DESKTOP_COLOR_SCHEMES:
                            continue
                    accepted[name] = value
                continue
            if isinstance(default, tuple):
                if isinstance(value, (tuple, list)) and all(isinstance(item, str) for item in value):
                    accepted[name] = tuple(value)
        settings = AppSettings(**accepted)
        if settings.interviewer_supplement_min_wait_ms > settings.interviewer_supplement_max_wait_ms:
            raise ValueError("INTERVIEWER-SUPPLEMENT-WINDOW")
        if settings.backup_answer_provider_profile:
            primary = primary_answer_profile(settings)
            backup = settings.backup_answer_provider_profile
            if route_identity(primary) == route_identity(backup):
                # A duplicate hand-edited standby would issue a second billable
                # request to the same service even though the picker disallows it.
                raise ValueError("ANSWER-SERVICE-DUPLICATE")
        # Missing legacy fields keep defaults. Explicit invalid values must
        # never silently become persisted prompt instructions.
        AnswerExpressionPreferences(
            detail_level=values.get("answer_detail_level", defaults.answer_detail_level),
            tone=values.get("answer_tone", defaults.answer_tone),
            structure=values.get("answer_structure", defaults.answer_structure),
            language_preference=values.get("answer_language_preference", defaults.answer_language_preference),
        )
        # Cross-field constraints must also be fail-closed; an overlap larger
        # than its chunk is never meaningful for the ASR pipeline.
        if settings.asr_chunk_overlap_ms >= settings.asr_chunk_max_ms:
            settings.asr_chunk_overlap_ms = min(
                defaults.asr_chunk_overlap_ms, settings.asr_chunk_max_ms - 1,
            )
        if settings.asr_chunk_target_ms > settings.asr_chunk_max_ms:
            settings.asr_chunk_target_ms = min(
                defaults.asr_chunk_target_ms, settings.asr_chunk_max_ms,
            )
        return settings

    def save_consent(self, accepted: bool) -> ConsentRecord:
        # The public storage boundary must be strict too: callers written in
        # Python can bypass UI typing and pass a truthy string or integer.
        # Only an explicit ``True`` is capable of persisting consent.
        accepted = accepted is True
        record = ConsentRecord(
            accepted=accepted,
            statement_version=CONSENT_VERSION,
            accepted_at=datetime.now(UTC) if accepted else None,
        )
        value = {
            "accepted": record.accepted,
            "statement_version": record.statement_version,
            "accepted_at": record.accepted_at.isoformat() if record.accepted_at else None,
            "statement": CONSENT_STATEMENT,
        }
        try:
            receipt = self._atomic_write(self.paths.consent_file, value)
        except Exception as exc:  # noqa: BLE001 - expose only receipt metadata
            receipt = self._receipt_for_failure(
                self.paths.consent_file,
                value,
                error_code="APP-CONFIG-CONSENT-WRITE",
                error_type=type(exc).__name__,
            )
        if not isinstance(receipt, SettingsCommitReceipt):
            receipt = self._receipt_for_failure(
                self.paths.consent_file,
                value,
                error_code="APP-CONFIG-CONSENT-RECEIPT-MISSING",
                error_type=type(receipt).__name__,
            )
        self.last_receipt = receipt
        if receipt.committed:
            self.last_error = self._receipt_error_text(receipt)
            return record
        self.last_error = (
            f"用途确认暂未保存（{receipt.error_code or 'APP-CONFIG-CONSENT-COMMIT-UNKNOWN'}），"
            "本次运行不会把它当作已授权。"
        )
        return ConsentRecord(False, "", None)

    @staticmethod
    def _flatten_grouped_settings(raw: dict[str, Any]) -> dict[str, Any]:
        """Decode legacy layout through the centralized compatibility boundary."""
        values = flatten_grouped_settings(
            raw, default_asr_model=MESSAGE_MODEL,
            auto_scroll_speed=DEFAULT_AUTO_SCROLL_SPEED,
        )
        # Keep omitted legacy switches compatible. A malformed ASR group or
        # conflicting flat/grouped spellings must never default a refusal to True.
        asr = raw.get("asr", {})
        if (not isinstance(asr, dict) or any(
                name in owner and owner[name] is not values.get("asr_enabled", True)
                for owner, name in ((raw, "asr_enabled"), (asr, "enabled"), (asr, "asr_enabled")))):
            raise ValueError("ASR-ENABLED-INVALID")
        return values

    @staticmethod
    def _grouped_settings(settings: AppSettings) -> dict[str, Any]:
        """Write only supported v2 groups; legacy provider knobs disappear."""

        return {
            "schema_version": 2,
            "exclude_from_capture": settings.exclude_from_capture,
            "audio": {
                "language": settings.language,
                "session_text_persistence": settings.session_text_persistence,
                "save_raw_audio": settings.save_raw_audio,
                "training_mode": settings.training_mode,
                "microphone_device_id": settings.microphone_device_id,
                "candidate_microphone_enabled": settings.candidate_microphone_enabled,
                "candidate_context_mode": settings.candidate_context_mode,
                "show_candidate_transcript": settings.show_candidate_transcript,
                "loopback_device_id": settings.loopback_device_id,
                "endpoint_pause_ms": settings.endpoint_pause_ms,
                "interviewer_final_delay_ms": settings.interviewer_final_delay_ms,
                "audio_recovery_buffer_seconds": settings.audio_recovery_buffer_seconds,
                "unfinished_pause_ms": settings.unfinished_pause_ms,
                "interviewer_supplement_min_wait_ms": settings.interviewer_supplement_min_wait_ms,
                "interviewer_supplement_max_wait_ms": settings.interviewer_supplement_max_wait_ms,
                "maximum_turn_wait_ms": settings.maximum_turn_wait_ms,
                "asr_chunk_target_ms": settings.asr_chunk_target_ms,
                "asr_chunk_max_ms": settings.asr_chunk_max_ms,
                "asr_chunk_overlap_ms": settings.asr_chunk_overlap_ms,
                "question_auto_trigger_threshold": settings.question_auto_trigger_threshold,
                "question_confirmation_threshold": settings.question_confirmation_threshold,
            },
            "asr": {
                "enabled": settings.asr_enabled,
                "primary_model": settings.asr_model,
                "device": "cloud",
                "cloud_endpoint": settings.cloud_asr_endpoint,
                "cloud_silence_ms": settings.cloud_asr_silence_ms,
                "cloud_vad_model": settings.cloud_asr_vad_model,
                "cloud_context": settings.cloud_asr_context,
                "cloud_vocabulary": list(settings.cloud_asr_vocabulary),
                "cloud_project_vocabulary": {key: list(terms) for key, terms in
                    settings.cloud_asr_project_vocabulary.items()},
                "cloud_project_languages": settings.cloud_asr_project_languages,
            },
            "answer": {
                "provider": "deepseek_api",
                "web_research_enabled": settings.web_research_enabled,
                "web_research_provider": "deepseek",
                "web_research_model": settings.deepseek_model,
                "web_research_timeout_seconds": settings.web_research_timeout_seconds,
                "web_research_max_wait_seconds": settings.web_research_max_wait_seconds,
                "deepseek_external_enabled": settings.deepseek_external_enabled,
                "deepseek_model": settings.deepseek_model,
                "deepseek_answer_thinking_mode": settings.deepseek_answer_thinking_mode,
                "answer_provider_profile": normalize_answer_profile(settings.answer_provider_profile),
                "backup_answer_provider_profile": normalize_answer_profile(settings.backup_answer_provider_profile),
                "additional_answer_provider_profiles": normalize_additional_profiles(
                    settings.additional_answer_provider_profiles),
                "answer_failover_seconds": settings.answer_failover_seconds,
                "screenshot_answer_provider_profile": normalize_answer_profile(settings.screenshot_answer_provider_profile),
                "screenshot_follow_answer_options": settings.screenshot_follow_answer_options,
                "screenshot_reasoning_effort": normalize_service_option(
                    settings.screenshot_reasoning_effort, code="ANSWER-SERVICE-EFFORT"),
                "screenshot_service_tier": normalize_service_option(
                    settings.screenshot_service_tier, code="ANSWER-SERVICE-TIER"),
                "deepseek_retry_count": settings.deepseek_retry_count,
                "deepseek_context_history_turns": settings.deepseek_context_history_turns,
                "deepseek_spoken_summary_enabled": settings.deepseek_spoken_summary_enabled,
                "deepseek_context_window_tokens": settings.deepseek_context_window_tokens,
                "deepseek_context_trigger_ratio": settings.deepseek_context_trigger_ratio,
                "deepseek_context_safety_tokens": settings.deepseek_context_safety_tokens,
                "answer_model": settings.answer_model,
                "answer_detail_level": settings.answer_detail_level,
                "answer_material_strategy": settings.answer_material_strategy,
                "semantic_retrieval_model": settings.semantic_retrieval_model,
                "gte_query_character_limit": settings.gte_query_character_limit,
                "gte_recommendation_seconds": settings.gte_recommendation_seconds,
                "qwen_use_gpu": settings.qwen_use_gpu,
                "qwen_query_character_limit": settings.qwen_query_character_limit,
                "qwen_recommendation_seconds": settings.qwen_recommendation_seconds,
                "qwen_wait_seconds": settings.qwen_wait_seconds,
                "qwen_keep_project_indexes": settings.qwen_keep_project_indexes,
                "answer_tone": settings.answer_tone,
                "answer_structure": settings.answer_structure,
                "strict_unverified_personal_facts": settings.strict_unverified_personal_facts,
                "answer_language_preference": settings.answer_language_preference,
                "answer_project_code_languages": dict(settings.answer_project_code_languages),
                "answer_project_overrides": SettingsStore._project_answer_overrides(settings.answer_project_overrides),
                "answer_oral_duration": settings.answer_oral_duration,
                "answer_first_delta_timeout_seconds": settings.answer_first_delta_timeout_seconds,
                "answer_idle_timeout_seconds": settings.answer_idle_timeout_seconds,
            },
            "session": {
                "active_project_id": settings.active_project_id,
                "project_pack_epoch": settings.project_pack_epoch,
                "pack_handoff_intent": settings.pack_handoff_intent,
                "auto_start_training": settings.auto_start_training,
                "save_session_transcript": settings.save_session_transcript,
            },
            "cloud_usage": {
                "deepseek_request_limit": settings.cloud_usage_deepseek_request_limit,
                "asr_seconds_limit": settings.cloud_usage_asr_seconds_limit,
            },
            "display": {
                "desktop_color_scheme": settings.desktop_color_scheme,
                "close_window_exits": settings.close_window_exits,
                **{field: getattr(settings, field) for field in DESKTOP_TYPOGRAPHY_FIELDS},
                "reading_font_size": settings.reading_font_size,
                "reading_line_height": settings.reading_line_height,
                "reading_theme": settings.reading_theme,
                "reading_layout": settings.reading_layout,
                "screen_capture_display_id": settings.screen_capture_display_id,
                "screen_capture_window_id": settings.screen_capture_window_id,
                "transcript_lines": settings.transcript_lines,
                "transcript_hold_when_scrolled": settings.transcript_hold_when_scrolled,
                "reading_wrap_code": settings.reading_wrap_code,
                "window_shortcuts": normalize_window_shortcuts(settings.window_shortcuts),
            },
            "diagnostics": {"report_retention": settings.diagnostic_report_retention},
            "capacity": {"profile": settings.capacity_profile},
            "mobile": {
                "enabled": settings.effective_phone_start_mode == "auto",
                "start_mode": settings.phone_start_mode,
                "auto_scroll_speed": settings.mobile_auto_scroll_speed,
                **{field: getattr(settings, field) for field in PHONE_READER_FIELDS},
            },
            "recovery": {
                "recovery_mode": settings.recovery_mode,
                "guardian_max_reopens": settings.guardian_max_reopens,
                "heartbeat_interval_seconds": settings.heartbeat_interval_seconds,
                "heartbeat_miss_limit": settings.heartbeat_miss_limit,
            },
        }
