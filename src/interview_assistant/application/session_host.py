"""Actual disposable worker-process entry, with no session SQL or GUI imports."""

from __future__ import annotations

from .. import _course as course

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property, partial
from hashlib import sha256
from time import monotonic
from traceback import walk_tb
from urllib.parse import quote
from uuid import uuid4

from ..answer.compatible_service import CompatibleAnswerKeyStore, make_compatible_client
from ..answer.deepseek_api import (
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    safe_deepseek_failure_code,
)
from ..answer.deepseek_provider import (
    REQUEST_CLEANUP_ERRORS,
    SCREENSHOT_REASONING_FIRST_CONTENT_SECONDS,
    DeepSeekAnswerProvider,
    DeepSeekProviderUnavailable,
)
from ..answer.project_routing import (
    ProjectRouteSnapshot,
    project_route_snapshot,
    settings_for_project_route,
)
from ..answer.markdown import render_answer_blocks
from ..answer.service_profile import bound_screenshot_profile, is_official_flash
from ..answer.tagged_stream import has_readable_text
from ..asr.cloud_key_store import CloudAsrKeyStore, CloudCredentialError
from ..asr.cloud_protocol import SAFE_ASR_CODES, CloudAsrError
from ..config import AppSettings, PhoneReaderPreferences
from ..domain import AnswerSection, ImageAttachment
from ..knowledge.passage_retriever import prepared_passage_retriever
from ..knowledge.project_registry import ForeignSemanticIndex, ProjectPackRegistry
from ..paths import RuntimePaths
from ..pipeline import EndpointPolicy, SupplementPolicy
from ..screen_capture.backends import GdiPrimaryScreenBackend
from ..screen_capture.contracts import ScreenCaptureError, ScreenPreview
from ..screen_capture.windows import WINDOW_CAPTURE_ERRORS, capture_window
from ..security import DeepSeekKeyStore, DeepSeekKeyStoreError
from ..session.speaker_transcripts import (
    TRANSCRIPT_DISPLAY_SOURCE_LIMIT,
    TranscriptSpeaker,
    confirmed_display_rows,
)
from ..storage.session_memory import SessionCapacityError
from ..web.network_addresses import phone_lan_ipv4_addresses
from ..web.role_tokens import stage_new_role_pair
from ..web.session_phone_server import (
    COMMANDS as PHONE_SCENE_COMMANDS,
)
from ..web.session_phone_server import (
    MAX_RESPONSE,
    READING_COMMANDS,
    RECEIPT_COMMANDS,
    RECENT_ANSWERS_LIMIT,
    SessionPhoneServer,
    load_or_create_role_tokens,
)
from .local_capacity import CAPACITY_PROFILES, profile_for
from .process_lifecycle import (
    CleanupReceipt,
    WorkerCleanupError,
    WorkerCleanupFailure,
    WorkerStopStage,
    is_answer_terminal_failure,
    observe_answer_refusal_before_release,
    remember_answer_worker_failure,
    remember_audio_start_failure,
    remember_worker_failure,
)
from .screenshot_destination import screenshot_model_label
from .session_audio import (
    AudioFrameGap,
    AudioSourceLost,
    AudioStartupStage,
    InterviewerTransitionTimeout,
    OriginalEndpointUnavailable,
    SessionAudio,
    prepare_capture_devices,
)
from .session_cloud_usage import SessionCloudUsage
from .session_outbox import SessionOutbox
from .session_requests import SessionRequestFactory
from .session_worker import SessionWorker

_DEEPSEEK_START_ERRORS = {
    "key_missing": "START-DEEPSEEK-KEY-MISSING",
    "key_read_failed": "START-DEEPSEEK-KEY-READ",
    "full_pack_capacity": "START-FULL-PACK-CAPACITY",
}


def _failure_code(stage, error):
    if isinstance(error, CloudAsrError) and error.code in SAFE_ASR_CODES:
        return error.code
    if stage == "START-ANSWER-CONTEXT" and isinstance(error, DeepSeekProviderUnavailable):
        return _DEEPSEEK_START_ERRORS.get(error.code, stage)
    return stage


_MAX_SCREENSHOT_BYTES = CAPACITY_PROFILES["standard"].image_bytes
_SCREEN_CAPTURE_SECONDS = 15
_MIN_SCREENSHOT_WIDTH = 960
_MIN_SCREENSHOT_HEIGHT = 540
_PHONE_ADDRESS_RECHECK_SECONDS = 3.0
_PHONE_ADDRESS_WAIT_SECONDS = 2.0
_PHONE_PROBE_ADDRESS_LIMIT = 4
_PHONE_PROBE_ADDRESS_SECONDS = 2.25
_PHONE_PROBE_TOTAL_SECONDS = 6.0
_PHONE_ROTATION_PREPARE_SECONDS = 15.0
_STANDBY_RECHECK_SECONDS = 2.5
_COMMAND_QUEUE_LIMIT = 8
_COMMAND_QUEUE_TERMINAL = frozenset(("STOP", "EXIT"))
_AUDIO_STARTUP_DETAILS = {
    AudioStartupStage.DEVICES_SELECTED: "已选定音频设备，正在准备云识别",
    AudioStartupStage.CAPTURE_BUFFERING: "采音设备已打开，云识别连接中",
    AudioStartupStage.FIRST_PCM: "已收到首帧，等待云识别连接",
    AudioStartupStage.WAITING_PCM: "开场已超过 1 秒，设备已打开，仍在等待首帧和云识别连接",
    AudioStartupStage.VERIFYING_NETWORK: "正在核验云识别连接稳定性",
    AudioStartupStage.RECOGNITION_STARTED: "云识别任务已启动，正在打开采音设备",
    AudioStartupStage.CAPTURE_OPENED: "采音设备已打开",
}


@dataclass(frozen=True)
class _PendingScreenshot:
    image_id: str
    attachment: ImageAttachment = field(repr=False)
    preview: ScreenPreview | None = field(repr=False)
    source_kind: str = "primary"


@dataclass(frozen=True)
class _SessionCommandQueueEntry:
    """One admitted desktop command and its stable FIFO sequence."""

    payload: dict
    sequence: int
    priority: int
    admission_status: str = "accepted"


class _SessionCommandQueue:
    """Bounded, priority-aware command admission for the worker IPC loop.

    STOP and EXIT are terminal controls and always outrank ordinary controls.
    A command kind already active or pending is coalesced, which prevents rapid
    repeated clicks from applying the same operation twice.  The queue itself
    is synchronous because all calls happen on the worker event-loop thread.
    """

    def __init__(self, limit=_COMMAND_QUEUE_LIMIT):
        if type(limit) is not int or limit < 1:
            raise ValueError("command queue limit must be a positive integer")
        self.limit = limit
        self._entries = []
        self._sequence = 0

    @staticmethod
    def _command_key(payload):
        command = payload.get("command") if isinstance(payload, dict) else None
        if not isinstance(command, str):
            return "<invalid>"
        normalized = command.strip().upper()
        return "<terminal>" if normalized in _COMMAND_QUEUE_TERMINAL else normalized

    @classmethod
    def _priority(cls, payload):
        return 0 if cls._command_key(payload) == "<terminal>" else 10

    @property
    def depth(self):
        return len(self._entries)

    @property
    def full(self):
        return len(self._entries) >= self.limit

    def _has_key(self, key, active_payload):
        if active_payload is not None and self._command_key(active_payload) == key:
            return True
        return any(self._command_key(entry.payload) == key for entry in self._entries)

    def admit(self, payload, *, active_payload=None):
        """Return admission diagnostics and retain accepted payloads.

        ``status`` is one of accepted, replaced, or rejected.  A replacement
        returns the evicted entry so its requester can receive a deterministic
        superseded receipt instead of waiting forever.
        """
        key = self._command_key(payload)
        if self._has_key(key, active_payload):
            return {"accepted": False, "status": "rejected", "error": "duplicate_command"}
        priority = self._priority(payload)
        replaced = None
        if self.full:
            # Evict the oldest lowest-priority item only when the incoming
            # command has strictly higher priority.  Terminal controls can
            # therefore get through a saturated queue without reordering peers.
            victim_index = max(range(len(self._entries)),
                               key=lambda index: (self._entries[index].priority,
                                                  -self._entries[index].sequence))
            victim = self._entries[victim_index]
            if priority >= victim.priority:
                return {"accepted": False, "status": "rejected", "error": "command_queue_full",
                        "queue_depth": self.depth}
            replaced = self._entries.pop(victim_index)
        entry = _SessionCommandQueueEntry(payload, self._sequence, priority,
                                          "replaced" if replaced is not None else "accepted")
        self._sequence += 1
        self._entries.append(entry)
        result = {"accepted": True, "status": "accepted", "entry": entry,
                  "queue_depth": self.depth}
        if replaced is not None:
            result["replaced"] = replaced
            result["status"] = "replaced"
        return result

    def pop_next(self):
        if not self._entries:
            return None
        index = min(range(len(self._entries)),
                    key=lambda item: (self._entries[item].priority,
                                      self._entries[item].sequence))
        return self._entries.pop(index)

    def snapshot(self):
        return tuple(entry.payload.get("command") for entry in sorted(
            self._entries, key=lambda item: (item.priority, item.sequence)))


def _capture(factory, display_id="", *, window_id="", stop_requested, max_png_bytes=_MAX_SCREENSHOT_BYTES):
    """Create, capture and close on one worker thread; never transfer a handle."""
    if stop_requested():
        return None, "stale_session"
    backend = image = None
    code = ""
    try:
        if not window_id:
            backend = factory()
        if stop_requested():
            code = "stale_session"
        else:
            if window_id:
                frame = capture_window(window_id, max_png_bytes=max_png_bytes)
                source_kind = "window"
            else:
                capture = getattr(backend, "capture_with_preview", None)
                if display_id:
                    if capture is None:
                        raise ScreenCaptureError("SCREEN-CAPTURE-DISPLAY-UNAVAILABLE")
                    frame = capture(display_id=display_id)
                    source_kind = "display"
                else:
                    frame = (capture or backend.capture_primary)()
                    source_kind = "primary"
            if len(frame.png_bytes) > max_png_bytes:
                code = "SCREEN-CAPTURE-CAPACITY"
            else:
                attachment = ImageAttachment(frame.png_bytes, sha256(frame.png_bytes).hexdigest(),
                                             frame.width, frame.height)
                preview = getattr(frame, "preview", None)
                image = _PendingScreenshot(uuid4().hex, attachment,
                                           preview if isinstance(preview, ScreenPreview) else None, source_kind)
    except Exception as error:
        code = "SCREEN-CAPTURE-FACTORY" if backend is None and not window_id else "SCREEN-CAPTURE-FAILED"
        if isinstance(error, ScreenCaptureError) and str(error) in {
            "SCREEN-CAPTURE-DISPLAY-ENUM", "SCREEN-CAPTURE-DISPLAY-UNAVAILABLE", "SCREEN-CAPTURE-CAPACITY",
            *WINDOW_CAPTURE_ERRORS,
        }:
            code = str(error)
    finally:
        if backend is not None:
            try:
                if backend.close() is not True:
                    code = "SCREEN-CAPTURE-RELEASE"
            except Exception:
                code = "SCREEN-CAPTURE-RELEASE"
    return (None if code else image), code


class _CaptureReleaseError(RuntimeError):
    retryable = True


async def _close_audio_with_one_retry(audio) -> None:
    """Retry a settled audio-owner failure once during worker teardown.

    ``SessionAudio.close`` keeps an in-flight owner shielded and retires only
    settled failed owners.  The worker previously called it once and exited,
    so a transient source/ASR close failure never got its explicit retry.  A
    second call is safe because confirmed lane owners are idempotent.  Do not
    retry cancellation, and preserve both errors if the second attempt fails.
    """
    try:
        await audio.close()
    except asyncio.CancelledError:
        raise
    except Exception as first_error:
        try:
            await audio.close()
        except asyncio.CancelledError:
            raise
        except Exception as second_error:
            try:
                second_error.add_note(
                    "Initial audio close attempt: " + type(first_error).__name__
                )
            except Exception:
                pass
            raise second_error from first_error


def _read_deepseek_key(store: DeepSeekKeyStore) -> str:
    key = store.read()
    if not key and store.last_error:
        raise DeepSeekKeyStoreError("DeepSeek Key 无法读取。")
    return key


def _make_session_answer_provider(settings, paths, *, route_snapshot: ProjectRouteSnapshot | None = None,
                                  **transport_options) -> DeepSeekAnswerProvider:
    """Bind one immutable scene route without opening a connection or probing a standby.

    The caller freezes the route before creating the provider.  Keeping the
    snapshot as an explicit argument prevents a later project/settings change
    from mutating timeout policy or primary/standby selection of this scene.
    """
    route_snapshot = route_snapshot or project_route_snapshot(settings)
    text_profile = settings.answer_provider_profile
    backup_profile = settings.backup_answer_provider_profile
    screenshot_profile = bound_screenshot_profile(settings)
    allow_search = settings.web_research_enabled and settings.deepseek_external_enabled

    def selected_client(profile, slot="answer"):
        if not profile:
            return DeepSeekApiClient(
                key_getter=partial(_read_deepseek_key, DeepSeekKeyStore(paths)), **transport_options,
            )
        key_store = CompatibleAnswerKeyStore(paths, profile["endpoint"], slot=slot,
                                             credential_source=profile.get("credential_source", ""))
        return make_compatible_client(
            profile, key_store.read, timeout_seconds=SCREENSHOT_REASONING_FIRST_CONTENT_SECONDS,
            **transport_options,
        )

    primary = selected_client(text_profile)
    profile_options = {}
    if text_profile:
        # A standby or an unrelated saved key is never consent to send a
        # third-party primary's questions to DeepSeek for optional research.
        profile_options.update(
            answer_profile=text_profile,
            research_client=primary if allow_search and is_official_flash(text_profile) else None,
            research_model=text_profile["model"],
        )
    if backup_profile:
        # An unavailable standby must neither shrink the primary's input budget
        # nor cancel a slow answer. This local check never opens an HTTP pool.
        backup = selected_client(backup_profile)
        try:
            standby_ready = backup.has_configured_key()
        except DeepSeekKeyStoreError:
            standby_ready = False
        if standby_ready:
            profile_options.update(
                backup_profile=backup_profile,
                backup_client=backup,
                answer_failover_seconds=settings.answer_failover_seconds,
            )
    if screenshot_profile:
        profile_options.update(
            screenshot_profile=screenshot_profile,
            screenshot_client=selected_client(screenshot_profile, "screenshot"),
        )
    return DeepSeekAnswerProvider(
        settings.deepseek_model,
        web_research_enabled=allow_search,
        client=primary,
        answer_thinking_mode=settings.deepseek_answer_thinking_mode,
        **settings.screenshot_wire_options,
        history_turns=settings.deepseek_context_history_turns,
        context_window_tokens=settings.deepseek_context_window_tokens,
        context_trigger_ratio=settings.deepseek_context_trigger_ratio,
        context_safety_tokens=settings.deepseek_context_safety_tokens,
        answer_first_delta_timeout_seconds=route_snapshot.ordinary_first_delta_seconds,
        answer_idle_timeout_seconds=route_snapshot.ordinary_idle_seconds,
        thinking_first_delta_timeout_seconds=route_snapshot.thinking_first_delta_seconds,
        thinking_idle_timeout_seconds=route_snapshot.thinking_idle_seconds,
        screenshot_first_delta_timeout_seconds=route_snapshot.screenshot_first_delta_seconds,
        screenshot_idle_timeout_seconds=route_snapshot.screenshot_idle_seconds,
        route_snapshot_id=route_snapshot.route_snapshot_id,
        **profile_options,
    )


def run_session_process(stop_event, connection, paths: RuntimePaths, settings: AppSettings,
                        previous_scope: tuple[str, str, str, tuple[str, ...]] | None = None, required_audio_endpoint=None,
                        lane_recovery_used=None, require_network_stability=False,
                        paused_interviewer_endpoint=None, *, startup_failure_slot=None,
                        lost_audio_endpoint=None, answer_failure_slot=None, cleanup_progress_slot=None,
                        candidate_muted=False,
                        candidate_mute_intent=None, answer_preference_slot=None, application_phone=False,
                        qwen_endpoint=None, qwen_app_managed=False, transcript_count=None, standby=None,
                        recovering_scene=False, scene_microphone_id=None) -> None:
    """Spawn target; the desktop owns the bounded STOP deadline."""
    try:
        asyncio.run(_run_session(stop_event, connection, paths, settings, previous_scope=previous_scope,
                                 required_audio_endpoint=required_audio_endpoint,
                                 lane_recovery_used=lane_recovery_used,
                                 require_network_stability=require_network_stability,
                                 paused_interviewer_endpoint=paused_interviewer_endpoint,
                                 startup_failure_slot=startup_failure_slot, lost_audio_endpoint=lost_audio_endpoint,
                                 answer_failure_slot=answer_failure_slot, cleanup_progress_slot=cleanup_progress_slot,
                                 candidate_muted=candidate_muted,
                                 candidate_mute_intent=candidate_mute_intent,
                                 answer_preference_slot=answer_preference_slot, application_phone=application_phone,
                                 qwen_endpoint=qwen_endpoint, qwen_app_managed=qwen_app_managed,
                                 transcript_count=transcript_count, standby=standby,
                                 recovering_scene=recovering_scene, scene_microphone_id=scene_microphone_id))
    except WorkerCleanupError as error:
        # STOP discards business IPC. The native exit can report startup and
        # service-close outcomes independently to the original desktop owner.
        raise SystemExit(error.exit_code) from None


class _PhoneListenerOwner:
    """Own listener lifecycle, addresses and credentials independently of business state."""

    def _init_phone_listener(self):
        self.phone = None
        self.phone_info = None
        self.tokens = None
        self.pair_path = None
        self.address_reader = phone_lan_ipv4_addresses
        self.phone_probe = None
        self.phone_factory = SessionPhoneServer
        self.tokens_factory = None
        self._phone_task = None
        self._phone_token_load = None
        self._phone_rotation_stage = None
        self._phone_address_read = None
        self._phone_refresh_lock = asyncio.Lock()
        self._phone_refresh_requested = asyncio.Event()
        self._phone_last_address = ""
        self._phone_stopping = False
        self._phone_lifecycle_generation = 0

    def _phone_scope(self):
        return None

    def _phone_session_id(self):
        return ""

    def _phone_server_options(self):
        return {}

    def _publish_phone(self, status, *, error="", address="", links=("", ""), reason="", force=False):
        viewer_url, controller_url = links
        info = {"kind": "phone", "status": status, "mode": self.settings.effective_phone_start_mode,
                "session_id": self._phone_session_id(),
                "endpoints": self.phone.endpoints if self.phone is not None else (), "address": address,
                "viewer_ready": bool(viewer_url), "controller_ready": bool(controller_url),
                "viewer_url": viewer_url, "controller_url": controller_url, "error": error}
        previous = self.phone_info
        if reason:
            info["reason"] = reason
        if force or reason or info != {key: value for key, value in (previous or {}).items() if key != "reason"}:
            self.phone_info = info
            self.send(info)  # Only the private desktop pipe receives the links.

    def _publish_phone_off(self, *, force=False):
        disabled = self.settings.effective_phone_start_mode == "disabled"
        self._publish_phone("disabled" if disabled else "stopped",
                            error="PHONE-DISABLED" if disabled else "PHONE-NOT-READY", force=force)

    def _start_phone(self):
        if self.stop_requested():
            return {"accepted": False, "error": "stale_session"}
        if self.settings.effective_phone_start_mode == "disabled":
            self._publish_phone_off(force=True)
            return {"accepted": False, "error": "PHONE-DISABLED"}
        if self._phone_task is None or self._phone_task.done():
            self._publish_phone("starting", error="PHONE-NOT-READY")
            self._phone_task = asyncio.create_task(self._run_phone())
        return {"accepted": True}

    async def _run_phone(self):
        try:
            if self.tokens is None:
                # A user can stop the listener during DPAPI initialization.
                # The next start joins the same read/write rather than racing it.
                if self._phone_token_load is None:
                    self._phone_token_load = asyncio.create_task(asyncio.to_thread(self.tokens_factory))
                    self._phone_token_load.add_done_callback(
                        partial(self._clear_phone_task_ref, "_phone_token_load"))
                task = self._phone_token_load
                try:
                    self.tokens = await asyncio.shield(task)
                finally:
                    if task.done() and self._phone_token_load is task:
                        self._phone_token_load = None
            if self.stop_requested():
                return
            if self.phone is None:
                self.phone = self.phone_factory(self._reader_snapshot, self._phone_command, tokens=self.tokens,
                                                confirmed_transcripts=self.phone_transcripts,
                                                controller_snapshot=self._controller_snapshot,
                                                receipt_session_id=self._phone_receipt_session,
                                                 stop_requested=self.stop_requested,
                                                user_ended=self.user_ended,
                                                **self._phone_server_options())
            if not self.phone.endpoints:
                await self.phone.start("0.0.0.0", getattr(self.settings, "mobile_web_port", 8766))
                endpoints = self.phone.endpoints
                if endpoints:
                    self.send({"kind": "phone_ports", "endpoints": endpoints})
            while self.ready and not self.stop_requested():
                self._phone_refresh_requested.clear()
                await self.refresh_phone_info(force=False)
                try:
                    async with asyncio.timeout(_PHONE_ADDRESS_RECHECK_SECONDS):
                        await self._phone_refresh_requested.wait()
                except TimeoutError:
                    pass
        except Exception as error:
            self._publish_phone("error", error="PHONE-START")
            self.error("PHONE-START", error, fatal=False)

    async def _stop_phone(self, *, closing_session=False):
        self._phone_stopping = True
        self._phone_lifecycle_generation += 1
        stop_failed = False
        try:
            if not closing_session and self.phone_info and self.phone_info["status"] not in {"stopped", "disabled"}:
                self._publish_phone("stopping", error="PHONE-NOT-READY")
            if self._phone_task is not None:
                self._phone_task.cancel()
                await asyncio.gather(self._phone_task, return_exceptions=True)
                self._phone_task = None
            try:
                if self.phone is not None:
                    if closing_session:
                        await self.phone.close()
                    else:
                        await self.phone.stop()
            finally:
                if closing_session:
                    threads = [task for task in (self._phone_token_load, self._phone_address_read) if task is not None]
                    for task in threads:
                        task.cancel()
                    await asyncio.gather(*threads, return_exceptions=True)
        except BaseException:
            stop_failed = True
            raise
        finally:
            # A manual stop keeps an in-flight native read single-flight so a
            # quick restart can join it.  A rotation stage is detached here
            # and unlinks its temporary file when the native thread returns.
            # Neither path may let a stalled to_thread block STOP forever.
            for name in ("_phone_token_load", "_phone_address_read"):
                task = getattr(self, name, None)
                if task is not None and task.done():
                    self._clear_phone_task_ref(name, task)
            self._watch_phone_rotation_after_stop()
            self._phone_stopping = False
            if not closing_session and not stop_failed:
                self._phone_last_address = ""
                self._publish_phone_off()

    def _clear_phone_task_ref(self, name, task):
        if name == "_phone_token_load" and not task.cancelled():
            try:
                tokens = task.result()
            except BaseException:
                pass
            else:
                if self.tokens is None and not self.stop_requested():
                    self.tokens = tokens
        if getattr(self, name, None) is task:
            setattr(self, name, None)

    def _watch_phone_rotation_after_stop(self):
        task = self._phone_rotation_stage
        if task is None:
            return
        if task.done():
            self._discard_phone_rotation_task(task)
        else:
            task.add_done_callback(self._discard_phone_rotation_task)

    def _discard_phone_rotation_task(self, task):
        if task is not None and not task.cancelled():
            try:
                _pair, staged = task.result()
            except BaseException:
                pass
            else:
                try:
                    staged.unlink(missing_ok=True)
                except OSError:
                    pass
        if self._phone_rotation_stage is task:
            self._phone_rotation_stage = None

    def _discard_phone_rotation_stage(self):
        task = self._phone_rotation_stage
        self._discard_phone_rotation_task(task)

    async def _rotate_phone_tokens(self, scope):
        if self.phone is None or not self.phone.endpoints or self.tokens is None or self._phone_stopping:
            return {"accepted": False, "error": "PHONE-NOT-READY"}
        lifecycle_generation = self._phone_lifecycle_generation
        try:
            if self._phone_rotation_stage is not None:
                if not self._phone_rotation_stage.done():
                    return {"accepted": False, "error": "PHONE-NOT-READY"}
                self._discard_phone_rotation_stage()
            path = self.pair_path
            task = asyncio.create_task(asyncio.to_thread(stage_new_role_pair, path))
            self._phone_rotation_stage = task
            try:
                async with asyncio.timeout(_PHONE_ROTATION_PREPARE_SECONDS) as deadline:
                    pair, staged = await asyncio.shield(task)
                    if asyncio.get_running_loop().time() >= deadline.when():
                        raise TimeoutError()
                if (self.stop_requested() or not self.ready or self._phone_scope() is not scope
                        or self._phone_stopping or self._phone_lifecycle_generation != lifecycle_generation):
                    return {"accepted": False, "error": "stale_session"}
                # Only this live command can commit. Keep the atomic replace
                # and the corresponding in-memory rotation in one loop turn.
                staged.replace(path)
                self.tokens.rotate(*pair)
            finally:
                if task.done():
                    self._discard_phone_rotation_stage()
        except Exception as error:
            self.error("PHONE-TOKEN-SAVE", error, fatal=False)
            return {"accepted": False, "error": "PHONE-TOKEN-SAVE"}
        self._publish_phone("starting", error="PHONE-NOT-READY", reason="tokens_rotated")
        # The listener's existing owner probes the new pair independently of
        # the durable command receipt and also survives an earlier stale probe.
        self._phone_refresh_requested.set()
        return {"accepted": True}

    async def _discover_phone_addresses(self):
        # Keep the existing native address reader single-flight even if the
        # web listener is stopped while its thread is returning.
        if self._phone_address_read is None:
            self._phone_address_read = asyncio.create_task(asyncio.to_thread(self.address_reader))
            self._phone_address_read.add_done_callback(
                partial(self._clear_phone_task_ref, "_phone_address_read"))
        task = self._phone_address_read
        try:
            # Retain ownership of a stalled native call without holding the
            # desktop command lane or starting a second native read.
            addresses = await asyncio.wait_for(asyncio.shield(task), _PHONE_ADDRESS_WAIT_SECONDS)
            return tuple(dict.fromkeys(addresses))
        except Exception:
            return ()
        finally:
            if task.done() and self._phone_address_read is task:
                self._phone_address_read = None

    async def refresh_phone_info(self, *, force=True, reason=""):
        if self.stop_requested():
            return False
        owner, token_owner, scope = self.phone, self.tokens, self._phone_scope()
        if owner is None or not owner.endpoints or token_owner is None or self._phone_stopping:
            if self.phone_info is None:
                self._publish_phone_off(force=force)
            elif force:
                self.send(self.phone_info)
            return False
        endpoints = owner.endpoints
        tokens = token_owner.snapshot()
        generation = token_owner.controller_generation

        def current():
            # Endpoint identity distinguishes a stopped and reopened listener
            # at the same address and port. The controller generation also
            # rejects a restored credential value after a lock wait or probe.
            return (not self.stop_requested() and self.ready and not self._phone_stopping
                    and self._phone_scope() is scope and self.phone is owner and owner.endpoints is endpoints
                    and self.tokens is token_owner and token_owner.controller_generation == generation
                    and token_owner.snapshot() == tokens)

        async with self._phone_refresh_lock:
            if not current():
                return False
            address, port = endpoints[0]
            addresses = (address,)
            if address in {"0.0.0.0", "::"}:
                addresses = await self._discover_phone_addresses()
            if not current():
                return False
            previous = self.phone_info or {}
            if previous.get("status") == "starting" and previous.get("reason") == "tokens_rotated":
                reason = reason or "tokens_rotated"
            if not addresses:
                self._publish_phone("address_unavailable", error="PHONE-WLAN-ADDRESS-UNAVAILABLE",
                                    reason=reason, force=force)
                return False
            preferred = self._phone_last_address
            if preferred in addresses and addresses[0] != preferred:
                addresses = (preferred, *(candidate for candidate in addresses if candidate != preferred))
            address = addresses[0]
            if (not force and address == previous.get("address") and previous.get("status") == "listening"):
                return True
            # Withdraw a stale address before the two bounded HTTP probes.
            # The listener and token pair remain the same across a network change.
            if preferred and preferred != address and previous.get("address") != address:
                self._publish_phone("starting", error="PHONE-NOT-READY", address=address)

            probe = self.phone_probe or owner.probe_phone_pages
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _PHONE_PROBE_TOTAL_SECONDS
            viewer_ready = controller_ready = False
            for candidate in addresses[:_PHONE_PROBE_ADDRESS_LIMIT]:
                now = loop.time()
                if now >= deadline or not current():
                    break
                attempt_deadline = min(now + _PHONE_PROBE_ADDRESS_SECONDS, deadline)
                probe_timeout = asyncio.timeout_at(attempt_deadline)
                try:
                    async with probe_timeout:
                        viewer, controller = await probe(candidate, port, tokens)
                except OSError:
                    viewer = controller = False
                if not current():
                    return False
                expired = probe_timeout.expired() or loop.time() >= attempt_deadline
                if expired:
                    viewer = controller = False
                if viewer is True and controller is True:
                    address = candidate
                    viewer_ready = controller_ready = True
                    break
                if candidate == address:
                    # Until one address proves both roles, keep the initial
                    # address's per-role result and original reachability error.
                    viewer_ready, controller_ready = viewer is True, controller is True
                    if (len(addresses) > 1 and address == previous.get("address")
                            and previous.get("status") == "listening"):
                        self._publish_phone("starting", error="PHONE-NOT-READY", address=address)
                # A Windows timer may fire within the loop clock's resolution.
                # Once the shared timeout fires, no candidate can spend it again.
                if expired and attempt_deadline == deadline:
                    break
            if not current():
                return False
            ready = viewer_ready and controller_ready
            if preferred and preferred != address and (force or ready or previous.get("address") != address):
                reason = reason or "address_changed"
            base = f"http://{address}:{port}"
            links = (base + "/a?token=" + quote(tokens[0], safe="") if viewer_ready else "",
                     base + "/b?token=" + quote(tokens[1], safe="") if controller_ready else "")
            if ready:
                self._phone_last_address = address
            self._publish_phone("listening" if ready else "reachability_failed", address=address, links=links,
                                error="" if ready else "PHONE-WLAN-REACHABILITY", reason=reason, force=force)
            return ready

class _Host(_PhoneListenerOwner):
    def _phone_scope(self):
        return self.engine

    def _phone_session_id(self):
        return self._phone_receipt_session()

    async def _stop_phone(self, *, closing_session=False):
        try:
            await super()._stop_phone(closing_session=closing_session)
        finally:
            self._phone_block_count = None

    def __init__(self, connection, settings, *, outbox=None, stop_requested=lambda: False,
                 user_ended=None, answer_failure_slot=None, worker_failure_slot=None, transcript_count=None):
        self.stop_requested = stop_requested
        self.user_ended = user_ended
        self.connection, self.settings = connection, settings
        self.capacity = profile_for(getattr(settings, "capacity_profile", "standard"))
        self.phone_reader_preferences = PhoneReaderPreferences.from_settings(settings)
        self.outbox = outbox
        self._transcript_count = transcript_count if settings.save_session_transcript else None
        self._answer_failure_slot = answer_failure_slot
        self._worker_failure_slot = worker_failure_slot
        self.engine = self.provider = self.audio = None
        self.ready = self.disconnected = self.failed = False
        self.selected_answer_id = ""
        self.block_order = 0
        self.reading_revision = 0
        self.reading_navigation_revision = 0
        self._phone_block_count: tuple[tuple[str, str, str, bool], int] | None = None
        self.images = []
        self.capture_factory = partial(GdiPrimaryScreenBackend, max_png_bytes=self.capacity.image_bytes)
        self._capture_task: asyncio.Task | None = None
        self._init_phone_listener()
        self.asr_key_reader = None
        self.usage = SessionCloudUsage(settings)
        self.previous_session_id = ""
        self.previous_answer_ids: tuple[str, ...] = ()

    def send(self, value):
        # Record a listener that finished opening just before STOP so its
        # original port can still be checked by the desktop lifecycle.
        is_port_registration = isinstance(value, dict) and value.get("kind") == "phone_ports"
        if self._transcript_count is not None and isinstance(value, dict) and value.get("kind") == "transcript":
            # Publish before queueing. Even a broken pipe leaves the parent an
            # independent final count to compare after this worker is gone.
            self._transcript_count.value += 1
            value = {**value, "archive_sequence": self._transcript_count.value}
        elif self.stop_requested() and not is_port_registration:
            return
        try:
            if self.outbox is None:
                self.connection.send(value)  # Synchronous fake seam for local Host tests only.
            else:
                self.outbox.send(value)
        except (EOFError, OSError):
            self.disconnected = True
            if self.outbox is not None:
                # A rejected admission did not publish a body character. Let
                # emit's caller stop before updating its publication timestamp.
                raise

    def emit(self, event):
        kind = event.get("kind")
        moves_latest_view = kind in {"question", "answer_retry"} or (
            kind in {"previous_question_corrected", "answer_result"} and event.get("replaces_visible_answer")
        )
        if moves_latest_view and not self.selected_answer_id:
            # Reset at the change itself. A phone poll may miss the transition.
            self.block_order = 0
            # A retry reuses its answer ID, and cancelling a new question can
            # restore the old ID. The reading revision retires both old views.
            self.reading_revision += 1
        # Engine initialization establishes local answer context only; it is
        # not evidence that both actual capture/cloud-ASR lanes are ready.
        if kind != "ready":
            self.send(event)
        if (self.previous_session_id and kind == "answer_delta"
                and event["section"] != AnswerSection.FOLLOW_UP.value and has_readable_text(event["text"])):
            # Phone polls can miss a streamed answer that is cancelled immediately.
            self.previous_session_id = ""
            self.previous_answer_ids = ()

    def preview_transcript(self, speaker, utterance, text, _start):
        if speaker is TranscriptSpeaker.CANDIDATE:
            if self.engine.candidate_muted:
                return
            self.engine.preview_candidate(utterance, text, _start)
        self.emit({"kind": "transcript_partial", "speaker": speaker.value,
                   "utterance_id": utterance, "text": text[:512]})

    def settle_transcript(self, speaker, utterance):
        if not self.stop_requested():
            self.engine.settle_empty(speaker, utterance)

    def audio_gap(self, speaker, status, code="ASR-CONNECTION-LOST", *,
                  capture_timing=None, queue_timing=None, asr_disconnect=None):
        if not self.ready or self.stop_requested():
            return
        if status == "reconnecting":
            self.engine.set_audio_recovering(speaker, True)
        elif status == "suspended":
            if speaker is TranscriptSpeaker.CANDIDATE:
                self.engine.set_candidate_muted(True)
            self.engine.set_audio_recovering(speaker, False)
        elif status == "resumed" and not (capture_timing or {}).get("recovery_buffer", {}).get("buffered_frames"):
            self.engine.set_audio_recovering(speaker, False)
        event = {"kind": "audio_gap", "session_id": self.engine.scope.session_id,
                 "speaker": speaker.value, "status": status, "code": code,
                 **self._capture_identity(speaker)}
        if capture_timing is not None:
            event["audio_capture_gap"] = capture_timing
        if queue_timing is not None:
            event["audio_queue"] = queue_timing
        if asr_disconnect is not None:
            event["asr_disconnect"] = asr_disconnect
        if status == "padded" and self.outbox is not None:
            self.outbox.offer_diagnostic(event)
            return
        self.emit(event)

    def _capture_identity(self, speaker: TranscriptSpeaker) -> dict[str, str]:
        identify = getattr(self.audio, "capture_id_for", None)
        capture_id = identify(speaker) if identify is not None else None
        identity = {"capture_id": capture_id} if capture_id is not None else {}
        if identity and speaker is TranscriptSpeaker.INTERVIEWER and hasattr(self.audio, "loopback_route"):
            identity.update(self.audio.loopback_route())
        return identity

    def read_asr_key(self):
        try:
            key = self.asr_key_reader()
        except CloudCredentialError as error:
            raise CloudAsrError("ASR-CREDENTIAL-READ") from error
        if not key:
            raise CloudAsrError("ASR-CREDENTIAL-MISSING")
        return key

    async def _close_capture(self) -> None:
        # Canceling the command does not stop its native thread. Keep its exact
        # close result in the worker's shutdown receipt while revoking delivery.
        if self._capture_task is not None:
            _image, code = await asyncio.shield(self._capture_task)
            self._capture_task = None
            if code == "SCREEN-CAPTURE-RELEASE":
                raise _CaptureReleaseError()

    def _remember_answer_close_failure(self, error: BaseException | None) -> tuple[str | None, bool]:
        if not isinstance(error, REQUEST_CLEANUP_ERRORS):
            return None, False
        # Session-wide cleanup can wrap the same request failure again. Its
        # independent close errors do not replace the original first cause.
        request_error = error
        while isinstance(request_error, REQUEST_CLEANUP_ERRORS):
            request_error = getattr(request_error, "primary_error", None)
        if not isinstance(request_error, (DeepSeekApiUnavailable, DeepSeekProviderUnavailable)):
            return None, False
        code = safe_deepseek_failure_code(request_error.code)
        terminal = not request_error.retryable and is_answer_terminal_failure(code)
        if terminal:
            remember_answer_worker_failure(self._answer_failure_slot, code)
        return code, terminal

    async def _close_answers(self) -> None:
        try:
            await self.engine.close()
        except Exception as error:
            # STOP can preempt the runtime poll while the original response
            # is closing. Record its confirmed result without business IPC.
            self._remember_answer_close_failure(error)
            raise

    def error(self, code, error, *, fatal=True, retryable=None, screenshot_backend=""):
        stage = error.code if isinstance(error, InterviewerTransitionTimeout) else code
        code = _failure_code(stage, error)
        frames = deque(maxlen=8)
        for frame, line in walk_tb(error.__traceback__):
            module = frame.f_globals.get("__name__", "")
            if module.startswith("interview_assistant."):
                frames.append({"module": module, "function": frame.f_code.co_name, "line": line})
        details = {}
        if screenshot_backend:
            details["screenshot_backend"] = screenshot_backend
        if stage == "ANSWER-OWNER-FAILED":
            request_code, terminal = self._remember_answer_close_failure(error)
            if request_code is not None:
                details["answer_request_code"] = request_code
            if terminal:
                retryable = False
        if isinstance(error, ForeignSemanticIndex) and error.project_id and error.index_name:
            details["material_mismatch"] = {"project_id": error.project_id, "index_name": error.index_name}
        if fatal and self.ready and isinstance(error, (AudioSourceLost, OriginalEndpointUnavailable)):
            details["lost_audio_speaker"] = error.speaker.value
        if capture_failure := getattr(error, "capture_failure", None):
            details["audio_capture_failure"] = capture_failure
        if capture_speaker := getattr(error, "capture_speaker", None):
            details["audio_capture_speaker"] = capture_speaker
        if asr_disconnect := getattr(error, "asr_disconnect", None):
            details["asr_disconnect"] = asr_disconnect
        if isinstance(error, AudioFrameGap):
            details["audio_capture_speaker"] = error.speaker.value
            if error.queue_timing is not None:
                details["audio_queue"] = error.queue_timing
            if error.capture_timing is not None:
                details["audio_capture_gap"] = error.capture_timing
        if fatal and self.ready and self.engine is not None:
            # This final history belongs to the retiring worker. A hard crash
            # cannot supply it, so the next phone page must not restore its cache.
            scope = self.engine.scope
            details["recovery_scope"] = {"project_id": scope.project_id, "pack_epoch": scope.pack_epoch,
                                         "session_id": scope.session_id}
            details["recovery_answer_ids"] = self.engine.recovery_answer_ids()[-RECENT_ANSWERS_LIMIT:]
        if retryable is None:
            retryable = bool(getattr(error, "retryable", isinstance(error, (OSError, TimeoutError))))
        if fatal and not self.stop_requested():
            remember_worker_failure(self._worker_failure_slot, stage, code, retryable=retryable)
        try:
            self.send({"kind": "fatal" if fatal else "error", "code": code, "type": type(error).__name__,
                       "stage": stage, "frames": list(frames),
                       "retryable": retryable,
                       "fatal": fatal, **details})
        except (EOFError, OSError):
            # The already failed transport cannot report its own failure.
            # Keep cleanup running; the loop/process exposes the original fault.
            pass
        if fatal:
            self.failed, self.ready = True, False
            if self.engine is not None:
                self.engine.end()

    def _selected_phone_answer(self):
        if self.engine is None:
            return {"session_id": "", "phase": "preparing"}
        result = self.engine.snapshot()
        if not result.get("complete") and (result.get("previous_answer_text") or self.previous_session_id):
            # Both markers are withdrawn on the first readable non-follow-up
            # delta. A zero-width prefix must not obscure the previous answer.
            result = {**result, "raw_text": ""}
        if not self.selected_answer_id:
            return result
        selected = next((item for item in result.get("recent_answers", ())
                         if item["answer_id"] == self.selected_answer_id), None)
        if selected is None:
            self.selected_answer_id, self.block_order = "", 0
            self.reading_revision += 1
        else:
            result.update(selected)
            result.pop("previous_answer_text", None)
            result.pop("answer_updating", None)
        return result

    def _reader_snapshot(self, *, include_block_count=True):
        if self.stop_requested():
            return {"session_id": "", "phase": "stopped"}
        result = self._selected_phone_answer()
        previous_block = self.block_order
        # The desktop phone server only consumes the position. Zero stays
        # valid as new Markdown arrives, so a poll need not render it twice.
        count = self._clamp_phone_block(result) if include_block_count or previous_block else None
        if previous_block != self.block_order:
            self.reading_revision += 1
        projection = {**result, "selected_answer_id": self.selected_answer_id,
                      "previous_session_id": self.previous_session_id,
                      "previous_answer_ids": self.previous_answer_ids,
                      "block_order": self.block_order,
                      "reading_revision": self.reading_revision,
                      "reading_navigation_revision": self.reading_navigation_revision,
                      "reader_preferences": asdict(self.phone_reader_preferences)}
        if include_block_count:
            projection["block_count"] = count
        return projection

    def snapshot(self):
        return {**self._reader_snapshot(), **self._screenshot_snapshot()}

    def _clamp_phone_block(self, answer):
        raw = answer.get("raw_text") or ""
        streaming = not answer.get("complete") and answer.get("phase") in ("answering", "answering_image")
        key = (answer.get("session_id", ""), answer.get("answer_id", ""), raw, streaming)
        cached = self._phone_block_count
        if cached is not None and cached[0] == key:
            count = cached[1]
        else:
            # Metadata-only polls still clamp the requested position using the
            # same readable blocks. Keep at most one size-limited raw string.
            count = len(render_answer_blocks(raw, readable_only=True, streaming=streaming))
            self._phone_block_count = (key, count) if len(raw) <= MAX_RESPONSE else None
        self.block_order = min(max(0, count - 1), self.block_order)
        return count

    @cached_property
    def _screenshot_model(self):
        # Model routing is fixed for this scene. Resolve it once, not on every phone poll.
        return screenshot_model_label(self.settings)

    def _controller_batch(self):
        # The same ordered batch and destination must be visible both before
        # submission and when the worker refuses a stale review.
        return {"screenshot_count": len(self.images),
                **({"screenshot_model": self._screenshot_model} if self.images else {}),
                "screenshot_batch_id": self._pending_screenshot_batch_id(),
                "screenshot_warnings": self._pending_screenshot_warnings()}

    def _controller_snapshot(self):
        if not self.ready or self.stop_requested():
            return {"session_id": "", "phase": "stopped", "reading_revision": self.reading_revision}
        answer = self._selected_phone_answer()
        return {"session_id": answer["session_id"], "phase": answer["phase"],
                "reading_answer_id": answer.get("answer_id", ""), "reading_revision": self.reading_revision,
                **self._controller_batch()}

    def _phone_receipt_session(self) -> str:
        # An admitted capture can finish with a fault that closes the business
        # gate before the transport reports its result. STOP still retires it.
        return self.engine.scope.session_id if self.engine is not None else ""

    def _navigate_phone(self, payload):
        answer = self._selected_phone_answer()
        current = answer.get("answer_id", "")
        # A question or an earlier navigation may advance after HTTP admission.
        revision = payload.get("reading_revision")
        if type(revision) is not int or revision != self.reading_revision or payload.get("reading_answer_id") != current:
            return {"accepted": False, "error": "stale_reading"}
        command = payload["command"]
        if command == "reading_previous_question":
            ids = [item["answer_id"] for item in answer.get("recent_answers", ())]
            index = ids.index(current) if current in ids else len(ids)
            if ids:
                self.selected_answer_id = current = ids[max(0, index - 1)]
            self.block_order = 0
        elif command == "reading_latest_question":
            self.selected_answer_id, self.block_order = "", 0
            current = self._selected_phone_answer().get("answer_id", "")
        else:
            self.block_order = max(0, self.block_order + (1 if command == "reading_next_block" else -1))
            self._clamp_phone_block(answer)
        self.reading_revision += 1  # Fence a late action even at a reading boundary.
        self.reading_navigation_revision = self.reading_revision
        return {"accepted": True, "reading_answer_id": current, "reading_revision": self.reading_revision}

    def _screenshot_advisories(self):
        seen = set()
        for item in self.images:
            attachment, preview = item.attachment, item.preview
            warnings = []
            if (preview is not None and preview.uniform) or attachment.width * attachment.height == 1:
                warnings.append("empty")
            if attachment.width < _MIN_SCREENSHOT_WIDTH or attachment.height < _MIN_SCREENSHOT_HEIGHT:
                warnings.append("low_resolution")
            if attachment.sha256 in seen:
                warnings.append("duplicate")
            seen.add(attachment.sha256)
            yield item, tuple(warnings)

    def _pending_screenshot_warnings(self) -> tuple[str, ...]:
        return tuple(sorted({code for _, warnings in self._screenshot_advisories() for code in warnings}))

    def _pending_screenshot_batch_id(self) -> str:
        # Image IDs are immutable UUID hex. B sees one digest for their ordered batch.
        image_ids = "".join(item.image_id for item in self.images)
        return sha256(image_ids.encode("ascii")).hexdigest() if image_ids else ""

    def _screenshot_snapshot(self):
        pending, batch_warnings = [], set()
        for item, warnings in self._screenshot_advisories():
            attachment, preview = item.attachment, item.preview
            batch_warnings.update(warnings)
            pending.append({"image_id": item.image_id, "width": attachment.width,
                            "height": attachment.height, "warnings": warnings,
                            "source_kind": item.source_kind,
                            "thumbnail_png": preview.png_bytes if preview else b""})
        return {"screenshot_count": len(pending), "screenshot_pending": pending,
                "screenshot_warnings": tuple(sorted(batch_warnings))}

    def phone_transcripts(self):
        """Project only recent confirmed text from the live scope on demand."""
        engine = self.engine
        if self.stop_requested() or not self.ready or engine is None:
            return {"session_id": "", "transcripts": ()}
        recent = engine.memory.recent_transcripts(engine.scope, TRANSCRIPT_DISPLAY_SOURCE_LIMIT)
        if recent is None:
            return {"session_id": "", "transcripts": ()}
        rows = confirmed_display_rows(
            (item.raw.speaker.value, item.display_text, engine.display_turn(item)) for item in recent
            if not engine.candidate_muted or item.raw.speaker is TranscriptSpeaker.INTERVIEWER)
        return {"session_id": engine.scope.session_id, "transcripts": tuple(
            {"speaker": speaker, "text": content[:1536], "truncated": len(content) > 1536}
            for speaker, content in rows[-12:])}

    def _publish_screenshots(self, engine, *, screenshot_backend="", submitted_image_ids=()):
        self.send({"kind": "screenshot_pending", "session_id": engine.scope.session_id,
                   **({"submitted_image_ids": submitted_image_ids} if submitted_image_ids else {}),
                   **({"screenshot_backend": screenshot_backend} if screenshot_backend else {}),
                   **self._screenshot_snapshot()})

    async def _phone_command(self, payload):
        action, engine = payload.get("command"), self.engine
        if not isinstance(action, str) or action not in RECEIPT_COMMANDS:
            return await self.command(payload)
        session_id = payload.get("session_id")
        try:
            result = await self.command(payload)
        except asyncio.CancelledError:
            self._observe_phone_screenshot(engine, session_id, action, "cancelled")
            raise
        if type(result.get("accepted")) is bool:
            status = "executed" if result["accepted"] else "refused"
            self._observe_phone_screenshot(engine, session_id, action, status)
            if result["accepted"] and action == "screenshot_capture":
                result = {**result, "screenshot_count": len(self.images)}
        return result

    def _observe_phone_screenshot(self, engine, session_id, action, status):
        if (not self.ready or self.stop_requested() or engine is None or self.engine is not engine
                or session_id != engine.scope.session_id):
            return
        event = {"kind": "phone_screenshot_action", "session_id": session_id,
                 "action": action, "status": status}
        if self.outbox is not None:
            self.outbox.offer_diagnostic(event)
            return
        try:
            self.connection.send(event)
        except (EOFError, OSError):
            pass  # Fake transport failure cannot change the controller receipt.

    async def command(self, payload):
        try:
            return await self._command(payload)
        except InterviewerTransitionTimeout:
            # SessionAudio already owns the fault and withdrew capture admission.
            raise
        except Exception as error:
            self.error("SESSION-COMMAND", error, fatal=False)
            return {"accepted": False, "error": "SESSION-COMMAND"}

    async def _command(self, payload):
        engine = self.engine
        if (self.stop_requested() or not self.ready or engine is None
                or payload.get("session_id") != engine.scope.session_id):
            return {"accepted": False, "error": "stale_session"}
        command = payload.get("command")
        if command == "manual_question":
            refusal = {}
            accepted = engine.manual(payload.get("question", ""), payload.get("hint", ""),
                                     topic_id=payload.get("topic_id"),
                                     on_refusal=lambda code: refusal.update(error=code))
            return {"accepted": accepted, **refusal}
        if command == "cancel_answer":
            engine.cancel()
        elif command == "set_phone_reader_preferences":
            preferences = payload.get("preferences")
            if type(preferences) is not PhoneReaderPreferences:
                return {"accepted": False, "error": "invalid_preferences"}
            self.phone_reader_preferences = preferences
            return {"accepted": True}
        elif command == "select_topic":
            topic_id = payload.get("topic_id", "")
            if engine.select_topic(topic_id):
                return {"accepted": True, "topic_id": topic_id}
            return {"accepted": False}
        elif command == "cloud_usage_allow_research":
            # Authorization comes from the local desktop command only.
            return {"accepted": self.usage.allow_next_research()}
        elif command == "set_candidate_muted":
            muted, audio = payload.get("muted"), self.audio
            if type(muted) is not bool or audio is None or not audio.ready:
                return {"accepted": False, "error": "audio_not_ready"}

            def hide_candidate():
                engine.set_candidate_muted(True)
                self.send({"kind": "candidate_audio_state", "speaker": "CANDIDATE",
                           "muted": True, "request_id": payload.get("request_id"),
                           "session_id": engine.scope.session_id})

            try:
                confirmed = await audio.set_candidate_muted(
                    muted, key_getter=self.read_asr_key, on_muted=hide_candidate)
            except CloudAsrError as error:
                self.error(error.code, error, fatal=False)
                return {"accepted": False, "error": error.code}
            if not confirmed or self.stop_requested():
                return {"accepted": False, "error": "audio_not_ready"}
            engine.set_candidate_muted(muted)
            identity = {} if muted else self._capture_identity(TranscriptSpeaker.CANDIDATE)
            devices = getattr(audio, "devices", ()) if not muted else ()
            if len(devices) == 2 and devices[1]:
                identity["microphone_endpoint"] = devices[1]
            return {"accepted": True, "muted": muted, **identity}
        elif command == "set_interviewer_paused":
            paused, audio = payload.get("paused"), self.audio
            if type(paused) is not bool or audio is None or not audio.ready:
                return {"accepted": False, "error": "audio_not_ready"}

            def current():
                return (self.ready and not self.stop_requested() and
                        self.engine is engine and self.audio is audio)

            def confirm():
                if not current():
                    return False
                self.send({"kind": "audio_state", "session_id": engine.scope.session_id,
                           "interviewer_paused": paused, "request_id": payload.get("request_id"),
                           **self._capture_identity(TranscriptSpeaker.INTERVIEWER)})
                return True

            try:
                confirmed = await audio.set_interviewer_paused(
                    paused, key_getter=self.read_asr_key,
                    on_pause=partial(engine.audio_gap, TranscriptSpeaker.INTERVIEWER),
                    on_confirm=confirm)
            except OriginalEndpointUnavailable as error:
                self.error(error.code, error, fatal=False)
                return {"accepted": False, "error": "original_endpoint_unavailable"}
            if not confirmed or not current():
                return {"accepted": False, "error": "audio_not_ready"}
            return {"accepted": True, "interviewer_paused": paused}
        elif command == "screenshot_capture":
            if self._capture_task is not None:
                return {"accepted": False, "error": "image_capture_busy"}
            if len(self.images) >= self.capacity.image_count:
                return {"accepted": False, "error": "image_capacity"}
            window_id = getattr(self.settings, "screen_capture_window_id", "")
            backend = "wgc" if window_id else "gdi"
            self._capture_task = asyncio.create_task(asyncio.to_thread(
                _capture, self.capture_factory, getattr(self.settings, "screen_capture_display_id", ""),
                window_id=window_id,
                stop_requested=self.stop_requested, max_png_bytes=self.capacity.image_bytes))
            try:
                async with asyncio.timeout(_SCREEN_CAPTURE_SECONDS) as deadline:
                    image, code = await asyncio.shield(self._capture_task)
                    if asyncio.get_running_loop().time() >= deadline.when():
                        raise TimeoutError()
            except TimeoutError as error:
                if self.stop_requested():
                    return {"accepted": False, "error": "stale_session"}
                # Keep the original native close for shutdown, with no late image admission.
                self.error("WORKER-COMMAND-TIMEOUT", error, retryable=True, screenshot_backend=backend)
                return {"accepted": False, "error": "WORKER-COMMAND-TIMEOUT"}
            if code != "SCREEN-CAPTURE-RELEASE":
                self._capture_task = None
            if self.stop_requested() or not self.ready or self.engine is not engine:
                return {"accepted": False, "error": "stale_session"}
            if code:
                self.error(code, _CaptureReleaseError() if code == "SCREEN-CAPTURE-RELEASE" else RuntimeError(),
                           fatal=code == "SCREEN-CAPTURE-RELEASE", screenshot_backend=backend)
                return {"accepted": False, "error": code}
            if (sum(len(item.attachment.png_bytes) for item in self.images)
                    + len(image.attachment.png_bytes) > self.capacity.image_bytes):
                return {"accepted": False, "error": "SCREEN-CAPTURE-CAPACITY"}
            self.images.append(image)
            self._publish_screenshots(engine, screenshot_backend=backend)
        elif command == "screenshot_preview":
            image_id = payload.get("image_id")
            image = next((item for item in self.images if item.image_id == image_id), None)
            if image is None:
                return {"accepted": False, "error": "image_not_found"}
            return {"accepted": True, "image_id": image.image_id, "preview_png": image.attachment.png_bytes}
        elif command == "screenshot_remove":
            image_id = payload.get("image_id")
            index = next((index for index, item in enumerate(self.images) if item.image_id == image_id), None)
            if index is None:
                return {"accepted": False, "error": "image_not_found"}
            del self.images[index]
            self._publish_screenshots(engine)
        elif command == "screenshot_clear":
            if self._capture_task is not None:
                return {"accepted": False, "error": "image_capture_busy"}
            confirmed_ids = payload.get("confirmed_image_ids")
            if confirmed_ids is not None and confirmed_ids != tuple(item.image_id for item in self.images):
                return {"accepted": False, "error": "screenshot_batch_changed"}
            self.images.clear()
            self._publish_screenshots(engine)
        elif command == "screenshot_submit_batch":
            if self._capture_task is not None:
                return {"accepted": False, "error": "image_capture_busy"}
            if not self.images:
                return {"accepted": False, "error": "image_not_ready"}
            batch = tuple(self.images)
            if "screenshot_batch_id" in payload:
                presented = payload["screenshot_batch_id"]
                current_batch_id = self._pending_screenshot_batch_id()
                if presented != current_batch_id:
                    return {"accepted": False, "error": "screenshot_review_required",
                            **self._controller_batch()}
            elif payload.get("confirmed_image_ids") != tuple(item.image_id for item in batch):
                # The list displayed by Qt can lag behind a capture or removal.
                return {"accepted": False, "error": "screenshot_batch_changed"}
            try:
                queued = engine.queue_images(tuple(item.attachment for item in batch))
            except SessionCapacityError as error:
                self.error("SCREEN-QUESTION-CAPACITY", error, fatal=False)
                return {"accepted": False, "error": "SCREEN-QUESTION-CAPACITY"}
            if not queued:
                return {"accepted": False, "error": "image_not_ready"}
            self.images.clear()
            # Phone B has no desktop command receipt. Bind successful submission
            # to the ordered queue update, distinct from clearing or removing.
            self._publish_screenshots(engine, submitted_image_ids=tuple(item.image_id for item in batch))
        elif command in READING_COMMANDS:
            return self._navigate_phone(payload)
        elif command == "phone_connection":
            return {"accepted": await self.refresh_phone_info()}
        elif command == "phone_start":
            return self._start_phone()
        elif command == "phone_stop":
            try:
                await self._stop_phone()
            except Exception as error:
                self._publish_phone("error", error="PHONE-STOP")
                self.error("PHONE-STOP", error, fatal=False)
                return {"accepted": False, "error": "PHONE-STOP"}
        elif command == "phone_rotate_tokens":
            # Only the local pipe can send this command. HTTP admits a fixed
            # allowlist of reading and screenshot controls.
            return await self._rotate_phone_tokens(engine)
        elif command == "diagnostic":
            self.send({"kind": "diagnostic", "session_id": engine.scope.session_id,
                       "phase": engine.phase, "audio_ready": self.audio.ready,
                       "phone_endpoints": self.phone.endpoints if self.phone else (),
                       "complete_answers": len(engine.memory.complete_answers(engine.scope))})
        else:
            return {"accepted": False, "error": "unknown_command"}
        return {"accepted": True}


def _standby_material_current(paths, project, version, prepared, *, full):
    """Reopen the catalog so a version switch also revokes this worker."""
    registry = ProjectPackRegistry(paths)
    registry.require_current(project)
    if registry._local_version(project) != version:
        return False
    if full:
        # Metadata misses in-place changes with a restored mtime. Admission
        # always compares the contents against the frozen pack's digest.
        return not registry.has_material_change(project, prepared)
    if version:
        from ..knowledge.material_versions import version_registry

        registry = version_registry(paths, project, version)
    return registry._project_material_metadata_fingerprint(project) == prepared.material_stat_fingerprint


def _standby_requests(paths, settings, prepared, endpoint):
    settings = course.effective_settings(prepared, settings)
    # Load even for full-pack answers, which may need to downgrade at
    # admission. Never let a standby worker spawn a second Qwen server.
    retriever = prepared_passage_retriever(prepared, paths.models)
    if retriever is None:
        raise ValueError("standby_passage_index_unavailable")
    return SessionRequestFactory(prepared, settings, retriever=retriever, passage_model_root=paths.models,
                                 qwen_endpoint=endpoint, qwen_app_managed=True)


async def _wait_for_start(stop_event, standby, paths, settings, endpoint):
    """Hold local assets only until the desktop authorizes this exact worker."""
    project = settings.active_project_id
    requests = None
    admitted = False
    failure = -5
    try:
        if stop_event.is_set():
            return
        standby.stage.value = 1
        failure = -1
        registry = ProjectPackRegistry(paths)
        prepared = await asyncio.to_thread(registry.prepare_current, project)
        if prepared.context.project_id != project or not prepared.material_fingerprint:
            raise ValueError("standby_pack_identity")
        current = partial(_standby_material_current, paths, project, registry._local_version(project), prepared)
        if stop_event.is_set():
            return
        standby.stage.value = 2
        failure = -2
        requests = await asyncio.to_thread(_standby_requests, paths, settings, prepared, endpoint)
        if stop_event.is_set():
            return
        # STOP must cancel native preparation without retiring the
        # app-owned endpoint or letting a late cache load enter the scene.
        warming = asyncio.create_task(requests.prepare_standby())
        try:
            while not warming.done() and not stop_event.is_set():
                await asyncio.wait((warming,), timeout=0.05)
            if not stop_event.is_set():
                await warming
        finally:
            if not warming.done():
                warming.cancel()
            await asyncio.gather(warming, return_exceptions=True)
        if stop_event.is_set():
            return
        standby.stage.value = 3
        failure = -3
        # Only after the model is usable. Listing endpoints never opens them,
        # so the digest can run alongside the serial native probes.
        digest = asyncio.create_task(asyncio.to_thread(current, full=True))
        try:
            devices = await prepare_capture_devices(settings, stop_requested=stop_event.is_set)
            failure = -4
            if stop_event.is_set() or not await asyncio.shield(digest):
                return
        finally:
            # Cancelling a to_thread task cannot stop an in-flight disk read.
            # Drain it even on device failure, without masking that failure.
            await asyncio.gather(digest, return_exceptions=True)
        # Catch edits and catalog switches during enumeration. The click
        # still requires a fresh full digest even if metadata is unchanged.
        if stop_event.is_set() or not await asyncio.to_thread(current, full=False) or stop_event.is_set():
            return
        standby.stage.value = 4
        next_check = monotonic() + _STANDBY_RECHECK_SECONDS
        while not stop_event.is_set():
            failure = -2
            if settings.semantic_retrieval_model == "qwen4b" and not endpoint.ready:
                return
            failure = -4
            if standby.start.value:
                if not await asyncio.to_thread(current, full=True) or stop_event.is_set():
                    return
                failure = -2
                if settings.semantic_retrieval_model == "qwen4b" and not endpoint.ready:
                    return
                admitted = True
                return requests, devices
            if monotonic() >= next_check:
                if not await asyncio.to_thread(current, full=False):
                    return
                next_check = monotonic() + _STANDBY_RECHECK_SECONDS
            await asyncio.sleep(0.01)
    except (Exception, asyncio.CancelledError):
        # Before authorization the only public failure channel is a bounded
        # stage code. No exception text, project data or IPC is published.
        return
    finally:
        if not admitted:
            if not stop_event.is_set():
                standby.stage.value = failure
            if requests is not None:
                await requests.close_semantic_model()


async def _run_session(stop_event, connection, paths, settings, *, pack_factory=None,
                       provider_factory=None, audio_factory=None, phone_factory=None,
                       tokens_factory=None, asr_key_getter=None, address_reader=None, capture_factory=None,
                       phone_probe=None,
                       previous_scope=None, required_audio_endpoint=None, lane_recovery_used=None,
                       require_network_stability=False, paused_interviewer_endpoint=None, startup_failure_slot=None,
                       lost_audio_endpoint=None, answer_failure_slot=None, cleanup_progress_slot=None,
                       candidate_muted=False,
                       candidate_mute_intent=None, answer_preference_slot=None, application_phone=False,
                       qwen_endpoint=None, qwen_app_managed=False, transcript_count=None, standby=None,
                       recovering_scene=False, scene_microphone_id=None):
    """Inject local factories in tests; production keeps one provider client."""
    warm_requests = prepared_devices = None
    if standby is not None:
        local = await _wait_for_start(stop_event, standby, paths, settings,
                                      qwen_endpoint if qwen_app_managed else None)
        if local is None:
            return
        warm_requests, prepared_devices = local
        candidate_muted = bool(standby.muted.value)
        application_phone = bool(standby.phone.value)

    def candidate_mute_requested():
        return candidate_mute_intent is not None and bool(candidate_mute_intent.value)

    host = _Host(connection, settings, stop_requested=stop_event.is_set,
                 user_ended=getattr(stop_event, "user_ended", None), answer_failure_slot=answer_failure_slot,
                 worker_failure_slot=startup_failure_slot, transcript_count=transcript_count)
    host.pair_path = paths.mobile_role_pair_file
    host.phone_factory = phone_factory or SessionPhoneServer
    host.tokens_factory = tokens_factory or (lambda: load_or_create_role_tokens(
        paths.mobile_viewer_token_file, paths.mobile_controller_token_file,
        legacy_path=paths.mobile_web_token_file, pair_path=host.pair_path))
    host.phone_probe = phone_probe
    host.asr_key_reader = asr_key_getter or (lambda: CloudAsrKeyStore(paths.config).read())
    outbox = SessionOutbox(connection, stop_requested=stop_event.is_set)
    host.outbox = outbox
    if address_reader is not None:
        host.address_reader = address_reader
    if capture_factory is not None:
        host.capture_factory = capture_factory

    async def heartbeat():
        sequence = 0
        while True:
            sequence += 1
            produced_at = monotonic()
            if host.ready:
                status = {"kind": "cloud_usage", "session_id": host.engine.scope.session_id,
                          **host.usage.snapshot()}
                if timings := getattr(host.audio, "startup_ms", None):
                    status["audio_startup_ms"] = dict(timings)
                activity = getattr(host.audio, "activity_observation", None)
                if activity is not None:
                    status["audio_activity"] = activity()
                browser_activity = getattr(host.phone, "browser_activity", None)
                if browser_activity is not None:
                    status["phone_browser_activity"] = browser_activity()
                host.send(("progress", sequence, status, produced_at))
            else:
                host.send(("progress", sequence, None, produced_at))
            await asyncio.sleep(0.5)

    def preparing(detail: str) -> None:
        host.emit({"kind": "phase", "phase": "preparing", "stage": stage, "detail": detail})

    def audio_startup_progress(progress: AudioStartupStage) -> None:
        if not stop_event.is_set():
            suffix = {AudioStartupStage.DEVICES_SELECTED: "_enumerate",
                      AudioStartupStage.RECOGNITION_STARTED: "_asr",
                      AudioStartupStage.CAPTURE_BUFFERING: "_capture",
                      AudioStartupStage.FIRST_PCM: "_first_pcm",
                      AudioStartupStage.CAPTURE_OPENED: ("_capture", "_asr", "_first_pcm")}.get(progress)
            durations = {key: value for key, value in getattr(host.audio, "startup_ms", {}).items()
                         if suffix and key.endswith(suffix)}
            host.emit({"kind": "phase", "phase": "preparing", "stage": stage,
                       "detail": _AUDIO_STARTUP_DETAILS[progress], "audio_step": progress.value,
                       **({"audio_startup_ms": durations} if durations else {})})

    semantic_requests = warm_requests

    async def start():
        nonlocal stage, semantic_requests
        if stop_event.is_set():
            return
        if settings.asr_enabled is not True:
            host.error("START-ASR-DISABLED", ValueError(), retryable=False)
            return
        stage = "START-PACK"
        if warm_requests is None:
            preparing("读取当前项目资料")
            prepare = pack_factory or (lambda: ProjectPackRegistry(paths).prepare_current(settings.active_project_id))
            prepared = await asyncio.to_thread(prepare)
        else:
            prepared = warm_requests.prepared
        if stop_event.is_set():
            return
        stage = "START-ANSWER-CONTEXT"
        preparing("准备回答资料")
        effective_settings = course.effective_settings(prepared, settings)
        # Freeze project routing and its timeout policy at scene creation.
        # Subsequent settings/project edits belong to a later scene and must
        # not rewrite this provider's primary, standby or screenshot route.
        route_snapshot = project_route_snapshot(effective_settings, prepared.context.project_id)
        effective_settings = settings_for_project_route(
            effective_settings, prepared.context.project_id
        )
        strategy_downgraded = False
        if settings.deepseek_external_enabled:
            host.provider = provider_factory() if provider_factory else _make_session_answer_provider(
                effective_settings, paths,
                route_snapshot=route_snapshot,
                on_native_request_dispatch=host.usage.deepseek_dispatched,
                usage_totals=host.usage.totals,
                observe_answer_refusal=(partial(observe_answer_refusal_before_release, answer_failure_slot)
                                        if answer_failure_slot is not None else None),
                permit_optional_research=host.usage.permit_optional_research,
                stop_requested=stop_event.is_set,
            )
            if effective_settings.answer_material_strategy == "full_pack":
                try:
                    await asyncio.to_thread(host.provider.check_full_pack_admission, prepared.context.text)
                except DeepSeekProviderUnavailable as error:
                    if error.code != "full_pack_capacity":
                        raise
                    effective_settings = replace(effective_settings, answer_material_strategy="broad")
                    strategy_downgraded = True
                if stop_event.is_set():
                    return
        if warm_requests is not None:
            requests = warm_requests
            if host.provider is not None:
                requests.bind_provider(host.provider)
            if strategy_downgraded:
                requests.downgrade_full_pack()
        else:
            # Cold starts and recovery overlap the optional index with ASR.
            qwen_options = (dict(qwen_endpoint=qwen_endpoint, qwen_app_managed=True) if qwen_app_managed else {})
            requests = await asyncio.to_thread(
                SessionRequestFactory, prepared, effective_settings, provider=host.provider, passage_model_root=paths.models,
                defer_passage_index=True, **qwen_options,
            )
            if stop_event.is_set():
                return
            if settings.semantic_retrieval_model == "qwen4b":
                semantic_requests = requests
                requests.start_semantic_model()
        host.engine = SessionWorker(
            requests, host.provider, emit=host.emit, capacity=host.capacity,
            endpoint_policy=EndpointPolicy.from_settings(settings),
            supplement_policy=SupplementPolicy.from_settings(settings),
            retry_answers=settings.recovery_mode != "prompt_only",
            summarize_earlier_speech=settings.deepseek_spoken_summary_enabled,
            candidate_context_enabled=settings.effective_candidate_context_mode == "participate",
            candidate_muted=candidate_muted, candidate_mute_requested=candidate_mute_requested,
            read_answer_preferences=answer_preference_slot.read if answer_preference_slot is not None else None,
            read_final_delay_ms=(answer_preference_slot.read_final_delay_ms if answer_preference_slot is not None
                                 else lambda: settings.interviewer_final_delay_ms),
            stop_requested=lambda: stop_event.is_set() or host.disconnected)
        await host.engine.initialize()
        if stop_event.is_set():
            return
        prepare_index = requests.prepare_for_capture if host.provider is not None and warm_requests is None else None
        if audio_factory is not None and prepare_index is not None:
            # Injected capture adapters have no ASR handshake to overlap.
            await prepare_index()
            if stop_event.is_set():
                return
        stage = "START-AUDIO"
        preparing("正在检查语音识别设置")
        needs_asr = paused_interviewer_endpoint is None or (
            not candidate_muted and settings.effective_candidate_context_mode != "off")
        # A new scene prefers the previous device, but it can disappear again
        # after the idle return notification. Recovery keeps the original lock.
        recovering = (recovering_scene or previous_scope is not None or require_network_stability
                      or paused_interviewer_endpoint is not None)
        try:
            host.audio = (audio_factory or SessionAudio)(
                settings, prepared.context, host.read_asr_key() if needs_asr else "",
                scope=host.engine.scope, on_onset=host.engine.onset, on_final=host.engine.final,
                on_empty=host.settle_transcript, on_partial=host.preview_transcript,
                **({"prepared_devices": prepared_devices,
                    "clicked_at": getattr(getattr(standby, "clicked_at", None), "value", 0.0)}
                   if prepared_devices is not None else {}),
                **({"usage": host.usage, "required_endpoint": required_audio_endpoint if recovering else None,
                    "preferred_endpoint": None if recovering else required_audio_endpoint,
                    "recovering_scene": recovering, "scene_microphone_id": scene_microphone_id,
                    "recovery_key_getter": host.read_asr_key, "lane_recovery_used": lane_recovery_used,
                    "on_gap": host.audio_gap, "stop_requested": stop_event.is_set,
                    "on_replay_drained": lambda speaker: host.engine.set_audio_recovering(speaker, False),
                    "read_recovery_seconds": getattr(answer_preference_slot, "read_recovery_buffer_seconds", None),
                    "on_candidate_onset_confirmed": host.engine.confirm_candidate_onset,
                    "require_network_stability": require_network_stability,
                    "paused_interviewer_endpoint": paused_interviewer_endpoint,
                    "candidate_muted": candidate_muted,
                    "candidate_mute_requested": candidate_mute_requested,
                    "on_startup_progress": audio_startup_progress, "prepare_before_capture": prepare_index,
                    "startup_failure_slot": startup_failure_slot,
                    "lost_audio_endpoint": lost_audio_endpoint} if audio_factory is None else {}))
        except CloudAsrError as error:
            if not stop_event.is_set():
                remember_audio_start_failure(startup_failure_slot, error.code, retryable=error.retryable)
            raise
        try:
            if prepared_devices is None:
                preparing("正在枚举音频设备")
            await host.audio.start()
            if stop_event.is_set():
                return
            if not host.audio.ready:
                raise RuntimeError("ASR-NOT-READY")
        except Exception:
            # Enumeration can succeed even when opening the saved endpoint fails.
            options = getattr(host.audio, "device_options", {})
            if options:
                host.send({"kind": "devices", "device_options": options})
            raise
        host.ready = True
        scope = host.engine.scope
        if previous_scope is not None and previous_scope[:2] == (scope.project_id, scope.pack_epoch):
            # The browser already held the answer under its prior session ID.
            # The new worker receives only identity, never late audio or text.
            host.previous_session_id = previous_scope[2]
            host.previous_answer_ids = previous_scope[3]
        interviewer_paused = getattr(host.audio, "interviewer_paused", False)
        detail = "采音设备已打开 · 云识别任务已启动 · 正在监听"
        if interviewer_paused:
            detail = ("面试官收音已暂停 · 本人收音已启动" if needs_asr and not getattr(host.audio, "candidate_unavailable", False)
                      else "面试官收音已暂停 · 可手动提交问题")
        capture_ids = {}
        for speaker in (TranscriptSpeaker.INTERVIEWER, TranscriptSpeaker.CANDIDATE):
            identity = host._capture_identity(speaker)
            if identity:
                capture_ids[speaker.value] = identity["capture_id"]
        host.send({"kind": "ready", "session_id": scope.session_id,
                   "detail": detail, "interviewer_paused": interviewer_paused,
                   "candidate_muted": candidate_muted,
                   "audio_capture_ids": capture_ids,
                   **(host.audio.loopback_route() if hasattr(host.audio, "loopback_route") else {}),
                   **({"material_strategy_downgraded": True} if strategy_downgraded else {}),
                   "scope": {"project_id": scope.project_id, "pack_epoch": scope.pack_epoch,
                             "session_id": scope.session_id},
                   "topics": [{"id": item.project_id, "label": item.label}
                              for item in prepared.context.resume_projects],
                   "devices": host.audio.devices,
                   "device_options": getattr(host.audio, "device_options", ())})
        if getattr(host.audio, "candidate_unavailable", False):
            host.audio_gap(TranscriptSpeaker.CANDIDATE, "suspended", "ASR-AUDIO-SOURCE")
        stage = "SESSION-RUNTIME"
        if host.provider is None:
            host.send({"kind": "error", "code": "ANSWER-DISABLED"})
        if not application_phone:
            if settings.effective_phone_start_mode == "auto":
                host._start_phone()
            else:
                host._publish_phone_off()

    controller = asyncio.current_task()
    pending_cleanup = WorkerStopStage.OBSERVED
    no_stages = WorkerStopStage(0)

    def mark_cleanup(*, begin=no_stages, complete=no_stages):
        nonlocal pending_cleanup
        if cleanup_progress_slot is not None:
            pending_cleanup = (pending_cleanup | begin) & ~complete
            cleanup_progress_slot.value = int(pending_cleanup)

    def track_cleanup(stage, task):
        if cleanup_progress_slot is not None and not task.done():
            mark_cleanup(begin=stage)
            task.add_done_callback(lambda _: mark_cleanup(complete=stage))
        return task

    async def observe_stop():
        while not stop_event.is_set():
            await asyncio.sleep(0.02)
        mark_cleanup(begin=WorkerStopStage.PREPARING)
        host.ready = False
        host.images.clear()
        if host.engine is not None:
            host.engine.end()
        controller.cancel()  # A native capture thread remains subject to the parent's Job deadline.

    stop_watch = asyncio.create_task(observe_stop())
    pulse = asyncio.create_task(heartbeat())

    async def start_with_receipt():
        try:
            await start()
        except Exception as error:
            # The original startup task may finish before the IPC loop next
            # runs. Preserve its classification before any rollback yields.
            if not stop_event.is_set():
                retryable = bool(getattr(error, "retryable", isinstance(error, (OSError, TimeoutError))))
                remember_worker_failure(startup_failure_slot, stage, _failure_code(stage, error), retryable=retryable)
            raise

    startup = asyncio.create_task(start_with_receipt())
    command = None
    active_command = None
    command_queue = _SessionCommandQueue()
    phone_commands = set()

    def phone_command_done(task):
        phone_commands.discard(task)
        if not task.cancelled():
            task.exception()

    async def deliver_phone_request(payload):
        session, request_id = payload.get("session_id"), payload.get("request_id")
        if not host.ready or host.engine is None or session != host.engine.scope.session_id:
            return
        operation = payload.get("operation")
        if operation == "reader":
            result = host._reader_snapshot(include_block_count=False)
        elif operation == "controller":
            result = host._controller_snapshot()
        elif operation == "transcripts":
            result = host.phone_transcripts()
        elif operation == "command":
            control = payload.get("payload", {})
            if control.get("command") not in PHONE_SCENE_COMMANDS or control.get("session_id") != session:
                result = {"accepted": False, "error": "invalid_command"}
            else:
                result = await host._phone_command(control)
        else:
            return
        host.send({"kind": "application_phone_reply", "session_id": session,
                   "request_id": request_id, "result": result})

    command_receipt_names = {
        "phone_connection", "phone_stop", "phone_rotate_tokens", "manual_question", "select_topic",
        "set_interviewer_paused", "screenshot_capture", "screenshot_remove", "screenshot_clear",
        "set_candidate_muted", "set_phone_reader_preferences", "screenshot_preview", "screenshot_submit_batch",
    }

    def send_command_receipt(payload, result, *, queue_status=None, queue_admission=None):
        if stop_event.is_set():
            return
        name = payload.get("command")
        receipt = {"kind": "command_result", "request_id": payload.get("request_id"),
                   "command": name, **result}
        if queue_status is not None:
            receipt["queue_status"] = queue_status
        if queue_admission is not None:
            receipt["queue_admission"] = queue_admission
        if name in command_receipt_names:
            receipt["session_id"] = payload.get("session_id")
        host.send(receipt)

    def report_admission(payload, admission):
        """Reply synchronously for commands which cannot be applied."""
        if admission.get("accepted"):
            return
        result = {"accepted": False, "error": admission.get("error", "command_rejected"),
                  "queue_depth": admission.get("queue_depth", command_queue.depth)}
        send_command_receipt(payload, result, queue_status=admission.get("status", "rejected"))

    async def deliver(entry):
        payload = entry.payload
        try:
            if payload.get("command") in ("phone_rotate_tokens", "screenshot_capture",
                                         "set_interviewer_paused", "set_candidate_muted"):
                # These operations own deadlines for their original work.
                result = await host.command(payload)
            else:
                async with asyncio.timeout(15):
                    result = await host.command(payload)
        except InterviewerTransitionTimeout:
            return  # The original audio failure is reported by the worker loop.
        except TimeoutError as error:
            if not stop_event.is_set():
                host.error("WORKER-COMMAND-TIMEOUT", error, retryable=True)
            return
        except Exception as error:
            if not stop_event.is_set():
                host.error("SESSION-COMMAND", error, fatal=False)
            result = {"accepted": False, "error": "SESSION-COMMAND"}
        if not stop_event.is_set():
            # Admission and execution are distinct diagnostics.  The former
            # records whether a click entered the queue, while applied means
            # that its owner finished and produced the usual result payload.
            result = {**result, "queue_depth": command_queue.depth}
            send_command_receipt(payload, result, queue_status="applied",
                                 queue_admission=entry.admission_status)

    stage = "SESSION-START"
    try:
        while not stop_event.is_set() and not host.disconnected and not host.failed:
            if host.engine is not None and (failure := host.engine.failure_error) is not None:
                host.error("ANSWER-OWNER-FAILED", failure, retryable=True)
                break
            if outbox.failure is not None:
                raise outbox.failure
            if startup.done():
                await startup
                stage = "SESSION-RUNTIME"
            if host.audio is not None and host.audio.failure is not None and host.audio.failure.done():
                raise host.audio.failure.result()
            if command is not None and command.done():
                await command
                command = None
                active_command = None
            if command is None:
                next_entry = command_queue.pop_next()
                if next_entry is not None:
                    active_command = next_entry
                    command = asyncio.create_task(deliver(next_entry))
            # Keep draining a bounded burst while a long-running command is
            # active.  This is the path that avoids the former single-slot
            # overwrite when a user clicks several controls quickly.
            if application_phone or command is not None or command_queue.depth < command_queue.limit:
                for _ in range(16):
                    try:
                        if not connection.poll():
                            break
                        payload = connection.recv()
                    except (EOFError, BrokenPipeError):
                        # Only reads from the original command pipe prove its
                        # peer went away. Local startup errors keep their stage.
                        host.disconnected = True
                        break
                    if isinstance(payload, dict) and payload.get("kind") == "command":
                        admission = command_queue.admit(
                            payload, active_payload=active_command.payload if active_command else None)
                        replaced = admission.get("replaced")
                        if replaced is not None:
                            send_command_receipt(
                                replaced.payload,
                                {"accepted": False, "error": "command_replaced",
                                 "replaced_by_request_id": payload.get("request_id"),
                                 "queue_depth": command_queue.depth},
                                queue_status="replaced")
                        report_admission(payload, admission)
                        continue
                    if (application_phone and isinstance(payload, dict)
                            and payload.get("kind") == "application_phone_request" and len(phone_commands) < 8):
                        task = asyncio.create_task(deliver_phone_request(payload))
                        phone_commands.add(task)
                        task.add_done_callback(phone_command_done)
                if host.disconnected:
                    break
            await asyncio.sleep(0.02)
        if host.disconnected and (failure := outbox.failure) is not None:
            raise failure
    except asyncio.CancelledError:
        if not stop_event.is_set():
            raise
    except Exception as error:
        if outbox.failure is not None:
            # The broken channel cannot carry its own failure event. Preserve
            # a nonzero process outcome for the existing desktop owner.
            raise
        host.error(stage, error)
    finally:
        mark_cleanup(begin=WorkerStopStage.PREPARING)
        stop_watch.cancel()
        host.ready = False
        host.images.clear()
        if host.engine is not None:
            host.engine.end()  # Revoke all bodies before the first cleanup await.
            host._remember_answer_close_failure(host.engine.failure_error)
        startup_error = None
        if stage == "START-AUDIO" and not startup.done() and host.audio is not None:
            # The original audio owner records failure before awaiting its
            # shielded close. Cancelling that wait must preserve the failure.
            audio_failure = host.audio.failure
            if audio_failure is not None and audio_failure.done() and not audio_failure.cancelled():
                error = audio_failure.result()
                if isinstance(error, Exception):
                    startup_error = error
        startup.cancel()
        operations = [track_cleanup(WorkerStopStage.STARTUP, startup)]
        commands = tuple(phone_commands) if command is None else (command, *phone_commands)
        for task in commands:
            task.cancel()
        if commands:
            operations.append(track_cleanup(WorkerStopStage.COMMANDS, asyncio.gather(*commands, return_exceptions=True)))
        closes = {}
        cleanup_receipts = []

        async def close_owner(owner: str, operation):
            """Close one retained owner and return a bounded diagnostic receipt.

            The caller still receives a normal task result, so close-stage
            classification no longer depends on interpreting an arbitrary
            exception returned by ``gather``.  The first failure is retained in
            the receipt and later cleanup stages remain independent.
            """
            try:
                await operation
            except asyncio.CancelledError:
                return CleanupReceipt(owner=owner, confirmed=False, drained=False,
                                      stopped=False, error_code="CLEANUP-CANCELLED",
                                      first_failure="CLEANUP-CANCELLED")
            except Exception as error:
                code = str(getattr(error, "code", "") or "CLEANUP-FAILED")[:128]
                return CleanupReceipt(owner=owner, confirmed=False, drained=False,
                                      stopped=True, error_code=code, first_failure=code)
            return CleanupReceipt(owner=owner, confirmed=True, drained=True, stopped=True)

        if not application_phone:
            closes[WorkerCleanupFailure.PHONE] = asyncio.create_task(
                close_owner("phone", host._stop_phone(closing_session=True)))
        if host._capture_task is not None:
            closes[WorkerCleanupFailure.CAPTURE] = asyncio.create_task(
                close_owner("capture", host._close_capture()))
        if host.audio is not None:
            closes[WorkerCleanupFailure.AUDIO] = asyncio.create_task(close_owner(
                "audio", _close_audio_with_one_retry(host.audio)))
        if host.engine is not None:
            closes[WorkerCleanupFailure.ANSWER] = asyncio.create_task(
                close_owner("answer", host._close_answers()))

        close_semantic = (asyncio.create_task(close_owner(
                              "semantic", semantic_requests.close_semantic_model()))
                          if semantic_requests is not None else None)
        if close_semantic is not None:
            operations.append(track_cleanup(WorkerStopStage.SEMANTIC, close_semantic))
        operations.extend(track_cleanup(WorkerStopStage(step.value), task) for step, task in closes.items())
        mark_cleanup(complete=WorkerStopStage.PREPARING)
        await asyncio.gather(*operations, return_exceptions=True)
        failures = WorkerCleanupFailure(0)
        if close_semantic is not None:
            semantic_receipt = close_semantic.result() if not close_semantic.cancelled() else CleanupReceipt(
                owner="semantic", error_code="CLEANUP-CANCELLED", first_failure="CLEANUP-CANCELLED")
            cleanup_receipts.append(semantic_receipt)
            if not semantic_receipt.confirmed:
                failures |= WorkerCleanupFailure.ANSWER
        for step, task in closes.items():
            receipt = (task.result() if not task.cancelled() else CleanupReceipt(
                owner=step.name.lower(), error_code="CLEANUP-CANCELLED",
                first_failure="CLEANUP-CANCELLED"))
            cleanup_receipts.append(receipt)
            if not receipt.confirmed:
                failures |= step
                if not stop_event.is_set():
                    host.error("SESSION-CLOSE", RuntimeError(receipt.error_code or "CLEANUP-FAILED"), fatal=False)
        # The answer owner closes the shared provider. Retry only after that
        # owner has exited, or when startup never constructed it.
        if host.provider is not None and (host.engine is None or failures & WorkerCleanupFailure.ANSWER):
            mark_cleanup(begin=WorkerStopStage.PROVIDER)
            provider_receipt = await close_owner("provider", host.provider.aclose())
            cleanup_receipts.append(provider_receipt)
            if not provider_receipt.confirmed:
                failures |= WorkerCleanupFailure.PROVIDER
                if not stop_event.is_set():
                    host.error("SESSION-CLOSE", RuntimeError(
                        provider_receipt.error_code or "CLEANUP-FAILED"), fatal=False)
            mark_cleanup(complete=WorkerStopStage.PROVIDER)
        mark_cleanup(begin=WorkerStopStage.TEARDOWN)
        pulse.cancel()
        await asyncio.gather(pulse, stop_watch, return_exceptions=True)
        drain = not stop_event.is_set()
        mark_cleanup(begin=WorkerStopStage.IPC, complete=WorkerStopStage.TEARDOWN)
        try:
            await asyncio.to_thread(outbox.close, drain=drain)
        except Exception:
            failures |= WorkerCleanupFailure.IPC
        finally:
            mark_cleanup(begin=WorkerStopStage.TEARDOWN, complete=WorkerStopStage.IPC)
        # A prior send failure has its own runtime outcome. During STOP, pending
        # events are intentionally discarded and do not imply incomplete close.
        if drain and not stop_event.is_set() and not outbox.delivery_complete and outbox.failure is None:
            failures |= WorkerCleanupFailure.IPC
        # A failed writer cannot report its original send fault over the
        # same pipe. Keep it when STOP revoked reporting or a close also failed.
        if outbox.failure is not None and (failures or stop_event.is_set()):
            failures |= WorkerCleanupFailure.IPC
        # STOP revokes delivery of business packets even after outbox
        # admission. The original exit receipt independently keeps any
        # startup failure confirmed before the worker retired.
        if not stop_event.is_set():
            startup_error = None
        elif startup_error is None and not startup.cancelled():
            startup_error = startup.exception()
        if failures or startup_error is not None:
            raise WorkerCleanupError(
                failures, startup_failure=stage if startup_error is not None else None,
                cleanup_receipts=tuple(cleanup_receipts),
            ) from (startup_error if startup_error is not None else outbox.failure)
    if outbox.failure is not None:
        raise outbox.failure
