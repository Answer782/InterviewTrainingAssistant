"""Local checks for the saved scene, with no audio capture or cloud work."""

import asyncio
import queue
import threading
from dataclasses import dataclass

from ..asr.cloud_protocol import CloudAsrConfig
from ..audio.device_selection import resolve_audio_device_selection
from ..audio.factory import list_audio_devices, list_confirmed_microphone_devices
from ..audio.types import AudioDevice, AudioDeviceKind
from ..config import SettingsLoadState
from ..knowledge.project_registry import ProjectPackRegistry
from ..mobile.dual_phone import RoleTokenSet
from ..web.session_phone_server import SessionPhoneServer

LOCAL_ROWS = ("config", "project", "audio")
PHONE_ROWS = ("phone_a", "phone_b")
PREFLIGHT_ROWS = LOCAL_ROWS + PHONE_ROWS
PROJECT_PREFLIGHT_READY = "当前项目资料已通过本地校验。"
PHONE_PREFLIGHT_READY = "本机角色页面可访问。局域网、正式端口及实体手机仍待检查。"


@dataclass(frozen=True)
class AudioPreflightResult:
    message: str
    failed_roles: tuple[str, ...]


@dataclass(frozen=True)
class AudioInventory:
    """The latest local enumeration, with an independent result for each route."""

    microphones: tuple[tuple[str, str], ...] | None = None
    loopbacks: tuple[tuple[str, str], ...] | None = None
    recommended_microphone: str | None = None
    recommended_loopback: str | None = None
    default_playback: str | None = None


async def inspect_audio_inventory(stopping) -> AudioInventory:
    """Enumerate without opening a recorder, changing settings or contacting a service."""
    async def scan(kind: AudioDeviceKind) -> tuple[tuple[AudioDevice, ...] | None, str | None]:
        if stopping():
            return None, None
        try:
            return await _read_audio_devices(kind)
        except Exception:
            return None, None

    microphones, microphone = await scan(AudioDeviceKind.MICROPHONE)
    loopbacks, loopback = await scan(AudioDeviceKind.LOOPBACK)
    return AudioInventory(
        microphones=tuple((item.device_id, item.name) for item in microphones) if microphones is not None else None,
        loopbacks=tuple((item.device_id, item.name) for item in loopbacks) if loopbacks is not None else None,
        recommended_microphone=microphone,
        recommended_loopback=loopback,
        default_playback=next((item.name for item in loopbacks or () if item.is_default), None),
    )


async def _read_audio_devices(kind: AudioDeviceKind, saved_id: str | None = None):
    microphone = kind is AudioDeviceKind.MICROPHONE
    devices = (await list_confirmed_microphone_devices(bounded=True) if microphone
               else await list_audio_devices(kind))
    selection = resolve_audio_device_selection(
        microphone_devices=devices if microphone else (),
        loopback_devices=() if microphone else devices,
        saved_microphone_device_id=saved_id if microphone else None,
        saved_loopback_device_id=None if microphone else saved_id,
    )
    return devices, selection.microphone_device_id if microphone else selection.loopback_device_id


def check_saved_scene(settings_store, paths, rows: tuple[str, ...], *,
                      stop_requested=None, expected_project=None) -> dict[str, str | AudioPreflightResult]:
    """Check only the selected rows, against a fresh read of saved settings."""
    stopping = stop_requested or (lambda: False)
    if stopping():
        return {}
    loaded = settings_store.load_result()
    settings = loaded.settings if loaded.state is SettingsLoadState.VALID else None
    if settings is None:
        message = "请先修复并保存本地设置，再复查。"
        return {row: message for row in rows}
    results = {}
    if "config" in rows:
        results["config"] = _check_saved_config(settings)
    if "project" in rows and not stopping():
        if expected_project is not None and settings.active_project_id != expected_project:
            results["project"] = "已保存项目已变更，请重新打开设置后复查。"
        else:
            try:
                ProjectPackRegistry(paths).prepare_current(settings.active_project_id)
            except Exception:
                results["project"] = "资料校验未通过。请核对当前项目或试用的资料包。"
            else:
                results["project"] = PROJECT_PREFLIGHT_READY
    if "audio" in rows and not stopping():
        results["audio"] = asyncio.run(_check_audio_endpoints(settings, stopping))
    return results


def _check_saved_config(settings) -> str:
    if not settings.asr_enabled:
        return "云语音识别已关闭。请在「云服务与模型」启用并保存。"
    if not settings.cloud_asr_endpoint:
        return "设置可读，尚未填写云 ASR 地址。"
    try:
        CloudAsrConfig(settings.cloud_asr_endpoint, model=settings.asr_model,
                       silence_ms=settings.cloud_asr_silence_ms, vad_model=settings.cloud_asr_vad_model,
                       context=settings.cloud_asr_context,
                       vocabulary=tuple((term, 3) for term in settings.cloud_asr_vocabulary))
    except ValueError:
        return "云 ASR 地址或参数无效。请在设置中核对后复查。"
    return "已通过本地校验。"


async def _check_audio_endpoints(settings, stopping) -> str | AudioPreflightResult:
    failed_roles = []

    async def check(kind, saved_id, role):
        if stopping():
            return "已撤销"
        try:
            devices, device_id = await _read_audio_devices(kind, saved_id)
        except Exception:
            if stopping():
                return "已撤销"
            failed_roles.append(role)
            return "枚举失败"
        if device_id is None:
            return "未找到设备"
        if saved_id and saved_id != device_id:
            name = next(item.name for item in devices if item.device_id == device_id)
            return f"原设备不可用，将自动使用 {name}"
        return "已枚举到设备"

    loopback = await check(AudioDeviceKind.LOOPBACK, settings.loopback_device_id, "INTERVIEWER")
    microphone = "已关闭"
    if settings.effective_candidate_context_mode != "off":
        microphone = await check(AudioDeviceKind.MICROPHONE, settings.microphone_device_id, "CANDIDATE")
    message = f"面试官回环：{loopback}。本人麦克风：{microphone}。实际采音请在「音频与识别」点击会前试音。"
    return AudioPreflightResult(message, tuple(failed_roles)) if failed_roles else message


_PHONE_CLOSE_UNCONFIRMED = "临时手机服务关闭未确认。请重新检查。"
PHONE_ROUTE_NOT_CHECKED = "未检测 · 可检查本机角色页面"


@dataclass(frozen=True)
class PhoneRouteResult:
    message: str
    close_pending: bool | None = None


class PhoneRouteCheck:
    """Keep the original server on its original event loop through rechecks."""

    def __init__(self):
        self._server: SessionPhoneServer | None = None

    async def close(self) -> bool:
        if self._server is not None:
            try:
                await self._server.close()
            except asyncio.CancelledError:
                # A cancelled close is an unconfirmed cleanup, not permission
                # to let the desktop worker die with a permanently pending
                # status.  The caller can retry the check or force the scene
                # shutdown explicitly.
                return False
            except Exception:  # noqa: BLE001 - cleanup must report unconfirmed, never kill the worker
                return False
            self._server = None
        return True

    async def check(self, role: str) -> PhoneRouteResult:
        if role not in {"a", "b"}:
            raise ValueError("unknown phone role")
        if self._server is not None:
            if await self.close():
                return PhoneRouteResult("上一轮临时手机服务已关闭。请再次检查角色页面。", close_pending=False)
            return PhoneRouteResult(_PHONE_CLOSE_UNCONFIRMED, close_pending=True)

        async def refuse_command(_payload):
            return {"accepted": False, "error": "preflight_only"}

        tokens = RoleTokenSet.generate()
        server = self._server = SessionPhoneServer(dict, refuse_command, tokens=tokens)
        try:
            ((address, port),) = await server.start("127.0.0.1", 0)
            token = tokens.viewer_token if role == "a" else tokens.controller_token
            passed = await server.probe_phone_page(address, port, role, token)
        except (OSError, RuntimeError, ValueError):
            passed = False
        finally:
            closed = await self.close()
        if not closed:
            return PhoneRouteResult(_PHONE_CLOSE_UNCONFIRMED, close_pending=True)
        if passed:
            return PhoneRouteResult(PHONE_PREFLIGHT_READY)
        return PhoneRouteResult("本机角色页面未通过。请重新检查。")


class PhonePreflight:
    """One desktop-owned thread for the temporary phone check and its close."""

    def __init__(self, results):
        self._results = results
        # The desktop admits one check. Reserve the second slot for Full Exit.
        self._requests = queue.Queue(maxsize=2)
        self._stopping = threading.Event()
        self._request_lock = threading.Lock()
        self._sentinel_enqueued = False
        self._cleanup_confirmed = False
        self._thread = threading.Thread(target=self._run, name="phone-preflight", daemon=True)
        self._thread.start()

    def submit(self, request: str, rows: tuple[str, ...]) -> None:
        if self._stopping.is_set() or not self._thread.is_alive():
            raise RuntimeError("phone preflight is not accepting checks")
        try:
            self._requests.put_nowait((request, rows))
        except queue.Full as error:
            # A full queue is a caller-visible backpressure result.  It must
            # not turn into an unhandled queue.Full traceback on the UI thread.
            raise RuntimeError("phone preflight queue is full") from error

    def request_close(self) -> None:
        # This method can be called by both the normal close path and the
        # emergency tray-exit path.  Make it idempotent and avoid spinning on
        # a full queue after the worker has already terminated.
        with self._request_lock:
            if self._stopping.is_set():
                return
            self._stopping.set()
            if not self._thread.is_alive():
                return
            # Closing must remain reliable even when two checks are queued
            # while the worker is still inside a slow check.  Once stopping is
            # set, queued checks are deliberately discarded.  Drain the queue
            # in one pass while preserving an already queued sentinel.  This
            # matters when a second close request races with the first one or
            # when a test/owner has already placed the sentinel while waiting.
            saw_sentinel = False
            while True:
                try:
                    item = self._requests.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    saw_sentinel = True
            if saw_sentinel:
                # The drain removed the already queued sentinel along with
                # stale work.  Put exactly one sentinel back so the worker is
                # still released even when this close call raced its owner.
                while True:
                    try:
                        self._requests.put_nowait(None)
                    except queue.Full:
                        try:
                            item = self._requests.get_nowait()
                        except queue.Empty:
                            continue
                        if item is None:
                            # We removed another owner's sentinel while
                            # making room.  Reinsert it before returning.
                            continue
                        continue
                    else:
                        break
                self._sentinel_enqueued = True
                return
            # The worker may be in get() or may consume a stale item between
            # the drain and this put.  The queue is now empty in the normal
            # path, so this insertion cannot expose queue.Full to the UI.
            try:
                self._requests.put_nowait(None)
            except queue.Full:
                # A foreign producer filled the queue after the drain.  Keep
                # retrying only after dropping its stale work item, and never
                # remove a sentinel that another owner has already queued.
                while True:
                    try:
                        item = self._requests.get_nowait()
                    except queue.Empty:
                        try:
                            self._requests.put_nowait(None)
                        except queue.Full:
                            continue
                        self._sentinel_enqueued = True
                        return
                    if item is None:
                        self._sentinel_enqueued = True
                        return
                    try:
                        self._requests.put_nowait(None)
                    except queue.Full:
                        continue
                    self._sentinel_enqueued = True
                    return
            self._sentinel_enqueued = True

    def stop_status(self) -> str:
        if self._thread.is_alive():
            return "pending"
        return "confirmed" if self._cleanup_confirmed else "unconfirmed"

    def _run(self) -> None:
        check = PhoneRouteCheck()
        confirmed = False
        try:
            with asyncio.Runner() as runner:
                try:
                    while (item := self._requests.get()) is not None:
                        if self._stopping.is_set():
                            continue
                        request, rows = item
                        results = {}
                        for row in rows:
                            if self._stopping.is_set():
                                break
                            try:
                                results[row] = runner.run(check.check(row[-1]))
                            except asyncio.CancelledError:
                                results[row] = "本机检查已取消。"
                            except Exception:
                                results[row] = "本机检查失败。请重试。"
                        try:
                            self._results.put((request, results))
                        except BaseException:  # noqa: BLE001 - close the worker even if the UI sink is gone
                            # The result sink may be torn down during full
                            # exit.  Losing a late preflight result is safer
                            # than abandoning the server close and leaving the
                            # worker marked pending forever.
                            continue
                finally:
                    try:
                        confirmed = bool(runner.run(check.close()))
                    except BaseException:
                        # Cleanup must always settle to an explicit
                        # unconfirmed state even if a result sink, queue, or
                        # third-party close implementation raises outside the
                        # normal Exception hierarchy.
                        confirmed = False
        finally:
            self._cleanup_confirmed = confirmed
