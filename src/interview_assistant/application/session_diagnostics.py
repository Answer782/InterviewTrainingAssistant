"""Safe, finite projections for the current desktop diagnostic report."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Thread
from time import sleep, time
from uuid import uuid4

DETAIL_SECONDS = 10 * 60
REPORT_CATEGORIES = (
    "运行构建标识、相对时间、应用阶段与有限错误代码",
    "导出及已记录故障的本机日期时间",
    "开场、结束、答题、收音、截图、试音和手机连接的动作名称及已观察结果",
    "有界进程、清场、阶段耗时与应用栈帧元数据",
)
MATERIAL_MISMATCH_CATEGORY = "资料隔离故障的项目标识和语义索引文件名"
DETAIL_CATEGORY = "本场详细事件的心跳序号和距上次进展的时间"
AUDIO_FAILURE_CATEGORY = "音频故障的收音角色、采集阶段和可取得的 Windows 返回码"
SESSION_STATUS_CATEGORY = "本场实际运行时长、两路收音活动与恢复计数"
SCREENSHOT_BACKEND_LABELS = {"gdi": "GDI 显示器截图", "wgc": "Windows Graphics Capture 窗口截图"}
_ANSWER_TIMEOUT_LABELS = {
    "first_content_timeout": "首段正文等待期限",
    "read_timeout": "响应读取期限",
    "request_timeout": "请求总时限",
    "connect_timeout": "服务连接期限",
    "pool_timeout": "等待连接池期限",
}
ACTION_LABELS = {
    "start_session": "请求开始本场",
    "end_session": "请求结束本场",
    "full_exit": "请求完全退出",
    "audio_probe": "请求试音",
    "phone_connection": "请求手机连接",
    "phone_start": "开启手机服务",
    "phone_stop": "关闭手机服务",
    "phone_rotate_tokens": "更换手机 A/B 令牌",
    "manual_question": "提交手动问题",
    "cancel_answer": "取消回答",
    "pause_interviewer": "暂停面试官收音",
    "resume_interviewer": "恢复面试官收音",
    "set_interviewer_paused": "切换面试官收音",
    "screenshot_capture": "捕获截图",
    "screenshot_submit_batch": "提交截图批次",
    "screenshot_clear": "清空待发截图",
    "screenshot_remove": "移除待发截图",
}
EVENT_LABELS = {
    "ready": "本场已就绪",
    "question_submitted": "语音问题已发出",
    "answer_retry": "重试回答",
    "answer_result": "得到回答终态",
    "error": "报告错误",
    "fatal": "后台故障",
    "stop_result": "清场结果",
    "phase": "阶段变化",
    "phone": "手机服务状态",
    "audio_gap": "识别连接间隔",
}
ACTION_STATUSES = {
    "requested": "已请求",
    "queued": "已进入本机命令队列",
    "executed": "已确认操作",
    "refused": "操作未接纳",
    "cancelled": "操作已撤销",
}
_AUDIO_ROLES = {"INTERVIEWER": "面试官回环", "CANDIDATE": "本人麦克风"}
_STARTUP_AUDIO_STEPS = {
    "devices_selected": ("enumerate", "枚举音频设备完成"),
    "capture_buffering": ("capture", "采音设备已打开，云识别连接中"),
    "waiting_pcm": ("", "开场超过 1 秒，仍在等待首帧"),
    "first_pcm": ("first_pcm", "开场至收到首帧"),
    "verifying_network": ("", "核验云识别连接"),
    "recognition_started": ("asr", "云识别连接完成"),
    "capture_opened": ("capture", "打开采音设备完成"),
}
_AUDIO_STATUSES = {
    "reconnecting": "正在重连", "resumed": "已恢复采音", "suspended": "已暂停本人识别", "padded": "短缺口已补静音",
}
_SAFE_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,95}\Z")
_APP_FRAME_MODULE = re.compile(r"interview_assistant(?:\.[A-Za-z_][A-Za-z0-9_]*)+\Z")
_APP_FRAME_FUNCTION = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,95}\Z")
_PYTHON_FRAME_NAMES = frozenset({"<module>", "<lambda>", "<listcomp>", "<setcomp>", "<dictcomp>", "<genexpr>"})
_BUILD_MAX_BYTES = 128 * 1024 * 1024
_AUTOMATIC_REPORT_NAME = re.compile(r"session-diagnostic-\d{8}-\d{6}-[0-9a-f]{32}(?:-guardian)?\.json\Z")
_REPORT_READ_LIMIT = 256 * 1024
_THIRTY_DAYS = 30 * 24 * 60 * 60
_CAPTURE_STATUS_LABELS = {
    "waiting_pcm": "设备已打开，等待首帧",
    "quiet": "采音中，当前静音",
    "sound_sent": "已送出声音",
    "waiting_final": "等待识别确认",
    "reconnecting": "正在重连",
    "paused": "已暂停",
}
_GUI_FAULT_LABELS = {
    "heartbeat_timeout": "窗口事件循环超过进展期限",
    "startup_no_progress": "窗口启动时未报告首次进展",
    "process_exited": "桌面进程异常退出",
}
_CLEANUP_FAILURE_LABELS = {
    "audio": "音频设备或采音任务",
    "answer": "回答服务",
    "phone": "手机服务",
    "capture": "截图任务",
    "provider": "云服务连接",
    "ipc": "后台通信",
}
_PENDING_CLEANUP_LABELS = {
    **_CLEANUP_FAILURE_LABELS,
    "audio": "采音与语音识别",
    "answer": "答题任务与模型连接",
    "preparing": "撤销本场任务",
    "startup": "停止尚在启动的任务",
    "commands": "结束在途命令",
    "semantic": "关闭本地语义任务",
    "teardown": "工作进程退出收尾",
}
_QUESTION_STAGES = {
    "voice_course_append": "本人尚未答完或边界未确认，保留原文合入当前题",
    "voice_course_new": "模型判定本人已答完，另起一题",
    "voice_before_first_body": "首字前收到补充发言，合并后重新计时",
    "voice_explicit_append": "相邻语音明确补充当前题，沿用题号",
    "voice_explicit_new_question": "语音明确转入独立问题，另起一题",
    "voice_onset_at_or_before_body": "起音未越过最后正文发布时间，合入当前题",
    "voice_onset_after_body": "起音越过最后正文发布，另起一题",
    "voice_after_audio_gap": "声道断续后另起一题",
    "voice_new_question": "没有可合并的当前题",
    "voice_retained_body_boundary": "起音落在保留的旧题边界，修订旧题",
    "voice_exact_transcript_source": "原语音来源的修订，更新原题",
}
_STAGE_LABELS = {
    "summary_billing_unavailable": "口述摘要计费不可用，已暂停后台摘要",
    "START-PACK": "正在准备项目资料",
    "START-ANSWER-CONTEXT": "正在准备答题服务",
    "START-AUDIO": "正在准备收音",
    "SESSION-RUNTIME": "本场运行期间",
    "audio_probe_capture": "会前试音采集",
    "audio_probe_cloud": "会前语音识别测试",
    "worker_pipe_read": "读取后台通信",
    "worker_pipe_write": "写入后台通信",
}


class AutomaticDiagnosticWriter:
    """Write sanitized snapshots off the desktop loop and coalesce incident updates."""

    def __init__(self):
        self._jobs = {}
        self._ready = Condition()
        self._thread = None
        self._drained = Event()
        self._drained.set()
        self._write_failed = False

    def submit(self, target: Path, report: dict, *, retention: str | None = None) -> None:
        urgent = report.get("incident", {}).get("kind") == "worker_fault"
        with self._ready:
            # Keep room for the retiring worker's incident while ordinary
            # warnings use the queue. Its newest snapshot also includes cleanup.
            if target not in self._jobs and len(self._jobs) >= (34 if urgent else 32):
                self._write_failed = True
                logging.getLogger(__name__).warning("Automatic diagnostic writer queue is full")
                return
            if self._thread is None:
                thread = Thread(target=self._run, name="session-diagnostics", daemon=True)
                try:
                    thread.start()
                except RuntimeError:
                    self._write_failed = True
                    logging.getLogger(__name__).warning("Automatic diagnostic writer could not start")
                    return
                self._thread = thread
            self._jobs[target] = report, urgent, retention
            self._drained.clear()
            self._ready.notify()

    def wait(self, seconds: float) -> bool:
        """Return whether queued reports drained successfully within the wait."""
        if not self._drained.wait(seconds):
            return False
        with self._ready:
            return not self._write_failed

    def _run(self) -> None:
        while True:
            with self._ready:
                if not self._jobs:
                    self._drained.set()
                    if not self._ready.wait_for(lambda: bool(self._jobs), timeout=0.2):
                        self._thread = None
                        return
                target = next((path for path, (_, urgent, _) in self._jobs.items() if urgent), next(iter(self._jobs)))
                report, urgent, retention = self._jobs.pop(target)
            try:
                try:
                    write_diagnostic_report(target, report)
                except PermissionError:
                    # A short Windows sharing lock can interrupt replacement.
                    # If cleanup finished meanwhile, retry its newer report.
                    sleep(0.05)
                    with self._ready:
                        report, _, retention = self._jobs.pop(target, (report, urgent, retention))
                    write_diagnostic_report(target, report)
            except (OSError, TypeError, ValueError):
                with self._ready:
                    self._write_failed = True
                logging.getLogger(__name__).warning("Automatic diagnostic could not be saved")
            else:
                if retention is not None and target.parent.name == "automatic-diagnostics":
                    with self._ready:
                        protected = frozenset((target, *self._jobs))
                    try:
                        prune_automatic_diagnostics(target.parent, retention, protected=protected)
                    except OSError:
                        logging.getLogger(__name__).warning("Automatic diagnostic retention not confirmed")


def automatic_diagnostic_path(logs: Path, *, guardian: bool = False) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    suffix = "-guardian" if guardian else ""
    return logs / "automatic-diagnostics" / f"session-diagnostic-{timestamp}-{uuid4().hex}{suffix}.json"


def _automatic_reports(directory: Path) -> list[tuple[Path, float]]:
    try:
        status = directory.lstat()
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(status.st_mode) or (
        getattr(status, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        return []
    reports = []
    with os.scandir(directory) as files:
        for entry in files:
            if not _AUTOMATIC_REPORT_NAME.fullmatch(entry.name):
                continue
            try:
                status = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(status.st_mode):
                reports.append((Path(entry.path), status.st_mtime))
    return sorted(reports, key=lambda item: (item[1], item[0].name), reverse=True)


def prune_automatic_diagnostics(directory: Path, policy: str, *,
                                protected: frozenset[Path] = frozenset()) -> None:
    """Retire published automatic reports, excluding queued or unfinished incidents."""
    reports = _automatic_reports(directory)
    if policy == "days_30":
        cutoff = time() - _THIRTY_DAYS
        expired = (path for path, modified in reports if modified < cutoff)
    else:
        expired = (path for path, _ in reports[10:])
    for path in expired:
        if path in protected:
            continue
        report = _read_automatic_report(path)
        if report is not None and not (report.get("incident") or {}).get("cleanup_pending"):
            path.unlink(missing_ok=True)


def _read_automatic_report(path: Path) -> dict | None:
    try:
        with path.open("rb") as stream:
            content = stream.read(_REPORT_READ_LIMIT + 1)
        value = json.loads(content) if len(content) <= _REPORT_READ_LIMIT else None
    except (LookupError, OSError, ValueError, RecursionError):
        return None
    if isinstance(value, dict) and value.get("schema_version") == 2 and isinstance(value.get("incident"), dict):
        return value
    return None


def recent_automatic_diagnostics(directory: Path) -> tuple[tuple[Path, ...], dict | None]:
    """List recent files and read the latest guardian incident on explicit preview."""
    try:
        reports = tuple(path for path, _ in _automatic_reports(directory))
    except OSError:
        return (), None
    recent = reports[:10]
    # Verify the nearby legacy files and older files that name the guardian.
    for path in (*recent, *(path for path in reports[10:] if path.name.endswith("-guardian.json"))):
        report = _read_automatic_report(path)
        if report is not None and report["incident"].get("kind") == "desktop_fault":
            return recent, report
    return recent, None


def unconfirmed_stop_resources(result: dict) -> tuple[str, ...]:
    if not result:
        return ()
    fields = (("process_tree", "released", "进程树"), ("handles", "closed", "进程句柄"))
    resources = [label for key, value, label in fields if result.get(key) != value]
    if result.get("listening_ports") not in {"released", "not_tracked"}:
        resources.append("监听端口")
    failures = result.get("cleanup_failures", ())
    resources.extend(_CLEANUP_FAILURE_LABELS.get(key, "后台服务") for key in failures)
    if result.get("service_cleanup") in {"failed", "unconfirmed", "forced"} and not failures:
        resources.append("后台服务关闭")
    return tuple(dict.fromkeys(resources))


def stop_summary(result: dict, *, pending: bool = False) -> str:
    if not result:
        return "正在核对" if pending else "没有清场回执"
    resources = unconfirmed_stop_resources(result)
    if resources:
        return ("仍在核对：" if pending else "未确认释放：") + "、".join(resources)
    if result.get("service_cleanup") == "confirmed":
        return "已确认相关进程资源及后台服务释放"
    return "已确认相关进程资源释放"


def diagnostic_overview(report: dict, guardian_report: dict | None = None) -> str:
    """Render only the reported first cause, cleanup proof and measured counters."""
    # Preview is also used on partially written and legacy files.  Treat a
    # malformed outer value as an empty report instead of letting a diagnostic
    # window fail while trying to explain the original failure.
    report = _mapping_or_empty(report)
    guardian_report = _mapping_or_empty(guardian_report) or None
    lines = []
    incident = _mapping_or_empty(report.get("incident"))
    fault = _mapping_or_empty(report.get("last_worker_fault"))
    issue = _mapping_or_empty(report.get("latest_issue"))
    context = report.get("last_worker_fault_context") if fault else {
        "audio_speaker": issue.get("speaker"), "worker_stage": issue.get("stage"),
        "recorded_at": issue.get("recorded_at"),
    }
    context = _mapping_or_empty(context)
    code = safe_label(fault.get("code")) or safe_label(incident.get("code")) or safe_label(issue.get("code"))
    if code:
        lines.append("故障定位")
        facts = [code]
        if location := diagnostic_location(context.get("audio_speaker"), context.get("worker_stage")):
            facts.append(location)
        if timestamp := _recorded_time(context.get("recorded_at") or report.get("exported_at")):
            facts.append(timestamp)
        lines.append(" · ".join(facts))
    result = _mapping_or_empty(incident.get("cleanup_result") or report.get("latest_stop"))
    if result or incident.get("cleanup_pending") is True:
        lines.append("最近清场 · " + stop_summary(result, pending=incident.get("cleanup_pending") is True))
    pending_stages = result.get("cleanup_pending_at_force")
    if isinstance(pending_stages, (list, tuple)):
        labels = [_PENDING_CLEANUP_LABELS[stage] for stage in pending_stages
                  if isinstance(stage, str) and stage in _PENDING_CLEANUP_LABELS]
        if labels:
            lines.append("发出强制停止时仍在等待 " + "、".join(labels))
    events = tuple(item for item in (report.get("events", ()) or ())
                   if isinstance(item, dict))
    if capture := next((item for item in reversed(events) if item.get("screenshot_backend")), None):
        backend = safe_label(capture.get("screenshot_backend"))
        lines.append("最近截图后端 · " + SCREENSHOT_BACKEND_LABELS.get(backend, "未知截图后端"))
    if failed_capture := next((item for item in reversed(events)
                               if item.get("screenshot_backend") and item.get("code")), None):
        backend = safe_label(failed_capture.get("screenshot_backend"))
        code_label = safe_label(failed_capture.get("code")) or "UNKNOWN"
        lines.append(f"最近截图失败 · {SCREENSHOT_BACKEND_LABELS.get(backend, '未知截图后端')} · {code_label}")
    for event in reversed(events):
        if failure := _answer_failure_detail(event):
            prefix = "最近回答数据限制" if event.get("code") == "sse_response_too_large" else "最近回答超时"
            lines.append(prefix + " · " + failure)
            break
    if attempts := report.get("automatic_worker_reopens"):
        lines.append(f"本场后台自动重开 {attempts} 次。")
    if status := _mapping_or_empty(report.get("session_status")):
        elapsed_ms = status.get("elapsed_ms")
        if type(elapsed_ms) is int and elapsed_ms >= 0:
            lines.append(f"本场运行 {elapsed_ms // 1000} 秒")
        audio = status.get("audio")
        if not isinstance(audio, dict):
            audio = {}
        for speaker, raw_lane in audio.items():
            lane = _mapping_or_empty(raw_lane)
            capture = _CAPTURE_STATUS_LABELS.get(safe_label(lane.get("state")), "状态未确认")
            role = _AUDIO_ROLES.get(safe_label(speaker), "未知音频角色")
            reconnects = lane.get("reconnects")
            reconnect_text = str(reconnects) if type(reconnects) is int and reconnects >= 0 else "未确认"
            row = f"{role} · {capture} · 恢复 {reconnect_text} 次"
            if (last_sound_at := lane.get("last_sound_elapsed_ms")) is not None:
                row += f" · 开场后第 {last_sound_at // 1000} 秒观察到声音发出"
            if gap := _mapping_or_empty(lane.get("last_gap")):
                gap_elapsed = gap.get("elapsed_ms")
                gap_code = safe_label(gap.get("code")) or "UNKNOWN"
                if type(gap_elapsed) is int and gap_elapsed >= 0:
                    row += f" · 最近缺口在开场后第 {gap_elapsed // 1000} 秒（{gap_code}）"
            lines.append(row)
    if guard := _mapping_or_empty(report.get("gui_guardian")):
        steady = guard.get("steady_deadline_seconds")
        first = guard.get("first_progress_deadline_seconds")
        if isinstance(steady, (int, float)) and isinstance(first, (int, float)):
            lines.append(f"桌面守护已启用 · 进展期限 {steady} 秒，首次进展期限 {first} 秒")
    if guardian_report is not None:
        observation = _mapping_or_empty(guardian_report.get("incident"))
        cause = observation.get("detection")
        if isinstance(cause, str) and cause in _GUI_FAULT_LABELS:
            timestamp = _recorded_time(guardian_report.get("exported_at"))
            lines.append("最近一次桌面故障 · " + _GUI_FAULT_LABELS[cause] + (f" · {timestamp}" if timestamp else ""))
            if type(sequence := observation.get("last_progress_sequence")) is int:
                lines.append(f"最后有效进展序号 {sequence}。")
            if type(age := observation.get("milliseconds_since_progress")) is int and 0 <= age < 2**63:
                lines.append(f"故障确认时距最后进展 {age / 1000:g} 秒。")
            if reopened_at := _recorded_time(observation.get("reopen_ready_at")):
                lines.append(f"桌面重开已确认 · {reopened_at}")
            elif observation.get("reopen_scheduled") is True:
                lines.append("已安排一次桌面重开，结果未确认。")
            elif observation.get("reopen_scheduled") is False:
                lines.append("本次启动的自动重开机会已用。")
    return "\n".join(lines)


def _recorded_time(value: object) -> str:
    if isinstance(value, str) and len(value) <= 40:
        try:
            return datetime.fromisoformat(value).isoformat(sep=" ", timespec="seconds")
        except ValueError:
            pass
    return ""


def _mapping_or_empty(value: object) -> dict:
    """Treat old, future, and partially written report fields as empty maps."""
    return value if isinstance(value, dict) else {}


def diagnostic_location(speaker: object, stage: object) -> str:
    role = _AUDIO_ROLES.get(safe_label(speaker))
    label = _STAGE_LABELS.get(safe_label(stage))
    return " · ".join(filter(None, (role, label)))


def safe_response_byte_limit(value: object) -> dict[str, int] | None:
    if isinstance(value, dict):
        received, limit = value.get("received_bytes"), value.get("limit_bytes")
        if type(received) is int and type(limit) is int and 0 < limit < received <= 2**31 - 1:
            return {"received_bytes": received, "limit_bytes": limit}
    return None


def _answer_failure_detail(event: object) -> str:
    """Return a bounded answer failure label for any untrusted event value."""
    event = _mapping_or_empty(event)
    if event.get("kind") != "answer_result" or event.get("status") not in {"failed", "truncated"}:
        return ""
    if event.get("code") == "sse_response_too_large":
        size = safe_response_byte_limit(event.get("response_byte_limit"))
        if size:
            return f"收到 {size['received_bytes']} 字节 · 本地上限 {size['limit_bytes']} 字节"
        return ""
    label = _ANSWER_TIMEOUT_LABELS.get(event.get("code"), "")
    if not label:
        return ""
    timing = _mapping_or_empty(event.get("latency_ms"))
    if event.get("code") == "read_timeout":
        label += "（已显示首段正文）" if "first_body_to_result_ms" in timing else "（尚未显示首段正文）"
    if type(elapsed := timing.get("dispatch_to_result_ms")) is int and elapsed >= 0:
        label += f" · 派发至终态 {elapsed} 毫秒"
    return label


def write_diagnostic_report(target: Path, report: dict) -> None:
    """Publish a complete diagnostic snapshot in the target directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=target.parent, prefix=".diagnostic-", suffix=".tmp",
                                encoding="utf-8", newline="\n", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def safe_label(value: object) -> str | None:
    return value if type(value) is str and _SAFE_LABEL.fullmatch(value) else None


def safe_application_frames(value: object) -> list[dict]:
    frames = []
    if not isinstance(value, (list, tuple)):
        return frames
    for item in value[-8:]:
        if not isinstance(item, dict):
            continue
        module = item.get("module")
        function = item.get("function")
        line = item.get("line")
        if (type(module) is str and len(module) <= 96 and _APP_FRAME_MODULE.fullmatch(module)
                and type(function) is str and (_APP_FRAME_FUNCTION.fullmatch(function) or function in _PYTHON_FRAME_NAMES)
                and type(line) is int and 0 < line <= 2**31 - 1):
            frames.append({"module": module, "function": function, "line": line})
    return frames


def safe_capture_failure(value: object) -> dict | None:
    if (not isinstance(value, dict) or value.get("backend") != "soundcard"
            or value.get("stage") not in ("open", "read")):
        return None
    result = {"backend": "soundcard", "stage": value["stage"]}
    if error_type := safe_label(value.get("error_type")):
        result["error_type"] = error_type
    operation = value.get("operation")
    if operation in ("GetNextPacketSize", "GetBuffer", "ReleaseBuffer", "GetService",
                     "GetDevicePeriod", "GetMixFormat", "Initialize", "Start"):
        result["operation"] = operation
    hresult = value.get("hresult")
    if type(hresult) is int and 0 <= hresult <= 0xFFFFFFFF:
        result["hresult"] = f"0x{hresult:08X}"
    return result


def safe_asr_disconnect(value: object) -> dict:
    """Retain numeric close metadata without exporting WebSocket reason text."""
    if not isinstance(value, dict) or value.get("direction") not in ("send", "receive"):
        return {}
    result = {"direction": value["direction"]}
    for name in ("connection_age_ms", "last_sent_pcm_age_ms"):
        if type(age := value.get(name)) is int and 0 <= age <= 2**31 - 1:
            result[name] = age
    if type(spent := value.get("ordinary_recovery_spent")) is bool:
        result["ordinary_recovery_spent"] = spent
    for name in ("received_close_code", "sent_close_code"):
        if type(code := value.get(name)) is int and 1000 <= code <= 4999:
            result[name] = code
    return result


def safe_audio_startup(event: dict) -> dict:
    step = event.get("audio_step")
    if type(step) is not str or step not in _STARTUP_AUDIO_STEPS:
        return {}
    suffix, _ = _STARTUP_AUDIO_STEPS[step]
    timings = event.get("audio_startup_ms")
    result = {"audio_step": step}
    if suffix and isinstance(timings, dict):
        values = {}
        for role in _AUDIO_ROLES:
            key = f"{role.lower()}_{suffix}"
            if type(value := timings.get(key)) is int and 0 <= value <= 600_000:
                values[key] = value
                if step == "capture_opened":
                    # Parallel opening can finish in either order. Keep only
                    # the counters belonging to this confirmed capture.
                    for extra in ("asr", "first_pcm"):
                        other = f"{role.lower()}_{extra}"
                        if type(ms := timings.get(other)) is int and 0 <= ms <= 600_000:
                            values[other] = ms
        if values:
            result["audio_startup_ms"] = values
    if step == "first_pcm" and "audio_startup_ms" not in result:
        return {}
    return result


def safe_audio_queue(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {
        key: count for key in ("queued_frames", "queued_span_ms", "oldest_wait_ms", "send_wait_ms")
        if type(count := value.get(key)) is int and 0 <= count <= 2**31 - 1
    }


def safe_capture_gap(value: object) -> dict:
    if not isinstance(value, dict):
        return {}
    flags = ("native_discontinuity", "native_timestamp_verified", "quality_warning", "after_synthetic_idle")
    counts = ("dropped_blocks", "capture_generation", "dequeue_delay_ms", "read_duration_ms", "native_packet_age_us",
              "padded_frames")
    deltas = ("native_position_delta_samples", "native_clock_delta_us")
    result = {key: flag for key in flags if type(flag := value.get(key)) is bool}
    result.update({key: count for key in counts if type(count := value.get(key)) is int and 0 <= count <= 2**31 - 1})
    result.update({key: delta for key in deltas if type(delta := value.get(key)) is int and -2**31 <= delta < 2**31})
    if type(flags_value := value.get("wasapi_flags")) is int and 0 <= flags_value <= 0xFFFFFFFF:
        result["wasapi_flags"] = flags_value
    recovery = value.get("recovery_buffer")
    if isinstance(recovery, dict):
        details = {
            key: count for key in ("buffered_frames", "required_ms", "reconnect_ms", "buffered_span_ms",
                                      "buffer_limit_ms", "dropped_frames", "dropped_ms", "attempts", "retry_wait_ms",
                                      "buffered_bytes")
            if type(count := recovery.get(key)) is int and 0 <= count <= 2**31 - 1
        }
        limit_triggered = recovery.get("limit_triggered")
        if isinstance(limit_triggered, (list, tuple)):
            safe_limits = tuple(item for item in limit_triggered
                                if item in {"duration", "bytes", "blocks"})
            if safe_limits:
                details["limit_triggered"] = list(dict.fromkeys(safe_limits))
        if type(quality := recovery.get("quality_warning")) is bool:
            details["quality_warning"] = quality
        if details:
            result["recovery_buffer"] = details
    return result


def reproduction_step(safe: dict) -> str:
    if safe["kind"] == "diagnostic_action":
        label = ACTION_LABELS.get(safe.get("action"), "")
        if label and safe.get("origin") == "phone_b":
            label = "手机 B · " + label
        if label and safe.get("status") in ACTION_STATUSES:
            label += " · " + ACTION_STATUSES[safe["status"]]
    elif safe["kind"] == "audio_probe_cloud":
        label = diagnostic_location(safe.get("speaker"), "audio_probe_cloud")
    elif safe["kind"] == "question" and safe.get("stage") in _QUESTION_STAGES:
        label = "已归属本题语音"
    elif safe["kind"] == "phase" and safe.get("audio_step") in _STARTUP_AUDIO_STEPS:
        suffix, label = _STARTUP_AUDIO_STEPS[safe["audio_step"]]
        for role, name in _AUDIO_ROLES.items():
            elapsed = safe.get("audio_startup_ms", {}).get(f"{role.lower()}_{suffix}")
            if type(elapsed) is int:
                label += f" · {name} {elapsed} ms"
            if safe["audio_step"] == "capture_opened":
                for extra, title in (("asr", "连接"), ("first_pcm", "开场至首帧")):
                    value = safe.get("audio_startup_ms", {}).get(f"{role.lower()}_{extra}")
                    if type(value) is int:
                        label += f" · {name}{title} {value} ms"
    elif safe["kind"] == "screenshot_pending" and safe.get("screenshot_backend"):
        label = "截图已加入待发批次"
    else:
        label = EVENT_LABELS.get(safe["kind"], "")
    if not label:
        return ""
    keys = ("phase", "stage", "code")
    if safe["kind"] == "audio_gap":
        if (safe.get("audio_capture_gap") or {}).get("quality_warning") is True:
            label = "收音频繁缺失，转写可能漏字"
        elif safe.get("code") == "ASR-AUDIO-GAP":
            label = "收音断续"
        elif safe.get("code") == "ASR-AUDIO-QUEUE-FULL":
            label = "收音积压"
        elif safe.get("code") == "ASR-AUDIO-SOURCE":
            label = "收音设备失去连接"
        elif safe.get("code") == "ASR-LANE-RECOVERY-FAILED":
            label = "声道恢复失败"
        gap = safe.get("audio_capture_gap") or {}
        status = _AUDIO_STATUSES[safe["status"]]
        if safe["status"] == "padded" and gap.get("after_synthetic_idle"):
            label = "设备空闲后重新起音"
            status = "未重连"
        if safe["status"] == "padded" and gap.get("padded_frames"):
            status = f"短缺口已补 {gap['padded_frames']} 帧静音"
        label += " · " + _AUDIO_ROLES[safe["speaker"]] + " · " + status
        if safe.get("temporary_output") is True:
            label += " · 已临时切换系统默认输出"
        if type(duration := safe.get("recovery_ms")) is int:
            label += f" · 恢复耗时 {duration} ms"
        if buffer := (safe.get("audio_capture_gap") or {}).get("recovery_buffer"):
            label += f" · 待补识别 {buffer.get('buffered_span_ms', 0)} ms"
            if lost := buffer.get("dropped_ms"):
                label += f" · 超出缓存 {lost} ms"
            if wait := buffer.get("retry_wait_ms"):
                label += f" · 计划重试等待 {wait} ms"
            if buffer.get("attempts", 0) > 1:
                label += f" · 尝试 {buffer['attempts']} 次"
    elif safe["kind"] != "diagnostic_action":
        keys += ("status",)
    if safe["kind"] == "stop_result" and type(pid := safe.get("worker_pid")) is int:
        label += f" · 进程 {pid}"
    if backend := safe.get("screenshot_backend"):
        label += " · " + SCREENSHOT_BACKEND_LABELS[backend]
    if failure := _answer_failure_detail(safe):
        label += " · " + failure
    outcome = " · ".join(dict.fromkeys(
        _QUESTION_STAGES.get(safe[key], safe[key]) if key == "stage" else safe[key]
        for key in keys if key in safe))
    return f"+{safe['elapsed_ms']} ms  [{safe['state']}] {label}  {outcome}".rstrip()


def running_build_identity(*, frozen: bool, executable: Path) -> dict[str, str]:
    """Hash the exact packaged executable before starting the Qt event loop."""
    if not frozen:
        return {"kind": "source_unconfirmed"}
    try:
        with executable.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= _BUILD_MAX_BYTES:
                return {"kind": "frozen_unavailable"}
            remaining = before.st_size
            digest = sha256()
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    return {"kind": "frozen_unavailable"}
                digest.update(block)
                remaining -= len(block)
            after = os.fstat(stream.fileno())
            if stream.read(1) or after.st_mtime_ns != before.st_mtime_ns or after.st_size != before.st_size:
                return {"kind": "frozen_unavailable"}
    except OSError:
        return {"kind": "frozen_unavailable"}
    return {"kind": "frozen_executable_sha256", "sha256": digest.hexdigest()}


def reproduction_report(build: dict[str, str], steps: tuple[str, ...], *, fault: bool) -> str:
    if build.get("kind") == "frozen_executable_sha256":
        version = "应用构建 SHA-256  " + build["sha256"]
    elif build.get("kind") == "source_unconfirmed":
        version = "源码运行，发行构建未确认"
    else:
        version = "应用构建标识未确认"
    heading = "截至最近一次故障的已记录步骤" if fault else "近期操作与阶段"
    return "\n".join((version, heading, *steps))
