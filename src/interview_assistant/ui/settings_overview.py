"""Settings overview projected from the existing device and explicit check results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from ..session.speaker_transcripts import TranscriptSpeaker
from .dialog_geometry import ActionRows, ReadableColumn, connect_qt
from .theme import refresh_widget_property

_AUDIO_ROWS = {"asr_candidate": "microphone", "asr_interviewer": "loopback"}


def _selected_device_id(selected, names, recommendation):
    for value in (selected, recommendation):
        if isinstance(value, str) and value.strip() and value in names:
            return value
    return None


def _audio_device(row, settings, inventory):
    kind = _AUDIO_ROWS[row]
    if kind == "microphone" and settings.effective_candidate_context_mode == "off":
        return None
    return _selected_device_id(
        getattr(settings, kind + "_device_id"), dict(getattr(inventory, kind + "s", None) or ()),
        getattr(inventory, "recommended_" + kind, None),
    )


@dataclass(frozen=True)
class _Check:
    inputs: tuple
    ready: bool
    message: str
    checked_at: str


def check_inputs(row: str, settings) -> tuple:
    """Identify only the settings that can change this check's conclusion."""
    if row == "project":
        return (settings.active_project_id,)
    if row == "answer":
        return settings.deepseek_model, settings.deepseek_answer_thinking_mode
    if row == "answer_image":
        effort = (settings.deepseek_answer_thinking_mode if settings.screenshot_follow_answer_options
                  else settings.screenshot_reasoning_effort or settings.deepseek_answer_thinking_mode)
        return settings.deepseek_model, effort
    if row.startswith("asr_"):
        project = settings.active_project_id
        endpoint = settings.microphone_device_id if row == "asr_candidate" else settings.loopback_device_id
        return (settings.asr_enabled, settings.cloud_asr_endpoint, settings.asr_model, project, endpoint,
                settings.cloud_asr_silence_ms, settings.cloud_asr_vad_model,
                settings.cloud_asr_project_languages.get(project, "zh_en"),
                settings.cloud_asr_project_vocabulary.get(project), settings.cloud_asr_vocabulary)
    return ()


class PreflightChecks(QObject):
    """Process-local snapshot of authoritative results already produced elsewhere."""

    changed = Signal()
    phone_caption_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._checks: dict[str, _Check | None] = {}
        self._audio_inventory = None
        self._audio_revision = dict.fromkeys(_AUDIO_ROWS, 0)
        self.phone: tuple[str, bool, bool] = "", False, False
        self.compatible_answer: Callable | None = None

    def update_audio_inventory(self, settings, inventory) -> None:
        """Retire only changed routes, including a change away and back during a probe."""
        previous, self._audio_inventory = self._audio_inventory, inventory
        changed = [row for row in _AUDIO_ROWS
                   if _audio_device(row, settings, previous) != _audio_device(row, settings, inventory)]
        if changed:
            self.invalidate(*changed)

    def audio_request(self, row: str, settings) -> tuple | None:
        if row not in _AUDIO_ROWS:
            return None
        device = _audio_device(row, settings, self._audio_inventory)
        if device is None:
            return None
        return row, self._audio_revision[row], check_inputs(row, settings), device

    def complete_audio(self, row, inputs, settings, device_id, passed, message) -> bool:
        """A stale completion cannot overwrite a newer result, even on the same device."""
        if inputs is None or inputs != self.audio_request(row, settings):
            return False
        if not isinstance(device_id, str) or device_id != inputs[-1]:
            self.invalidate(row)
            return False
        self.record(row, inputs, passed, message)
        return True

    def record(self, row: str, inputs: tuple, ready: bool, message: str) -> None:
        self._checks[row] = _Check(inputs, ready, message, datetime.now().strftime("%m-%d %H:%M"))
        self.changed.emit()

    def invalidate(self, *rows: str) -> None:
        for row in rows:
            if row in self._audio_revision:
                self._audio_revision[row] += 1
            if row in self._checks:
                self._checks[row] = None
        self.changed.emit()

    def result(self, row: str, settings) -> tuple[bool, str]:
        check = self._checks.get(row)
        expected = self.audio_request(row, settings) if row in _AUDIO_ROWS else check_inputs(row, settings)
        if check is not None and expected is not None and check.inputs == expected:
            return check.ready, f"{check.message} · {check.checked_at}"
        return False, "配置已变更，请重新检查" if row in self._checks else "尚未检查"

    def attempted(self, row: str) -> bool:
        return row in self._checks

    def set_phone(self, status: str = "", viewer_ready: bool = False, controller_ready: bool = False) -> None:
        state = status, viewer_ready, controller_ready
        if state != self.phone:
            self.phone = state
            self.phone_caption_changed.emit(self.phone_caption())
            self.changed.emit()

    def phone_caption(self) -> str:
        # The selected startup policy is a draft, independent of the live listener.
        status = self.phone[0]
        captions = {"listening": "已开启", "starting": "正在启动", "stopping": "正在关闭",
                    "rotating": "正在更换令牌", "disabled": "已停用", "stopped": "已关闭",
                    "error": "服务异常", "reachability_failed": "已开启 · 页面验证失败",
                    "address_unavailable": "地址不可用"}
        return "当前服务 · " + captions.get(status, "等待服务状态")


def audio_selection_label(selected, devices, recommendation) -> tuple[bool, str]:
    if devices is None:
        return False, "读取设备失败"
    if not devices:
        return False, "没有可用设备"
    names = dict(devices)
    device = _selected_device_id(selected, names, recommendation)
    if device is None:
        return False, "待选择可用设备"
    if device == selected:
        return True, f"已选 {names[selected]}"
    name = names[device]
    return True, f"原设备不可用，将自动使用 {name}" if selected else f"自动选择 {name}"


class _OverviewChecks(QWidget):
    """Share a button column where the accompanying status remains readable."""

    def __init__(self, parent):
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(6)
        self._checks = []
        self._stacked = True

    def add_check(self, button, status) -> None:
        index = len(self._checks)
        self._checks.append((button, status))
        self._place(index, button, status)

    def _place(self, index, button, status) -> None:
        if self._stacked:
            self._grid.addWidget(button, 2 * index, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
            self._grid.addWidget(status, 2 * index + 1, 0, 1, 2)
        else:
            self._grid.addWidget(button, index, 0, Qt.AlignmentFlag.AlignVCenter)
            self._grid.addWidget(status, index, 1, Qt.AlignmentFlag.AlignVCenter)

    def fit_columns(self, width: int) -> None:
        longest = max((button.sizeHint().width() for button, _ in self._checks if not button.isHidden()), default=0)
        readable = self.fontMetrics().horizontalAdvance("可以正常打开页面")
        stacked = width < longest + readable + self._grid.horizontalSpacing()
        if stacked != self._stacked:
            self._stacked = stacked
            self._grid.setColumnStretch(1, int(not stacked))
            for index, (button, status) in enumerate(self._checks):
                self._grid.removeWidget(button)
                self._grid.removeWidget(status)
                self._place(index, button, status)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        self.fit_columns(event.size().width())
        super().resizeEvent(event)


class PreflightOverview(QGroupBox):
    """A compact summary with links to the original controls and checks."""

    def __init__(self, checks, settings, inventory, projects, phase, navigate, open_checks, open_audio, parent=None,
                 *, prepare_project=None, test_audio=None, open_guide=None):
        super().__init__("会前总览", parent)
        self.setObjectName("preflightOverview")
        # The scroll body must use height-for-width instead of the narrow
        # intrinsic minimum from the wrapped status rows.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Ignored)
        self._checks = checks
        self._settings, self._inventory, self._projects, self._phase = settings, inventory, projects, phase
        self._rows = {}
        layout = ReadableColumn(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(7)
        if open_guide is not None:
            guide = QPushButton("导出提示词与示例", self)
            guide.setObjectName("preflightOpenGuide")
            guide.setToolTip("查看制作说明、导出 AI 提示词及示例 ZIP")
            guide.setAutoDefault(False)
            guide.clicked.connect(open_guide)
            layout.addWidget(guide, alignment=Qt.AlignmentFlag.AlignLeft)

        def open_project():
            if prepare_project is not None and settings().active_project_id not in dict(projects()):
                prepare_project()
            else:
                open_checks()

        rows = self._check_rows = _OverviewChecks(self)
        for key, title, action in (
            ("project", "项目资料", open_project),
            ("microphone", "本人麦克风", lambda: navigate(1)),
            ("loopback", "面试官回环", lambda: navigate(1)),
            ("asr", "阿里云语音", lambda: open_checks() if settings().asr_enabled and settings().cloud_asr_endpoint else navigate(5)),
            ("answer", "答题服务", open_checks),
            ("phone", "手机（可选）", lambda: navigate(4)),
        ):
            button = QPushButton(title)
            button.setAccessibleName(f"查看{title}")
            button.setAutoDefault(False)
            button.clicked.connect(action)
            status = QLabel()
            status.setObjectName(f"preflightOverview_{key}")
            status.setTextFormat(Qt.TextFormat.PlainText)
            status.setWordWrap(True)
            status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            status.setProperty("muted", True)
            rows.add_check(button, status)
            self._rows[key] = button, status
        layout.addWidget(rows, alignment=Qt.AlignmentFlag.AlignTop)
        self._audio = None
        self.audio_draft_notice = QLabel("有未保存的语音或项目设置。自测使用已保存的设置，可能计费。")
        self.audio_draft_notice.setWordWrap(True)
        self.audio_draft_notice.hide()
        layout.addWidget(self.audio_draft_notice)
        actions = ActionRows()
        self._quick_audio = {}
        if test_audio is None:
            audio = self._audio = QPushButton("前往会前试音")
            audio.setObjectName("preflightOpenAudio")
            audio.setAutoDefault(False)
            audio.clicked.connect(open_audio)
            actions.addWidget(audio)
        else:
            for label, role in (("测本人语音", TranscriptSpeaker.CANDIDATE),
                                ("测面试官语音", TranscriptSpeaker.INTERVIEWER)):
                button = QPushButton(label)
                button.setAutoDefault(False)
                button.setToolTip("用已保存设备启动此路云试音，可能计费")
                button.clicked.connect(lambda _checked=False, speaker=role.value: test_audio(speaker))
                actions.addWidget(button)
                self._quick_audio[role] = button
        self._expand = QPushButton()
        self._expand.setObjectName("preflightOverviewExpand")
        self._expand.setAutoDefault(False)
        self._expand.setCheckable(True)
        self._expand.toggled.connect(self.refresh)
        actions.addWidget(self._expand)
        layout.addLayout(actions)
        connect_qt(checks, "changed()", self, "refresh()")
        self.refresh()

    @Slot()
    def refresh(self) -> None:
        settings = self._settings()
        inventory = self._inventory()
        phase = self._phase()
        project = dict(self._projects()).get(settings.active_project_id)
        project_button = self._rows["project"][0]
        project_button.setText("核对项目资料" if project else "导入或选项目")
        project_button.setAccessibleName(project_button.text())
        project_ready, project_result = self._checks.result("project", settings)
        if not project:
            note = "所选项目资料不可用。" if settings.active_project_id else "尚未选择项目。"
            project_status = False, f"{note}导入或选择可用资料包，点「保存」。"
        else:
            note = "" if project_ready else "。点此项核对已保存的资料。"
            project_status = project_ready, f"{project} · {project_result}{note}"
        course = getattr(self.window(), "course", None)
        if (course and course.dialog.project.currentData()
                and course.dialog.project.currentData() != settings.active_project_id):
            project_status = False, ("课程项目尚未保存。保存后可检查所选课程资料。" if course.active
                                     else "所选项目尚未保存。保存后可核对新项目资料。")
        microphone = loopback = False, "尚未取得设备列表"
        if inventory is not None:
            microphone = audio_selection_label(settings.microphone_device_id, inventory.microphones,
                                               inventory.recommended_microphone)
            loopback = audio_selection_label(settings.loopback_device_id, inventory.loopbacks,
                                             inventory.recommended_loopback)
        candidate_off = settings.effective_candidate_context_mode == "off"
        if candidate_off:
            microphone = True, "已关闭本人收音"
        else:
            microphone = self._audio_hint(microphone, "选择你自己说话用的麦克风，再试音。", check="asr_candidate")
        loopback = self._audio_hint(loopback, "选择播放会议声音的 Windows 输出（回环），再试音。",
                                    check="asr_interviewer")

        configured = (settings.answer_provider_profile or settings.screenshot_answer_provider_profile
                      or settings.backup_answer_provider_profile)
        answer = (self._checks.compatible_answer(settings) if self._checks.compatible_answer is not None
                  and configured
                  else self._checks.result("answer", settings))
        if not configured:
            image = self._checks.result("answer_image", settings)
            # Image testing is opt-in. Its last failure must stay visible when a
            # later automatic text-only check succeeds.
            if self._checks.attempted("answer_image"):
                answer = answer[0] and image[0], f"文字 {answer[1]} · 看图 {image[1]}"
            else:
                answer = answer[0], f"文字 {answer[1]} · 看图未测（可选）"
        if not settings.deepseek_external_enabled:
            answer = True, "已关闭云端答题"
        elif not answer[0]:
            action = ("请在「已保存模型自测」核对各路结果。"
                      if configured
                      else "保存密钥后进入云服务页，自动自测文字（可能计费）。")
            answer = False, f"{answer[1]}。{action}"

        asr = False, "尚未填写语音地址。到「云服务与模型」填写后点「保存」。"
        if not settings.asr_enabled:
            asr = False, "云语音识别已关闭。请在「云服务与模型」启用并保存。"
        elif settings.cloud_asr_endpoint:
            interviewer = self._checks.result("asr_interviewer", settings)
            candidate = self._checks.result("asr_candidate", settings)
            passed = interviewer[0] and (candidate_off or candidate[0])
            result = f"面试官 {interviewer[1]}" + ("" if candidate_off else f" · 本人 {candidate[1]}")
            if not passed:
                result += "。确认语音密钥已保存后，可在下方自测。"
            asr = passed, result

        phone_status, viewer_ready, controller_ready = self._checks.phone
        phone_mode = settings.effective_phone_start_mode
        if phone_mode == "disabled":
            phone = True, "设置为关闭手机服务"
        elif phone_status in {"listening", "reachability_failed"}:
            phone = (viewer_ready and controller_ready,
                     f"本机验证 · A {'可访问' if viewer_ready else '不可用'} · B {'可访问' if controller_ready else '不可用'}")
        elif phone_status:
            phone = False, {
                "starting": "正在准备手机服务", "address_unavailable": "未取得本机网络地址",
                "stopping": "正在停止手机服务", "stopped": "手机服务已关闭",
                "rotating": "正在更换手机链接",
            }.get(phone_status, "请查看本场手机连接状态")
        else:
            a = self._checks.result("phone_a", settings)
            b = self._checks.result("phone_b", settings)
            phone = (a[0] and b[0], f"A {a[1]} · B {b[1]}。在「手机连接」里查看最近通信。")

        values = dict(project=project_status, microphone=microphone, loopback=loopback,
                      asr=asr, answer=answer, phone=phone)
        if self._audio is not None:
            self._audio.setEnabled(phase == "stopped")
        for role, button in self._quick_audio.items():
            button.setEnabled(phase == "stopped" and settings.asr_enabled and bool(settings.cloud_asr_endpoint)
                              and (role is not TranscriptSpeaker.CANDIDATE or not candidate_off))
        count = sum(ready for ready, _ in values.values())
        expanded = self._expand.isChecked()
        for row, (ready, message) in values.items():
            button, label = self._rows[row]
            label.setText(message)
            state = "success" if ready else None
            if not ready and any(token in message for token in ("待试音", "尚未验证", "未自测", "缺密钥", "密钥已换", "参数已改", "返回模型不同")):
                state = "warning"
            if not ready and any(note in message for note in ("失败", "未通过", "不可用")):
                state = "danger"
            refresh_widget_property(label, "state", state)
            button.setEnabled(row not in {"project", "asr", "answer"} or phase == "stopped")
            button.setVisible(expanded or not ready)
            label.setVisible(expanded or not ready)
        self._check_rows.setVisible(expanded or count < len(values))
        self._check_rows.fit_columns(self._check_rows.width())
        self._expand.setVisible(bool(count))
        self._expand.setText(f"{'收起' if expanded else '展开'}已就绪项（{count}）")

    def _audio_hint(self, status: tuple[bool, str], prompt: str, *, check: str) -> tuple[bool, str]:
        ready, message = status
        if not ready:
            return False, f"{message}。{prompt}"
        passed, _ = self._checks.result(check, self._settings())
        return passed, f"{message} · " + ("试音已通过" if passed else "待试音")
