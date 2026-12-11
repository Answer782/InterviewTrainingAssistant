"""Settings overview projected from the existing device and explicit check results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from ..session.speaker_transcripts import TranscriptSpeaker
from .dialog_geometry import ActionRows, ReadableColumn, show_with_short_feedback
from .settings_controls import settings_note
from .theme import refresh_widget_property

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
    if row.startswith("asr_"):
        project = settings.active_project_id
        endpoint = settings.microphone_device_id if row == "asr_candidate" else settings.loopback_device_id
        return (settings.cloud_asr_endpoint, settings.asr_model, project, endpoint,
                settings.cloud_asr_project_languages.get(project, "zh_en"),
                settings.cloud_asr_project_vocabulary.get(project), settings.cloud_asr_vocabulary)
    return ()


class PreflightChecks(QObject):
    """Process-local snapshot of authoritative results already produced elsewhere."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._checks: dict[str, _Check | None] = {}
        self.phone: tuple[str, bool, bool] = "", False, False
        self.compatible_answer: Callable | None = None

    def record(self, row: str, inputs: tuple, ready: bool, message: str) -> None:
        self._checks[row] = _Check(inputs, ready, message, datetime.now().strftime("%m-%d %H:%M"))
        self.changed.emit()

    def invalidate(self, *rows: str) -> None:
        for row in rows:
            if row in self._checks:
                self._checks[row] = None
        self.changed.emit()

    def result(self, row: str, settings) -> tuple[bool, str]:
        check = self._checks.get(row)
        if check is not None and check.inputs == check_inputs(row, settings):
            return check.ready, f"{check.message} · {check.checked_at}"
        return False, "配置已变更，请重新检查" if row in self._checks else "尚未检查"

    def set_phone(self, status: str = "", viewer_ready: bool = False, controller_ready: bool = False) -> None:
        state = status, viewer_ready, controller_ready
        if state != self.phone:
            self.phone = state
            self.changed.emit()


def audio_selection_label(selected, devices, recommendation) -> tuple[bool, str]:
    if devices is None:
        return False, "读取设备失败"
    if not devices:
        return False, "没有可用设备"
    names = dict(devices)
    if selected in names:
        return True, f"已选 {names[selected]}"
    if recommendation not in names:
        return False, "待选择可用设备"
    name = names[recommendation]
    return (False, f"原设备不可用，推荐 {name}") if selected else (True, f"自动选择 {name}")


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
        instructions = (
            "准备材料。收集你的简历、项目说明，以及能证明你做过哪些工作的代码或报告。",
            "请 AI 整理。导出 AI 提示词和虚构示例 ZIP，连同你的材料一起交给 AI。",
            "核对并导入。照原材料核对 AI 写的内容。如需在本机生成成品，按制作说明操作。"
            "用「管理本地资料包」导入成品，选中项目后点「保存」。",
            "到「云服务与密钥」保存配置，试音后点「开始本场」。手机可稍后连接。",
        )
        steps = settings_note("\n".join(f"{index}. {text}" for index, text in enumerate(instructions, 1)), self)
        steps.setObjectName("preflightWalkthrough")
        steps.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        steps.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        show_steps = not dict(projects()).get(settings().active_project_id)
        walkthrough = QPushButton("收起新手步骤" if show_steps else "展开新手步骤", self)
        walkthrough.setObjectName("preflightWalkthroughToggle")
        walkthrough.setCheckable(True)
        walkthrough.setChecked(show_steps)
        walkthrough.setAutoDefault(False)
        guide_actions = ActionRows()
        guide_actions.addWidget(walkthrough)

        def toggle_walkthrough(expanded: bool) -> None:
            walkthrough.setText("收起新手步骤" if expanded else "展开新手步骤")
            if expanded:
                show_with_short_feedback(steps)
            else:
                steps.hide()

        walkthrough.toggled.connect(toggle_walkthrough)
        if open_guide is not None:
            guide = QPushButton("导出提示词与示例", self)
            guide.setObjectName("preflightOpenGuide")
            guide.setToolTip("查看制作说明、导出 AI 提示词及示例 ZIP")
            guide.setAutoDefault(False)
            guide.clicked.connect(open_guide)
            guide_actions.addWidget(guide)
        layout.addLayout(guide_actions)
        layout.addWidget(steps, alignment=Qt.AlignmentFlag.AlignTop)
        steps.setVisible(show_steps)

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
            ("asr", "阿里云语音", lambda: open_checks() if settings().cloud_asr_endpoint else navigate(5)),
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
                button.setToolTip("启动此路云试音，可能计费")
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
        checks.changed.connect(self.refresh)
        self.refresh()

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
            microphone = self._audio_hint(microphone, "选择你自己说话用的麦克风，再试音。")
        loopback = self._audio_hint(loopback, "选择播放会议声音的 Windows 输出（回环），再试音。")

        answer = (self._checks.compatible_answer(settings) if self._checks.compatible_answer is not None
                  and (settings.answer_provider_profile or settings.screenshot_answer_provider_profile)
                  else self._checks.result("answer", settings))
        if not settings.deepseek_external_enabled:
            answer = True, "已关闭云端答题"
        elif not answer[0]:
            action = ("保存答题服务密钥后，点对应的模型自测。"
                      if settings.answer_provider_profile or settings.screenshot_answer_provider_profile
                      else "保存 DeepSeek 密钥后，打开本机检查即可自动自测。")
            answer = False, f"{answer[1]}。{action}"

        asr = False, "尚未填写语音地址。到「云服务与密钥」填写后点「保存」。"
        if settings.cloud_asr_endpoint:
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
                     f"A {'可访问' if viewer_ready else '不可用'} · B {'可访问' if controller_ready else '不可用'}")
        elif phone_status:
            phone = False, {
                "starting": "正在准备手机服务", "address_unavailable": "未取得本机网络地址",
                "stopping": "正在停止手机服务", "stopped": "本场手机服务已关闭",
                "rotating": "正在更换手机链接",
            }.get(phone_status, "请查看本场手机连接状态")
        else:
            a = self._checks.result("phone_a", settings)
            b = self._checks.result("phone_b", settings)
            phone = (a[0] and b[0], f"A {a[1]} · B {b[1]}。需要时，开场后点「手机连接」。")

        values = dict(project=project_status, microphone=microphone, loopback=loopback,
                      asr=asr, answer=answer, phone=phone)
        if self._audio is not None:
            self._audio.setEnabled(phase == "stopped")
        for role, button in self._quick_audio.items():
            button.setEnabled(phase == "stopped" and bool(settings.cloud_asr_endpoint)
                              and (role is not TranscriptSpeaker.CANDIDATE or not candidate_off))
        count = sum(ready for ready, _ in values.values())
        expanded = self._expand.isChecked()
        for row, (ready, message) in values.items():
            button, label = self._rows[row]
            label.setText(message)
            refresh_widget_property(label, "state", "success" if ready else None)
            button.setEnabled(row not in {"project", "asr", "answer"} or phase == "stopped")
            button.setVisible(expanded or not ready)
            label.setVisible(expanded or not ready)
        self._check_rows.setVisible(expanded or count < len(values))
        self._check_rows.fit_columns(self._check_rows.width())
        self._expand.setVisible(bool(count))
        self._expand.setText(f"{'收起' if expanded else '展开'}已就绪项（{count}）")

    @staticmethod
    def _audio_hint(status: tuple[bool, str], prompt: str) -> tuple[bool, str]:
        ready, message = status
        return (ready, f"{message} · 用试音确认是否收到声音" if ready else
                f"{message}。{prompt}")
