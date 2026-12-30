"""Shared time inputs, layout and status text for index settings."""

from math import ceil

from PySide6.QtCore import QEvent, QLocale, QSize, Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionSpinBox,
    QWidget,
)

from .dialog_geometry import ActionRows, ReadableColumn
from .settings_controls import SettingsComboBox
from .theme import refresh_widget_property


class SecondsSpinBox(QDoubleSpinBox):
    def __init__(self, name, value):
        super().__init__()
        self.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.setRange(0.1, 60.0)
        self.setDecimals(1)
        self.setLocale(QLocale.c())
        self.setSingleStep(0.1)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setValue(value)
        self.setAccessibleName(name)

    def sizeHint(self):  # noqa: N802 - Qt API
        self.ensurePolished()
        metrics = self.lineEdit().fontMetrics()
        digit = max(metrics.horizontalAdvance(number) for number in "0123456789")
        # The widest value has three digits and a decimal point. Allow
        # room for the editor's text margins and the themed frame.
        text_width = digit * 3 + metrics.horizontalAdvance(".") + 8
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        height = max(32, metrics.height() + 10)
        option.rect.setSize(QSize(text_width, height))
        editor = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                            QStyle.SubControl.SC_SpinBoxEditField, self)
        return QSize(text_width + max(0, text_width - editor.width()), height)

    def minimumSizeHint(self):  # noqa: N802 - Qt API
        return self.sizeHint()

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        event.ignore()


def time_fields(*controls, reset):
    fields = ActionRows()
    fields.setSpacing(16)
    for spin in controls:
        label = QLabel(spin.accessibleName().removeprefix("GTE "))
        label.setBuddy(spin)
        editor = QWidget()
        line = QHBoxLayout(editor)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(5)
        minus = step_button("－", "减少", spin, spin.stepDown)
        plus = step_button("＋", "增加", spin, spin.stepUp)
        for widget in (minus, spin, QLabel("s"), plus):
            line.addWidget(widget)

        def update_buttons(_value=None, minus=minus, plus=plus, spin=spin):
            minus.setEnabled(spin.value() > spin.minimum())
            plus.setEnabled(spin.value() < spin.maximum())

        spin.valueChanged.connect(update_buttons)
        update_buttons()
        field = QWidget()
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        field.setSizePolicy(policy)
        row = ActionRows()
        field.setLayout(row)
        row.addWidget(label)
        row.addWidget(editor)
        fields.addWidget(field)
    fields.addWidget(reset)
    return fields


def step_button(text, name, spin, step):
    button = QPushButton(text)
    button.setProperty("timeStep", True)
    button.setFixedWidth(30)
    button.setAccessibleName(f"{name}{spin.accessibleName()} {spin.singleStep():g} 秒")
    button.setAutoDefault(False)
    button.clicked.connect(lambda: step())
    return button


class IndexResultLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setProperty("muted", True)
        self.hide()

    def setText(self, text, *, state=None):  # noqa: N802 - Qt API
        if self.text() == text and self.property("state") == state:
            return
        refresh_widget_property(self, "state", state)
        super().setText(text)
        self.setVisible(bool(text))

    def show_timing(self, text, seconds, target, *, can_increase=False):
        if seconds is None or seconds > round(target * 1.1, 3):
            self.setText(text + "。可以降低选材字数。", state="danger")
        elif seconds < round(target * 0.9, 3):
            self.setText(text + ("。可以略微增加选材字数。" if can_increase else "。"), state="success")
        else:
            self.setText(text + "。")

    def clear(self):
        self.setText("")


class IndexSetupPanel(QWidget):
    def __init__(self, dialog):
        super().__init__(dialog)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.layout_column = ReadableColumn(self)
        self.layout_column.setContentsMargins(0, 0, 0, 0)
        self.layout_column.setSpacing(8)

    def event(self, event):
        handled = super().event(event)
        if event.type() in {QEvent.Type.LayoutRequest, QEvent.Type.Show} and self.isVisible():
            if self._fit_layout_height():
                page = self.parentWidget()
                column = page.layout()
                column.invalidate()
                page.setMinimumHeight(column.heightForWidth(page.width()))
                column.activate()
        return handled

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_layout_height()

    def _fit_layout_height(self) -> bool:
        # Publish the wrapped minimum to the page so the scroll range grows
        # when the result appears, while keeping the following row separate.
        height = self.layout_column.heightForWidth(self.width())
        if height == self.minimumHeight():
            return False
        self.setMinimumHeight(height)
        # A previously hidden panel may be shown at its old width. Qt can
        # resize it while laying out the page and leave the children at the
        # old row heights even though the panel now has all the space it needs.
        self.layout_column.invalidate()
        self.layout_column.activate()
        return True

    def add_timing_fields(self, on_action, *controls):
        reset = QPushButton("恢复默认时间")
        reset.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        reset.clicked.connect(lambda: on_action("reset"))
        self.layout_column.addLayout(time_fields(*controls, reset=reset))
        return reset

    def add_index_actions(self, on_action, option=None):
        row = ActionRows(fill_width=True)
        self.index_scope = SettingsComboBox()
        self.index_scope.setAccessibleName("建立索引的项目范围")
        self.index_scope.setToolTip("默认只建立设置页当前所选项目的索引。全部项目会优先处理所选项目。")
        self.index_scope.addItem("当前项目", "current")
        self.index_scope.addItem("全部项目", "all")
        self.index_button = QPushButton("建立索引")
        self._index_action = "build"
        self.index_button.clicked.connect(lambda: on_action(self._index_action))
        test = QPushButton("测试选材耗时")
        test.clicked.connect(lambda: on_action("test"))
        recommend = QPushButton("测速并填入建议值")
        recommend.clicked.connect(lambda: on_action("recommend"))
        for widget in (self.index_scope, self.index_button, test, recommend):
            row.addWidget(widget)
        if option is not None:
            row.addWidget(option)
        self.layout_column.addLayout(row)
        return test, recommend

    def selected_projects(self):
        current = self.dialog.project.currentData()
        if not current or current not in dict(self.window.project_options):
            return ()
        if self.index_scope.currentData() == "all":
            return tuple(project for project, _ in self.window.project_options)
        return (current,)

    def set_index_action(self, *, indexing, stopping, can_prepare, can_cancel=True):
        self._index_action = "cancel" if indexing or stopping else "build"
        label = "正在终止索引…" if stopping else "终止建立索引" if indexing else "建立索引"
        if label != self.index_button.text():
            self.index_button.setText(label)
        # A reopened dialog starts with the default scope, which need not
        # match a running batch. Only offer the scope for the next build.
        self.index_scope.setVisible(not (indexing or stopping))
        self.index_scope.setEnabled(can_prepare and not (indexing or stopping))
        self.index_button.setEnabled(not stopping and (can_cancel if indexing else can_prepare))

    @staticmethod
    def progress_bar(name):
        progress = QProgressBar()
        progress.setAccessibleName(name)
        progress.setProperty("qwenPreparation", True)
        progress.setTextVisible(False)
        progress.setFixedHeight(12)
        progress.hide()
        return progress


def preparation_label(phase, remaining, done=0, total=0):
    text = {
        "loading": "正在加载 Qwen 模型",
        "indexing": "正在建立 Qwen 资料索引",
        "tail": "正在建立资料补充索引",
        "gte_indexing": "正在建立 GTE 索引",
        "cancelled": "已终止建立索引",
        "ready": "当前项目索引已就绪",
        "failed": "当前项目索引未能建立",
        "idle": "当前项目等待建立索引",
    }.get(phase, "")
    if phase not in {"loading", "indexing", "tail", "gte_indexing"}:
        return text
    if total and done >= total:
        return text + " · 正在核对索引"
    if total:
        text += f" · {done * 100 // total}%"
    if remaining is None:
        return text + "，正在估算剩余时间"
    minutes, seconds = divmod(ceil(remaining), 60)
    duration = f"{minutes} 分 {seconds:02d} 秒" if minutes else f"{seconds} 秒"
    return text + f"，本阶段预计剩余 {duration}"
