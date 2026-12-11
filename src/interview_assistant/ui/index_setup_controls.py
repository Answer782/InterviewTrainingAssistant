"""Shared time inputs, layout and status text for index settings."""

from math import ceil

from PySide6.QtCore import QEvent, QLocale, Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from .dialog_geometry import ActionRows, ReadableColumn


class SecondsSpinBox(QDoubleSpinBox):
    def __init__(self, name, value):
        super().__init__()
        self.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.setRange(0.1, 60.0)
        self.setDecimals(1)
        self.setLocale(QLocale.c())
        self.setSingleStep(0.1)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(68, 38)
        self.setValue(value)
        self.setAccessibleName(name)

    def wheelEvent(self, event):  # noqa: N802 - Qt API
        event.ignore()


def time_fields(*controls):
    fields = ActionRows()
    fields.setSpacing(16)
    for spin in controls:
        label = QLabel(spin.accessibleName().removeprefix("GTE "))
        label.setBuddy(spin)
        editor = QWidget()
        line = QHBoxLayout(editor)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(5)
        minus = step_button("−", "减少", spin, spin.stepDown)
        plus = step_button("+", "增加", spin, spin.stepUp)
        for widget in (minus, spin, QLabel("s"), plus):
            line.addWidget(widget)

        def update_buttons(_value=None, minus=minus, plus=plus, spin=spin):
            minus.setEnabled(spin.value() > spin.minimum())
            plus.setEnabled(spin.value() < spin.maximum())

        spin.valueChanged.connect(update_buttons)
        update_buttons()
        field = QWidget()
        row = ActionRows()
        field.setLayout(row)
        row.addWidget(label)
        row.addWidget(editor)
        fields.addWidget(field)
    return fields


def step_button(text, name, spin, step):
    button = QPushButton(text)
    button.setProperty("timeStep", True)
    button.setAccessibleName(f"{name}{spin.accessibleName()} 0.1 秒")
    button.setAutoDefault(False)
    button.clicked.connect(step)
    return button


class IndexResultLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setProperty("muted", True)
        self.hide()

    def setText(self, text):  # noqa: N802 - Qt API
        super().setText(text)
        self.setVisible(bool(text))

    def clear(self):
        self.setText("")


class IndexSetupPanel(QWidget):
    def __init__(self, dialog):
        super().__init__(dialog)
        self.layout_column = ReadableColumn(self)
        self.layout_column.setContentsMargins(0, 0, 0, 0)
        self.layout_column.setSpacing(8)

    def event(self, event):
        result = super().event(event)
        if event.type() in {QEvent.Type.LayoutRequest, QEvent.Type.Show} and self.isVisible():
            self._fit_layout_height()
        return result

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_layout_height()

    def _fit_layout_height(self):
        # A spanning QFormLayout row can reuse its old height after the
        # progress area changes. Publish the minimum at the current width.
        height = self.layout_column.heightForWidth(self.width())
        if height != self.minimumHeight():
            self.setMinimumHeight(height)

    def add_index_actions(self, on_action, option=None):
        layout = self.layout_column
        reset = QPushButton("恢复默认时间")
        reset.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        reset.clicked.connect(lambda: on_action("reset"))
        layout.addWidget(reset, alignment=Qt.AlignmentFlag.AlignLeft)
        if option is not None:
            layout.addWidget(option)
        buttons = []
        row = ActionRows()
        for action, label in (("all", "一键建立索引"), ("cancel", "终止建立索引"),
                              ("test", "测试当前字数"), ("recommend", "检测并应用推荐值")):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, action=action: on_action(action))
            row.addWidget(button)
            buttons.append(button)
        layout.addLayout(row)
        return reset, *buttons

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
        "loading": "正在加载千问模型",
        "indexing": "正在建立千问资料索引",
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
