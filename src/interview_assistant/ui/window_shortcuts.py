"""Bind ordinary keyboard shortcuts to the existing desktop actions."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFormLayout, QKeySequenceEdit, QLabel, QLineEdit, QWidget

from ..window_shortcut_preferences import WINDOW_SHORTCUT_HINT, normalize_window_shortcuts
from .settings_controls import settings_note

_LABELS = {
    "transfer": "转填面试官转写",
    "submit": "提交手动问题",
    "latest": "返回最新答案",
}


class WindowShortcuts:
    def __init__(self, window, *, transfer, submit, latest):
        self._shortcuts = {}
        for name, action in (("transfer", transfer), ("submit", submit), ("latest", latest)):
            shortcut = QShortcut(window)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(action)
            self._shortcuts[name] = shortcut

    def apply(self, value: dict[str, str]) -> None:
        for name, key in normalize_window_shortcuts(value).items():
            # The focused editor handles plain Return to respect IME composition.
            if name == "submit" and key in ("Return", "Off"):
                key = ""
            self._shortcuts[name].setKey(QKeySequence.fromString(key, QKeySequence.SequenceFormat.PortableText))


class WindowShortcutEditor(QWidget):
    def __init__(self, value: dict[str, str], parent=None):
        super().__init__(parent)
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setVerticalSpacing(4)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        note = settings_note("支持 Enter、F1–F12 和指定组合键。", self)
        note.setToolTip(WINDOW_SHORTCUT_HINT)
        layout.addRow(note)
        self.fields = {}
        for name, key in normalize_window_shortcuts(value).items():
            if name == "submit" and key == "Off":
                key = ""
            editor = QKeySequenceEdit(
                QKeySequence.fromString(key, QKeySequence.SequenceFormat.PortableText), self
            )
            editor.setMaximumSequenceLength(1)
            editor.setClearButtonEnabled(True)
            hint = "输入框内按 Enter" if name == "submit" else "按下快捷键"
            editor.findChild(QLineEdit).setPlaceholderText(hint)
            editor.setAccessibleName(_LABELS[name])
            editor.setToolTip("清除后仍可在问题和提示框按 Enter 发送。" if name == "submit"
                              else "按键录入。点击输入框右侧的清除按钮关闭该项。")
            label = QLabel(_LABELS[name], self)
            if name == "transfer":
                label.setToolTip("转填最后确认的面试官转写。")
            label.setBuddy(editor)
            label.setWordWrap(True)
            layout.addRow(label, editor)
            self.fields[name] = editor

    @staticmethod
    def key_text(editor: QKeySequenceEdit) -> str:
        return editor.keySequence().toString(QKeySequence.SequenceFormat.PortableText)

    def value(self) -> dict[str, str]:
        keys = {name: self.key_text(editor) for name, editor in self.fields.items()}
        if not keys["submit"]:
            keys["submit"] = "Off"
        return normalize_window_shortcuts(keys)
