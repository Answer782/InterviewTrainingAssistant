"""Known provider option choices and editable input for custom endpoints."""

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox

from .settings_controls import SettingsComboBox


class AnswerServiceOption(SettingsComboBox):
    def __init__(self, value: str, placeholder: str, *, default_label="由服务决定", parent=None):
        super().__init__(parent)
        self._placeholder = placeholder
        self._default_label = default_label
        self._choices = ()
        self._retained = None
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.set_options(None)
        self.setEditText(value)
        self.currentTextChanged.connect(self._edited)
        self.activated.connect(self._selected)

    def _edited(self):
        self._retained = None

    def _selected(self):
        # Reselecting the displayed blank is an explicit clear even when the
        # model temporarily cannot represent the user's saved preference.
        if self._retained is not None:
            self.currentTextChanged.emit(self.currentText())

    def project_options(self, options, displayed: str) -> None:
        """Project a screenshot preference without editing it during route changes."""
        requested = self.value()
        with QSignalBlocker(self):
            self._retained = None
            self.set_options(options)
            if self.value() != displayed:
                self.set_value(displayed)
            if self.value() != requested:
                self._retained = requested

    def value(self) -> str:
        if self._retained is not None:
            return self._retained
        return self.currentText().strip() if self.isEditable() else self.currentData() or ""

    def set_value(self, value: str) -> None:
        if self.isEditable():
            self.setEditText(value)
        else:
            self.setCurrentIndex(max(0, self.findData(value)))

    def set_options(self, options: tuple[tuple[str, str], ...] | None) -> None:
        """Keep compatible values when changing between model and manual modes."""
        if options == self._choices:
            return
        value = self.value()
        self._choices = options
        with QSignalBlocker(self):
            self.clear()
            self.setEditable(options is None)
            if options is None:
                self.lineEdit().setMaxLength(32)
                self.lineEdit().setPlaceholderText(self._placeholder)
                self.setEditText(value)
            else:
                self.addItem(self._default_label, "")
                for caption, token in options:
                    self.addItem(caption, token)
                self.setCurrentIndex(max(0, self.findData(value)))
        if self.value() != value:
            self.currentTextChanged.emit(self.currentText())
