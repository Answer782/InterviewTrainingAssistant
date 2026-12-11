"""Controls shared by settings forms."""

from html import escape

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QVBoxLayout, QWidget


def settings_note(text: str, parent: QWidget | None = None) -> QLabel:
    """Build explanatory copy with the desktop theme's annotation style."""
    label = QLabel(text, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("settingsNote", True)
    return label


class SettingsExplanations(QFrame):
    """Size the frame to its rendered lines with the same inset on each page."""

    def __init__(self, parent, name, entries):
        super().__init__(parent)
        self.setObjectName(name)
        self.setProperty("settingsExplanations", True)
        rows = QVBoxLayout(self)
        rows.setContentsMargins(10, 6, 10, 6)
        rows.setSpacing(4)
        self._labels = []
        for title, description in entries:
            label = settings_note("", self)
            label.setTextFormat(Qt.TextFormat.RichText)
            label.setText(f"<b>{escape(title)}</b>：{escape(description)}")
            rows.addWidget(label)
            self._labels.append(label)

    def event(self, event):
        result = super().event(event)
        if event.type() in {QEvent.Type.Show, QEvent.Type.LayoutRequest} and self.isVisible():
            self._fit_height()
        return result

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_height()

    def _fit_height(self):
        rows = self.layout()
        margins = rows.contentsMargins()
        width = max(1, self.contentsRect().width() - margins.left() - margins.right())
        height = margins.top() + margins.bottom() + (len(self._labels) - 1) * rows.spacing()
        for label in self._labels:
            needed = label.heightForWidth(width)
            if label.minimumHeight() != needed:
                label.setFixedHeight(needed)
            height += needed
        frame = self.contentsMargins()
        height += frame.top() + frame.bottom()
        if self.minimumHeight() != height:
            self.setFixedHeight(height)


class SettingsComboBox(QComboBox):
    def set_item_enabled(self, row: int, enabled: bool) -> None:
        model = self.model()
        index = model.index(row, self.modelColumn(), self.rootModelIndex())
        flags = model.flags(index)
        enabled_flag = Qt.ItemFlag.ItemIsEnabled
        flags = flags | enabled_flag if enabled else flags & ~enabled_flag
        # QStandardItemModel stores flags in this role. Using the model index
        # avoids borrowing a native item that the combo box may later delete.
        model.setData(index, flags.value, int(Qt.ItemDataRole.UserRole) - 1)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt API
        # The open popup handles its own scrolling. On the field, leave the
        # wheel to the page so it cannot change a value while reading.
        event.ignore()
