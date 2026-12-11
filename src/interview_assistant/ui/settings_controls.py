"""Controls shared by settings forms."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QComboBox, QLabel, QWidget


def settings_note(text: str, parent: QWidget | None = None) -> QLabel:
    """Build explanatory copy with the desktop theme's annotation style."""
    label = QLabel(text, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("settingsNote", True)
    return label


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
