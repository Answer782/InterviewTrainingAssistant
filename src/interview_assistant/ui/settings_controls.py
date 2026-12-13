"""Controls shared by settings forms."""

from html import escape

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFont, QFontMetrics, QGuiApplication, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QStyle,
    QVBoxLayout,
    QWidget,
)


class ServiceKeyEdit(QLineEdit):
    """Keep the password prompt legible when a form moves its field below the label."""

    def __init__(self, name: str, limit: int):
        super().__init__()
        self.setObjectName(name)
        self.setEchoMode(QLineEdit.EchoMode.Password)
        self.setMaxLength(limit)
        self.setPlaceholderText("输入新密钥")

    def sizeHint(self):  # noqa: N802 - Qt API
        size = super().sizeHint()
        size.setWidth(self.fontMetrics().horizontalAdvance(self.placeholderText()) + 26)
        return size

    def minimumSizeHint(self):  # noqa: N802 - Qt API
        return self.sizeHint()


def settings_note(text: str, parent: QWidget | None = None) -> QLabel:
    """Build explanatory copy with the desktop theme's annotation style."""
    label = QLabel(text, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("settingsNote", True)
    return label


class RecommendedCheckBox(QCheckBox):
    """Keep the recommendation with the option, even on a narrow page."""

    def __init__(self, title, *, break_before="（"):
        super().__init__(title)
        self._break_before = break_before
        self.setAccessibleName(title)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        title = self.accessibleName()
        metrics = self.fontMetrics()
        chrome = self.sizeHint().width() - max(metrics.horizontalAdvance(line) for line in self.text().splitlines())
        # Unsaved values turn bold without necessarily resizing the field.
        bold = QFont(self.font())
        bold.setBold(True)
        if QFontMetrics(bold).horizontalAdvance(title) + chrome > event.size().width():
            title = title.replace(self._break_before, "\n" + self._break_before, 1)
        if title != self.text():
            self.setText(title)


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
        self._measured = None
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
        key = width, tuple((label.font().key(), label.text()) for label in self._labels)
        if key == self._measured:
            return
        self._measured = key
        height = margins.top() + margins.bottom() + (len(self._labels) - 1) * rows.spacing()
        for label in self._labels:
            # QLabel clamps heightForWidth to its previous minimum. After a
            # narrow first layout that would leave stale gaps in a wider form.
            label.setMinimumHeight(0)
            label.setMaximumHeight(16777215)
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


class FittedSettingsComboBox(SettingsComboBox):
    """Shorten only the closed field, preserving full menu entries and tooltips."""

    def __init__(self, parent, captions):
        self._captions = captions
        super().__init__(parent)

    def initStyleOption(self, option) -> None:  # noqa: N802 - Qt API
        super().initStyleOption(option)
        alternatives = self._captions.get(option.currentText)
        if not alternatives:
            return
        area = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxEditField, self,
        )
        for shorter in alternatives:
            if option.fontMetrics.horizontalAdvance(option.currentText) <= area.width() - 4:
                break
            option.currentText = shorter


class CaptureSourceComboBox(SettingsComboBox):
    """Open as many whole source rows as fit next to the field in Settings."""

    def __init__(self):
        super().__init__()
        # Menu-style popups can ignore maxVisibleItems and cover the field.
        self.setStyleSheet("QComboBox { combobox-popup: 0; }")

    def showPopup(self) -> None:  # noqa: N802 - Qt API
        field = self.rect().translated(self.mapToGlobal(self.rect().topLeft()))
        screen = QGuiApplication.screenAt(field.center()) or self.screen()
        bounds = self.window().geometry().intersected(screen.availableGeometry())
        above = field.top() - bounds.top()
        below = bounds.bottom() - field.bottom()
        view = self.view()
        view.ensurePolished()
        row = max(1, view.sizeHintForRow(0))
        rows = (max(above, below) - 2 * view.frameWidth()) // row
        self.setMaxVisibleItems(max(1, min(rows, self.count())))
        super().showPopup()
        if not view.isVisible() or bounds.isEmpty():
            return
        # Qt chooses the direction using the entire screen, even in a short dialog.
        popup = view.window()
        height = min(popup.height(), bounds.height())
        width = min(popup.width(), bounds.width())
        top = field.bottom() + 1 if height <= below or below >= above else field.top() - height
        top = max(bounds.top(), min(top, bounds.bottom() - height + 1))
        left = max(bounds.left(), min(field.left(), bounds.right() - width + 1))
        popup.setGeometry(left, top, width, height)
