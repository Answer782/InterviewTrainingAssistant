"""Nonmodal, selectable receipt for a successful diagnostic export."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from .dialog_geometry import (
    ActionRows,
    ReadableColumn,
    WorkAreaDialog,
    WrappedLink,
    scroll_dialog_body,
)


class DiagnosticReportDialog(WorkAreaDialog):
    preferred_size = (570, 360)

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("diagnosticReport")
        # Reuse this child across rapid END/START transitions. Deleting it on
        # close races late diagnostic events and can leave a blank dialog.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setWindowTitle("诊断报告")
        self._timeline = ""
        layout = QVBoxLayout(self)
        body = ReadableColumn(scroll_dialog_body(layout, fit_dialog=self))
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(QLabel("已保存诊断报告。"))
        self.path_view = WrappedLink()
        self.path_view.setAccessibleName("报告路径")
        body.addWidget(self.path_view)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("脱敏报告")
        self.details.hide()
        body.addWidget(self.details)

        self.copy = QPushButton("复制报告")
        self.copy.setAccessibleName("复制脱敏报告")
        self.copy.setToolTip("复制脱敏报告")
        self.copy.clicked.connect(lambda: QApplication.clipboard().setText(self._timeline))
        self.toggle = QPushButton("详情")
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self._show_details)
        done = QPushButton("确定")
        done.setDefault(True)
        done.clicked.connect(self.accept)
        actions = ActionRows(fill_width=True)
        for button in (self.copy, self.toggle, done):
            actions.addWidget(button)
        layout.addLayout(actions)

    def _clear_surface_before_close(self) -> None:
        """Retire the native surface before any accept/reject path."""
        self.setUpdatesEnabled(False)
        self.setWindowOpacity(0.0)
        self.hide()
        owner = self.parentWidget()
        if owner is not None and owner.isVisible():
            owner.raise_()
            owner.update()
            owner.repaint()

    def showEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API
        # Do not undo CaptureProtection's opacity fallback before the first
        # painted frame. DWM cloak normally hides this interval, but when the
        # cloak call is unavailable the frame ticket must keep the report
        # transparent until _FirstFrame releases it.
        frame = getattr(self, "_initial_frame", None)
        if frame is None or getattr(frame, "_opacity", None) is None:
            self.setWindowOpacity(1.0)
        else:
            self.setWindowOpacity(0.0)
        self.setUpdatesEnabled(True)
        super().showEvent(event)

    def done(self, result: int) -> None:  # noqa: N802 - Qt API
        self._clear_surface_before_close()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        event.accept()
        self.reject()

    def set_report(self, path, timeline):
        # Export notifications can be assembled from partially written or
        # legacy reports. Keep malformed fields from turning the diagnostic
        # window into a second failure while it is explaining the first one.
        path = path if isinstance(path, str) else ""
        timeline = timeline if isinstance(timeline, str) else ""
        self._timeline = timeline
        self.path_view.setPlainText(path)
        self.details.setPlainText(timeline)
        self.toggle.setVisible(bool(timeline))
        self.copy.setEnabled(bool(timeline))
        if not timeline:
            self.toggle.setChecked(False)
        self.fitted_scroll.verticalScrollBar().setValue(0)
        self.fit_content_height()

    def _show_details(self, opened):
        self.toggle.setText("收起" if opened else "详情")
        self.details.setVisible(opened)
        self.fit_content_height()
        if opened:
            self.fitted_scroll.ensureWidgetVisible(self.details, 0, 0)
