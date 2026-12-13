"""Nonmodal, selectable receipt for a successful diagnostic export."""

from PySide6.QtCore import Qt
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
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("诊断报告")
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

    def set_report(self, path, timeline):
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
