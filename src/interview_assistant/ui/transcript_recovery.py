"""Resolve an opt-in transcript write failure before committing full exit."""

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .capture_protection import choose_sensitive_path


class _RecoveryDialog(QDialog):
    def hideEvent(self, event):  # noqa: N802
        super().hideEvent(event)
        # A native surface can be withdrawn without finished(). Let a normal
        # accept/reject settle first, then release a still-hidden exit prompt.
        QTimer.singleShot(0, self, self._reject_hidden)

    def _reject_hidden(self):
        if not self.isVisible() and not self.settled:
            self.reject()


def open_transcript_recovery(window, save, resolve, stopping, *, writing=False):
    """Keep one silent dialog alive across failures while the guardian still receives progress."""
    dialog = _RecoveryDialog(window)
    dialog.settled = False
    dialog.setObjectName("transcriptExitRecovery")
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    layout = QVBoxLayout(dialog)
    notice = QLabel(dialog)
    notice.setWordWrap(True)
    layout.addWidget(notice)
    row = QHBoxLayout()
    layout.addLayout(row)
    decision = "cancel"
    actions = []

    def show_writing(active):
        # The writer owns this batch until its receipt. Closing the dialog
        # only cancels the exit request and cannot interrupt a file replacement.
        dialog.setWindowTitle("正在保存转写" if active else "转写尚未保存")
        notice.setText("保存成功后会自动退出。取消退出后，转写仍会在后台保存。" if active else
                       "转写文件写入失败。可重试或另选文件夹，放弃后无法恢复。")
        for button in actions:
            button.setEnabled(not active)
            button.setVisible(not active)
        cancel.setVisible(active)

    def complete(saved, *, discard=False):
        nonlocal decision
        if dialog.settled or not dialog.isVisible() or stopping():
            return
        if not saved:
            show_writing(False)
            return
        decision = "discard" if discard else "saved"
        dialog.accept()

    dialog.complete_save = complete

    def attempt(*, alternate=False, discard=False):
        if dialog.settled or not dialog.isVisible() or stopping():
            return
        directory = None
        if alternate:
            selected = choose_sensitive_path(
                dialog, "选择转写保存文件夹", QFileDialog.FileMode.Directory,
                admit_popup=window.admit_sensitive_popup, stop_requested=stopping,
            )
            if not selected or dialog.settled or stopping() or not dialog.isVisible():
                return
            directory = Path(selected)
        result = True if discard else save(directory)
        if result is None:
            show_writing(True)
            return
        complete(result, discard=discard)

    for name, title, action in (
        ("retry", "重试", attempt),
        ("elsewhere", "另存", lambda: attempt(alternate=True)),
        ("discard", "放弃", lambda: attempt(discard=True)),
    ):
        button = QPushButton(title, dialog)
        button.setObjectName(name)
        button.setAutoDefault(False)
        button.setDefault(name == "retry")
        button.clicked.connect(action)
        row.addWidget(button)
        actions.append(button)
    cancel = QPushButton("取消退出", dialog)
    cancel.setObjectName("cancelExit")
    cancel.setAutoDefault(False)
    cancel.clicked.connect(dialog.reject)
    row.addWidget(cancel)
    show_writing(writing)
    if not window.admit_sensitive_popup(dialog):
        dialog.deleteLater()
        return None

    def finish(*_):
        # A deferred destroy from the previous dialog cannot resolve the next
        # exit attempt. Never treat disappearance as permission to discard.
        if not dialog.settled:
            dialog.settled = True
            resolve(decision)

    dialog.finished.connect(finish)
    dialog.destroyed.connect(finish)
    dialog.open()
    return dialog
