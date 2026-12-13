"""Resolve an opt-in transcript write failure before committing full exit."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .capture_protection import choose_sensitive_path


def open_transcript_recovery(window, save, resolve, stopping):
    """Keep one silent dialog alive across failures while the guardian still receives progress."""
    dialog = QDialog(window)
    dialog.setObjectName("transcriptExitRecovery")
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.setWindowTitle("转写尚未保存")
    layout = QVBoxLayout(dialog)
    notice = QLabel("转写文件写入失败。可重试或另选文件夹，放弃后无法恢复。", dialog)
    notice.setWordWrap(True)
    layout.addWidget(notice)
    row = QHBoxLayout()
    layout.addLayout(row)
    decision = "cancel"

    def attempt(*, alternate=False, discard=False):
        nonlocal decision
        directory = None
        if alternate:
            selected = choose_sensitive_path(
                dialog, "选择转写保存文件夹", QFileDialog.FileMode.Directory,
                admit_popup=window.admit_sensitive_popup, stop_requested=stopping,
            )
            if not selected or stopping() or not dialog.isVisible():
                return
            directory = Path(selected)
        if not discard and not save(directory):
            notice.setText("仍有转写未保存。请检查磁盘空间和写入权限，或选择其他文件夹。")
            return
        decision = "discard" if discard else "saved"
        dialog.accept()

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
    if not window.admit_sensitive_popup(dialog):
        dialog.deleteLater()
        return None
    dialog.finished.connect(lambda _: resolve(decision))
    dialog.open()
    return dialog
