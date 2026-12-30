"""Cancellable audio capacity checks scoped to one visible settings form."""
from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
from queue import Empty, SimpleQueue
from threading import Event

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer
from shiboken6 import isValid

from ..audio.buffer_limits import is_probe_duration


class _BufferJob(QRunnable):
    def __init__(self, settings, history, cloud_check):
        super().__init__()
        self.settings = settings
        self.history = history
        self.cloud_check = cloud_check
        self.stop = Event()
        self.finished = Future()
        self.steps = SimpleQueue()
        self.cleanup_unknown = False

    def _remote(self, limit):
        if self.stop.is_set():
            return "检测已取消。"
        self.steps.put("正在连接已保存的云端识别服务…")

        def report(event):
            seconds = event.get("seconds")
            if is_probe_duration(seconds) and seconds <= limit:
                self.steps.put(f"正在核对双路各 {seconds} 秒的补识别与新增语音…")

        result = self.cloud_check(self.settings, limit, self.stop.is_set, report)
        if not isinstance(result, str) and not result.close_confirmed:
            self.cleanup_unknown = True
        return result

    def run(self):
        result = (None, "检测未完成，已保留原设置，请重试。")
        try:
            from ..application.local_capacity import recommend_audio_recovery_buffer_seconds
            result = recommend_audio_recovery_buffer_seconds(
                recent_recovery_ms=self.history, cancelled=self.stop.is_set,
                progress=lambda s, i: self.steps.put(f"本机双路各 {s} 秒，正在测第 {i} 轮，共 3 轮…"),
                measure_cloud=self._remote if self.cloud_check is not None else None)
        except Exception:
            # Never publish an SDK exception, its traceback or any credential.
            pass
        finally:
            self.finished.set_result(result)


class AudioBufferCheck(QObject):
    """The worker never reads Qt controls. A retired request cannot overwrite newer edits."""

    def __init__(self, window, dialog):
        super().__init__(dialog)
        self.window, self.dialog = window, dialog
        self.button = dialog.measure_audio_buffer
        self.cloud = dialog.measure_cloud_buffer
        self.spin = dialog.audio_recovery_buffer_seconds
        self.note = dialog.audio_recovery_buffer_recommendation
        self.job = None
        self.timer = QTimer(self)
        self.timer.setInterval(65)
        self.timer.timeout.connect(self.poll)
        self.button.clicked.connect(self.toggle)
        self.spin.valueChanged.connect(self.invalidate)
        self.spin.lineEdit().textEdited.connect(self.invalidate)
        self.cloud.toggled.connect(self.invalidate)
        dialog.navigation.currentRowChanged.connect(self._navigated)
        dialog.finished.connect(self.invalidate)
        dialog.capture_visibility_changed.connect(self._visibility)
        dialog.destroyed.connect(self._retire)
        dialog.project.currentIndexChanged.connect(self.invalidate)
        self._caption()

    def _navigated(self, row):
        if row != 1:
            self.invalidate()

    def _caption(self):
        self.button.setText("取消检测" if self.job else
                            "检测并填入建议值" if self.cloud.isChecked() else "检测本机")

    def _show(self, text):
        if self.note.isHidden() or self.note.text() != text:
            self.note.setText(text)
            self.note.show()
            self.dialog.schedule_page_reflow()

    def _visibility(self):
        if self.job is not None and not self.dialog.isVisible():
            self.invalidate()

    def _retire(self, *_):
        # Direct Qt destruction can bypass finished(). Never touch its widgets here.
        if self.job is not None:
            self.job.stop.set()
            self.job = None

    def invalidate(self, *_):
        self._retire()
        self.timer.stop()
        self.note.hide()
        self._caption()

    def sync(self, *, idle, editable):
        if not editable or (not idle and self.cloud.isChecked()):
            self.invalidate()
        self.cloud.setEnabled(idle and editable)
        if not idle and self.cloud.isChecked():
            self.cloud.setChecked(False)

    def toggle(self):
        if self.job is not None:
            self.invalidate()
            self._show("检测已取消，保留原值。")
            return
        w = self.window
        if (w._dialog is not self.dialog or not self.dialog.isVisible()
                or self.dialog.navigation.currentRow() != 1
                or not self.button.isEnabled() or w._local_data_stop_requested.is_set()):
            return
        previous = w._audio_buffer_job
        if previous is not None and not previous.finished.done():
            self._show("上次检测正在收尾，请稍后再试。")
            return
        if previous is not None and previous.cleanup_unknown:
            self._show("上次云端任务未确认关闭，请完全退出后重试。")
            return
        remote = None
        if self.cloud.isChecked():
            if w._phase != "stopped" or not self.cloud.isEnabled():
                self._show("请在待开始时检测云端补识别。")
                return
            remote = getattr(w, "audio_buffer_cloud_check", None)
            if remote is None:
                self._show("未连接识别服务，请检查已保存的设置。")
                return
        job = _BufferJob(deepcopy(w.settings), tuple(w._recent_audio_recovery_ms), remote)
        w._audio_buffer_job = self.job = job
        self._caption()
        self._show("正在测量本机双路缓冲能力…")
        self.timer.start()
        try:
            QThreadPool.globalInstance().start(job)
        except RuntimeError:
            job.finished.set_result((None, "无法启动检测，请重试。"))

    def poll(self):
        job, w, dialog = self.job, self.window, self.dialog
        if job is None:
            return
        if not isValid(dialog) or not isValid(w):
            job.stop.set()
            self.timer.stop()
            return
        if (w._dialog is not dialog or not dialog.isVisible() or self.job is not w._audio_buffer_job
                or not self.button.isEnabled() or job.stop.is_set() or w._local_data_stop_requested.is_set()
                or w.settings != job.settings or dialog.navigation.currentRow() != 1
                or job.cloud_check is not None and w._phase != "stopped"):
            self.invalidate()
            return
        if not job.finished.done():
            latest = None
            try:
                while True:
                    latest = job.steps.get_nowait()
            except Empty:
                if latest:
                    self._show(latest)
            return
        self.timer.stop()
        self.job = None
        self._caption()
        seconds, detail = job.finished.result()
        if seconds is not None:
            self.spin.setValue(seconds)
            tail = ("与已保存的时长一致，无需再保存此项。"
                    if seconds == w.settings.audio_recovery_buffer_seconds
                    else "已填入草稿，保存后从下次断续生效。")
            detail = f"建议 {seconds} 秒。{detail}{tail}"
        self._show(detail)
