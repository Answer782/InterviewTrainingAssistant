"""Explicit, local pre-interview capacity check and recommendation."""

from __future__ import annotations

from concurrent.futures import Future
from threading import Event
from time import perf_counter

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QCheckBox, QDialogButtonBox, QLabel, QPushButton, QVBoxLayout

from ..application.local_capacity import (
    CAPACITY_LABELS,
    CAPACITY_RESULTS,
    MIB,
    benchmark_capacity,
    profile_for,
)
from .dialog_geometry import FittedTextView, WorkAreaDialog, connect_qt, scroll_dialog_body
from .personal_materials_dialog import _LocalOperation


def _limit_text(profile_id: str) -> str:
    profile = profile_for(profile_id)
    return (f"{CAPACITY_LABELS[profile_id]} · 待发截图 {profile.image_count} 张／"
            f"{profile.image_bytes // MIB} MiB · 转写 {profile.transcript_records:,} 条／"
            f"{profile.transcript_bytes // MIB} MiB")


class CapacityDialog(WorkAreaDialog):
    preferred_size = (650, 510)
    _finished = Signal(object, str)

    def __init__(self, parent, *, capture, active_profile: str, source_name: str, apply_profile,
                 is_current=lambda: True, stop_requested=lambda: False):
        super().__init__(parent)
        self.setWindowTitle("本机容量检测")
        self._capture = capture
        self._apply = apply_profile
        self._current = is_current
        self._parent_stopped = stop_requested
        self._cancel = Event()
        self._completion = None
        self._report = None
        self._last_tick = self._worst_gap = 0.0
        self._pulse = QTimer(self)
        self._pulse.setInterval(100)
        self._pulse.timeout.connect(self._sample_interface)
        self.finished.connect(self._cancel.set)

        layout = QVBoxLayout(self)
        body = QVBoxLayout(scroll_dialog_body(layout, fit_dialog=self))
        self.status = QLabel(f"当前上限  {_limit_text(active_profile)}\n截图来源  {source_name}", self)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        self.detailed = QCheckBox("逐档详细检测", self)
        self.detailed.setToolTip("默认在两轮实测确认推荐档后结束。逐档检测会用同一来源测试所有档位，耗时较长。")
        body.addWidget(self.detailed)
        self.result = FittedTextView(self)
        self.result.setPlainText(
            "会多次截取所选来源，仅在本机检测多图和长转写负载，不上传图片。"
            "云服务上传限制另计。应用推荐值只保存容量档位。")
        body.addWidget(self.result)
        self.details_button = QPushButton("查看测量详情")
        self.details_button.setCheckable(True)
        self.details_button.hide()
        body.addWidget(self.details_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.details = FittedTextView(self)
        self.details.hide()
        body.addWidget(self.details)
        self.details_button.toggled.connect(self._show_details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("关闭")
        self.run_button = QPushButton("检测本机", self)
        buttons.addButton(self.run_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.apply_button = QPushButton("应用推荐值", self)
        self.apply_button.setEnabled(False)
        buttons.addButton(self.apply_button, QDialogButtonBox.ButtonRole.ActionRole)
        connect_qt(buttons, "rejected()", self, "reject()")
        self.run_button.clicked.connect(self._start)
        self.apply_button.clicked.connect(self._apply_recommendation)
        layout.addWidget(buttons)
        self._finished.connect(self._receive)

    def _stopped(self) -> bool:
        return self._cancel.is_set() or self._parent_stopped()

    def request_stop(self) -> None:
        self._cancel.set()
        self.reject()

    def stop_status(self) -> str:
        if self._completion is None:
            return "not_requested"
        if not self._completion.done():
            return "pending"
        report, _ = self._completion.result()
        return "unconfirmed" if report is not None and report.error == "capture_release" else "closed"

    @Slot()
    def _start(self) -> None:
        if not self._current() or self._stopped() or self.stop_status() in {"pending", "unconfirmed"}:
            return
        self._report = None
        self.run_button.setEnabled(False)
        self.detailed.setEnabled(False)
        options = {"detailed": True} if self.detailed.isChecked() else {}
        self.apply_button.setEnabled(False)
        self.details_button.setChecked(False)
        self.details_button.hide()
        self.result.setPlainText("正在多次截图并检测本机负载，不上传图片…")
        self.queue_content_fit()
        self._completion = Future()
        self._last_tick, self._worst_gap = perf_counter(), 0.0
        self._pulse.start()
        _LocalOperation(
            lambda: benchmark_capacity(self._capture, stop_requested=self._stopped, **options),
            self._finished, completion=self._completion,
        ).start()

    @Slot()
    def _sample_interface(self) -> None:
        now = perf_counter()
        self._worst_gap = max(self._worst_gap, now - self._last_tick)
        self._last_tick = now

    def _show_details(self, visible: bool) -> None:
        self.details_button.setText("收起测量详情" if visible else "查看测量详情")
        self.details.setVisible(visible)
        self.fit_content_height()

    @Slot(object, str)
    def _receive(self, report, message: str) -> None:
        self._sample_interface()
        self._pulse.stop()
        if self._stopped() or not self._current():
            return
        self.detailed.setEnabled(True)
        if message or report is None:
            self.run_button.setEnabled(True)
            self.result.setPlainText("无法完成本机容量检测。请稍后重试。")
            self.queue_content_fit()
            return
        self._report = report
        self.run_button.setEnabled(report.error != "capture_release")
        # A responsive Qt event loop is part of the recommendation, independent of the data path.
        interface_ready = self._worst_gap <= 0.5
        self.apply_button.setEnabled(report.recommended is not None and interface_ready)
        lines = []
        if report.sample_png_bytes:
            lines.append(f"本次一张截图 {report.sample_png_bytes / MIB:.3f} MiB · {report.width} × {report.height}")
        if report.error:
            lines.append(CAPACITY_RESULTS[report.error])
        if report.recommended and interface_ready:
            lines.append(f"适合当前电脑 · {CAPACITY_LABELS[report.recommended]}档")
        elif report.trials:
            lines.append("当前负载下没有可应用的推荐值。")
        self.result.setPlainText("\n".join(lines))

        details = [f"最大界面心跳间隔 {self._worst_gap * 1000:.0f} 毫秒"]
        details.append("截图大小随屏幕、窗口和画面内容变化。1 MiB = 1,048,576 字节，1,000 毫秒 = 1 秒。")
        details.append("推荐档须重复通过。实测批次不超过上限的 75%，按实测最大单张估算也能放满一批。"
                       "单次截图不超过 1.5 秒，采样空闲内存至少 768 MiB，界面最长停顿不超过 500 毫秒。")
        if report.recommended == "standard" and report.trials and all(t.profile_id == "large" for t in report.trials):
            details.append("大图档的两轮实测张数与标准档相同，且均符合标准档余量，已提前完成检测。")
        if report.highest_passed:
            details.append(f"最高重复通过档位  {_limit_text(report.highest_passed)}")
        for trial in report.trials:
            profile = profile_for(trial.profile_id)
            details.append(
                f"\n{CAPACITY_LABELS[trial.profile_id]} · {CAPACITY_RESULTS[trial.result]}\n"
                f"截图 {trial.captured_images} / {profile.image_count} 张 · "
                f"总量 {trial.captured_bytes / MIB:.2f} / {profile.image_bytes // MIB} MiB · "
                f"最长 {trial.max_capture_seconds * 1000:.0f} 毫秒\n"
                f"实测单张 {trial.smallest_image_bytes / MIB:.3f}–{trial.largest_image_bytes / MIB:.3f} MiB · "
                f"按最大单张估算满批 {trial.largest_image_bytes * profile.image_count / MIB:.2f} MiB\n"
                f"本地序列化试载 {trial.tested_payload_bytes / MIB:.1f} MiB · "
                f"模拟转写 {trial.transcript_records:,} 条／{trial.transcript_bytes / MIB:.1f} MiB\n"
                f"采样峰值内存 {trial.sampled_peak_working_set_bytes / MIB:.0f} MiB · "
                f"最低空闲 {trial.min_available_bytes / MIB:.0f} MiB · "
                f"读取上下文 {trial.context_seconds * 1000:.0f} 毫秒 · 清空 {trial.clear_seconds * 1000:.0f} 毫秒")
        self.details.setPlainText("\n".join(details))
        self.details_button.setVisible(bool(report.trials or report.highest_passed))
        self.queue_content_fit()

    @Slot()
    def _apply_recommendation(self) -> None:
        if self.apply_button.isEnabled() and self._current() and not self._stopped():
            if self._apply(self._report.recommended) is not False and not self._stopped():
                self.accept()
