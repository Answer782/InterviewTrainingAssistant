"""Controls for preparing and timing the local Qwen material index."""
from dataclasses import replace
from math import ceil

from PySide6.QtCore import Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    DEFAULT_QWEN_RECOMMENDATION_SECONDS,
    DEFAULT_QWEN_WAIT_SECONDS,
    QWEN_QUERY_CHARACTER_LIMITS,
)
from .dialog_geometry import ActionRows
from .personal_materials_dialog import _LocalOperation


def preparation_label(phase, remaining):
    text = {"loading": "正在加载千问模型", "indexing": "正在建立资料索引", "tail": "正在准备资料补充索引",
            "gte_indexing": "正在建立 GTE 索引", "cancelled": "已终止建立索引",
            "ready": "当前项目索引已就绪", "failed": "当前项目索引未能建立", "idle": "当前项目等待建立索引"}.get(phase, "")
    if phase in {"loading", "indexing", "tail", "gte_indexing"}:
        if phase == "gte_indexing" and remaining == 0:
            return "正在核对 GTE 索引"
        if remaining is None:
            return text + "，正在估算剩余时间"
        minutes, seconds = divmod(ceil(remaining), 60)
        duration = f"{minutes} 分 {seconds:02d} 秒" if minutes else f"{seconds} 秒"
        return text + f"，预计剩余 {duration}"
    return text


class _SecondsSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):  # noqa: N802 - Qt API
        event.ignore()


def add_preparation_actions(layout, on_action):
    reset = QPushButton("恢复默认时间")
    reset.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    reset.clicked.connect(lambda: on_action("reset"))
    buttons = []
    for items in (
        (("all", "一键建立索引"), ("cancel", "终止建立索引")),
        (("test", "测试当前字数"), ("recommend", "检测并应用推荐值")),
    ):
        row = ActionRows()
        for action, label in items:
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, action=action: on_action(action))
            row.addWidget(button)
            buttons.append(button)
        layout.addLayout(row)
    return reset, *buttons


class QwenSetup(QWidget):
    measured = Signal(object, str)

    def __init__(self, dialog, window, combo_type):
        super().__init__(dialog)
        self.dialog, self.window = dialog, window
        self.service = getattr(window, "qwen_preparation", None)
        self.testing = False
        self.timing_settings = None
        self.calibration_settings = None
        self.calibration_profiles = ()
        self.calibration_ceiling = 0
        self.calibration_minimum = 0
        self.calibration_best = None
        self.use_gpu = QCheckBox("优先使用 GPU")
        self.use_gpu.setChecked(window.settings.qwen_use_gpu)
        self.keep_indexes = QCheckBox("长期保留资料索引")
        self.keep_indexes.setChecked(window.settings.qwen_keep_project_indexes)
        self.keep_indexes.setToolTip("切换项目时保留索引。取消勾选后，完全退出时回收旧项目索引。")
        self.limit = combo_type()
        self.limit.setAccessibleName("千问选材字数上限")
        for value in QWEN_QUERY_CHARACTER_LIMITS:
            self.limit.addItem(f"{value:,} 字", value)
        self.limit.setCurrentIndex(self.limit.findData(window.settings.qwen_query_character_limit))
        self.recommendation_seconds = _SecondsSpinBox()
        self.wait_seconds = _SecondsSpinBox()
        for control, name, value in (
            (self.recommendation_seconds, "建议平均耗时", window.settings.qwen_recommendation_seconds),
            (self.wait_seconds, "等待千问上限", window.settings.qwen_wait_seconds),
        ):
            control.setRange(0.1, 60.0)
            control.setDecimals(1)
            control.setSingleStep(0.1)
            control.setSuffix(" 秒")
            control.setValue(value)
            control.setAccessibleName(name)
        self.note = QLabel("超过上限时，千问用末尾文字选材。答题仍使用完整原题。")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        self.warning = QLabel("CPU 选材可能较慢。请在本机测试，或选择 GTE。")
        self.warning.setWordWrap(True)
        self.warning.setProperty("muted", True)
        self.warning.setVisible(not self.use_gpu.isChecked())
        self.use_gpu.toggled.connect(lambda enabled: self.warning.setVisible(not enabled))
        self.state_text = QLabel()
        self.state_text.setWordWrap(True)
        self.state_text.setProperty("muted", True)
        self.result_text = QLabel()
        self.result_text.setWordWrap(True)
        self.result_text.setProperty("muted", True)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("千问准备进度")
        self.progress.setProperty("qwenPreparation", True)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.addRow("运行设备", self.use_gpu)
        form.addRow(self.warning)
        form.addRow("字数上限", self.limit)
        form.addRow(self.note)
        form.addRow("建议平均耗时", self.recommendation_seconds)
        form.addRow("等待千问上限", self.wait_seconds)
        form.addRow(self.keep_indexes)
        layout.addLayout(form)
        (self.reset_timing, self.all_button, self.cancel_button,
         self.test_button, self.recommend_button) = add_preparation_actions(layout, self._action)
        form.insertRow(6, self.reset_timing)
        layout.addWidget(self.progress)
        layout.addWidget(self.state_text)
        layout.addWidget(self.result_text)
        self.measured.connect(self._show_timing)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        dialog.semantic_retrieval_model.currentIndexChanged.connect(self.refresh)
        dialog.project.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def proposed(self):
        return replace(self.window.settings, semantic_retrieval_model=self.dialog.semantic_retrieval_model.currentData(),
                       active_project_id=self.dialog.project.currentData() or "",
                       qwen_use_gpu=self.use_gpu.isChecked(), qwen_query_character_limit=self.limit.currentData(),
                       qwen_recommendation_seconds=self.recommendation_seconds.value(), qwen_wait_seconds=self.wait_seconds.value(),
                       qwen_keep_project_indexes=self.keep_indexes.isChecked())

    def _action(self, action):
        if action == "reset":
            self._restore_timing_defaults()
        elif action == "all":
            self.service.prepare_all(self.proposed(), (project for project, _ in self.window.project_options))
            self.refresh()
        elif action == "cancel":
            self.service.cancel_indexing()
            self.refresh()
        else:
            self._test(action == "recommend")

    def _restore_timing_defaults(self):
        self.recommendation_seconds.setValue(DEFAULT_QWEN_RECOMMENDATION_SECONDS)
        self.wait_seconds.setValue(DEFAULT_QWEN_WAIT_SECONDS)

    def _test(self, recommend):
        if self.testing:
            return
        self.testing = True
        self.timing_settings = self.proposed()
        if recommend:
            self.calibration_profiles = (1000, 3000, QWEN_QUERY_CHARACTER_LIMITS[-1])
            self.calibration_ceiling = 0
            self.calibration_best = None
            self._next_calibration_profile()
        else:
            self._run_timing(False)
        self.refresh()

    def _next_calibration_profile(self):
        self.calibration_minimum = self.calibration_ceiling + QWEN_QUERY_CHARACTER_LIMITS[0]
        self.calibration_ceiling, *remaining = self.calibration_profiles
        self.calibration_profiles = tuple(remaining)
        self.calibration_settings = replace(self.timing_settings, qwen_query_character_limit=self.calibration_ceiling)
        self.result_text.setText(f"正在准备 {self.calibration_minimum:,}–{self.calibration_ceiling:,} 字测速。")
        self.service.sync(self.calibration_settings, exact_profile=True)

    def _run_timing(self, recommend):
        settings = self.timing_settings
        minimum = self.calibration_minimum if recommend else QWEN_QUERY_CHARACTER_LIMITS[0]
        self.result_text.setText("正在本机测试。")
        QThreadPool.globalInstance().start(_LocalOperation(
            lambda: self.service.measure(settings, recommend=recommend, minimum=minimum), self.measured,
        ))

    def _show_timing(self, result, error):
        if self.calibration_ceiling:
            if not error and result[1] is not None:
                self.calibration_best = result
                if result[1] == self.calibration_ceiling and self.calibration_profiles:
                    self._next_calibration_profile()
                    self.refresh()
                    return
            if self.calibration_best is not None:
                result, error = self.calibration_best, ""
            self.calibration_ceiling = 0
            self.calibration_profiles = ()
            self.calibration_best = None
        self.testing = False
        if self.timing_settings != self.proposed():
            self.result_text.setText("设置已变更，请重新测试。")
        elif error:
            self.result_text.setText("未能完成测速。请确认当前项目的索引已就绪，再重试。")
        else:
            backend, limit, seconds, recommend = result
            device = "GPU" if backend == "gpu" else "CPU"
            elapsed = (f"{seconds:.2f} 秒" if seconds is not None
                       else f"超过 {self.timing_settings.qwen_wait_seconds:.1f} 秒" if recommend else "测试超时")
            if limit is None:
                self.result_text.setText(f"{device} 的 {QWEN_QUERY_CHARACTER_LIMITS[0]} 字测试耗时 {elapsed}。建议使用 GTE。")
            elif recommend:
                self.limit.setCurrentIndex(self.limit.findData(limit))
                self.result_text.setText(f"{device} 推荐 {limit:,} 字，平均耗时 {elapsed}。保存后生效。")
            else:
                note = ("，建议缩短题面或使用 GTE"
                        if seconds is None or seconds > self.timing_settings.qwen_wait_seconds else "")
                self.result_text.setText(f"{device} 处理 {limit:,} 字平均耗时 {elapsed}{note}。")
        self.refresh()

    def refresh(self, *_args):
        visible = self.dialog.semantic_retrieval_model.currentData() == "qwen4b"
        self.setVisible(visible)
        if not visible:
            return
        service = self.service
        state, done, total, remaining = service.preparation_progress() if service else ("idle", 0, 0, None)
        if self.calibration_settings is not None:
            if state == "ready" and service.matches(self.calibration_settings):
                self.calibration_settings = None
                self._run_timing(True)
            elif state == "failed":
                self.calibration_settings = None
                self._show_timing(None, "长题测速准备失败")
        active, complete, count, failed, batch_done, batch_total, batch_remaining = (
            service.batch_progress() if service else ("", 0, 0, 0, 0, 0, None)
        )
        project = self.dialog.project.currentData()
        aligned = service is not None and service.matches(self.proposed())
        idle = getattr(self.window, "_phase", "stopped") == "stopped"
        can_prepare = service is not None and idle and bool(project) and not self.testing
        indexing, cancelled = service.indexing_status() if service else (False, False)
        self.all_button.setEnabled(can_prepare and not indexing and bool(self.window.project_options))
        self.cancel_button.setEnabled(indexing and not self.testing)
        can_test = idle and aligned and state == "ready" and not indexing and not self.testing
        self.test_button.setEnabled(can_test)
        self.recommend_button.setEnabled(can_test)
        status = preparation_label(state, remaining) if aligned else "索引就绪后即可测试。"
        owner = service.ready_owner() if aligned and state == "ready" else None
        if owner is not None and owner.backend == "cpu" and self.use_gpu.isChecked():
            status += "，本次使用 CPU。建议先测试耗时。"
        if cancelled:
            status = "已终止建立索引，已完成的索引可继续使用。"
        elif active:
            status = f"正在建立索引 {complete + 1}/{count} · {dict(self.window.project_options).get(active, active)}"
            if batch_remaining is not None:
                status += f"，当前项目预计剩余 {ceil(batch_remaining)} 秒"
            done = complete * 1000 + (round(batch_done / batch_total * 1000) if batch_total else 0)
            total = count * 1000
        elif count and complete == count:
            status += f"。其余项目完成 {complete - failed}/{count} 个"
        if total and (active or state == "indexing"):
            status += f" · {round(done / total * 100)}%"
        self.state_text.setText(status)
        self.progress.setVisible(indexing and (aligned or bool(active)))
        self.progress.setRange(0, total)
        self.progress.setValue(done)
