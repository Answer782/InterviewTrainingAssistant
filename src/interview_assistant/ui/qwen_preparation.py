"""Controls for preparing and timing the local Qwen material index."""
from dataclasses import replace

from PySide6.QtCore import QThreadPool, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QLabel

from ..config import (
    DEFAULT_QWEN_RECOMMENDATION_SECONDS,
    DEFAULT_QWEN_WAIT_SECONDS,
    QWEN_QUERY_CHARACTER_LIMITS,
)
from .index_setup_controls import (
    IndexResultLabel,
    IndexSetupPanel,
    SecondsSpinBox,
    preparation_label,
    time_fields,
)
from .personal_materials_dialog import _LocalOperation


class QwenSetup(IndexSetupPanel):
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
        self.recommendation_seconds = SecondsSpinBox("建议平均耗时", window.settings.qwen_recommendation_seconds)
        self.wait_seconds = SecondsSpinBox("等待千问上限", window.settings.qwen_wait_seconds)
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
        self.result_text = IndexResultLabel()
        self.progress = self.progress_bar("千问准备进度")
        layout = self.layout_column
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("运行设备", self.use_gpu)
        form.addRow("字数上限", self.limit)
        layout.addLayout(form)
        layout.addWidget(self.warning)
        layout.addWidget(self.note)
        layout.addLayout(time_fields(self.recommendation_seconds, self.wait_seconds))
        actions = self.add_index_actions(self._action, self.keep_indexes)
        (self.reset_timing, self.all_button, self.cancel_button,
         self.test_button, self.recommend_button) = actions
        layout.addWidget(self.progress)
        layout.addWidget(self.state_text)
        layout.addWidget(self.result_text)
        self.measured.connect(self._show_timing)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        dialog.semantic_retrieval_model.currentIndexChanged.connect(self._selection_changed)
        dialog.project.currentIndexChanged.connect(self._selection_changed)
        self.refresh()

    def _selection_changed(self, *_args):
        if not self.testing:
            self.result_text.clear()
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
        active, complete, count, failed, batch = (
            service.batch_progress() if service else ("", 0, 0, 0, None)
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
        status = preparation_label(state, remaining, done, total) if aligned else "索引就绪后即可测试。"
        owner = service.ready_owner() if aligned and state == "ready" else None
        if owner is not None and owner.backend == "cpu" and self.use_gpu.isChecked():
            status += "，本次使用 CPU。建议先测试耗时。"
        if cancelled:
            status = "已终止建立索引，已完成的索引可继续使用。"
        elif active:
            stage, done, total, remaining = batch
            name = dict(self.window.project_options).get(active, active)
            detail = preparation_label(stage, remaining, done, total)
            status = f"其余项目 {complete + 1}/{count} · {name}\n{detail}"
        elif count and complete == count:
            status += f"。其余项目完成 {complete - failed}/{count} 个"
        if self.state_text.text() != status:
            self.state_text.setText(status)
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.progress.setVisible(indexing and (aligned or bool(active)))
