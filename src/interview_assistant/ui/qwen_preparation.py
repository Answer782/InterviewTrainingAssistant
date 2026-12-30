"""Controls for preparing and timing the local Qwen material index."""
from concurrent.futures import Future
from dataclasses import replace
from threading import Event

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QLabel

from ..config import (
    DEFAULT_QWEN_RECOMMENDATION_SECONDS,
    DEFAULT_QWEN_WAIT_SECONDS,
    QWEN_QUERY_CHARACTER_LIMITS,
)
from ..knowledge.qwen_passage_ranker import qwen_query_profile
from .index_setup_controls import (
    IndexResultLabel,
    IndexSetupPanel,
    SecondsSpinBox,
    preparation_label,
)
from .personal_materials_dialog import _LocalOperation


class QwenSetup(IndexSetupPanel):
    measured = Signal(object, str)
    timing_sample = Signal(str, int)

    def __init__(self, dialog, window, combo_type):
        super().__init__(dialog)
        self.dialog, self.window = dialog, window
        self.service = getattr(window, "qwen_preparation", None)
        self.testing = False
        self._timing_stop = Event()
        dialog.finished.connect(lambda _result: self.cancel_timing())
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
        self.limit.setAccessibleName("Qwen 选材读取题末字数")
        for value in QWEN_QUERY_CHARACTER_LIMITS:
            self.limit.addItem(f"{value:,} 字", value)
        self.limit.setCurrentIndex(self.limit.findData(window.settings.qwen_query_character_limit))
        self.recommendation_seconds = SecondsSpinBox("选材目标耗时", window.settings.qwen_recommendation_seconds)
        self.wait_seconds = SecondsSpinBox("等待 Qwen 上限", window.settings.qwen_wait_seconds)
        self.note = QLabel("超过上限时，Qwen 用末尾文字选材。答题仍使用完整原题。")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        self.warning = QLabel("CPU 选材可能较慢。请在本机测试，或选择 GTE。", self)
        self.warning.setWordWrap(True)
        self.warning.setProperty("muted", True)
        self.warning.setVisible(not self.use_gpu.isChecked())
        self.use_gpu.toggled.connect(lambda enabled: self.warning.setVisible(not enabled))
        self.state_text = IndexResultLabel()
        self.result_text = IndexResultLabel()
        self.progress = self.progress_bar("Qwen 准备进度")
        layout = self.layout_column
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("运行设备", self.use_gpu)
        form.addRow("选材读取题末字数", self.limit)
        layout.addLayout(form)
        layout.addWidget(self.warning)
        layout.addWidget(self.note)
        self.reset_timing = self.add_timing_fields(self._action, self.recommendation_seconds, self.wait_seconds)
        self.test_button, self.recommend_button = self.add_index_actions(self._action, self.keep_indexes)
        layout.addWidget(self.progress)
        layout.addWidget(self.state_text)
        layout.addWidget(self.result_text)
        self.measured.connect(self._show_timing)
        self.timing_sample.connect(self._show_sample)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        dialog.semantic_retrieval_model.currentIndexChanged.connect(self._selection_changed)
        dialog.project.currentIndexChanged.connect(self._selection_changed)
        dialog.answer_material_strategy.currentIndexChanged.connect(self._selection_changed)
        self.limit.currentIndexChanged.connect(self._selection_changed)
        self.recommendation_seconds.valueChanged.connect(self._selection_changed)
        self.wait_seconds.valueChanged.connect(self._selection_changed)
        self.use_gpu.toggled.connect(self._selection_changed)
        self.refresh()

    def _current_page(self):
        return (not self.window._local_data_stop_requested.is_set()
                and getattr(self.window, "_dialog", self.dialog) is self.dialog
                and self.dialog.semantic_retrieval_model.currentData() == "qwen4b")

    def cancel_timing(self):
        self._timing_stop.set()
        # Between profiles there is no queued completion left to retire us.
        if self.calibration_settings is not None:
            self._show_timing(None, "")

    def _selection_changed(self, *_args):
        if self.testing and self.proposed() != self.timing_settings:
            self.cancel_timing()
        if not self.testing:
            self.result_text.clear()
        self.refresh()

    def proposed(self):
        return replace(self.window.settings, semantic_retrieval_model=self.dialog.semantic_retrieval_model.currentData(),
                       active_project_id=self.dialog.project.currentData() or "",
                       answer_material_strategy=("broad" if getattr(getattr(self.dialog, "course", None), "active", False)
                         else self.dialog.answer_material_strategy.currentData()),
                       qwen_use_gpu=self.use_gpu.isChecked(), qwen_query_character_limit=self.limit.currentData(),
                       qwen_recommendation_seconds=self.recommendation_seconds.value(), qwen_wait_seconds=self.wait_seconds.value(),
                       qwen_keep_project_indexes=self.keep_indexes.isChecked())

    def _action(self, action):
        if not self._current_page():
            return
        operation = getattr(self.window, "_qwen_operation", None)
        if action != "cancel" and (self.window._phase != "stopped" or self.testing
                                   or (operation is not None and not operation.done())):
            return
        if action == "reset":
            self._restore_timing_defaults()
        elif action == "build":
            projects = self.selected_projects()
            if projects:
                self.service.prepare_all(self.proposed(), projects)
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
        self._timing_stop = Event()
        self.timing_settings = self.proposed()
        if recommend:
            owner = self.service.ready_owner()
            if owner is None:
                self._show_timing(None, "当前项目索引尚未就绪")
                return
            self.calibration_ceiling = owner.query_profile[0]
            self.calibration_profiles = tuple(dict.fromkeys(
                qwen_query_profile(size)[0] for size in QWEN_QUERY_CHARACTER_LIMITS
                if size > self.calibration_ceiling
            ))
            self.calibration_minimum = QWEN_QUERY_CHARACTER_LIMITS[0]
            self.calibration_best = None
            self._run_timing(True)
        else:
            self._run_timing(False)
        self.refresh()

    def _next_calibration_profile(self):
        self.calibration_minimum = self.calibration_ceiling + QWEN_QUERY_CHARACTER_LIMITS[0]
        self.calibration_ceiling, *remaining = self.calibration_profiles
        self.calibration_profiles = tuple(remaining)
        self.calibration_settings = replace(self.timing_settings, qwen_query_character_limit=self.calibration_ceiling)
        self.result_text.setText(f"正在准备 {self.calibration_minimum:,}–{self.calibration_ceiling:,} 字测速。")
        self.service.sync(self.calibration_settings)

    def _show_sample(self, backend, size):
        if self.testing and not self._timing_stop.is_set() and self._current_page():
            device = "GPU" if backend == "gpu" else "CPU"
            self.result_text.setText(f"正在用 {device} 测试 {size:,} 字。")

    def _run_timing(self, recommend):
        settings = self.timing_settings
        minimum = self.calibration_minimum if recommend else QWEN_QUERY_CHARACTER_LIMITS[0]
        previous = self.calibration_best[1:3] if self.calibration_best is not None else None
        self.result_text.setText("正在本机测试。")
        stop, app_stop = self._timing_stop, self.window._local_data_stop_requested
        service, sample = self.service, self.timing_sample.emit

        def check():
            if stop.is_set() or app_stop.is_set():
                raise RuntimeError("Qwen 测速已取消。")

        def report(backend, size):
            check()
            sample(backend, size)

        def perform():
            check()
            return service.measure(settings, recommend=recommend, minimum=minimum, previous=previous,
                                   on_sample=report, check_cancelled=check)

        completion = self.window._qwen_operation = Future()
        _LocalOperation(perform, self.measured, completion=completion, retain_value=False).start()

    def _show_timing(self, result, error):
        if not self.testing:
            return
        if self._timing_stop.is_set() or not self._current_page() or self.window._phase != "stopped":
            self.testing = False
            self.calibration_settings = self.calibration_best = None
            self.calibration_ceiling, self.calibration_profiles = 0, ()
            if getattr(self.window, "_dialog", self.dialog) is self.dialog:
                self.result_text.clear()
            return
        if self.calibration_ceiling:
            if self.timing_settings == self.proposed() and not error and result[1] is not None:
                target = self.timing_settings.qwen_recommendation_seconds
                wait = self.timing_settings.qwen_wait_seconds
                best = self.calibration_best
                if best is None or abs(result[2] - target) < abs(best[2] - target):
                    self.calibration_best = result
                low = round(min(target, wait) * 0.9, 3)
                if result[1] == self.calibration_ceiling and result[2] < low and self.calibration_profiles:
                    self._next_calibration_profile()
                    self.refresh()
                    return
            if self.calibration_best is not None:
                result, error = self.calibration_best, ""
                # An unsuccessful larger profile may have fallen back to CPU,
                # or left a much larger inference workspace allocated. Restore
                # the smallest profile covering both the draft and the saved
                # configuration, without interrupting an active interview.
                limit = max(result[1], self.window.settings.qwen_query_character_limit)
                if (self.timing_settings == self.proposed() and self.window._phase == "stopped"
                        and qwen_query_profile(limit)[0] < self.calibration_ceiling):
                    self.service.sync(replace(self.timing_settings, qwen_query_character_limit=limit),
                                      exact_profile=True)
            self.calibration_ceiling = 0
            self.calibration_profiles = ()
            self.calibration_best = None
        self.testing = False
        if self.timing_settings != self.proposed():
            self.result_text.setText("设置已变更，请重新测试。")
        elif error == "qwen_timing_no_ranking":
            self.result_text.setText("Qwen 未返回有效排序，字数未变。请检查模型和索引后重试。", state="danger")
        elif error:
            self.result_text.setText("未能完成测速。请确认当前项目的索引已就绪，再重试。", state="danger")
        else:
            backend, limit, seconds, recommend = result
            device = "GPU" if backend == "gpu" else "CPU"
            elapsed = f"{seconds:.2f} 秒" if seconds is not None else "测试超时"
            target = self.timing_settings.qwen_recommendation_seconds
            if limit is None:
                minimum = QWEN_QUERY_CHARACTER_LIMITS[0]
                if seconds is None:
                    wait = self.timing_settings.qwen_wait_seconds
                    message = (f"{device} 测试 {minimum} 字时，Qwen 未在 {wait:.1f} 秒内返回。"
                               "请在负载较低时重测，仍超时可改用 GTE。")
                else:
                    message = (f"{device} 测试 {minimum} 字，组合选材平均耗时 {elapsed}，未达到设定要求。"
                               "可调整时间或改用 GTE。")
                self.result_text.setText(message, state="danger")
            else:
                if recommend:
                    self.limit.setCurrentIndex(self.limit.findData(limit))
                    status = "待保存" if limit != self.window.settings.qwen_query_character_limit else "与已保存值一致"
                    message = f"{device} 推荐 {limit:,} 字（{status}），组合选材平均 {elapsed}，目标 {target:.1f} 秒"
                    if seconds < round(target * 0.9, 3):
                        message += "。这是目前最接近目标的可用档位"
                elif seconds is None:
                    message = f"{device} 的 {limit:,} 字测试超时"
                else:
                    message = f"{device} 测试 {limit:,} 字，组合选材平均耗时 {elapsed}"
                self.result_text.show_timing(message, seconds, target,
                                             can_increase=not recommend and limit < QWEN_QUERY_CHARACTER_LIMITS[-1])
        self.refresh()

    def refresh(self, *_args):
        visible = self.dialog.semantic_retrieval_model.currentData() == "qwen4b"
        self.setVisible(visible)
        if not visible:
            return
        service = self.service
        state, done, total, remaining = service.preparation_progress() if service else ("idle", 0, 0, None)
        if self.calibration_settings is not None:
            if not self._current_page() or self.window._phase != "stopped":
                self.cancel_timing()
                return
            if state == "ready" and service.matches(self.calibration_settings):
                self.calibration_settings = None
                self._run_timing(True)
            elif state in {"failed", "cancelled", "idle"}:
                self.calibration_settings = None
                self._show_timing(None, "长题测速准备失败")
        active, complete, count, failed, batch = (
            service.batch_progress() if service else ("", 0, 0, 0, None)
        )
        aligned = service is not None and (
            service.matches(self.proposed()) or (
                state == "failed" and getattr(service, "first_project", None) == self.dialog.project.currentData()))
        operation = getattr(self.window, "_qwen_operation", None)
        idle = (self._current_page() and getattr(self.window, "_phase", "stopped") == "stopped"
                and (operation is None or operation.done()))
        can_prepare = service is not None and idle and not self.testing and bool(self.selected_projects())
        indexing, cancelled = service.indexing_status() if service else (False, False)
        stopping = cancelled and bool(active)
        self.set_index_action(indexing=indexing, stopping=stopping,
                              can_prepare=can_prepare,
                              can_cancel=not self.testing)
        can_test = idle and aligned and state == "ready" and not indexing and not self.testing
        self.test_button.setEnabled(can_test and not stopping)
        self.recommend_button.setEnabled(can_test and not stopping)
        status = preparation_label(state, remaining, done, total) if aligned else "索引就绪后即可测试。"
        if aligned and state == "failed":
            reason = service.failure_reason()
            if reason:
                status = f"本地索引准备失败：{reason}"
        tone = "success" if aligned and state == "ready" else "danger" if aligned and state == "failed" else None
        owner = service.ready_owner() if aligned and state == "ready" else None
        if owner is not None and owner.backend == "cpu" and self.use_gpu.isChecked():
            status += "，本次使用 CPU。建议先测试耗时。"
            tone = "warning"
        if stopping:
            status = "正在终止建立索引。"
            tone = None
        elif cancelled:
            status = "已终止建立索引，已完成的索引可继续使用。"
            tone = None
        elif active:
            stage, done, total, remaining = batch
            name = dict(self.window.project_options).get(active, active)
            detail = preparation_label(stage, remaining, done, total)
            status = f"其余项目 {complete + 1}/{count} · {name}\n{detail}"
            tone = None
        elif count and complete == count:
            status += f"。其余项目完成 {complete - failed}/{count} 个"
            if failed and tone != "danger":
                tone = "warning"
        self.state_text.setText(status, state=tone)
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.progress.setVisible(indexing and (aligned or bool(active)))
