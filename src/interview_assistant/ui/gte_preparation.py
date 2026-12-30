"""Settings controls for GTE project preparation and local timing."""

from concurrent.futures import Future
from dataclasses import replace
from threading import Event

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QFormLayout, QLabel

from ..application.gte_preparation import GteIndexPreparation, measure_gte
from ..config import DEFAULT_GTE_RECOMMENDATION_SECONDS, SEMANTIC_QUERY_CHARACTER_LIMITS
from .index_setup_controls import (
    IndexResultLabel,
    IndexSetupPanel,
    SecondsSpinBox,
    preparation_label,
)
from .personal_materials_dialog import _LocalOperation


class GteSetup(IndexSetupPanel):
    progress_received = Signal(int, int)
    finished = Signal(object, str)

    def __init__(self, dialog, window, combo_type):
        super().__init__(dialog)
        self.dialog, self.window = dialog, window
        if window.gte_preparation is None and window.material_paths is not None:
            window.gte_preparation = GteIndexPreparation(window.material_paths)
        self.service = window.gte_preparation
        self.stop = Event()
        self.pending = None
        self.limit = combo_type()
        self.limit.setAccessibleName("GTE 选材读取题末字数")
        self.limit.addItem("自动", 0)
        for value in SEMANTIC_QUERY_CHARACTER_LIMITS:
            self.limit.addItem(f"{value:,} 字", value)
        self.limit.setCurrentIndex(self.limit.findData(window.settings.gte_query_character_limit))
        self.target = SecondsSpinBox("GTE 选材目标耗时", window.settings.gte_recommendation_seconds)
        self.note = QLabel("仅限制本地选材读取的题末长度，答题仍用完整题目。")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        self.index_status = IndexResultLabel()
        self.result = IndexResultLabel()
        self.progress = self.progress_bar("GTE 准备或测速进度")
        layout = self.layout_column
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("选材读取题末字数", self.limit)
        layout.addLayout(form)
        layout.addWidget(self.note)
        self.reset_timing = self.add_timing_fields(self._start, self.target)
        self.test_button, self.recommend_button = self.add_index_actions(self._start)
        self.test_button.setToolTip("自动档按 6,000 字测试本地选材耗时。")
        layout.addWidget(self.progress)
        layout.addWidget(self.index_status)
        layout.addWidget(self.result)
        self.progress_received.connect(self._progress)
        self.finished.connect(self._finish)
        dialog.finished.connect(lambda _result: self.stop.set())
        self.limit.currentIndexChanged.connect(self.result.clear)
        self.target.valueChanged.connect(self.result.clear)
        dialog.answer_material_strategy.currentIndexChanged.connect(self.result.clear)
        dialog.project.currentIndexChanged.connect(self._selection_changed)
        dialog.semantic_retrieval_model.currentIndexChanged.connect(self._selection_changed)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._refresh)
        self.timer.start()
        self._refresh()

    def _selection_changed(self, *_args):
        self.stop.set()
        self.result.clear()
        self._refresh()

    def _refresh(self):
        self.setVisible(self.dialog.semantic_retrieval_model.currentData() == "gte")
        if self.isHidden():
            return
        operation = self.window._gte_operation
        project = self.dialog.project.currentData()
        enabled = (self.pending is None and self.service is not None and self.window.material_paths is not None
                   and self.window._phase == "stopped" and bool(self.selected_projects())
                   and (operation is None or operation.done())
                   and not self.window._local_data_stop_requested.is_set())
        state, done, total, failed, indexing, cancelled = self.service.status() if self.service else ("idle", 0, 0, 0, False, False)
        stopping = indexing and cancelled
        self.set_index_action(indexing=indexing, stopping=stopping, can_prepare=enabled)
        ready = self.service is not None and self.service.ready_for(project)
        can_test = enabled and not indexing and ready
        self.test_button.setEnabled(can_test)
        self.recommend_button.setEnabled(can_test)
        if self.pending is None:
            self.progress.setVisible(indexing and not cancelled)
        same_project = getattr(self.service, "first_project", project) == project
        if stopping:
            self.index_status.setText("正在终止建立索引。")
        elif cancelled and same_project:
            self.index_status.setText("已终止建立索引，已完成的索引可继续使用。")
        elif indexing:
            _, vectors, vector_total, remaining = self.service.preparation_progress()
            if self.pending is None:
                if vector_total:
                    self.progress.setRange(0, total * 1000)
                    self.progress.setValue(done * 1000 + round(vectors / vector_total * 1000))
                else:
                    self.progress.setRange(0, 0)
            detail = preparation_label("gte_indexing", remaining, vectors, vector_total)
            self.index_status.setText(f"{detail}。已处理 {done}/{total} 个项目。")
        elif total and same_project:
            completed = max(0, done - failed)
            state_text = "当前项目索引未能建立。" if state == "failed" else ""
            tone = "danger" if state_text else "warning" if failed else "success" if ready else None
            if total == 1:
                self.index_status.setText(state_text or ("当前项目索引已就绪。" if ready else "当前项目等待建立索引。"), state=tone)
            else:
                self.index_status.setText(f"{state_text}索引已就绪 {completed}/{total} 个项目。", state=tone)
        elif ready:
            self.index_status.setText("当前项目索引已就绪。", state="success")
        else:
            self.index_status.setText("请先建立索引，再测试选材耗时。")

    def _start(self, action):
        if (self.window._local_data_stop_requested.is_set()
                or getattr(self.window, "_dialog", self.dialog) is not self.dialog
                or self.dialog.semantic_retrieval_model.currentData() != "gte"):
            return
        operation = self.window._gte_operation
        if action != "cancel" and (self.window._phase != "stopped" or self.pending is not None
                                   or (operation is not None and not operation.done())):
            return
        if action == "reset":
            self.target.setValue(DEFAULT_GTE_RECOMMENDATION_SECONDS)
            return
        project = self.dialog.project.currentData()
        if action == "build":
            projects = self.selected_projects()
            if projects:
                self.service.prepare_all(project, projects)
            self._refresh()
            return
        if action == "cancel":
            self.service.cancel_indexing()
            self._refresh()
            return
        settings = replace(self.window.settings, semantic_retrieval_model="gte", active_project_id=project,
                           gte_query_character_limit=0, gte_recommendation_seconds=self.target.value(),
                           answer_material_strategy=("broad" if getattr(getattr(self.dialog, "course", None), "active", False)
                         else self.dialog.answer_material_strategy.currentData()))
        selection = self.limit.currentData()
        stop = self.stop = Event()
        app_stop = self.window._local_data_stop_requested
        paths = self.window.material_paths
        self.pending = (action, project, selection, self.target.value(), settings.answer_material_strategy)
        self.result.setText("正在本机测试 GTE 选材。")
        self.progress.setRange(0, 0)
        self.progress.show()

        def check_cancelled():
            if stop.is_set() or app_stop.is_set():
                raise RuntimeError("GTE 操作已取消。")

        def perform():
            return measure_gte(paths, settings, selection or SEMANTIC_QUERY_CHARACTER_LIMITS[-1],
                               recommend=action == "recommend", check_cancelled=check_cancelled,
                               report_progress=self.progress_received.emit)

        completion = self.window._gte_operation = Future()
        self._refresh()
        _LocalOperation(perform, self.finished, completion=completion).start()

    def _progress(self, done, total):
        if self.stop.is_set() or self.window._local_data_stop_requested.is_set():
            return
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def _finish(self, value, error):
        if (self.pending is None or self.window._local_data_stop_requested.is_set()
                or getattr(self.window, "_dialog", self.dialog) is not self.dialog):
            self.pending = None
            return
        self.progress.hide()
        action, project, selection, target, strategy = self.pending
        self.pending = None
        self._refresh()
        if self.stop.is_set() or self.window._phase != "stopped":
            return
        if error:
            self.result.setText(f"GTE 操作未完成。{error}", state="danger")
        elif (project, selection, target, strategy) != (self.dialog.project.currentData(), self.limit.currentData(),
                self.target.value(), ("broad" if getattr(getattr(self.dialog, "course", None), "active", False)
                         else self.dialog.answer_material_strategy.currentData())):
            self.result.setText("设置已变更，请重新测试。")
        else:
            limit, elapsed = value
            if limit is None:
                self.result.show_timing(f"最小档平均耗时 {elapsed:.2f} 秒", elapsed, target)
            elif action == "recommend":
                self.limit.setCurrentIndex(self.limit.findData(limit))
                status = "待保存" if limit != self.window.settings.gte_query_character_limit else "与已保存值一致"
                self.result.show_timing(f"推荐 {limit:,} 字（{status}），平均耗时 {elapsed:.2f} 秒",
                                        elapsed, target, can_increase=limit < SEMANTIC_QUERY_CHARACTER_LIMITS[-1])
            else:
                self.result.show_timing(f"{limit:,} 字平均选材耗时 {elapsed:.2f} 秒", elapsed, target,
                                        can_increase=limit < SEMANTIC_QUERY_CHARACTER_LIMITS[-1])
