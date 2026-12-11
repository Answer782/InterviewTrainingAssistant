"""Settings controls for GTE project preparation and local timing."""

from concurrent.futures import Future
from dataclasses import replace
from threading import Event

from PySide6.QtCore import QThreadPool, QTimer, Signal
from PySide6.QtWidgets import QFormLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from ..application.gte_preparation import GteIndexPreparation, measure_gte
from ..config import DEFAULT_GTE_RECOMMENDATION_SECONDS, SEMANTIC_QUERY_CHARACTER_LIMITS
from .personal_materials_dialog import _LocalOperation
from .qwen_preparation import _SecondsSpinBox, add_preparation_actions, preparation_label


class GteSetup(QWidget):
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
        self.limit.setAccessibleName("GTE 选材字数上限")
        self.limit.addItem("自动", 0)
        for value in SEMANTIC_QUERY_CHARACTER_LIMITS:
            self.limit.addItem(f"{value:,} 字", value)
        self.limit.setCurrentIndex(self.limit.findData(window.settings.gte_query_character_limit))
        self.target = _SecondsSpinBox()
        self.target.setRange(0.1, 60.0)
        self.target.setDecimals(1)
        self.target.setSingleStep(0.1)
        self.target.setSuffix(" 秒")
        self.target.setValue(window.settings.gte_recommendation_seconds)
        self.target.setAccessibleName("GTE 建议平均耗时")
        self.note = QLabel("固定字数用于题末选材。答题使用完整题目。")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        self.index_status = QLabel()
        self.index_status.setWordWrap(True)
        self.index_status.setProperty("muted", True)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setProperty("muted", True)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("GTE 准备或测速进度")
        self.progress.setProperty("qwenPreparation", True)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("字数上限", self.limit)
        form.addRow(self.note)
        form.addRow("建议平均耗时", self.target)
        layout.addLayout(form)
        (self.reset_timing, self.all_button, self.cancel_button,
         self.test_button, self.recommend_button) = add_preparation_actions(layout, self._start)
        self.test_button.setToolTip("字数上限为自动时，测试 6,000 字。")
        form.addRow(self.reset_timing)
        layout.addWidget(self.progress)
        layout.addWidget(self.index_status)
        layout.addWidget(self.result)
        self.progress_received.connect(self._progress)
        self.finished.connect(self._finish)
        dialog.finished.connect(lambda _result: self.stop.set())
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
        enabled = (self.pending is None and self.window.material_paths is not None and self.window._phase == "stopped"
                   and bool(self.dialog.project.currentData()) and (operation is None or operation.done())
                   and not self.window._local_data_stop_requested.is_set())
        _, done, total, failed, indexing, cancelled = self.service.status() if self.service else ("idle", 0, 0, 0, False, False)
        self.all_button.setEnabled(enabled and not indexing)
        can_test = enabled and not indexing and self.service is not None and self.service.ready_for(self.dialog.project.currentData())
        self.test_button.setEnabled(can_test)
        self.recommend_button.setEnabled(can_test)
        self.cancel_button.setEnabled(indexing and not cancelled)
        if self.pending is None:
            self.progress.setVisible(indexing and not cancelled)
        if cancelled:
            self.index_status.setText("已终止建立索引，已完成的索引可继续使用。")
        elif indexing:
            _, vectors, vector_total, remaining = self.service.preparation_progress()
            if self.pending is None:
                if vector_total:
                    self.progress.setRange(0, total * 1000)
                    self.progress.setValue(done * 1000 + round(vectors / vector_total * 1000))
                else:
                    self.progress.setRange(0, 0)
            detail = preparation_label("gte_indexing", remaining)
            self.index_status.setText(f"{detail}。已处理 {done}/{total} 个项目。")
        elif total:
            self.index_status.setText(f"索引已就绪 {max(0, done - failed)}/{total} 个项目。")
        elif not self.service or not self.service.ready_for(self.dialog.project.currentData()):
            self.index_status.setText("请先建立索引，再测速或检测推荐值。")

    def _start(self, action):
        if action == "reset":
            self.target.setValue(DEFAULT_GTE_RECOMMENDATION_SECONDS)
            return
        project = self.dialog.project.currentData()
        if action == "all":
            self.service.prepare_all(project, (identifier for identifier, _ in self.window.project_options))
            self._refresh()
            return
        if action == "cancel":
            self.service.cancel_indexing()
            self._refresh()
            return
        settings = replace(self.window.settings, semantic_retrieval_model="gte", active_project_id=project,
                           gte_query_character_limit=0, gte_recommendation_seconds=self.target.value(),
                           answer_material_strategy=self.dialog.answer_material_strategy.currentData())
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
        QThreadPool.globalInstance().start(_LocalOperation(perform, self.finished, completion=completion))

    def _progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def _finish(self, value, error):
        self.progress.hide()
        action, project, selection, target, strategy = self.pending
        self.pending = None
        self._refresh()
        if self.stop.is_set():
            return
        if error:
            self.result.setText(f"GTE 操作未完成。{error}")
        elif (project, selection, target, strategy) != (self.dialog.project.currentData(), self.limit.currentData(),
                self.target.value(), self.dialog.answer_material_strategy.currentData()):
            self.result.setText("设置已变更，请重新测试。")
        else:
            limit, elapsed = value
            if limit is None:
                self.result.setText(f"最小档平均耗时 {elapsed:.2f} 秒，超过设定目标。")
            elif action == "recommend":
                self.limit.setCurrentIndex(self.limit.findData(limit))
                self.result.setText(f"推荐 {limit:,} 字，平均耗时 {elapsed:.2f} 秒。保存后生效。")
            else:
                self.result.setText(f"{limit:,} 字平均选材耗时 {elapsed:.2f} 秒。")
