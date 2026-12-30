"""Local, pre-interview material review. Long hashing and retrieval stay off Qt."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from pathlib import Path
from threading import Event

from PySide6.QtCore import QRunnable, Qt, QThreadPool, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..answer_preferences import AnswerExpressionPreferences
from ..knowledge.context_pack import ContextPackError
from ..knowledge.fact_review import FACT_KINDS
from ..knowledge.material_versions import (
    MaterialVersionCleanupError,
    MaterialVersionPublicationError,
)
from ..knowledge.pack_provenance import read_reference
from ..knowledge.personal_materials import MaterialVersionPreviewError, PersonalMaterials
from ..knowledge.project_registry import PackRegistryError
from .capture_protection import choose_sensitive_path
from .dialog_geometry import ActionRows, FittedTextView, WorkAreaDialog, scroll_dialog_body
from .settings_controls import settings_note


def _release_worker_frames(error: Exception) -> None:
    # A receipt may outlive its view. Keep the error types and cleanup evidence,
    # but drop worker frames holding captured pixels or a prepared retriever.
    pending: list[BaseException | None] = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        current.__traceback__ = None
        pending.extend((current.__cause__, current.__context__))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        elif isinstance(current, MaterialVersionCleanupError):
            pending.extend((current.operation_error, current.cleanup_error))
        elif isinstance(current, MaterialVersionPublicationError):
            pending.append(current.operation_error)


class _LocalOperation(QRunnable):
    def __init__(self, operation, signal, *, completion=None, retain_value=True):
        super().__init__()
        self.operation = operation
        self.signal = signal
        self.completion = completion
        self.retain_value = retain_value

    def start(self):
        """Complete the normal receipt even when Qt cannot queue the runnable."""
        try:
            QThreadPool.globalInstance().start(self)
            return
        except RuntimeError:
            # Neither the original exception nor its frames belong in a UI receipt.
            failure = RuntimeError("无法启动本地操作，请重试。")
        if self.completion is not None:
            self.completion.set_result((None, failure))
        self._notify(None, failure)

    @Slot()
    def run(self):
        result = None
        failure = MaterialVersionCleanupError("本地资料操作未确认结束。")
        try:
            try:
                result, failure = self.operation(), None
            except Exception as exc:
                failure = exc
        finally:
            if self.completion is not None:
                # The desktop can observe terminal file work even after the
                # settings dialog and its queued signal receiver disappear.
                if failure is not None:
                    _release_worker_frames(failure)
                self.completion.set_result((result if self.retain_value else None, failure))
        self._notify(result, failure)

    def _notify(self, result, failure):
        try:
            self.signal.emit(result, (str(failure)[:480] or "资料操作未完成。") if failure is not None else "")
        except RuntimeError:
            # A listening-session END can dismiss the original source window.
            pass


def _review_notice(value):
    review = getattr(value, "fact_review", None)
    if review is not None and review.warning_count:
        return f" 有 {review.warning_count} 条事实核对提示，可继续试用。"
    return ""


def _preview_text(value):
    fixed = "\n".join(f"{card_id} · {category}" for card_id, category in value.fixed_cards)
    aliases = "\n".join(f"{term} · {'、'.join(forms)}" + (f" · {expansion}" if expansion else "")
                        for term, forms, expansion in value.aliases)
    personal = "\n".join(value.personal_sources) or "没有可识别的本人优先来源，涉及个人事实时按待核实处理。"
    index = f"已加载并核对 · {value.index_digest[:12]}" if value.index_digest else "未核对到索引摘要"
    review = getattr(value, "fact_review", None)
    facts = ""
    if review is not None:
        counts = "、".join(f"{FACT_KINDS.get(kind, '未分类')} {count} 条" for kind, count in review.counts)
        if review.warning_count:
            facts = "事实待核对 · 按编号查看事实账本或冲突报告，核实前请勿采用有争议的数字和职责。\n"
            facts += "\n".join(review.warnings) + "\n"
            if review.warning_count > len(review.warnings):
                facts += f"以上仅列出前 {len(review.warnings)} 条，请复核完整账本。\n"
        if counts:
            facts += f"事实分类 · {counts}\n\n"
    return (
        f"{value.company} · {value.role}\n{value.project_id}\n版本 {value.version or value.epoch[:12]}\n"
        f"更新时间 {value.updated_at}\n\n{facts}固定稿 ({len(value.fixed_cards)})\n{fixed or '无'}\n\n"
        + f"语义索引\n{index}\n\n本人资料来源\n{personal}\n\n"
        + "项目笔记与知识参考\n" + "\n".join(value.notes)
        + "\n\n热词\n" + ("、".join(value.hotwords) or "无")
        + "\n\n术语字典（原词 · 听错词 · 全称）\n" + (aliases or "无"))


def _read_comparison(service, project_id, hotwords):
    if not project_id:
        return None
    try:
        return service.preview(project_id, hotwords=hotwords)
    except (PackRegistryError, ContextPackError, OSError):
        return None


def _index_label(preview):
    return f"已核对 {preview.index_digest[:12]}" if preview.index_digest else "摘要未确认"


def _pack_delta(previous, target):
    if previous is None:
        return "当前资料包对照不可用，以下为目标包的本次核对结果。"
    lines = []
    for label, before, after in (
        ("版本", previous.version or previous.epoch[:12], target.version or target.epoch[:12]),
        ("固定稿数量", len(previous.fixed_cards), len(target.fixed_cards)),
        ("语义索引", _index_label(previous), _index_label(target)),
    ):
        if before != after:
            lines.append(f"{label} · {before} → {after}")
    added = tuple(word for word in target.hotwords if word not in previous.hotwords)
    removed = tuple(word for word in previous.hotwords if word not in target.hotwords)
    if added:
        lines.append(f"新增热词 · {'、'.join(added)}")
    if removed:
        lines.append(f"减少热词 · {'、'.join(removed)}")
    return "\n".join(lines) or "版本、固定稿数量、索引与热词核对结果相同。"


def _answer_preference_delta(before, after, project_id):
    if before is None or after is None:
        return ""
    old = AnswerExpressionPreferences.from_settings(before)
    new = AnswerExpressionPreferences.from_settings(after, project_id=project_id)
    labels = {"detail_level": "详略", "tone": "表达方式", "structure": "回答结构",
              "language_preference": "回答语言", "code_language": "优先代码语言"}
    changes = (f"{label} · {getattr(old, key)} → {getattr(new, key)}" for key, label in labels.items()
               if getattr(old, key) != getattr(new, key))
    return "\n".join(changes) or "答题偏好相同。"


class ProjectSelectionPreview(WorkAreaDialog):
    """Read-only preview of the exact project being saved in Settings."""

    preferred_size = (630, 500)
    _finished = Signal(object, str)

    def __init__(self, parent, *, stop_requested: Event):
        super().__init__(parent)
        self._stop_requested = stop_requested
        self.reviewed_pack = None
        self.compare_from = self.compare_to = None
        self.setWindowTitle("确认切换项目")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        body = QVBoxLayout(scroll_dialog_body(layout, fit_dialog=self))
        self.status = QLabel("正在核对本地资料…")
        self.status.setWordWrap(True)
        self.details = FittedTextView(self, collapse_empty=True)
        self.confirm_button = QPushButton("确认切换并保存")
        self.confirm_button.setEnabled(False)
        self.confirm_button.clicked.connect(self.accept)
        cancel = QPushButton("取消切换")
        cancel.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.confirm_button)
        body.addWidget(self.status)
        body.addWidget(self.details)
        layout.addLayout(buttons)
        self._finished.connect(self._show_verified, Qt.ConnectionType.QueuedConnection)

    def load(self, paths, project_id, hotwords, *, completion):
        self._project_id = project_id
        stop = self._stop_requested
        before = self.compare_from

        def preview():
            if not stop.is_set():
                service = PersonalMaterials(paths)
                value = service.preview(project_id, hotwords=hotwords)
                previous = (_read_comparison(service, before.active_project_id,
                            before.cloud_asr_project_vocabulary.get(before.active_project_id))
                            if before is not None and not stop.is_set() else None)
                return value, previous

        _LocalOperation(preview, self._finished, completion=completion).start()

    @Slot(object, str)
    def _show_verified(self, value, error):
        if self._stop_requested.is_set():
            return
        if error or value is None:
            self.status.setText("资料校验未通过。请核对该项目的资料包后重试。")
            self.details.setPlainText(error)
            self.queue_content_fit()
            return
        value, previous = value
        if value.project_id != self._project_id:
            self.status.setText("资料校验未通过。请核对该项目的资料包后重试。")
            return
        self.reviewed_pack = value
        delta = _pack_delta(previous, value)
        preferences = _answer_preference_delta(self.compare_from, self.compare_to, value.project_id)
        self.details.setPlainText("\n\n".join(part for part in (delta, preferences, _preview_text(value)) if part))
        self.status.setText("已核对当前版本。确认后将在下次开场使用此项目。" + _review_notice(value))
        self.confirm_button.setEnabled(True)
        self.queue_content_fit()


class PersonalMaterialsDialog(WorkAreaDialog):
    preferred_size = (660, 550)
    project_activated = Signal(str)
    _finished = Signal(object, str)

    def __init__(self, paths, current_project_id, hotwords_for_project, parent=None, *,
                 admit_popup=None, retirement_projects=(), retirement_handles_unconfirmed=False, preview_current=True):
        super().__init__(parent)
        self._admit_popup = admit_popup
        self.service = PersonalMaterials(paths, isolate_models=True)
        self.hotwords_for_project = hotwords_for_project
        self.preview = None
        self._pending = None
        self._read_only = self._close_after_write = False
        self._stop_requested = Event()
        self._operation: Future[tuple[object, Exception | None]] | None = None
        self._other_cleanup_unconfirmed = False
        self._retirement_projects = retirement_projects
        self._retirement_directory_unconfirmed = False
        self._retirement_handles_unconfirmed = retirement_handles_unconfirmed
        self._retrying_retirement = False
        self._checking_retirement_directory = False
        self._finished.connect(self._receive, Qt.ConnectionType.QueuedConnection)
        self.setWindowTitle("本地项目资料")
        outer = QVBoxLayout(self)
        guide = self.guide_button = QPushButton("制作说明与 AI 提示词")
        guide.clicked.connect(self._open_pack_guide)
        outer.addWidget(guide, alignment=Qt.AlignmentFlag.AlignLeft)
        layout = QVBoxLayout(scroll_dialog_body(outer, fit_dialog=self))
        layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.project = QComboBox()
        self.project.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.project.setMinimumContentsLength(6)
        self.keep = QComboBox()
        for count in range(2, 6):
            self.keep.addItem(str(count), count)
        self.keep.setCurrentIndex(self.keep.findData(3))
        self.keep.setEnabled(paths.portable)
        form.addRow("预览项目", self.project)
        form.addRow("目标保留版本数", self.keep)
        self.keep.setAccessibleName("目标保留版本数")
        self.keep.setToolTip("当前版、上次可用版和待试用版优先保留，实际数量可能超过目标。")
        if paths.portable:
            form.addRow(settings_note(self.keep.toolTip()))
        layout.addLayout(form)
        actions = ActionRows(fill_width=True)
        self.import_button = QPushButton("导入到试用区")
        self.current_button = QPushButton("预览当前版")
        self.staged_button = QPushButton("预览待试用版")
        self.activate_button = QPushButton("立即启用这版资料")
        self.rollback_button = QPushButton("回退上次可用版")
        self.retirement_button = QPushButton("重试清理退役版本")
        for button in (self.import_button, self.current_button, self.staged_button,
                       self.activate_button, self.rollback_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        layout.addWidget(self.retirement_button)
        self.choose_button = QPushButton("选为下次项目")
        self.choose_button.setAccessibleName("选为下次项目，返回设置保存")
        self.choose_button.clicked.connect(self._choose)
        choice = ActionRows(fill_width=True)
        choice.addWidget(self.choose_button)
        choice.addWidget(settings_note("返回设置保存后生效。"))
        layout.addLayout(choice)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.details = FittedTextView(self, collapse_empty=True)
        layout.addWidget(self.details)
        check_row = ActionRows(fill_width=True)
        self.question = QLineEdit()
        self.question.setMaxLength(4096)
        self.question.setPlaceholderText("输入问题，留空测试包内样例")
        self.check_button = QPushButton("测试资料命中")
        self.check_button.setToolTip("只检查本地固定稿和资料命中，不联网生成答案。")
        check_row.addWidget(self.question)
        check_row.addWidget(self.check_button)
        layout.addLayout(check_row)
        layout.addWidget(settings_note(self.check_button.toolTip()))
        self.results = FittedTextView(self, collapse_empty=True)
        layout.addWidget(self.results)
        self.source_button = QPushButton("打开当前资料位置")
        self.source_button.setEnabled(False)
        self.source_button.clicked.connect(self._open_source_directory)
        layout.addWidget(self.source_button)
        close = self.close_button = QPushButton("关闭")
        close.clicked.connect(self.reject)
        outer.addWidget(close)
        self.project.currentIndexChanged.connect(lambda: self._preview(False))
        self.import_button.clicked.connect(self._import)
        self.current_button.clicked.connect(lambda: self._preview(False))
        self.staged_button.clicked.connect(lambda: self._preview(True))
        self.activate_button.clicked.connect(self._activate)
        self.rollback_button.clicked.connect(self._rollback)
        self.retirement_button.clicked.connect(self._retry_retirement)
        self.check_button.clicked.connect(self._self_check)
        try:
            self._retirement_projects = self.service.pending_retirements()
        except (OSError, ValueError):
            self._retirement_directory_unconfirmed = True
        self._list_projects(current_project_id)
        # A walkthrough can move on immediately without opening a pack or starting a worker.
        if preview_current:
            self._preview(False)
        else:
            self.status.setText("请选择要预览的版本。" if self.project.count() else "尚无本地资料包，可以先浏览后续步骤。")
            self._set_buttons()
        if self._retirement_directory_unconfirmed:
            self.status.setText("退役版本清理状态未确认，请重新检查目录。")
        elif self._retirement_handles_unconfirmed and not self.project.currentText():
            self.status.setText("退役清理原有句柄的释放未确认。")

    def _open_pack_guide(self):
        from .project_pack_guide import open_project_pack_guide

        open_project_pack_guide(self, self._admit_popup, self.status.setText)

    def reject(self):
        if self._pending is not None:
            if not self._read_only:
                # A committed change must still refresh its parent. Keep a
                # failed write visible, even when a close was requested.
                self._close_after_write = True
                self.status.setText("正在完成资料操作，成功后自动关闭。")
                return
            self.request_stop()
        super().reject()

    def request_stop(self) -> None:
        self._stop_requested.set()

    def stop_status(self) -> str:
        if self._operation is not None and not self._operation.done():
            return "pending"
        return "unconfirmed" if any(self._cleanup_state()) else "closed"

    def can_reopen_after_retirement(self) -> bool:
        if self._operation is not None and not self._operation.done():
            return False
        projects, other_unconfirmed, directory_unconfirmed, handles_unconfirmed = self._cleanup_state()
        return bool(projects or directory_unconfirmed or handles_unconfirmed) and not other_unconfirmed

    @property
    def retirement_projects(self) -> tuple[str, ...]:
        return self._cleanup_state()[0]

    @property
    def retirement_handles_unconfirmed(self) -> bool:
        return self._cleanup_state()[3]

    def _cleanup_state(self):
        projects, other_unconfirmed = self._retirement_projects, self._other_cleanup_unconfirmed
        directory_unconfirmed = self._retirement_directory_unconfirmed
        handles_unconfirmed = self._retirement_handles_unconfirmed
        if self._operation is not None and self._operation.done() and not self._operation.cancelled():
            value, failure = self._operation.result()
            if isinstance(failure, MaterialVersionCleanupError):
                other_unconfirmed |= failure.other_cleanup_unconfirmed
                handles_unconfirmed |= failure.retirement_handles_unconfirmed
                observation = failure.retirement_observation
                if observation is not None:
                    if observation.pending is None:
                        directory_unconfirmed = True
                    elif not observation.pending:
                        projects = tuple(project for project in projects if project != observation.project_id)
                if failure.retirement_project is not None and failure.retirement_project not in projects:
                    projects = tuple(sorted((*projects, failure.retirement_project)))
            if isinstance(failure, (MaterialVersionCleanupError, MaterialVersionPublicationError)):
                publication = failure.publication
                if publication is not None:
                    directory_unconfirmed |= publication.published is None
                    if (publication.published and publication.remaining_retirements
                            and publication.project_id not in projects):
                        projects = tuple(sorted((*projects, publication.project_id)))
            elif (self._retrying_retirement or self._checking_retirement_directory) and failure is None and value is not None:
                # Directory receipts carry no evidence about an original process handle.
                projects = value
                if self._checking_retirement_directory:
                    directory_unconfirmed = False
        return projects, other_unconfirmed, directory_unconfirmed, handles_unconfirmed

    def _list_projects(self, selected):
        self.project.blockSignals(True)
        try:
            self.project.clear()
            self.project.addItems(self.service.projects())
            self.project.setCurrentText(selected)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
        finally:
            self.project.blockSignals(False)

    def _set_buttons(self):
        idle = (self._pending is None and not self._other_cleanup_unconfirmed
                and not self._stop_requested.is_set())
        can_change_version = idle and not (self._retirement_projects or self._retirement_directory_unconfirmed
                                           or self._retirement_handles_unconfirmed)
        preview = self.preview
        portable = self.service.paths.portable
        self.project.setEnabled(idle)
        self.keep.setEnabled(can_change_version and portable)
        self.import_button.setEnabled(can_change_version and portable)
        can_preview = idle and bool(self.project.currentText())
        self.current_button.setEnabled(can_preview)
        self.staged_button.setEnabled(can_preview and portable)
        self.activate_button.setEnabled(can_change_version and bool(preview and preview[0] and preview[1].can_activate))
        self.rollback_button.setEnabled(can_change_version and bool(preview and preview[1].can_rollback))
        self.retirement_button.setText("重新检查资料目录" if self._retirement_directory_unconfirmed
                                       else "重试清理退役版本")
        self.retirement_button.setVisible(bool(self._retirement_projects or self._retirement_directory_unconfirmed))
        self.retirement_button.setEnabled(idle and (self._retirement_directory_unconfirmed
                                                   or self.project.currentText() in self._retirement_projects))
        self.choose_button.setEnabled(idle and preview is not None and not preview[0])
        self.check_button.setEnabled(idle and preview is not None)

    def _run(self, operation, callback, *, read_only=False, retry_retirement=False, check_retirement_directory=False):
        if (self._pending is not None or self._other_cleanup_unconfirmed or self._stop_requested.is_set()
                or (self._retirement_directory_unconfirmed and not (read_only or check_retirement_directory))
                or ((self._retirement_projects or self._retirement_handles_unconfirmed)
                    and not (read_only or retry_retirement))):
            return
        stop = self._stop_requested
        completion: Future[tuple[object, Exception | None]] = Future()
        self._operation = completion
        self._pending = callback
        self._read_only = read_only
        self._retrying_retirement = retry_retirement
        self._checking_retirement_directory = check_retirement_directory
        self._set_buttons()
        self.status.setText("正在核对本地资料…")
        self.queue_content_fit()
        _LocalOperation(
            lambda: None if stop.is_set() else operation(), self._finished, completion=completion,
            retain_value=not read_only or check_retirement_directory).start()

    @Slot(object, str)
    def _receive(self, value, error):
        if self._operation is None or self._operation.cancelled():
            return
        _, failure = self._operation.result()
        (self._retirement_projects, self._other_cleanup_unconfirmed,
         self._retirement_directory_unconfirmed, self._retirement_handles_unconfirmed) = self._cleanup_state()
        self._operation = None
        self._retrying_retirement = self._checking_retirement_directory = False
        callback, self._pending = self._pending, None
        close = self._close_after_write
        if error:
            publication = (failure.publication if isinstance(
                failure, (MaterialVersionCleanupError, MaterialVersionPublicationError)) else None)
            if publication is not None or isinstance(failure, MaterialVersionPreviewError):
                self._clear_preview()
                # A first import can commit a project the list has never seen.
                # The receipt already proves its ID even if rereading is down.
                project_id = (
                    publication.project_id if publication.published else None
                ) if publication is not None else failure.project_id
                if project_id is not None:
                    self.project.blockSignals(True)
                    try:
                        if self.project.findText(project_id) < 0:
                            self.project.addItem(project_id)
                        self.project.setCurrentText(project_id)
                    finally:
                        self.project.blockSignals(False)
            elif isinstance(failure, MaterialVersionCleanupError) and failure.published:
                self._clear_preview()
            self.status.setText("退役版本清理状态未确认，请重新检查目录。\n" + error
                                if self._retirement_directory_unconfirmed and publication is None else error)
        elif callback is not None and not self._stop_requested.is_set():
            callback(value)
        self._set_buttons()
        self._close_after_write = False
        if close and not error and self._pending is None and self.stop_status() == "closed":
            super().reject()
        else:
            self.queue_content_fit()

    def _show_preview(self, staged, value, previous=None):
        self.preview = staged, value
        self.results.clear()
        status = "已核对待试用版本。" if staged else "已核对当前版本。"
        status += _review_notice(value)
        if value.rollback_error:
            status += f" {value.rollback_error}"
        if self._retirement_directory_unconfirmed:
            status += " 退役版本清理状态未确认，请重新检查目录。"
        if self._retirement_projects:
            target = value.project_id if value.project_id in self._retirement_projects else self._retirement_projects[0]
            status += f" 项目 {target} 的退役版本需要重试清理。"
        if self._retirement_handles_unconfirmed:
            status += " 退役清理原有句柄的释放未确认。"
        self.status.setText(status)
        text = _preview_text(value)
        if staged:
            text = _pack_delta(previous, value) + "\n\n" + text
        self.details.setPlainText(text)
        self.source_button.setEnabled(value.source_directory is not None)
        self.source_button.setToolTip(str(value.source_directory) if value.source_directory is not None else "")

    def _open_source_directory(self):
        if self.preview is not None and self.preview[1].source_directory is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.preview[1].source_directory)))

    def _clear_preview(self):
        self.preview = None
        self.details.clear()
        self.results.clear()
        self.source_button.setEnabled(False)
        self.source_button.setToolTip("")

    def _preview(self, staged):
        project_id = self.project.currentText()
        self._clear_preview()
        if not project_id:
            if not self.status.text():
                self.status.setText("请选择一个已准备好的资料目录。")
            self._set_buttons()
            self.fit_content_height()
            return
        terms = self.hotwords_for_project(project_id)
        def preview():
            value = self.service.preview(project_id, staged=staged, hotwords=terms)
            previous = _read_comparison(self.service, project_id, terms) if staged else None
            return value, previous

        self._run(preview, lambda item: self._show_preview(staged, *item), read_only=True)

    def _import(self):
        if not self.import_button.isEnabled():
            return
        choice = choose_sensitive_path(
            self, "选择单项目资料目录", QFileDialog.FileMode.Directory,
            admit_popup=self._admit_popup, stop_requested=self._stop_requested.is_set)
        if not choice or self._stop_requested.is_set():
            return
        path, keep = Path(choice), self.keep.currentData()
        terms = self.hotwords_for_project(path.name)

        def stage():
            value = self.service.stage(path, keep=keep, hotwords=terms, cancelled=self._stop_requested.is_set)
            return value, _read_comparison(self.service, value.project_id, terms)

        def imported(item):
            value, previous = item
            self._list_projects(value.project_id)
            self._show_preview(True, value, previous)

        self._run(stage, imported)

    def _selected(self, value):
        self._show_preview(False, value)
        self.status.setText("这版资料已生效。切换项目请返回设置保存。" + self.status.text())
        self.project_activated.emit(value.project_id)

    def _choose(self):
        if not self._stop_requested.is_set() and self.preview is not None and not self.preview[0]:
            self.project_activated.emit(self.preview[1].project_id)
            self.accept()

    def _activate(self):
        if self.preview is None or not self.preview[0]:
            return
        value, keep = self.preview[1], self.keep.currentData()
        terms = self.hotwords_for_project(value.project_id)
        self._run(lambda: self.service.activate(value.project_id, expected_epoch=value.epoch,
                                                expected_version=value.fingerprint,
                                                keep=keep, hotwords=terms,
                                                cancelled=self._stop_requested.is_set), self._selected)

    def _rollback(self):
        if self.preview is None or self.preview[1].rollback_observation is None:
            return
        value, keep = self.preview[1], self.keep.currentData()
        terms = self.hotwords_for_project(value.project_id)
        self._run(lambda: self.service.rollback(value.project_id, rollback_observation=value.rollback_observation,
                                                keep=keep, hotwords=terms,
                                                cancelled=self._stop_requested.is_set), self._selected)

    def _retry_retirement(self):
        project_id = self.project.currentText()
        if self._retirement_directory_unconfirmed:
            def directory_checked(_remaining):
                self.status.setText("已重新检查退役版本目录。")
                self._list_projects(project_id)
                self._preview(False)

            self._run(self.service.pending_retirements, directory_checked,
                      read_only=True, check_retirement_directory=True)
        elif project_id in self._retirement_projects:
            def retired(_remaining):
                if not self._close_after_write:
                    self._preview(False)

            self._run(lambda: self.service.retry_retirement(project_id, cancelled=self._stop_requested.is_set),
                      retired, retry_retirement=True)

    def _self_check(self):
        selected = self.preview
        if selected is None or self._pending is not None:
            return
        staged, preview = selected
        question = self.question.text()
        self.results.clear()

        def report(results):
            if self.preview is not selected:
                return
            self.status.setText("本地资料命中测试完成。")
            if not results:
                self.results.setPlainText("本包未声明样例，可输入一个问题运行检查。")
                return
            labels = {"passed": "命中预期", "mismatch": "与预期不同", "observed": "查看命中"}
            self.results.setPlainText("\n\n".join(
                f"{result.case_id} · {labels[result.status]}\n{result.question}\n"
                f"固定稿 {', '.join(result.fixed_ids) or '无'}\n资料 {', '.join(result.evidence_ids) or '无'}\n"
                f"参与检索的别名 {'、'.join(result.alias_anchors) or '无'}"
                for result in results))

        self._run(lambda: asyncio.run(self.service.self_check(
            preview.project_id, staged=staged, question=question, cancelled=self._stop_requested.is_set,
            expected_identity=(preview.epoch, preview.fingerprint))), report, read_only=True)


class AnswerSourcesDialog(WorkAreaDialog):
    preferred_size = (690, 470)
    _finished = Signal(object, str)
    _PAGE_CHARACTERS = 32 * 1024

    def __init__(self, paths, data, parent, *, begin_read, stop_requested: Event):
        super().__init__(parent)
        self._stop_requested = stop_requested
        self._read_revoked = revoked = Event()
        self.finished.connect(lambda _status: revoked.set())
        self.setWindowTitle("本题发送的本地资料")
        self._finished.connect(self._receive, Qt.ConnectionType.QueuedConnection)
        layout = QVBoxLayout(self)
        choices = QComboBox()
        choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        choices.setMinimumContentsLength(16)
        for kind, reference_id, label in data.get("local_references", ()):
            choices.addItem((label or reference_id) + " · " + reference_id, (kind, reference_id, label))
        layout.addWidget(choices)
        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        layout.addWidget(self._text, 1)
        self._contents = ""
        self._page = 0
        self._page_controls = QWidget()
        pages = QHBoxLayout(self._page_controls)
        self._page_previous = QPushButton("上一页")
        self._page_next = QPushButton("下一页")
        self._page_number = QLabel()
        pages.addWidget(self._page_previous)
        pages.addWidget(self._page_number)
        pages.addWidget(self._page_next)
        layout.addWidget(self._page_controls)
        self._page_controls.hide()
        self._page_previous.clicked.connect(lambda: self._show_page(self._page - 1))
        self._page_next.clicked.connect(lambda: self._show_page(self._page + 1))
        choices.currentIndexChanged.connect(self._clear_text)
        self._open = QPushButton("本地打开原文")

        def open_text():
            if revoked.is_set() or stop_requested.is_set():
                return
            kind, reference_id, _label = choices.currentData()
            completion = begin_read()
            if completion is None:
                self._status.setText("还有原文读取尚未确认结束。请稍后重试。")
                return
            self._open.setEnabled(False)
            choices.setEnabled(False)
            self._status.setText("正在核对原文…")

            def operation():
                # Closing the view or exiting can overtake the queued runnable.
                if not revoked.is_set() and not stop_requested.is_set():
                    return read_reference(paths, data["project_id"], data["pack_epoch"], kind, reference_id)

            # The close receipt need not retain the source text after the view goes away.
            _LocalOperation(operation, self._finished, completion=completion, retain_value=False).start()

        self._open.clicked.connect(open_text)
        layout.addWidget(self._open)
        self._choices = choices

    @Slot(object, str)
    def _receive(self, value, error):
        if self._read_revoked.is_set() or self._stop_requested.is_set():
            return
        self._status.setText(error or value[0])
        self._contents = "" if error else value[1]
        kind, _reference_id, label = self._choices.currentData()
        offset = self._contents.find(label) if label and kind != "fixed" else -1
        self._show_page(max(0, offset) // self._PAGE_CHARACTERS)
        if offset >= 0:
            self._text.find(label)
        self._choices.setEnabled(True)
        self._open.setEnabled(True)

    def _clear_text(self):
        self._contents = ""
        self._status.clear()
        self._show_page(0)

    def _show_page(self, page):
        count = max(1, (len(self._contents) + self._PAGE_CHARACTERS - 1) // self._PAGE_CHARACTERS)
        self._page = max(0, min(page, count - 1))
        start = self._page * self._PAGE_CHARACTERS
        self._text.setPlainText(self._contents[start:start + self._PAGE_CHARACTERS])
        self._page_controls.setVisible(count > 1)
        self._page_previous.setEnabled(self._page > 0)
        self._page_next.setEnabled(self._page < count - 1)
        self._page_number.setText(f"{self._page + 1} / {count}")
