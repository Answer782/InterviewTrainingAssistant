"""Local inventory and explicit backup/restore in the settings window."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from typing import Literal

from PySide6.QtCore import Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from .. import DISPLAY_VERSION
from ..application.user_data_management import (
    PORTABLE_PREFERENCE_LABELS,
    UserDataCancelled,
    UserDataCleanupError,
    UserDataError,
    backup_destination,
    backup_projects,
    export_plain_preferences,
    inspect_user_data,
    preview_backup,
    preview_plain_preferences,
    preview_restore,
    restore_backup,
    write_backup,
)
from ..knowledge.material_import_cache import ImportCacheCloseError, ImportCacheError
from ..knowledge.material_versions import confirm_import_cleanup, preview_import_cleanup
from .capture_protection import choose_sensitive_path, read_sensitive_selection
from .dialog_geometry import (
    ActionRows,
    FittedTextView,
    WorkAreaDialog,
    WorkAreaInputDialog,
    scroll_dialog_body,
)
from .settings_controls import settings_note


def _size(value: int) -> str:
    return f"{value:,} 字节（{value / 1024**2:.2f} MiB）"


def _portable_controls(dialog):
    return {name: dialog.reading_controls.get(name, getattr(dialog, name, None)) for name in PORTABLE_PREFERENCE_LABELS}


def portable_preferences_draft(dialog, settings):
    """Read the same controls used by Settings so the preview counts unsaved edits."""
    values = dict(getattr(dialog, "imported_preferences", {}))
    for field, control in _portable_controls(dialog).items():
        if isinstance(control, QComboBox) and control.currentData() is not None:
            values[field] = control.currentData()
        elif isinstance(control, QCheckBox):
            values[field] = control.isChecked()
        elif isinstance(control, QSpinBox):
            values[field] = control.value()
    return replace(settings, **values)


def stage_portable_preferences(dialog, values):
    """Put previewed changes in the existing draft; Save owns the transaction."""
    controls = _portable_controls(dialog)
    values = {field: value for field, value in values.items() if field in controls}
    dialog.imported_preferences = getattr(dialog, "imported_preferences", {}) | values
    for field, value in values.items():
        control = controls.get(field)
        if isinstance(control, QComboBox) and (index := control.findData(value)) >= 0:
            control.setCurrentIndex(index)
        elif isinstance(control, QCheckBox):
            control.setChecked(value)
        elif isinstance(control, QSpinBox):
            control.setValue(value)


def imported_display_preferences(dialog, settings):
    """Project imported display fields through the editable controls at Save."""
    from ..config import LIVE_DISPLAY_SETTINGS

    fields = getattr(dialog, "imported_preferences", {}).keys() & set(LIVE_DISPLAY_SETTINGS)
    if not fields:
        return {}
    draft = portable_preferences_draft(dialog, settings)
    return {field: getattr(draft, field) for field in fields}


def add_data_locations(layout, parent, paths, *, build=None):
    """Show the running package version and its actual data locations."""
    build = build or {}
    digest = build.get("sha256", "")
    identity = f" · 构建 {digest[:12]}" if digest else ""
    form = "独立便携数据" if paths.portable else "本机数据"
    version = QLabel(f"程序 {DISPLAY_VERSION}{identity} · {form}", parent)
    version.setWordWrap(True)
    version.setToolTip(digest)
    layout.addWidget(version)
    row = QHBoxLayout()
    for label, path in (("资料目录", paths.projects), ("诊断目录", paths.logs)):
        button = QPushButton(label, parent)
        button.setToolTip(str(path))
        button.setAccessibleDescription(str(path))
        button.clicked.connect(lambda _checked=False, path=path: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))
        row.addWidget(button)
    row.addStretch(1)
    layout.addLayout(row)


def _preference_value(value):
    if type(value) is bool:
        return "开启" if value else "关闭"
    return str(value)


class DataManagementDialog(WorkAreaDialog):
    preferred_size = (680, 400)
    _finished = Signal()

    def __init__(self, paths, parent=None, *, admit_popup=None, current_preferences=None, apply_preferences=None):
        super().__init__(parent)
        self.paths = paths
        self._admit_popup = admit_popup
        self._current_preferences = current_preferences
        self._apply_preferences = apply_preferences
        self._callback = self._confirmation = None
        self._stop_requested = Event()
        self._operation: tuple[Thread, Future[tuple[object, str, bool]]] | None = None
        self._cleanup_confirmed = True
        self._close_after_write = self._writing = False
        self._finished.connect(self._receive, Qt.ConnectionType.QueuedConnection)
        self.setWindowTitle("数据占用与便携备份")
        outer = QVBoxLayout(self)
        layout = QVBoxLayout(scroll_dialog_body(outer, fit_dialog=self))
        layout.setContentsMargins(0, 0, 0, 0)
        action_grid = ActionRows()
        layout.addLayout(action_grid)
        actions = (("查看本地占用", self._inventory), ("核对备份清单", self._preview_backup),
                   ("选择 ZIP 并预览恢复", self._preview_restore), ("预览可清理项", self._preview_cleanup))
        self._actions = []
        for title, handler in actions:
            button = QPushButton(title, self)
            button.clicked.connect(handler)
            action_grid.addWidget(button)
            self._actions.append(button)
        self._preference_actions = []
        if current_preferences is not None and apply_preferences is not None:
            actions = (("导出普通偏好", self._export_preferences),
                       ("导入并预览普通偏好", self._preview_preferences))
            for title, handler in actions:
                button = QPushButton(title, self)
                button.clicked.connect(handler)
                action_grid.addWidget(button)
                self._preference_actions.append(button)
        self.preferences = QCheckBox("备份普通偏好")
        self.preferences.toggled.connect(self._invalidate)
        layout.addWidget(self.preferences)
        layout.addWidget(settings_note("备份排除密钥、令牌、日志和本场内容。", self))
        self.projects_label = QLabel("正在读取可备份项目…")
        layout.addWidget(self.projects_label)
        self.projects = QListWidget()
        self.projects.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.projects.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.projects.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.projects.itemChanged.connect(self._invalidate)
        layout.addWidget(self.projects)
        self.projects.hide()
        self.details = FittedTextView(self, collapse_empty=True)
        layout.addWidget(self.details)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        bottom = ActionRows(align_right=True)
        outer.addLayout(bottom)
        self.open_backup_directory = QPushButton("打开备份目录")
        self.open_backup_directory.setVisible(False)
        self.open_backup_directory.clicked.connect(self._open_backup_directory)
        self._backup_directory = None
        self.confirm = QPushButton("确认")
        self.confirm.clicked.connect(self._commit)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.reject)
        bottom.addWidget(self.open_backup_directory)
        bottom.addWidget(self.confirm)
        bottom.addWidget(self.close_button)
        self._run(lambda: backup_projects(paths, cancelled=self._stop_requested.is_set),
                  self._show_projects, "正在读取可选项目…")

    def request_stop(self) -> None:
        """Fence new operations and request cancellation of the original worker."""
        self._stop_requested.set()

    def stop_status(self) -> Literal["pending", "closed", "unconfirmed"]:
        """Read worker and staging closure without waiting on the Qt thread."""
        if self._operation is not None:
            thread, completion = self._operation
            if thread.is_alive():
                return "pending"
            if not completion.done() or not completion.result()[2]:
                return "unconfirmed"
        return "closed" if self._cleanup_confirmed else "unconfirmed"

    def _invalidate(self):
        self._confirmation = None
        self.confirm.setEnabled(False)
        self.confirm.setText("确认")
        self._backup_directory = None
        self.open_backup_directory.hide()

    def _update_buttons(self):
        idle = self._operation is None and self._cleanup_confirmed and not self._stop_requested.is_set()
        for widget in (*self._actions, *self._preference_actions, self.preferences, self.projects):
            widget.setEnabled(idle)
        self.confirm.setEnabled(idle and self._confirmation is not None)

    def reject(self):
        if self._operation is not None:
            # A confirmed write owns its outcome. Never interrupt publication
            # or hide an error just because the user pressed Escape.
            if self._writing:
                self._close_after_write = True
                self.status.setText("正在完成文件操作，成功后自动关闭。")
                return
            # Read-only previews may retire immediately. The desktop still
            # checks the original thread and staging receipt via stop_status.
            self.request_stop()
        super().reject()

    def _run(self, operation, callback, description, *, writing=False):
        if self._operation is not None or not self._cleanup_confirmed or self._stop_requested.is_set():
            return
        completion: Future[tuple[object, str, bool]] = Future()

        def run():
            try:
                # The worker may reach its first file operation after the Qt stop request.
                if self._stop_requested.is_set():
                    raise UserDataCancelled("已取消本地文件操作。")
                completion.set_result((operation(), "", True))
            except (UserDataCleanupError, ImportCacheCloseError) as exc:
                completion.set_result((None, str(exc) or "文件清理未确认。", False))
            except (UserDataCancelled, UserDataError, ImportCacheError) as exc:
                completion.set_result((None, str(exc) or "文件操作未完成。", True))
            except Exception:
                completion.set_result((None, "无法访问相应的本地文件，请检查路径、文件格式和权限。", True))
            finally:
                try:
                    self._finished.emit()
                except RuntimeError:
                    # The owning desktop still reads the original completion.
                    pass

        thread = Thread(target=run, name="user-data-operation", daemon=False)
        self._operation = (thread, completion)
        self._callback, self._writing = callback, writing
        self._update_buttons()
        self.status.setText(description)
        self.queue_content_fit()
        try:
            thread.start()
        except RuntimeError:
            self._operation = self._callback = None
            self._update_buttons()
            self.status.setText("无法启动本地文件操作，请重试。")

    @Slot()
    def _receive(self):
        if self._operation is None:
            return
        thread, completion = self._operation
        if thread.is_alive():
            QTimer.singleShot(10, self, self._receive)
            return
        if completion.done():
            value, error, self._cleanup_confirmed = completion.result()
        else:
            value, error, self._cleanup_confirmed = None, "本地文件操作未确认结束。", False
        callback, writing = self._callback, self._writing
        close, self._close_after_write = self._close_after_write, False
        self._operation = self._callback = None
        if error:
            self.status.setText(error)
        elif not self._stop_requested.is_set() or writing:
            callback(value)
        self._update_buttons()
        if close and not error and self._cleanup_confirmed:
            super().reject()
        else:
            self.queue_content_fit()

    def _show_projects(self, values):
        for project in values:
            item = QListWidgetItem(project, self.projects)
            item.setToolTip(project)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
        self.projects_label.setText("选择要备份的当前项目资料包" if values else "暂无可备份的项目资料包。")
        if values:
            self.projects.ensurePolished()
            rows_height = sum(self.projects.sizeHintForRow(row) for row in range(self.projects.count()))
            self.projects.setFixedHeight(rows_height + 2 * self.projects.frameWidth())
            self.projects.show()
        self.status.clear()

    def _inventory(self):
        self._invalidate()
        self._run(lambda: inspect_user_data(self.paths, cancelled=self._stop_requested.is_set),
                  self._show_inventory, "正在统计本地目录…")

    def _show_inventory(self, rows):
        lines = []
        for row in rows:
            omission = f" · {row.omitted} 处未纳入" if row.omitted else ""
            lines.append(f"{row.label} · {row.files} 个文件 · {_size(row.size)}{omission}\n{row.path}")
        self.details.setPlainText("\n\n".join(lines))
        self.status.setText("按文件长度统计。链接及无法访问的目录已跳过。")

    def _preview_cleanup(self):
        self._invalidate()
        self._run(lambda: preview_import_cleanup(self.paths), self._show_cleanup, "正在核对导入缓存…")

    def _show_cleanup(self, plans):
        if not plans:
            self.details.clear()
            self.status.setText("本次检查没有找到可清理的应用导入缓存。")
            return
        labels = [f"{plan.path.parent.name} / {plan.path.name} · {_size(plan.size)}" for plan in plans]
        dialog = WorkAreaInputDialog(self)
        dialog.setWindowTitle("预览可清理项")
        dialog.setLabelText("选择一个已停用的资料导入缓存")
        dialog.setComboBoxItems(labels)
        selected = read_sensitive_selection(
            dialog, dialog.textValue, admit_popup=self._admit_popup,
            stop_requested=self._stop_requested.is_set)
        if self._stop_requested.is_set():
            return
        if selected is None:
            self.status.setText("已取消选择。")
            return
        plan = plans[labels.index(selected)]
        self.details.setPlainText(f"资料导入缓存\n{plan.path}\n\n{plan.files} 个文件 · {_size(plan.size)}")
        self.status.setText("核对路径和大小后，确认删除这一项。")
        self._confirmation = lambda: self._clean(plan)
        self.confirm.setText("清理所选缓存")

    def _clean(self, plan):
        self._invalidate()
        self._run(lambda: confirm_import_cleanup(self.paths, plan),
                  lambda _: self.status.setText(f"已清理所选缓存，共 {_size(plan.size)}。"),
                  "正在重新核对和清理所选缓存…", writing=True)

    def _preview_backup(self):
        self._invalidate()
        checked = tuple(item.text() for index in range(self.projects.count())
                        if (item := self.projects.item(index)).checkState() == Qt.CheckState.Checked)
        preferences = self.preferences.isChecked()
        self._run(lambda: preview_backup(self.paths, projects=checked, preferences=preferences,
                                         cancelled=self._stop_requested.is_set),
                  self._show_backup, "正在核对所选备份内容…")

    def _show_backup(self, plan):
        self._show_files([(item.name, item.size) for item in plan.files], plan.size, self._backup_heading(plan))
        self.status.setText("核对清单后选择目标，查看该磁盘的剩余空间和旧备份。")
        self._confirmation = lambda: self._save(plan)
        self.confirm.setText("选择备份位置")

    @staticmethod
    def _backup_heading(plan):
        categories = []
        if any(item.name.startswith("projects/") for item in plan.files):
            categories.append("项目资料包")
        if any(item.name == "preferences.json" for item in plan.files):
            categories.append("普通偏好")
        return f"包含 {'、'.join(categories)}\n压缩前内容估算 {_size(plan.size)}"

    def _save(self, plan):
        if self._stop_requested.is_set():
            return
        path = choose_sensitive_path(
            self, "保存便携备份", QFileDialog.FileMode.AnyFile,
            admit_popup=self._admit_popup, stop_requested=self._stop_requested.is_set,
            name_filter="ZIP 文件 (*.zip)", save_name="interview-assistant-backup.zip")
        if path and not self._stop_requested.is_set():
            self._invalidate()
            archive = Path(path)
            self._run(lambda: backup_destination(archive.parent, cancelled=self._stop_requested.is_set),
                      lambda destination: self._show_backup_destination(plan, archive, destination),
                      "正在检查备份位置和目录内旧备份…")

    def _show_backup_destination(self, plan, archive, destination):
        previous = "\n".join(f"{name} · {_size(size)}" for name, size in destination.prior_archives) or "未找到"
        heading = (f"{self._backup_heading(plan)}\n目标 {archive}\n磁盘可用 {_size(destination.free_bytes)}"
                   f"\n\n同一目录中可识别的旧备份\n{previous}")
        if destination.partial:
            heading += "\n该目录 ZIP 较多，本次最多检查 100 份。"
        self._show_files([(item.name, item.size) for item in plan.files], plan.size, heading)
        self._backup_directory = archive.parent
        self.open_backup_directory.show()
        self.status.setText("确认后创建新 ZIP。压缩后大小以实际文件为准。")
        self._confirmation = lambda: self._write_backup(plan, archive)
        self.confirm.setText("创建 ZIP")

    def _open_backup_directory(self):
        if self._backup_directory is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._backup_directory)))

    def _write_backup(self, plan, archive):
        self._invalidate()
        self._run(lambda: write_backup(plan, archive, cancelled=self._stop_requested.is_set),
                  lambda _: self.status.setText(f"已保存 {archive}"), "正在写入便携备份…", writing=True)

    def _export_preferences(self):
        path = choose_sensitive_path(
            self, "导出普通偏好", QFileDialog.FileMode.AnyFile,
            admit_popup=self._admit_popup, stop_requested=self._stop_requested.is_set,
            name_filter="JSON 文件 (*.json)", save_name="interview-assistant-preferences.json")
        if path and not self._stop_requested.is_set():
            self._invalidate()
            settings = self._current_preferences()
            self._run(lambda: export_plain_preferences(Path(path), settings, cancelled=self._stop_requested.is_set),
                      lambda _: self.status.setText(f"已导出普通偏好到 {path}"), "正在导出普通偏好…",
                      writing=True)

    def _preview_preferences(self):
        path = choose_sensitive_path(
            self, "导入普通偏好", QFileDialog.FileMode.ExistingFile,
            admit_popup=self._admit_popup, stop_requested=self._stop_requested.is_set,
            name_filter="JSON 文件 (*.json)")
        if path and not self._stop_requested.is_set():
            self._invalidate()
            settings = self._current_preferences()
            self._run(lambda: preview_plain_preferences(Path(path), settings),
                      lambda preview: self._show_preference_preview(settings, preview), "正在核对偏好差异…")

    def _show_preference_preview(self, settings, preview):
        labels = PORTABLE_PREFERENCE_LABELS
        lines = [f"{labels[field]} · {_preference_value(before)} → {_preference_value(after)}"
                 for field, before, after in preview.changes]
        lines.extend(f"跳过 {labels[field]}，当前版本不支持该值。" for field in preview.skipped_invalid)
        if preview.skipped_unknown:
            lines.append(f"跳过 {preview.skipped_unknown} 项非便携或未知字段。")
        self.details.setPlainText("\n".join(lines) or "这些偏好与当前设置相同。")
        self.status.setText("确认后填入设置草稿，再点「保存」。" if preview.changes else "没有可导入的修改。")
        if preview.changes:
            self._confirmation = lambda: self._stage_preferences(settings, preview)
            self.confirm.setText("填入设置草稿")

    def _stage_preferences(self, settings, preview):
        if self._apply_preferences(settings, {field: after for field, _, after in preview.changes}):
            self._invalidate()
            self.accept()
        else:
            self._invalidate()
            self.status.setText("当前设置已变化，请重新预览。")

    def _preview_restore(self):
        if self._stop_requested.is_set():
            return
        self._invalidate()
        archive = choose_sensitive_path(
            self, "打开便携备份", QFileDialog.FileMode.ExistingFile,
            admit_popup=self._admit_popup, stop_requested=self._stop_requested.is_set,
            name_filter="ZIP 文件 (*.zip)")
        if not archive or self._stop_requested.is_set():
            return
        parent = choose_sensitive_path(
            self, "选择新恢复目录的上一级", QFileDialog.FileMode.Directory,
            admit_popup=self._admit_popup, stop_requested=self._stop_requested.is_set)
        if not parent or self._stop_requested.is_set():
            return
        dialog = WorkAreaInputDialog(self)
        dialog.setWindowTitle("新恢复目录")
        dialog.setLabelText("目录名")
        dialog.setTextValue("restored-user-data")
        name = read_sensitive_selection(
            dialog, dialog.textValue, admit_popup=self._admit_popup,
            stop_requested=self._stop_requested.is_set)
        if name is None or self._stop_requested.is_set():
            return
        if not name.strip() or name in {".", ".."} or any(char in '/\\:*?"<>|' for char in name):
            self.status.setText("请输入有效的单级目录名。")
            return
        destination = Path(parent) / name
        self._run(lambda: preview_restore(Path(archive), destination, cancelled=self._stop_requested.is_set),
                  self._show_restore, "正在检查目录冲突…")

    def _show_files(self, files, total, heading=""):
        entries = [f"{name} · {size:,} 字节" for name, size in files[:200]]
        if len(files) > len(entries):
            entries.append(f"其余 {len(files) - len(entries)} 项记录在 ZIP 清单中。")
        self.details.setPlainText("\n".join([heading, f"{len(files)} 项 · {_size(total)}", "", *entries]).lstrip())

    def _show_restore(self, plan):
        self._show_files([(name, size) for name, size, _ in plan.files], plan.size, f"目标目录\n{plan.destination}")
        if plan.conflicts:
            self.details.setPlainText(self.details.toPlainText() + "\n\n已有目录或文件\n" + "\n".join(map(str, plan.conflicts)))
            self.status.setText("请选择一个新目录。")
            return
        self.status.setText("确认后写入新目录。项目资料可从新目录使用现有导入入口试用。")
        self._confirmation = lambda: self._restore(plan)
        self.confirm.setText("恢复到此新目录")

    def _restore(self, plan):
        self._invalidate()
        self._run(lambda: restore_backup(plan, cancelled=self._stop_requested.is_set),
                  lambda _: self.status.setText(f"已恢复到 {plan.destination}"), "正在校验和恢复文件…",
                  writing=True)

    def _commit(self):
        if self._confirmation is not None and not self._stop_requested.is_set():
            self._confirmation()
