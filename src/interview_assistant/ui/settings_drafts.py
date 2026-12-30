"""Show unsaved widget values and confirm intentional loss across save scopes."""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QStyleOptionViewItem,
)

from ..config import LIVE_ANSWER_SETTINGS, LIVE_DISPLAY_SETTINGS
from .dialog_geometry import visible_transient
from .theme import DESKTOP_COLORS, DESKTOP_PALETTES, refresh_widget_property


SCREENSHOT_PREFERENCE = "仅保存截图偏好（取消沿用后使用）"


def change_timing(field, *, follow_screenshot=False):
    """Use the same save scope in the footer and in the detailed preview."""
    if follow_screenshot and field in {"screenshot_reasoning_effort", "screenshot_service_tier"}:
        return SCREENSHOT_PREFERENCE
    if field == "interviewer_final_delay_ms":
        return "下一轮计时"
    if field == "audio_recovery_buffer_seconds":
        return "下次断续"
    if field in LIVE_DISPLAY_SETTINGS:
        return "保存后"
    if field in LIVE_ANSWER_SETTINGS:
        return "下一道新题"
    if field in {"auto_start_training", "guardian_max_reopens"}:
        return "下次启动"
    if field in {None, "credential_draft", "provider_draft"}:
        return "另行保存"
    return "下次开场"


def answer_service_saved_message(before, changes):
    """Describe the committed fields even if the editor has since changed."""
    follow = changes.get("screenshot_follow_answer_options", before.screenshot_follow_answer_options)
    timings = {change_timing(name, follow_screenshot=follow) for name, value in changes.items()
               if getattr(before, name) != value}
    if SCREENSHOT_PREFERENCE not in timings:
        return "答题服务配置已保存，下次开场生效。"
    if len(timings) == 1:
        return "截图偏好已保存，取消沿用后使用。"
    return "答题服务配置已保存。截图偏好在取消沿用后使用，其余变更下次开场生效。"


class SettingsDrafts:
    def __init__(self, dialog, admit_popup):
        self._dialog = dialog
        self._navigation = dialog.navigation
        self._admit_popup = admit_popup
        self._labels = tuple(self._navigation.item(index).text() for index in range(self._navigation.count()))
        self._tracked = [[] for _ in self._labels]
        self._last_summary = ""
        self._changed_fields = set()
        self._refresh_later = QTimer(dialog)
        self._refresh_later.setSingleShot(True)
        self._refresh_later.timeout.connect(self.refresh)
        self._navigation.currentRowChanged.connect(self._refresh_category_picker)
        self._navigation.ensurePolished()
        option = QStyleOptionViewItem()
        self._navigation.initViewItemOption(option)
        bold = QFont(option.font)
        bold.setBold(True)
        draft_metrics = QFontMetrics(bold)
        model, delegate = self._navigation.model(), self._navigation.itemDelegate()
        captions = max(delegate.sizeHint(option, model.index(row, 0)).width()
                       + draft_metrics.horizontalAdvance(f"{label} *") - option.fontMetrics.horizontalAdvance(label)
                       for row, label in enumerate(self._labels))
        chrome = 2 * self._navigation.frameWidth() + self._navigation.verticalScrollBar().sizeHint().width()
        self._navigation.setFixedWidth(max(160, captions + chrome))

    def watch(self, row, read, *signals, saved=None, field=None, widgets=(), rollback=None) -> None:
        if saved is None:
            initial = read()

            def saved():
                return initial
        entry = (field, read, saved, widgets)
        self._tracked[row].append(entry)
        if rollback is not None:
            rollback.callback(self._tracked[row].remove, entry)
        for signal in signals:
            connection = signal.connect(self._queue_refresh)
            if rollback is not None:
                rollback.callback(QObject.disconnect, connection)

    def watch_widgets(self, row, *controls) -> None:
        for field, widget in controls:
            if isinstance(widget, QComboBox):
                self.watch(row, widget.currentData, widget.currentIndexChanged, field=field, widgets=(widget,))
            elif isinstance(widget, QCheckBox):
                self.watch(row, widget.isChecked, widget.toggled, field=field, widgets=(widget,))
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                self.watch(row, widget.value, widget.valueChanged, field=field, widgets=(widget,))
            elif isinstance(widget, QLineEdit):
                self.watch(row, lambda widget=widget: widget.text().strip(), widget.textChanged,
                           field=field, widgets=(widget,))

    def _queue_refresh(self, *_args) -> None:
        self._refresh_later.start(0)

    def _refresh_category_picker(self) -> None:
        item = self._navigation.currentItem()
        unsaved = bool(item and item.font().bold())
        refresh_widget_property(self._dialog.category_picker, "unsaved", unsaved)
        refresh_widget_property(self._navigation, "selectedDraft", unsaved)

    def dirty_rows(self, rows=None, *, ignore=()) -> tuple[int, ...]:
        return tuple(row for row in (range(len(self._tracked)) if rows is None else rows)
                     if any(field not in ignore and read() != saved()
                            for field, read, saved, _widgets in self._tracked[row]))

    def changed_values(self):
        """Read the same baselines as the draft marks without running save or validation."""
        for row in self._tracked:
            for field, read, saved, widgets in row:
                before, after = saved(), read()
                if before != after:
                    yield field, before, after, widgets

    def refresh(self) -> None:
        scheme = self._dialog.reading_controls["desktop_color_scheme"].currentData()
        danger = DESKTOP_PALETTES.get(scheme, DESKTOP_COLORS)["danger"]
        caption_danger = QBrush(QColor(danger))
        labels = {}
        for label in self._dialog.findChildren(QLabel):
            if (buddy := label.buddy()) is not None:
                labels.setdefault(buddy, []).append(label)
        dirty_controls = {}
        dirty_fields = set()
        for row, label in enumerate(self._labels):
            row_dirty = False
            for _field, read, saved, widgets in self._tracked[row]:
                changed = read() != saved()
                row_dirty |= changed
                if changed:
                    dirty_fields.add((_field, None if _field else id(read)))
                for widget in widgets:
                    for target in (widget, *labels.get(widget, ())):
                        dirty_controls[target] = dirty_controls.get(target, False) or changed
            item = self._navigation.item(row)
            item.setText(f"{label} *" if row_dirty else label)
            item.setToolTip(f"{label}有未保存的修改。" if row_dirty else label)
            item.setForeground(caption_danger if row_dirty else QBrush())
            font = item.font()
            font.setBold(row_dirty)
            item.setFont(font)
        for widget, changed in dirty_controls.items():
            if bool(widget.property("unsaved")) != changed:
                refresh_widget_property(widget, "unsaved", changed)
        self._refresh_category_picker()
        # Both the local probe and the overview's quick cloud test use saved inputs.
        if hasattr(self._dialog, "probe_draft_notice"):
            fields = {"project", "microphone", "loopback", "candidate_context_mode", "asr_enabled", "cloud_asr_endpoint",
                      "cloud_asr_project_languages", "cloud_asr_project_vocabulary", "other_project_asr_drafts"}
            warn = any(name in fields for name, _ in dirty_fields)
            for notice in (self._dialog.probe_draft_notice, self._dialog.preflight_overview.audio_draft_notice):
                if notice.isHidden() == warn:
                    notice.setVisible(warn)
                    self._dialog.schedule_page_reflow()
        self._show_change_summary(dirty_fields)

    def show_empty_preview(self):
        """Let the next edit replace this status just as it replaces the draft count."""
        self._changed_fields = set()
        self._last_summary = "没有待保存的变更。"
        self._dialog.message.setText(self._last_summary)

    def _show_change_summary(self, dirty_fields):
        dialog = self._dialog
        # Keep validation, write failures and repair notices visible.
        if dialog.write_active or self._changed_fields == dirty_fields or dialog.message.toolTip() != self._last_summary:
            return
        self._changed_fields = dirty_fields
        groups = {}
        follow = dialog.screenshot_follow_answer_options.isChecked()
        for field, _ in dirty_fields:
            when = change_timing(field, follow_screenshot=follow)
            groups[when] = groups.get(when, 0) + 1
        parts = [f"{count} 项{when}" + ("" if when in {"另行保存", SCREENSHOT_PREFERENCE} else "生效")
                 for when, count in sorted(groups.items())]
        self._last_summary = (f"已修改 {len(dirty_fields)} 项，" + "，".join(parts)) if parts else ""
        dialog.message.setText(self._last_summary)

    def confirm_discard(self, proceed, *, rows=None, ignore=(), saving=False) -> bool:
        """Return whether an unsaved draft diverted the requested action to a prompt."""
        dirty = self.dirty_rows(rows, ignore=ignore)
        if not dirty:
            return False
        dialog = self._dialog
        existing = visible_transient(dialog, QMessageBox, "settingsDiscardDrafts")
        if existing is not None:
            existing.raise_()
            return True
        names = "、".join(self._labels[row] for row in dirty)
        title = "放弃其他栏目修改" if saving else "关闭设置"
        message = f"{names}有未保存的修改。"
        if saving:
            message += "\n继续将只保存当前操作涵盖的设置。"
        prompt = QMessageBox(QMessageBox.Icon.Question, title, message,
                             QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, dialog)
        prompt.setObjectName("settingsDiscardDrafts")
        prompt.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        prompt.setDefaultButton(QMessageBox.StandardButton.Cancel)
        prompt.button(QMessageBox.StandardButton.Yes).setText("放弃草稿并保存" if saving else "放弃变更")
        prompt.button(QMessageBox.StandardButton.Cancel).setText("继续修改")

        def finished(result):
            if result == QMessageBox.StandardButton.Yes and prompt.objectName() == "settingsDiscardDrafts" and dialog.isVisible():
                proceed()

        prompt.finished.connect(finished)
        if self._admit_popup(prompt):
            prompt.open()
        else:
            prompt.deleteLater()
        return True
