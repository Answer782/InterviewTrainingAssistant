"""Review saved preferences before undoing them, independent of live drafts."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextOption
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPlainTextEdit, QVBoxLayout

from ..answer_preferences import CUSTOM_CODE_LANGUAGE_PREFIX
from .dialog_geometry import WorkAreaDialog
from .settings_changes import _LABELS, _hotwords, _source, _value, show_changes


def _project_entries(dialog, field, before, after):
    def code(value):
        if value.startswith(CUSTOM_CODE_LANGUAGE_PREFIX):
            return "自定义语言"
        return _value(dialog.answer_project_code_language, value)

    for project in sorted(before.keys() | after.keys()):
        if before.get(project) == after.get(project):
            continue
        title = dialog.project.itemText(dialog.project.findData(project)) or "未列出的项目"
        if field == "answer_project_overrides":
            original, target = before.get(project, {}), after.get(project, {})
            for key, combo in dialog.project_answer_overrides.items():
                old, new = original.get(key), target.get(key)
                if old != new:
                    yield (f"{title} · {_LABELS['answer_' + key]}",
                           _value(combo, old) if old else "继承全局",
                           _value(combo, new) if new else "继承全局")
        elif field == "answer_project_code_languages":
            yield (f"{title} · 优先代码语言", code(before.get(project, "auto")), code(after.get(project, "auto")))
        elif field == "cloud_asr_project_languages":
            combo = dialog.asr_project_language
            yield (f"{title} · {_LABELS[field]}", _value(combo, before.get(project, "zh_en")),
                   _value(combo, after.get(project, "zh_en")))
        else:
            # Word lists can contain personal names and unpublished project terms.
            yield f"{title} · 项目热词", _hotwords(before.get(project)), _hotwords(after.get(project))


def undo_entries(dialog, current, restored, changes):
    """Format only the undoable fields, from the observed disk snapshot to the proposed write."""
    entries = []
    for name in changes:
        if name == "project_pack_epoch":
            continue  # Internal identity of the project shown by name below.
        before, after = getattr(current, name), getattr(restored, name)
        if name in {"answer_project_overrides", "answer_project_code_languages",
                    "cloud_asr_project_vocabulary", "cloud_asr_project_languages"}:
            entries.extend(_project_entries(dialog, name, before, after))
        elif name == "window_shortcuts":
            for action, editor in dialog.window_shortcut_editor.fields.items():
                if before[action] != after[action]:
                    def key(value):
                        return "仅输入框内 Enter" if value == "Off" else value.replace("Return", "Enter") or "关闭"
                    entries.append((f"快捷键 · {editor.accessibleName()}", key(before[action]), key(after[action])))
        elif name == "interviewer_final_delay_ms":
            entries.append((_LABELS[name], f"{before / 1000:.1f} 秒", f"{after / 1000:.1f} 秒"))
        else:
            field = {"active_project_id": "project", "microphone_device_id": "microphone",
                     "loopback_device_id": "loopback"}.get(name, name)
            control = dialog.reading_controls.get(field, getattr(dialog, field, None))
            if field in {"microphone", "loopback", "screen_capture_display_id"}:
                old, new = (_source(field, control, item) for item in (before, after))
            else:
                old, new = _value(control, before), _value(control, after)
            entries.append((_LABELS[field], old, new))
    return [(label, old, new if old != new else f"{new}（已更换）") for label, old, new in entries]


def undo_review(dialog, entries, apply):
    """The caller must obtain display protection before showing the nonblocking dialog."""
    preview = WorkAreaDialog(dialog)
    preview.setObjectName("settingsUndoPreview")
    preview.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    preview.setWindowTitle("撤销上次可恢复修改")
    preview.preferred_size = (580, min(510, 154 + 64 * len(entries)))
    layout = QVBoxLayout(preview)
    text = QPlainTextEdit(preview)
    text.setReadOnly(True)
    text.setAccessibleName("当前已保存值与将恢复的值")
    text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    text.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    show_changes(text, [("当前已保存值 → 将恢复的值", entries)])
    layout.addWidget(text)
    actions = QDialogButtonBox(preview)
    confirm = actions.addButton("确认撤销", QDialogButtonBox.ButtonRole.AcceptRole)
    confirm.setObjectName("confirmSettingsUndo")
    confirm.setAutoDefault(False)
    cancel = actions.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
    cancel.setDefault(True)
    actions.accepted.connect(preview.accept)
    actions.rejected.connect(preview.reject)
    layout.addWidget(actions)

    def finish(result):
        # Qt may defer deletion past a second action. A canceled review cannot
        # acquire permission again, even if a delayed accepted signal arrives.
        if not preview.objectName():
            return
        preview.setObjectName("")
        if result == QDialog.DialogCode.Accepted and dialog.isVisible():
            apply()

    preview.finished.connect(finish)
    dialog.finished.connect(preview.reject)
    return preview
