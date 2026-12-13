"""Build the settings preview from open controls, never by executing a save."""

from PySide6.QtGui import QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox

from ..answer_preferences import CUSTOM_CODE_LANGUAGE_PREFIX
from .settings_drafts import change_timing

_LABELS = {
    "project": "项目", "microphone": "本人麦克风", "loopback": "面试官回环",
    "candidate_context_mode": "本人发言", "recovery_mode": "故障恢复", "phone_start_mode": "手机服务",
    "cloud_asr_endpoint": "云 ASR 地址", "cloud_asr_project_languages": "项目识别语言",
    "answer_detail_level": "回答详略", "answer_tone": "表达方式", "answer_structure": "答题结构",
    "answer_material_strategy": "主要选材方法", "semantic_retrieval_model": "语义模型",
    "qwen_use_gpu": "Qwen 优先使用 GPU", "qwen_query_character_limit": "Qwen 选材字数上限",
    "qwen_keep_project_indexes": "长期保留资料索引",
    "qwen_recommendation_seconds": "Qwen 建议平均耗时", "qwen_wait_seconds": "等待 Qwen 上限",
    "gte_query_character_limit": "GTE 选材字数上限", "gte_recommendation_seconds": "GTE 建议平均耗时",
    "answer_language_preference": "回答语言", "answer_oral_duration": "普通题口述时长",
    "strict_unverified_personal_facts": "标记待核实的个人事实",
    "deepseek_external_enabled": "DeepSeek 答题", "web_research_enabled": "公开资料研究",
    "deepseek_answer_thinking_mode": "普通题思考档位",
    "screenshot_follow_answer_options": "截图题推理强度与普通题一致",
    "screenshot_reasoning_effort": "截图题推理强度", "screenshot_service_tier": "截图题速度档位",
    "deepseek_context_history_turns": "普通题参考已完成题答",
    "deepseek_spoken_summary_enabled": "发言上下文", "auto_start_training": "启动时自动开场",
    "interviewer_final_delay_ms": "自动提交等待", "guardian_max_reopens": "界面自动重开次数",
    "screen_capture_display_id": "截图来源", "capacity_profile": "截图和转写容量",
    "diagnostic_report_retention": "自动诊断报告",
    "reading_font_size": "答案字号", "reading_line_height": "答案行距", "reading_theme": "正文主题",
    "reading_layout": "阅读布局", "desktop_color_scheme": "界面配色", "desktop_ui_font_size": "界面字号",
    "desktop_chinese_font": "中文字体", "desktop_english_font": "英文字体",
    "close_window_exits": "关闭窗口时完全退出", "save_session_transcript": "保存本场面试转写",
    "transcript_lines": "原文最少显示", "transcript_hold_when_scrolled": "回看转写",
    "show_candidate_transcript": "显示本人转写", "reading_wrap_code": "桌面长代码折行",
    "phone_reader_font_size": "手机 A 字号", "phone_reader_line_height": "手机 A 行距",
    "phone_reader_theme": "手机 A 主题", "phone_reader_show_transcripts": "手机 A 最近确认转写",
    "phone_reader_update_mode": "手机 A 新答案", "phone_reader_wrap_code": "手机 A 长代码折行",
    "cloud_usage_deepseek_request_limit": "答题用量提醒阈值",
    "cloud_usage_asr_seconds_limit": "语音时长提醒阈值",
}

_CAPTIONS = {
    "保存后": "保存后立即生效", "下一道新题": "下一道新题生效", "下次开场": "下次开场生效",
    "下次启动": "下次打开软件生效", "下一轮计时": "下一轮计时生效", "另行保存": "另行保存",
}
_CREDENTIALS = {
    "deepseekApiKey": "DeepSeek 密钥", "cloudAsrApiKey": "阿里云 ASR 密钥",
    "answerServiceKey": "普通题服务密钥", "screenshotServiceKey": "截图题服务密钥",
}


def _value(control, value):
    if isinstance(control, QComboBox):
        index = control.findData(value)
        if index >= 0:
            return control.itemText(index)
    if isinstance(control, QDoubleSpinBox):
        return f"{value:.1f} 秒"
    if isinstance(control, QSpinBox):
        return f"{value}{control.suffix()}"
    if isinstance(value, bool):
        return "开启" if value else "关闭"
    return "由服务决定" if value in ("", None) else str(value)


def _source(field, combo, value):
    # The refresh can remove an unavailable window before preview. Never fall back to
    # the persistent source ID or repeat a window title from another application.
    index = combo.findData(value)
    label = combo.itemText(index)
    if field == "screen_capture_display_id":
        if (value or "").startswith("window:"):
            return "指定窗口" if index >= 0 else "指定窗口（已不可用）"
        return label or "指定显示器（已不可用）"
    return "指定设备（未识别）" if not label or label == f"当前：{value}" else label


def _address(before, after):
    # A pasted URL can contain workspace identifiers, credentials, or query tokens.
    return ("已填写" if before else "未填写", "已更换" if before and after else "已填写" if after else "已清空")


def _project_changes(dialog, drafts):
    baseline = dialog.settings_baseline
    for project, draft in drafts.items():
        title = _value(dialog.project, project)
        original = baseline.answer_project_overrides.get(project, {})
        for name, combo in dialog.project_answer_overrides.items():
            old, new = original.get(name, ""), draft.overrides.get(name, "")
            if old != new:
                label = _LABELS["answer_" + name]
                yield f"{title} · {label}", _value(combo, old) if old else "继承全局", (
                    _value(combo, new) if new else "继承全局")
        old = baseline.answer_project_code_languages.get(project, "auto")
        if old != draft.code_language:
            def code(value):
                if not value:
                    return "待选择"
                if value.startswith(CUSTOM_CODE_LANGUAGE_PREFIX):
                    return value.removeprefix(CUSTOM_CODE_LANGUAGE_PREFIX) or "待填写"
                return _value(dialog.answer_project_code_language, value)
            yield f"{title} · 优先代码语言", code(old), code(draft.code_language)


def _profile_changes(dialog):
    from .answer_service_settings import _ProfileEditor

    for editor in dialog.findChildren(_ProfileEditor):
        if editor.layout() is None:
            continue
        normal = editor.slot == "answer"
        title = "普通题" if normal else "截图题"
        saved = (dialog.settings_baseline.answer_provider_profile if normal
                 else dialog.settings_baseline.screenshot_answer_provider_profile)
        try:
            current = editor.profile()
        except ValueError:
            current = editor.draft_profile()
        if bool(saved) != bool(current):
            default, custom = ("内置服务", "其他 API") if normal else ("共用普通题", "独立 API")
            yield f"{title}服务", custom if saved else default, custom if current else default
        for field, label, combo in (
            ("endpoint", "接口基址", None), ("model", "模型名称", None),
            ("reasoning_effort", "常用思考档位", editor.effort),
            ("reasoning_efforts", "支持的思考档位", None),
            ("service_tier", "速度档位", editor.service_tier),
            ("context_window_tokens", "模型上下文窗口", None),
            ("material_max_characters", "本地资料字符上限", None),
        ):
            old, new = saved.get(field, ""), current.get(field, "").strip()
            if old == new:
                continue
            if field == "endpoint":
                old, new = _address(old, new)
            elif combo is not None:
                old, new = _value(combo, old), _value(combo, new)
            else:
                old, new = old or "未设置", new or "未设置"
            yield f"{title} · {label}", old, new


def _shortcut_changes(dialog):
    editor = dialog.window_shortcut_editor
    baseline = dialog.settings_baseline.window_shortcuts
    current = {name: editor.key_text(control) for name, control in editor.fields.items()}
    current["submit"] = current["submit"] or "Off"
    if current == baseline:
        current = getattr(dialog, "imported_preferences", {}).get("window_shortcuts", baseline)

    def key(value):
        return "仅输入框内 Enter" if value == "Off" else value.replace("Return", "Enter") or "关闭"

    for name, control in editor.fields.items():
        if current[name] != baseline[name]:
            yield f"快捷键 · {control.accessibleName()}", key(baseline[name]), key(current[name])


def _hotwords(value):
    if value is None:
        return "使用默认热词"
    return f"自定义 {len(value)} 个" if value else "停用"


def settings_changes(dialog, active_draft):
    """Return grouped labels and safe comparison strings for this preview only."""
    groups = {when: [] for when in _CAPTIONS}
    fields = set()
    for field, old, new, widgets in dialog.drafts.changed_values():
        fields.add(field)
        items = groups[change_timing(field)]
        control = widgets[0] if widgets else None
        if field == "credential_draft":
            label = _CREDENTIALS.get(control.objectName(), "服务密钥")
            items.append((label, "未输入新密钥", "已输入新密钥"))
        elif field == "cloud_asr_project_vocabulary":
            if control is dialog.hotwords.entry:
                items.append(("项目热词输入框", "空", "有待添加的热词"))
            else:
                replaced = old and new and len(old) == len(new)
                items.append(("项目热词", _hotwords(old), _hotwords(new) + ("（已替换）" if replaced else "")))
        elif field in _LABELS:
            if field == "cloud_asr_endpoint":
                old, new = _address(old, new)
            elif field in {"screen_capture_display_id", "microphone", "loopback"}:
                old, new = _source(field, control, old), _source(field, control, new)
                if old == new:
                    new += "（已更换）"
            else:
                if field == "screenshot_reasoning_effort":
                    saved = dialog.settings_baseline
                    if saved.answer_provider_profile or saved.screenshot_answer_provider_profile:
                        control = dialog.screenshot_custom_effort
                old, new = _value(control, old), _value(control, new)
            items.append((_LABELS[field], old, new))
    if "window_shortcuts" in fields:
        groups[change_timing("window_shortcuts")].extend(_shortcut_changes(dialog))
    if fields & {"answer_project_overrides", "answer_project_code_languages", "other_project_answer_drafts"}:
        drafts = {**dialog.other_project_answer_drafts, dialog.project.currentData(): active_draft}
        groups[change_timing("answer_project_overrides")].extend(_project_changes(dialog, drafts))
    if "provider_draft" in fields:
        groups["另行保存"].extend(_profile_changes(dialog))
    return [(_CAPTIONS[when], entries) for when, entries in groups.items() if entries]


def show_changes(text, changes):
    """Keep long options selectable and wrapping in the existing themed text view."""
    cursor = text.textCursor()
    plain, bold = QTextCharFormat(), QTextCharFormat()
    plain.setFontWeight(QFont.Weight.Normal)
    bold.setFontWeight(QFont.Weight.Bold)
    for caption, entries in changes:
        if not cursor.atStart():
            cursor.insertText("\n\n")
        cursor.insertText(caption + ("：" if len(entries) == 1 else "\n"), bold)
        for index, (label, before, after) in enumerate(entries):
            if index:
                cursor.insertText("\n")
            cursor.insertText(label + "\n", plain)
            cursor.insertText(before + " → ", plain)
            cursor.insertText(after, bold)
    text.moveCursor(QTextCursor.MoveOperation.Start)
