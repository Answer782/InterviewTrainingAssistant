"""Build the settings preview from open controls, never by executing a save."""

from PySide6.QtGui import QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox

from ..answer_preferences import CUSTOM_CODE_LANGUAGE_PREFIX
from .settings_drafts import SCREENSHOT_PREFERENCE, change_timing

_LABELS = {
    "project": "项目", "microphone": "本人麦克风", "loopback": "面试官回环",
    "candidate_context_mode": "本人发言", "recovery_mode": "故障恢复", "phone_start_mode": "手机服务",
    "asr_enabled": "启用云语音识别", "cloud_asr_endpoint": "云 ASR 地址", "cloud_asr_project_languages": "项目识别语言",
    "answer_detail_level": "回答详略", "answer_tone": "表达方式", "answer_structure": "答题结构",
    "answer_material_strategy": "主要选材方法", "semantic_retrieval_model": "语义模型",
    "qwen_use_gpu": "Qwen 优先使用 GPU", "qwen_query_character_limit": "Qwen 选材读取题末字数",
    "qwen_keep_project_indexes": "长期保留资料索引",
    "qwen_recommendation_seconds": "Qwen 选材目标耗时", "qwen_wait_seconds": "等待 Qwen 上限",
    "gte_query_character_limit": "GTE 选材读取题末字数", "gte_recommendation_seconds": "GTE 选材目标耗时",
    "answer_language_preference": "回答语言", "answer_oral_duration": "普通题口述时长",
    "strict_unverified_personal_facts": "标记待核实的个人事实",
    "deepseek_external_enabled": "云端答题", "web_research_enabled": "公开资料研究",
    "deepseek_answer_thinking_mode": "普通题思考档位",
    "screenshot_follow_answer_options": "沿用所选截图模型的思考和速度",
    "screenshot_reasoning_effort": "截图题推理强度", "screenshot_service_tier": "截图题速度档位",
    "deepseek_context_history_turns": "普通题参考已完成题答",
    "deepseek_spoken_summary_enabled": "发言上下文", "auto_start_training": "启动时自动开场",
    "interviewer_final_delay_ms": "自动提交等待", "audio_recovery_buffer_seconds": "音频断续恢复缓冲时长",
    "guardian_max_reopens": "界面自动重开次数",
    "screen_capture_display_id": "截图来源", "capacity_profile": "截图和转写容量",
    "diagnostic_report_retention": "自动诊断报告",
    "reading_font_size": "答案字号", "reading_line_height": "答案行距", "reading_theme": "正文主题",
    "reading_layout": "阅读布局", "desktop_color_scheme": "界面配色", "desktop_ui_font_size": "界面字号",
    "desktop_chinese_font": "中文字体", "desktop_english_font": "英文字体",
    "close_window_exits": "主窗口 × 的操作", "save_session_transcript": "本机转写保存",
    "transcript_lines": "转写区优先保留", "transcript_hold_when_scrolled": "回看转写",
    "show_candidate_transcript": "桌面显示本人转写", "reading_wrap_code": "桌面长代码折行",
    "phone_reader_font_size": "手机 A 字号", "phone_reader_line_height": "手机 A 行距",
    "phone_reader_theme": "手机 A 主题", "phone_reader_show_transcripts": "手机 A 显示最近 12 条转写",
    "phone_reader_update_mode": "手机 A 新答案", "phone_reader_wrap_code": "手机 A 长代码折行",
    "cloud_usage_deepseek_request_limit": "答题用量提醒阈值",
    "cloud_usage_asr_seconds_limit": "语音时长提醒阈值",
}

_CAPTIONS = {
    "保存后": "保存后立即生效", "下一道新题": "下一道新题生效", "下次开场": "下次开场生效",
    SCREENSHOT_PREFERENCE: SCREENSHOT_PREFERENCE,
    "下次启动": "下次打开软件生效", "下一轮计时": "下一轮计时生效", "下次断续": "下次断续生效",
    "另行保存": "另行保存",
}
_CREDENTIALS = {
    "cloudAsrApiKey": "阿里云 ASR 密钥",
    "answerServiceKey": "答题服务密钥", "screenshotServiceKey": "截图题服务密钥",
}


def _value(control, value):
    if isinstance(control, QComboBox):
        index = control.findData(value)
        if index >= 0:
            return control.itemText(index)
    if isinstance(control, QDoubleSpinBox):
        return f"{value:.{control.decimals()}f} 秒"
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
    from itertools import zip_longest

    from ..answer.service_profile import active_answer_profiles
    from .answer_service_settings import _ServiceRoutes

    routes = dialog.findChild(_ServiceRoutes)
    if routes is None:
        return
    base = dialog.settings_baseline
    saved = active_answer_profiles(base)
    primary, image, backup, seconds, more = routes.draft_values()
    if seconds != base.answer_failover_seconds:
        yield "普通题首字超时", f"{base.answer_failover_seconds:.1f} 秒", f"{seconds:.1f} 秒"
    others = saved[1 + bool(base.backup_answer_provider_profile):]
    pairs = [
        ("首选", saved[0], primary),
        ("待命", base.backup_answer_provider_profile, backup),
        ("截图", base.screenshot_answer_provider_profile, image),
        *((f"其他模型 {i}", a, b) for i, (a, b) in enumerate(zip_longest(others, more, fillvalue={}), 1)),
    ]
    for title, old_profile, new_profile in pairs:
        for field, label in (
            ("endpoint", "接口基址"), ("model", "模型名称"),
            ("reasoning_effort", "思考档位"), ("reasoning_efforts", "支持的思考档位"),
            ("service_tier", "速度档位"), ("context_window_tokens", "模型上下文窗口"),
            ("material_max_characters", "本地资料字符上限"),
        ):
            old, new = (str(profile.get(field, "")).strip() for profile in (old_profile, new_profile))
            if old == new:
                continue
            if field == "endpoint":
                old, new = _address(old, new)
            elif field == "model":
                default = "跟随设置中的首选" if title == "截图" else "未启用"
                old, new = old or default, new or default
            else:
                names = {"none": "关闭思考", "priority": "Fast", "": "未设置"}
                old, new = names.get(old, old), names.get(new, new)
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


def _hotword_change(prefix, old, new):
    replaced = old and new and len(old) == len(new)
    return prefix + "项目热词", _hotwords(old), _hotwords(new) + ("（已替换）" if replaced else "")


def _other_project_asr_changes(dialog):
    saved = dialog.settings_baseline
    for project, draft in dialog.other_project_asr_drafts.items():
        title = dialog.project.itemText(dialog.project.findData(project)) or "未列出的项目"
        prefix = title + " · "
        words = saved.cloud_asr_project_vocabulary.get(project)
        if words != draft.vocabulary:
            yield _hotword_change(prefix, words, draft.vocabulary)
        if draft.entry:
            yield prefix + "项目热词输入框", "空", "有待添加的热词"
        language = saved.cloud_asr_project_languages.get(project, "zh_en")
        if language != draft.language:
            combo = dialog.asr_project_language
            yield prefix + _LABELS["cloud_asr_project_languages"], _value(combo, language), _value(combo, draft.language)


def settings_changes(dialog, active_draft):
    """Return grouped labels and safe comparison strings for this preview only."""
    groups = {when: [] for when in _CAPTIONS}
    fields = set()
    follow = dialog.screenshot_follow_answer_options.isChecked()
    prefix = dialog.project.currentText() + " · " if getattr(dialog, "other_project_asr_drafts", None) else ""
    for field, old, new, widgets in dialog.drafts.changed_values():
        fields.add(field)
        items = groups[change_timing(field, follow_screenshot=follow)]
        control = widgets[0] if widgets else None
        if field == "credential_draft":
            label = _CREDENTIALS.get(control.objectName(), "服务密钥")
            items.append((label, "未输入新密钥", "已输入新密钥"))
        elif field == "other_project_asr_drafts":
            items.extend(_other_project_asr_changes(dialog))
        elif field == "cloud_asr_project_vocabulary":
            if control is dialog.hotwords.entry:
                items.append((prefix + "项目热词输入框", "空", "有待添加的热词"))
            else:
                items.append(_hotword_change(prefix, old, new))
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
            label = _LABELS[field]
            items.append((prefix + label if field == "cloud_asr_project_languages" else label, old, new))
    if "window_shortcuts" in fields:
        groups[change_timing("window_shortcuts")].extend(_shortcut_changes(dialog))
    if fields & {"answer_project_overrides", "answer_project_code_languages", "other_project_answer_drafts"}:
        current = dialog.project.currentData()
        others = {p: draft for p, draft in dialog.other_project_answer_drafts.items() if p != current}
        groups[change_timing("other_project_answer_drafts")].extend(_project_changes(dialog, others))
        groups[change_timing("answer_project_overrides")].extend(_project_changes(dialog, {current: active_draft}))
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
