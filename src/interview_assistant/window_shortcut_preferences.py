"""Validate ordinary desktop shortcut preferences without importing Qt."""

import re

DEFAULT_WINDOW_SHORTCUTS = {"transfer": "", "submit": "Return", "latest": "F9"}
WINDOW_SHORTCUT_HINT = "快捷键仅在主窗口内生效。支持回车、F1–F12、Ctrl+回车、Ctrl+Shift 加字母或数字。提交手动问题留空时，仍可在输入框按 Enter 发送。其他快捷键留空即关闭。"
_KEY_PATTERN = re.compile(r"F(?:[1-9]|1[0-2])|Ctrl\+(?:Enter|Return)|Ctrl\+Shift\+[A-Z0-9]")
_EDITING_KEYS = {"Ctrl+Shift+A", "Ctrl+Shift+C", "Ctrl+Shift+V", "Ctrl+Shift+Z"}


def normalize_window_shortcuts(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or value.keys() - DEFAULT_WINDOW_SHORTCUTS.keys():
        raise ValueError("窗口快捷键设置无效。")
    keys = DEFAULT_WINDOW_SHORTCUTS | value
    # Existing files saved an empty value while ordinary Return was always active.
    if keys["submit"] in ("", "Enter"):
        keys["submit"] = "Return"
    for name, key in keys.items():
        if name == "submit" and key in ("Return", "Off"):
            continue
        if not isinstance(key, str) or (key and (_KEY_PATTERN.fullmatch(key) is None or key in _EDITING_KEYS)):
            raise ValueError(WINDOW_SHORTCUT_HINT)
    enabled = [key for key in keys.values() if key]
    if len(enabled) != len(set(enabled)):
        raise ValueError("两项操作使用了相同的快捷键，请为它们选择不同的键位。")
    return keys
