"""Desktop colour choices, retired identifiers and font options."""

REFERENCE_DESKTOP_PALETTES = {
    "ice_blue": ("浅青色", "#E3F5F5", "#096575"),
    "sage": ("浅绿色", "#EBF3E6", "#39603F"),
    "rose": ("浅粉色", "#FCF0F1", "#884359"),
    "night_aurora": ("深青色", "#0F3033", "#76DCCB"),
    "polar_night": ("深蓝色", "#10223E", "#99C8FF"),
    "violet": ("深紫色", "#292338", "#CBB5FA"),
    "snow_charcoal": ("炭灰色", "#222427", "#CFD3DB"),
}

DESKTOP_PALETTE_LABELS = {"warm": "暖纸色", "mist_blue": "雾蓝色", "slate": "浅灰色"}
DESKTOP_PALETTE_LABELS.update({name: theme[0] for name, theme in REFERENCE_DESKTOP_PALETTES.items()})

# Preserve the background family and light/dark preference when reading old files.
_RETIRED_SCHEMES = {
    "autumn_glaze": "warm", "winter_tea": "sage", "bamboo_snow": "ice_blue",
    "pale_mint": "sage", "orange_cream": "warm", "midnight_rose": "rose",
    "icy_peach": "ice_blue", "misty_violet": "slate", "blue_lilac": "mist_blue",
    "brownie": "warm", "plum_tea": "rose", "moon_gold": "warm",
}


def current_desktop_scheme(value: str) -> str:
    return _RETIRED_SCHEMES.get(value, value)


DESKTOP_CHINESE_FONTS = {
    "Microsoft YaHei UI": "微软雅黑",
    "Microsoft YaHei": "微软雅黑（正文）",
    "SimSun": "宋体",
    "DengXian": "等线",
    "SimHei": "黑体",
    "NSimSun": "新宋体",
    "KaiTi": "楷体",
    "FangSong": "仿宋",
    "Microsoft JhengHei UI": "微软正黑体",
    "Microsoft JhengHei": "微软正黑体（正文）",
    "PMingLiU": "新细明体",
    "MingLiU": "细明体",
    "Noto Sans CJK SC": "Noto Sans CJK 简体",
    "Source Han Sans SC": "思源黑体",
    "Noto Serif CJK SC": "Noto Serif CJK 简体",
    "Source Han Serif SC": "思源宋体",
    "PingFang SC": "苹方",
    "Sarasa Gothic SC": "更纱黑体",
    "WenQuanYi Micro Hei": "文泉驿微米黑",
}
DESKTOP_ENGLISH_FONTS = {
    "": "与中文相同",
    "Segoe UI": "Segoe UI",
    "Arial": "Arial",
    "Calibri": "Calibri",
    "Aptos": "Aptos",
    "Times New Roman": "Times New Roman",
    "Tahoma": "Tahoma",
    "Verdana": "Verdana",
    "Cambria": "Cambria",
    "Georgia": "Georgia",
    "Helvetica": "Helvetica",
    "Roboto": "Roboto",
    "Inter": "Inter",
    "Noto Sans": "Noto Sans",
    "Open Sans": "Open Sans",
    "Trebuchet MS": "Trebuchet MS",
    "Segoe UI Variable": "Segoe UI Variable",
    "Century Gothic": "Century Gothic",
    "Palatino Linotype": "Palatino Linotype",
    "Garamond": "Garamond",
    "Book Antiqua": "Book Antiqua",
    "Consolas": "Consolas",
    "Cascadia Code": "Cascadia Code",
    "Courier New": "Courier New",
}
DEFAULT_FONT_SIZE = 18
DEFAULT_CHINESE_FONT = "SimSun"
DESKTOP_UI_FONT_SIZES = tuple(range(12, 25))
DESKTOP_ANSWER_FONT_SIZES = tuple(range(12, 33))
DESKTOP_TYPOGRAPHY_FIELDS = ("desktop_chinese_font", "desktop_english_font", "desktop_ui_font_size")


def desktop_font_families(chinese: str, english: str) -> tuple[str, ...]:
    chinese = chinese if chinese in DESKTOP_CHINESE_FONTS else DEFAULT_CHINESE_FONT
    english = english if english in DESKTOP_ENGLISH_FONTS else ""
    return tuple(dict.fromkeys(filter(None, (english, chinese, "Microsoft YaHei", "NSimSun", "新宋体", "SimSun", "宋体"))))
