"""Two selected reference colors per desktop preset."""

REFERENCE_DESKTOP_PALETTES = {
    "autumn_glaze": ("琉璃秋光", "#EEE8DA", "#4F6B59"),
    "winter_tea": ("冬寂抹茶", "#EDF0EB", "#4F7A28"),
    "bamboo_snow": ("竹坞听雪", "#E2EAEB", "#66829A"),
    "pale_mint": ("白玉奶冻", "#F9FFE2", "#C0FFEF"),
    "orange_cream": ("薄荷可颂", "#F0EDCA", "#FFC87E"),
    "midnight_rose": ("暗夜玫瑰", "#E6C5CA", "#64242E"),
    "icy_peach": ("绯桃冻露", "#C1DFEA", "#D5817F"),
    "misty_violet": ("暗夜圣咏", "#D5D4D9", "#777CA5"),
    "blue_lilac": ("幽蓝蝶沁", "#D8E8F2", "#9A94CE"),
    "brownie": ("布朗尼", "#E8E6E2", "#581D00"),
    "plum_tea": ("西梅红茶", "#D7AA94", "#75241C"),
    "moon_gold": ("霜月白／月辉金", "#E3DED4", "#D3A764"),
    "ice_blue": ("寒冰白／冰裂青", "#DCE6F0", "#2FB6D2"),
    "night_aurora": ("夜海蓝／极光绿", "#0F405B", "#32CCA5"),
    "polar_night": ("极夜蓝／星雪银", "#0D2349", "#BDCDDC"),
    "snow_charcoal": ("乌云踏雪", "#2B2C30", "#C2C6C9"),
}

DESKTOP_PALETTE_LABELS = {"warm": "暖纸色", "mist_blue": "雾蓝", "slate": "浅灰"}
DESKTOP_PALETTE_LABELS.update({name: theme[0] for name, theme in REFERENCE_DESKTOP_PALETTES.items()})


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
DEFAULT_CHINESE_FONT = "Microsoft YaHei UI"
DESKTOP_UI_FONT_SIZES = tuple(range(12, 25))
DESKTOP_ANSWER_FONT_SIZES = tuple(range(12, 33))
DESKTOP_TYPOGRAPHY_FIELDS = ("desktop_chinese_font", "desktop_english_font", "desktop_ui_font_size")


def desktop_font_families(chinese: str, english: str) -> tuple[str, ...]:
    chinese = chinese if chinese in DESKTOP_CHINESE_FONTS else DEFAULT_CHINESE_FONT
    english = english if english in DESKTOP_ENGLISH_FONTS else ""
    return tuple(dict.fromkeys(filter(None, (english, chinese, "Microsoft YaHei", "NSimSun", "新宋体", "SimSun", "宋体"))))
