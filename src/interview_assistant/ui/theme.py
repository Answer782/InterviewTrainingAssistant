"""Shared low-distraction visual tokens for desktop, native startup and web UI.

This module deliberately has no Qt import so the resident launcher can reuse
the same palette without paying the PySide6 startup cost.
"""

from __future__ import annotations

from pathlib import Path

from ..desktop_palettes import (
    DEFAULT_CHINESE_FONT,
    DEFAULT_FONT_SIZE,
    REFERENCE_DESKTOP_PALETTES,
    desktop_font_families,
)

COLORS = {
    "canvas": "#f2f3f5",
    "surface": "#fafafa",
    "surface_muted": "#e7e9ec",
    "surface_strong": "#d9dde1",
    "border": "#b9bec5",
    "border_strong": "#858c95",
    "text": "#20242a",
    "text_muted": "#555d66",
    "control": "#4d5661",
    "control_hover": "#3f4751",
    "control_pressed": "#303740",
    "selection": "#37414c",
    "selection_soft": "#cbd0d6",
    "success": "#25613d",
    "warning": "#805b13",
    "danger": "#8a2d2d",
    "focus": "#5d6874",
}


def _css_variables() -> str:
    return "; ".join(
        f"--ia-{name.replace('_', '-')}: {value}" for name, value in COLORS.items()
    ) + ";"


WEB_THEME_VARIABLES = f":root {{ color-scheme: light; {_css_variables()} }}"


# Qt has its own palette: changing desktop colours must not recolour mobile A/B.
_LIGHT_STATUS = {"success": "#11613c", "warning": "#754c09", "danger": "#982936"}

DESKTOP_COLORS = {
    **COLORS, **_LIGHT_STATUS,
    "canvas": "#FAF3E9", "surface": "#FFFEFA",
    "surface_muted": "#EDEEE5", "surface_strong": "#E1E5D9",
    "border": "#D9D9CB", "border_strong": "#A8703F",
    "text": "#34392C", "text_muted": "#5C614D",
    "control": "#5C614D", "control_hover": "#4E5341",
    "control_pressed": "#414636", "selection": "#A8703F",
    "selection_soft": "#89562B", "focus": "#A8703F",
}


DESKTOP_PALETTES = {
    "warm": DESKTOP_COLORS,
    "mist_blue": {
        **COLORS, **_LIGHT_STATUS,
        "canvas": "#EDF4FA", "surface": "#F7FAFD",
        "surface_muted": "#E1EBF5", "surface_strong": "#D4E2F0",
        "border": "#B1C3D5", "border_strong": "#54728E",
        "text": "#24384D", "text_muted": "#455F77",
        "control": "#365B7D", "control_hover": "#2D4B68",
        "control_pressed": "#233D55", "selection": "#466A8C",
        "selection_soft": "#466A8C", "focus": "#426B91",
    },
    "slate": {**COLORS, **_LIGHT_STATUS, "border_strong": "#717983", "selection_soft": COLORS["control"]},
}


def _rgb(value: str) -> tuple[int, ...]:
    return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))


def _blend(first: str, second: str, amount: float) -> str:
    return "#" + "".join(f"{round(a + (b - a) * amount):02x}"
                         for a, b in zip(_rgb(first), _rgb(second), strict=True))


def _luminance(value: str) -> float:
    channels = [channel / 255 for channel in _rgb(value)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return sum(component * weight for component, weight in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))


def color_contrast(first: str, second: str) -> float:
    low, high = sorted((_luminance(first), _luminance(second)))
    return (high + 0.05) / (low + 0.05)


def _foreground(background: str) -> str:
    ink = max(("#20242a", "#ffffff"), key=lambda ink: color_contrast(background, ink))
    return ink if color_contrast(background, ink) >= 4.5 else "#000000"


def _two_color_palette(base: str, accent: str) -> dict[str, str]:
    ink = _foreground(base)
    edge = next(
        candidate for step in range(11)
        if color_contrast((candidate := _blend(accent, ink, step / 10)), base) >= 3
    )
    dark = ink == "#ffffff"
    surface = _blend(base, ink, 0.04) if dark else _blend(base, "#ffffff", 0.32)
    on_accent = _foreground(accent)

    def control_state(amount: float) -> str:
        tint = _blend(accent, base, amount)
        if color_contrast(tint, on_accent) >= 4.5:
            return tint
        # Keep the same readable text while the control changes state.
        contrast_tint = "#000000" if on_accent == "#ffffff" else "#ffffff"
        return _blend(accent, contrast_tint, amount)

    return {
        "canvas": base, "surface": surface,
        "surface_muted": _blend(base, ink, 0.08), "surface_strong": _blend(base, ink, 0.14),
        "border": _blend(base, edge, 0.65), "border_strong": edge, "focus": edge,
        "text": ink, "text_muted": _blend(ink, base, 0.18),
        "control": accent, "control_hover": control_state(0.08),
        "control_pressed": control_state(0.14), "button_text": ink,
        "selection": accent, "selection_soft": accent, "on_accent": on_accent,
        "selection_outline": edge,
        **({"success": "#83edb0", "warning": "#ffda86", "danger": "#ffa9ae"} if dark else _LIGHT_STATUS),
    }


DESKTOP_PALETTES.update({name: _two_color_palette(base, accent)
                         for name, (_, base, accent) in REFERENCE_DESKTOP_PALETTES.items()})


_CHECK_MARK = Path(__file__).with_name("check_mark.png").as_posix()


def refresh_widget_property(widget, name: str, value) -> None:
    from PySide6.QtWidgets import QWidget

    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.updateGeometry()
    QWidget.update(widget)


def desktop_stylesheet(scheme: str, chinese: str = DEFAULT_CHINESE_FONT, english: str = "",
                       size: int = DEFAULT_FONT_SIZE) -> str:
    families = ", ".join(f'"{family}"' for family in desktop_font_families(chinese, english))
    colors = DESKTOP_PALETTES.get(scheme, DESKTOP_COLORS)
    on_accent = colors.get("on_accent", colors["surface"])
    on_selection = (on_accent if color_contrast(on_accent, colors["selection"]) >= 4.5
                    else _foreground(colors["selection"]))
    button_text = colors.get("button_text", colors["control"])
    edge = colors["border_strong"]
    control_outline = (edge if all(color_contrast(edge, colors[role]) >= 3
                                   for role in ("canvas", "surface")) else colors["text"])
    combo_selection_text = _foreground(control_outline)
    rail = colors["surface"]
    rail_selection = _blend(rail, control_outline, 0.13)
    progress_track = colors["surface_muted"]
    progress_fill = next(tone for weight in range(21)
                         if color_contrast((tone := _blend(colors["selection"], colors["text"], weight / 20)),
                                           progress_track) >= 3)
    return f"""
QMainWindow, QDialog, QWidget {{
    color: {colors['text']};
    font-family: {families};
    font-size: {size}px;
    font-weight: 400;
}}
QMainWindow, QDialog {{ background-color: {colors['canvas']}; }}
QLabel {{ background: transparent; }}
QWidget#settingsWorkspace, QWidget#settingsFooter {{
    background-color: {colors['surface']};
    border: 1px solid {colors['border']};
    border-radius: 12px;
}}
QWidget#settingsWorkspace QScrollArea {{ border: 0; border-radius: 0; }}
QWidget[scrollBody="true"] {{ background: {colors['surface']}; }}
QWidget#desktopSessionBody {{ background: {colors['canvas']}; }}
QLabel#settingsPageHeading {{ font-size: {size + 5}px; font-weight: 700; padding: 0 0 6px 0; }}
QLabel[sectionHeading="true"] {{ font-weight: 700; padding: 1px 0 4px; }}
QFrame[settingsExplanations="true"] {{
    background: {colors['surface_muted']}; border: 1px solid {colors['border']}; border-radius: 7px;
}}
QLabel[settingsNote="true"] {{
    color: {colors['text_muted']}; font-size: {max(11, size - 2)}px; font-weight: 400;
}}
QLabel#settingsSaveMessage {{ color: {colors['text_muted']}; }}
QTabWidget#projectPackGuideTabs::pane {{
    background: {colors['surface']}; border: 1px solid {colors['border']}; border-radius: 7px;
}}
QTabBar#projectPackGuideTabBar::tab {{
    background-color: {colors['surface_muted']}; color: {colors['text']};
    border: 1px solid {colors['border']}; border-bottom: 2px solid transparent;
    border-top-left-radius: 6px; border-top-right-radius: 6px;
    margin-right: 4px; padding: 6px 12px;
}}
QTabBar#projectPackGuideTabBar::tab:hover {{ border-top-color: {control_outline}; }}
QTabBar#projectPackGuideTabBar::tab:selected {{
    background-color: {colors['surface']}; border-bottom-color: {control_outline}; font-weight: 700;
}}
QTabBar#projectPackGuideTabBar::tab:selected:focus {{ border-color: {control_outline}; }}
QLabel#sessionStatus {{
    background: {colors['surface_muted']};
    border-left: 3px solid {control_outline};
    border-radius: 5px;
    padding: 3px 9px;
    font-weight: 700;
}}
QListView, QTreeView {{
    background: {colors['surface']}; color: {colors['text']};
    alternate-background-color: {colors['surface_muted']};
    border: 1px solid {colors['border']}; border-radius: 6px;
    selection-background-color: {control_outline}; selection-color: {combo_selection_text};
}}
QFileDialog QHeaderView::section {{
    background: {colors['surface_muted']}; color: {colors['text']};
    border: 0; border-bottom: 1px solid {colors['border']}; padding: 4px 7px;
}}
QListWidget#settingsNavigation {{
    background: {rail};
    color: {colors['text']};
    selection-color: {colors['text']};
    border: 1px solid {colors['border']};
    border-radius: 8px;
    padding: 6px 4px;
    outline: 0;
}}
QListWidget#settingsNavigation:focus {{ border-color: {control_outline}; }}
QListWidget#settingsNavigation[selectedDraft="true"] {{ selection-color: {colors['danger']}; }}
QListWidget#settingsNavigation::item {{ padding: 7px 9px; border-radius: 6px; }}
QListWidget#settingsNavigation::item:hover {{ background: {colors['surface_muted']}; }}
QListWidget#settingsNavigation::item:selected {{
    background: {rail_selection};
    border-left: 3px solid {control_outline};
}}
QListWidget#settingsNavigation:disabled, QComboBox#settingsCompactCategory:disabled {{
    background: {colors['surface_muted']};
    color: {colors['text_muted']};
    border-color: {colors['border']};
}}
QListWidget#settingsNavigation::item:disabled {{ color: {colors['text_muted']}; }}
QListWidget#settingsNavigation::item:selected:disabled {{
    background: {colors['surface_strong']};
    border-left: 3px solid {colors['border_strong']};
}}
QLabel[muted="true"] {{ color: {colors['text_muted']}; }}
QLabel[state="success"], QTextEdit[state="success"] {{ color: {colors['success']}; font-weight: 700; }}
QPushButton#sessionPhoneConnection[state="success"]:enabled {{ color: {colors['success']}; }}
QPushButton#sessionPhoneConnection[state="success"], QPushButton#endSession, QPushButton#confirmEndAction {{ font-weight: 700; }}
QLabel[state="warning"], QTextEdit[state="warning"] {{ color: {colors['warning']}; font-weight: 700; }}
QLabel[state="danger"], QTextEdit[state="danger"] {{ color: {colors['danger']}; font-weight: 700; }}
QGroupBox {{
    border: 1px solid {colors['border']};
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 8px;
    background: {colors['surface']};
    font-weight: 600;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px; background: {colors['surface']}; font-weight: 700; }}
QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit, QTextBrowser, QComboBox, QScrollArea {{
    background: {colors['surface']};
    color: {colors['text']};
    border: 1px solid {colors['border']};
    border-radius: 6px;
    placeholder-text-color: {colors['text_muted']};
    selection-background-color: {colors['selection_soft']};
    selection-color: {on_accent};
}}
QLineEdit, QComboBox {{ min-height: 30px; padding: 2px 7px; }}
QAbstractSpinBox QLineEdit {{ border: 0; background: transparent; padding: 0; min-height: 0; }}
QComboBox {{
    selection-background-color: {control_outline};
    selection-color: {combo_selection_text};
}}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{ border-color: {control_outline}; }}
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled, QAbstractSpinBox:disabled QLineEdit {{
    background: {colors['surface_strong']}; color: {colors['text_muted']}; border-color: {colors['border']};
}}
QComboBox QAbstractItemView {{
    background-color: {colors['surface']};
    color: {colors['text']};
    border: 1px solid {control_outline};
    selection-background-color: {control_outline};
    selection-color: {combo_selection_text};
}}
QComboBox QAbstractItemView::item:selected {{
    background-color: {control_outline};
    color: {combo_selection_text};
}}
QCheckBox {{
    spacing: 7px;
    border: 1px solid transparent;
    border-radius: 4px;
}}
QCheckBox:focus {{ border-color: {control_outline}; }}
QCheckBox:disabled {{ color: {colors['text_muted']}; }}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {control_outline};
    border-radius: 3px;
    background: {colors['surface']};
}}
QCheckBox::indicator:checked {{
    image: url("{_CHECK_MARK}");
    background: #ffffff;
}}
QCheckBox::indicator:indeterminate {{ background: {control_outline}; }}
QCheckBox::indicator:disabled {{
    border-color: {colors['text_muted']};
    background: {colors['surface_muted']};
}}
QCheckBox::indicator:checked:disabled {{ background: #e6e7e9; }}
QLineEdit[unsaved="true"], QComboBox[unsaved="true"], QAbstractSpinBox[unsaved="true"], QListWidget[unsaved="true"],
QCheckBox[unsaved="true"], QPushButton[unsaved="true"], QKeySequenceEdit[unsaved="true"] QLineEdit,
QComboBox[unsaved="true"] QLineEdit, QAbstractSpinBox[unsaved="true"] QLineEdit,
QLabel[unsaved="true"] {{
    font-weight: 700;
    color: {colors['danger']};
    border-color: {colors['danger']};
}}
QCheckBox[unsaved="true"]::indicator {{ border-color: {colors['danger']}; }}
QAbstractSpinBox[fontSizeStepper="true"][unsaved="true"] {{ border-color: {colors['border']}; }}
*[searchResult="true"] {{ background-color: {colors['surface_strong']}; border-color: {colors['focus']}; }}
QListWidget#settingsMatches {{ background: {colors['surface']}; border: 1px solid {colors['focus']}; }}
QListWidget#settingsMatches::item {{ padding: 4px 8px; }}
QPlainTextEdit, QTextBrowser {{ padding: 7px; font-size: {size + 3}px; font-weight: 600; }}
QTextBrowser#projectPackGuidePage {{ border: 0; border-radius: 0; padding: 0; font-size: {size}px; font-weight: 400; }}
QScrollBar {{ background: {colors['surface_muted']}; }}
QScrollBar:vertical {{ width: 14px; margin: 2px; }}
QScrollBar:horizontal {{ height: 14px; margin: 2px; }}
QTextBrowser#projectPackGuidePage QScrollBar:vertical {{ width: 10px; margin: 3px 1px; }}
QScrollBar::handle {{ background: {control_outline}; border-radius: 4px; }}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:hover {{ background: {colors['text_muted']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QTextBrowser#sessionAnswer {{ border-radius: 11px; }}
QPlainTextEdit#sessionTranscript {{ background: {colors['surface_muted']}; }}
QPlainTextEdit#currentQuestion {{ font-size: {round(1.5 * ((size + 3) // 2))}px; padding: 0; border: none; background: transparent; min-height: 0; }}
QPushButton#endSession:enabled:!pressed, QPushButton#confirmEndAction:enabled:!pressed {{ color: {colors['danger']}; border-color: {colors['danger']}; }}
QPushButton {{
    min-height: 30px;
    padding: 4px 10px;
    border: 1px solid {colors['border']};
    border-radius: 6px;
    background: {colors['surface']};
    color: {button_text};
    font-weight: 400;
}}
QPushButton:hover {{ background: {colors['surface_muted']}; }}
QPushButton:pressed, QPushButton:checked {{ background: {colors['selection']}; color: {on_selection}; }}
QPushButton[primary="true"] {{
    background: {colors['control']}; color: {on_accent}; border-color: {colors['control']}; font-weight: 700;
}}
QPushButton[primary="true"]:hover {{ background: {colors['control_hover']}; }}
QPushButton[primary="true"]:pressed {{ background: {colors['control_pressed']}; }}
QPushButton:focus {{ border-color: {colors['text']}; }}
QPushButton:disabled {{ background: {colors['surface_strong']}; color: {colors['text_muted']}; border-color: {colors['border']}; }}
QPushButton[timeStep="true"] {{ min-height: 28px; padding: 0 2px; font-weight: 700; }}
QPushButton[topicButton="true"] {{ border-width: 2px; padding: 3px 9px; }}
QPushButton[topicButton="true"]:checked {{ border-color: {colors['focus']}; }}
QProgressBar {{
    min-height: 18px;
    border: 1px solid {colors['border']};
    border-radius: 5px;
    background: {colors['surface_muted']};
    color: {colors['text']};
    text-align: center;
}}
QProgressBar::chunk {{ background: {colors['control']}; border-radius: 4px; }}
QProgressBar[qwenPreparation="true"] {{
    min-height: 10px;
    border-color: {colors['border']};
    background: {progress_track};
}}
QProgressBar[qwenPreparation="true"]::chunk {{ background: {progress_fill}; }}
QStatusBar {{ background: {colors['surface_muted']}; color: {colors['text_muted']}; border-top: 1px solid {colors['border']}; }}
QSplitter::handle {{ background: {colors['border']}; height: 2px; }}
QSplitter#readingSplitter::handle {{ height: 5px; }}
QSplitter#readingSplitter::handle:hover {{ background: {colors['focus']}; }}
QMenu {{ background: {colors['surface']}; color: {colors['text']}; border: 1px solid {colors['border']}; }}
QMenu::item:selected {{ background: {colors['selection']}; color: {on_selection}; }}
"""


DESKTOP_STYLESHEET = desktop_stylesheet("warm")


MUTED_LABEL_STYLE = f"color: {DESKTOP_COLORS['text_muted']};"
PADDED_MUTED_LABEL_STYLE = MUTED_LABEL_STYLE + " padding-left: 2px;"
COMPLIANCE_LABEL_STYLE = (
    f"font-weight: 700; color: {DESKTOP_COLORS['control_pressed']}; "
    f"border: 1px solid {DESKTOP_COLORS['border_strong']}; border-radius: 5px; padding: 4px 8px;"
)
DANGER_LABEL_STYLE = f"color: {DESKTOP_COLORS['danger']}; font-weight: 700; padding-left: 4px;"
RECORDING_DANGER_STYLE = f"color: {DESKTOP_COLORS['danger']}; font-weight: 700;"
TOPIC_BUTTON_STYLE = (
    f"QPushButton {{ border: 2px solid {DESKTOP_COLORS['border_strong']}; padding: 3px 9px; }}"
    f"QPushButton:checked {{ background: {DESKTOP_COLORS['selection']}; color: {DESKTOP_COLORS['surface']}; "
    f"font-weight: 600; border: 2px solid {DESKTOP_COLORS['focus']}; }}"
)


def colorref(hex_color: str) -> int:
    """Convert #RRGGBB to the Win32 COLORREF 0x00BBGGRR layout."""

    value = hex_color.removeprefix("#")
    if len(value) != 6:
        raise ValueError("theme color must use #RRGGBB")
    red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    return red | (green << 8) | (blue << 16)


WIN32_CANVAS_COLORREF = colorref(COLORS["canvas"])
