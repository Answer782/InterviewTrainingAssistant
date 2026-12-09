"""Explicit read-only Qt display inventory; no screen/window pixels are read."""

from dataclasses import dataclass

from .contracts import ScreenCaptureError, validate_dimensions


@dataclass(frozen=True)
class DisplayMetadata:
    index: int
    primary: bool
    physical_width: int
    physical_height: int
    device_pixel_ratio: float


def qt_display_inventory() -> tuple[DisplayMetadata, ...]:
    """Read existing GUI-thread screens without creating an application.

    Indices describe this snapshot only; monitor hotplug invalidates selection.
    Names, serials, titles and application geometry are deliberately excluded.
    This first capture implementation supports the full primary display only;
    it does not claim a stitched virtual desktop or all-monitor capture.
    """
    from PySide6.QtCore import QThread
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance()
    if app is None or QThread.currentThread() != app.thread():
        raise ScreenCaptureError("SCREEN-CAPTURE-QT-THREAD")
    screens = app.screens()
    if len(screens) > 32:
        raise ScreenCaptureError("SCREEN-CAPTURE-DISPLAY-LIMIT")
    primary = app.primaryScreen()
    result = []
    for index, screen in enumerate(screens):
        size, ratio = screen.size(), screen.devicePixelRatio()
        width, height = round(size.width() * ratio), round(size.height() * ratio)
        validate_dimensions(width, height)
        result.append(DisplayMetadata(index, screen == primary, width, height, ratio))
    return tuple(result)
