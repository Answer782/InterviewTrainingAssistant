"""Explicit screen capture leaf; importing never reads user pixels."""

from .backends import GdiPrimaryScreenBackend, QtPrimaryScreenBackend
from .contracts import (
    CapturedScreen,
    CaptureRequest,
    CaptureScope,
    NativeFrame,
    ScreenCaptureBackend,
    ScreenCaptureError,
)
from .displays import DisplayMetadata, qt_display_inventory
from .owner import ScreenCaptureOwner

__all__ = [
    "CapturedScreen", "CaptureRequest", "CaptureScope", "GdiPrimaryScreenBackend",
    "NativeFrame", "QtPrimaryScreenBackend", "ScreenCaptureBackend", "ScreenCaptureError",
    "ScreenCaptureOwner",
    "DisplayMetadata", "qt_display_inventory",
]
