"""Opt-in display capture. Importing this module captures nothing.

No backend changes display affinity, uses PrintWindow, retries another method,
or attempts to recover excluded pixels. Protected regions remain OS output.
"""

from __future__ import annotations

import struct
import sys
import zlib
from contextlib import contextmanager
from dataclasses import dataclass

from .contracts import (
    MAX_PNG_BYTES,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
    NativeFrame,
    ScreenCaptureError,
    ScreenPreview,
    validate_dimensions,
)


@contextmanager
def _physical_screen_dpi():
    """Borrow per-monitor DPI on this capture thread, then restore its context.

    The disposable worker has no QApplication. Changing process-wide policy
    would be too late for an existing desktop and would couple independent
    processes; the Windows thread override keeps capture in physical pixels.
    """
    import ctypes
    from ctypes import wintypes

    if sys.platform != "win32":
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOWS-REQUIRED")
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.GetThreadDpiAwarenessContext.argtypes = []
    user.GetThreadDpiAwarenessContext.restype = wintypes.HANDLE
    user.GetAwarenessFromDpiAwarenessContext.argtypes = [wintypes.HANDLE]
    user.GetAwarenessFromDpiAwarenessContext.restype = ctypes.c_int
    previous = None
    if user.GetAwarenessFromDpiAwarenessContext(user.GetThreadDpiAwarenessContext()) != 2:
        user.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        user.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
        previous = user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not previous:
            raise ScreenCaptureError("SCREEN-CAPTURE-GDI-DPI-AWARENESS")
    try:
        yield
    finally:
        if previous and not user.SetThreadDpiAwarenessContext(previous):
            raise ScreenCaptureError("SCREEN-CAPTURE-GDI-DPI-RESTORE")


class QtPrimaryScreenBackend:
    """Existing Qt application/thread required; never create or launch one."""

    backend_id = "qt-primary"

    def capture_primary(self) -> NativeFrame:
        return self.capture_display()

    def capture_display(self, display_id: str = "") -> NativeFrame:
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QThread
        from PySide6.QtGui import QGuiApplication

        app = QGuiApplication.instance()
        if app is None or QThread.currentThread() != app.thread():
            raise ScreenCaptureError("SCREEN-CAPTURE-QT-THREAD")
        if display_id:
            selected = next((item for item in list_gdi_displays()
                             if item.display_id.casefold() == display_id.casefold()), None)
            if selected is None:
                raise ScreenCaptureError("SCREEN-CAPTURE-DISPLAY-UNAVAILABLE")
            screen = next((item for item in app.screens()
                           if item.name().casefold() == selected.surface_name.casefold()), None)
        else:
            screen = app.primaryScreen()
        if screen is None:
            raise ScreenCaptureError("SCREEN-CAPTURE-NO-DISPLAY")
        size = screen.size()
        ratio = screen.devicePixelRatio()
        validate_dimensions(round(size.width() * ratio), round(size.height() * ratio))
        pixmap = screen.grabWindow(0)
        if pixmap.isNull():
            raise ScreenCaptureError("SCREEN-CAPTURE-EMPTY")
        validate_dimensions(pixmap.width(), pixmap.height())
        data = QByteArray()
        buffer = QBuffer(data)
        try:
            if not buffer.open(QIODevice.OpenModeFlag.WriteOnly) or not pixmap.save(buffer, "PNG"):
                raise ScreenCaptureError("SCREEN-CAPTURE-ENCODE")
            return NativeFrame(display_id or "primary", pixmap.width(), pixmap.height(), bytes(data))
        finally:
            buffer.close()


def _rgb_png(width: int, height: int, bgr: bytes | bytearray | memoryview,
             *, max_bytes: int = MAX_PNG_BYTES) -> bytes:
    """Encode native BGR24 without scaling; filter rows have bounded storage."""
    validate_dimensions(width, height)
    stride = ((width * 3 + 3) // 4) * 4
    if len(bgr) != stride * height:
        raise ScreenCaptureError("SCREEN-CAPTURE-RAW-SIZE")
    compressor = zlib.compressobj(6)
    compressed = bytearray()
    # Signature, IHDR and the IDAT/IEND framing occupy 57 bytes in the PNG.
    budget = max_bytes - 57

    def append(data: bytes) -> None:
        if len(compressed) + len(data) > budget:
            raise ScreenCaptureError("SCREEN-CAPTURE-CAPACITY")
        compressed.extend(data)
    for offset in range(0, len(bgr), stride):
        row = bytearray(bgr[offset:offset + width * 3])
        row[0::3], row[2::3] = row[2::3], row[0::3]
        append(compressor.compress(b"\x00" + row))
    append(compressor.flush())

    def chunk(kind: bytes, data: bytes | bytearray) -> tuple[bytes | bytearray, ...]:
        return (struct.pack(">I", len(data)) + kind, data,
                struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))))

    return b"".join((b"\x89PNG\r\n\x1a\n",
                     *chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                     *chunk(b"IDAT", compressed), *chunk(b"IEND", b"")))


def _screen_preview(width: int, height: int, bgr: bytes | memoryview) -> ScreenPreview:
    """Sample the full aspect ratio and flag exact uniform color in the source."""
    import numpy as np

    stride = ((width * 3 + 3) // 4) * 4
    raw = memoryview(bgr)
    flat_row = raw[:3].tobytes() * width
    uniform = all(raw[start:start + len(flat_row)].tobytes() == flat_row
                  for start in range(0, len(bgr), stride))
    scale = min(1, PREVIEW_WIDTH / width, PREVIEW_HEIGHT / height)
    preview_width, preview_height = max(1, round(width * scale)), max(1, round(height * scale))
    # View the original capture in place. Only the selected preview pixels are copied.
    pixels = np.ndarray((height, width, 3), dtype=np.uint8, buffer=raw, strides=(stride, 3, 1))
    columns = (2 * np.arange(preview_width, dtype=np.int64) + 1) * width // (2 * preview_width)
    row_indices = (2 * np.arange(preview_height, dtype=np.int64) + 1) * height // (2 * preview_height)
    row_bytes = preview_width * 3
    rows = pixels[row_indices[:, None], columns].reshape(preview_height, row_bytes)
    if row_bytes % 4:
        padded = np.zeros((preview_height, (row_bytes + 3) & ~3), dtype=np.uint8)
        padded[:, :row_bytes] = rows
        rows = padded
    return ScreenPreview(_rgb_png(preview_width, preview_height, memoryview(rows).cast("B")), uniform)


@dataclass(frozen=True, slots=True)
class GdiDisplay:
    display_id: str
    name: str
    left: int
    top: int
    width: int
    height: int
    primary: bool
    surface_name: str = ""


def list_gdi_displays() -> tuple[GdiDisplay, ...]:
    """Return attached fixed-display choices without opening a capture DC."""
    with _physical_screen_dpi():
        return _gdi_displays()


def _gdi_displays() -> tuple[GdiDisplay, ...]:
    import ctypes
    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    class DisplayDevice(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32),
            ("DeviceString", wintypes.WCHAR * 128), ("StateFlags", wintypes.DWORD),
            ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128),
        ]

    monitor_callback = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HANDLE, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )
    user = ctypes.WinDLL("user32", use_last_error=True)
    enum_monitors, get_monitor, enum_device = (
        user.EnumDisplayMonitors, user.GetMonitorInfoW, user.EnumDisplayDevicesW)
    enum_monitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), monitor_callback, wintypes.LPARAM]
    get_monitor.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
    enum_device.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(DisplayDevice), wintypes.DWORD]
    enum_monitors.restype = get_monitor.restype = enum_device.restype = wintypes.BOOL
    available: dict[str, GdiDisplay] = {}
    ambiguous = set()
    monitors = 0

    @monitor_callback
    def visit(monitor, _dc, _rect, _private):
        nonlocal monitors
        monitors += 1
        if monitors > 32:
            return False
        info = MonitorInfo(cbSize=ctypes.sizeof(MonitorInfo))
        if not get_monitor(monitor, ctypes.byref(info)):
            return False
        bounds = info.rcMonitor
        width, height = bounds.right - bounds.left, bounds.bottom - bounds.top
        if width < 1 or height < 1:
            return False
        for index in range(16):
            device = DisplayDevice(cb=ctypes.sizeof(DisplayDevice))
            # EDD_GET_DEVICE_INTERFACE_NAME provides the monitor identity.
            # GDI surface names such as DISPLAY2 are free to be renumbered.
            if not enum_device(info.szDevice, index, ctypes.byref(device), 1):
                break
            identifier = device.DeviceID
            if not identifier or not device.StateFlags & 1:
                continue
            key = identifier.casefold()
            if key in available:
                ambiguous.add(key)
            available[key] = GdiDisplay(identifier, device.DeviceString or info.szDevice,
                                        bounds.left, bounds.top, width, height, bool(info.dwFlags & 1), info.szDevice)
        return True

    if not enum_monitors(None, None, visit, 0):
        raise ScreenCaptureError("SCREEN-CAPTURE-DISPLAY-ENUM")
    return tuple(sorted((value for key, value in available.items() if key not in ambiguous),
                        key=lambda item: (not item.primary, item.left, item.top, item.display_id)))


def _fixed_display(display_id: str) -> GdiDisplay:
    requested = display_id.casefold()
    display = next((item for item in _gdi_displays() if item.display_id.casefold() == requested), None)
    if display is None:
        raise ScreenCaptureError("SCREEN-CAPTURE-DISPLAY-UNAVAILABLE")
    return display


class GdiPrimaryScreenBackend:
    """Windows desktop BitBlt; no affinity changes, CAPTUREBLT or window fallback."""

    backend_id = "gdi-primary"

    def __init__(self, *, max_png_bytes: int = MAX_PNG_BYTES) -> None:
        if type(max_png_bytes) is not int or not 64 <= max_png_bytes <= MAX_PNG_BYTES:
            raise ValueError("SCREEN-CAPTURE-PNG-BUDGET")
        self._max_png_bytes = max_png_bytes
        self._pending_cleanup = None

    def close(self) -> bool:
        """Retry only original retained handles after a failed native cleanup.

        Called by the same serialized capture owner; not concurrently with a
        running capture. Completion of a screen call is separate from cleanup.
        """
        if self._pending_cleanup is None:
            return True
        user, gdi, source, target, bitmap, previous = self._pending_cleanup
        if previous and target and gdi.SelectObject(target, previous):
            previous = None
        if bitmap and gdi.DeleteObject(bitmap):
            bitmap = None
        if target and gdi.DeleteDC(target):
            target, previous = None, None
        if source and user.ReleaseDC(None, source):
            source = None
        self._pending_cleanup = ((user, gdi, source, target, bitmap, previous)
                                 if any((source, target, bitmap, previous)) else None)
        return self._pending_cleanup is None

    def capture_primary(self) -> NativeFrame:
        with _physical_screen_dpi():
            return self._capture_primary()

    def capture_with_preview(self, *, display_id: str = "") -> NativeFrame:
        with _physical_screen_dpi():
            if not display_id:
                return self._capture_primary(include_preview=True)
            display = _fixed_display(display_id)
            result = self._capture_primary(include_preview=True, fixed_display=display)
            current = _fixed_display(display_id)
            # A plug/unplug between enumeration and BitBlt must not publish
            # pixels from the wrong virtual-desktop rectangle.
            if (current.left, current.top, current.width, current.height) != (
                    display.left, display.top, display.width, display.height):
                raise ScreenCaptureError("SCREEN-CAPTURE-DISPLAY-UNAVAILABLE")
            return result

    def _capture_primary(self, *, include_preview: bool = False,
                         fixed_display: GdiDisplay | None = None) -> NativeFrame:
        import ctypes
        from ctypes import wintypes

        if self._pending_cleanup is not None:
            raise ScreenCaptureError("SCREEN-CAPTURE-GDI-CLEANUP-PENDING")
        if sys.platform != "win32":
            raise ScreenCaptureError("SCREEN-CAPTURE-WINDOWS-REQUIRED")
        user = ctypes.WinDLL("user32", use_last_error=True)
        gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        handle = wintypes.HANDLE
        user.GetThreadDpiAwarenessContext.argtypes = []
        user.GetThreadDpiAwarenessContext.restype = handle
        user.GetAwarenessFromDpiAwarenessContext.argtypes = [handle]
        user.GetAwarenessFromDpiAwarenessContext.restype = ctypes.c_int
        # The thread scope above also covers workers without Qt initialization.
        if user.GetAwarenessFromDpiAwarenessContext(user.GetThreadDpiAwarenessContext()) != 2:
            raise ScreenCaptureError("SCREEN-CAPTURE-GDI-DPI-AWARENESS")
        bindings = (
            (user.GetDC, [wintypes.HWND], handle),
            (user.ReleaseDC, [wintypes.HWND, handle], ctypes.c_int),
            (user.GetSystemMetrics, [ctypes.c_int], ctypes.c_int),
            (gdi.CreateCompatibleDC, [handle], handle),
            (gdi.CreateCompatibleBitmap, [handle, ctypes.c_int, ctypes.c_int], handle),
            (gdi.SelectObject, [handle, handle], handle),
            (gdi.DeleteObject, [handle], wintypes.BOOL),
            (gdi.DeleteDC, [handle], wintypes.BOOL),
            (gdi.BitBlt, [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          handle, ctypes.c_int, ctypes.c_int, wintypes.DWORD], wintypes.BOOL),
            (gdi.GetDIBits, [handle, handle, wintypes.UINT, wintypes.UINT,
                            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT], ctypes.c_int),
        )
        for function, args, result in bindings:
            function.argtypes, function.restype = args, result
        if fixed_display is None:
            left, top = 0, 0
            width, height = user.GetSystemMetrics(0), user.GetSystemMetrics(1)
            display_id = "primary"
        else:
            left, top = fixed_display.left, fixed_display.top
            width, height = fixed_display.width, fixed_display.height
            display_id = fixed_display.display_id
        validate_dimensions(width, height)
        source = target = bitmap = previous = None
        try:
            source = user.GetDC(None)
            if source:
                target = gdi.CreateCompatibleDC(source)
            if target:
                bitmap = gdi.CreateCompatibleBitmap(source, width, height)
            if not source or not target or not bitmap:
                raise ScreenCaptureError("SCREEN-CAPTURE-GDI-ALLOCATE")
            previous = gdi.SelectObject(target, bitmap)
            if not previous or previous == ctypes.c_void_p(-1).value:
                previous = None
                raise ScreenCaptureError("SCREEN-CAPTURE-GDI-SELECT")
            if not gdi.BitBlt(target, 0, 0, width, height, source, left, top, 0x00CC0020):
                raise ScreenCaptureError("SCREEN-CAPTURE-GDI-COPY")
            # GetDIBits requires that the bitmap no longer be selected in a DC.
            if not gdi.SelectObject(target, previous):
                raise ScreenCaptureError("SCREEN-CAPTURE-GDI-RESTORE")
            previous = None
            stride = ((width * 3 + 3) // 4) * 4
            raw = ctypes.create_string_buffer(stride * height)
            header = ctypes.create_string_buffer(struct.pack(
                "<IiiHHIIiiII", 40, width, -height, 1, 24, 0, stride * height, 0, 0, 0, 0,
            ))
            if gdi.GetDIBits(source, bitmap, 0, height, raw, header, 0) != height:
                raise ScreenCaptureError("SCREEN-CAPTURE-GDI-READ")
        finally:
            self._pending_cleanup = (user, gdi, source, target, bitmap, previous)
            if not self.close():
                raise ScreenCaptureError("SCREEN-CAPTURE-GDI-CLEANUP")
        # The native handles are already retired. Keep only a view of their
        # copied pixels and stop encoding before a rejected PNG grows larger.
        pixels = memoryview(raw).cast("B")
        png = _rgb_png(width, height, pixels, max_bytes=self._max_png_bytes)
        preview = _screen_preview(width, height, pixels) if include_preview else None
        return NativeFrame(display_id, width, height, png, preview)
