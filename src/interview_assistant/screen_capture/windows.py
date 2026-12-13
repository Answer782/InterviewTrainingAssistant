"""Explicit window selection and one-shot Windows Graphics Capture."""

from __future__ import annotations

import ctypes
import os
import re
import sys
from contextlib import ExitStack
from ctypes import wintypes
from dataclasses import dataclass
from functools import cache
from threading import Event

from .backends import _rgb_png, _screen_preview
from .contracts import MAX_PNG_BYTES, NativeFrame, ScreenCaptureError, validate_dimensions

MAX_CAPTURE_WINDOWS = 128
WINDOW_CAPTURE_ERRORS = frozenset({
    "SCREEN-CAPTURE-WINDOW-UNAVAILABLE",
    "SCREEN-CAPTURE-WINDOW-MINIMIZED",
    "SCREEN-CAPTURE-WINDOW-PROTECTED",
    "SCREEN-CAPTURE-WINDOW-UNSUPPORTED",
    "SCREEN-CAPTURE-WINDOW-NO-FRAME",
    "SCREEN-CAPTURE-WINDOW-RESIZED",
})
_WINDOW_ID = re.compile(
    r"[1-9a-f][0-9a-f]{0,15}:[1-9a-f][0-9a-f]{0,7}:[1-9a-f][0-9a-f]{0,7}:[1-9a-f][0-9a-f]{0,15}"
)


@dataclass(frozen=True, slots=True)
class CaptureWindow:
    window_id: str
    title: str


@cache
def _window_apis():
    if sys.platform != "win32":
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-UNSUPPORTED")
    user = ctypes.WinDLL("user32", use_last_error=True)
    dwm = ctypes.WinDLL("dwmapi", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    for function, argument_types, result_type in (
        (user.EnumWindows, [callback, wintypes.LPARAM], wintypes.BOOL),
        (user.GetShellWindow, [], wintypes.HWND),
        (user.IsWindowVisible, [wintypes.HWND], wintypes.BOOL),
        (user.IsIconic, [wintypes.HWND], wintypes.BOOL),
        (user.GetWindowThreadProcessId, [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
        (user.GetWindowTextW, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
        (user.GetWindowDisplayAffinity, [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
        (dwm.DwmGetWindowAttribute, [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD], ctypes.c_long),
        (kernel.OpenProcess, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
        (kernel.GetProcessTimes, [wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4], wintypes.BOOL),
        (kernel.CloseHandle, [wintypes.HANDLE], wintypes.BOOL),
    ):
        function.argtypes, function.restype = argument_types, result_type
    return user, dwm, kernel, callback


def _identity(user, hwnd: int) -> tuple[int, int]:
    pid = wintypes.DWORD()
    thread_id = user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value, thread_id


def _process_birth(kernel, pid: int) -> int:
    process = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return 0
    try:
        created, exited, system, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(process, *map(ctypes.byref, (created, exited, system, user))):
            return 0
        return (created.dwHighDateTime << 32) | created.dwLowDateTime
    finally:
        kernel.CloseHandle(process)


def _visible(user, dwm, hwnd: int) -> bool:
    cloaked = wintypes.DWORD()
    return bool(user.IsWindowVisible(hwnd) and (
        dwm.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) != 0
        or not cloaked.value
    ))


def _protected(user, hwnd: int) -> bool:
    affinity = wintypes.DWORD()
    return bool(user.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity)) and affinity.value)


def list_capture_windows() -> tuple[CaptureWindow, ...]:
    """List visible titled windows. Handles are for this run's explicit selection."""
    user, dwm, kernel, callback = _window_apis()
    windows = []
    shell = user.GetShellWindow()
    own_pid = os.getpid()

    @callback
    def visit(hwnd, _):
        if hwnd == shell or not _visible(user, dwm, hwnd):
            return True
        pid, thread_id = _identity(user, hwnd)
        if not pid or not thread_id or pid == own_pid or _protected(user, hwnd):
            return True
        title = ctypes.create_unicode_buffer(161)
        if user.GetWindowTextW(hwnd, title, len(title)) and (name := title.value.strip()):
            if birth := _process_birth(kernel, pid):
                windows.append(CaptureWindow(f"{hwnd:x}:{pid:x}:{thread_id:x}:{birth:x}", name))
        return len(windows) < MAX_CAPTURE_WINDOWS

    if not user.EnumWindows(visit, 0) and len(windows) < MAX_CAPTURE_WINDOWS:
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-UNAVAILABLE")
    return tuple(windows)


def _check_window(hwnd: int, pid: int, thread_id: int, birth: int) -> None:
    user, dwm, kernel, _ = _window_apis()
    # Both HWND and numeric process/thread IDs can be reused after a reboot
    # or process restart. A saved selection also identifies its process birth.
    if (_identity(user, hwnd) != (pid, thread_id) or not _visible(user, dwm, hwnd)
            or hwnd == user.GetShellWindow() or pid == os.getpid() or _process_birth(kernel, pid) != birth):
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-UNAVAILABLE")
    if user.IsIconic(hwnd):
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-MINIMIZED")
    if _protected(user, hwnd):
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-PROTECTED")


def _capture_bgr(hwnd: int) -> tuple[int, int, bytearray]:
    # WinRT is loaded only for an explicitly selected window. The OS owns
    # exclusion enforcement and the active capture indicator.
    try:
        from winrt.windows.graphics import SizeInt32
        from winrt.windows.graphics.capture import (
            Direct3D11CaptureFramePool,
            GraphicsCaptureSession,
        )
        from winrt.windows.graphics.capture.interop import create_for_window
        from winrt.windows.graphics.directx import DirectXPixelFormat
        from winrt.windows.graphics.directx.direct3d11.interop import create_direct3d11_device
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.storage.streams import Buffer
    except ImportError:
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-UNSUPPORTED") from None

    try:
        if not GraphicsCaptureSession.is_supported():
            raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-UNSUPPORTED")
        item = create_for_window(hwnd)
        size = item.size
        width, height = size.width, size.height
        validate_dimensions(width, height)
        with ExitStack() as stack:
            device = stack.enter_context(create_direct3d11_device())
            pool = stack.enter_context(Direct3D11CaptureFramePool.create_free_threaded(
                device, DirectXPixelFormat.B8_G8_R8_A8_UINT_NORMALIZED, 1, SizeInt32(width, height)))
            session = stack.enter_context(pool.create_capture_session(item))
            session.is_cursor_capture_enabled = False
            ready = Event()
            token = pool.add_frame_arrived(lambda _pool, _args: ready.set())
            stack.callback(pool.remove_frame_arrived, token)
            session.start_capture()
            frame = pool.try_get_next_frame() if ready.wait(1.5) else None
            if frame is None:
                raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-NO-FRAME")
            stack.enter_context(frame)
            content_size = frame.content_size
            if (content_size.width, content_size.height) != (width, height):
                raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-RESIZED")
            bitmap = stack.enter_context(SoftwareBitmap.create_copy_from_surface_async(frame.surface).get())
            if (bitmap.bitmap_pixel_format, bitmap.pixel_width, bitmap.pixel_height) != (
                    BitmapPixelFormat.BGRA8, width, height):
                raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-RESIZED")
            buffer = Buffer(width * height * 4)
            bitmap.copy_to_buffer(buffer)
            pixels = memoryview(buffer).cast("B")
            stride = (width * 3 + 3) & ~3
            bgr = bytearray(stride * height)
            for row in range(height):
                source = row * width * 4
                target = row * stride
                for color in range(3):
                    bgr[target + color:target + width * 3:3] = pixels[source + color:source + width * 4:4]
    except OSError as error:
        code = ("SCREEN-CAPTURE-WINDOW-PROTECTED" if getattr(error, "winerror", None) == -2147024891
                else "SCREEN-CAPTURE-WINDOW-NO-FRAME")
        raise ScreenCaptureError(code) from None
    return width, height, bgr


def capture_window(window_id: str, *, max_png_bytes: int = MAX_PNG_BYTES) -> NativeFrame:
    """Capture the selected window through its exact native identity."""
    if not isinstance(window_id, str) or not _WINDOW_ID.fullmatch(window_id):
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-UNAVAILABLE")
    target = tuple(int(value, 16) for value in window_id.split(":"))
    _check_window(*target)
    try:
        width, height, bgr = _capture_bgr(target[0])
    except ScreenCaptureError:
        # A target can disappear or become minimized while WGC awaits a frame.
        _check_window(*target)
        raise
    _check_window(*target)
    preview = _screen_preview(width, height, memoryview(bgr))
    if preview.uniform:
        raise ScreenCaptureError("SCREEN-CAPTURE-WINDOW-NO-FRAME")
    return NativeFrame(window_id, width, height, _rgb_png(width, height, bgr, max_bytes=max_png_bytes), preview)
