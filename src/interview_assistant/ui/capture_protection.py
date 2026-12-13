"""Configurable capture exclusion for this process's native Qt top-level windows.

Display affinity is a capture API policy, not a guarantee about a conference
receiver. It changes neither window styles nor the user's visible desktop.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import weakref
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from typing import TypeVar

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QPlatformSurfaceEvent, QWindow
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)
from shiboken6 import isValid

from ..diagnostic_events import (
    DiagnosticEvent,
    DiagnosticLevel,
    DiagnosticStage,
    DiagnosticState,
)
from .dialog_geometry import WorkAreaFileDialog
from .theme import refresh_widget_property

LOG = logging.getLogger(__name__)
WDA_NONE = 0
WDA_EXCLUDEFROMCAPTURE = 0x11
_Selection = TypeVar("_Selection")


@dataclass(frozen=True)
class CaptureResult:
    hwnd: int
    state: str
    error_code: int | None = None
    affinity: int | None = None
    build: int = 0
    enabled: bool = True

    @property
    def text(self) -> str:
        if not self.enabled:
            return {
                "disabled": "屏幕捕获保护：已关闭，窗口可被截图和共享",
                "unverified": "屏幕捕获保护：已请求关闭，读回未知；请查看日志",
                "unsupported": "屏幕捕获保护：当前环境不支持状态设置",
                "failed": "屏幕捕获保护：关闭失败，部分窗口可能仍受保护；请查看日志",
            }[self.state]
        return {
            "applied": "屏幕捕获保护：已应用；会议共享效果需实测",
            "unverified": "屏幕捕获保护：已设置，读回未知；会议共享效果需实测",
            "unsupported": "屏幕捕获保护：当前环境不支持完整窗口排除",
            "failed": "屏幕捕获保护：应用失败，请查看日志",
        }[self.state]


@dataclass(frozen=True)
class CaptureProtectionCheck:
    enabled: bool
    confirmed: bool
    checked_windows: int
    error_code: str = ""


class WindowsCaptureApi:
    """Pointer-width-safe Win32 bindings, with last error used only on failure."""

    def __init__(self) -> None:
        self.build = sys.getwindowsversion().build if sys.platform == "win32" else 0
        self.user32 = None
        if sys.platform != "win32":
            return
        user = ctypes.WinDLL("user32", use_last_error=True)
        user.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user.SetWindowDisplayAffinity.restype = wintypes.BOOL
        user.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user.GetWindowDisplayAffinity.restype = wintypes.BOOL
        user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user.GetWindowThreadProcessId.restype = wintypes.DWORD
        user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user.GetAncestor.restype = wintypes.HWND
        self.user32 = user
        self._enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user.EnumThreadWindows.argtypes = [wintypes.DWORD, self._enum_proc, wintypes.LPARAM]
        user.EnumThreadWindows.restype = wintypes.BOOL
        user.IsWindowVisible.argtypes = [wintypes.HWND]
        user.IsWindowVisible.restype = wintypes.BOOL
        user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user.GetClassNameW.restype = ctypes.c_int
        user.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user.GetWindowLongW.restype = wintypes.LONG
        self.dwm = ctypes.WinDLL("dwmapi", use_last_error=True)
        self.dwm.DwmIsCompositionEnabled.argtypes = [ctypes.POINTER(wintypes.BOOL)]
        self.dwm.DwmIsCompositionEnabled.restype = ctypes.c_long

    def observe_native_popups(self, app: QApplication, before_show: Callable[[int], None]) -> bool:
        """Handle synchronous popup creation only on the calling Qt GUI thread."""
        from threading import get_native_id

        user = self.user32
        if user is None:
            return False

        class Message(ctypes.Structure):
            _fields_ = [("param", wintypes.LPARAM), ("value", wintypes.WPARAM),
                        ("kind", wintypes.UINT), ("hwnd", wintypes.HWND)]

        callback = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
        user.SetWindowsHookExW.argtypes = [ctypes.c_int, callback, wintypes.HINSTANCE, wintypes.DWORD]
        user.SetWindowsHookExW.restype = wintypes.HANDLE
        user.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user.CallNextHookEx.restype = ctypes.c_ssize_t
        user.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
        name = ctypes.create_unicode_buffer(256)
        applying = False

        @callback
        def observe(code, flags, address):
            nonlocal applying
            if code == 0 and not applying:
                message = Message.from_address(address)
                # WM_SHOWWINDOW and WM_WINDOWPOSCHANGING. SetWindowPos can
                # show an input-method popup without a Qt event or WM_SHOWWINDOW.
                if message.kind in (0x18, 0x46):
                    hwnd = message.hwnd
                    if (hwnd and not user.IsWindowVisible(hwnd) and user.GetAncestor(hwnd, 2) == hwnd
                            and user.GetClassNameW(hwnd, name, len(name)) and not name.value.startswith("Qt")):
                        applying = True
                        try:
                            before_show(hwnd)
                        finally:
                            applying = False
            return user.CallNextHookEx(None, code, flags, address)

        # WH_CALLWNDPROC without a DLL, limited to this app's UI thread.
        self._observer = observe
        hook = user.SetWindowsHookExW(4, observe, None, get_native_id())
        if hook:
            app.aboutToQuit.connect(lambda: user.UnhookWindowsHookEx(hook))
        else:
            LOG.warning("CAPTURE-PROTECTION-NATIVE-OBSERVER-UNAVAILABLE")
        return bool(hook)

    def native_popups(self) -> list[int]:
        """Include hidden native popups to cover their next show after a preference change."""
        if self.user32 is None:
            return []
        from threading import get_native_id

        handles = []
        name = ctypes.create_unicode_buffer(256)

        @self._enum_proc
        def visit(hwnd, _):
            if self.user32.IsWindowVisible(hwnd) or self.user32.GetWindowLongW(hwnd, -16) & 0x80000000:
                # Qt surfaces have their own pre-show and recreation checks.
                if self.user32.GetClassNameW(hwnd, name, len(name)) and not name.value.startswith("Qt"):
                    handles.append(hwnd)
            return True

        self.user32.EnumThreadWindows(get_native_id(), visit, 0)
        return handles

    def cloak(self, hwnd: int, hidden: bool) -> bool:
        """Keep a rejected popup out of composition while Qt finishes Show."""
        if not hwnd or self.user32 is None:
            return False
        pid = wintypes.DWORD()
        if (not self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                or pid.value != os.getpid() or self.user32.GetAncestor(hwnd, 2) != hwnd):
            return False
        value = wintypes.BOOL(hidden)
        return self.dwm.DwmSetWindowAttribute(
            wintypes.HWND(hwnd), 13, ctypes.byref(value), ctypes.sizeof(value)) == 0  # DWMWA_CLOAK

    def apply(self, hwnd: int, enabled: bool = True) -> CaptureResult:
        target = WDA_EXCLUDEFROMCAPTURE if enabled else WDA_NONE

        def result(state, error_code=None, affinity=None):
            return CaptureResult(hwnd, state, error_code, affinity, self.build, enabled)

        if self.user32 is None or (enabled and self.build < 19041):
            return result("unsupported")
        if enabled:
            composition = wintypes.BOOL()
            hr = self.dwm.DwmIsCompositionEnabled(ctypes.byref(composition))
            if hr < 0 or not composition.value:
                return result("unsupported", hr if hr < 0 else None)
        pid = wintypes.DWORD()
        ctypes.set_last_error(0)
        if not self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            return result("failed", ctypes.get_last_error())
        # Never set policy on another process or a child control.
        if pid.value != os.getpid() or self.user32.GetAncestor(hwnd, 2) != hwnd:
            return result("failed")
        ctypes.set_last_error(0)
        if not self.user32.SetWindowDisplayAffinity(hwnd, target):
            return result("failed", ctypes.get_last_error())
        actual = wintypes.DWORD()
        ctypes.set_last_error(0)
        if not self.user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(actual)):
            return result("unverified", ctypes.get_last_error())
        return result(
            ("applied" if enabled else "disabled") if actual.value == target else "failed",
            affinity=actual.value,
        )


class CaptureProtection(QObject):
    """Event-driven policy owner installed before the first application window.

    Show is delivered before a non-spontaneous widget becomes visible. Native
    surface creation and WinIdChange also reapply policy; winId creation can
    reenter the event filter, so handle acquisition is explicitly guarded.
    """

    statusChanged = Signal(str)

    def __init__(self, app: QApplication, api: WindowsCaptureApi | None = None, sink=None) -> None:
        super().__init__(app)
        self.api = api or WindowsCaptureApi()
        self.sink = sink
        self.enabled = True
        self._busy = False
        self._applying: set[QObject] = set()
        self._withdrawals = weakref.WeakKeyDictionary()
        # QWidget children alone cannot conceal self-painted menus, tooltips
        # or a window frame. Enforce fail-closed presentation on real HWNDs.
        self._native_windows = app.platformName() == "windows"
        self._native_results: dict[int, CaptureResult] = {}
        self._native_cloaked: set[int] = set()
        self._native_refresh = QTimer(self)
        self._native_refresh.setSingleShot(True)
        self._native_refresh.timeout.connect(self._refresh_native_popups)
        if self._native_windows:
            # Qt otherwise snapshots transient content in separate QRollEffect
            # and QFadeEffect windows. Avoid those surfaces even across toggles.
            for effect in (Qt.UIEffect.UI_AnimateMenu, Qt.UIEffect.UI_FadeMenu,
                           Qt.UIEffect.UI_AnimateCombo, Qt.UIEffect.UI_FadeTooltip,
                           Qt.UIEffect.UI_AnimateTooltip):
                app.setEffectEnabled(effect, False)
        self._blocked_opacity: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._results: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._destruction_observed: weakref.WeakSet = weakref.WeakSet()
        self._sensitive_windows: weakref.WeakSet = weakref.WeakSet()
        self._concealed_bodies: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        app.installEventFilter(self)
        self._observer_ready = True
        if self._native_windows and isinstance(self.api, WindowsCaptureApi):
            self._observer_ready = self.api.observe_native_popups(app, self._before_native_show)

    def _before_native_show(self, hwnd: int) -> None:
        if not isValid(self):
            return
        self._native_results[hwnd] = self._check_native_popup(hwnd)
        self._queue_native_refresh()

    def _check_native_popup(self, hwnd: int) -> CaptureResult:
        result = self.api.apply(hwnd, self.enabled)
        if self.enabled and (result.state != "applied" or result.affinity != WDA_EXCLUDEFROMCAPTURE):
            if self.api.cloak(hwnd, True):
                self._native_cloaked.add(hwnd)
        elif hwnd in self._native_cloaked and self.api.cloak(hwnd, False):
            self._native_cloaked.discard(hwnd)
        return result

    def _queue_native_refresh(self) -> None:
        if isValid(self) and not self._native_refresh.isActive():
            self._native_refresh.start(0)

    def _prune_destroyed(self) -> None:
        """Forget dead C++ objects even when their Python wrappers remain held."""
        for window in tuple(self._results):
            if not isValid(window):
                self._results.pop(window, None)
                self._destruction_observed.discard(window)

    def _observe_destruction(self, window: QObject) -> None:
        if window in self._destruction_observed:
            return
        owner_ref, window_ref = weakref.ref(self), weakref.ref(window)
        def destroyed(_object=None):
            owner, original = owner_ref(), window_ref()
            if owner is not None and original is not None:
                # Pure Python bookkeeping only. Emitting status here could
                # reenter QWidget work while Qt is destroying its native tree.
                owner._results.pop(original, None)
                owner._destruction_observed.discard(original)
                owner._concealed_bodies.pop(original, None)
                owner._blocked_opacity.pop(original, None)
        window.destroyed.connect(destroyed)
        self._destruction_observed.add(window)

    def _refresh_native_popups(self) -> None:
        if not self._native_windows:
            return
        # Native input methods can add a window after Qt's FocusIn event.
        # Stay within this thread. apply() checks PID and top-level ownership.
        old = self._native_results
        self._native_results = {hwnd: self._check_native_popup(hwnd) for hwnd in self.api.native_popups()}
        self._native_cloaked.intersection_update(self._native_results)
        if self._native_results != old:
            self.statusChanged.emit(self.status_text)

    @property
    def status_text(self) -> str:
        self._prune_destroyed()
        rows = [*self._results.values(), *self._native_results.values()]
        if self.enabled and not self._observer_ready:
            return "屏幕捕获保护：原生弹窗保护未确认，请重启应用后重试"
        for state in ("failed", "unsupported", "unverified", "applied", "disabled"):
            for row in rows:
                if row.state == state:
                    return row.text
        return "屏幕捕获保护：" + ("已开启" if self.enabled else "已关闭") + "，等待原生窗口"

    @property
    def needs_retry(self) -> bool:
        self._prune_destroyed()
        if self.enabled and not self._observer_ready:
            return True
        return any(row.state not in ("applied", "disabled")
                   for row in (*self._results.values(), *self._native_results.values()))

    def set_enabled(self, enabled: bool, *, force: bool = False) -> None:
        """Apply a committed preference to existing handles and future surfaces."""
        if type(enabled) is not bool:
            raise TypeError("capture protection preference must be boolean")
        self._prune_destroyed()
        if not force and enabled == self.enabled and not self.needs_retry:
            return
        self.enabled = enabled
        previous = list(self._results.items())
        self._results.clear()
        seen = set()
        app = self.parent()
        # Existing-only widget handles avoid resurrecting hidden/destroyed UI.
        for window in app.topLevelWidgets():
            if not isValid(window):
                continue
            hwnd = int(window.internalWinId())
            if hwnd and hwnd not in seen:
                seen.add(hwnd)
                self._protect(window, lambda hwnd=hwnd: hwnd)
        # A visible QWindow may have been created during another apply call.
        # Only query winId on a live surface. A hidden, destroyed QWindow
        # must not be recreated by a preference change.
        handles = {w: row.hwnd for w, row in previous if isValid(w) and isinstance(w, QWindow)}
        for window in app.topLevelWindows():
            if isValid(window) and window.isVisible():
                handles[window] = int(window.winId())
        for window, hwnd in handles.items():
            if isValid(window) and hwnd and hwnd not in seen:
                seen.add(hwnd)
                self._protect(window, lambda hwnd=hwnd: hwnd)
        self._refresh_native_popups()
        self.statusChanged.emit(self.status_text)

    def check_current(self, expected_enabled: bool) -> CaptureProtectionCheck:
        """Reapply/read back extant handles; never trust an old successful row."""
        if type(expected_enabled) is not bool:
            raise TypeError("capture protection preference must be boolean")
        self._prune_destroyed()
        if self._busy:
            return CaptureProtectionCheck(expected_enabled, False, 0, "CAPTURE-PROTECTION-BUSY")
        self.set_enabled(expected_enabled, force=True)
        self._prune_destroyed()
        rows = [*self._results.values(), *self._native_results.values()]
        count = len({row.hwnd for row in rows if row.hwnd})
        target = WDA_EXCLUDEFROMCAPTURE if expected_enabled else WDA_NONE
        state = "applied" if expected_enabled else "disabled"
        monitored = not expected_enabled or self._observer_ready
        confirmed = monitored and bool(self._results) and len(rows) <= 256 and all(
            type(row) is CaptureResult and row.hwnd > 0 and row.enabled is expected_enabled
            and row.state == state and row.affinity == target for row in rows)
        code = ("" if confirmed else "CAPTURE-PROTECTION-NO-WINDOW" if not self._results
            else "CAPTURE-PROTECTION-ENABLE-UNCONFIRMED" if expected_enabled
            else "CAPTURE-PROTECTION-DISABLE-UNCONFIRMED")
        return CaptureProtectionCheck(expected_enabled, confirmed, count, code)

    def prepare_sensitive_window(self, window: QWidget) -> bool:
        """Check this exact native handle before putting a sensitive window on screen."""
        if self._busy or not isValid(window) or not window.isWindow():
            return False
        self._sensitive_windows.add(window)
        if not self.enabled:
            self._guard_native_visibility(window)
            self._restore_sensitive_body(window)
            return True  # The user explicitly permits capture in this mode.
        self._protect(window, lambda: int(window.winId()))
        return self._sensitive_window_confirmed(window)

    def _sensitive_window_confirmed(self, window: QWidget) -> bool:
        result = self._results.get(window)
        return bool(isValid(window) and result is not None and result.hwnd > 0
                     and result.hwnd == int(window.internalWinId())
                    and result.enabled and result.state == "applied" and result.affinity == WDA_EXCLUDEFROMCAPTURE)

    def _conceal_sensitive_body(self, window: QWidget) -> None:
        # Qt can continue native Show after a widget hides itself in its Show
        # event. Remove the actual contents before checking the replacement
        # handle so any shell shown by that call has no sensitive controls.
        parked = self._concealed_bodies.setdefault(window, [])
        previous_count = len(parked)
        for child in window.children():
            if isinstance(child, QWidget) and not child.isWindow() and not child.isHidden():
                # Qt-owned controls may otherwise lose their Python wrapper
                # before a successful readback can restore their visibility.
                parked.append(child)
                child.hide()
        if len(parked) != previous_count and window.isVisible():
            window.repaint()

    def _restore_sensitive_body(self, window: QWidget) -> None:
        for child in self._concealed_bodies.pop(window, ()):
            if isValid(child) and child.parentWidget() is window:
                child.show()

    def _withdraw_unconfirmed_show(self, window: QWidget, *, reject_dialog=False) -> None:
        # One queued withdrawal per native handle, cancelled on successful
        # admission or a change of policy. Qt owns some selector wrappers.
        hwnd = int(window.internalWinId())
        pending = self._withdrawals.get(window)
        if pending is not None and pending[0] == hwnd and (pending[1] or not reject_dialog):
            return
        ticket = self._withdrawals[window] = (hwnd, reject_dialog)

        def withdraw():
            if not isValid(window) or self._withdrawals.get(window) is not ticket:
                return
            self._withdrawals.pop(window, None)
            if (hwnd == int(window.internalWinId()) and self.enabled
                    and not self._sensitive_window_confirmed(window)):
                if reject_dialog:
                    # Hidden native handles can be recreated after a completed dialog.
                    if not isinstance(window, QMessageBox) or window.isVisible():
                        window.reject()
                else:
                    window.hide()
                if not isValid(window):
                    return
                handle = window.windowHandle()
                if handle is not None and handle.isVisible():
                    handle.hide()

        QTimer.singleShot(0, window, withdraw)

    def _guard_native_visibility(self, window: QWidget) -> None:
        """Keep an unverified native surface out of the first painted frame."""
        if not self._native_windows or not isValid(window):
            return
        hwnd = int(window.internalWinId())
        if not self.enabled or self._sensitive_window_confirmed(window):
            self._withdrawals.pop(window, None)
            previous = self._blocked_opacity.pop(window, None)
            if previous is not None:
                if previous[3]:
                    window.setEnabled(True)
                window.setWindowOpacity(previous[1])
                if previous[0] == hwnd and previous[2]:
                    self.api.cloak(hwnd, False)
            return
        blocked = self._blocked_opacity.get(window)
        if blocked is None or blocked[0] != hwnd:
            opacity = window.windowOpacity() if blocked is None else blocked[1]
            # Qt can reset WS_EX_LAYERED when showing a menu for the first
            # time. Block the compositor as well as setting Qt opacity.
            cloak = getattr(self.api, "cloak", None)
            cloaked = bool(cloak and cloak(hwnd, True))
            # A queued button click is still possible before the queued rejection.
            restore_input = (isinstance(window, QMessageBox) and window.isEnabled()
                             if blocked is None else blocked[3])
            self._blocked_opacity[window] = (hwnd, opacity, cloaked, restore_input)
            if restore_input:
                window.setEnabled(False)
            window.setWindowOpacity(0.0)
        self._withdraw_unconfirmed_show(window, reject_dialog=isinstance(window, QDialog))

    def visibility_blocked(self, window: QWidget) -> bool:
        return self.enabled and window in self._blocked_opacity

    def _is_sensitive_selector_child(self, window: QWidget) -> bool:
        # Qt gives combo box and completion lists their own popup surfaces.
        if not isinstance(window, QDialog) and window.windowType() != Qt.WindowType.Popup:
            return False
        # QCompleter's Qt-owned view is parentless but retains its editor as
        # the focus proxy. Use it as the same ownership link.
        parent = window.parentWidget() or window.focusProxy()
        while parent is not None:
            if parent in self._sensitive_windows:
                return True
            parent = parent.parentWidget()
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if not isValid(watched):
            self._results.pop(watched, None)
            self._destruction_observed.discard(watched)
            self._concealed_bodies.pop(watched, None)
            return False
        kind = event.type()
        # Windows gives Qt tooltip shadows an extra, independently captured
        # SysShadow HWND. Request a shadowless surface before its first show,
        # also when first created with protection off and reused after a toggle.
        if (self._native_windows and kind == QEvent.Type.Polish and isinstance(watched, QWidget)
                and watched.windowType() in (Qt.WindowType.ToolTip, Qt.WindowType.Popup)):
            watched.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint, True)
        if self.enabled and kind == QEvent.Type.ToolTip and isinstance(watched, QWidget):
            # Qt renders path tooltips in a parentless window.
            ancestor = watched
            while ancestor is not None:
                if isinstance(ancestor, QFileDialog) and ancestor in self._sensitive_windows:
                    return True
                ancestor = ancestor.parentWidget()
        widget_surface = (kind in (QEvent.Type.Show, QEvent.Type.WinIdChange)
                          and isinstance(watched, QWidget) and watched.isWindow())
        if self._native_windows and (widget_surface or kind in (
                QEvent.Type.FocusIn, QEvent.Type.FocusOut, QEvent.Type.WindowActivate, QEvent.Type.InputMethod)):
            self._queue_native_refresh()
        selector_child = widget_surface and self._is_sensitive_selector_child(watched)
        if selector_child:
            self._sensitive_windows.add(watched)
            if kind == QEvent.Type.Show and self.enabled:
                # A reused selector window still needs its own current proof
                # every time Qt opens it to display paths or completion rows.
                self._results.pop(watched, None)
        reject_dialog = selector_child and isinstance(watched, QDialog)
        if self._busy and (not self._applying or watched in self._applying):
            if widget_surface and kind == QEvent.Type.Show:
                self._guard_native_visibility(watched)
            if self.enabled and selector_child and not self._sensitive_window_confirmed(watched):
                self._conceal_sensitive_body(watched)
                if kind == QEvent.Type.Show or watched.isVisible():
                    self._withdraw_unconfirmed_show(watched, reject_dialog=reject_dialog)
            return False
        if kind == QEvent.Type.PlatformSurface:
            if (
                event.surfaceEventType()
                == QPlatformSurfaceEvent.SurfaceEventType.SurfaceAboutToBeDestroyed
            ):
                self._results.pop(watched, None)
                for window in tuple(self._sensitive_windows):
                    if isValid(window) and window.windowHandle() is watched:
                        self._results.pop(window, None)
                        if self.enabled:
                            self._conceal_sensitive_body(window)
                return False
            if isinstance(watched, QWindow) and watched.isTopLevel():
                self._protect(watched, lambda: int(watched.winId()))
        # Qt can deliver child/style events before a QWidget constructor has
        # finished. Inspect native widget state only for completed lifecycle
        # notifications that can actually require an affinity update.
        elif widget_surface:
            if kind == QEvent.Type.Show:
                # The caller read back the exact new HWND before unveiling
                # this popup. Recheck if Qt produced a different handle.
                if (watched not in self._sensitive_windows or not self.enabled
                        or not self._sensitive_window_confirmed(watched)):
                    self._protect(watched, lambda: int(watched.winId()), defer_withdrawal=selector_child)
                self._guard_native_visibility(watched)
                if (isValid(watched) and self.enabled and watched in self._sensitive_windows
                        and not self._sensitive_window_confirmed(watched)):
                    self._withdraw_unconfirmed_show(watched, reject_dialog=reject_dialog)
            elif kind == QEvent.Type.WinIdChange:
                # winId() on a destroyed surface would create it again. The
                # existing-only Qt accessor returns zero instead of resurrecting
                # a window while its native handle is being retired.
                hwnd = int(watched.internalWinId())
                if watched in self._sensitive_windows:
                    self._results.pop(watched, None)
                    if self.enabled and not hwnd:
                        self._conceal_sensitive_body(watched)
                if hwnd:
                    self._protect(watched, lambda: hwnd, defer_withdrawal=selector_child)
                    if (selector_child and isValid(watched) and watched.isVisible() and self.enabled
                            and not self._sensitive_window_confirmed(watched)):
                        self._withdraw_unconfirmed_show(watched, reject_dialog=reject_dialog)
                else:
                    self._results.pop(watched, None)
        return False

    def _protect(self, window: QObject, get_handle, *, defer_withdrawal=False) -> None:
        if not isValid(window):
            self._results.pop(window, None)
            self._destruction_observed.discard(window)
            return
        if window in self._applying:
            return
        # A hidden message box never emits finished and blocks the next prompt.
        # Let the native guard conceal and reject it; preserve editable dialogs.
        if self._native_windows and isinstance(window, QMessageBox):
            defer_withdrawal = True
        self._applying.add(window)
        self._busy = True
        try:
            sensitive = window in self._sensitive_windows
            if (sensitive and self.enabled and not self._sensitive_window_confirmed(window)
                    and not (self._native_windows and window.isVisible() and window.internalWinId())):
                self._conceal_sensitive_body(window)
            hwnd = get_handle()
            if not hwnd or not isValid(window):
                return
            self._observe_destruction(window)
            result = self.api.apply(hwnd, self.enabled)
            # A synchronous native call can deliver Qt destruction callbacks.
            # Never reinsert a dead wrapper or query objectName on it.
            if not isValid(window):
                self._results.pop(window, None)
                self._destruction_observed.discard(window)
                return
            old = self._results.get(window)
            self._results[window] = result
            if isinstance(window, QMessageBox) and window.isVisible():
                self._guard_native_visibility(window)
            if sensitive:
                if not self.enabled or self._sensitive_window_confirmed(window):
                    self._restore_sensitive_body(window)
                else:
                    self._conceal_sensitive_body(window)
                    # QDialog::exec installs its event loop after Show returns.
                    if window.isVisible() and not defer_withdrawal:
                        window.hide()  # A live handle can be replaced after admission.
            if result != old:
                LOG.log(
                    logging.INFO if result.state in ("applied", "disabled") else logging.WARNING,
                    "capture_protection window=%s class=%s hwnd=%#x exclude=%s "
                    "affinity=%s state=%s error=%s windows_build=%s",
                    window.objectName(),
                    type(window).__name__,
                    hwnd,
                    self.enabled,
                    hex(result.affinity) if result.affinity is not None else "unknown",
                    result.state,
                    result.error_code,
                    result.build,
                )
                if self.sink is not None:
                    # Fixed identifiers and numeric Win32 facts only; never
                    # window titles, answer text, settings values or credentials.
                    self.sink.emit(
                        DiagnosticEvent(
                            name="window.capture_protection." + result.state,
                            stage=DiagnosticStage.PRESENTATION,
                            state=DiagnosticState.CONFIRMED
                            if result.state in ("applied", "disabled")
                            else DiagnosticState.FAILED,
                            level=DiagnosticLevel.INFO
                            if result.state in ("applied", "disabled")
                            else DiagnosticLevel.WARNING,
                            operation_id=f"{type(window).__name__}-hwnd-{hwnd:x}-build-{result.build}"
                            f"-affinity-{result.affinity}-error-{result.error_code}",
                        )
                    )
                self.statusChanged.emit(self.status_text)
        except (OSError, RuntimeError, AttributeError) as exc:
            LOG.exception(
                "capture_protection window=%s failed type=%s",
                type(window).__name__,
                type(exc).__name__,
            )
            if isValid(window):
                self._results[window] = CaptureResult(0, "failed", enabled=self.enabled)
                if isinstance(window, QMessageBox) and window.isVisible():
                    self._guard_native_visibility(window)
                if self.enabled and window in self._sensitive_windows:
                    self._conceal_sensitive_body(window)
                    if window.isVisible() and not defer_withdrawal:
                        window.hide()
                self.statusChanged.emit(self.status_text)
            else:
                self._results.pop(window, None)
                self._destruction_observed.discard(window)
        finally:
            self._applying.discard(window)
            self._busy = bool(self._applying)
        if isinstance(window, QWidget) and isValid(window) and (
                window.isVisible() or window in self._blocked_opacity):
            self._guard_native_visibility(window)
        elif (self._native_windows and isinstance(window, QWindow) and isValid(window)
              and not window.inherits("QWidgetWindow") and self.enabled):
            result = self._results.get(window)
            if not result or result.state != "applied" or result.affinity != WDA_EXCLUDEFROMCAPTURE:
                window.hide()


def install_capture_protection(app: QApplication, *, sink=None, enabled: bool | None = None) -> CaptureProtection:
    # Native shell dialogs may be owned by another process. Keep file dialogs
    # on Qt's supported in-process path so the same lifecycle policy covers them.
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    manager = getattr(app, "_capture_protection", None)
    if manager is None:
        manager = CaptureProtection(app, sink=sink)
        app._capture_protection = manager
    elif sink is not None:
        manager.sink = sink
    if enabled is not None:
        manager.set_enabled(enabled)
    return manager


def read_sensitive_selection(
    dialog: QDialog, read: Callable[[], _Selection],
    *, admit_popup: Callable[[QDialog], bool] | None, stop_requested: Callable[[], bool],
) -> _Selection | None:
    """Admit the selector's own window and read an accepted, still-live choice."""
    try:
        if stop_requested():
            return None
        if admit_popup is None:
            manager = getattr(QApplication.instance(), "_capture_protection", None)
            if manager is not None:
                admit_popup = manager.prepare_sensitive_window
        if admit_popup is not None and not admit_popup(dialog):
            return None
        if (stop_requested() or not isValid(dialog) or dialog.exec() != QDialog.DialogCode.Accepted
                or stop_requested() or not isValid(dialog)):
            return None
        return read()
    finally:
        if isValid(dialog):
            dialog.deleteLater()


def choose_sensitive_path(
    parent: QWidget, caption: str, mode: QFileDialog.FileMode,
    *, admit_popup: Callable[[QDialog], bool] | None, stop_requested: Callable[[], bool],
    name_filter: str = "", save_name: str = "", default_suffix: str = "", confirm_overwrite: bool = False,
) -> str:
    dialog = WorkAreaFileDialog(parent, caption)
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
    dialog.set_standard_sidebar()
    dialog.setFileMode(mode)
    if mode == QFileDialog.FileMode.Directory:
        dialog.setOption(QFileDialog.Option.ShowDirsOnly)
    if name_filter:
        dialog.setNameFilter(name_filter)
    if save_name:
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setOption(QFileDialog.Option.DontConfirmOverwrite, not confirm_overwrite)
        if default_suffix:
            dialog.setDefaultSuffix(default_suffix)
        dialog.selectFile(save_name)
    paths = read_sensitive_selection(dialog, dialog.selectedFiles,
                                     admit_popup=admit_popup, stop_requested=stop_requested)
    return paths[0] if paths else ""


class _CaptureStatusLabel(QLabel):
    """Own the global manager subscription with the dialog's Qt lifetime."""

    def __init__(self, manager, parent, button, *, compact=False):
        super().__init__(parent)
        self._manager = manager
        self._button = button
        self._compact = compact
        if compact:
            self.setObjectName("captureProtectionStatus")
        self.setWordWrap(True)
        button.toggled.connect(self.refresh_button)
        manager.statusChanged.connect(self.refresh_status)
        self.refresh_status(manager.status_text)

    @Slot()
    def refresh_button(self):
        button = self._button
        enabled = button.isChecked()
        action = "开启" if enabled else "关闭"
        title = f"窗口隐身：{action}"
        if self._compact:
            # A toggle can precede the settings commit or roll back without a native event.
            state = self.property("state") if enabled == self._manager.enabled else "warning"
            if state == "warning":
                title = f"隐身{action}未确认"
            refresh_widget_property(button, "state", state)
            button.setToolTip(self.toolTip())
            button.setAccessibleDescription(self.toolTip())
        button.setText(title)
        button.setAccessibleName(title)

    @Slot(str)
    def refresh_status(self, text):
        self.setText(text.removeprefix("屏幕捕获保护：").removeprefix("已关闭，") if self._compact else text)
        self.setToolTip(text)
        # Unknown/failed readback must never look like verified protection.
        if self._manager.needs_retry or "等待原生窗口" in text:
            state = "warning"
        else:
            state = "success" if self._manager.enabled else "danger"
        if self._compact:
            refresh_widget_property(self, "state", state)
        else:
            color = {"warning": "#9A6700", "success": "#237A45", "danger": "#B42318"}[state]
            self.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.refresh_button()


def add_capture_protection_controls(dialog, layout=None, *, compact=False):
    """Edit the preference; the settings transaction owns when it takes effect."""
    manager = install_capture_protection(QApplication.instance())
    checkbox = QPushButton(dialog)
    checkbox.setObjectName("captureProtectionEnabled")
    checkbox.setCheckable(True)
    checkbox.setStyleSheet("""
        QPushButton { background-color: #B42318; color: white;
            border: 2px solid #8F1C13; border-radius: 8px;
            padding: 4px 10px; font-weight: bold; }
        QPushButton:checked { background-color: #237A45; border-color: #185B32; }
        QPushButton[state="warning"] { background-color: #9A6700; border-color: #704A00; }
        QPushButton:disabled { background-color: #777777; border-color: #555555; }
    """)
    checkbox.setChecked(manager.enabled)
    if not compact:
        checkbox.setToolTip("点击切换开启／关闭；本机窗口仍正常显示。以下状态说明实际生效结果。")
    label = _CaptureStatusLabel(manager, dialog, checkbox, compact=compact)
    if layout is not None:
        layout.addWidget(checkbox)
        layout.addWidget(label, 1)
    return checkbox, label


def run_native_probe(output) -> int:
    """Explicit frozen/source diagnostic: test windows only, no app data/audio.

    This entry grants no session, provider, desktop-generation or meeting credit.
    It never sends WDA_NONE, including during teardown.
    """
    import json
    from pathlib import Path

    import PySide6
    from PySide6.QtWidgets import QDialog, QMainWindow, QMenu

    if sys.platform != "win32":
        raise RuntimeError("Windows native probe required")
    os.environ["QT_QPA_PLATFORM"] = "windows"
    app = QApplication([])
    manager = install_capture_protection(app)
    windows, rows = [], []
    try:
        for kind in (QMainWindow, QDialog, QMenu):
            window = kind()
            windows.append(window)
            window.setWindowTitle("屏幕捕获保护 · 本机检查")
            for phase in ("first_show", "recreated"):
                if phase == "recreated":
                    window.destroy()
                window.show()
                app.processEvents()
                hwnd, value = int(window.winId()), wintypes.DWORD()
                ctypes.set_last_error(0)
                success = bool(
                    manager.api.user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(value))
                )
                rows.append(
                    dict(
                        window=kind.__name__,
                        phase=phase,
                        hwnd=hwnd,
                        query_success=success,
                        affinity=value.value if success else None,
                        error=None if success else ctypes.get_last_error(),
                    )
                )
    finally:
        for window in reversed(windows):
            window.close()
            window.destroy()
        app.processEvents()
    passed = all(row["query_success"] and row["affinity"] == 0x11 for row in rows)
    result = dict(
        scope="NATIVE_TEST_WINDOWS_ONLY",
        passed=passed,
        frozen=bool(getattr(sys, "frozen", False)),
        windows_build=sys.getwindowsversion().build,
        framework=PySide6.__version__,
        observations=rows,
        meeting_receiver_verified=False,
        real_application_UI_verified=False,
        audio_opened=False,
        protection_disabled=False,
    )
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    return 0 if passed else 1
