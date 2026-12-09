"""Small Windows named-mutex guard for the resident desktop launcher.

The public ports are still checked as a second defence, but a port-only guard
is too late: two PyInstaller processes can both finish bootstrapping before
one of them observes the collision.  This module keeps the ownership decision
at process entry and never enumerates or terminates unrelated processes.
"""

from __future__ import annotations

import ctypes
import os
import uuid
from ctypes import wintypes

STABLE_LAUNCHER_MUTEX_NAME = r"Local\InterviewTrainingAssistant.StableLauncher"
# The direct v2.0 build has no resident launcher to provide the process
# boundary.  It therefore owns a separate entry-point mutex for the complete
# lifetime of the visible GUI.  Keeping this name distinct is important: a
# stable-launcher build and a direct build use different ownership graphs and
# must not accidentally release each other's guard.
DIRECT_V200_MUTEX_NAME = r"Local\InterviewTrainingAssistant.DirectV200"
# Shared by the direct GUI process and its independent Qwen standby process.
# A standby expiry holds this mutex while it proves an exact full stop; a new
# GUI waits for that result before it can attach to the service.
QWEN_STANDBY_TRANSITION_MUTEX_NAME = r"Local\InterviewTrainingAssistant.QwenStandbyTransition"
ERROR_ALREADY_EXISTS = 183


def _native_error(stage: str) -> OSError:
    code = ctypes.get_last_error()
    error = ctypes.WinError(code)
    error.add_note(f"{stage} ({code})")
    return error


class WindowsSingleInstance:
    """Own one named mutex for the lifetime of a launcher process."""

    def __init__(self, name: str = STABLE_LAUNCHER_MUTEX_NAME) -> None:
        self.name = str(name)
        self._handle: wintypes.HANDLE | None = None
        self.acquired = False
        self._kernel32 = None
        self._acquisition_unconfirmed = False
        self._release_unconfirmed = False
        self._close_unconfirmed = False
        self.generation: str | None = None

    def acquire(self) -> bool:
        if self._acquisition_unconfirmed:
            self.release()
        if self.acquired:
            return True
        if self._handle is not None or self._release_unconfirmed or self._close_unconfirmed:
            self.release()  # Clear a retained acquisition or report its uncertain retirement.
        if os.name != "nt":
            self.acquired = True
            self.generation = uuid.uuid4().hex
            return True

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
        kernel32.ReleaseMutex.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32 = kernel32
        try:
            # Keep the returned handle even if ownership has not yet been
            # classified. A temporary handle to another owner must only close.
            self._acquisition_unconfirmed = True
            self._handle = kernel32.CreateMutexW(None, True, self.name)
            if not self._handle:
                self._handle = None
                self._acquisition_unconfirmed = False
                raise ctypes.WinError(ctypes.get_last_error())
            error = ctypes.get_last_error()
            self.acquired = error != ERROR_ALREADY_EXISTS
            self._acquisition_unconfirmed = False
            if self.acquired:
                self.generation = uuid.uuid4().hex
        except BaseException as primary:
            try:
                self.release()
            except BaseException as cleanup_error:
                BaseException.add_note(primary, f"MUTEX-ACQUIRE-CLEANUP: {type(cleanup_error).__name__}")
            if self._acquisition_unconfirmed:
                BaseException.add_note(primary, "MUTEX-ACQUISITION-UNCONFIRMED")
            raise
        if error == ERROR_ALREADY_EXISTS:
            self._close_handle()
            return False
        return True

    def release(self) -> None:
        acquired = self._handle is not None and self.acquired
        release_error = None
        if self._acquisition_unconfirmed:
            release_error = OSError("MUTEX-ACQUISITION-UNCONFIRMED")
        elif self._release_unconfirmed:
            release_error = OSError("MUTEX-RELEASE-UNCONFIRMED")
        if acquired:
            self._release_unconfirmed = True
        self.acquired = False
        self.generation = None
        if acquired:
            try:
                if not self._kernel32.ReleaseMutex(self._handle):
                    raise _native_error("MUTEX-RELEASE")
                self._release_unconfirmed = False
            except BaseException as error:
                release_error = error
        try:
            self._close_handle()
        except BaseException as close_error:
            if release_error is None:
                raise
            for note in getattr(close_error, "__notes__", ("MUTEX-HANDLE-CLOSE-UNCONFIRMED",)):
                BaseException.add_note(release_error, note)
            raise release_error from close_error
        if release_error is not None:
            raise release_error

    def _close_handle(self) -> None:
        if self._handle is None:
            if self._close_unconfirmed:
                raise OSError("MUTEX-HANDLE-CLOSE-UNCONFIRMED")
            return
        # Detach the executable close operation before crossing the native
        # boundary. A later destructor can only observe uncertainty.
        handle, kernel32 = self._handle, self._kernel32
        self._close_unconfirmed = True
        self._handle = None
        self._kernel32 = None
        if not kernel32.CloseHandle(handle):
            raise _native_error("MUTEX-HANDLE-CLOSE")
        self._close_unconfirmed = False

    close = release

    def __enter__(self) -> "WindowsSingleInstance":
        if not self.acquire():
            raise RuntimeError("launcher_instance_already_exists")
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except BaseException:
            # Destructors must never mask the real launcher exit path.
            pass


__all__ = [
    "DIRECT_V200_MUTEX_NAME",
    "ERROR_ALREADY_EXISTS",
    "QWEN_STANDBY_TRANSITION_MUTEX_NAME",
    "STABLE_LAUNCHER_MUTEX_NAME",
    "WindowsSingleInstance",
]
