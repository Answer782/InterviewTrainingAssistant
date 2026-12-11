"""Small Windows named-mutex guard for the resident desktop launcher.

The public ports are still checked as a second defence, but a port-only guard
is too late: two PyInstaller processes can both finish bootstrapping before
one of them observes the collision. The desktop admits one launcher before
resolving the data directory or allocating any service.
"""

from __future__ import annotations

import ctypes
import os
import uuid
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from typing import Iterator

DESKTOP_INSTANCE_MUTEX_NAME = r"Global\InterviewTrainingAssistant.Desktop"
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


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
        ("heap", ctypes.c_void_p), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
        ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
        ("image", wintypes.WCHAR * 260),
    ]


def _packaged_assistant_parents() -> dict[int, int]:
    """Find only processes with the shipped simplified executable basename."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_ProcessEntry),
    ]
    kernel.Process32FirstW.restype = kernel.Process32NextW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return {}
    try:
        result = {}
        entry = _ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        if kernel.Process32FirstW(snapshot, ctypes.byref(entry)):
            while True:
                if entry.image.casefold() == "interviewassistantsimplified.exe":
                    result[entry.pid] = entry.parent
                if not kernel.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
        return result
    finally:
        kernel.CloseHandle(snapshot)


def _process_image_path(pid: int) -> Path | None:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        length = wintypes.DWORD(len(buffer))
        if kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(length)):
            return Path(buffer.value)
        return None
    finally:
        kernel.CloseHandle(handle)


def _older_portable_instance_running() -> bool:
    """Recognise a running old portable guardian with a same-image child."""
    if os.name != "nt":
        return False
    processes = _packaged_assistant_parents()
    own_pid = os.getpid()
    for pid, parent in processes.items():
        if pid == own_pid or parent == own_pid or parent not in processes:
            continue
        # Fresh onedir contenders have no same-image worker yet. Older portable
        # guardians may have an isolated per-profile lock, so check their exact
        # shared executable and portable marker instead of the profile contents.
        image = _process_image_path(parent)
        if (image is not None and image == _process_image_path(pid)
                and any((root / "portable-mode.txt").is_file()
                        for root in (image.parent, image.parent / "_internal"))):
            return True
    return False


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


@contextmanager
def hold_desktop_launch() -> Iterator[bool]:
    """Admit one desktop across data profiles and retain the old entry locks."""
    held = []
    primary = None
    try:
        # Keep the legacy guards in the order used by the release quiescence
        # check. New builds also share a machine-wide guard across sessions.
        for name in (DESKTOP_INSTANCE_MUTEX_NAME, DIRECT_V200_MUTEX_NAME, STABLE_LAUNCHER_MUTEX_NAME):
            instance = WindowsSingleInstance(name)
            try:
                acquired = instance.acquire()
            except OSError as error:
                if name != DESKTOP_INSTANCE_MUTEX_NAME or getattr(error, "winerror", None) != 5:
                    raise
                # The default Windows ACL can block access to a machine-wide
                # object owned by a different signed-in user.
                acquired = False
            if not acquired:
                yield False
                return
            held.append(instance)
        yield not _older_portable_instance_running()
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup = None
        for instance in reversed(held):
            try:
                instance.release()
            except BaseException as error:
                if primary is not None:
                    primary.add_note(f"MUTEX-CLEANUP: {instance.name} ({type(error).__name__})")
                    for note in getattr(error, "__notes__", ()):
                        primary.add_note(note)
                elif cleanup is None:
                    cleanup = error
                else:
                    cleanup.add_note(f"MUTEX-CLEANUP: {instance.name} ({type(error).__name__})")
        if cleanup is not None:
            raise cleanup


__all__ = [
    "DESKTOP_INSTANCE_MUTEX_NAME",
    "DIRECT_V200_MUTEX_NAME",
    "ERROR_ALREADY_EXISTS",
    "QWEN_STANDBY_TRANSITION_MUTEX_NAME",
    "STABLE_LAUNCHER_MUTEX_NAME",
    "WindowsSingleInstance",
    "hold_desktop_launch",
]
