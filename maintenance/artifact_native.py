"""Windows identities and handle-bound deletion for maintenance-owned artifacts.

This module never follows reparse points and never deletes an arbitrary path.
The caller supplies an inventory approved by the artifact manager. All entries
are preflighted before the first disposition. Bounded raw handles revalidate
each original object and its ancestry immediately before handle-bound deletion.
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import time
from ctypes import wintypes
from pathlib import Path
from typing import Callable

from .artifact_schema import CleanupItem, InventoryEntry, ProcessIdentity


class NativeError(RuntimeError):
    def __init__(self, code: str, details: dict[str, object] | None = None):
        super().__init__(code)
        self.code, self.details = code, details or {}


class JobMemberQueryError(NativeError):
    """An owned Windows Job did not return a usable member snapshot."""


_JOB_MEMBER_CAPACITY = 4096


def query_job_process_ids(query: Callable[..., int], handle: int) -> tuple[int, ...]:
    """Accept one complete fresh PID list from the caller's original Job."""
    from interview_assistant.session.windows_job_release import (
        JobProcessIdQueryError,
        job_process_id_buffer,
        read_job_process_ids,
    )

    try:
        return read_job_process_ids(query, handle, job_process_id_buffer(_JOB_MEMBER_CAPACITY))
    except JobProcessIdQueryError as error:
        raise JobMemberQueryError(error.code, dict(error.details)) from error


def managed_test_job_name(manager_id: str, run_id: str) -> str:
    """Derive a unique owned Job name from validated manager/run identities."""
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value)
           for value in (manager_id, run_id)):
        raise NativeError("artifact_job_identity_invalid")
    return f"Local\\ITA-managed-test-{manager_id}-{run_id}"


def no_reparse(path: Path) -> None:
    """Check every existing ancestor, without resolving through a junction."""
    for part in reversed((path, *path.parents)):
        try:
            st = os.lstat(part)
        except FileNotFoundError:
            continue
        if st.st_mode & 0o170000 == 0o120000 or getattr(st, "st_file_attributes", 0) & 0x400:
            raise NativeError("artifact_reparse_point")


def file_identity(path: Path) -> list[int]:
    no_reparse(path)
    stat = os.stat(path, follow_symlinks=False)
    return [stat.st_dev, stat.st_ino]


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("usage", wintypes.DWORD),
        ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t),
        ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
        ("parent", wintypes.DWORD), ("priority", wintypes.LONG),
        ("flags", wintypes.DWORD), ("image", wintypes.WCHAR * 260),
    ]


class _UnicodeString(ctypes.Structure):
    _fields_ = [("length", wintypes.USHORT), ("maximum_length", wintypes.USHORT),
                ("buffer", ctypes.c_void_p)]


class _SystemProcessHeader(ctypes.Structure):
    # Documented SYSTEM_PROCESS_INFORMATION prefix. ImageName's pointer is
    # never dereferenced; only entry offsets, PID and CreateTime are needed.
    _fields_ = [
        ("next_offset", wintypes.ULONG), ("threads", wintypes.ULONG),
        ("private_working_set", ctypes.c_int64), ("hard_faults", wintypes.ULONG),
        ("thread_high_watermark", wintypes.ULONG), ("cycles", ctypes.c_uint64),
        ("created", ctypes.c_int64), ("user_time", ctypes.c_int64),
        ("kernel_time", ctypes.c_int64), ("image", _UnicodeString),
        ("priority", wintypes.LONG), ("pid", ctypes.c_void_p),
        ("parent", ctypes.c_void_p),
    ]


def _snapshot_process_creation(pid: int) -> str | None:
    """Read a complete bounded native snapshot for an inaccessible live PID.

    This resolves PID reuse without assuming that a currently inaccessible
    process is the old child. Failure, malformed or incomplete snapshots cannot
    supply an identity. It does not grant kill or cleanup permission by PID.
    """
    native = ctypes.WinDLL("ntdll", use_last_error=True)
    query = native.NtQuerySystemInformation
    query.argtypes = [wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG,
                      ctypes.POINTER(wintypes.ULONG)]
    query.restype = wintypes.LONG
    size = 1024 * 1024
    for _ in range(8):
        buffer = ctypes.create_string_buffer(size)
        required = wintypes.ULONG()
        status = int(query(5, buffer, size, ctypes.byref(required))) & 0xFFFFFFFF
        if status == 0xC0000004:  # STATUS_INFO_LENGTH_MISMATCH
            size = max(size * 2, int(required.value))
            if size > 16 * 1024 * 1024:
                return None
            continue
        if status != 0 or not ctypes.sizeof(_SystemProcessHeader) <= required.value <= size:
            return None
        offset, result = 0, None
        seen: set[int] = set()
        for _ in range(100000):
            if offset + ctypes.sizeof(_SystemProcessHeader) > required.value:
                return None
            entry = _SystemProcessHeader.from_buffer(buffer, offset)
            current_pid = int(entry.pid or 0)
            if current_pid in seen:
                return None
            seen.add(current_pid)
            if current_pid == pid and entry.created > 0:
                result = str(entry.created)
            if entry.next_offset == 0:
                # Our querying process must appear in a complete activity
                # snapshot. A truncated/empty successful reply is not proof.
                return result if os.getpid() in seen else None
            if (entry.next_offset < ctypes.sizeof(_SystemProcessHeader)
                    or entry.next_offset % ctypes.sizeof(ctypes.c_void_p)):
                return None
            offset += entry.next_offset
        return None
    return None


def _active_process_present(pid: int) -> bool | None:
    """Independent, complete Windows process snapshot; never infer absence.

    A terminated process object can still reject OpenProcess with access denied
    while another process retains its handle. Only a successfully exhausted
    activity snapshot can prove the PID absent. A present but inaccessible PID
    remains unknown; it never inherits another process's creation identity.
    """
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
    kernel.Process32FirstW.restype = wintypes.BOOL
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
    kernel.Process32NextW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if not handle or handle == ctypes.c_void_p(-1).value:
        return None
    try:
        entry = _ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        if not kernel.Process32FirstW(handle, ctypes.byref(entry)):
            return None
        seen: set[int] = set()
        for _ in range(100000):
            if entry.size != ctypes.sizeof(entry) or entry.pid in seen:
                return None
            seen.add(entry.pid)
            if entry.pid == pid:
                return True
            if not kernel.Process32NextW(handle, ctypes.byref(entry)):
                return False if ctypes.get_last_error() == 18 else None  # ERROR_NO_MORE_FILES
        return None
    finally:
        kernel.CloseHandle(handle)


def valid_windows_pid(pid: int) -> bool:
    return isinstance(pid, int) and not isinstance(pid, bool) and 0 < pid <= 0xFFFFFFFF


def process_identity(pid: int) -> ProcessIdentity:
    """Creation identity or independently proved absence; uncertainty blocks."""
    # OpenProcess accepts a DWORD. Never let the native conversion change the
    # PID whose creation time we are about to use as ownership evidence.
    if not valid_windows_pid(pid):
        raise NativeError("artifact_process_id_invalid")
    if os.name != "nt":
        raise NativeError("artifact_windows_required")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    handle = kernel.OpenProcess(0x1000 | 0x100000, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        presence = _active_process_present(pid) if error == 5 else None
        if presence is True:
            snapshot_created = _snapshot_process_creation(pid)
            if snapshot_created is not None:
                return {"pid": pid, "created": snapshot_created, "state": "alive"}
        absent = error == 5 and presence is False
        return {"pid": pid, "created": None, "state": "dead" if error == 87 or absent else "unknown"}
    try:
        stamps = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(s) for s in stamps)):
            return {"pid": pid, "created": None, "state": "unknown"}
        created = (stamps[0].dwHighDateTime << 32) | stamps[0].dwLowDateTime
        wait = kernel.WaitForSingleObject(handle, 0)
        return {"pid": pid, "created": str(created), "state": "alive" if wait == 258 else "dead" if wait == 0 else "unknown"}
    finally:
        kernel.CloseHandle(handle)


def owner_state(identity: ProcessIdentity) -> str:
    # Keep historical records readable while withholding exit and cleanup
    # credit for any PID that was never a valid Windows process identity.
    if not valid_windows_pid(identity["pid"]):
        return "unknown"
    now = process_identity(identity["pid"])
    if now["state"] == "unknown":
        return "unknown"
    if now["state"] == "dead":
        return "dead"
    # A historical PID without its creation time cannot distinguish the
    # original live process from a later process that reused the PID.
    if now["created"] is None or identity["created"] is None:
        return "unknown"
    if now["created"] != identity["created"]:
        return "dead"
    return "alive"


class FileLock:
    """An OS-owned byte lock; process exit releases it even without a receipt."""

    def __init__(self, path: Path, timeout: float = 10.0, *, phase: str = "acquire",
                 require_existing: bool = False):
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 0 <= timeout <= 86400):
            raise NativeError("artifact_lock_timeout_invalid")
        if not isinstance(phase, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,95}", phase):
            raise NativeError("artifact_lock_phase_invalid")
        if not isinstance(require_existing, bool):
            raise NativeError("artifact_lock_existing_mode_invalid")
        self.path, self.timeout, self.phase = Path(path), timeout, phase
        self.require_existing = require_existing
        self.fd: int | None = None
        self._open_unconfirmed = False
        self._close_unconfirmed = False

    def _busy_details(self, fd: int, started: float) -> dict[str, object]:
        # Diagnostic observations never grant inventory, ownership or deletion
        # authority. A stale manifest owner cannot stand in for an OS holder.
        waiter: ProcessIdentity = {"pid": os.getpid(), "created": None, "state": "unknown"}
        try:
            waiter = process_identity(os.getpid())
        except (OSError, RuntimeError, ValueError):
            pass
        lock_identity: list[int] | None = None
        try:
            info = os.fstat(fd)
            lock_identity = [info.st_dev, info.st_ino]
        except OSError:
            pass
        path = str(self.path.absolute())
        return {"schema": 1, "lock_path": path[:4096], "path_truncated": len(path) > 4096,
                "lock_name": self.path.name[:128], "lock_identity": lock_identity,
                "phase": self.phase, "timeout_seconds": self.timeout,
                "wait_seconds": max(0.0, time.monotonic() - started), "waiter": waiter,
                "holder": None, "holder_status": "not_observed"}

    def acquire(self) -> FileLock:
        if self._close_unconfirmed:
            raise NativeError("artifact_lock_close_unconfirmed")
        if self._open_unconfirmed:
            raise NativeError("artifact_lock_open_unconfirmed")
        if self.fd is not None:
            raise NativeError("artifact_lock_already_acquired")
        if os.name != "nt":
            raise NativeError("artifact_windows_required")
        import msvcrt

        no_reparse(self.path)
        # A bound installer lock must not adopt a newly created same-name file
        # after deletion. Existing manager/lease locks keep their creation mode.
        flags = os.O_RDWR | os.O_BINARY | (0 if self.require_existing else os.O_CREAT)
        try:
            self._open_unconfirmed = True
            try:
                self.fd = os.open(self.path, flags, 0o600)
            except OSError:
                self._open_unconfirmed = False
                raise
            self._open_unconfirmed = False
            fd = self.fd
            started = time.monotonic()
            deadline = started + self.timeout
            if os.fstat(fd).st_size == 0:
                if self.require_existing:
                    raise NativeError("artifact_lock_existing_empty")
                os.write(fd, b"\0")
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return self
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise NativeError("artifact_lock_busy", self._busy_details(fd, started)) from exc
                    time.sleep(0.02)
        except BaseException as acquisition_error:
            self._close_preserving(acquisition_error)
            raise

    def close(self) -> None:
        if self._close_unconfirmed:
            raise NativeError("artifact_lock_close_unconfirmed")
        if self._open_unconfirmed and self.fd is None:
            raise NativeError("artifact_lock_open_unconfirmed")
        if self.fd is not None:
            # Once close is attempted, the CRT may reuse the descriptor even
            # if its result is lost. Only a successful return clears the
            # unconfirmed state. Future owners never acquire this number from us.
            fd = self.fd
            self._close_unconfirmed = True
            self.fd = None
            os.close(fd)
            self._open_unconfirmed = False
            self._close_unconfirmed = False

    @property
    def release_confirmed(self) -> bool:
        return self.fd is None and not (self._close_unconfirmed or self._open_unconfirmed)

    def _close_preserving(self, primary: BaseException | None) -> None:
        try:
            self.close()
        except BaseException as close_error:
            if primary is None:
                raise
            BaseException.add_note(primary, f"artifact_lock_close_failed: {type(close_error).__name__}")

    def __enter__(self) -> FileLock:
        return self.acquire()

    def __exit__(self, _error_type: object, error: BaseException | None, _traceback: object) -> None:
        self._close_preserving(error)


def lock_available(path: Path) -> bool:
    try:
        with FileLock(path, timeout=0):
            return True
    except NativeError as exc:
        if exc.code == "artifact_lock_busy":
            return False
        raise


class _Info(ctypes.Structure):
    _fields_ = [
        ("attrs", wintypes.DWORD), ("created", wintypes.FILETIME),
        ("accessed", wintypes.FILETIME), ("modified", wintypes.FILETIME),
        ("volume", wintypes.DWORD), ("size_hi", wintypes.DWORD),
        ("size_lo", wintypes.DWORD), ("links", wintypes.DWORD),
        ("index_hi", wintypes.DWORD), ("index_lo", wintypes.DWORD),
    ]


def delete_inventory(root: Path, entries: list[InventoryEntry], *, resume: bool = False,
                     reference_paths: tuple[Path, ...] = (),
                     protection_check: Callable[[], bool] | None = None) -> CleanupItem:
    """Use bounded raw handles while preserving the caller's original plan authority."""
    from .artifact_delete import delete_bounded_inventory

    return delete_bounded_inventory(root, entries, resume=resume, reference_paths=reference_paths,
                                    protection_check=protection_check)
