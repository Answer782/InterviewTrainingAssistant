"""Wait for the original Job members after explicit Job termination."""
from __future__ import annotations

import ctypes
import time
from collections.abc import Callable
from contextlib import contextmanager
from ctypes import wintypes
from functools import lru_cache

_MAX_MEMBERS = 64
_MEMBER_QUERY_ATTEMPTS = 8
_ERROR_MORE_DATA = 234
_WAIT_OBJECT_0 = 0
_WAIT_TIMEOUT = 258


@contextmanager
def receive_winapi_handles(pending: set[str], name: str):
    """Track a _winapi result until the original owner can retain its handles."""
    pending.add(name)
    try:
        yield
    except OSError:
        # These _winapi calls report a definite Win32 rejection with OSError.
        pending.discard(name)
        raise
    else:
        pending.discard(name)


class JobAccounting(ctypes.Structure):
    _fields_ = [("times", ctypes.c_int64 * 4), ("faults", wintypes.DWORD),
                ("total", wintypes.DWORD), ("active", wintypes.DWORD),
                ("terminated", wintypes.DWORD)]


class _JobProcessIdBuffer(ctypes.Structure):
    assigned: int
    count: int
    pids: ctypes.Array[ctypes.c_size_t]


@lru_cache(maxsize=2)
def job_process_id_buffer(capacity: int) -> type[_JobProcessIdBuffer]:
    class Buffer(_JobProcessIdBuffer):
        _fields_ = [("assigned", wintypes.DWORD), ("count", wintypes.DWORD),
                    ("pids", ctypes.c_size_t * capacity)]

    return Buffer


_JobProcessIds = job_process_id_buffer(_MAX_MEMBERS)


class JobProcessIdQueryError(RuntimeError):
    def __init__(self, code: str, details: dict[str, int]):
        super().__init__(code)
        self.code = code
        self.details = details


def read_job_process_ids(
    query: Callable[..., int], job: int, buffer: type[_JobProcessIdBuffer], *,
    on_incomplete: Callable[[int, int, int], None] | None = None,
) -> tuple[int, ...]:
    """Return one complete fresh snapshot from the original Job handle."""
    for attempt in range(1, _MEMBER_QUERY_ATTEMPTS + 1):
        members = buffer()
        ctypes.set_last_error(0)
        success = query(job, 3, ctypes.byref(members), ctypes.sizeof(members), None)
        winerror = 0 if success else ctypes.get_last_error()
        assigned, listed = members.assigned, members.count
        details = {"assigned": assigned, "listed": listed, "attempts": attempt, "winerror": winerror}
        if (success or winerror == _ERROR_MORE_DATA) and assigned > len(members.pids):
            raise JobProcessIdQueryError("job_members_over_limit", details)
        if not success:
            raise JobProcessIdQueryError("job_members_unavailable", details)
        if listed > assigned:
            raise JobProcessIdQueryError("job_members_unconfirmed", details)
        pids = tuple(members.pids[:listed])
        if len(set(pids)) != listed or any(not 0 < pid <= 0xFFFFFFFF for pid in pids):
            raise JobProcessIdQueryError("job_members_unconfirmed", details)
        if listed == assigned:
            return pids
        # Exiting members can disappear between the kernel's two counts.
        # Discard this vector and let the caller recheck any extra identity proof.
        if on_incomplete is not None:
            on_incomplete(attempt, assigned, listed)
        if attempt < _MEMBER_QUERY_ATTEMPTS:
            time.sleep(0.005)
    raise JobProcessIdQueryError("job_members_unconfirmed", details)


def read_job_accounting(api, job):
    state = JobAccounting()
    if job and not api.QueryInformationJobObject(job, 1, ctypes.byref(state), ctypes.sizeof(state), None):
        raise ctypes.WinError(ctypes.get_last_error())
    return state


def close_handle(api, handle):
    if not api.CloseHandle(handle):
        raise ctypes.WinError(ctypes.get_last_error())


class JobMemberHandles:
    """Retain verified original descendants before the first forced exit.

    The caller independently waits on its original root process handle and
    queries its Job accounting. Serialize these operations with termination
    and close so an observer never waits on a retired handle number.
    """

    def __init__(self, api):
        self.api = api
        self.handles: dict[int, int] = {}
        self._observed = False
        self._total: int | None = None
        self.unconfirmed = False
        self.close_unconfirmed = False

    def observe(self, job, root_pid):
        if self._observed:
            return
        self.unconfirmed = True
        self._observed = True
        state = read_job_accounting(self.api, job)
        self._total = state.total
        if not state.active:
            self.unconfirmed = False
            return

        try:
            pids = read_job_process_ids(self.api.QueryInformationJobObject, job, _JobProcessIds)
        except JobProcessIdQueryError as error:
            if error.code == "job_members_unavailable" or error.details["winerror"]:
                raise ctypes.WinError(error.details["winerror"]) from error
            raise RuntimeError("session_job_members_unconfirmed") from error

        all_verified = True
        for pid in sorted(pid for pid in pids if pid != root_pid):
            if not self._observe_member(job, pid):
                all_verified = False
        after = read_job_accounting(self.api, job)
        # A process spawned between samples may have escaped the enumeration.
        if all_verified and self._total == after.total and len(pids) >= after.active:
            self.unconfirmed = False

    def _observe_member(self, job, pid):
        handle = self.api.OpenProcess(0x100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
        if not handle:
            # Windows cannot free the original PID while its process still runs.
            return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER
        try:
            member = wintypes.BOOL()
            if self.api.IsProcessInJob(handle, job, ctypes.byref(member)) and member.value:
                self.handles[pid] = handle
                return True
            return self.api.WaitForSingleObject(handle, 0) == _WAIT_OBJECT_0
        finally:
            if pid not in self.handles:
                try:
                    self._close_member(handle)
                except OSError:
                    pass  # Keep the uncertainty and still observe independent members.

    def alive(self, state):
        if self._total is not None and self._total != state.total:
            self.unconfirmed = True
        if state.active:
            return True
        for handle in self.handles.values():
            wait = self.api.WaitForSingleObject(handle, 0)
            if wait == _WAIT_TIMEOUT:
                return True
            if wait != _WAIT_OBJECT_0:
                raise ctypes.WinError(ctypes.get_last_error())
        if self.unconfirmed:
            raise RuntimeError("session_job_members_unconfirmed")
        return False

    def close(self):
        failure = None
        for pid, handle in tuple(self.handles.items()):
            try:
                self._close_member(handle, pid=pid)
            except BaseException as error:
                if failure is None or (isinstance(failure, Exception) and not isinstance(error, Exception)):
                    failure = error
        if failure is not None:
            raise failure
        if self.close_unconfirmed:
            raise RuntimeError("session_job_member_close_unconfirmed")

    def _close_member(self, handle, *, pid=None):
        already_unconfirmed = self.close_unconfirmed
        self.close_unconfirmed = True
        if pid is not None:
            # Retire before calling native code. Its result can be interrupted.
            del self.handles[pid]
        close_handle(self.api, handle)
        self.close_unconfirmed = already_unconfirmed
