"""One Windows session process, its descendants, STOP event and mobile ports.

The desktop owns this adapter. Business code starts only after Job assignment;
STOP never waits for a pipe reader. No process-name lookup or global kill exists.
"""
from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import socket
from ctypes import wintypes
from uuid import uuid4

from .windows_job_release import JobMemberHandles, close_handle, read_job_accounting


def _kernel():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, args, result in (
        ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
        ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        ("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p], wintypes.BOOL),
        ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
        ("IsProcessInJob", [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)], wintypes.BOOL),
        ("CreateEventW", [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
        ("OpenEventW", [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
        ("SetEvent", [wintypes.HANDLE], wintypes.BOOL),
        ("WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
        ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
    ):
        function = getattr(api, name)
        function.argtypes, function.restype = args, result
    return api


class NativeEvent:
    """Picklable manual-reset kernel event; SetEvent has no child-held lock."""

    def __init__(self):
        self.name = "Local\\ITA-session-event-" + uuid4().hex
        self.api = _kernel()
        self._close_unconfirmed = False
        self.handle = self.api.CreateEventW(None, True, False, self.name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def __getstate__(self):
        return self.name

    def __setstate__(self, name):
        self.name, self.api = name, _kernel()
        self._close_unconfirmed = False
        self.handle = self.api.OpenEventW(0x100002, False, name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def set(self):
        if self._close_unconfirmed or self.handle is None:
            raise RuntimeError("session_event_closed")
        if not self.api.SetEvent(self.handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def wait(self, timeout=None):
        if self._close_unconfirmed or self.handle is None:
            raise RuntimeError("session_event_closed")
        result = self.api.WaitForSingleObject(self.handle, 0xFFFFFFFF if timeout is None else max(0, int(timeout * 1000)))
        if result not in (0, 258):
            raise ctypes.WinError(ctypes.get_last_error())
        return result == 0

    def is_set(self):
        return self.wait(0)

    def close(self):
        if self._close_unconfirmed:
            raise RuntimeError("session_event_close_unconfirmed")
        if self.handle:
            self._close_unconfirmed = True
            handle, self.handle = self.handle, None
            close_handle(self.api, handle)
            self._close_unconfirmed = False


class _BasicLimits(ctypes.Structure):
    _fields_ = [("user", ctypes.c_int64), ("job_user", ctypes.c_int64),
                ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
                ("max_ws", ctypes.c_size_t), ("active_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD)]


class _Limits(ctypes.Structure):
    _fields_ = [("basic", _BasicLimits), ("io", ctypes.c_uint64 * 6),
                ("memory", ctypes.c_size_t * 4)]


class _ChildPipe:
    def __init__(self, connection):
        self.connection = connection

    def __reduce__(self):
        from multiprocessing.connection import PipeConnection
        from multiprocessing.context import get_spawning_popen

        # Python 3.11's default reducer parks a duplicate in the parent until
        # the child steals it. Killing before unpickle leaks that parked handle.
        # Duplicate straight into our exact spawned child instead.
        handle = get_spawning_popen().duplicate_for_child(self.connection.fileno())
        return PipeConnection, (handle,)


def _child_main(gate, stop_event, connection, target, args):
    try:
        # A failed/crashed parent cannot leave business code outside its Job.
        if gate.wait(15):
            target(stop_event, connection, *args)
    finally:
        connection.close()
        stop_event.close()
        gate.close()


class ProcessSpawnRollbackPending(RuntimeError):
    """A failed spawn still owns resources that the caller must retain."""

    def __init__(self, owner, force):
        super().__init__("PROCESS-START-CLEANUP")
        self.owner, self.force = owner, force


class ProcessOwner:
    """Physical resource adapter for SessionProcessLifecycle's four methods.

    ``connection`` is the parent's duplex endpoint. The target receives
    ``(stop_event, child_connection, *args)``. Call ``track_port`` with actual
    listener endpoints reported by the child, including wildcard bind hosts.
    """

    def __init__(self, target, args=(), *, ports=()):
        if os.name != "nt":
            raise RuntimeError("session_process_requires_windows")
        self.api = _kernel()
        self._job = self.stop_event = self._gate = self.connection = self.process = None
        self._child_connection = self.pid = None
        self._assigned = self._process_released = self._process_closed = False
        self._unconfirmed_handles = set()
        self._job_members = JobMemberHandles(self.api)
        self._closed = False
        self._exit_code = None
        self._ports = []
        self.release_status = ("unchecked", "unchecked")
        for host, port in ports:
            self.track_port(host, port)
        try:
            self._job = self.api.CreateJobObjectW(None, None)
            if not self._job:
                raise ctypes.WinError(ctypes.get_last_error())
            limits = _Limits()
            limits.basic.flags = 0x2000  # KILL_ON_JOB_CLOSE; descendants cannot break away.
            if not self.api.SetInformationJobObject(self._job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            self.stop_event = NativeEvent()
            self._gate = NativeEvent()
            context = mp.get_context("spawn")
            self.connection, self._child_connection = context.Pipe()
            self.process = context.Process(target=_child_main, args=(
                self._gate, self.stop_event, _ChildPipe(self._child_connection), target, args))
            self.process.start()
            self.pid = self.process.pid
            self._close_pipe("_child_connection")
            if not self.api.AssignProcessToJobObject(self._job, self.process.sentinel):
                raise ctypes.WinError(ctypes.get_last_error())
            self._assigned = True
            self._gate.set()
        except BaseException as start_error:
            self.pid = self.process.pid if self.process is not None else None
            force = "not_needed"
            try:
                if self._process_tree_alive():
                    force = "failed"
                    self.terminate()
                    force = "sent"
                    if self.pid is not None:
                        self.process.join(1)
            except BaseException:
                # The close check still has to run when termination was rejected.
                pass
            try:
                self.close()
            except BaseException as close_error:
                pending = ProcessSpawnRollbackPending(self, force)
                pending.add_note(type(close_error).__name__)
                raise pending from start_error
            raise

    def request_stop(self):
        if not self._closed and self.stop_event is not None:
            self.stop_event.set()

    def track_port(self, host, port):
        if port == 0:
            raise ValueError("track the actual bound port, not the allocation request")
        endpoint = (host, port)
        if endpoint not in self._ports:
            self._ports.append(endpoint)

    @property
    def exit_code(self) -> int | None:
        """Read the original process handle, or the last value captured before close."""
        if self._process_released or self.pid is None:
            return self._exit_code
        return self.process.exitcode

    def _accounting(self):
        return read_job_accounting(self.api, self._job)

    def _process_tree_alive(self):
        if self.pid is not None and not self._process_released and self.process.is_alive():
            return True
        return self._assigned and self._job is not None and self._job_members.alive(self._accounting())

    def released(self):
        if self._closed:
            return True
        self.release_status = ("unchecked", "unchecked")
        if self._process_tree_alive():
            self.release_status = ("busy", "unchecked")
            return False
        self.release_status = ("released", "unchecked")
        for host, port in self._ports:
            family = socket.AF_INET6 if ":" in host else socket.AF_INET
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                try:
                    probe.bind((host, port))
                except OSError:
                    self.release_status = ("released", "busy")
                    return False
        self.release_status = ("released", "released" if self._ports else "not_tracked")
        return True

    def terminate(self):
        if self._closed:
            return
        if self._assigned and self._job:
            try:
                self._job_members.observe(self._job, self.pid)
            except (OSError, RuntimeError):
                pass  # Still terminate the original Job. Release evidence remains unconfirmed.
            if not self.api.TerminateJobObject(self._job, 1):
                raise ctypes.WinError(ctypes.get_last_error())
        elif self.pid is not None and not self._process_released and self.process.is_alive():
            # Before assignment only this exact child handle can be terminated.
            self.process.terminate()

    def close(self):
        if self._closed:
            return
        if not self.released():
            raise RuntimeError("session_process_resources_still_open")
        failure = None
        closes = [lambda: self._close_pipe("_child_connection"), lambda: self._close_pipe("connection")]
        closes.extend(event.close for event in (self.stop_event, self._gate) if event is not None)
        for close in (*closes, self._close_job, self._close_process, self._job_members.close):
            try:
                close()
            except BaseException as error:
                if failure is None or (isinstance(failure, Exception) and not isinstance(error, Exception)):
                    failure = error
        if failure is not None:
            raise failure
        self._closed = True

    def _close_pipe(self, name):
        connection = getattr(self, name)
        if connection is None:
            return
        if name in self._unconfirmed_handles:
            raise RuntimeError("process_pipe_close_unconfirmed")
        try:
            connection.close()
        except BaseException:
            # CPython also retires the HANDLE when an interrupted close raises.
            if connection.closed:
                self._unconfirmed_handles.add(name)
            raise

    def _close_job(self):
        if "job" in self._unconfirmed_handles:
            raise RuntimeError("session_job_close_unconfirmed")
        if self._job:
            self._unconfirmed_handles.add("job")
            handle, self._job = self._job, None
            close_handle(self.api, handle)
            self._unconfirmed_handles.discard("job")

    def _close_process(self):
        if self.process is None or self._process_closed:
            return
        if "process" in self._unconfirmed_handles:
            raise RuntimeError("process_handle_close_unconfirmed")
        if self.pid is not None:
            self.process.join(0)
            self._exit_code = self.process.exitcode
        self._process_released = True
        # The native Popen finalizer is single-use even on failure.
        self._unconfirmed_handles.add("process")
        self.process.close()
        self._process_closed = True
        self._unconfirmed_handles.discard("process")


def spawn_process(target, *args, ports=()):
    return ProcessOwner(target, args, ports=ports)
