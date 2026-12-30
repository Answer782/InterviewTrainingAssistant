"""Process-owned SoundCard/WASAPI capture helper.

The SoundCard Python objects ultimately own native WASAPI/COM resources.  They
must therefore be created and released by the same owner thread.  This module
contains only the small, pickle-safe process boundary used by
``SoundCardLoopbackSource``; the parent process never receives a recorder
object.
"""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import sys
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from multiprocessing import spawn as multiprocessing_spawn
from pathlib import Path
from time import monotonic_ns
from typing import Any

import numpy as np

from .soundcard_recorder import (
    SoundCardRecorderCleanupError,
    close_soundcard_recorder,
    open_soundcard_recorder,
    read_soundcard_frame,
    soundcard_failure,
)

HELPER_GRACEFUL_STOP_SECONDS = 3.0
HELPER_FORCE_STOP_GRACE_SECONDS = 1.0
HELPER_START_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class CaptureStopReceipt:
    """Auditable result of one idempotent capture stop operation."""

    generation: int
    helper_pid: int
    outcome: str
    owner_close_confirmed: bool
    process_exit_confirmed: bool
    late_frames_discarded: int
    elapsed_ms: int
    error_code: str = ""
    error_message_redacted: str = ""
    parent_handles_closed: bool | None = None  # None until attempted, or in-process capture.
    reader_exit_confirmed: bool | None = None
    forced: bool = False
    unconfirmed_parent_handles: tuple[str, ...] = ()


@dataclass(slots=True)
class SoundCardHelperHandle:
    """Parent-side handles returned by :func:`spawn_soundcard_helper`."""

    process: Any
    control_send: Any
    event_recv: Any
    expected_parent_pid: int
    expected_executable: str
    unconfirmed_parent_copies: tuple[Any, ...] = ()


class SoundCardHelperUnstartedError(RuntimeError):
    """Startup failed before launch, and all acquired wrappers closed."""


class SoundCardHelperStartError(RuntimeError):
    """Startup failed after an exact child had already been acquired."""

    def __init__(self, handle: SoundCardHelperHandle):
        super().__init__("soundcard_helper_start_unconfirmed")
        self.handle = handle


def _close_spawn_resources(resources):
    failed = []
    first_error = None
    for resource in resources:
        try:
            resource.close()
        except Exception as error:
            failed.append(resource)
            if first_error is None:
                first_error = error
    return tuple(failed), first_error


def _spawn_helper_executable() -> str:
    """Match the pinned Windows spawn image, including venv redirection.

    The synchronous spawn owner does not support concurrent set_executable.
    Resolve before acquiring pipes; do not infer intent from a child mismatch.
    """
    configured = multiprocessing_spawn.get_executable()
    if configured is None:
        raise ValueError("helper_spawn_executable_invalid")
    selected = os.fsdecode(configured)
    if not selected:
        raise ValueError("helper_spawn_executable_invalid")
    # CPython 3.11 popen_spawn_win32 bypasses the venv redirector only
    # when the configured executable is the original venv executable.
    # A custom set_executable/pythonw selection must remain authoritative.
    if sys.platform == "win32":
        base = sys._base_executable
        path_eq = lambda left, right: left == right or os.path.normcase(left) == os.path.normcase(right)
        if not path_eq(sys.executable, base) and path_eq(selected, sys.executable):
            selected = base
    return str(Path(selected).resolve())


def spawn_soundcard_helper(
    *,
    stream_id: str,
    endpoint_id: str,
    channels: int,
    generation: int,
) -> SoundCardHelperHandle:
    """Start a Windows ``spawn`` helper and return only parent-side endpoints."""

    expected_executable = _spawn_helper_executable()
    context = multiprocessing.get_context("spawn")
    parent_resources = []
    handle = None
    start_attempted = False
    try:
        control_recv, control_send = context.Pipe(duplex=False)
        parent_resources.extend((control_recv, control_send))
        event_recv, event_send = context.Pipe(duplex=False)
        parent_resources.extend((event_recv, event_send))
        process = context.Process(
            target=_soundcard_capture_process,
            kwargs={
                "stream_id": str(stream_id),
                "endpoint_id": str(endpoint_id),
                "channels": int(channels),
                "generation": int(generation),
                "control_recv": control_recv,
                "event_send": event_send,
            },
            name=f"interview-soundcard-{generation}",
        )
        parent_resources.append(process)
        handle = SoundCardHelperHandle(process, control_send, event_recv,
                                       os.getpid(), expected_executable)
        # Explicit STOP/containment still owns this helper's actual shutdown.
        process.daemon = True
        start_attempted = True
        process.start()
    except Exception as error:
        if start_attempted and handle.process.pid is not None:
            handle.unconfirmed_parent_copies, _ = _close_spawn_resources((control_recv, event_send))
            raise SoundCardHelperStartError(handle) from error
        # Before the Process exposes a child, close each acquired wrapper.
        # Opaque launcher failures do not supply a native child-exit proof.
        _, close_error = _close_spawn_resources(parent_resources)
        if close_error is not None:
            error.add_note("SoundCard helper spawn close: " + type(close_error).__name__)
        elif not start_attempted:
            raise SoundCardHelperUnstartedError("soundcard_helper_unstarted") from error
        raise

    # Transfer the exact Process and management ends even if retiring a copied
    # child endpoint fails. A wrapper may forget its native handle on failure.
    handle.unconfirmed_parent_copies, close_error = _close_spawn_resources((control_recv, event_send))
    if close_error is not None:
        raise SoundCardHelperStartError(handle) from close_error
    return handle


def _soundcard_capture_process(
    *,
    stream_id: str,
    endpoint_id: str,
    channels: int,
    generation: int,
    control_recv,
    event_send,
) -> None:
    """Own SoundCard and its recorder on one helper process/thread only."""

    owner_close_confirmed = False
    stop_requested = False
    stop_request_id = ""
    error_code = ""
    sequence = 0
    stage = "open"

    @contextmanager
    def original_recorder(microphone):
        nonlocal owner_close_confirmed
        manager = None
        entered = False
        primary = None
        try:
            manager = open_soundcard_recorder(microphone, channels)
            recorder = manager.__enter__()
            entered = True
            yield recorder
        except BaseException as error:
            primary = error
            # A failed native constructor releases its own allocations before
            # returning, unless it explicitly reports unconfirmed cleanup.
            owner_close_confirmed = manager is None and not isinstance(error, SoundCardRecorderCleanupError)
            raise
        finally:
            if manager is not None:
                try:
                    owner_close_confirmed = close_soundcard_recorder(manager, entered=entered)
                except BaseException as error:
                    if primary is None:
                        raise
                    primary.add_note("SoundCard helper recorder close: " + type(error).__name__)

    try:
        import soundcard as sc

        microphone = next(
            (
                item
                for item in sc.all_microphones(include_loopback=True)
                if bool(getattr(item, "isloopback", False))
                and str(getattr(item, "id", "")) == endpoint_id
            ),
            None,
        )
        if microphone is None:
            raise RuntimeError("loopback_endpoint_unavailable")

        with original_recorder(microphone) as recorder:
            stage = "read"
            _send_event(
                event_send,
                {
                    "type": "started",
                    "generation": generation,
                    "pid": os.getpid(),
                    "parent_pid": os.getppid(),
                },
            )
            while True:
                stop_message = _read_stop_message(control_recv)
                if stop_message is not None:
                    stop_requested, stop_request_id = True, stop_message
                    _send_event(
                        event_send,
                        {
                            "type": "stop_ack",
                            "generation": generation,
                            "request_id": stop_request_id,
                        },
                    )
                    break

                samples, discontinuity, capture_qpc, native_gap, native = read_soundcard_frame(
                    recorder, numframes=960
                )
                values = np.asarray(samples, dtype=np.float32)
                # A STOP may have arrived while the native record call was
                # blocked.  Poll before publishing the returned buffer so it is
                # never a late frame for the stopped generation.
                stop_message = _read_stop_message(control_recv)
                if stop_message is not None:
                    stop_requested, stop_request_id = True, stop_message
                    _send_event(
                        event_send,
                        {
                            "type": "stop_ack",
                            "generation": generation,
                            "request_id": stop_request_id,
                        },
                    )
                    break
                _send_event(
                    event_send,
                    {
                        "type": "frame",
                        "generation": generation,
                        "sequence": sequence,
                        "samples": values.copy(),
                        "has_device_pcm": native,
                        "capture_discontinuity": discontinuity,
                        "capture_qpc_bounds_ns": capture_qpc,
                        "native_capture_gap": native_gap,
                        "sample_rate": 48_000,
                        "channels": channels,
                        "device_id": f"soundcard-loopback:{endpoint_id}",
                        "captured_at_monotonic_ns": monotonic_ns(),
                    },
                )
                sequence += 1
            # Leaving this ``with`` is the only normal owner-thread close.  Do
            # not move it to the parent or a second helper thread.
            stage = "close"
        if stop_requested:
            _send_event(
                event_send,
                {"type": "graceful_closed", "generation": generation},
            )
    except BaseException as exc:
        error_code = type(exc).__name__
        _send_event(
            event_send,
            {
                "type": "error",
                "generation": generation,
                "error_code": error_code,
                "capture_failure": soundcard_failure(exc, stage),
            },
        )
    finally:
        _send_event(
            event_send,
            {
                "type": "process_exit",
                "generation": generation,
                "owner_close_confirmed": owner_close_confirmed,
                "error_code": error_code,
            },
        )
        try:
            control_recv.close()
        except Exception:
            pass
        try:
            event_send.close()
        except Exception:
            pass


def _read_stop_message(control_recv) -> str | None:
    """Read at most one normalized STOP message without blocking."""

    try:
        if not control_recv.poll(0):
            return None
        message = control_recv.recv()
    except (EOFError, OSError):
        return "control_closed"
    if isinstance(message, dict) and message.get("type") == "STOP":
        return str(message.get("request_id") or "")[:128]
    if isinstance(message, (tuple, list)) and message and message[0] == "STOP":
        return str(message[2] if len(message) > 2 else "")[:128]
    return None


def _read_stop(control_recv) -> bool:
    """Compatibility predicate used before a native record call."""

    return _read_stop_message(control_recv) is not None


def _send_event(connection, event: dict[str, object]) -> None:
    try:
        connection.send(event)
    except (BrokenPipeError, EOFError, OSError):
        # The parent has already abandoned this helper.  There is no safe
        # recovery action inside the native owner process.
        return


def verify_helper_process(
    *,
    pid: int,
    expected_parent_pid: int,
    expected_executable: str,
) -> bool:
    """Verify PID, parent relationship and executable before force termination."""

    if pid <= 0 or expected_parent_pid <= 0 or not expected_executable:
        return False
    if os.name != "nt":
        # The production ownership boundary is Windows-only.  Test doubles on
        # another OS can still provide a verified executable through the same
        # process object, but never get an implicit broad kill permission.
        return False
    identity = _windows_process_identity(pid)
    if identity is None:
        return False
    parent_pid, executable = identity
    try:
        expected = str(Path(expected_executable).resolve())
        actual = str(Path(executable).resolve())
    except (OSError, ValueError):
        return False
    return parent_pid == expected_parent_pid and actual.casefold() == expected.casefold()


def _windows_process_identity(pid: int) -> tuple[int, str] | None:
    """Return ``(parent_pid, executable)`` using Windows APIs only."""

    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except (AttributeError, OSError):
        return None

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    # ctypes defaults a function result to ``c_int``.  On 64-bit Windows that
    # truncates HANDLE values, making the exact-PID verification path fail
    # unpredictably (or close the wrong-width value).  Declare every native
    # handle boundary before the first call.
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    snapshot_fn = kernel32.CreateToolhelp32Snapshot
    snapshot_fn.argtypes = [wintypes.DWORD, wintypes.DWORD]
    snapshot_fn.restype = wintypes.HANDLE

    handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        length = wintypes.DWORD(len(buffer))
        query = kernel32.QueryFullProcessImageNameW
        query.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        query.restype = wintypes.BOOL
        if not query(handle, 0, buffer, ctypes.byref(length)):
            return None
        executable = buffer.value
    finally:
        close_handle(handle)

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    snapshot = snapshot_fn(0x00000002, 0)
    invalid_handle = ctypes.c_void_p(-1).value
    if not snapshot or snapshot == invalid_handle:
        return None
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(ProcessEntry)
        first = kernel32.Process32FirstW
        next_process = kernel32.Process32NextW
        first.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
        next_process.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
        first.restype = next_process.restype = wintypes.BOOL
        found_parent = 0
        if first(snapshot, ctypes.byref(entry)):
            while True:
                if int(entry.th32ProcessID) == pid:
                    found_parent = int(entry.th32ParentProcessID)
                    break
                if not next_process(snapshot, ctypes.byref(entry)):
                    break
        if not found_parent:
            return None
        return found_parent, executable
    finally:
        close_handle(snapshot)


__all__ = [
    "CaptureStopReceipt",
    "HELPER_FORCE_STOP_GRACE_SECONDS",
    "HELPER_GRACEFUL_STOP_SECONDS",
    "HELPER_START_TIMEOUT_SECONDS",
    "SoundCardHelperHandle",
    "spawn_soundcard_helper",
    "verify_helper_process",
]
