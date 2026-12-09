"""Create a suspended Windows child inside its Job in one native operation."""
from __future__ import annotations

import ctypes
import os
import subprocess
from ctypes import wintypes
from functools import cmp_to_key

_CREATE_SUSPENDED = 0x00000004
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
_PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
_ERROR_INSUFFICIENT_BUFFER = 122


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("reserved", wintypes.LPWSTR),
        ("desktop", wintypes.LPWSTR), ("title", wintypes.LPWSTR),
        ("x", wintypes.DWORD), ("y", wintypes.DWORD),
        ("x_size", wintypes.DWORD), ("y_size", wintypes.DWORD),
        ("x_chars", wintypes.DWORD), ("y_chars", wintypes.DWORD),
        ("fill_attribute", wintypes.DWORD), ("flags", wintypes.DWORD),
        ("show_window", wintypes.WORD), ("reserved_size", wintypes.WORD),
        ("reserved_bytes", ctypes.c_void_p), ("stdin", wintypes.HANDLE),
        ("stdout", wintypes.HANDLE), ("stderr", wintypes.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("startup", _StartupInfo), ("attributes", ctypes.c_void_p)]


class SuspendedProcess(ctypes.Structure):
    """Caller-owned PROCESS_INFORMATION, filled even if Python loses the return."""

    _fields_ = [
        ("process_handle", wintypes.HANDLE), ("thread_handle", wintypes.HANDLE),
        ("pid", wintypes.DWORD), ("thread_id", wintypes.DWORD),
    ]

    def __init__(self):
        super().__init__()
        self.started = self.failed = False

    @property
    def created(self) -> bool:
        return bool(self.process_handle and self.thread_handle and self.pid)

    @property
    def creation_unconfirmed(self) -> bool:
        return self.started and not self.failed and not self.created


def _kernel():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    for name, args, result in (
        ("InitializeProcThreadAttributeList",
         [pointer, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(size)], wintypes.BOOL),
        ("UpdateProcThreadAttribute",
         [pointer, wintypes.DWORD, size, pointer, size, pointer, ctypes.POINTER(size)], wintypes.BOOL),
        ("DeleteProcThreadAttributeList", [pointer], None),
        ("CompareStringOrdinal",
         [wintypes.LPCWSTR, ctypes.c_int, wintypes.LPCWSTR, ctypes.c_int, wintypes.BOOL], ctypes.c_int),
        ("CreateProcessW", [
            wintypes.LPCWSTR, wintypes.LPWSTR, pointer, pointer, wintypes.BOOL,
            wintypes.DWORD, pointer, wintypes.LPCWSTR, ctypes.POINTER(_StartupInfoEx),
            ctypes.POINTER(SuspendedProcess),
        ], wintypes.BOOL),
    ):
        function = getattr(api, name)
        function.argtypes, function.restype = args, result
    return api


def _environment_block(env, compare_names):
    if env is None:
        return None
    pairs = list(env.items())
    for key, value in pairs:
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("Windows environment names and values must be strings")
        if not key or "=" in key[1:] or "\0" in key or "\0" in value:
            raise ValueError("invalid Windows environment entry")

    def compare(left, right):
        order = compare_names(left[0], -1, right[0], -1, True)
        if not order:
            raise ctypes.WinError(ctypes.get_last_error())
        return order - 2

    entries = []
    previous = None
    for pair in sorted(pairs, key=cmp_to_key(compare)):
        if previous is not None and not compare(previous, pair):
            continue
        key, value = pair
        entries.append(key + "=" + value)
        previous = pair
    # ctypes supplies the second terminating NUL, including for an empty mapping.
    return ctypes.create_unicode_buffer("\0".join(entries) + "\0")


def create_suspended_process(result: SuspendedProcess, command, *, job: int, cwd=None, env=None,
                             executable=None, creationflags=0, inherited_handles=(), stdio=None):
    """Assign the Job in the kernel before exposing the original process handles."""
    if result.started or not job:
        raise ValueError("Windows process creation requires a fresh result and an original Job")
    command_line = subprocess.list2cmdline(command)
    directory = os.fsdecode(cwd) if cwd is not None else None
    application = os.fsdecode(executable) if executable is not None else None
    if any("\0" in value for value in (command_line, directory, application) if value is not None):
        raise ValueError("embedded NUL in Windows process arguments")
    command_buffer = ctypes.create_unicode_buffer(command_line)
    api = _kernel()
    environment = _environment_block(env, api.CompareStringOrdinal)
    handles = tuple(dict.fromkeys(inherited_handles))
    if stdio is not None and not set(stdio) <= set(handles):
        raise ValueError("Windows standard handles must belong to the inheritance list")
    attrs = [(_PROC_THREAD_ATTRIBUTE_JOB_LIST, (wintypes.HANDLE * 1)(job))]
    if handles:
        attrs.append((_PROC_THREAD_ATTRIBUTE_HANDLE_LIST, (wintypes.HANDLE * len(handles))(*handles)))
    size = ctypes.c_size_t()
    if (api.InitializeProcThreadAttributeList(None, len(attrs), 0, ctypes.byref(size))
            or ctypes.get_last_error() != _ERROR_INSUFFICIENT_BUFFER or not size.value):
        raise ctypes.WinError(ctypes.get_last_error())
    memory = ctypes.create_string_buffer(size.value)
    if not api.InitializeProcThreadAttributeList(memory, len(attrs), 0, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        for attribute, value in attrs:
            if not api.UpdateProcThreadAttribute(memory, 0, attribute, value, ctypes.sizeof(value), None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        startup = _StartupInfoEx()
        startup.startup.cb = ctypes.sizeof(startup)
        startup.attributes = ctypes.addressof(memory)
        if stdio is not None:
            startup.startup.flags = subprocess.STARTF_USESTDHANDLES
            startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = stdio
        flags = creationflags | _CREATE_SUSPENDED | _CREATE_UNICODE_ENVIRONMENT | _EXTENDED_STARTUPINFO_PRESENT
        result.started = True
        if not api.CreateProcessW(application, command_buffer, None, None, bool(handles), flags,
                                  environment, directory, ctypes.byref(startup), ctypes.byref(result)):
            result.failed = True
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        api.DeleteProcThreadAttributeList(memory)
