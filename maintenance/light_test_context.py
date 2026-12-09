"""Private context and offline bootstrap for a single light test Job.

This is cooperative test isolation, not a sandbox for hostile Python code.
The parent owns the Job; no historical artifact registry participates.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

CONTEXT_ENV = "ITA_LIGHT_TEST_CONTEXT"
_guards = None


def kernel():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, args, result in (
        ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
        ("OpenJobObjectW", [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
        ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        ("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p], wintypes.BOOL),
        ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        ("ResumeThread", [wintypes.HANDLE], wintypes.DWORD),
        ("IsProcessInJob", [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_void_p], wintypes.BOOL),
        ("GetCurrentProcess", [], wintypes.HANDLE),
        ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
        ("WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
        ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
    ):
        function = getattr(api, name)
        function.argtypes, function.restype = args, result
    return api


@dataclass(frozen=True)
class LightTestContext:
    run_id: str
    run_root: Path
    parent_pid: int
    parent_created: str
    job_name: str
    native: tuple[str, ...] = ()

    @property
    def runtime_parent(self):
        return self.run_root / "runtime"

    @property
    def temp_root(self):
        return self.run_root / "tmp"


def light_context_from_environment():
    raw = os.environ.get(CONTEXT_ENV)
    if not raw:
        return None
    from .artifact_native import process_identity
    from .test_guards import TestGuardError

    path = Path(raw)
    data = json.loads(path.read_text(encoding="utf-8"))
    context = LightTestContext(
        data["run_id"], path.parent, data["parent_pid"], data["parent_created"],
        data["job_name"], tuple(data["native"]),
    )
    owner = process_identity(context.parent_pid)
    if owner["state"] != "alive" or owner["created"] != context.parent_created:
        raise TestGuardError("light_test_parent_not_alive")
    api = kernel()
    job = api.OpenJobObjectW(4, False, context.job_name)
    if not job:
        raise TestGuardError("light_test_job_missing")
    try:
        member = wintypes.BOOL()
        if not api.IsProcessInJob(api.GetCurrentProcess(), job, ctypes.byref(member)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not member.value:
            raise TestGuardError("light_test_process_outside_job")
        return context
    finally:
        api.CloseHandle(job)


class _GuiImportGuard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"PySide6", "PyQt5", "PyQt6", "tkinter"}:
            from .test_guards import TestGuardError
            raise TestGuardError("test_real_gui_forbidden")


def bootstrap():
    """Run before pytest and propagate this policy to Python descendants."""
    global _guards
    if _guards is not None:
        return
    context = light_context_from_environment()
    if context is None:
        raise RuntimeError("light_test_context_missing")
    from .test_guards import OfflineGuards, TestGuardError, _validate_python_options

    _guards = OfflineGuards(context).install()
    # JUnit calls platform.node at shutdown; Windows may invoke its read-only
    # OS-version helper. Cache that infrastructure fact before tool blocking.
    platform.uname()
    if "gui" not in context.native:
        sys.meta_path.insert(0, _GuiImportGuard())
    original = subprocess.Popen
    protected = {name: os.environ[name] for name in (
        CONTEXT_ENV, "PYTHONPATH", "TEMP", "TMP", "QT_QPA_PLATFORM",
    )}

    class Child(subprocess.Popen):
        def __init__(self, args, *positional, **kwargs):
            if (not isinstance(args, (list, tuple)) or not args or kwargs.get("shell")
                    or positional or int(kwargs.get("creationflags", 0)) & 0x01000010):
                raise TestGuardError("test_external_process_forbidden")
            python = Path(args[0]).resolve() == Path(sys.executable).resolve()
            if not python and "process" not in context.native:
                raise TestGuardError("test_external_process_forbidden")
            if python:
                _validate_python_options(args[1:])
                if kwargs.get("executable"):
                    raise TestGuardError("test_python_guard_bypass_forbidden")
            env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
            env.update(protected)
            env["INTERVIEW_TRAINING_ASSISTANT_DATA_DIR"] = os.environ["INTERVIEW_TRAINING_ASSISTANT_DATA_DIR"]
            env.pop("PYTHONHOME", None)
            kwargs["env"] = env
            kwargs["creationflags"] = int(kwargs.get("creationflags", 0)) | 0x08000000
            original.__init__(self, args, **kwargs)

    _guards._patches.enter_context(patch.object(subprocess, "Popen", Child))
