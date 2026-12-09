"""Run selected source tests or the whole suite in one isolated Windows Job.

Usage: python -m maintenance.light_test_runner tests/test_example.py
       python -m maintenance.light_test_runner tests --timeout 1800
Only this UUID directory is measured. A fresh global inventory, when available,
can be checked separately with check_artifact_budget; old inventory is unknown.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from ctypes import wintypes
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from uuid import uuid4

from .light_test_context import CONTEXT_ENV, kernel

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
REPO = _SOURCE_ROOT
_native_helper_digests = {}


def _load_native_helper(name, path):
    # Bind the source-only plugin to its own tree before the application is installed.
    source = _SOURCE_ROOT / path
    raw = source.read_bytes()
    module = ModuleType(name)
    module.__file__ = str(source)
    exec(compile(raw, str(source), "exec"), vars(module))
    _native_helper_digests[str(Path(path))] = sha256(raw).hexdigest()
    return module


_windows_process = _load_native_helper("_ita_light_windows_process", "src/interview_assistant/windows_process.py")
_job_release = _load_native_helper("_ita_light_job_release", "src/interview_assistant/session/windows_job_release.py")
create_suspended_process = _windows_process.create_suspended_process

DEFAULT_RUNS_ROOT = Path("D:/InterviewTrainingAssistant/work/simplification-20261117/runs")
ARTIFACT_LIMIT_BYTES = 130_000_000_000
NATIVE_OPTIONS = {"process", "audio", "gui", "network"}


def check_artifact_budget(current_run_bytes, known_other_bytes=None):
    """Check the decimal 130 GB limit without pretending old stock was scanned."""
    total = None if known_other_bytes is None else known_other_bytes + current_run_bytes
    return {"limit_bytes": ARTIFACT_LIMIT_BYTES, "current_run_bytes": current_run_bytes,
            "known_total_bytes": total, "global_inventory_verified": total is not None,
            "within_limit": (current_run_bytes if total is None else total) <= ARTIFACT_LIMIT_BYTES}


class _BasicLimits(ctypes.Structure):
    _fields_ = [("user", ctypes.c_int64), ("job_user", ctypes.c_int64),
                ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
                ("max_ws", ctypes.c_size_t), ("active_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD)]


class _Limits(ctypes.Structure):
    _fields_ = [("basic", _BasicLimits), ("io", ctypes.c_uint64 * 6),
                ("memory", ctypes.c_size_t * 4)]


class _Job:
    def __init__(self, name):
        self.api = kernel()
        self.name = name
        self.handle = None
        self._creation_pending = False
        self.root_pid = 0
        self._members = _job_release.JobMemberHandles(self.api)
        self.api.CreateJobObjectW.errcheck = self._receive_creation

    def _receive_creation(self, handle, _function, _arguments):
        # Retain the original handle at ctypes handoff. An interruption while
        # returning to create() must not lose the only Job reference.
        if handle is not None and (type(handle) is not int or handle < 0):
            raise OSError("light_test_job_creation_result_unconfirmed")
        self.handle = handle or None
        self._creation_pending = False
        return handle

    @property
    def creation_unconfirmed(self):
        return self._creation_pending and self.handle is None

    def create(self):
        ctypes.set_last_error(0)
        self._creation_pending = True
        self.api.CreateJobObjectW(None, self.name)
        error = ctypes.get_last_error()
        if self.creation_unconfirmed:
            raise OSError("light_test_job_creation_result_unconfirmed")
        if not self.handle or error == 183:  # ERROR_ALREADY_EXISTS
            raise ctypes.WinError(error)

    def configure(self):
        # The caller owns the handle before configuration can fail.
        limits = _Limits()
        limits.basic.flags = 0x2000  # KILL_ON_JOB_CLOSE, no breakaway permission.
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process):
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def resume(self, thread):
        previous_suspend_count = self.api.ResumeThread(thread)
        if previous_suspend_count == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())
        if previous_suspend_count != 1:
            raise RuntimeError("light_test_unexpected_thread_suspend_count")

    def active(self):
        return _job_release.read_job_accounting(self.api, self.handle).active

    def members_exited(self):
        return not self._members.alive(_job_release.read_job_accounting(self.api, self.handle))

    def terminate(self):
        try:
            self._members.observe(self.handle, self.root_pid)
        except (OSError, RuntimeError):
            # Still contain the original Job. The retained proof records uncertainty.
            pass
        if not self.api.TerminateJobObject(self.handle, 124):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        try:
            if self.handle:
                handle = self.handle
                self.handle = None
                _job_release.close_handle(self.api, handle)
        except BaseException as original:
            try:
                self._members.close()
            except BaseException as member_error:
                original.add_note(f"Original Job member handle close failed: {type(member_error).__name__}")
            raise
        self._members.close()


class _ChildProcess:
    """Retain the original native process handle until its exit is observed."""

    def __init__(self):
        self._native = _windows_process.SuspendedProcess()
        self.returncode = None

    @property
    def created(self):
        return self._native.created

    @property
    def creation_unconfirmed(self):
        return self._native.creation_unconfirmed

    @property
    def _handle(self):
        return self._native.process_handle

    @property
    def thread(self):
        return self._native.thread_handle

    @property
    def pid(self):
        return self._native.pid

    def create(self, command, *, job, cwd, env, stdin, stdout):
        import msvcrt

        in_handle = msvcrt.get_osfhandle(stdin.fileno())
        log_handle = msvcrt.get_osfhandle(stdout.fileno())
        # The caller opens these streams only for this native launch and
        # closes its copies before making the suspended child runnable.
        os.set_handle_inheritable(in_handle, True)
        os.set_handle_inheritable(log_handle, True)
        create_suspended_process(
            self._native, command, job=job, cwd=cwd, env=env, executable=command[0],
            creationflags=subprocess.CREATE_NO_WINDOW, inherited_handles=(in_handle, log_handle),
            stdio=(in_handle, log_handle, log_handle),
        )

    def poll(self):
        import _winapi

        if self.returncode is None and _winapi.WaitForSingleObject(self._handle, 0) == _winapi.WAIT_OBJECT_0:
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
        return self.returncode

    def wait(self, *, timeout):
        import _winapi

        if self.returncode is None:
            if _winapi.WaitForSingleObject(self._handle, int(timeout * 1000)) == _winapi.WAIT_TIMEOUT:
                raise subprocess.TimeoutExpired("light test child", timeout)
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
        return self.returncode

    def close_thread(self):
        import _winapi

        _winapi.CloseHandle(self.thread)

    def close(self):
        import _winapi

        _winapi.CloseHandle(self._handle)


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


_JUNIT_PHASES = {"failure": "failures", "error": "errors", "skipped": "skipped"}
_JUNIT_AUXILIARY = {"properties", "system-out", "system-err"}
_EXECUTION_PROPERTY = "ita.pytest_execution.v1"
_EXECUTION_VALUE = re.compile(r"([1-9][0-9]{0,7}):([0-9a-f]{64})\Z")
_COLLECTION_LIMIT = 100_000
_COLLECTION_BYTES = 68 * _COLLECTION_LIMIT


class _IncompleteExecution(ValueError):
    def __init__(self, counts: dict[str, int]):
        super().__init__("execution_does_not_match_collection")
        self.counts = counts


def _collection_path(junit: Path) -> Path:
    return junit.with_suffix(".collection.json")


def _collected_nodes(path: Path) -> list[str]:
    with path.open("rb") as stream:
        payload = stream.read(_COLLECTION_BYTES + 1)
    if len(payload) > _COLLECTION_BYTES:
        raise ValueError("collection_receipt_too_large")
    nodes = json.loads(payload)
    if (not isinstance(nodes, list) or len(nodes) > _COLLECTION_LIMIT
            or any(not isinstance(node, str) or not re.fullmatch(r"[0-9a-f]{64}", node) for node in nodes)):
        raise ValueError("invalid_collection_receipt")
    return nodes


def pytest_configure(config):
    """Bind the ordered selected items to execution identities in JUnit."""
    import pytest

    class ExecutionIdentity:
        ordinal = 0

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_collection_finish(self, session):
            result = yield
            # Record the final selected list before the execution loop starts.
            # Repeated selectors must keep their separate collection slots.
            xml_path = getattr(config.option, "xmlpath", None)
            if xml_path is not None:
                if len(session.items) > _COLLECTION_LIMIT:
                    raise ValueError("collection_receipt_limit_exceeded")
                nodes = [sha256(item.nodeid.encode("utf-8")).hexdigest() for item in session.items]
                with _collection_path(Path(xml_path)).open("x", encoding="utf-8") as stream:
                    json.dump(nodes, stream)
            return result

        def pytest_runtest_logstart(self, nodeid, location):
            self.ordinal += 1

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_logreport(self, report):
            # Pytest can write the failed call and teardown error separately.
            # Each receives the same execution ordinal and the same node hash.
            # A test may replace hashlib.sha256 until fixture teardown.
            digest = sha256(report.nodeid.encode("utf-8")).hexdigest()
            report.user_properties = [
                (key, value) for key, value in report.user_properties if key != _EXECUTION_PROPERTY
            ]
            report.user_properties.append((_EXECUTION_PROPERTY, f"{self.ordinal}:{digest}"))

    config.pluginmanager.register(ExecutionIdentity(), "ita-junit-execution-identity")


def _junit_execution(case: ET.Element) -> tuple[int, str] | None:
    values = [prop.get("value", "") for prop in case.findall("properties/property")
              if prop.get("name") == _EXECUTION_PROPERTY]
    if not values:
        return None
    match = _EXECUTION_VALUE.fullmatch(values[0])
    if len(values) != 1 or match is None:
        raise ValueError("invalid_testcase_execution_identity")
    return int(match[1]), match[2]


def _junit_case_phases(case: ET.Element) -> tuple[str, ...]:
    phases = []
    for child in case:
        message = child.get("message", "")
        if child.tag == "error":
            if message.startswith('failed on teardown with "'):
                phases.append("teardown_error")
            elif message.startswith('failed on setup with "'):
                phases.append("setup_error")
            elif message in {"collection failure", "internal error"}:
                phases.append("collection_error")
            else:
                raise ValueError("invalid_error_phase")
        elif child.tag == "skipped":
            if child.get("type") in {"pytest.skip", "pytest.xfail"}:
                phases.append("skip")
            elif message == "collection skipped" and child.get("type") is None:
                phases.append("collection_skip")
            elif message == "xfail-marked test passes unexpectedly" and child.get("type") is None:
                phases.append("strict_xpass")
            else:
                raise ValueError("invalid_skip_phase")
        elif child.tag == "failure":
            phases.append("failure")
        elif child.tag not in _JUNIT_AUXILIARY:
            raise ValueError("unexpected_testcase_child")
    result = tuple(phases)
    if len(result) > 1 and result not in {
        ("setup_error", "teardown_error"), ("skip", "teardown_error"),
        ("setup_error", "skip"), ("failure", "skip"),
        ("strict_xpass", "skip"), ("skip", "skip"),
    }:
        raise ValueError("invalid_testcase_phases")
    return result


def _junit_report(path: Path, *, collect_only: bool = False,
                  repeated_files: dict[str, int] | None = None,
                  require_identity: bool = False,
                  expected_execution: list[str] | None = None) -> tuple[dict[str, int], bool]:
    """Return pytest's raw counts and whether a complete passing row is visible."""
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("xml_size")
    root = ET.parse(path).getroot()
    suite = root[0] if root.tag == "testsuites" and len(root) == 1 else root
    if suite.tag != "testsuite":
        raise ValueError("missing_suite")
    counts = {key: int(suite.attrib[key]) for key in ("tests", *_JUNIT_PHASES.values())}
    if any(n < 0 for n in counts.values()):
        raise ValueError("invalid_counts")
    records: dict[tuple[int, str, str, str], list[tuple[str, ...]]] = defaultdict(list)
    execution_nodes: dict[int, str] = {}
    observed: Counter[str] = Counter()
    for case in suite:
        if case.tag in _JUNIT_AUXILIARY:
            continue
        if case.tag != "testcase":
            raise ValueError("unexpected_suite_child")
        name, classname = case.get("name", ""), case.get("classname")
        phases = _junit_case_phases(case)
        collection = phases in {("collection_error",), ("collection_skip",)}
        if (not name.strip() or classname is None or (not collection and not classname.strip())
                or (collect_only and not collection)):
            raise ValueError("invalid_testcase_address_or_mode")
        execution = _junit_execution(case)
        file = case.get("file", "").replace("\\", "/")
        mark = (0, file, classname, name)
        if execution is not None:
            ordinal, digest = execution
            if collection or execution_nodes.setdefault(ordinal, digest) != digest:
                raise ValueError("invalid_testcase_execution_identity")
            mark = (ordinal, digest, "", "")
        elif require_identity and not collection:
            raise ValueError("missing_testcase_execution_identity")
        records[mark].append(phases)
        observed.update(child.tag for child in case if child.tag in _JUNIT_PHASES)
    if not records and not collect_only:
        raise ValueError("missing_execution_details")
    if require_identity and execution_nodes and max(execution_nodes) != len(execution_nodes):
        raise ValueError("invalid_testcase_execution_identity")
    if any(observed[tag] != counts[key] for tag, key in _JUNIT_PHASES.items()):
        raise ValueError("invalid_counts")

    # Pytest emits two rows for a failed call followed by a teardown
    # error, but subtracts one from the header. A successful call followed
    # by a teardown error or skip contributes a pass with no extra row.
    accounted = sum(observed.values())
    observed_passes = 0
    possible_unlabeled_passes = 0
    possible_double_rows = 0
    for (ordinal, file, _classname, _name), rows in records.items():
        executions = 1 if ordinal else (repeated_files or {}).get(file, 1)
        if executions == 1 and len(rows) != 1:
            if rows not in [[("failure",), ("teardown_error",)], [("strict_xpass",), ("teardown_error",)]]:
                raise ValueError("duplicate_testcase_address")
            accounted -= 1
            continue
        previous = ()
        pairs = 0
        for phases in rows:
            if not phases:
                accounted += 1
                observed_passes += 1
            elif phases in {("teardown_error",), ("skip",)}:
                possible_unlabeled_passes += 1
            if phases == ("teardown_error",) and previous in {("failure",), ("strict_xpass",)}:
                # Repeated xunit1 executions can put this same pair in the
                # report. The header decides the number of collapsed pairs.
                pairs += 1
            previous = phases
        if len(rows) - pairs > executions:
            raise ValueError("duplicate_testcase_address")
        possible_double_rows += pairs
    if not accounted - possible_double_rows <= counts["tests"] <= (
            accounted + possible_unlabeled_passes):
        raise ValueError("invalid_counts")
    if expected_execution is not None and (
            len(execution_nodes) != len(expected_execution) or any(
                execution_nodes.get(ordinal) != digest
                for ordinal, digest in enumerate(expected_execution, 1))):
        raise _IncompleteExecution(counts)
    return counts, observed_passes > 0


def _reclaim_scratch(root: Path) -> dict:
    from .artifact_native import NativeError, no_reparse

    scratch = root / "tmp"
    errors = 0

    def record_error(operation, path, error):
        nonlocal errors
        if isinstance(error[1], FileNotFoundError):
            return
        if operation is os.unlink and isinstance(error[1], PermissionError):
            from .artifact_delete import delete_owned_read_only_file

            try:
                if delete_owned_read_only_file(Path(path)):
                    return
            except (NativeError, OSError):
                pass
        errors += 1

    try:
        no_reparse(scratch)
        shutil.rmtree(scratch, onerror=record_error)
    except NativeError as error:
        return {"status": "retained", "reason": error.code}
    except OSError as error:
        return {"status": "partial", "reason": type(error).__name__}
    return {"status": "partial" if errors else "removed", "errors": errors}


def run_selected(selectors, *, timeout_seconds=120, native=(), runs_root=DEFAULT_RUNS_ROOT,
                 collect_only=False, continue_on_collection_errors=False, keep_scratch=False):
    """Return a plain summary; pytest failures and forced cleanup remain distinct."""
    if os.name != "nt":
        raise RuntimeError("light_test_runner_requires_windows")
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= sys.float_info.max):
        raise ValueError("test timeout must be a finite positive number")
    if not selectors or not set(native) <= NATIVE_OPTIONS:
        raise ValueError("test selectors and known native options required")
    if collect_only and continue_on_collection_errors:
        raise ValueError("continuing after collection errors requires test execution")
    source_files = []
    for selector in selectors:
        path = (REPO / selector.split("::", 1)[0]).resolve()
        if selector == "tests" and path == REPO / "tests":
            source_files.extend(sorted(path.rglob("test_*.py")))
            continue
        if not path.is_relative_to(REPO / "tests") or path.suffix != ".py" or not path.is_file():
            raise ValueError("select explicit files under tests/")
        source_files.append(path)
    repeated_files = {name: count for name, count in Counter(
        path.relative_to(REPO).as_posix() for path in source_files
    ).items() if count > 1}
    run_id = uuid4().hex
    root = Path(runs_root).resolve() / run_id
    root.mkdir(parents=True)
    for name in ("runtime", "tmp", "bootstrap"):
        (root / name).mkdir()
    from .artifact_native import process_identity
    from .test_guards import _NATIVE_POPEN
    parent = process_identity(os.getpid())
    job_name = "Local\\ITA-light-test-" + run_id
    _write(root / "context.json", {"run_id": run_id, "parent_pid": os.getpid(),
           "parent_created": parent["created"], "job_name": job_name, "native": list(native)})
    # The child is created suspended in the original Job. The bootstrap
    # independently verifies the interpreter's inherited membership.
    (root / "bootstrap/sitecustomize.py").write_text(
        "import os, traceback\ntry:\n from maintenance.light_test_context import bootstrap\n bootstrap()\n"
        "except BaseException:\n traceback.print_exc()\n os._exit(4)\n", encoding="utf-8")
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("ITA_MANAGED_TEST_", "INTERVIEW_V200_", "ITA_LIGHT_")) or key in {
            "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONHOME", "PYTHONSTARTUP",
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "INTERVIEW_ASSISTANT_PYTEST_RUNTIME_PARENT",
        }:
            env.pop(key, None)
    env.update({CONTEXT_ENV: str(root / "context.json"),
        "PYTHONPATH": os.pathsep.join(map(str, (root / "bootstrap", REPO, REPO / "src"))),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "PYTHONHASHSEED": "0",
        "TEMP": str(root / "tmp"), "TMP": str(root / "tmp"), "QT_QPA_PLATFORM": "offscreen",
        "INTERVIEW_TRAINING_ASSISTANT_DATA_DIR": str(root / "runtime")})
    command = [sys.executable, "-m", "pytest", "-p", "pytest_asyncio.plugin",
               "-p", "maintenance.light_test_runner", "-q",
               "-o", "junit_family=xunit1", "--junitxml=" + str(root / "junit.xml"), *selectors]
    if collect_only:
        command.insert(-len(selectors), "--collect-only")
    if continue_on_collection_errors:
        command.insert(-len(selectors), "--continue-on-collection-errors")
    if "gui" in native:
        command[3:3] = ["-p", "pytestqt.plugin"]
    selected_files = {}
    for path in source_files:
        name = str(path.relative_to(REPO))
        if name not in selected_files:
            selected_files[name] = sha256(path.read_bytes()).hexdigest()
    source = {"checkout": str(REPO), "selected_files": selected_files}
    try:
        git = _NATIVE_POPEN(["git", "rev-parse", "HEAD"], cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, creationflags=0x08000000)
    except FileNotFoundError:
        source["git_commit"] = None
    else:
        try:
            commit, _ = git.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            git.kill()
            git.communicate(timeout=5)
            raise
        source["git_commit"] = commit.decode().strip() if git.returncode == 0 else None
    source["working_tree_inventory"] = "not_scanned"
    source["runner_files"] = {str(path.relative_to(REPO)): sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), REPO / "maintenance/light_test_context.py",
                     REPO / "maintenance/test_guards.py", REPO / "tests/conftest.py")}
    source["runner_files"].update(_native_helper_digests)
    _write(root / "source.json", source)
    summary = {"run_id": run_id, "run_root": str(root), "command": command,
               "parent_pid": os.getpid(), "job_name": job_name, "native": list(native),
               "collection_only": collect_only,
               "continue_on_collection_errors": continue_on_collection_errors,
               "exit_code": None, "timed_out": False, "forced_cleanup": False,
               "resources_closed": False, "active_processes_after": None,
               "job_handle_acquired": False, "job_handle_closed": False, "job_acquisition_unconfirmed": False,
               "child_job_assigned": False, "child_thread_resumed": False,
               "child_creation_unconfirmed": False,
               "child_thread_handle_closed": None, "child_process_handle_closed": None}
    cleanup_errors = {}
    cleanup_winerrors = {}
    first_cleanup_error = None
    cleanup_interrupt = None
    runner_error = None

    def cleanup_step(name, action):
        nonlocal first_cleanup_error, cleanup_interrupt
        try:
            action()
        except BaseException as error:
            cleanup_errors[name] = type(error).__name__
            if (winerror := getattr(error, "winerror", None)) is not None:
                cleanup_winerrors[name] = winerror
            if first_cleanup_error is None:
                first_cleanup_error = error
            if not isinstance(error, Exception) and cleanup_interrupt is None:
                cleanup_interrupt = error
            return False
        return True

    started = time.monotonic()
    job = process = None
    launch_stage = "job_create"
    try:
        job = _Job(job_name)
        job.create()
        launch_stage = "job_configure"
        job.configure()
        launch_stage = "child_create"
        process = _ChildProcess()
        log = stdin = None
        try:
            # Settle each original parent stream before resuming. A closing
            # failure must not replace a creation error or skip another close.
            try:
                launch_stage = "parent_log_open"
                log = (root / "pytest.log").open("wb")
                launch_stage = "parent_stdin_open"
                stdin = open(os.devnull, "rb")
                launch_stage = "child_create"
                process.create(command, job=job.handle, cwd=REPO, env=env, stdin=stdin, stdout=log)
            except BaseException as error:
                if not isinstance(error, Exception):
                    # The open may have taken effect before we received its
                    # result. Job closure cannot prove that stream was closed.
                    if launch_stage == "parent_log_open" and log is None:
                        cleanup_errors["parent_log_acquisition"] = type(error).__name__
                    elif launch_stage == "parent_stdin_open" and stdin is None:
                        cleanup_errors["parent_stdin_acquisition"] = type(error).__name__
                raise
            finally:
                if stdin is not None:
                    cleanup_step("parent_stdin_close", stdin.close)
                if log is not None:
                    cleanup_step("parent_log_close", log.close)
            if first_cleanup_error is not None:
                launch_stage = "parent_stream_close"
                # Creation succeeded, so preserve any cleanup interruption
                # just as for later cleanup stages. Both close facts are recorded.
                raise cleanup_interrupt if cleanup_interrupt is not None else first_cleanup_error
            job.root_pid = process.pid
            launch_stage = "child_resume"
            job.resume(process.thread)
            summary["child_thread_resumed"] = True
        finally:
            if process.created:
                job.root_pid = process.pid
                summary["child_job_assigned"] = True
                summary["child_pid"] = process.pid
                summary["child_thread_handle_closed"] = cleanup_step("child_thread_handle_close",
                                                                    process.close_thread)
        if cleanup_interrupt is not None:
            launch_stage = "child_thread_close"
            raise cleanup_interrupt
        launch_stage = None
        deadline = started + timeout_seconds
        while True:
            active = process.poll() is None or not job.members_exited()
            # Pair the original exit observation with its current clock.
            # The child can finish between polls after the deadline.
            if time.monotonic() >= deadline:
                summary["timed_out"] = True
                if active and job.active():
                    summary["forced_cleanup"] = True
                    job.terminate()
                break
            if not active:
                break
            time.sleep(0.02)
        process.wait(timeout=5)
        close_deadline = time.monotonic() + 5
        while not job.members_exited() and time.monotonic() < close_deadline:
            time.sleep(0.02)
        summary["active_processes_after"] = job.active()
        summary["resources_closed"] = job.members_exited()
    except BaseException as exc:
        runner_error = exc
        summary["runner_error"] = type(exc).__name__
        if launch_stage is not None:
            summary["launch_error_stage"] = launch_stage
        if (winerror := getattr(exc, "winerror", None)) is not None:
            summary["runner_winerror"] = winerror
        raise
    finally:
        if process is not None and not process.created:
            summary["child_creation_unconfirmed"] = process.creation_unconfirmed
            process = None
        # KILL_ON_JOB_CLOSE also covers interruption/error paths and descendants.
        if job is not None:
            summary["job_handle_acquired"] = job.handle is not None
            summary["job_acquisition_unconfirmed"] = job.creation_unconfirmed

            def retire_job_members():
                if process is not None or summary["child_creation_unconfirmed"]:
                    if job.active():
                        summary["forced_cleanup"] = True
                        job.terminate()
                        if process is not None:
                            process.wait(timeout=5)
                    deadline = time.monotonic() + 5
                    while not job.members_exited() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    summary["active_processes_after"] = job.active()
                    summary["resources_closed"] = job.members_exited()

            if summary["job_handle_acquired"]:
                cleanup_step("job_retire", retire_job_members)
                summary["job_handle_closed"] = cleanup_step("job_close", job.close)
            if process is None:
                summary["resources_closed"] = (not summary["job_acquisition_unconfirmed"]
                                               and (not summary["job_handle_acquired"] or summary["job_handle_closed"])
                                               and not summary["child_creation_unconfirmed"])
        if process is not None:
            root_exited = cleanup_step("child_wait", lambda: process.wait(timeout=5))
            summary["child_process_handle_closed"] = cleanup_step("child_handle_close", process.close)
            summary["exit_code"] = process.returncode
            summary["resources_closed"] = (summary["resources_closed"] and root_exited
                                           and summary["child_thread_handle_closed"] is True
                                           and summary["child_process_handle_closed"] is True
                                           and summary["job_handle_closed"] is True)
        if cleanup_errors:
            summary["cleanup_errors"] = cleanup_errors
            summary["resources_closed"] = False
        if cleanup_winerrors:
            summary["cleanup_winerrors"] = cleanup_winerrors
        summary["duration_seconds"] = round(time.monotonic() - started, 3)
        summary["counts"] = None
        summary["execution_complete"] = None if collect_only else False
        observed_pass = False
        junit = root / "junit.xml"
        try:
            collected = _collected_nodes(_collection_path(junit))
            summary["collected_tests"] = len(collected)
        except FileNotFoundError:
            collected = None
            summary["collection_error"] = "missing_collection_receipt"
        except (ValueError, OSError, RecursionError):
            collected = None
            summary["collection_error"] = "invalid_collection_receipt"
        if junit.exists():
            try:
                summary["counts"], observed_pass = _junit_report(
                    junit, collect_only=collect_only, repeated_files=repeated_files, require_identity=True,
                    expected_execution=None if collect_only else collected,
                )
                if not collect_only:
                    summary["execution_complete"] = collected is not None
            except _IncompleteExecution as error:
                summary["counts"] = error.counts
                summary["junit_error"] = str(error)
            except (ET.ParseError, ValueError, KeyError, OSError):
                summary["junit_error"] = "incomplete_or_invalid_xml"
        else:
            summary["junit_error"] = "missing_xml"
        try:
            summary["artifact_budget"] = check_artifact_budget(sum(
                p.stat().st_size for p in root.rglob("*") if p.is_file()))
        except OSError as error:
            summary["artifact_budget"] = None
            summary["artifact_inventory_error"] = type(error).__name__
        counts = summary["counts"]
        budget = summary["artifact_budget"]
        # Some teardown reports hide a passed call inside the header totals.
        # Credit a run only when there is a case with no reported issue.
        summary["success"] = (summary["exit_code"] == 0 and "runner_error" not in summary
                              and not summary["timed_out"] and not summary["forced_cleanup"]
                              and collected is not None and counts is not None
                              and (collect_only or (summary["execution_complete"] and observed_pass))
                              and not (counts["failures"] or counts["errors"])
                              and summary["resources_closed"] and budget is not None and budget["within_limit"])
        # The process proof and artifact budget refer to the completed run, before scratch removal.
        if summary["success"] and not keep_scratch:
            summary["scratch_cleanup"] = _reclaim_scratch(root)
        else:
            summary["scratch_cleanup"] = {"status": "retained",
                                          "reason": "requested" if keep_scratch else "unsuccessful_run"}
        try:
            _write(root / "summary.json", summary)
        except BaseException as publication_error:
            first_error = runner_error if runner_error is not None else cleanup_interrupt
            if cleanup_errors:
                stage, error_type = next(iter(cleanup_errors.items()))
                winerror = cleanup_winerrors.get(stage)
                detail = f"light_test_cleanup_failed: {stage}: {error_type}"
                if winerror is not None:
                    detail += f" (WinError {winerror})"
                visible_error = first_error if first_error is not None else publication_error
                visible_error.add_note(detail)
            if first_error is None:
                raise
            first_error.add_note(f"light_test_summary_write_failed: {type(publication_error).__name__}")
        if runner_error is None and cleanup_interrupt is not None:
            raise cleanup_interrupt
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selectors", nargs="+")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--native", action="append", choices=sorted(NATIVE_OPTIONS), default=[])
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--continue-on-collection-errors", action="store_true",
                        help="run loadable tests and retain collection errors as a failed result")
    parser.add_argument("--keep-scratch", action="store_true", help="retain temporary files after a successful run")
    args = parser.parse_args()
    result = run_selected(args.selectors, timeout_seconds=args.timeout, native=args.native,
                          collect_only=args.collect_only, keep_scratch=args.keep_scratch,
                          continue_on_collection_errors=args.continue_on_collection_errors)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
