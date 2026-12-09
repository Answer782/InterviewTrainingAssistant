"""Default offline policy for registered maintenance test processes.

This is a test bootstrap, not a production feature or an adversarial sandbox.
Validation happens before pytest imports plugins or collects test modules.
"""
from __future__ import annotations

import http.client
import importlib.abc
import ipaddress
import json
import os
import platform
import re
import socket
import sqlite3
import stat
import subprocess
import sys
import time
import weakref
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

from .artifact_native import (
    FileLock,
    NativeError,
    file_identity,
    no_reparse,
    owner_state,
    process_identity,
)
from .artifact_schema import SchemaError, mapping, parse_manager

if TYPE_CHECKING:
    from .artifact_schema import ProcessIdentity
    from .controller_harness import VerifiedProgram
    from .light_test_context import LightTestContext

ROOT_ENV = "ITA_MANAGED_TEST_ROOT"
RUN_ENV = "ITA_MANAGED_TEST_RUN_ID"
OFFLINE_ENV = "ITA_MANAGED_TEST_OFFLINE"
_RUNTIME_ENV = "INTERVIEW_TRAINING_ASSISTANT_DATA_DIR"
REPO = Path(__file__).resolve().parents[1]
_MAX_STATE = 16 * 1024 * 1024
_NATIVE_POPEN = subprocess.Popen
_REAL_AUDIO_MODULES = frozenset({
    "sounddevice", "soundcard", "pyaudio", "pyaudiowpatch", "winsound",
})


class TestGuardError(RuntimeError):
    """A stable policy failure; no credentials or private payload in errors."""

    __test__ = False

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ManagedTestContext:
    manager_root: Path
    run_id: str
    run_root: Path
    runtime_parent: Path
    temp_root: Path
    reports_root: Path
    manager_id: str = ""
    source_commit: str = ""


def _object(path: Path) -> object:
    no_reparse(path)
    if path.stat().st_size > _MAX_STATE:
        raise TestGuardError("test_identity_file_too_large")
    value: object = json.loads(path.read_text("utf-8"))
    return value


def managed_context_from_environment(
    environment: Mapping[str, str] | None = None,
) -> ManagedTestContext | None:
    """Accept only a live run whose manager has registered this exact process.

    No caller-provided runtime path is trusted. Paths derive from the manager's
    UUID and are checked against its state, marker and NTFS identities.
    """
    env = os.environ if environment is None else environment
    root_text, run_id = env.get(ROOT_ENV, ""), env.get(RUN_ENV, "")
    if not root_text and not run_id and not env.get(OFFLINE_ENV):
        return None
    if not root_text or not re.fullmatch(r"[0-9a-f]{32}", run_id) or env.get(OFFLINE_ENV) != "1":
        raise TestGuardError("test_identity_environment_invalid")
    root = Path(root_text)
    if not root.is_absolute():
        raise TestGuardError("test_manager_root_not_absolute")
    root = Path(os.path.abspath(root))
    no_reparse(root)
    control = root / "manifests/artifacts-v1"
    # Take only the publication lock, never manager.lock: a manager can spend
    # seconds scanning or deleting unrelated runs. The snapshot is the same
    # authoritative state.json, not a second identity cache. Release before
    # filesystem/process checks; a registered live child still prevents normal
    # finalization and cleanup, while stale/unknown identities fail below.
    with FileLock(control / "snapshot.lock", 5.0):
        raw_state = _object(control / "state.json")
    try:
        state = parse_manager(raw_state)
    except (SchemaError, KeyError, TypeError) as exc:
        raise TestGuardError("test_manager_schema_invalid") from exc
    if state.get("schema") != 1 or state.get("root_identity") != file_identity(root):
        raise TestGuardError("test_manager_identity_mismatch")
    if state.get("runs_identity") != file_identity(root / "runs"):
        raise TestGuardError("test_runs_identity_mismatch")
    run = state["runs"].get(run_id)
    if run is None or run["registered_new"] is not True or run["state"] != "running":
        raise TestGuardError("test_run_not_active")
    path = root / "runs" / ("managed-" + run_id)
    if run.get("manager_id") != state.get("manager_id") or run.get("root_identity") != file_identity(path):
        raise TestGuardError("test_run_identity_mismatch")
    if mapping(_object(path / ".artifact-owner.json")) != {"manager_id": state["manager_id"], "run_id": run_id}:
        raise TestGuardError("test_run_marker_mismatch")
    if owner_state(run["owner"]) != "alive":
        raise TestGuardError("test_runner_owner_not_alive")
    current = process_identity(os.getpid())
    if current.get("state") != "alive" or current not in run.get("children", []):
        raise TestGuardError("test_child_not_registered")
    for child in ("runtime", "tmp", "reports", "control", "bootstrap"):
        no_reparse(path / child)
    return ManagedTestContext(root, run_id, path, path / "runtime", path / "tmp", path / "reports",
                              state["manager_id"], run["source_commit"])


def _loopback(host: object) -> bool:
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii")
        except UnicodeError:
            return False
    if not isinstance(host, str):
        return False
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            return address.ipv4_mapped.is_loopback
        return address.is_loopback
    except ValueError:
        return False


def database_path(database: object, run_root: Path) -> Path | None:
    """Normalize SQLite URI escapes before checking the only writable scope."""
    if isinstance(database, bytes):
        raw = os.fsdecode(database)
    elif isinstance(database, (str, os.PathLike)):
        raw = os.fspath(database)
    else:
        raise TestGuardError("test_sqlite_path_invalid")
    if raw == ":memory:":
        return None
    if raw.startswith("file:"):
        uri = urlsplit(raw)
        if uri.netloc:
            raise TestGuardError("test_sqlite_remote_uri_forbidden")
        raw = unquote(uri.path)
        if raw == ":memory:":
            return None
        if re.match(r"^/[a-zA-Z]:/", raw):
            raw = raw[1:]
    if not raw or "\x00" in raw:
        raise TestGuardError("test_sqlite_path_invalid")
    path = Path(os.path.abspath(raw))
    no_reparse(path)
    if path != run_root and not path.is_relative_to(run_root):
        raise TestGuardError("test_sqlite_outside_managed_run")
    return path


class _AudioImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Sequence[str] | None = None,
                  target: ModuleType | None = None) -> None:
        del path, target
        if fullname.split(".", 1)[0] in _REAL_AUDIO_MODULES:
            raise TestGuardError("test_real_audio_forbidden")
        return None


_ACTIVE_SQLITE_GUARDS: weakref.WeakSet[OfflineGuards] = weakref.WeakSet()
_SQLITE_AUDIT_INSTALLED = False


def _sqlite_audit(event: str, args: tuple[object, ...]) -> None:
    if event == "sqlite3.connect" and args:
        for guard in tuple(_ACTIVE_SQLITE_GUARDS):
            database_path(args[0], guard.context.run_root)


class OfflineGuards:
    """Permit mock HTTP and live listeners created by this guarded process."""

    def __init__(self, context: ManagedTestContext | LightTestContext):
        from .light_test_context import LightTestContext

        self.context = context
        self.native = context.native if isinstance(context, LightTestContext) else ()
        self._patches = ExitStack()
        self._listeners: weakref.WeakSet[socket.socket] = weakref.WeakSet()
        self._audio = _AudioImportGuard()
        self.events: list[str] = []

    def _deny(self, code: str) -> None:
        if len(self.events) < 100:
            self.events.append(code)
        raise TestGuardError(code)

    def _check_address(self, address: object) -> None:
        if "network" in self.native:
            return
        if not isinstance(address, tuple) or not address or not _loopback(address[0]):
            self._deny("test_non_loopback_network_forbidden")

    def _check_http(self, host: str, port: int) -> None:
        if "network" in self.native:
            return
        if not _loopback(host):
            self._deny("test_real_http_forbidden")
        try:
            targets = {str(ipaddress.ip_address(host.split("%", 1)[0]))}
        except ValueError:
            # A localhost request may choose IPv4 or IPv6. Every advertised
            # target must be owned; a same-number port on another address is
            # not the listener that this process created.
            targets = set()
            for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
                target = item[4][0]
                if not isinstance(target, str):
                    self._deny("test_http_listener_not_owned")
                    return
                targets.add(str(ipaddress.ip_address(target.split("%", 1)[0])))
        owned = set()
        for listener in tuple(self._listeners):
            try:
                local = listener.getsockname()
                if (listener.fileno() >= 0 and _loopback(local[0]) and local[1] == port
                        and listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1):
                    owned.add(str(ipaddress.ip_address(local[0].split("%", 1)[0])))
            except OSError:
                continue
        if targets and targets.issubset(owned):
            return
        self._deny("test_http_listener_not_owned")

    def install(self) -> OfflineGuards:
        global _SQLITE_AUDIT_INSTALLED
        import httpx

        for module_name in (() if "audio" in self.native else _REAL_AUDIO_MODULES):
            if module_name in sys.modules:
                self._deny("test_audio_backend_imported_before_guards")

        original_connect = socket.socket.connect
        original_connect_ex = socket.socket.connect_ex
        original_sendto = socket.socket.sendto
        original_getaddrinfo = socket.getaddrinfo
        original_listen = socket.socket.listen
        original_sqlite = sqlite3.connect
        original_http = http.client.HTTPConnection.connect
        original_https = http.client.HTTPSConnection.connect
        original_transport = httpx.HTTPTransport.handle_request
        original_async_transport = httpx.AsyncHTTPTransport.handle_async_request

        def connect(sock: socket.socket, address: Any) -> Any:
            self._check_address(address)
            return original_connect(sock, address)

        def connect_ex(sock: socket.socket, address: Any) -> int:
            self._check_address(address)
            return original_connect_ex(sock, address)

        def sendto(sock: socket.socket, *args: Any) -> int:
            self._check_address(args[-1])
            return original_sendto(sock, *args)

        def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
            if "network" not in self.native and host is not None and not _loopback(host):
                self._deny("test_external_dns_forbidden")
            return original_getaddrinfo(host, *args, **kwargs)

        def listen(sock: socket.socket, backlog: int = 128) -> None:
            self._check_address(sock.getsockname())
            original_listen(sock, backlog)
            self._listeners.add(sock)

        def sql_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
            database_path(database, self.context.run_root)
            return cast(sqlite3.Connection, original_sqlite(database, *args, **kwargs))

        def http_connect(connection: http.client.HTTPConnection) -> None:
            self._check_http(connection.host, connection.port or 80)
            original_http(connection)

        def https_connect(connection: http.client.HTTPSConnection) -> None:
            self._check_http(connection.host, connection.port or 443)
            original_https(connection)

        def transport(transport_self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            self._check_http(request.url.host, request.url.port or (443 if request.url.scheme == "https" else 80))
            return original_transport(transport_self, request)

        async def async_transport(transport_self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
            self._check_http(request.url.host, request.url.port or (443 if request.url.scheme == "https" else 80))
            return await original_async_transport(transport_self, request)

        for target, name, replacement in (
            (socket.socket, "connect", connect), (socket.socket, "connect_ex", connect_ex),
            (socket.socket, "sendto", sendto), (socket, "getaddrinfo", getaddrinfo),
            (socket.socket, "listen", listen), (sqlite3, "connect", sql_connect),
            (sqlite3.dbapi2, "connect", sql_connect),
            (http.client.HTTPConnection, "connect", http_connect),
            (http.client.HTTPSConnection, "connect", https_connect),
            (httpx.HTTPTransport, "handle_request", transport),
            (httpx.AsyncHTTPTransport, "handle_async_request", async_transport),
        ):
            self._patches.enter_context(patch.object(target, name, replacement))
        if "audio" not in self.native:
            sys.meta_path.insert(0, self._audio)
        if not _SQLITE_AUDIT_INSTALLED:
            # CPython emits this event for direct Connection construction too;
            # a saved sqlite3.connect alias cannot bypass the path boundary.
            sys.addaudithook(_sqlite_audit)
            _SQLITE_AUDIT_INSTALLED = True
        _ACTIVE_SQLITE_GUARDS.add(self)
        return self

    def close(self) -> None:
        if self._audio in sys.meta_path:
            sys.meta_path.remove(self._audio)
        _ACTIVE_SQLITE_GUARDS.discard(self)
        self._patches.close()


_INSTALLED: OfflineGuards | None = None


def start_verified_controller(
    program: str,
) -> tuple[subprocess.Popen[bytes], ProcessIdentity, VerifiedProgram, ManagedTestContext]:
    """The only native test exception is the finite reviewed Phone B harness.

    Never expose an argv/env/cwd override or relax GuardedPopen below. The
    capability revalidates its whole stdin and fixed source/binary digests,
    proves inherited Job membership, then registers PID plus creation time
    before any JavaScript is sent to the waiting child.
    """
    from .controller_harness import NativeHarnessError, spawn_reviewed

    context = managed_context_from_environment()
    if _INSTALLED is None or context is None or context != _INSTALLED.context:
        raise NativeHarnessError("test_native_managed_context_required")
    child, identity, verified = spawn_reviewed(program, context, _NATIVE_POPEN)
    return child, identity, verified, context


def _validate_python_options(arguments: Sequence[object]) -> None:
    """Parse interpreter options without treating -X/-W values as a script."""
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        value = os.fsdecode(argument) if isinstance(argument, bytes) else str(argument)
        if value in {"--", "-"} or not value.startswith("-"):
            return
        if value == "--check-hash-based-pycs":
            index += 2
            continue
        if value.startswith("--"):
            # Other long options are informational and cannot disable site.
            if value not in {"--help", "--help-env", "--help-xoptions", "--help-all", "--version"}:
                raise TestGuardError("test_python_option_unrecognized")
        else:
            for offset, flag in enumerate(value[1:], 1):
                if flag in {"I", "E", "S"}:
                    raise TestGuardError("test_python_guard_bypass_forbidden")
                if flag in {"c", "m"}:
                    return  # The remaining arguments belong to user code.
                if flag in {"W", "X"}:
                    if offset == len(value) - 1:
                        index += 1  # The next token is this option's value.
                    break
        index += 1


def bootstrap_site() -> None:
    """Called by this run's sitecustomize, before collection or user scripts."""
    global _INSTALLED
    deadline = time.monotonic() + 15.0
    while True:
        try:
            context = managed_context_from_environment()
            if context is None:
                raise TestGuardError("test_managed_context_missing")
            break
        except TestGuardError as exc:
            if exc.code != "test_child_not_registered" or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
    if _INSTALLED is None:
        _INSTALLED = OfflineGuards(context).install()
        # Python's Windows platform.uname lazily uses the read-only OS version
        # command. Resolve that infrastructure metadata before restricting
        # test-created tools; pytest's JUnit writer later needs platform.node.
        platform.uname()
        install_child_registration(context)


_RuntimeDirectoryChain = tuple[tuple[Path, int, int], ...]


def _runtime_directory_chain(path: Path) -> _RuntimeDirectoryChain:
    """Snapshot existing directories without resolving through aliases."""
    try:
        no_reparse(path)
        result = []
        for part in reversed((path, *path.parents)):
            info = os.lstat(part)
            if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise TestGuardError("test_child_runtime_directory_invalid")
            result.append((part, info.st_dev, info.st_ino))
        return tuple(result)
    except (OSError, NativeError, ValueError):
        raise TestGuardError("test_child_runtime_directory_invalid") from None


def _parent_runtime_for_child(
    context: ManagedTestContext, protected_chain: _RuntimeDirectoryChain,
) -> tuple[Path, _RuntimeDirectoryChain]:
    """Follow the parent's current case, never a caller's child-env override."""
    raw = os.environ.get(_RUNTIME_ENV)
    if type(raw) is not str or not raw or "\x00" in raw:
        raise TestGuardError("test_child_runtime_invalid")
    path = Path(raw)
    if not path.is_absolute() or ".." in path.parts:
        raise TestGuardError("test_child_runtime_not_absolute")
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(context.runtime_parent):
        raise TestGuardError("test_child_runtime_outside_run")
    current = _runtime_directory_chain(path)
    if current[:len(protected_chain)] != protected_chain:
        raise TestGuardError("test_child_runtime_identity_changed")
    return path, current


def install_child_registration(context: ManagedTestContext) -> None:
    """Keep Python descendants guarded and registered; reject external tools.

    Native integration tools require a separate explicit runner. Fake Popen
    fixtures remain injectable; ordinary tests cannot launch the real app/WSL.
    """
    protected = {key: os.environ[key] for key in (ROOT_ENV, RUN_ENV, OFFLINE_ENV, "PYTHONPATH",
                  "PYTHONHASHSEED", "QT_QPA_PLATFORM", "TEMP", "TMP")}
    protected_runtime_chain = _runtime_directory_chain(context.runtime_parent)

    class GuardedPopen(subprocess.Popen[bytes]):
        def __init__(self, args: Any, *positional: Any, **kwargs: Any) -> None:
            if isinstance(args, (str, bytes)) or not args or kwargs.get("shell") or positional:
                raise TestGuardError("test_external_process_forbidden")
            if Path(args[0]).resolve() != Path(sys.executable).resolve():
                raise TestGuardError("test_external_process_forbidden")
            if kwargs.get("executable") is not None and Path(kwargs["executable"]).resolve() != Path(sys.executable).resolve():
                raise TestGuardError("test_external_process_forbidden")
            if int(kwargs.get("creationflags", 0)) & (0x01000000 | 0x10):
                raise TestGuardError("test_process_breakaway_or_visible_forbidden")
            _validate_python_options(args[1:])
            # The runtime environment changes at every pytest case. Keeping a
            # bootstrap-time DATA_DIR would merge all descendants into one DB.
            # Validate the parent's current directory under the same immutable
            # managed root; explicit child env cannot select another case.
            runtime, runtime_chain = _parent_runtime_for_child(context, protected_runtime_chain)
            env = dict(os.environ if kwargs.get("env") is None else kwargs["env"])
            env.update(protected)
            env[_RUNTIME_ENV] = str(runtime)
            env.pop("PYTHONHOME", None)
            env.pop("PYTHONSTARTUP", None)
            env["PYTHONNOUSERSITE"] = "1"
            kwargs["env"] = env
            kwargs["creationflags"] = int(kwargs.get("creationflags", 0)) | 0x08000000
            super().__init__(args, **kwargs)
            try:
                # Fail before registration releases the child's bootstrap if
                # any directory was replaced during process creation.
                if _runtime_directory_chain(runtime) != runtime_chain:
                    raise TestGuardError("test_child_runtime_identity_changed")
                from .artifacts import ArtifactManager
                with ArtifactManager(context.manager_root) as manager:
                    manager.attach_process(context.run_id, self.pid)
            except BaseException as failure:
                # The outer test Job still owns a child whose exit is unknown.
                # A failed terminate must not skip observing the original child.
                try:
                    self.kill()
                except BaseException as error:
                    failure.add_note(f"Descendant termination unconfirmed: {type(error).__name__}")
                try:
                    self.wait(timeout=5)
                except BaseException as error:
                    failure.add_note(f"Descendant exit unconfirmed: {type(error).__name__}")
                else:
                    try:
                        handle = getattr(self, "_handle", None)
                        if handle is not None:
                            handle.Close()
                    except BaseException as error:
                        failure.add_note(f"Descendant handle close unconfirmed: {type(error).__name__}")
                raise

    if _INSTALLED is None:
        raise TestGuardError("test_guards_not_installed")
    _INSTALLED._patches.enter_context(patch.object(subprocess, "Popen", GuardedPopen))
