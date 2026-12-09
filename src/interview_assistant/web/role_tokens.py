"""Stable Windows-user-scoped phone tokens, independent of HTTP servers.

Existing files retain their values. Only absent files create credentials;
corrupt or unreadable files fail instead of silently re-pairing the phones.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ..mobile.dual_phone import RoleTokenSet, _validate_token
from ..storage.dpapi import (
    SecretProtectionError,
    UserSecretFile,
    protect_for_current_user,
    unprotect_for_current_user,
)


class TokenStoreError(OSError):
    """The durable mobile pairing token cannot be read or validated."""


def _load_or_create_token(path: Path | None) -> str:
    """Read one durable token, creating it only when the file is absent.

    An existing but unreadable/corrupt token file is an operational failure,
    not permission to silently generate a competing token.  Silent creation
    was the source of hard-to-diagnose launcher/GUI token divergence.
    """

    if path is None:
        return _new_token()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return _read_persisted_token(path)
    except FileNotFoundError:
        # Two desktop shortcut clicks can construct two Launcher objects
        # before either fixed port has been claimed.  Serialize only the
        # missing-file creation and re-read after the lock; otherwise each
        # process can generate a different value and the process that wins
        # the port race may not own the value left on disk.
        with _token_creation_lock(path):
            try:
                return _read_persisted_token(path)
            except FileNotFoundError:
                value = _new_token()
                _persist_token(path, value)
                return value


@contextmanager
def _token_creation_lock(path: Path):
    """Serialize first-token creation across concurrently launched processes.

    The lock is a narrowly scoped sibling file, acquired with ``O_EXCL`` so
    it works for the frozen Windows build without another dependency.  A
    stale marker from a killed process is recoverable after a bounded age;
    failure to acquire it is reported instead of silently creating a second
    pairing token.
    """

    lock_path = Path(path).with_name(f".{Path(path).name}.create.lock")
    deadline = time.monotonic() + 5.0
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError:
            try:
                age = max(0.0, time.time() - lock_path.stat().st_mtime)
            except FileNotFoundError:
                continue
            if age > 30.0:
                try:
                    lock_path.unlink()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    raise TokenStoreError("手机令牌创建锁无法释放。") from exc
            elif time.monotonic() >= deadline:
                raise TokenStoreError("手机令牌创建锁超时，请稍后重新启动。") from None
            else:
                time.sleep(0.05)
        except OSError as exc:
            raise TokenStoreError("手机令牌创建锁无法创建。") from exc
    try:
        yield
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            # The token itself is already durable.  A later startup can
            # recover this narrowly scoped stale marker by age.
            pass


def _read_persisted_token(path: Path) -> str:
    """Read and migrate one directly requested credential."""

    value, plaintext = _read_token_file(path)
    if plaintext:
        _persist_token(path, value)
    return value


def _read_token_file(path: Path, *, role_file: bool = False) -> tuple[str, bool]:
    """Validate a saved credential without writing its migration."""

    path = Path(path)
    try:
        stored = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise TokenStoreError(f"无法读取手机令牌文件：{path}") from exc

    stored = stored.rstrip("\r\n") if role_file else stored.strip()
    value = _decode_persisted_token(stored)
    if role_file:
        try:
            _validate_token(value)
        except ValueError as exc:
            raise TokenStoreError("手机令牌文件存在但内容无效。") from exc
    else:
        value = value.strip()
        if not _is_valid_token(value):
            raise TokenStoreError("手机令牌文件存在但内容无效。")

    return value, not stored.startswith("dpapi-v1:")


def _read_optional_token(path: Path | None, *, role_file: bool = False) -> tuple[str | None, bool]:
    if path is not None:
        try:
            return _read_token_file(path, role_file=role_file)
        except FileNotFoundError:
            pass
    return None, False


def _new_token(*, excluding: str = "") -> str:
    value = secrets.token_urlsafe(32)
    while value == excluding:
        value = secrets.token_urlsafe(32)
    return value


def _is_valid_token(value: str, *, minimum_length: int = 24) -> bool:
    return minimum_length <= len(value) <= 128 and value.isascii() and all(
        character.isalnum() or character in "-_" for character in value
    )


def _persist_token(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("dpapi-v1:" + base64.b64encode(protect_for_current_user(value.encode("utf-8"))).decode("ascii") + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _decode_persisted_token(value: str) -> str:
    if not value.startswith("dpapi-v1:"):
        return value
    try:
        protected = base64.b64decode(value.removeprefix("dpapi-v1:"), validate=True)
        return unprotect_for_current_user(protected).decode("utf-8")
    except (OSError, ValueError, UnicodeError):
        return ""


def _valid_role_token(value: object) -> bool:
    try:
        _validate_token(value)
    except ValueError:
        return False
    return True


def _persist_role_pair(
    viewer_path: Path | None,
    controller_path: Path | None,
    viewer_token: str,
    controller_token: str,
) -> None:
    """Persist both role credentials before changing the live pair.

    The files are separate because the existing settings layout already gives
    each credential its own DPAPI envelope.  If the second write fails, the
    original bytes are restored so a restart cannot observe a half-rotated
    pair.  The live in-memory pair is changed only after both writes succeed.
    """

    paths = [(viewer_path, viewer_token), (controller_path, controller_token)]
    old: dict[Path, bytes | None] = {}
    written: list[Path] = []
    try:
        for path, value in paths:
            if path is None:
                continue
            old[path] = path.read_bytes() if path.is_file() else None
            _persist_token(path, value)
            written.append(path)
    except BaseException:
        for path in written:
            previous = old.get(path)
            try:
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(previous)
            except OSError:
                # The original exception remains the authoritative failure;
                # the next startup will fail closed if restoration was lost.
                pass
        raise


def load_or_create_role_tokens(
    viewer_path: Path | None,
    controller_path: Path | None,
    *,
    legacy_path: Path | None = None,
    pair_path: Path | None = None,
) -> RoleTokenSet:
    """Load a pair, migrating the old single token only into viewer scope."""

    if pair_path is not None:
        try:
            data = UserSecretFile(pair_path).load()
            if data is not None:
                pair = json.loads(data)
                if not isinstance(pair, list) or len(pair) != 2 or not all(map(_valid_role_token, pair)):
                    raise ValueError("invalid role pair")
                return RoleTokenSet(*pair)
        except (OSError, SecretProtectionError, ValueError) as exc:
            raise TokenStoreError("无法读取已保存的手机令牌。") from exc

    # Read both sources before migrating either. A corrupt second role must
    # not rewrite a valid first role's original file on a failed start.
    stored_viewer, viewer_plaintext = _read_optional_token(viewer_path, role_file=True)
    stored_controller, controller_plaintext = _read_optional_token(controller_path, role_file=True)
    legacy_viewer, legacy_plaintext = _read_optional_token(legacy_path if stored_viewer is None else None)
    viewer = stored_viewer
    if viewer is None and legacy_viewer is not None and _valid_role_token(legacy_viewer):
        viewer = legacy_viewer
    if viewer is None:
        # A short legacy single token is still readable and gets its original
        # envelope migration. Only the missing viewer role needs a new value.
        viewer = _new_token(excluding=stored_controller or "")
    controller = stored_controller if stored_controller is not None else _new_token(excluding=viewer)
    try:
        pair = RoleTokenSet(viewer, controller)
    except ValueError as exc:
        # The complete pair must be valid before the first migration write.
        raise TokenStoreError("无法读取已保存的手机令牌。") from exc

    if legacy_plaintext:
        _persist_token(legacy_path, legacy_viewer)
    if viewer_path is not None and (viewer_plaintext or viewer != stored_viewer):
        _persist_token(viewer_path, viewer)
    if controller_path is not None and (controller_plaintext or controller != stored_controller):
        _persist_token(controller_path, controller)
    return pair


def save_new_role_pair(path: Path) -> tuple[str, str]:
    """Commit both new credentials in one atomic DPAPI file before publishing them."""
    pair = RoleTokenSet.generate().snapshot()
    UserSecretFile(path).save(json.dumps(pair).encode("utf-8"))
    return pair


def stage_new_role_pair(path: Path) -> tuple[tuple[str, str], Path]:
    """Prepare the encrypted pair without replacing the active token file."""
    pair = RoleTokenSet.generate().snapshot()
    return pair, UserSecretFile(path).stage(json.dumps(pair).encode("utf-8"))
