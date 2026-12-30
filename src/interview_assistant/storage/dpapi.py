"""Windows-user scoped protection for sensitive local speaker embeddings."""

from __future__ import annotations

import ctypes
import os
import tempfile
from pathlib import Path


class SecretProtectionError(RuntimeError):
    pass


if os.name == "nt":

    class _DataBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def protect_for_current_user(value: bytes, description: str = "InterviewTrainingAssistant") -> bytes:
    """Protect bytes with Windows DPAPI; never write the plaintext to disk."""

    if os.name != "nt":
        raise SecretProtectionError("当前系统不是 Windows，无法使用 DPAPI。")
    if not value:
        raise ValueError("不能保护空数据。")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    source = ctypes.create_string_buffer(value)
    source_blob = _DataBlob(len(value), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    output_blob = _DataBlob()
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.c_wchar_p,
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptProtectData.restype = ctypes.c_bool
    if not crypt32.CryptProtectData(
        ctypes.byref(source_blob),
        description,
        None,
        None,
        None,
        0,
        ctypes.byref(output_blob),
    ):
        raise SecretProtectionError(f"DPAPI 保护失败：{ctypes.get_last_error()}")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        kernel32.LocalFree(output_blob.pbData)


def unprotect_for_current_user(value: bytes) -> bytes:
    if os.name != "nt":
        raise SecretProtectionError("当前系统不是 Windows，无法使用 DPAPI。")
    if not value:
        raise ValueError("不能解保护空数据。")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    source = ctypes.create_string_buffer(value)
    source_blob = _DataBlob(len(value), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    output_blob = _DataBlob()
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.POINTER(ctypes.c_wchar_p),
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptUnprotectData.restype = ctypes.c_bool
    if not crypt32.CryptUnprotectData(
        ctypes.byref(source_blob),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(output_blob),
    ):
        raise SecretProtectionError(f"DPAPI 解保护失败：{ctypes.get_last_error()}")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        kernel32.LocalFree(output_blob.pbData)


class UserSecretFile:
    """Atomic file wrapper for protected bytes in the user-local runtime area."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def save(self, value: bytes) -> None:
        temporary = self.stage(value)
        try:
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def create(self, value: bytes) -> bool:
        """Publish a protected file only if the target is still vacant."""
        temporary = self.stage(value)
        try:
            if os.name == "nt":
                temporary.rename(self.path)
            else:
                os.link(temporary, self.path)
        except FileExistsError:
            return False
        finally:
            temporary.unlink(missing_ok=True)
        return True

    def stage(self, value: bytes) -> Path:
        """Prepare a protected temporary file for the caller's atomic commit."""
        protected = protect_for_current_user(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        staged = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(protected)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        return staged

    def load(self) -> bytes | None:
        if not self.path.exists():
            return None
        try:
            return unprotect_for_current_user(self.path.read_bytes())
        except (OSError, ValueError, SecretProtectionError) as exc:
            # An empty file is corrupt, never equivalent to an absent file.
            raise SecretProtectionError("读取受保护资料失败。") from exc

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)
