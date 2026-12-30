"""Small local secret-file boundary used by the DeepSeek transport."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from .paths import RuntimePaths
from .storage.dpapi import SecretProtectionError, UserSecretFile


class DeepSeekKeyStoreError(RuntimeError):
    """A sanitized persistence error that never contains key material."""


class _SecretFile(Protocol):
    path: Path

    def save(self, value: bytes) -> None: ...

    def create(self, value: bytes) -> bool: ...

    def load(self) -> bytes | None: ...

    def delete(self) -> None: ...


class DeepSeekKeyStore:
    """Persist the user's DeepSeek key with user-scoped Windows DPAPI.

    Existing plaintext files are migrated conservatively: the protected copy
    is written and read back before the legacy file is removed.  If migration
    cannot complete, the legacy value remains usable for this process and the
    caller can inspect :attr:`migration_pending`; no secret is included in an
    exception or status string.
    """

    filename = "deepseek_api_key.dpapi"
    legacy_filename = "deepseek_api_key.txt"

    def __init__(
        self,
        paths: RuntimePaths,
        *,
        secret_file_factory: Callable[[Path], _SecretFile] = UserSecretFile,
    ) -> None:
        self.path = paths.deepseek_key_file
        self.legacy_path = paths.legacy_deepseek_key_file
        self._secret_file = secret_file_factory(self.path)
        self.migration_pending = False
        self.last_error = ""

    @staticmethod
    def _decode(value: bytes) -> str:
        try:
            return value.decode("utf-8-sig").strip()
        except UnicodeError as exc:
            raise DeepSeekKeyStoreError("DeepSeek Key 受保护数据编码无效。") from exc

    def _read_legacy(self) -> str:
        try:
            return self.legacy_path.read_text(encoding="utf-8-sig").strip()
        except FileNotFoundError:
            return ""
        except (OSError, UnicodeError):
            self.last_error = "legacy_key_unreadable"
            return ""

    def _finish_legacy_migration(self, current: str) -> None:
        legacy = self._read_legacy()
        if not legacy and not self.last_error:
            return
        if legacy == current:
            try:
                self.legacy_path.unlink(missing_ok=True)
                return
            except OSError:
                pass
        # A differing value cannot be identified as the migrated copy.
        self.migration_pending = True
        self.last_error = "legacy_key_migration_pending"

    def _read_protected(self) -> str | None:
        try:
            protected = self._secret_file.load()
        except (OSError, SecretProtectionError, DeepSeekKeyStoreError):
            self.last_error = "protected_key_unreadable"
            return ""
        if protected is None:
            return None
        try:
            current = self._decode(protected)
        except DeepSeekKeyStoreError:
            self.last_error = "protected_key_invalid"
            return ""
        if current:
            self._finish_legacy_migration(current)
        return current

    def read(self) -> str:
        self.migration_pending = False
        self.last_error = ""
        current = self._read_protected()
        if current is not None:
            return current

        legacy = self._read_legacy()
        if not legacy:
            return ""
        try:
            # Migration has no authority to overwrite a key another caller published.
            if not self._secret_file.create(legacy.encode("utf-8")):
                return self._read_protected() or ""
            verified = self._secret_file.load()
            current = self._decode(verified) if verified is not None else ""
            if not current:
                raise DeepSeekKeyStoreError("DeepSeek Key 迁移回读验证失败。")
            self._finish_legacy_migration(current)
            return current
        except (OSError, SecretProtectionError, DeepSeekKeyStoreError):
            # Compatibility is preserved without deleting the only copy.  A
            # later read retries migration; diagnostics expose only a code.
            self.migration_pending = True
            self.last_error = "legacy_key_migration_pending"
        return legacy

    def configured(self) -> bool:
        return bool(self.read())

    def write(self, key: str) -> None:
        if type(key) is not str:
            raise DeepSeekKeyStoreError("DeepSeek Key 必须是文本。")
        value = key.strip()
        if not value:
            self.delete()
            return
        try:
            raw = value.encode("utf-8")
            self._secret_file.save(raw)
            if self._secret_file.load() != raw:
                raise DeepSeekKeyStoreError("DeepSeek Key 保存回读验证失败。")
            self.legacy_path.unlink(missing_ok=True)
        except (OSError, SecretProtectionError, UnicodeError) as exc:
            raise DeepSeekKeyStoreError("DeepSeek Key 无法安全保存到 DPAPI 文件。") from exc
        self.migration_pending = False
        self.last_error = ""

    def delete(self) -> None:
        errors: list[BaseException] = []
        for operation in (
            self._secret_file.delete,
            lambda: self.legacy_path.unlink(missing_ok=True),
        ):
            try:
                operation()
            except OSError as exc:
                errors.append(exc)
        if errors:
            raise DeepSeekKeyStoreError("DeepSeek Key 文件未能全部删除。") from errors[0]
        self.migration_pending = False
        self.last_error = ""
