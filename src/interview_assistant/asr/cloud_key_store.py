"""Separate user-protected cloud speech key store; never shares answer keys."""

from __future__ import annotations

from pathlib import Path

from ..storage.dpapi import SecretProtectionError, UserSecretFile


class CloudCredentialError(RuntimeError):
    """Content-free credential storage or decoding failure."""


class CloudAsrKeyStore:
    filename = "cloud_asr_api_key.dpapi"

    def __init__(self, config_dir: Path) -> None:
        self._file = UserSecretFile(config_dir / self.filename)

    def read(self) -> str:
        try:
            value = self._file.load()
            return "" if value is None else value.decode("utf-8").strip()
        except (OSError, UnicodeError, SecretProtectionError):
            raise CloudCredentialError("ASR-CREDENTIAL-READ") from None

    def write(self, key: str) -> None:
        value = key.strip().encode("utf-8")
        if not value or len(value) > 4096:
            raise CloudCredentialError("ASR-CREDENTIAL-INVALID")
        try:
            self._file.save(value)
            if self._file.load() != value:
                raise CloudCredentialError("ASR-CREDENTIAL-READBACK")
        except (OSError, SecretProtectionError):
            raise CloudCredentialError("ASR-CREDENTIAL-WRITE") from None
