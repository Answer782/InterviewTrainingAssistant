"""Local credentials and an explicit, synthetic check for a compatible service."""

from __future__ import annotations

import asyncio
import base64
import secrets
import struct
import zlib
from dataclasses import dataclass, replace
from hashlib import sha256

from ..security import DeepSeekKeyStoreError
from ..storage.dpapi import SecretProtectionError, UserSecretFile
from .deepseek_api import (
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    DeepSeekCleanupTimeoutError,
    DeepSeekTransportCleanupError,
    safe_deepseek_failure_code,
)
from .service_profile import compatible_payload, normalize_answer_endpoint, normalize_answer_profile


def _compatible_key(value: str) -> str:
    key = value.strip()
    if len(key) > 1024 or key and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
        raise DeepSeekKeyStoreError("答题服务密钥格式无效。")
    return key


class CompatibleAnswerKeyStore:
    """Protect each credential for one selected endpoint and answer role."""

    def __init__(self, paths, endpoint: str, *, slot: str = "answer", secret_file_factory=UserSecretFile):
        if slot not in ("answer", "screenshot"):
            raise ValueError("ANSWER-SERVICE-ROLE")
        digest = sha256(normalize_answer_endpoint(endpoint).encode("utf-8")).hexdigest()
        self.path = paths.config / f"{slot}-{digest}.dpapi"
        self._file = secret_file_factory(self.path)

    def read(self) -> str:
        try:
            raw = self._file.load()
            return raw.decode("utf-8") if raw is not None else ""
        except (OSError, SecretProtectionError, UnicodeError):
            raise DeepSeekKeyStoreError("已保存的答题服务密钥无法读取。") from None

    def write(self, key: str) -> None:
        key = _compatible_key(key)
        try:
            if key:
                self._file.save(key.encode("utf-8"))
            else:
                self._file.delete()
        except (OSError, SecretProtectionError):
            raise DeepSeekKeyStoreError("答题服务密钥无法保存。") from None

    def configured(self) -> bool:
        return bool(self.read())


@dataclass(frozen=True, slots=True)
class CompatibleAnswerProbe:
    configured_model: str
    kind: str
    reported_model: str = ""
    succeeded: bool = False
    reasoning_effort: str = ""
    reasoning_reported: bool = False
    error_code: str = ""


def make_compatible_client(profile, key_getter, *, client_factory=DeepSeekApiClient, **options):
    return client_factory(
        compatible_endpoint=profile["endpoint"], key_getter=key_getter, **options,
    )


def _probe_image_url(rgb: bytes) -> str:
    def png_chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    size = 128
    pixels = (b"\x00" + rgb * size) * size
    png = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(pixels))
        + png_chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _reported_model(response: dict[str, object], key: str) -> str:
    model = response.get("model")
    return (model if isinstance(model, str) and 0 < len(model) <= 160 and model.isprintable()
            and key not in model else "")


async def probe_compatible_answer(
    profile: dict[str, str], key: str, *, image: bool = False,
    stop_requested=None, on_cleanup_failure=None, client_factory=DeepSeekApiClient,
) -> CompatibleAnswerProbe:
    """Send synthetic input only. A successful probe verifies just its tested mode."""
    profile = normalize_answer_profile(profile)
    if not profile:
        raise ValueError("ANSWER-SERVICE-PROFILE")
    report = CompatibleAnswerProbe(
        profile["model"], "image" if image else "text", reasoning_effort=profile["reasoning_effort"],
    )
    try:
        key = _compatible_key(key)
    except DeepSeekKeyStoreError:
        return replace(report, error_code="key_invalid")
    if not key:
        return replace(report, error_code="key_missing")

    def check_active() -> None:
        if stop_requested is not None and stop_requested():
            raise asyncio.CancelledError("settings_preflight_stopped")

    check_active()
    if image:
        expected, rgb = secrets.choice((
            ("red", b"\xff\x00\x00"), ("green", b"\x00\xff\x00"), ("blue", b"\x00\x00\xff"),
        ))
        content = [
            {"type": "text", "text": "Name the color in the center. Reply with one English color word."},
            {"type": "image_url", "image_url": {"url": _probe_image_url(rgb)}},
        ]
    else:
        expected, content = "ok", "Reply with the single word OK."
    payload = compatible_payload(profile, {
        "messages": [{"role": "user", "content": content}], "stream": False,
        "max_tokens": 1024 if profile["reasoning_effort"] else 32,
    })
    client = make_compatible_client(profile, lambda: key, timeout_seconds=20, client_factory=client_factory)
    response = {}
    failure = ""
    try:
        async with asyncio.timeout(20):
            response = await client.post_json(
                "/chat/completions", payload, purpose="settings_probe", before_request_dispatch=check_active,
                first_content_timeout_seconds=20,
            )
    except asyncio.CancelledError as error:
        if getattr(error, "cleanup_errors", ()) and on_cleanup_failure is not None:
            on_cleanup_failure()
        raise
    except (DeepSeekCleanupTimeoutError, DeepSeekTransportCleanupError):
        failure = "resource_close_unconfirmed"
        if on_cleanup_failure is not None:
            on_cleanup_failure()
    except DeepSeekApiUnavailable as error:
        failure = safe_deepseek_failure_code(error.code)
    except TimeoutError:
        failure = "request_timeout"
    finally:
        try:
            await client.aclose()
        except (RuntimeError, TimeoutError, OSError):
            failure = "resource_close_unconfirmed"
            if on_cleanup_failure is not None:
                on_cleanup_failure()
    if failure:
        return replace(report, error_code=failure)

    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    message = choice.get("message") if isinstance(choice, dict) else None
    output = message.get("content") if isinstance(message, dict) else None
    valid = (isinstance(output, str) and output.strip().rstrip(".!。！").lower() == expected
             and choice.get("finish_reason") == "stop")
    return replace(
        report, succeeded=valid, reported_model=_reported_model(response, key),
        reasoning_reported=bool(valid and report.reasoning_effort
                                and response.get("reasoning_effort") == report.reasoning_effort),
        error_code="" if valid else "probe_bad_ack",
    )
