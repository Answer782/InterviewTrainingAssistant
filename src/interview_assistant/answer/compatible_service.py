"""Local credentials and an explicit, synthetic check for a compatible service."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import struct
import zlib
from dataclasses import dataclass, replace
from hashlib import sha256

from ..native_http_budget import LedgerInvalid, atomic_json
from ..security import DeepSeekKeyStoreError
from ..storage.dpapi import SecretProtectionError, UserSecretFile
from .deepseek_api import (
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    DeepSeekCleanupTimeoutError,
    DeepSeekTransportCleanupError,
    safe_deepseek_failure_code,
)
from .service_presets import ANSWER_SERVICE_PRESETS, find_answer_preset
from .service_profile import compatible_payload, normalize_answer_endpoint, normalize_answer_profile


def _compatible_key(value: str) -> str:
    key = value.strip()
    if len(key) > 1024 or key and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
        raise DeepSeekKeyStoreError("答题服务密钥格式无效。")
    return key


class CompatibleAnswerKeyStore:
    """Keep credentials on their exact endpoint, with sharing for preset providers."""

    def __init__(self, paths, endpoint: str, *, slot: str = "answer", secret_file_factory=UserSecretFile):
        if slot not in ("answer", "screenshot"):
            raise ValueError("ANSWER-SERVICE-ROLE")
        endpoint = normalize_answer_endpoint(endpoint)
        digest = sha256(endpoint.encode("utf-8")).hexdigest()
        self.path = paths.config / f"{slot}-{digest}.dpapi"
        self._file = secret_file_factory(self.path)
        self._sources = ((self.path, self._file),)
        if any(preset.matches_endpoint(endpoint) for preset in ANSWER_SERVICE_PRESETS):
            other = "screenshot" if slot == "answer" else "answer"
            fallback = paths.config / f"{other}-{digest}.dpapi"
            self._sources += ((fallback, secret_file_factory(fallback)),)

    def read(self) -> str:
        try:
            for _, secret in self._sources:
                raw = secret.load()
                if raw is not None:
                    return raw.decode("utf-8")
            return ""
        except (OSError, SecretProtectionError, UnicodeError):
            raise DeepSeekKeyStoreError("已保存的答题服务密钥无法读取。") from None

    def credential_version(self) -> tuple[str, int, int] | None:
        """Identify the protected file used by this role, without loading its contents."""
        for path, _ in self._sources:
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            except OSError:
                return None
            return path.name, info.st_mtime_ns, info.st_ino
        return None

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
    speed_requested: str = ""
    speed_verified: bool = False


class AnswerServiceChecks:
    """Retain safe local outcomes for a particular request and protected key revision."""

    _LIMIT = 64
    _MAX_BYTES = 24 * 1024

    def __init__(self, paths):
        config = getattr(paths, "config", None)
        self._path = config / "answer-service-checks.json" if config is not None else None
        self._saved = self._load()
        self._reports = {}

    @staticmethod
    def _prefix(slot, image):
        return f"{slot}:{'image' if image else 'text'}:"

    def _id(self, profile, slot, image):
        payload = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return self._prefix(slot, image) + sha256(payload).hexdigest()

    def _load(self):
        if self._path is None:
            return {}
        try:
            with self._path.open("rb") as handle:
                raw = handle.read(self._MAX_BYTES + 1)
            records = json.loads(raw) if len(raw) <= self._MAX_BYTES else None
        except (OSError, ValueError, RecursionError):
            return {}
        if not isinstance(records, dict) or len(records) > self._LIMIT:
            return {}
        return {
            key: (tuple(value[0]), value[1], value[2])
            for key, value in records.items()
            if len(key) <= 100 and isinstance(value, list) and len(value) == 3
            and isinstance(value[0], list) and len(value[0]) == 3
            and isinstance(value[0][0], str) and len(value[0][0]) <= 100
            and all(type(part) is int for part in value[0][1:])
            and isinstance(value[1], str) and len(value[1]) <= 19
            and type(value[2]) is bool
        }

    def has_checks(self, *, slot, image):
        return any(key.startswith(self._prefix(slot, image)) for key in self._saved)

    def lookup(self, profile, version, *, slot, image):
        key = self._id(profile, slot, image)
        saved = self._saved.get(key)
        if saved is None or saved[0] != version:
            return None
        _, checked, succeeded = saved
        report = self._reports.get(key)
        if report is None:
            report = CompatibleAnswerProbe(profile["model"], "image" if image else "text", succeeded=succeeded)
        return checked, report

    def record(self, profile, version, checked, report, *, slot, image):
        key = self._id(profile, slot, image)
        self._saved.pop(key, None)
        self._saved[key] = version, checked, report.succeeded
        self._reports[key] = report
        if len(self._saved) > self._LIMIT:
            oldest = next(iter(self._saved))
            del self._saved[oldest]
            self._reports.pop(oldest, None)
        if self._path is not None:
            try:
                # Keep only identity and status. Provider response details stay in memory.
                atomic_json(self._path, self._saved, max_bytes=self._MAX_BYTES)
            except (OSError, LedgerInvalid):
                pass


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
        "max_tokens": 1024 if profile["reasoning_effort"] or find_answer_preset(profile) else 32,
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
    reported_model = _reported_model(response, key)
    speed_requested = ""
    speed_verified = False
    if valid:
        preset = find_answer_preset(profile)
        if preset and payload["model"] == "kimi-k3.1-pro-highspeed":
            speed_requested = "高速版"
            speed_verified = reported_model == payload["model"]
        elif preset and payload.get("speed") == "fast":
            speed_requested = "Fast"
            speed_verified = response.get("speed") == "fast"
        elif preset and (service_tier := payload.get("service_tier")) in ("priority", "ultrafast"):
            speed_requested = "Ultrafast" if service_tier == "ultrafast" else "Fast"
            speed_verified = response.get("service_tier") == service_tier
    return replace(
        report, succeeded=valid, reported_model=reported_model,
        speed_requested=speed_requested, speed_verified=speed_verified,
        reasoning_reported=bool(valid and report.reasoning_effort
                                and response.get("reasoning_effort") == report.reasoning_effort),
        error_code="" if valid else "probe_bad_ack",
    )
