"""Local credentials and an explicit, synthetic check for a compatible service."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import secrets
import struct
import zlib
from contextlib import aclosing
from dataclasses import dataclass, replace
from hashlib import sha256
from threading import RLock
from time import monotonic

from ..native_http_budget import LedgerInvalid, atomic_json
from ..security import DeepSeekKeyStore, DeepSeekKeyStoreError
from ..storage.dpapi import SecretProtectionError, UserSecretFile
from .deepseek_api import (
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    DeepSeekCleanupTimeoutError,
    DeepSeekTransportCleanupError,
    classify_sse_error,
    safe_deepseek_failure_code,
    wire_choices,
)
from .service_presets import (
    DEEPSEEK_ENDPOINT,
    DEEPSEEK_ENDPOINTS,
    KIMI_TIER_MODELS,
    OPENAI_ENDPOINT,
    find_answer_preset,
)
from .service_profile import (
    compatible_payload,
    is_official_flash,
    normalize_answer_endpoint,
    normalize_answer_profile,
)


def _compatible_key(value: str) -> str:
    key = value.strip()
    if len(key) > 1024 or key and (not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)):
        raise DeepSeekKeyStoreError("答题服务密钥格式无效。")
    return key


class CompatibleAnswerKeyStore:
    """Use one protected key per canonical endpoint, preserving distinct legacy pairs."""

    _write_lock = RLock()

    def __init__(self, paths, endpoint: str, *, slot: str = "answer", credential_source: str = "",
                 secret_file_factory=UserSecretFile):
        if slot not in ("answer", "screenshot"):
            raise ValueError("ANSWER-SERVICE-ROLE")
        endpoint = normalize_answer_endpoint(endpoint)
        if credential_source != "" and (credential_source != "official" or endpoint != DEEPSEEK_ENDPOINT):
            raise ValueError("ANSWER-SERVICE-PROFILE")
        self._native_source = credential_source == "official"
        digest = sha256(endpoint.encode("utf-8")).hexdigest()
        self.path = paths.config / f"{slot}-{digest}.dpapi"
        self._file = secret_file_factory(self.path)
        other = "screenshot" if slot == "answer" else "answer"
        fallback = paths.config / f"{other}-{digest}.dpapi"
        self._sources = ((self.path, self._file), (fallback, secret_file_factory(fallback)))
        # Only the two exact official bases can share the pre-existing native credential.
        self._official = (DeepSeekKeyStore(paths, secret_file_factory=secret_file_factory)
                          if endpoint in DEEPSEEK_ENDPOINTS else None)

    def _uses_official(self) -> bool:
        if self._native_source:
            return True
        # Keep a previously independent per-role file. Otherwise prefer the native key
        # to an unrelated, independently configured screenshot key on that endpoint.
        return (self._official is not None and not self.path.exists()
                and (self._official.path.exists() or self._official.legacy_path.exists()
                     or not self._sources[1][0].exists()))

    def independent(self) -> bool:
        """An existing pair with different values continues to use separate credentials."""
        try:
            own, other = (secret.load() if path.exists() else None for path, secret in self._sources)
            if own is not None and other is not None:
                return own != other
            if self._official and (own is not None or other is not None):
                shared = self._official.read()
                return bool(shared) and shared.encode("utf-8") != (own if own is not None else other)
            return False
        except (OSError, SecretProtectionError, ValueError):
            raise DeepSeekKeyStoreError("已保存的答题服务密钥无法读取。") from None

    def read(self) -> str:
        try:
            if self._uses_official():
                key = self._official.read()
                if not key and self._official.last_error:
                    raise DeepSeekKeyStoreError("已保存的答题服务密钥无法读取。")
                return key
            for _, secret in self._sources:
                raw = secret.load()
                if raw is not None:
                    return raw.decode("utf-8")
            return ""
        except (OSError, SecretProtectionError, ValueError):
            raise DeepSeekKeyStoreError("已保存的答题服务密钥无法读取。") from None

    def credential_version(self) -> tuple[str, int, int] | None:
        """Identify the protected file used by this role, without loading its contents."""
        paths = ((self._official.path, self._official.legacy_path) if self._uses_official()
                 else (path for path, _ in self._sources))
        for path in paths:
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
            # Resolve the current owner at save time. Editors may predate the first
            # save in the opposite tab. Never overwrite a distinct legacy key.
            with self._write_lock:
                if self._uses_official():
                    self._official.write(key)
                    return
                target = self._file
                other_path, other_file = self._sources[1]
                if other_path.exists():
                    if not self.path.exists():
                        target = other_file
                    elif not self.independent():
                        # Retire the duplicate first so a failed replace leaves
                        # the previous shared value available through both slots.
                        other_file.delete()
                if key:
                    target.save(key.encode("utf-8"))
                else:
                    target.delete()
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
    first_content_ms: int | None = None
    elapsed_ms: int | None = None
    requested_model: str = ""

    @property
    def echo_differs(self) -> bool:
        if self.error_code == "probe_model_mismatch":
            return True
        requested = self.requested_model or self.configured_model
        return bool(self.succeeded and self.reported_model
                    and not model_echo_matches(requested, self.reported_model))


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
        # A legacy JSON-only probe cannot establish streaming support.
        return f"sse:{slot}:{'image' if image else 'text'}:"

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
            key: (tuple(value[0]), value[1], value[2], *(value[3:] or ["", False]))
            for key, value in records.items()
            if len(key) <= 100 and isinstance(value, list) and len(value) in {3, 5}
            and (len(value) == 3 or (isinstance(value[3], str) and len(value[3]) == 32 and type(value[4]) is bool))
            and isinstance(value[0], list) and len(value[0]) == 3
            and isinstance(value[0][0], str) and len(value[0][0]) <= 100
            and all(type(part) is int for part in value[0][1:])
            and isinstance(value[1], str) and len(value[1]) <= 19
            and type(value[2]) is bool
        }

    @staticmethod
    def _route(profile):
        # Do not persist endpoint names or compare unrelated models on the same account.
        identity = [profile.get(field, "") for field in ("endpoint", "model")]
        return sha256(json.dumps(identity).encode()).hexdigest()[:32]

    def unchecked_reason(self, profile, version, *, slot, image):
        saved = self._saved.get(self._id(profile, slot, image))
        if saved is not None and saved[0] != version:
            return "密钥已换"
        prefix, route = self._prefix(slot, image), self._route(profile)
        for key, record in reversed(self._saved.items()):
            if key.startswith(prefix) and record[3] == route:
                return "参数已改" if record[0] == version else "密钥已换"
        return "未测"

    def lookup(self, profile, version, *, slot, image):
        key = self._id(profile, slot, image)
        saved = self._saved.get(key)
        if saved is None or saved[0] != version:
            return None
        _, checked, succeeded, _, mismatch = saved
        report = self._reports.get(key)
        if report is None:
            report = CompatibleAnswerProbe(profile["model"], "image" if image else "text", succeeded=succeeded,
                                           error_code="probe_model_mismatch" if mismatch else "")
        return checked, report

    def record(self, profile, version, checked, report, *, slot, image):
        key = self._id(profile, slot, image)
        self._saved.pop(key, None)
        self._saved[key] = version, checked, report.succeeded, self._route(profile), report.echo_differs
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
    if is_official_flash(profile):
        if key_getter is None:
            raise ValueError("ANSWER-SERVICE-CREDENTIAL-REQUIRED")
        return client_factory(key_getter=key_getter, **options)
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


def synthetic_image_check():
    """Generate a fresh known image locally without using any screen or project data."""
    expected, rgb = secrets.choice((
        ("red", b"\xff\x00\x00"), ("green", b"\x00\xff\x00"), ("blue", b"\x00\x00\xff"),
    ))
    return expected, [
        {"type": "text", "text": "Name the color in the center. Reply with one English color word."},
        {"type": "image_url", "image_url": {"url": _probe_image_url(rgb)}},
    ]


def _reported_model(response: dict[str, object], key: str) -> str:
    model = response.get("model")
    return (model if isinstance(model, str) and 0 < len(model) <= 160 and model.isprintable()
            and key not in model else "")


def model_echo_matches(requested: str, reported: str) -> bool:
    """Official aliases can resolve to a dated snapshot of the same model."""
    return reported == requested or bool(re.fullmatch(re.escape(requested) + r"-\d{4}-?\d{2}-?\d{2}", reported))


async def probe_answer_stream(client, payload, expected, *, timeout, check_active):
    """Use the answer transport, including native adapters, and require a complete synthetic reply."""
    started = monotonic()
    first_content_ms = None
    text = ""
    metadata = {}
    finished = False
    events = client.stream_events(
        "/chat/completions", payload, purpose="settings_probe",
        before_request_dispatch=check_active, first_content_timeout_seconds=timeout,
    )
    async with aclosing(events):
        async for event in events:
            if event.get("error") is not None:
                code, retryable = classify_sse_error(event)
                raise DeepSeekApiUnavailable("模型自测未通过。", code=code, retryable=retryable)
            for field in ("model", "speed", "service_tier", "reasoning_effort"):
                if isinstance(event.get(field), str):
                    metadata[field] = event[field]
            for reason, fragment in wire_choices(event):
                if finished and (fragment or reason):
                    raise DeepSeekApiUnavailable("自测终态后仍返回内容。", code="answer_event_after_terminal")
                if reason not in (None, "", "stop"):
                    raise DeepSeekApiUnavailable("自测回答未正常结束。", code="invalid_sse_finish_reason")
                if fragment.strip() and first_content_ms is None:
                    first_content_ms = round((monotonic() - started) * 1000)
                if len(text) + len(fragment) > 256:
                    raise DeepSeekApiUnavailable("自测回答过长。", code="invalid_sse_choices")
                text += fragment
                finished = finished or reason == "stop"
    # The native iterator checks [DONE] or an equivalent service-specific
    # terminal. A matching prefix alone cannot certify a truncated stream.
    valid = finished and first_content_ms is not None and text.strip().rstrip(".!。！").lower() == expected
    return valid, metadata, first_content_ms, round((monotonic() - started) * 1000)


def probe_payload(profile, messages):
    """Project the actual test settings before generating a per-request challenge."""
    return compatible_payload(profile, {
        "messages": messages, "stream": True,
        "max_tokens": 1024 if profile["reasoning_effort"] or find_answer_preset(profile) else 32,
    })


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
        expected, content = synthetic_image_check()
    else:
        expected, content = "ok", "Reply with the single word OK."
    payload = probe_payload(profile, [{"role": "user", "content": content}])
    client = make_compatible_client(profile, lambda: key, timeout_seconds=20, client_factory=client_factory)
    failure = ""
    try:
        async with asyncio.timeout(20):
            valid, response, first_content_ms, elapsed_ms = await probe_answer_stream(
                client, payload, expected, timeout=20, check_active=check_active,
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

    reported_model = _reported_model(response, key)
    preset = find_answer_preset(profile)
    # Custom gateways may use arbitrary deployment aliases. Preserve their
    # transport result, but show a divergent echo as unconfirmed in settings.
    if valid and preset and reported_model and not model_echo_matches(payload["model"], reported_model):
        return replace(report, error_code="probe_model_mismatch", reported_model=reported_model)
    speed_requested = ""
    speed_verified = False
    if valid:
        if preset and payload["model"] == KIMI_TIER_MODELS["highspeed"]:
            speed_requested = "高速版"
            speed_verified = reported_model == payload["model"]
        elif preset and payload.get("speed") == "fast":
            speed_requested = "Fast"
            speed_verified = response.get("speed") == "fast"
        elif service_tier := payload.get("service_tier"):
            speed_requested = {"ultrafast": "Ultrafast", "priority": "Fast"}.get(service_tier, service_tier)
            speed_verified = (response.get("service_tier") == service_tier or
                              (profile["endpoint"] == OPENAI_ENDPOINT and service_tier == "priority"
                               and response.get("service_tier") == "fast"))
    return replace(
        report, succeeded=valid, reported_model=reported_model, requested_model=payload["model"],
        first_content_ms=first_content_ms, elapsed_ms=elapsed_ms,
        speed_requested=speed_requested, speed_verified=speed_verified,
        reasoning_reported=bool(valid and report.reasoning_effort
                                and response.get("reasoning_effort") == report.reasoning_effort),
        error_code="" if valid else "probe_bad_ack",
    )
