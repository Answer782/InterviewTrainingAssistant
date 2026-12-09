"""Validation for user-selected Chat Completions profiles."""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

from .context_window import DEFAULT_MATERIAL_CHARACTERS


DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
_RETIRED_DEEPSEEK_FLASH_NAMES = ("deepseek-v4-flash", "deepseek-v4-flash-vision-exp")
ANSWER_PROFILE_LIMITS = {
    "context_window_tokens": (4_096, 2_097_152),
    "material_max_characters": (1, DEFAULT_MATERIAL_CHARACTERS),
}


def official_deepseek_model(model: str) -> str:
    """Use DeepSeek's supported Flash name only on the official route."""
    model = model.strip()
    return DEFAULT_DEEPSEEK_MODEL if not model or model in _RETIRED_DEEPSEEK_FLASH_NAMES else model


def normalize_answer_endpoint(value: str) -> str:
    """Canonicalize the HTTPS base, excluding embedded credentials or selectors."""
    if type(value) is not str or len(value) > 320:
        raise ValueError("ANSWER-SERVICE-ENDPOINT")
    raw = value.strip()
    if any(char.isspace() or ord(char) < 32 or char in "\\?#" for char in raw):
        raise ValueError("ANSWER-SERVICE-ENDPOINT")
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        raise ValueError("ANSWER-SERVICE-ENDPOINT") from None
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or "%" in parts.netloc or parts.netloc.endswith(":") or port == 0):
        raise ValueError("ANSWER-SERVICE-ENDPOINT")
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions") or any(part in (".", "..") for part in path.split("/")):
        raise ValueError("ANSWER-SERVICE-ENDPOINT")
    host = parts.hostname.lower()
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != 443:
        netloc = f"{netloc}:{port}"
    return urlunsplit(("https", netloc, path, "", ""))


def normalize_answer_profile(value: object) -> dict[str, str]:
    """Validate YAML profile fields independently of credentials and capability checks."""
    if type(value) is not dict or value.keys() - ({"endpoint", "model", "reasoning_effort", "reasoning_efforts"} | ANSWER_PROFILE_LIMITS.keys()):
        raise ValueError("ANSWER-SERVICE-PROFILE")
    if not value:
        return {}
    endpoint = normalize_answer_endpoint(value.get("endpoint"))
    model = value.get("model")
    if type(model) is not str or not 1 <= len(model.strip()) <= 160 or not model.strip().isprintable():
        raise ValueError("ANSWER-SERVICE-MODEL")
    effort = value.get("reasoning_effort", "")
    if type(effort) is not str or effort and not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", effort):
        raise ValueError("ANSWER-SERVICE-EFFORT")
    profile = {"endpoint": endpoint, "model": model.strip(), "reasoning_effort": effort}
    raw_efforts = value.get("reasoning_efforts", "")
    if type(raw_efforts) is not str or len(raw_efforts) > 320:
        raise ValueError("ANSWER-SERVICE-EFFORT")
    if raw_efforts.strip():
        efforts = [part.strip() for part in raw_efforts.split(",")]
        if (len(efforts) > 10 or len(efforts) != len(set(efforts))
                or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", part) for part in efforts)):
            raise ValueError("ANSWER-SERVICE-EFFORT")
        profile["reasoning_efforts"] = ",".join(efforts)
    for field, (minimum, maximum) in ANSWER_PROFILE_LIMITS.items():
        raw = value.get(field, "")
        if raw == "":
            continue
        if type(raw) is int:
            number = raw
        elif isinstance(raw, str) and re.fullmatch(r"[0-9]{1,7}", raw):
            number = int(raw)
        else:
            raise ValueError("ANSWER-SERVICE-LIMIT")
        if not minimum <= number <= maximum:
            raise ValueError("ANSWER-SERVICE-LIMIT")
        profile[field] = str(number)
    return profile


def screenshot_reasoning_profile(profile: dict[str, str], highest: bool) -> dict[str, str]:
    """Resolve the highest declared value without guessing provider-specific names."""
    efforts = profile.get("reasoning_efforts")
    if highest and efforts:
        return {**profile, "reasoning_effort": efforts.rsplit(",", 1)[-1]}
    return profile


def compatible_payload(
    profile: dict[str, str], payload: dict[str, object], *, include_effort: bool = True,
) -> dict[str, object]:
    """Build the portable request and include only the explicitly selected effort."""
    result = {name: payload[name] for name in ("messages", "stream")}
    result["model"] = profile["model"]
    token_field = ("max_completion_tokens" if urlsplit(profile["endpoint"]).hostname == "api.openai.com"
                   else "max_tokens")
    result[token_field] = payload["max_tokens"]
    if include_effort and profile["reasoning_effort"]:
        result["reasoning_effort"] = profile["reasoning_effort"]
    return result
