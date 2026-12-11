"""Validation for user-selected Chat Completions profiles."""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

from .context_window import DEFAULT_MATERIAL_CHARACTERS
from .service_presets import find_answer_preset

_KIMI_TIER_MODELS = {"standard": "kimi-k3.1-pro", "highspeed": "kimi-k3.1-pro-highspeed"}


DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_REASONING_EFFORTS = ("low", "high", "max")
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


def normalize_service_option(value: object, *, code: str) -> str:
    if not isinstance(value, str) or value and not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value):
        raise ValueError(code)
    return value


def normalize_answer_profile(value: object) -> dict[str, str]:
    """Validate YAML profile fields independently of credentials and capability checks."""
    allowed = {"endpoint", "model", "reasoning_effort", "reasoning_efforts", "service_tier"} | ANSWER_PROFILE_LIMITS.keys()
    if type(value) is not dict or value.keys() - allowed:
        raise ValueError("ANSWER-SERVICE-PROFILE")
    if not value:
        return {}
    endpoint = normalize_answer_endpoint(value.get("endpoint"))
    model = value.get("model")
    if type(model) is not str or not 1 <= len(model.strip()) <= 160 or not model.strip().isprintable():
        raise ValueError("ANSWER-SERVICE-MODEL")
    effort = normalize_service_option(value.get("reasoning_effort", ""), code="ANSWER-SERVICE-EFFORT")
    tier = normalize_service_option(value.get("service_tier", ""), code="ANSWER-SERVICE-TIER")
    profile = {"endpoint": endpoint, "model": model.strip(), "reasoning_effort": effort}
    if tier:
        profile["service_tier"] = tier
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


def screenshot_reasoning_profile(
    profile: dict[str, str], answer_profile: dict[str, str], *, answer_thinking_mode: str,
    screenshot_reasoning_effort: str | None = None, screenshot_service_tier: str | None = None,
) -> dict[str, str]:
    """Keep the image endpoint and model while projecting the selected request options."""
    preset = find_answer_preset(profile)
    if screenshot_reasoning_effort is None:
        screenshot_reasoning_effort = (answer_profile.get("reasoning_effort", "") if answer_profile
                                       else answer_thinking_mode if preset else
                                       "" if answer_thinking_mode == "none" else answer_thinking_mode)
        if preset and screenshot_reasoning_effort not in preset.reasoning_efforts:
            screenshot_reasoning_effort = ""
    if screenshot_service_tier is None:
        screenshot_service_tier = answer_profile.get("service_tier", "")
        source_preset = find_answer_preset(answer_profile)
        if preset:
            if preset.model in _KIMI_TIER_MODELS.values():
                if source_preset and source_preset.model in _KIMI_TIER_MODELS.values():
                    if not screenshot_service_tier:
                        screenshot_service_tier = ("highspeed" if source_preset.model.endswith("-highspeed")
                                                   else "standard")
                elif screenshot_service_tier in _KIMI_TIER_MODELS:
                    screenshot_service_tier = ""
            screenshot_service_tier = _preset_tier(preset, screenshot_service_tier, source_preset)
    selected = {**profile, "reasoning_effort": screenshot_reasoning_effort}
    selected.pop("service_tier", None)
    if screenshot_service_tier:
        selected["service_tier"] = screenshot_service_tier
    return selected


def _preset_tier(preset, tier: str, source_preset=None) -> str:
    if source_preset and source_preset.endpoint != preset.endpoint:
        return ""
    supported = {value for _, value in preset.service_tiers}
    if tier == "fast" and "priority" in supported:
        tier = "priority"
    return tier if tier in supported else ""


def compatible_payload(
    profile: dict[str, str], payload: dict[str, object], *, include_effort: bool = True,
) -> dict[str, object]:
    """Include explicitly selected options for foreground answers and model self-checks."""
    result = {name: payload[name] for name in ("messages", "stream")}
    result["model"] = profile["model"]
    token_field = ("max_completion_tokens" if urlsplit(profile["endpoint"]).hostname == "api.openai.com"
                   else "max_tokens")
    result[token_field] = payload["max_tokens"]
    if not include_effort:
        return result
    effort, tier = profile.get("reasoning_effort", ""), profile.get("service_tier", "")
    preset = find_answer_preset(profile)
    if preset:
        effort = effort if effort in preset.reasoning_efforts else ""
        tier = _preset_tier(preset, tier)
        if preset.model == "qwen4-max" and effort:
            result["enable_thinking"] = effort == "enabled"
            effort = ""
        if preset.model in _KIMI_TIER_MODELS.values() and tier:
            result["model"] = _KIMI_TIER_MODELS[tier]
            tier = ""
        if preset.model.startswith("claude-") and tier:
            result["speed"] = tier
            tier = ""
    if effort:
        result["reasoning_effort"] = effort
    if tier:
        result["service_tier"] = tier
    return result
