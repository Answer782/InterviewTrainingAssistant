"""Validation for user-selected Chat Completions profiles."""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

from .context_window import DEFAULT_MATERIAL_CHARACTERS
from .service_presets import (
    DEEPSEEK_FLASH_PRESET,
    KIMI_TIER_MODELS,
    OPENAI_ENDPOINT,
    find_answer_preset,
)

DEFAULT_DEEPSEEK_MODEL = DEEPSEEK_FLASH_PRESET.model
DEEPSEEK_REASONING_EFFORTS = tuple(effort for effort in DEEPSEEK_FLASH_PRESET.reasoning_efforts if effort != "none")
MAX_ADDITIONAL_ANSWER_PROFILES = 12
_RETIRED_DEEPSEEK_FLASH_NAMES = ("deepseek-v4-flash", "deepseek-v4-flash-vision-exp")
ANSWER_PROFILE_LIMITS = {
    "context_window_tokens": (4_096, 2_097_152),
    "material_max_characters": (1, DEFAULT_MATERIAL_CHARACTERS),
}


def official_deepseek_model(model: str) -> str:
    """Use DeepSeek's supported Flash name only on the official route."""
    model = model.strip()
    return DEFAULT_DEEPSEEK_MODEL if not model or model in _RETIRED_DEEPSEEK_FLASH_NAMES else model


def official_flash_profile(mode: str = "none") -> dict[str, str]:
    """Project old built-in settings into the same profile used by the editor and transport."""
    if mode not in DEEPSEEK_FLASH_PRESET.reasoning_efforts:
        raise ValueError("ANSWER-SERVICE-EFFORT")
    return {"endpoint": DEEPSEEK_FLASH_PRESET.endpoint, "model": DEFAULT_DEEPSEEK_MODEL,
            "reasoning_effort": mode}


def is_official_flash(profile: dict[str, str]) -> bool:
    return find_answer_preset(profile) is DEEPSEEK_FLASH_PRESET


def _official_sol(profile: dict[str, str]) -> bool:
    return profile.get("endpoint") == OPENAI_ENDPOINT and profile.get("model") == "gpt-6.2-sol"


def primary_answer_profile(settings) -> dict[str, str]:
    """Return the selected profile, projecting the previous built-in default when needed."""
    primary = settings.answer_provider_profile
    if not primary:
        primary = official_flash_profile(settings.deepseek_answer_thinking_mode)
        primary["model"] = official_deepseek_model(settings.deepseek_model)
        if is_official_flash(primary):
            # A native and a compatible route could have distinct protected keys
            # for this same endpoint before the profile editor was introduced.
            primary["credential_source"] = "official"
    return primary


def active_answer_profiles(settings) -> list[dict[str, str]]:
    """Preserve the selected order and include earlier independent image models."""
    profiles = {}
    for item in (primary_answer_profile(settings), settings.backup_answer_provider_profile,
                 *settings.additional_answer_provider_profiles,
                 settings.screenshot_answer_provider_profile):
        if item:
            profile = normalize_answer_profile(item)
            profiles.setdefault((profile["endpoint"], profile["model"]), profile)
    return list(profiles.values())


def normalize_additional_profiles(value: object) -> list[dict[str, str]]:
    if type(value) is not list or len(value) > MAX_ADDITIONAL_ANSWER_PROFILES:
        raise ValueError("ANSWER-SERVICE-PROFILE")
    profiles = [normalize_answer_profile(item) for item in value]
    if not all(profiles):
        raise ValueError("ANSWER-SERVICE-PROFILE")
    return profiles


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
    allowed = {"endpoint", "model", "reasoning_effort", "reasoning_efforts", "service_tier",
               "credential_source"} | ANSWER_PROFILE_LIMITS.keys()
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
    if "credential_source" in value:
        if (value["credential_source"] != "official" or endpoint != DEEPSEEK_FLASH_PRESET.endpoint
                or not is_official_flash(profile)):
            raise ValueError("ANSWER-SERVICE-PROFILE")
        profile["credential_source"] = "official"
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
    # The public Sol API returned HTTP 400 for max. Do not rewrite third-party gateways.
    if _official_sol(profile):
        if effort == "max":
            profile["reasoning_effort"] = "xhigh"
        if "reasoning_efforts" in profile:
            profile["reasoning_efforts"] = ",".join(dict.fromkeys(
                "xhigh" if item == "max" else item for item in profile["reasoning_efforts"].split(",")
            ))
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


def _same_model(left, right) -> bool:
    return (left.get("model") == right.get("model") and left.get("endpoint") == right.get("endpoint")
            or is_official_flash(left) and is_official_flash(right))


def bound_screenshot_profile(settings) -> dict[str, str]:
    """Resolve a saved image selection without changing its key or context limit."""
    image = normalize_answer_profile(settings.screenshot_answer_provider_profile)
    if not image:
        return {}
    # Earlier files may store a copy of the options from before a project switch.
    # An image-only model also appears in this list and keeps its own values.
    source = next(item for item in active_answer_profiles(settings) if _same_model(item, image))
    return screenshot_reasoning_profile(image, source, answer_thinking_mode=settings.deepseek_answer_thinking_mode)


def screenshot_reasoning_profile(
    profile: dict[str, str], answer_profile: dict[str, str], *, answer_thinking_mode: str,
    screenshot_reasoning_effort: str | None = None, screenshot_service_tier: str | None = None,
) -> dict[str, str]:
    """Inherit each blank option from this model. Only explicit screenshot choices override it."""
    source = answer_profile if answer_profile and _same_model(profile, answer_profile) else profile
    effort = screenshot_reasoning_effort or source.get("reasoning_effort", "")
    tier = screenshot_service_tier or source.get("service_tier", "")
    if not source:
        effort = screenshot_reasoning_effort or answer_thinking_mode
    preset = find_answer_preset(profile)
    if preset:
        if _official_sol(profile) and effort == "max":
            effort = "xhigh"
        if effort not in preset.reasoning_efforts:
            effort = source.get("reasoning_effort", "")
            if effort not in preset.reasoning_efforts:
                effort = ""
        tier = _preset_tier(preset, tier) or _preset_tier(preset, source.get("service_tier", ""))
    selected = {**profile, "reasoning_effort": effort}
    selected.pop("service_tier", None)
    if tier:
        selected["service_tier"] = tier
    return selected


def _preset_tier(preset, tier: str) -> str:
    supported = {value for _, value in preset.service_tiers}
    if tier == "fast" and "priority" in supported:
        tier = "priority"
    return tier if tier in supported else ""


def route_identity(profile: dict[str, str]) -> tuple[str, str]:
    """Compare actual destinations without changing the saved endpoint or credential identity."""
    selected = normalize_answer_profile(profile) or official_flash_profile()
    if is_official_flash(selected):
        return DEEPSEEK_FLASH_PRESET.endpoint, DEFAULT_DEEPSEEK_MODEL
    # Kimi's speed selector changes the wire model. Delegate to the transport's
    # projection rather than repeating model-specific rules in the UI and YAML.
    wire = compatible_payload(selected, {"messages": [], "stream": True, "max_tokens": 1})
    return selected["endpoint"], str(wire["model"])


def compatible_payload(
    profile: dict[str, str], payload: dict[str, object], *, include_effort: bool = True,
) -> dict[str, object]:
    """Include explicitly selected options for foreground answers and model self-checks."""
    result = {name: payload[name] for name in ("messages", "stream")}
    result["model"] = profile["model"]
    token_field = ("max_completion_tokens" if urlsplit(profile["endpoint"]).hostname == "api.openai.com"
                   else "max_tokens")
    result[token_field] = payload["max_tokens"]
    if is_official_flash(profile):
        mode = profile.get("reasoning_effort") if include_effort else None
        result["thinking"] = {"type": "disabled"}
        if mode in DEEPSEEK_REASONING_EFFORTS:
            result["thinking"] = {"type": "enabled"}
            result["reasoning_effort"] = mode
        for key in ("temperature", "stream_options", "tools"):
            if key in payload:
                result[key] = payload[key]
        return result
    if not include_effort:
        return result
    effort, tier = profile.get("reasoning_effort", ""), profile.get("service_tier", "")
    preset = find_answer_preset(profile)
    if preset:
        if _official_sol(profile) and effort == "max":
            effort = "xhigh"
        effort = effort if effort in preset.reasoning_efforts else ""
        tier = _preset_tier(preset, tier)
    if effort:
        field = preset.effort_field if preset else "reasoning_effort"
        result[field] = effort == "enabled" if field == "enable_thinking" else effort
    if tier:
        field = preset.speed_field if preset else "service_tier"
        result[field] = KIMI_TIER_MODELS[tier] if field == "model" else tier
    return result
