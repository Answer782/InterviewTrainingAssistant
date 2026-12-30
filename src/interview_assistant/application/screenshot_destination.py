"""Shared preview of the actual image request route."""

from __future__ import annotations

from ..answer.service_profile import (
    bound_screenshot_profile,
    primary_answer_profile,
    route_identity,
    screenshot_reasoning_profile,
)
from ..config import AppSettings


def effective_screenshot_profile(settings: AppSettings) -> dict[str, str]:
    """Apply the image route's inherited options, then any explicit overrides."""
    primary = primary_answer_profile(settings)
    return screenshot_reasoning_profile(
        bound_screenshot_profile(settings) or primary, primary,
        answer_thinking_mode=settings.deepseek_answer_thinking_mode,
        **settings.screenshot_wire_options,
    )


def screenshot_model_label(settings: AppSettings) -> str:
    """Only show the wire model to the desktop queue and phone B."""
    if not settings.deepseek_external_enabled:
        return "云端答题已关闭"
    return route_identity(effective_screenshot_profile(settings))[1]
