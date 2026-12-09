"""Retained settings metadata for the retired automatic-scroll feature.

The new phone reader uses ordinary scrolling and explicit block navigation.
Loading an older settings file must not instantiate an automatic-scroll owner.
"""
from __future__ import annotations

from types import MappingProxyType

AUTO_SCROLL_SPEEDS = MappingProxyType({
    "very_slow": 0.70, "slow": 1.05, "normal": 1.45, "fast": 1.90, "very_fast": 2.50,
})
DEFAULT_AUTO_SCROLL_SPEED = "normal"
MOBILE_AUTO_SCROLL_ENABLED = False


def normalize_auto_scroll_speed(value: object, *, strict: bool = False) -> str:
    """Read old speed metadata without restoring a timer or scrolling engine."""
    if type(value) is str and value in AUTO_SCROLL_SPEEDS:
        return value
    if strict:
        raise ValueError("Invalid mobile auto-scroll speed")
    return DEFAULT_AUTO_SCROLL_SPEED


def auto_scroll_lines_per_second(value: object) -> float:
    return float(AUTO_SCROLL_SPEEDS[normalize_auto_scroll_speed(value, strict=True)])


def two_line_delay_seconds(value: object) -> float:
    return 2.0 / auto_scroll_lines_per_second(value)


__all__ = [
    "AUTO_SCROLL_SPEEDS", "DEFAULT_AUTO_SCROLL_SPEED", "MOBILE_AUTO_SCROLL_ENABLED",
    "normalize_auto_scroll_speed", "auto_scroll_lines_per_second", "two_line_delay_seconds",
]
