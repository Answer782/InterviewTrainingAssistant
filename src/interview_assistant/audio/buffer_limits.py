"""Shared limits. Only the probe can contain a half second of audio."""

MAX_BUFFER_SECONDS = 30
LEGACY_MAX_BUFFER_SECONDS = 60
# Keep one fifth in reserve. 37.5 s is exactly 1,875 native 20 ms blocks.
MAX_PROBE_SECONDS = MAX_BUFFER_SECONDS * 5 / 4


def is_probe_duration(value: object) -> bool:
    return ((type(value) is int and 1 <= value <= MAX_PROBE_SECONDS)
            or (type(value) is float and value == MAX_PROBE_SECONDS))


def whole_buffer_seconds(value: object, *, legacy: bool = False) -> int:
    maximum = LEGACY_MAX_BUFFER_SECONDS if legacy else MAX_BUFFER_SECONDS
    if type(value) not in (int, float) or not 1 <= value <= maximum or int(value) != value:
        raise ValueError("audio_recovery_buffer_seconds")
    return min(int(value), MAX_BUFFER_SECONDS)
