"""Typed audio events shared by Windows backends and pipeline workers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class AudioDeviceKind(StrEnum):
    MICROPHONE = "microphone"
    LOOPBACK = "loopback"


@dataclass(frozen=True, slots=True)
class PhysicalCaptureState:
    """Atomic adapter projection; generation identifies an actual source open."""

    capture_generation: int
    state_code: str

    def __post_init__(self) -> None:
        if (type(self.capture_generation) is not int or self.capture_generation < 0
                or self.state_code not in {"ready", "starting", "stopped", "failed"}):
            raise ValueError("invalid_physical_capture_state")


@dataclass(frozen=True, slots=True)
class AudioDevice:
    device_id: str
    name: str
    kind: AudioDeviceKind
    backend: str
    sample_rate: int
    channels: int
    is_default: bool = False
    host_api: str = ""


@dataclass(frozen=True, slots=True)
class NativeCaptureGap:
    """Packet timing at a reported WASAPI discontinuity, without audio content."""

    wasapi_flags: int
    native_position_delta_samples: int | None = None
    native_clock_delta_us: int | None = None
    native_packet_age_us: int | None = None
    padded_frames: int = 0
    quality_warning: bool = False
    # A flagged, fresh render packet followed observed driver idle. No lost
    # frame count can be inferred across that interval.
    after_synthetic_idle: bool = False


@dataclass(frozen=True, slots=True)
class AudioFrame:
    stream_id: str
    sequence: int
    samples: Any
    sample_rate: int
    channels: int
    device_id: str
    captured_at_monotonic_ns: int
    wall_time_utc: datetime = field(default_factory=lambda: datetime.now(UTC))
    gap_before_frames: int = 0
    capture_generation: int = 0
    read_started_at_monotonic_ns: int | None = None
    # WASAPI reports a discontinuity without a count of missing blocks.
    capture_discontinuity: bool = False
    # Bounds of all whole native packets backing this block, even split tails.
    # None means at least one part has no verified hardware capture time.
    capture_qpc_bounds_ns: tuple[int, int] | None = None
    native_capture_gap: NativeCaptureGap | None = None
    # False only when the entire block was synthesized during driver idle.
    # A hardware packet flagged SILENT is still evidence of capture.
    has_device_pcm: bool = True


@dataclass(frozen=True, slots=True)
class AudioGap:
    stream_id: str
    first_missing_sequence: int
    dropped_frames: int
    detected_at_monotonic_ns: int
    reason: str = "bounded_queue_overflow"


@dataclass(frozen=True, slots=True)
class AudioHealth:
    status: str
    backend: str
    detail: str
    devices: tuple[AudioDevice, ...] = ()
    last_error: str = ""

