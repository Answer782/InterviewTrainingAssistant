"""Convert device PCM to the pipeline's 16 kHz mono float32 contract."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .types import AudioFrame


@dataclass(frozen=True, slots=True)
class ProcessedAudioFrame:
    stream_id: str
    sequence: int
    samples: np.ndarray
    sample_rate: int
    channels: int
    device_id: str
    captured_at_monotonic_ns: int
    wall_time_utc: object
    gap_before_frames: int
    original_sample_rate: int
    original_channels: int
    capture_generation: int = 0


@dataclass(frozen=True, slots=True)
class SilenceTrimResult:
    """Energy-based edge trimming result for a complete local audio clip."""

    samples: np.ndarray
    leading_silence_samples: int
    trailing_silence_samples: int
    active_frame_ratio: float
    noise_floor_rms: float
    threshold_rms: float

    @property
    def had_active_audio(self) -> bool:
        return bool(self.samples.size)


class NonFiniteAudioError(ValueError):
    """Incoming samples cannot be represented as finite PCM."""


# Only normalized, read-only time axes may cross frames or audio lanes.
# Eight 4096-point float64 grids retain at most 256 KiB of sample positions.
def _time_axis(length: int) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, num=length, endpoint=False)
    axis.setflags(write=False)
    return axis


_frame_axis = lru_cache(maxsize=8)(_time_axis)


class AudioPreprocessor:
    def __init__(self, target_sample_rate: int = 16_000) -> None:
        if target_sample_rate <= 0:
            raise ValueError("target_sample_rate must be positive")
        self.target_sample_rate = target_sample_rate

    def process(self, frame: AudioFrame) -> ProcessedAudioFrame:
        values = np.asarray(frame.samples, dtype=np.float32)
        # Clipping would otherwise turn infinities into plausible full-scale
        # samples and hide invalid input from the consuming capture owner.
        if not np.isfinite(values).all():
            raise NonFiniteAudioError("audio contains non-finite samples")
        if frame.channels > 1:
            channels = values.reshape(-1, frame.channels)
            if frame.channels == 2:
                # Match mean's double accumulator, including its positive-zero initial sum.
                values = np.add(channels[:, 0], channels[:, 1], dtype=np.float64)
                values += 0.0
                values *= 0.5
            else:
                values = channels.mean(axis=1, dtype=np.float64)
            np.clip(values, -1.0, 1.0, out=values)
            values = values.astype(np.float32)
        else:
            # Mono may alias the capture buffer. Always produce independent PCM.
            values = np.clip(values.reshape(-1), -1.0, 1.0)
        if frame.sample_rate != self.target_sample_rate and values.size:
            values = self._resample(values, frame.sample_rate, self.target_sample_rate)
        return ProcessedAudioFrame(
            stream_id=frame.stream_id,
            sequence=frame.sequence,
            samples=values.astype(np.float32, copy=False),
            sample_rate=self.target_sample_rate,
            channels=1,
            device_id=frame.device_id,
            captured_at_monotonic_ns=frame.captured_at_monotonic_ns,
            wall_time_utc=frame.wall_time_utc,
            gap_before_frames=frame.gap_before_frames,
            original_sample_rate=frame.sample_rate,
            original_channels=frame.channels,
            capture_generation=getattr(frame, "capture_generation", 0),
        )

    @staticmethod
    def _resample(values: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        target_length = max(1, round(values.size * target_rate / source_rate))
        axis = _frame_axis if max(values.size, target_length) <= 4096 else _time_axis
        return np.interp(axis(target_length), axis(values.size), values).astype(np.float32)


def trim_silence(
    samples: np.ndarray,
    sample_rate: int = 16_000,
    *,
    frame_ms: float = 20.0,
    padding_ms: float = 120.0,
    minimum_rms: float = 0.003,
    noise_multiplier: float = 2.5,
) -> SilenceTrimResult:
    """Trim only leading/trailing low-energy frames from a local clip.

    This is intentionally a bounded, deterministic edge operation rather than
    a second speech recognizer.  It keeps a small amount of padding around the
    first and last active frame, preserves pauses inside the utterance, and
    returns diagnostics so the microphone checker can distinguish silence from
    an ASR/model failure.  It never writes audio or calls a provider.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.isfinite(frame_ms) or frame_ms <= 0:
        raise ValueError("frame_ms must be a finite positive number")
    if not np.isfinite(padding_ms) or padding_ms < 0:
        raise ValueError("padding_ms must be a finite non-negative number")
    if not np.isfinite(minimum_rms) or minimum_rms < 0:
        raise ValueError("minimum_rms must be a finite non-negative number")
    if not np.isfinite(noise_multiplier) or noise_multiplier < 1:
        raise ValueError("noise_multiplier must be at least 1")
    values = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(-1))
    if not values.size:
        return SilenceTrimResult(values.copy(), 0, 0, 0.0, 0.0, float(minimum_rms))
    if not np.all(np.isfinite(values)):
        raise ValueError("audio contains non-finite samples")

    frame_samples = max(1, round(sample_rate * frame_ms / 1_000.0))
    if values.size < frame_samples:
        rms = float(np.sqrt(np.mean(values * values)))
        if rms >= minimum_rms:
            return SilenceTrimResult(values.copy(), 0, 0, 1.0, 0.0, rms)
        return SilenceTrimResult(np.zeros(0, dtype=np.float32), values.size, 0, 0.0, rms, minimum_rms)
    frame_count = (values.size + frame_samples - 1) // frame_samples
    padded_size = frame_count * frame_samples
    padded = np.pad(values, (0, padded_size - values.size))
    frames = padded.reshape(frame_count, frame_samples)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float32))
    noise_floor = float(np.percentile(frame_rms, 20)) if frame_rms.size else 0.0
    threshold = max(float(minimum_rms), noise_floor * float(noise_multiplier))
    active = frame_rms >= threshold
    active_indices = np.flatnonzero(active)
    if not active_indices.size:
        return SilenceTrimResult(
            np.zeros(0, dtype=np.float32),
            int(values.size),
            0,
            0.0,
            noise_floor,
            threshold,
        )

    padding_samples = round(sample_rate * padding_ms / 1_000.0)
    start = max(0, int(active_indices[0]) * frame_samples - padding_samples)
    end = min(values.size, (int(active_indices[-1]) + 1) * frame_samples + padding_samples)
    return SilenceTrimResult(
        values[start:end].copy(),
        start,
        values.size - end,
        float(np.mean(active)),
        noise_floor,
        threshold,
    )
