"""Measure local, bounded capture and transcript capacity without cloud calls."""

from __future__ import annotations

import base64
import ctypes
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from time import perf_counter

from ..domain import MAX_SCREENSHOT_BATCH_BYTES
from ..screen_capture.backends import GdiPrimaryScreenBackend
from ..screen_capture.contracts import NativeFrame, ScreenCaptureError
from ..session.speaker_transcripts import ConfirmedTranscript, TranscriptSpeaker
from ..storage.session_memory import (
    MAX_SESSION_TRANSCRIPT_BYTES,
    MAX_SESSION_TRANSCRIPT_RECORDS,
    InMemorySessionStore,
)

MIB = 1024 * 1024
_MIN_FREE_RAM = 256 * MIB
_RECOMMENDED_FREE_RAM = 768 * MIB
_TRIALS_PER_PROFILE = 2


@dataclass(frozen=True, slots=True)
class CapacityProfile:
    image_count: int
    image_bytes: int
    transcript_records: int
    transcript_bytes: int


CAPACITY_PROFILES = {
    "large": CapacityProfile(8, MAX_SCREENSHOT_BATCH_BYTES, MAX_SESSION_TRANSCRIPT_RECORDS, MAX_SESSION_TRANSCRIPT_BYTES),
    "standard": CapacityProfile(8, 24 * MIB, MAX_SESSION_TRANSCRIPT_RECORDS, MAX_SESSION_TRANSCRIPT_BYTES),
    "balanced": CapacityProfile(6, 16 * MIB, 32_768, 32 * MIB),
    "compact": CapacityProfile(4, 8 * MIB, 16_384, 16 * MIB),
}
CAPACITY_LABELS = {"large": "大图", "standard": "标准", "balanced": "均衡", "compact": "轻量"}
CAPACITY_RESULTS = {
    "passed": "通过",
    "memory_headroom": "本机空闲内存不足",
    "capture_failed": "选定来源截图失败",
    "capture_release": "截图资源释放未确认",
    "capture_changed": "测试中截图范围变更",
    "image_bytes": "实际截图总字节超出该档",
    "capture_slow": "单次截图超过 3 秒",
    "context_slow": "读取口述上下文超过 250 毫秒",
    "release_slow": "清空转写超过 500 毫秒",
    "cancelled": "检测已取消",
    "memory_unavailable": "无法读取本机内存数据",
}


def profile_for(name: str) -> CapacityProfile:
    return CAPACITY_PROFILES.get(name, CAPACITY_PROFILES["standard"])


@dataclass(frozen=True, slots=True)
class LocalMemory:
    available_bytes: int
    working_set_bytes: int


@dataclass(frozen=True, slots=True)
class CapacityTrial:
    profile_id: str
    result: str
    captured_images: int
    captured_bytes: int
    tested_payload_bytes: int
    transcript_records: int
    transcript_bytes: int
    max_capture_seconds: float
    context_seconds: float
    clear_seconds: float
    min_available_bytes: int
    sampled_peak_working_set_bytes: int
    smallest_image_bytes: int = 0
    largest_image_bytes: int = 0


@dataclass(frozen=True, slots=True)
class CapacityReport:
    width: int
    height: int
    baseline_working_set_bytes: int
    trials: tuple[CapacityTrial, ...]
    highest_passed: str | None = None
    recommended: str | None = None
    error: str = ""
    sample_png_bytes: int = 0


def windows_memory_sample() -> LocalMemory:
    """Sample current system free RAM and this process's resident memory."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_uint64) for name in (
                "physical", "available_physical", "pagefile", "available_pagefile",
                "virtual", "available_virtual", "reserved",
            )
        ]

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    counters = ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    get_counters = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_counters.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    if (not kernel.GlobalMemoryStatusEx(ctypes.byref(status))
            or not get_counters(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size)):
        raise OSError("local_memory_measurement_unavailable")
    return LocalMemory(status.available_physical, counters.working_set)


def capture_display_sample(display_id: str = "") -> NativeFrame:
    """Read the selected display through the production backend and release it."""
    # Profile limits apply after measurement. A standard-sized cap here would
    # hide captures that the large profile can accept.
    backend = GdiPrimaryScreenBackend()
    try:
        return backend.capture_with_preview(display_id=display_id)
    finally:
        if not backend.close():
            raise ScreenCaptureError("SCREEN-CAPTURE-RELEASE")


def _synthetic_text(byte_count: int, marker: str) -> str:
    characters, remainder = divmod(byte_count - len(marker), 3)
    return marker + ("问答记录" * ((characters + 3) // 4))[:characters] + "." * remainder


def _trial(
    profile_id: str,
    source: tuple[str, int, int],
    capture: Callable[[], NativeFrame],
    sample_memory: Callable[[], LocalMemory],
    stop_requested: Callable[[], bool],
    clock: Callable[[], float],
) -> CapacityTrial | None:
    profile = CAPACITY_PROFILES[profile_id]
    captured_count = captured_bytes = tested_payload_bytes = transcript_bytes = recorded = 0
    max_capture = context = clear = 0.0
    frames: list[bytes] = []
    image_sizes: list[int] = []
    samples = [sample_memory()]

    def result(status: str) -> CapacityTrial:
        return CapacityTrial(
            profile_id, status, captured_count, captured_bytes, tested_payload_bytes, recorded,
            transcript_bytes, max_capture, context, clear,
            min(sample.available_bytes for sample in samples),
            max(sample.working_set_bytes for sample in samples),
            min(image_sizes, default=0), max(image_sizes, default=0),
        )

    # Bound the one probe's allocations before pressing the live capture backend.
    capture_working_bytes = source[1] * source[2] * 12
    estimated_bytes = (capture_working_bytes + 4 * profile.image_bytes + 2 * profile.transcript_bytes
                       + 1024 * profile.transcript_records)
    if samples[0].available_bytes < _MIN_FREE_RAM + estimated_bytes:
        return result("memory_headroom")

    store = InMemorySessionStore(max_transcript_bytes=profile.transcript_bytes,
                                 max_transcript_records=profile.transcript_records)
    scope = store.start("local-capacity", "synthetic")
    per_record, extra = divmod(profile.transcript_bytes, profile.transcript_records)
    try:
        for index in range(profile.transcript_records):
            if index % 1024 == 0 and stop_requested():
                return None
            size = per_record + int(index < extra)
            raw_bytes = size // 2
            store.record_transcript(ConfirmedTranscript(
                scope,
                TranscriptSpeaker.CANDIDATE if index % 2 else TranscriptSpeaker.INTERVIEWER,
                "capacity", 1, str(index), 0, _synthetic_text(raw_bytes, f"{index:06x}"),
                index, index + 1, index + 1,
            ), display_text=_synthetic_text(size - raw_bytes, "shown "))
            transcript_bytes += size
            recorded += 1
        samples.append(sample_memory())
        if samples[-1].available_bytes < _MIN_FREE_RAM:
            return result("memory_headroom")
        for _ in range(profile.image_count):
            if stop_requested():
                return None
            started = clock()
            try:
                frame = capture()
            except ScreenCaptureError as error:
                if str(error) == "SCREEN-CAPTURE-RELEASE":
                    raise
                return result("capture_failed")
            max_capture = max(max_capture, clock() - started)
            if (frame.display_id, frame.width, frame.height) != source:
                return result("capture_changed")
            frames.append(frame.png_bytes)
            image_sizes.append(len(frame.png_bytes))
            captured_bytes += image_sizes[-1]
            captured_count += 1
            del frame
            samples.append(sample_memory())
            if samples[-1].available_bytes < _MIN_FREE_RAM:
                return result("memory_headroom")
            if captured_bytes > profile.image_bytes:
                return result("image_bytes")
            if max_capture > 3.0:
                return result("capture_slow")

        # Keep the real captures and exercise the local Base64 payload at the configured byte limit.
        # The synthetic padding is measured separately from the actual screenshot byte total.
        encoded = [base64.b64encode(image) for image in frames]
        encoded.append(base64.b64encode(bytes(profile.image_bytes - captured_bytes)))
        tested_payload_bytes = profile.image_bytes
        samples.append(sample_memory())
        started = clock()
        store.spoken_prompt_context(scope, include_candidate=True,
                                    candidate_receipt_deadline_ns=None, candidate_onset_deadline_ns=None)
        context = clock() - started
        started = clock()
        store.clear(scope)
        encoded.clear()
        frames.clear()
        clear = clock() - started
        if min(sample.available_bytes for sample in samples) < _MIN_FREE_RAM:
            return result("memory_headroom")
        if context > 0.25:
            return result("context_slow")
        if clear > 0.5:
            return result("release_slow")
        return result("passed")
    finally:
        store.clear(scope)


def _enough_margin(trials: list[CapacityTrial], profile: CapacityProfile) -> bool:
    # A larger byte budget can also demonstrate the standard tier only when
    # it actually exercised the same number of frames and both text limits.
    return len(trials) == _TRIALS_PER_PROFILE and all(
        trial.result == "passed"
        and trial.captured_images == profile.image_count
        and trial.transcript_records >= profile.transcript_records
        and trial.transcript_bytes >= profile.transcript_bytes
        and trial.tested_payload_bytes >= profile.image_bytes
        and trial.min_available_bytes >= _RECOMMENDED_FREE_RAM
        and trial.max_capture_seconds <= 1.5
        and trial.captured_bytes <= profile.image_bytes * 3 // 4
        and trial.largest_image_bytes * profile.image_count <= profile.image_bytes
        for trial in trials
    )


def benchmark_capacity(
    capture: Callable[[], NativeFrame],
    *,
    stop_requested: Callable[[], bool] = lambda: False,
    sample_memory: Callable[[], LocalMemory] = windows_memory_sample,
    clock: Callable[[], float] = perf_counter,
    detailed: bool = False,
) -> CapacityReport:
    """Stop after a verified recommendation or repeat every tier in detailed mode."""
    baseline = width = height = sample_png_bytes = 0
    trials: list[CapacityTrial] = []
    try:
        if stop_requested():
            return CapacityReport(0, 0, 0, (), error="cancelled")
        initial = sample_memory()
        baseline = initial.working_set_bytes
        if initial.available_bytes < _MIN_FREE_RAM:
            return CapacityReport(0, 0, baseline, (), error="memory_headroom")
        first = capture()
        source = first.display_id, first.width, first.height
        _, width, height = source
        sample_png_bytes = len(first.png_bytes)
        del first
        passed: list[str] = []
        eligible: list[str] = []
        for name in CAPACITY_PROFILES:
            group = []
            for _ in range(_TRIALS_PER_PROFILE):
                if stop_requested():
                    return CapacityReport(width, height, baseline, tuple(trials),
                                          error="cancelled", sample_png_bytes=sample_png_bytes)
                trial = _trial(name, source, capture, sample_memory, stop_requested, clock)
                if trial is None or stop_requested():
                    return CapacityReport(width, height, baseline, tuple(trials),
                                          error="cancelled", sample_png_bytes=sample_png_bytes)
                trials.append(trial)
                group.append(trial)
                if trial.result == "capture_changed":
                    return CapacityReport(width, height, baseline, tuple(trials),
                                          error="capture_changed", sample_png_bytes=sample_png_bytes)
                if trial.result != "passed":
                    break
            if all(trial.result == "passed" for trial in group):
                passed.append(name)
                profile = CAPACITY_PROFILES[name]
                if _enough_margin(group, profile):
                    eligible.append(name)
                if not detailed:
                    # The two eight-frame tiers differ only in their byte cap.
                    # Keep the actual large trials in the details. Do not add
                    # fictitious standard trials or extrapolate from one PNG.
                    if name == "large" and _enough_margin(group, CAPACITY_PROFILES["standard"]):
                        eligible.append("standard")
                        break
                    if name != "large" and eligible:
                        break
        recommended = "standard" if "standard" in eligible else (eligible[0] if eligible else None)
        return CapacityReport(width, height, baseline, tuple(trials), passed[0] if passed else None, recommended,
                              sample_png_bytes=sample_png_bytes)
    except ScreenCaptureError as error:
        reason = "capture_release" if str(error) == "SCREEN-CAPTURE-RELEASE" else "capture_failed"
        return CapacityReport(width, height, baseline, tuple(trials), error=reason, sample_png_bytes=sample_png_bytes)
    except (OSError, AttributeError):
        return CapacityReport(width, height, baseline, tuple(trials), error="memory_unavailable",
                              sample_png_bytes=sample_png_bytes)
    except MemoryError:
        return CapacityReport(width, height, baseline, tuple(trials), error="memory_headroom",
                              sample_png_bytes=sample_png_bytes)
