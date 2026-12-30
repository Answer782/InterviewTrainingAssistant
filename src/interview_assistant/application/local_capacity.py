"""Measure local, bounded capture and transcript capacity without cloud calls."""

from __future__ import annotations

import base64
import ctypes
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from math import ceil
from time import perf_counter

from ..audio.buffer_limits import MAX_BUFFER_SECONDS, MAX_PROBE_SECONDS, is_probe_duration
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


@dataclass(frozen=True, slots=True)
class AudioBufferTrial:
    seconds: int | float
    retained_bytes: int
    catchup_ms: int
    available_bytes: int
    working_set_delta: int


def _audio_buffer_trial(seconds, sample_memory, cancelled):
    """Exercise both native input queues and both ASR windows without any audio I/O."""
    from time import perf_counter_ns
    import numpy as np
    from ..audio.preprocess import AudioPreprocessor
    from ..audio.recovery import ASR_RATE, AudioWindow, NS, SentAudio
    from ..audio.types import AudioFrame

    # The two WASAPI adapters normalize every endpoint to a 960-frame
    # 48 kHz block. Test both at the widest supported channel count.
    period = NS // 50
    if not is_probe_duration(seconds):
        raise ValueError("invalid buffer probe duration")
    blocks = int(seconds * 50)
    duration_ns = blocks * period
    final_sample = blocks * ASR_RATE // 50
    before = sample_memory()
    window = (AudioWindow(), AudioWindow())
    sent = (AudioWindow(), AudioWindow())
    pre = AudioPreprocessor(ASR_RATE)
    pattern = np.linspace(-0.2, 0.25, 1920, dtype=np.float32).reshape(960, 2)
    for i in range(blocks):
        if i % 16 == 0 and cancelled():
            raise InterruptedError
        for role, queue in zip(("interviewer", "candidate"), window):
            queue.append(AudioFrame(role, i, pattern.copy(), 48000, 2, role, (i+1)*period,
                                    capture_generation=1))
    full = sample_memory()
    start = perf_counter_ns()
    for queue in window:
        if queue.duration_ns != duration_ns or queue.trim(duration_ns) != (0, 0):
            raise BufferError
        queue.align_burst_timing()
    for i in range(blocks):
        if i % 16 == 0 and cancelled():
            raise InterruptedError
        for queue, pending in zip(window, sent):
            # Keep the inputs alive to measure the conservative peak when
            # the outgoing and not-yet-sent queues overlap.
            frame = queue[i]
            values = pre.process(frame).samples
            pcm = (values*32767).astype("<i2").tobytes()
            if len(pcm) != 2*ASR_RATE//50:
                raise BufferError
            pending.append(SentAudio(pcm, frame.captured_at_monotonic_ns, 1, True, (i+1)*ASR_RATE//50))
    peak = sample_memory()
    payload = sum(queue.nbytes for queue in (*window, *sent))
    for pending in sent:
        if pending.duration_ns != duration_ns or pending.trim(duration_ns) != (0, 0):
            raise BufferError
        pending.acknowledge(final_sample)
        if pending or pending.nbytes:
            raise BufferError
    elapsed = perf_counter_ns()-start
    last = sample_memory()
    return AudioBufferTrial(seconds, payload, (elapsed+999999)//1000000,
                            min(item.available_bytes for item in (before, full, peak, last)),
                            max(item.working_set_bytes for item in (before, full, peak, last))-before.working_set_bytes)


def measure_local_audio_buffer(
    *, recent_recovery_ms: tuple[int, ...] = (),
    sample_memory: Callable[[], LocalMemory] = windows_memory_sample,
    cancelled: Callable[[], bool] = lambda: False,
    progress: Callable[[int | float, int], None] = lambda seconds, trial: None,
    measure: Callable = _audio_buffer_trial,
) -> tuple[int | float | None, str]:
    """Largest verified probe window within RAM and one live-queue period.

    This is a local capacity measurement, not a prediction of the next outage.
    Do not trim the choice down to a single good reconnect or invent a remote
    measurement when the current process has never observed a recovery.
    """
    from ..audio.recovery import MAX_BLOCKS, MAX_BYTES, NS
    from .session_audio import _LIVE_NS
    observed = [x for x in recent_recovery_ms[-20:] if type(x) is int and 0 < x < 2**31]
    # Raw stereo 48 kHz floats and pending mono 16 kHz int16 on both lanes
    # require 832,000 bytes/s. Keep 1 MiB/s including object overhead.
    # Search indices, not rounded durations. If the last half-second
    # fails, 37 s remains a candidate. Every other probe uses whole seconds.
    windows = (*range(ceil(MAX_PROBE_SECONDS)), MAX_PROBE_SECONDS)

    def ceiling(available):
        usable = max(0, available - _MIN_FREE_RAM)
        frames = min(MAX_BLOCKS, MAX_BYTES // (960 * 2 * 4), usable // (2 * MIB))
        return next(i for i in reversed(range(len(windows))) if windows[i] * 50 <= frames)

    try:
        available = sample_memory().available_bytes
        upper = ceiling(available)
        if upper < 1:
            return None, "可用内存低于双路检测的保护线。已保留原设置，请释放内存后重测。"
        # Try the RAM ceiling first. A slow system is probed downwards with
        # integer bisection. Only a size which passed all three runs can win.
        best, worst, payload = 0, 0, 0
        probe = upper
        while best < upper:
            trials = []
            duration = windows[probe]
            for n in range(1, 4):
                if cancelled():
                    raise InterruptedError
                progress(duration, n)
                if ceiling(sample_memory().available_bytes) < probe:
                    break
                try:
                    result = measure(duration, sample_memory, cancelled)
                except (BufferError, MemoryError):
                    break
                if (result.seconds != duration or result.available_bytes < _MIN_FREE_RAM
                        or not 0 < result.retained_bytes <= duration*MIB
                        or result.working_set_delta > (available - _MIN_FREE_RAM)//100
                        or result.catchup_ms*1_000_000 > _LIVE_NS):
                    break
                trials.append(result)
            if len(trials) == 3:
                best = probe
                worst = max(t.catchup_ms for t in trials)
                payload = max(t.retained_bytes for t in trials)
            else:
                upper = probe - 1
            probe = (best + upper + 1)//2
        if cancelled():
            raise InterruptedError
        if not best or ceiling(sample_memory().available_bytes) < best:
            return None, "本次未找到稳定通过的档位。已保留原设置，请在负载降低后重测。"
        best = windows[best]
        detail = (f"双路各 {best} 秒连续通过 3 轮，音频数据约 {payload/MIB:.1f} MiB，"
                  f"本机补处理最慢 {worst} 毫秒。")
        if observed:
            peak = max(observed)
            detail += f"近 {len(observed)} 次断续最长需 {peak} 毫秒。"
            if peak > best*1000:
                detail += "已超出本机实测上限，仍可能漏字。"
        return best, detail
    except InterruptedError:
        return None, "检测已取消。"
    except (OSError, MemoryError, BufferError, ValueError, OverflowError):
        return None, "本机检测未完成。已保留原设置，请稍后重试。"


def recommend_audio_recovery_buffer_seconds(
    *, recent_recovery_ms=(), cancelled=lambda: False, progress=lambda seconds, trial: None,
    measure_cloud=None, **local_options,
) -> tuple[int | None, str]:
    """Use the smaller demonstrated capacity. Never label a local result as a cloud test."""
    local, detail = measure_local_audio_buffer(
        recent_recovery_ms=recent_recovery_ms, cancelled=cancelled, progress=progress, **local_options)
    if not local or cancelled():
        return None, detail if not cancelled() else "检测已取消。"
    if measure_cloud is None:
        return None, detail + "仅测本机。勾选云端补识别后可联合检测并填入建议值。"
    remote = measure_cloud(local)
    if cancelled():
        return None, "检测已取消。"
    if isinstance(remote, str):
        return None, detail + remote
    if not remote.close_confirmed or any(
            not lane.close_confirmed for stage in remote.stages for lane in stage.lanes):
        return None, detail + "云端任务未确认关闭，已保留原设置。请完全退出后重试。"
    reasons = {
        "RECOVERY-VOICE-UNAVAILABLE": "本机没有可用的简体中文合成语音，请安装中文语音包后重试。",
        "RECOVERY-LANGUAGE-UNAVAILABLE": "当前识别语言未启用中文，无法核对中文合成语音。",
        "RECOVERY-SEGMENTS-UNAVAILABLE": "本机可测时长不足以按当前分句间隔分开测试语音，请缩短分句间隔后重测。",
        "ASR-PARAMETER": "云端识别设置无效，请核对服务地址、模型和语言。",
        "ASR-RATE-LIMIT": "识别服务限流，请稍后重新检测。",
        "RECOVERY-MARKERS-MISSING": "云端未在规定时间内识别全部测试词，请核对语言或稍后重试。",
        "RECOVERY-CANCELLED": "检测已取消。",
    }
    code = remote.code
    # A previous successful sample cannot justify a recommendation after
    # lost authority, a broken connection or an incomplete measurement.
    capacity = {"RECOVERY-LATE", "RECOVERY-QUEUE-FULL"}
    if remote.status == "limited" and code in capacity:
        # Reject a partial result if an explicit peer failure was masked by the first error.
        allowed = capacity | {"OK", "RECOVERY-INCOMPLETE"}
        code = next((lane.code for stage in remote.stages if not stage.passed
                     for lane in stage.lanes if lane.code not in allowed), code)
    limited = remote.status == "limited" and code in capacity
    complete = remote.status == "complete" and code == "OK"
    verified = remote.verified_seconds
    good = [s for s in remote.stages if s.passed]
    if (not (limited or complete) or not is_probe_duration(verified) or verified > local
            or not good or good[-1].seconds != verified or any(
                len(stage.lanes) != 2 or not all(lane.close_confirmed and lane.code == "OK"
                for lane in stage.lanes) for stage in good)):
        failure = reasons.get(code, "云端未取得可靠的双路补识别结果。请检查识别服务与网络后重试。")
        return None, detail + failure + "已保留原设置。"
    safe = min(MAX_BUFFER_SECONDS, max(1, int(verified * 1000) * 4 // 5000))
    opened = [lane.open_ms for stage in remote.stages for lane in stage.lanes]
    if (any(len(stage.lanes) != 2 for stage in remote.stages)
            or any(type(ms) is not int or ms < 0 or ms > safe * 1000 for ms in opened)):
        return None, detail + "无法确认双路连接能在安全时长内建立，已保留原设置，请稍后重测。"
    detail += f"云端双路补识别通过 {verified} 秒，按较低上限的 80% 向下取整，最低 1 秒。"
    if limited:
        detail += "更长的档位未能及时跟上新语音。"
    history = [x for x in recent_recovery_ms[-20:] if type(x) is int and 0 < x < 2**31]
    if history and max(history) > safe * 1000:
        detail += "建议值低于最近一次或多次断续所需时长，仍可能漏字。"
    return safe, detail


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
