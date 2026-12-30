"""An opt-in, synthetic-only two-lane replay check. No capture or credential I/O."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import os
import struct
import subprocess
import time
from dataclasses import dataclass

import numpy as np

from ..asr.cloud_protocol import (
    MESSAGE_MODEL, SAFE_ASR_CODES, CloudAsrConfig, CloudAsrError, project_language_hints,
)
from ..asr.cloud_transport import CloudAsrTask
from ..audio.buffer_limits import MAX_BUFFER_SECONDS, MAX_PROBE_SECONDS, is_probe_duration
from .session_audio import _LIVE_NS

_STEPS = (4, 12, MAX_BUFFER_SECONDS, MAX_PROBE_SECONDS)
_FRAME_MS = 20
_FRAME_BYTES = 640  # 16 kHz, 16-bit mono
_WORDS = ("红苹果", "大熊猫", "蓝气球", "长江水")
_PHRASES = _WORDS + ("清晨的阳光照进公园",)
_VOICE_TIMEOUT = 12
_OPEN_TIMEOUT = 15
_FINISH_TIMEOUT = 8
_CLOSE_TIMEOUT = 26  # opening + close + wait_closed + receiver, each up to 6 s
_GRACE_MS = 1500
_MAX_LIVE_LAG_MS = 250
_CAPACITY_FAILURES = ("RECOVERY-LATE", "RECOVERY-QUEUE-FULL")
_clock = time.monotonic_ns
_sleep = asyncio.sleep


@dataclass(frozen=True, slots=True)
class RecoveryLane:
    """Wall times in ms from the shared stage start. None means not observed."""

    open_ms: int | None
    backlog_sent_ms: int | None
    live_sent_ms: int | None
    first_final_ms: int | None
    middle_final_ms: int | None
    tail_final_ms: int | None
    live_final_ms: int | None
    catch_up_ms: int | None
    terminal_ms: int | None
    sent_ms: int
    admitted_ms: int
    close_confirmed: bool
    code: str
    recognized_intervals_ms: tuple[tuple[float, float] | None, ...]
    peak_queue_growth_ms: int = 0


@dataclass(frozen=True, slots=True)
class RecoveryStage:
    seconds: int | float
    passed: bool
    code: str
    lanes: tuple[RecoveryLane, ...]
    live_ms: int
    catch_up_deadline_ms: int
    expected_intervals_ms: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class RecoveryProbeResult:
    status: str
    code: str
    stages: tuple[RecoveryStage, ...] = ()
    verified_seconds: int | float = 0
    sent_audio_ms: int = 0
    close_confirmed: bool = True
    skipped_seconds: tuple[int | float, ...] = ()


class _Failure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _safe_code(error):
    if isinstance(error, _Failure):
        return error.code
    if isinstance(error, CloudAsrError) and error.code in SAFE_ASR_CODES:
        return error.code
    return "RECOVERY-FAILED"


def _notify(callback, phase, seconds=0):
    if callback is not None:
        try:
            callback({"phase": phase, "seconds": seconds})
        except Exception:
            pass  # Progress is observational, never a transport owner.


def _check_stop(stop):
    if stop():
        raise _Failure("RECOVERY-CANCELLED")


async def _guard(work, stop, timeout, abort=None):
    """Bound a phase and observe soft cancellation even during an awaited I/O."""
    job = asyncio.create_task(work)
    loop = asyncio.get_running_loop()
    until = loop.time() + timeout
    try:
        while not job.done():
            _check_stop(stop)
            left = until - loop.time()
            if left <= 0:
                raise _Failure("RECOVERY-TIMEOUT")
            await asyncio.wait({job}, timeout=min(0.05, left))
        if job.cancelled():
            _check_stop(stop)
            raise _Failure("RECOVERY-FAILED")
        result = job.result()
        _check_stop(stop)
        if loop.time() > until:
            raise _Failure("RECOVERY-TIMEOUT")
        return result
    finally:
        if not job.done():
            job.cancel()
            if abort is not None:
                abort()  # A blocked send may need its own socket closed first.
            done, _ = await asyncio.wait({job}, timeout=_CLOSE_TIMEOUT + 1 if abort else 4)
            if not done:
                job.add_done_callback(lambda task: None if task.cancelled() else task.exception())
                code = "ASR-CLOSE-UNCONFIRMED" if abort else "RECOVERY-VOICE-CLOSE-UNCONFIRMED"
                raise _Failure(code)
        if not job.cancelled():
            error = job.exception()
            if isinstance(error, _Failure) and error.code == "RECOVERY-VOICE-CLOSE-UNCONFIRMED":
                raise error


# A constant script. Neither input text nor executable names come from a project.
# Null is bound before any voice selection. No default audio device is ever used.
_SPEECH_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $synth.SetOutputToNull()
    $voice = $synth.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN' -and
        $_.VoiceInfo.Id -match '(^|[\\/])TTS_MS_ZH-CN_[A-Z0-9_.-]+$'
    } | Select-Object -First 1
    if ($null -eq $voice) { throw 'unavailable' }
    $synth.SelectVoice($voice.VoiceInfo.Name)
    $synth.Rate = 2
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $out = [System.IO.BinaryWriter]::new([Console]::OpenStandardOutput())
    foreach ($phrase in @(__FIXED_WORDS__)) {
        $stream = [System.IO.MemoryStream]::new()
        try {
            $synth.SetOutputToAudioStream($stream, $format)
            $synth.Speak($phrase)
            $synth.SetOutputToNull()
            $pcm = $stream.ToArray()
            if ($pcm.Length -lt 3200 -or $pcm.Length -gt 128000) { throw 'invalid' }
            $out.Write([int]$pcm.Length)
            $out.Write([byte[]]$pcm)
        } finally {
            $stream.Dispose()
        }
    }
    $out.Flush()
} finally {
    $synth.Dispose()
}
""".replace("__FIXED_WORDS__", ",".join("'" + word + "'" for word in _PHRASES))


@dataclass(frozen=True, slots=True)
class _Clip:
    pcm: bytes
    onset: int  # observed sound (ms) within the padded clip
    end: int

    @property
    def ms(self):
        return len(self.pcm) // 32


def _clip(pcm):
    if len(pcm) % 2 or not 3200 <= len(pcm) <= 128000 or pcm.startswith(b"RIFF"):
        raise ValueError
    samples = np.abs(np.frombuffer(pcm, dtype="<i2").astype(np.int32))
    active = np.flatnonzero(samples >= max(240, int(samples.max()) // 30))
    if len(active) < 1280 or active[-1] - active[0] < 3200:
        raise ValueError
    begin = int(active[0]) // 16
    end = (int(active[-1]) + 16) // 16
    lo = max(0, begin - 20)
    length = _align(end - lo + 20)
    return _Clip(pcm[lo*32:(lo+length)*32].ljust(length*32, b"\0"), begin-lo, end-lo)


def _decode_voice(raw):
    clips = []
    offset = 0
    for _ in _PHRASES:
        size, = struct.unpack_from("<I", raw, offset)
        offset += 4
        if size > len(raw) - offset:
            raise ValueError
        clips.append(_clip(raw[offset:offset+size]))
        offset += size
    if offset != len(raw) or len({clip.pcm for clip in clips}) != len(clips):
        raise ValueError
    return tuple(clips)


def _powershell():
    if os.name != "nt":
        raise _Failure("RECOVERY-VOICE-UNAVAILABLE")
    folder = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetSystemDirectoryW(folder, len(folder))
    if not 0 < length < len(folder):
        raise _Failure("RECOVERY-VOICE-UNAVAILABLE")
    return os.path.join(folder.value, "WindowsPowerShell", "v1.0", "powershell.exe")


async def _voice():
    exe = _powershell()
    command = base64.b64encode(_SPEECH_SCRIPT.encode("utf-16le")).decode("ascii")
    proc = await asyncio.create_subprocess_exec(
        exe, "-NoProfile", "-NonInteractive", "-NoLogo", "-EncodedCommand", command,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        raw, _ = await proc.communicate()
        if proc.returncode != 0:
            raise _Failure("RECOVERY-VOICE-UNAVAILABLE")
        return _decode_voice(raw)
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            except OSError:
                raise _Failure("RECOVERY-VOICE-CLOSE-UNCONFIRMED") from None
            try:
                await asyncio.wait_for(proc.wait(), 3)
                if proc.returncode is None:
                    raise _Failure("RECOVERY-VOICE-CLOSE-UNCONFIRMED")
            except Exception:
                raise _Failure("RECOVERY-VOICE-CLOSE-UNCONFIRMED") from None


def _align(ms):
    return ((ms + _FRAME_MS - 1) // _FRAME_MS) * _FRAME_MS


@dataclass(frozen=True, slots=True)
class _Sample:
    pcm: bytes
    seconds: int | float
    live_ms: int
    deadline: int
    intervals: tuple[tuple[int, int], ...]


def _backlog_ms(seconds: int | float) -> int:
    # Only full seconds and the exact half-second cap can enter the probe.
    # The public duration keeps its original type. All PCM indices, clocks
    # and release times are integral, including frame 1,875 at 37,500 ms.
    return int(seconds * 1000)


def _sample(clips, seconds, silence_ms):
    """Lay out three separately detectable replay anchors plus a fresh one."""
    if not is_probe_duration(seconds):
        raise ValueError("invalid audio probe duration")
    backlog = _backlog_ms(seconds)
    live_ms = max(10, (2 * silence_ms + 4999) // 1000) * 1000
    gap = _align(silence_ms + 100)
    first, middle, tail, live, filler = clips
    left = 80
    right = backlog - 80 - tail.ms
    center = _align((left + first.ms + right - middle.ms) // 2)
    fresh = backlog + live_ms - _align(silence_ms + _GRACE_MS + 500) - live.ms
    placements = ((left, first), (center, middle), (right, tail), (fresh, live))
    audio = bytearray((backlog + live_ms) * 32)
    intervals = []
    previous = None
    for at, clip in placements:
        if previous is not None:
            if at - previous < gap:
                return None  # This exact VAD cannot separate all the requested markers.
            cursor = previous + gap
            while cursor + filler.ms <= at - gap:
                audio[cursor*32:(cursor+filler.ms)*32] = filler.pcm
                cursor += filler.ms + 160
        audio[at*32:(at+clip.ms)*32] = clip.pcm
        intervals.append((at + clip.onset, at + clip.end))
        previous = at + clip.ms
    deadline = intervals[-1][1] - backlog + silence_ms + _GRACE_MS
    return _Sample(bytes(audio), seconds, live_ms, deadline, tuple(intervals))


def _elapsed(start):
    return (_clock() - start + 999_999) // 1_000_000


class _Lane:
    def __init__(self, config, key, stop, sample, start):
        self.stop, self.sample, self.start = stop, sample, start
        self.open_ms = self.backlog_ms = self.live_ms = self.terminal_ms = None
        self.admitted_ms = 0
        self.lowest_queue_ms = None
        self.peak_queue_growth_ms = 0
        self.live_done_ns = None
        self.finals = [None] * 4
        self.intervals = [None] * 4
        self.ids = set()
        self.catch_up = None
        self.sealed = False
        self.closed = False
        self.code = ""
        self.task = CloudAsrTask(config, key, self.receive, stop_requested=stop,
                                 on_failure=self._transport_failed)

    def _transport_failed(self, error):
        # A receiver can fail while the sender is waiting or just before a
        # queue overflow cancels its sibling. Keep that failure before close.
        if not self.code or self.code in _CAPACITY_FAILURES:
            self.code = _safe_code(error)

    async def receive(self, sentence):
        if self.sealed or not sentence.is_final or not sentence.text:
            return
        text = "".join(ch for ch in sentence.text if ch.isalnum())
        if text not in _WORDS:
            return
        i = _WORDS.index(text)
        if (sentence.task_id != self.task.task_id or sentence.sentence_id in self.ids
                or self.finals[i] is not None):
            self.code = "RECOVERY-MARKER-IDENTITY"
            return
        a, b = self.sample.intervals[i]
        begin, end = sentence.begin_ms, sentence.end_ms
        if (end is None or not 0 <= begin < end <= self.admitted_ms
                or b > self.admitted_ms or abs(begin-a) > 400 or abs(end-b) > 400
                or min(b, end) - max(a, begin) < (b-a) / 2):
            self.code = "RECOVERY-MARKER-CLOCK"
            return
        self.ids.add(sentence.sentence_id)
        self.finals[i] = _elapsed(self.start)
        self.intervals[i] = (begin, end)

    async def open(self):
        await self.task.open()
        self.open_ms = _elapsed(self.start)

    def _dequeue(self):
        # Reproduce SessionAudio's 20 ms live producer at the instant
        # BEFORE taking a frame. A later fast drain cannot undo an overflow.
        elapsed = max(0, _clock() - self.start)
        captured = elapsed // (_FRAME_MS * 1_000_000) * _FRAME_MS
        queued = _backlog_ms(self.sample.seconds) + min(captured, self.sample.live_ms) - self.admitted_ms
        if self.lowest_queue_ms is None:
            self.lowest_queue_ms = queued  # Opening was part of recovery, not live catch-up.
        growth = queued - self.lowest_queue_ms
        self.peak_queue_growth_ms = max(self.peak_queue_growth_ms, growth)
        if growth * 1_000_000 > _LIVE_NS:
            raise _Failure("RECOVERY-QUEUE-FULL")
        # Only a successful dequeue tightens the next admission's limit.
        self.lowest_queue_ms = min(self.lowest_queue_ms, queued - _FRAME_MS)

    async def send(self):
        sample = self.sample
        backlog_ms = _backlog_ms(sample.seconds)
        for offset in range(0, len(sample.pcm), _FRAME_BYTES):
            through = offset // 32 + _FRAME_MS
            # New audio accrues even while opening the two lanes and replaying
            # old frames. A late sender must drain every intervening frame.
            if through > backlog_ms:
                release = self.start + (through - backlog_ms) * 1_000_000
                while (delay := release - _clock()) > 0:
                    await _sleep(delay / 1_000_000_000)
            _check_stop(self.stop)
            if self.code:
                raise _Failure(self.code)

            self._dequeue()

            def admit():
                if self.stop() or self.admitted_ms != through - _FRAME_MS:
                    return False
                self.admitted_ms = through
                return True

            await self.task.send_pcm(sample.pcm[offset:offset+_FRAME_BYTES], on_admitted=admit)
            _check_stop(self.stop)
            if self.admitted_ms != through or self.task.sent_samples != through * 16:
                raise _Failure("RECOVERY-SEND-UNCONFIRMED")
            if through == backlog_ms:
                self.backlog_ms = _elapsed(self.start)
            # A socket can complete writes without suspending. Offer both
            # receivers and the other sender a turn even on an empty buffer.
            await asyncio.sleep(0)
        self.live_done_ns = _clock()
        self.live_ms = (self.live_done_ns - self.start + 999_999) // 1_000_000
        self.sealed = True  # A finish-triggered flush never counts as live.
        if all(value is not None for value in self.finals):
            self.catch_up = max(self.finals)
        if self.code:
            return
        if self.catch_up is None:
            self.code = "RECOVERY-MARKERS-MISSING"
        elif self.catch_up > sample.deadline or self.live_ms > sample.live_ms + _MAX_LIVE_LAG_MS:
            self.code = "RECOVERY-LATE"

    async def finish(self):
        await self.task.finish(timeout=_FINISH_TIMEOUT)
        _check_stop(self.stop)
        if not self.task.decoder.task_finished:
            raise _Failure("ASR-TERMINAL-MISSING")
        terminal_ns = _clock()
        self.terminal_ms = (terminal_ns - self.start + 999_999) // 1_000_000
        # The transport's finish timeout starts after sending its control
        # frame. Include that write and the wait for the other lane here.
        if terminal_ns - self.live_done_ns > _FINISH_TIMEOUT * 1_000_000_000:
            raise _Failure("RECOVERY-LATE")

    async def invoke(self, phase):
        try:
            await getattr(self, phase)()
        except Exception as error:
            cause = _safe_code(error)
            # A late finish cannot turn a missing or invalid marker into a capacity result.
            if not self.code or cause not in _CAPACITY_FAILURES:
                self.code = cause
            raise

    async def close(self):
        self.sealed = True
        try:
            await asyncio.wait_for(self.task.close(), timeout=_CLOSE_TIMEOUT)
            self.closed = self.task.close_confirmed is True
        except Exception:
            self.closed = False
        if not self.closed:
            self.code = "ASR-CLOSE-UNCONFIRMED"

    def report(self):
        return RecoveryLane(
            self.open_ms, self.backlog_ms, self.live_ms, *self.finals, self.catch_up,
            self.terminal_ms, self.task.sent_samples // 16, self.admitted_ms, self.closed,
            self.code or ("OK" if self.terminal_ms is not None else "RECOVERY-INCOMPLETE"),
            tuple(self.intervals), self.peak_queue_growth_ms,
        )


async def _pair(lanes, phase):
    jobs = [asyncio.create_task(lane.invoke(phase)) for lane in lanes]
    try:
        await asyncio.gather(*jobs)
    finally:
        for job in jobs:
            if not job.done():
                job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def _stage(config, key, sample, stop, progress):
    lanes = []
    code = ""
    closing = None

    def stopped():
        return closing is not None or stop()

    def retire():
        nonlocal closing
        if closing is None:
            closing = asyncio.gather(*(lane.close() for lane in lanes), return_exceptions=True)

    try:
        _notify(progress, "opening", sample.seconds)
        _check_stop(stop)
        start = _clock()
        for _ in range(2):
            lanes.append(_Lane(config, key, stopped, sample, start))
        await _guard(_pair(lanes, "open"), stop, _OPEN_TIMEOUT, retire)
        _notify(progress, "sending", sample.seconds)
        _check_stop(stop)
        if (_elapsed(start) >= sample.deadline
                or any(lane.open_ms > _backlog_ms(sample.seconds) for lane in lanes)):
            raise _Failure("RECOVERY-LATE")  # No chargeable PCM after an impossible start.
        remaining = max(0, sample.live_ms - _elapsed(start)) / 1000
        await _guard(_pair(lanes, "send"), stop, remaining + 2, retire)
        _notify(progress, "finishing", sample.seconds)
        _check_stop(stop)
        await _guard(_pair(lanes, "finish"), stop, _FINISH_TIMEOUT + 6, retire)
        code = next((lane.code for lane in lanes if lane.code), "")
    except Exception as error:
        code = _safe_code(error)
    finally:
        retire()
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await closing
            raise
    records = tuple(lane.report() for lane in lanes)
    if code == "ASR-CLOSE-UNCONFIRMED" or any(not lane.close_confirmed for lane in records):
        code = "ASR-CLOSE-UNCONFIRMED"
    elif stop():
        code = "RECOVERY-CANCELLED"
    elif code in _CAPACITY_FAILURES:
        # gather can see either failure first. Only explicit lane errors count:
        # a sibling cancelled by queue overflow has no independent failure.
        code = next((lane.code for lane in lanes if lane.code and lane.code not in _CAPACITY_FAILURES), code)
    elif not code and (len(records) != 2 or any(r.code != "OK" for r in records)):
        code = "RECOVERY-INCOMPLETE"
    return RecoveryStage(sample.seconds, not code, code or "OK", records,
                         sample.live_ms, sample.deadline, sample.intervals)


async def measure_audio_recovery(settings, key: str, *, max_seconds: int | float = MAX_PROBE_SECONDS,
                                 stop_requested=lambda: False, on_progress=None) -> RecoveryProbeResult:
    """Use only the authorized ASR configuration and fixed in-memory speech.

    Up to four two-lane stages with at most 16 live seconds per lane each.
    The combined PCM ceiling is 295 seconds, including all live frames.
    The owner must obtain consent and supply credentials. No settings are changed.
    A limited result preserves only earlier completed stages, never an extrapolation.
    """
    cancelled = False

    def stop():
        nonlocal cancelled
        try:
            cancelled = cancelled or bool(stop_requested())
        except Exception:
            cancelled = True
        return cancelled

    if stop():
        return RecoveryProbeResult("cancelled", "RECOVERY-CANCELLED")
    if getattr(settings, "asr_enabled", True) is not True:
        return RecoveryProbeResult("unavailable", "START-ASR-DISABLED")
    if type(key) is not str or not key.strip():
        return RecoveryProbeResult("unavailable", "ASR-CREDENTIAL-MISSING")
    if not is_probe_duration(max_seconds):
        return RecoveryProbeResult("unavailable", "ASR-PARAMETER")
    try:
        config = CloudAsrConfig(
            settings.cloud_asr_endpoint, model=settings.asr_model,
            silence_ms=settings.cloud_asr_silence_ms, vad_model=settings.cloud_asr_vad_model,
            language_hints=project_language_hints(settings, settings.active_project_id),
        )
    except Exception:
        return RecoveryProbeResult("unavailable", "ASR-PARAMETER")
    if config.model == MESSAGE_MODEL and "zh" not in config.language_hints:
        return RecoveryProbeResult("unavailable", "RECOVERY-LANGUAGE-UNAVAILABLE")
    stages, skipped = [], []
    verified = sent = 0

    def result(status, code, closed=True):
        return RecoveryProbeResult(status, code, tuple(stages), verified, sent, closed, tuple(skipped))

    _notify(on_progress, "preparing")
    try:
        clips = await _guard(_voice(), stop, _VOICE_TIMEOUT)
    except _Failure as error:
        if error.code == "RECOVERY-CANCELLED":
            return result("cancelled", error.code)
        if error.code == "RECOVERY-VOICE-CLOSE-UNCONFIRMED":
            return result("failed", error.code, False)
        return result("unavailable", error.code)
    except Exception:
        return result("unavailable", "RECOVERY-VOICE-UNAVAILABLE")

    steps = [seconds for seconds in _STEPS if seconds < max_seconds] + [max_seconds]
    for seconds in steps:
        if stop():
            return result("cancelled", "RECOVERY-CANCELLED")
        sample = _sample(clips, seconds, config.silence_ms)
        if sample is None:
            skipped.append(seconds)
            continue
        stage = await _stage(config, key, sample, stop, on_progress)
        stages.append(stage)
        sent += sum(lane.sent_ms for lane in stage.lanes)
        if not stage.passed:
            if stage.code == "ASR-CLOSE-UNCONFIRMED":
                return result("failed", stage.code, False)
            if stage.code == "RECOVERY-CANCELLED":
                return result("cancelled", stage.code)
            return result("limited" if verified else "failed", stage.code)
        verified = seconds
    if verified != max_seconds:
        return result("unavailable", "RECOVERY-SEGMENTS-UNAVAILABLE")
    return result("complete", "OK")
