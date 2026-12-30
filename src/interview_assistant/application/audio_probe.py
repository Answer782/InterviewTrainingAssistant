"""Own on-demand audio checks outside an interview, in the desktop's existing Job."""
from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime
from math import isfinite
from threading import Lock
from time import monotonic, monotonic_ns, perf_counter_ns

import numpy as np

from ..asr.cloud_key_store import CloudAsrKeyStore, CloudCredentialError
from ..asr.cloud_protocol import CloudAsrConfig, CloudAsrError, project_language_hints
from ..asr.cloud_transport import CloudAsrTask
from ..audio.device_selection import resolve_audio_device_selection
from ..audio.preprocess import AudioPreprocessor, NonFiniteAudioError
from ..audio.soundcard_helper import CaptureStopReceipt
from ..domain import CancellationToken
from ..session.speaker_transcripts import TranscriptSpeaker
from .process_lifecycle import (
    WorkerCleanupError,
    WorkerCleanupFailure,
    audio_probe_failure_index,
    safe_audio_probe_failure,
)
from .session_audio import create_capture_source, list_capture_devices
from .session_outbox import SessionOutbox

SAMPLE_SECONDS = 4
_MAX_SAMPLE_BYTES = SAMPLE_SECONDS * 32_000
_MAX_FRAME_BYTES = 64 * 1024
_SIGNAL_PEAK = 0.01
_NS_PER_SECOND = 1_000_000_000


class _ProbeLane:
    def __init__(self, speaker, source, stop_requested):
        self.speaker, self.source = speaker, source
        self._stop_requested = stop_requested
        self.device = None
        self.error = ""
        self._closing = None
        self._lock = Lock()
        self._peak = 0.0
        self._last_signal = None
        self._sample = None
        self._sample_window = None
        self._sample_deadline_ns = None
        self._sample_generation = None
        self._sample_admitted_frame = None
        self._sample_error = ""

    def receive(self, frame):
        if self.error:
            return
        untimed_gap = frame.capture_discontinuity and frame.capture_qpc_bounds_ns is None
        capture = self._capture_state() if untimed_gap else None
        peak = float(np.max(np.abs(frame.samples), initial=0.0))
        with self._lock:
            if self._stop_requested():
                return
            sample = self._sample
            if sample is not None:
                if self._sample_error or not self._matches_active_sample(frame):
                    sample = None
                elif untimed_gap:
                    identity = frame.capture_generation, frame.sequence
                    admitted = self._sample_admitted_frame
                    if (admitted is not None and identity[0] == admitted[0] and identity > admitted
                            and capture[0] == "ready" and capture[1] in (None, identity[0])):
                        # The original sample error stays behind already queued
                        # PCM. The unverified data never enters that queue.
                        self._sample_error = "ASR-AUDIO-GAP"
                    sample = None
                elif not self._in_sample_window(frame):
                    sample = None
            if not isfinite(peak):
                if sample is not None:
                    self._sample_error = "ASR-PCM-NONFINITE"
                return
            self._peak = max(self._peak, peak)
            if peak >= _SIGNAL_PEAK:
                self._last_signal = frame.wall_time_utc
            if sample is not None:
                if (len(sample) == sample.maxlen or frame.gap_before_frames or frame.capture_discontinuity
                        or frame.samples.nbytes > _MAX_FRAME_BYTES):
                    self._sample_error = "ASR-AUDIO-GAP"
                else:
                    sample.append(frame)
                    identity = frame.capture_generation, frame.sequence
                    if self._sample_admitted_frame is None or identity > self._sample_admitted_frame:
                        self._sample_admitted_frame = identity

    def _matches_active_sample(self, frame):
        return (monotonic_ns() < self._sample_deadline_ns
                and self.device is not None and frame.device_id == self.device.device_id
                and frame.stream_id == getattr(self.source, "stream_id", self.speaker.value)
                and (self._sample_generation is None or frame.capture_generation == self._sample_generation))

    def _in_sample_window(self, frame):
        start, end = self._sample_window
        packet = frame.capture_qpc_bounds_ns
        # The software read can return late or contain a split tail. Use the
        # original whole packet bounds, in the same clock domain as start/end.
        return (packet is not None and start <= packet[0] < packet[1] <= end
                and frame.sample_rate > 0
                and frame.channels > 0 and frame.samples.size > 0
                and frame.samples.size % frame.channels == 0)

    def begin_sample(self):
        state, generation = self._capture_state()
        if self.error or state != "ready":
            raise CloudAsrError("ASR-AUDIO-SOURCE")
        with self._lock:
            duration = int(SAMPLE_SECONDS * _NS_PER_SECOND)
            self._sample_deadline_ns = monotonic_ns() + duration
            start = perf_counter_ns()
            self._sample_window = start, start + duration
            self._sample_generation = generation
            self._sample_admitted_frame = None
            self._sample = deque(maxlen=50)
            self._sample_error = ""
            return self._sample_deadline_ns

    def sample_frames(self):
        with self._lock:
            if self._sample is None:
                raise CloudAsrError("ASR-AUDIO-SOURCE")
            if self._sample_error and not self._sample:
                raise CloudAsrError(self._sample_error)
            frames = tuple(self._sample)
            self._sample.clear()
            return frames

    def end_sample(self, *, check_error=False):
        with self._lock:
            self._sample = None
            self._sample_window = self._sample_deadline_ns = self._sample_generation = None
            self._sample_admitted_frame = None
            if check_error and self._sample_error:
                raise CloudAsrError(self._sample_error)

    def status(self):
        with self._lock:
            peak, self._peak = self._peak, 0.0
            last_signal = self._last_signal
        return {"speaker": self.speaker.value, "name": self.device.name[:160] if self.device else "",
                "level": round(min(1.0, peak) * 100),
                "last_signal": last_signal.isoformat() if isinstance(last_signal, datetime) else "",
                "error": self.error}

    @property
    def capture_ready(self):
        return self._capture_state()[0] == "ready"

    def _capture_state(self):
        state = getattr(self.source, "capture_state", None)
        return ((state.state_code, state.capture_generation) if state is not None
                else (self.source.state_code, None))

    def require_capture(self):
        state, generation = self._capture_state()
        if (self.error or state != "ready"
                or (self._sample_generation is not None and generation != self._sample_generation)):
            raise CloudAsrError("ASR-AUDIO-SOURCE")

    async def close(self):
        self.end_sample()
        if self._closing is None:
            self._closing = asyncio.create_task(self._close_source())
        await asyncio.shield(self._closing)

    async def _close_source(self):
        receipt = await self.source.close()
        if isinstance(receipt, CaptureStopReceipt) and not receipt.owner_close_confirmed:
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")


async def _close_probe_cloud(task):
    # STOP can cancel the sample observer while the sole cloud close is
    # already in progress. Wait for that same result before reporting exit.
    closing = asyncio.create_task(task.close())
    interrupted = None
    while True:
        try:
            await asyncio.shield(closing)
            break
        except asyncio.CancelledError as error:
            if closing.cancelled():
                raise WorkerCleanupError(WorkerCleanupFailure.PROVIDER) from error
            interrupted = interrupted or error
        except Exception as error:
            raise WorkerCleanupError(WorkerCleanupFailure.PROVIDER) from error
    if getattr(task, "close_confirmed", True) is not True:
        raise WorkerCleanupError(WorkerCleanupFailure.PROVIDER)
    if interrupted is not None:
        raise interrupted


class _ProbeRequest:
    def __init__(self, lane, stop_requested, failure_slot=None):
        self.lane = lane
        self.stop_requested = stop_requested
        self.failure_slot = failure_slot
        self.failure = None
        self.requires_capture = True
        if failure_slot is not None:
            failure_slot.value = 0  # A new accepted request owns this slot.

    def remember_failure(self, code):
        if self.failure is None and not self.stop_requested():
            self.failure = safe_audio_probe_failure(self.lane.speaker.value, code)
            if self.failure is not None and self.failure_slot is not None:
                self.failure_slot.value = audio_probe_failure_index(self.failure)
        return self.failure


async def _test_cloud(lane, settings, read_key, task_factory, emit, stop_requested, *, request=None):
    """Transmit only new audio from the selected test lane, capped at four seconds."""
    speaker = lane.speaker.value
    latest = ""
    request = request or _ProbeRequest(lane, stop_requested)

    async def sentence(value):
        nonlocal latest
        if not stop_requested() and value.is_final and value.text:
            latest = value.text[:512]

    if stop_requested():
        return
    if getattr(settings, "asr_enabled", True) is not True:
        raise CloudAsrError("START-ASR-DISABLED")
    lane.require_capture()
    try:
        key = read_key()
    except CloudCredentialError as error:
        raise CloudAsrError("ASR-CREDENTIAL-READ") from error
    if not key:
        raise CloudAsrError("ASR-CREDENTIAL-MISSING")
    try:
        config = CloudAsrConfig(settings.cloud_asr_endpoint, model=settings.asr_model,
                                silence_ms=settings.cloud_asr_silence_ms, vad_model=settings.cloud_asr_vad_model,
                                language_hints=project_language_hints(settings, settings.active_project_id))
    except ValueError as error:
        raise CloudAsrError("ASR-PARAMETER") from error
    if task_factory is None:
        task = CloudAsrTask(config, key, sentence, stop_requested=stop_requested,
                            require_open=lane.require_capture,
                            on_failure=lambda error: request.remember_failure(error.code))
    else:
        task = task_factory(config, key, sentence)
    del key
    sent = 0
    converter = AudioPreprocessor()
    try:
        if stop_requested():
            return
        lane.require_capture()
        await task.open()
        if stop_requested():
            return
        lane.require_capture()
        deadline = lane.begin_sample()
        emit({"kind": "audio_probe_cloud", "speaker": speaker, "status": "capturing"})
        while not stop_requested() and monotonic_ns() < deadline and sent < _MAX_SAMPLE_BYTES:
            lane.require_capture()
            for frame in lane.sample_frames():
                try:
                    values = converter.process(frame).samples
                except NonFiniteAudioError:
                    raise CloudAsrError("ASR-PCM-NONFINITE") from None
                if not np.isfinite(values).all():
                    raise CloudAsrError("ASR-PCM-NONFINITE")
                pcm = (values * 32767).astype("<i2").tobytes()[:_MAX_SAMPLE_BYTES - sent]
                for offset in range(0, len(pcm), 16384):
                    if stop_requested():
                        return
                    lane.require_capture()
                    try:
                        await task.send_pcm(pcm[offset:offset + 16384])
                    except Exception:
                        lane.require_capture()
                        raise
                    if stop_requested():
                        return
                    lane.require_capture()
                sent += len(pcm)
                if sent >= _MAX_SAMPLE_BYTES or monotonic_ns() >= deadline:
                    break
            if sent < _MAX_SAMPLE_BYTES and monotonic_ns() < deadline:
                await asyncio.sleep(0.02)
        if stop_requested():
            return
        lane.require_capture()
        # No frames are accepted after the first fault. If the cap is filled,
        # that fault belongs to the unused tail rather than the selected PCM.
        lane.end_sample(check_error=sent < _MAX_SAMPLE_BYTES)
        request.requires_capture = False
        if not sent:
            raise CloudAsrError("ASR-AUDIO-PROBE-EMPTY")
        emit({"kind": "audio_probe_cloud", "speaker": speaker, "status": "recognizing"})
        if not stop_requested():
            await task.finish(timeout=8)
    except CloudAsrError as error:
        request.remember_failure(error.code)
        raise
    finally:
        request.requires_capture = False
        lane.end_sample()
        try:
            await _close_probe_cloud(task)
        except WorkerCleanupError as error:
            if request.failure is not None:
                raise WorkerCleanupError(error.failures, probe_failure=request.failure) from error
            raise
    if not stop_requested():
        emit({"kind": "audio_probe_cloud", "speaker": speaker, "status": "complete", "text": latest})


def run_audio_probe_process(stop_event, connection, paths, settings, failure_slot=None):
    """Production spawn target with no interview, project, or phone state."""
    try:
        asyncio.run(_run_audio_probe(stop_event, connection, settings, failure_slot=failure_slot,
                                     read_key=lambda: CloudAsrKeyStore(paths.config).read()))
    except WorkerCleanupError as error:
        raise SystemExit(error.exit_code) from None


async def _run_audio_probe(stop_event, connection, settings, *, read_key,
                           source_factory=create_capture_source, task_factory=None, failure_slot=None):
    stop_requested = stop_event.is_set
    outbox = SessionOutbox(connection, stop_requested=stop_requested)
    cancel = CancellationToken()
    lanes, cloud, startup, watch, controller = {}, None, None, None, asyncio.current_task()
    active_request = None
    failures = WorkerCleanupFailure(0)
    probe_failure = None

    def emit(value):
        if not stop_requested():
            if value["kind"] == "audio_probe_cloud" and value["status"] in ("complete", "failed"):
                # The saved selection may have fallen back to a different
                # endpoint. Only this worker knows which lane it opened.
                device = lanes[value["speaker"]].device
                value = {**value, "device_id": device.device_id if device is not None else ""}
            outbox.send(value)

    def capture_failed(lane, code):
        lane.error = code
        emit({"kind": "error", "stage": "audio_probe_capture", "code": code,
              "audio_capture_speaker": lane.speaker.value,
              "audio_capture_failure": getattr(lane.source, "capture_failure", None)})

    async def observe_stop():
        sequence = 0
        while not stop_event.is_set():
            sequence += 1
            outbox.send(("progress", sequence, None, monotonic()))
            await asyncio.sleep(0.25)
        controller.cancel()

    async def open_lanes():
        interviewer, candidate = TranscriptSpeaker.INTERVIEWER, TranscriptSpeaker.CANDIDATE
        speakers = (interviewer,) if settings.effective_candidate_context_mode == "off" else (interviewer, candidate)
        # Both inventories use one native slot, and loopback start inventories
        # again. Open it before the microphone can leave that slot occupied.
        for speaker in speakers:
            if stop_requested():
                return
            lane = lanes[speaker.value] = _ProbeLane(speaker, source_factory(speaker), stop_requested)
            try:
                devices = await list_capture_devices(lane.source)
            except Exception:
                capture_failed(lane, "ASR-AUDIO-SOURCE")
                continue
            if stop_requested():
                return
            loopback = speaker is interviewer
            selection = resolve_audio_device_selection(
                microphone_devices=() if loopback else devices,
                loopback_devices=devices if loopback else (),
                saved_microphone_device_id=settings.microphone_device_id,
                saved_loopback_device_id=settings.loopback_device_id)
            device_id = selection.loopback_device_id if loopback else selection.microphone_device_id
            lane.device = next((item for item in devices if item.device_id == device_id), None)
            if lane.device is None:
                capture_failed(lane, "ASR-AUDIO-DEVICE-MISSING")
                continue
            if stop_requested():
                return
            try:
                await lane.source.start(lane.receive, cancel, device_id=device_id)
                if stop_requested():
                    return
                lane.require_capture()
            except Exception:
                capture_failed(lane, "ASR-AUDIO-SOURCE")
                await lane.close()

    async def retire_lost_lanes():
        for lane in lanes.values():
            if stop_requested():
                return
            if not lane.error and not lane.capture_ready:
                capture_failed(lane, "ASR-AUDIO-SOURCE")
                if active_request is not None and active_request.lane is lane and active_request.requires_capture:
                    # Device retirement can observe loss while the selected
                    # request is suspended inside its original PCM send.
                    active_request.remember_failure(lane.error)
                await lane.close()

    async def check_cloud(request):
        lane = request.lane
        try:
            await _test_cloud(lane, settings, read_key, task_factory, emit, stop_requested, request=request)
        except WorkerCleanupError:
            raise
        except CloudAsrError as error:
            if error.code == "ASR-CLOSE-UNCONFIRMED":
                raise WorkerCleanupError(WorkerCleanupFailure.PROVIDER, probe_failure=request.failure) from error
            failure = request.remember_failure(error.code)
            emit({"kind": "audio_probe_cloud", "speaker": lane.speaker.value,
                  "status": "failed", "code": failure.code if failure is not None else error.code})
        except Exception:
            failure = request.failure
            emit({"kind": "audio_probe_cloud", "speaker": lane.speaker.value,
                  "status": "failed", "code": failure.code if failure is not None else "AUDIO-PROBE-CLOUD"})

    try:
        watch = asyncio.create_task(observe_stop())
        startup = asyncio.create_task(open_lanes())
        await startup
        await retire_lost_lanes()
        emit({"kind": "audio_probe_ready", "lanes": tuple(lane.status() for lane in lanes.values())})
        loop = asyncio.get_running_loop()
        next_meter = loop.time()
        while not stop_event.is_set():
            if outbox.failure is not None:
                raise outbox.failure
            if cloud is not None and cloud.done():
                await cloud
                cloud = None
                active_request = None
            for _ in range(16):
                if stop_requested() or not connection.poll():
                    break
                command = connection.recv()
                if (cloud is None and not stop_requested() and isinstance(command, dict)
                        and command.get("kind") == "audio_probe_cloud"
                        and isinstance(command.get("speaker"), str) and command["speaker"] in lanes):
                    lane = lanes[command["speaker"]]
                    active_request = _ProbeRequest(lane, stop_requested, failure_slot)
                    if lane.error:
                        active_request.remember_failure(lane.error)
                        emit({"kind": "audio_probe_cloud", "speaker": lane.speaker.value,
                              "status": "failed", "code": lane.error})
                        active_request = None
                    else:
                        cloud = asyncio.create_task(check_cloud(active_request))
            await retire_lost_lanes()
            if loop.time() >= next_meter and not outbox.pending_count:
                emit({"kind": "audio_probe_levels", "lanes": tuple(lane.status() for lane in lanes.values())})
                next_meter = loop.time() + 0.2
            await asyncio.sleep(0.02)
    except asyncio.CancelledError:
        if not stop_event.is_set():
            raise
    except (EOFError, BrokenPipeError):
        if not stop_event.is_set():
            failures |= WorkerCleanupFailure.IPC
    except WorkerCleanupError as error:
        failures |= error.failures
        probe_failure = error.probe_failure
        if not stop_event.is_set() and outbox.failure is None:
            event = {"kind": "fatal", "code": "AUDIO-PROBE-CLOSE-UNCONFIRMED"}
            if probe_failure is not None:
                event.update(speaker=probe_failure.speaker, probe_primary_code=probe_failure.code)
            emit(event)
    except Exception as error:
        emit({"kind": "fatal", "code": error.code if isinstance(error, CloudAsrError) else "AUDIO-PROBE-START"})
    finally:
        cancel.cancel()
        pending = tuple(task for task in (startup, cloud, watch) if task is not None)
        for task in pending:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*pending, *(lane.close() for lane in lanes.values()), return_exceptions=True)
        cloud_error = results[pending.index(cloud)] if cloud is not None else None
        if isinstance(cloud_error, WorkerCleanupError):
            failures |= cloud_error.failures
            # STOP may revoke business IPC while the original provider close
            # is pending. Its terminal outcome still owns the earlier failure.
            probe_failure = probe_failure or cloud_error.probe_failure
        if any(isinstance(result, BaseException) for result in results[len(pending):]):
            failures |= WorkerCleanupFailure.AUDIO
        drain = not stop_event.is_set()
        try:
            await asyncio.to_thread(outbox.close, drain=drain)
        except (Exception, asyncio.CancelledError):
            failures |= WorkerCleanupFailure.IPC
        if outbox.failure is not None or (drain and not outbox.delivery_complete):
            failures |= WorkerCleanupFailure.IPC
        if failures:
            raise WorkerCleanupError(failures, probe_failure=probe_failure)
