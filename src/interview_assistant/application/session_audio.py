"""Two disposable capture/ASR lanes inside the isolated session worker.

No replay, recovery recording, device substitution across roles or answer
requests live here. The outer process owner enforces the two-second STOP.
"""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum, IntFlag
from threading import Lock
from time import monotonic, monotonic_ns, perf_counter_ns
from uuid import uuid4

import numpy as np

from ..asr.cloud_protocol import CloudAsrConfig, CloudAsrError, current_pack_hints, project_language_hints
from ..asr.cloud_transport import ESTABLISHED_ASR_CLOSE_BUDGET_SECONDS, CloudAsrTask
from ..audio.device_selection import resolve_audio_device_selection
from ..audio.endpoint_microphone import (
    MicrophoneEndpointUnavailable,
    SoundCardEndpointMicrophoneSource,
)
from ..audio.fallbacks import LoopbackEndpointUnavailable, SoundCardLoopbackSource
from ..audio.preprocess import AudioPreprocessor, NonFiniteAudioError
from ..audio.soundcard_helper import CaptureStopReceipt
from ..audio.types import AudioFrame
from ..domain import CancellationToken
from ..session.speaker_transcripts import ConfirmedTranscript, TranscriptSpeaker
from .process_lifecycle import (
    RECENT_ASR_PROGRESS_SECONDS,
    WorkerFault,
    remember_audio_device_loss,
    remember_worker_failure,
    worker_reopen_delay,
)

# Native capture and the established ASR task close in parallel. Reserve the
# cloud close envelope plus time to join the sender and settle local ownership.
_LANE_RECOVERY_CLOSE_TIMEOUT_SECONDS = ESTABLISHED_ASR_CLOSE_BUDGET_SECONDS + 2.0
# Resume can spend up to 10s enumerating twice, 25s starting recognition,
# and 5s opening the original recorder. Leave room for local handoffs.
_LANE_OPEN_TIMEOUT_SECONDS = 45.0
_RECENT_SOUND_SECONDS = 1.5
_SOUND_PEAK = 0.01
_FRAME_CAPACITY = 50
_NATIVE_GAP_REARM_SAMPLES = 2 * 16_000
_RECENT_SENT_PCM_NS = 2_000_000_000
_NATIVE_GAP_REPEAT_DELAY_SECONDS = 2.0
_ASR_ESTABLISHED_CONNECTION_MS = 60_000


class _LaneRecovery(IntFlag):
    ORDINARY = 1
    INTERVIEWER_NATIVE_GAP = 2
    CANDIDATE_NATIVE_GAP = 4


class _CaptureCancellation(CancellationToken):
    def __init__(self, stop_requested):
        super().__init__()
        self._stop_requested = stop_requested

    @property
    def cancelled(self) -> bool:
        return super().cancelled or self._stop_requested()


@dataclass(frozen=True, slots=True)
class _Onset:
    start_ns: int
    generation: int
    pending_sample: int | None = None


@dataclass
class _Lane:
    speaker: TranscriptSpeaker
    source: object
    task: object = None
    queue: deque[AudioFrame] = field(default_factory=deque)
    frame_lock: Lock = field(default_factory=Lock)
    frame_ready: asyncio.Event = field(default_factory=asyncio.Event)
    wake_pending: bool = False
    overflowed: bool = False
    clocks: deque[tuple[int, int, int, int, int]] = field(default_factory=lambda: deque(maxlen=4096))
    onsets: dict[str, _Onset] = field(default_factory=dict)
    samples: int = 0
    capture_generation_start_sample: int = 0
    last_pcm_captured_at_ns: int | None = None
    native_early_retry_used: bool = False
    native_gap_suspended: bool = False
    capture_id: str = field(default_factory=lambda: uuid4().hex)
    generation: int = 0
    accepting: bool = False
    cancel: CancellationToken = field(default_factory=CancellationToken)
    closing: asyncio.Task | None = None
    recognition_closing: asyncio.Task | None = None
    sender: asyncio.Task | None = None
    last_network_progress: float | None = None
    last_sound_sent: float | None = None
    # None revokes PCM. Zero is an original newly opened native endpoint.
    asr_admitted_after_qpc_ns: int | None = 0
    waiting_for_candidate_permission: bool = False
    # Last valid window admission as (capture generation, producer sequence).
    qpc_window_admitted_frame: tuple[int, int] | None = None
    sending_since_ns: int | None = None

    def candidate_onset_is_retired(self, onset: _Onset | None) -> bool:
        return (self.speaker is TranscriptSpeaker.CANDIDATE and onset is not None
                and onset.pending_sample is not None and onset.generation < self.generation)


def create_capture_source(speaker):
    if speaker is TranscriptSpeaker.INTERVIEWER:
        return SoundCardLoopbackSource(use_helper_process=False)
    return SoundCardEndpointMicrophoneSource()


async def list_capture_devices(source, *, wait_current=None):
    options = {"wait_current": wait_current} if wait_current is not None else {}
    if isinstance(source, SoundCardEndpointMicrophoneSource):
        return await source.list_devices(bounded=True, **options)
    if isinstance(source, SoundCardLoopbackSource):
        return await source.list_devices(**options)
    return await source.list_devices()


class AudioSourceLost(CloudAsrError):
    """The previously opened lane stopped reporting capture readiness."""

    def __init__(self, speaker: TranscriptSpeaker) -> None:
        super().__init__("ASR-AUDIO-SOURCE")
        self.speaker = speaker


class AudioFrameGap(CloudAsrError):
    """The original capture lane lost audio before it could be admitted."""

    def __init__(self, speaker: TranscriptSpeaker, *, queue_timing: dict[str, int] | None = None,
                 capture_timing: dict[str, int | bool] | None = None) -> None:
        super().__init__("ASR-AUDIO-QUEUE-FULL" if queue_timing is not None else "ASR-AUDIO-GAP", retryable=True)
        self.speaker = speaker
        self.queue_timing = queue_timing
        self.capture_timing = capture_timing


def _capture_gap_timing(frame: AudioFrame) -> dict[str, int | bool]:
    native_gap = frame.native_capture_gap
    timing = {
        "native_discontinuity": frame.capture_discontinuity or native_gap is not None,
        "native_timestamp_verified": frame.capture_qpc_bounds_ns is not None,
        "dropped_blocks": frame.gap_before_frames,
        "capture_generation": frame.capture_generation,
        "dequeue_delay_ms": max(0, (monotonic_ns() - frame.captured_at_monotonic_ns) // 1_000_000),
    }
    if frame.read_started_at_monotonic_ns is not None:
        timing["read_duration_ms"] = max(0, (frame.captured_at_monotonic_ns
            - frame.read_started_at_monotonic_ns) // 1_000_000)
    if native_gap is not None:
        timing["wasapi_flags"] = native_gap.wasapi_flags
        if native_gap.padded_frames:
            timing["padded_frames"] = native_gap.padded_frames
        if native_gap.quality_warning:
            timing["quality_warning"] = True
        for key in ("native_position_delta_samples", "native_clock_delta_us", "native_packet_age_us"):
            if (value := getattr(native_gap, key)) is not None:
                timing[key] = value
    return timing


class OriginalEndpointUnavailable(CloudAsrError):
    """The selected lane cannot open its original endpoint."""

    def __init__(self, speaker: TranscriptSpeaker) -> None:
        super().__init__("ASR-AUDIO-ORIGINAL-UNAVAILABLE")
        self.speaker = speaker


def _require_original_endpoint(speaker, endpoint, devices):
    loopback = speaker is TranscriptSpeaker.INTERVIEWER
    selection = resolve_audio_device_selection(
        microphone_devices=() if loopback else devices,
        loopback_devices=devices if loopback else (),
        saved_microphone_device_id=None if loopback else endpoint,
        saved_loopback_device_id=endpoint if loopback else None,
    )
    selected = selection.loopback_device_id if loopback else selection.microphone_device_id
    if not endpoint or selected != endpoint:
        raise OriginalEndpointUnavailable(speaker)


class InterviewerTransitionTimeout(TimeoutError):
    """The original pause or resume owner exhausted its transition budget."""

    code = "WORKER-COMMAND-TIMEOUT"


class AudioStartupStage(Enum):
    DEVICES_SELECTED = "devices_selected"
    VERIFYING_NETWORK = "verifying_network"
    RECOGNITION_STARTED = "recognition_started"
    CAPTURE_OPENED = "capture_opened"


async def find_capture_endpoint(speaker: TranscriptSpeaker, endpoint: str) -> str:
    """Return the name of the exact stable endpoint, or an empty valid lookup."""
    source = create_capture_source(speaker)
    try:
        interviewer = speaker is TranscriptSpeaker.INTERVIEWER
        devices = tuple(await (source.list_devices() if interviewer else source.list_devices(bounded=True)))
        # Validate the whole snapshot before treating either finding as evidence.
        selected = resolve_audio_device_selection(
            microphone_devices=() if interviewer else devices,
            loopback_devices=devices if interviewer else (),
            saved_microphone_device_id=None if interviewer else endpoint,
            saved_loopback_device_id=endpoint if interviewer else None,
        )
        device = selected.loopback_device_id if interviewer else selected.microphone_device_id
        return next(item.name for item in devices if item.device_id == endpoint) if device == endpoint else ""
    finally:
        receipt = await source.close()
        if isinstance(receipt, CaptureStopReceipt) and not receipt.owner_close_confirmed:
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")


class SessionAudio:
    def __init__(self, settings, pack, asr_key, *, on_onset, on_final,
                 on_empty, on_partial, scope, source_factory=None, task_factory=None, usage=None,
                 required_endpoint: tuple[TranscriptSpeaker, str] | None = None,
                 recovery_key_getter=None, lane_recovery_used=None, on_gap=None, stop_requested=lambda: False,
                 on_startup_progress=lambda _stage: None, require_network_stability=False,
                 paused_interviewer_endpoint: str | None = None, startup_failure_slot=None,
                 lost_audio_endpoint=None, on_candidate_onset_confirmed=None, candidate_muted=False,
                 candidate_mute_requested: Callable[[], bool] | None = None):
        self.settings, self.pack, self.scope = settings, pack, scope
        self._key = asr_key
        self.on_onset, self.on_final = on_onset, on_final
        self._on_candidate_onset_confirmed = on_candidate_onset_confirmed
        self.on_empty, self.on_partial = on_empty, on_partial
        self._source_factory = source_factory or create_capture_source
        self._task_factory = task_factory
        self._usage = usage
        self._required_endpoint = required_endpoint
        self._recovery_key_getter = recovery_key_getter
        self._lane_recovery_used = lane_recovery_used
        self._lane_recovery_reserved = 0
        self._network_recovery_owner: _Lane | None = None
        self._on_gap = on_gap
        self._stop_requested = stop_requested
        self._on_startup_progress = on_startup_progress
        self._startup_failure_slot = startup_failure_slot
        self._lost_audio_endpoint = lost_audio_endpoint
        self._require_network_stability = require_network_stability
        self._lanes = []
        self._startup = []
        self._startup_finished = asyncio.Event()
        self._config = None
        self._interviewer_paused = paused_interviewer_endpoint is not None
        self._interviewer_endpoint = paused_interviewer_endpoint or ""
        self._candidate_muted_at_start = candidate_muted
        self._candidate_mute_requested = candidate_mute_requested
        self._candidate_close_pending = False
        self._lane_transitions: dict[TranscriptSpeaker, asyncio.Task] = {}
        self._preprocessor = AudioPreprocessor()
        self._accepting = self.ready = False
        self._closed = False
        self._closing = None
        self.failure = None
        self._devices = ()
        self._device_options = {"microphones": (), "loopbacks": ()}

    @property
    def devices(self):
        """Actual-open endpoint IDs: loopback, then microphone if enabled."""
        return self._devices

    @property
    def interviewer_paused(self) -> bool:
        return self._interviewer_paused

    @property
    def device_options(self):
        """Display metadata from the same enumeration used for this start."""
        return dict(self._device_options)

    def activity(self) -> dict[str, str]:
        return {speaker: state for speaker, (_, state) in self.activity_observation().items()}

    def capture_id_for(self, speaker: TranscriptSpeaker) -> str | None:
        """Read the exact lane even during its ordered retirement notice."""
        return next((lane.capture_id for lane in self._lanes if lane.speaker is speaker), None)

    def activity_observation(self) -> dict[str, tuple[str, str]]:
        """Sample activity together with the capture that produced it."""
        now = monotonic()
        states = {}
        for lane in self._lanes:
            if not self.ready or not self._accepts_pcm(lane) or not self._source_ready(lane):
                continue
            if any(not lane.candidate_onset_is_retired(onset) for onset in lane.onsets.values()):
                state = "waiting_final"
            elif lane.last_sound_sent is not None and now - lane.last_sound_sent <= _RECENT_SOUND_SECONDS:
                state = "sound_sent"
            else:
                state = "quiet"
            states[lane.speaker.value] = lane.capture_id, state
        return states

    @staticmethod
    def _attach_capture_failure(error, lane) -> None:
        if failure := getattr(lane.source, "capture_failure", None):
            error.capture_failure = failure
            error.capture_speaker = lane.speaker.value

    def _fail(self, error):
        if isinstance(error, AudioSourceLost):
            lane = next((item for item in self._lanes if item.speaker is error.speaker), None)
            if lane is not None:
                self._attach_capture_failure(error, lane)
        starting = not self._startup_finished.is_set()
        if (isinstance(error, (CloudAsrError, InterviewerTransitionTimeout))
                and (starting or self.ready) and not self._closed and not self._stop_requested()):
            # This registration precedes provider rollback and survives loss
            # of the worker's business pipe or its native exit result.
            if isinstance(error, InterviewerTransitionTimeout):
                remember_worker_failure(self._startup_failure_slot, error.code, error.code, retryable=True)
            elif not starting and isinstance(error, (AudioSourceLost, OriginalEndpointUnavailable)):
                endpoint = self._devices[0 if error.speaker is TranscriptSpeaker.INTERVIEWER else 1]
                remember_audio_device_loss(self._startup_failure_slot, error.speaker.value, error.code,
                                           endpoint_slot=self._lost_audio_endpoint, endpoint=endpoint)
            else:
                stage = "START-AUDIO" if starting else "SESSION-RUNTIME"
                remember_worker_failure(self._startup_failure_slot, stage, error.code, retryable=error.retryable)
        self.ready = self._accepting = False
        for lane in self._lanes:
            lane.cancel.cancel()
        if self.failure is not None and not self.failure.done():
            self.failure.set_result(error)
        self._startup_finished.set()

    def _transport_failed(self, lane, error):
        if (self._closed or self._stop_requested() or lane.asr_admitted_after_qpc_ns is None
                or self._candidate_close_requested(lane)
                or not any(current is lane for current in self._lanes)):
            return
        if not self._startup_finished.is_set():
            self._fail(error)
        elif self.ready:
            # The receiver can confirm the first failure while PCM awaits its
            # original write. Observe it here without waiting on that sender.
            self._lane_failed(lane, error)

    def _lane_failed(self, lane, error):
        if (self._accepts(lane) and not self._candidate_close_requested(lane)
                and not self._try_lane_recovery(lane, error)):
            if isinstance(error, CloudAsrError):
                error.capture_speaker = lane.speaker.value
            self._fail(error)

    def _new_lane(self, speaker):
        return _Lane(speaker, self._source_factory(speaker), cancel=_CaptureCancellation(self._stop_requested))

    async def start(self):
        if self._closed or self.failure is not None:
            raise RuntimeError("session_audio_already_started")
        self._loop = asyncio.get_running_loop()
        self.failure = self._loop.create_future()
        try:
            if self._stop_requested():
                raise asyncio.CancelledError
            candidate_enabled = self.settings.effective_candidate_context_mode != "off"
            enabled = {TranscriptSpeaker.INTERVIEWER: not self._interviewer_paused,
                       TranscriptSpeaker.CANDIDATE: candidate_enabled}
            for speaker, should_capture in enabled.items():
                if should_capture:
                    # Keep each original source owned if constructing its peer fails.
                    self._lanes.append(self._new_lane(speaker))
            snapshots = {}
            # Both default sources borrow the same capacity-one native probe.
            for lane in self._lanes:
                if self._closed or self._stop_requested():
                    raise asyncio.CancelledError
                enumeration = asyncio.create_task(list_capture_devices(lane.source))
                self._startup = [enumeration]
                snapshots[lane.speaker] = await enumeration
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError
            loopbacks = snapshots.get(TranscriptSpeaker.INTERVIEWER, ())
            microphones = snapshots.get(TranscriptSpeaker.CANDIDATE, ())
            self._device_options = {
                "microphones": tuple((item.device_id, item.name) for item in microphones),
                "loopbacks": tuple((item.device_id, item.name) for item in loopbacks),
            }
            speaker, endpoint = self._required_endpoint or (None, None)
            selection = resolve_audio_device_selection(
                microphone_devices=microphones, loopback_devices=loopbacks,
                saved_microphone_device_id=(endpoint if speaker is TranscriptSpeaker.CANDIDATE
                                            else self.settings.microphone_device_id),
                saved_loopback_device_id=(endpoint if speaker is TranscriptSpeaker.INTERVIEWER
                                          else self.settings.loopback_device_id))
            if self._required_endpoint is not None and enabled[speaker]:
                selected = (selection.loopback_device_id if speaker is TranscriptSpeaker.INTERVIEWER
                            else selection.microphone_device_id)
                if selected != endpoint:
                    raise OriginalEndpointUnavailable(speaker)
            selected_devices = {TranscriptSpeaker.INTERVIEWER: selection.loopback_device_id or "",
                                TranscriptSpeaker.CANDIDATE: selection.microphone_device_id or ""}
            if any(not selected_devices[lane.speaker] for lane in self._lanes):
                raise CloudAsrError("ASR-AUDIO-DEVICE-MISSING")
            self._on_startup_progress(AudioStartupStage.DEVICES_SELECTED)
            vocabulary = self.settings.cloud_asr_project_vocabulary
            terms = vocabulary.get(self.scope.project_id, self.settings.cloud_asr_vocabulary)
            context, hints = current_pack_hints(self.pack, context=self.settings.cloud_asr_context,
                                                vocabulary=terms)
            if self.scope.project_id in vocabulary and not terms:
                context, hints = "", ()
            self._config = CloudAsrConfig(self.settings.cloud_asr_endpoint, model=self.settings.asr_model,
                silence_ms=self.settings.cloud_asr_silence_ms, vad_model=self.settings.cloud_asr_vad_model,
                context=context, vocabulary=hints,
                language_hints=project_language_hints(self.settings, self.scope.project_id))
            for lane in self._lanes:
                if lane.speaker is TranscriptSpeaker.CANDIDATE and self._candidate_muted_at_start:
                    lane.asr_admitted_after_qpc_ns = None
                else:
                    self._create_task(lane, self._key)
            self._key = ""
            recognizing = [lane for lane in self._lanes if lane.task is not None]
            self._startup = [asyncio.create_task(self._open_lane(lane)) for lane in recognizing]
            await asyncio.gather(*self._startup)  # open waits for remote task-started.
            if self.failure.done():
                raise self.failure.result()
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError
            if self._require_network_stability and recognizing:
                self._on_startup_progress(AudioStartupStage.VERIFYING_NETWORK)
                # Probe the actual replacement connection before any recorder starts.
                probe = asyncio.create_task(recognizing[0].task.confirm_network_stability(
                    current=lambda: not self._closed and not self._stop_requested()))
                self._startup = [probe]
                await probe
                for lane in recognizing:
                    lane.task.check_ready_to_send()
                if self._closed or self._stop_requested():
                    raise asyncio.CancelledError
            self._on_startup_progress(AudioStartupStage.RECOGNITION_STARTED)
            self._accepting = True
            self._startup = [asyncio.create_task(self._start_capture(
                lane, selected_devices[lane.speaker], original=lane.speaker is speaker))
                             for lane in self._lanes]
            await asyncio.gather(*self._startup)
            self._startup = []
            if self._closed or not self._accepting:
                if self.failure.done():
                    raise self.failure.result()
                raise CloudAsrError("ASR-AUDIO-START-CANCELLED")
            if self._stop_requested():
                raise asyncio.CancelledError
            # Native device opens yield. Recheck all lanes at the boundary
            # where the initial ready publication would admit the scene.
            for lane in self._lanes:
                self._check_lane_ready(lane)
            self._devices = (selected_devices[TranscriptSpeaker.INTERVIEWER],
                             selected_devices[TranscriptSpeaker.CANDIDATE])
            if self._devices[0]:
                self._interviewer_endpoint = self._devices[0]
            self.ready = True
            self._on_startup_progress(AudioStartupStage.CAPTURE_OPENED)
            self._startup_finished.set()
        except BaseException as error:
            self._fail(error)
            original = self.failure.result()
            try:
                await self.close()
            except Exception as close_error:
                original.add_note("audio close failed: " + type(close_error).__name__)
            if isinstance(error, Exception) and original is not error:
                # Transport rollback remains observable through close(); the
                # original startup rejection owns the business classification.
                raise original from None
            raise

    def _create_task(self, lane, key, *, require_open=None):
        async def sentence(value):
            await self._sentence(lane, value)
        if self._task_factory is None:
            lane.task = CloudAsrTask(
                self._config, key, sentence, pcm_is_current=lambda: self._accepts_pcm(lane),
                stop_requested=self._stop_requested, require_open=require_open,
                on_failure=lambda error: self._transport_failed(lane, error))
        else:
            lane.task = self._task_factory(self._config, key, sentence)
        if self._usage is not None:
            self._usage.bind_asr_task(lane.task)

    async def _open_lane(self, lane):
        await lane.task.open()
        lane.last_network_progress = monotonic()  # The remote task-started handshake completed.

    async def _start_capture(self, lane, device, *, original=False, current=None):
        if self._closed or self._stop_requested() or (current is not None and not current()):
            raise asyncio.CancelledError
        lane.accepting = True
        # The loopback adapter enumerates again inside start. Only that native
        # call queues behind the peer, while recorder and cloud work remain independent.
        options = ({"wait_current": current}
                   if current is not None and isinstance(lane.source, SoundCardLoopbackSource) else {})
        if isinstance(lane.source, SoundCardEndpointMicrophoneSource):
            options["recognition_boundary"] = lambda: lane.asr_admitted_after_qpc_ns
        try:
            await lane.source.start(self._sink(lane), lane.cancel, device_id=device, **options)
        except (LoopbackEndpointUnavailable, MicrophoneEndpointUnavailable) as error:
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError from None
            if original:
                unavailable = OriginalEndpointUnavailable(lane.speaker)
                self._attach_capture_failure(unavailable, lane)
                raise unavailable from error
            self._attach_capture_failure(error, lane)
            raise
        except Exception as error:
            self._attach_capture_failure(error, lane)
            raise
        # A ready source can fill its queue while the other device is still
        # opening. Drain each source as soon as its own native open returns.
        if (self._accepts(lane) and lane.asr_admitted_after_qpc_ns is not None
                and (current is None or current())):
            lane.sender = asyncio.create_task(self._send(lane))

    async def set_interviewer_paused(self, paused: bool, *, key_getter, on_pause=None,
                                    on_confirm=lambda: True) -> bool:
        """Retire/reopen one lane and synchronously confirm its admitted state."""
        speaker = TranscriptSpeaker.INTERVIEWER
        if not self.ready or self._closed or self._stop_requested() or speaker in self._lane_transitions:
            return False
        if paused == self._interviewer_paused:
            return on_confirm()
        if paused:
            # Reject old capture/ASR callbacks before yielding to physical shutdown.
            self._lanes[0].accepting = False
        transition = asyncio.create_task(self._change_interviewer(paused, key_getter, on_confirm))
        self._lane_transitions[speaker] = transition
        if paused and on_pause is not None:
            # Clear queued speech only after this transition owns the pause.
            # No old callback can reinsert input before the lane closes.
            on_pause()
        return await asyncio.shield(transition)

    async def _change_interviewer(self, paused, key_getter, on_confirm):
        loop = asyncio.get_running_loop()
        expires_at = loop.time() + _LANE_OPEN_TIMEOUT_SECONDS
        deadline = asyncio.timeout_at(expires_at)

        def current():
            if not self.ready or self._closed or self._stop_requested():
                return False
            # A native result can finish in the first loop turn after the
            # deadline, before asyncio runs its timeout callback.
            if loop.time() >= expires_at:
                raise InterviewerTransitionTimeout
            return True

        try:
            async with deadline:
                if not current():
                    return False
                if paused:
                    await self._close_lane(self._lanes[0])
                    if not current():
                        return False
                elif not await self._resume_interviewer(key_getter, current):
                    return False
        except OriginalEndpointUnavailable:
            raise
        except Exception as error:
            if type(error) is TimeoutError and deadline.expired():
                expired = InterviewerTransitionTimeout()
                self._fail(expired)
                raise expired from None
            self._fail(error)
            raise
        else:
            self._interviewer_paused = paused
            # Queue the manual confirmation before releasing the lane. Its
            # receiver can report EOF before the outer shield waiter resumes.
            # The Host retains ownership of any publication failure.
            return on_confirm()
        finally:
            self._lane_transitions.pop(TranscriptSpeaker.INTERVIEWER)

    async def _resume_interviewer(self, key_getter, current):
        # An old callback retains the retired lane, its clock and its capture
        # ID. Reopening cannot reauthorize any of that work.
        if not self._interviewer_endpoint:
            raise OriginalEndpointUnavailable(TranscriptSpeaker.INTERVIEWER)
        lane = self._new_lane(TranscriptSpeaker.INTERVIEWER)
        if self._lanes and self._lanes[0].speaker is TranscriptSpeaker.INTERVIEWER:
            self._lanes[0] = lane
        else:
            self._lanes.insert(0, lane)
        try:
            devices = await list_capture_devices(lane.source, wait_current=current)
            if not current():
                return False
            _require_original_endpoint(lane.speaker, self._interviewer_endpoint, devices)
            key = key_getter()
            if not current():
                return False
            self._create_task(lane, key)
            del key
            await self._open_lane(lane)
            if not current():
                return False
            await self._start_capture(lane, self._interviewer_endpoint, original=True, current=current)
        except OriginalEndpointUnavailable:
            # The original endpoint can disappear after the first inventory.
            await self._close_lane(lane)
            raise
        if not current():
            return False
        self._check_lane_ready(lane)
        self._devices = (self._interviewer_endpoint, self._devices[1])
        return True

    async def set_candidate_muted(self, muted: bool, *, key_getter, on_muted) -> bool:
        """Keep the native microphone open. Each unmute starts fresh cloud ASR."""
        speaker = TranscriptSpeaker.CANDIDATE
        notified = False
        original = self._lane_transitions.get(speaker)
        lane = next((item for item in self._lanes if item.speaker is speaker), None)
        if original is not None and not muted and lane is not None and lane.native_gap_suspended:
            # A click on the suspension notice may arrive before the old task closes.
            await asyncio.shield(original)
        elif original is not None:
            if not muted or not self.ready or self._candidate_close_pending:
                return False
            # The recoverer owns its original retirement. Ask it to leave
            # the candidate microphone in the muted state and join that task.
            self._candidate_close_pending = True
            try:
                on_muted()
                notified = True
                await asyncio.shield(original)
            finally:
                self._candidate_close_pending = False
        lane = next((item for item in self._lanes if item.speaker is speaker), None)
        if not self.ready or lane is None or not self._accepts(lane) or speaker in self._lane_transitions:
            return False
        if muted == (lane.asr_admitted_after_qpc_ns is None):
            return True
        if muted:
            self._revoke_candidate_pcm(lane)
        transition = asyncio.create_task(self._change_candidate_recognition(lane, muted, key_getter))
        self._lane_transitions[speaker] = transition
        if muted and not notified:
            on_muted()
        return await asyncio.shield(transition)

    @staticmethod
    def _revoke_candidate_pcm(lane):
        # Revoke the original callback and queued PCM before yielding to close.
        with lane.frame_lock:
            lane.asr_admitted_after_qpc_ns = None
            lane.waiting_for_candidate_permission = False
            lane.qpc_window_admitted_frame = None
            lane.queue.clear()
            lane.frame_ready.clear()
            lane.overflowed = False
        lane.onsets.clear()
        lane.last_sound_sent = None

    async def _change_candidate_recognition(self, lane, muted, key_getter):
        try:
            if muted:
                await self._close_candidate_recognition(lane)
                return self._accepts(lane)
            if not self._source_ready(lane):
                raise OriginalEndpointUnavailable(lane.speaker)
            try:
                self._create_task(lane, key_getter())
                await self._open_lane(lane)
                if not self._accepts(lane):
                    return False  # STOP already owns the new task.
                self._check_lane_ready(lane)
            except Exception:
                await self._close_candidate_recognition(lane)
                raise
            with lane.frame_lock:
                lane.asr_admitted_after_qpc_ns = perf_counter_ns()
                lane.qpc_window_admitted_frame = None
                # A successful handshake precedes the desktop's ACK. Only
                # after its shared permission opens can fresh samples qualify.
                lane.waiting_for_candidate_permission = self._candidate_close_requested(lane)
            if lane.native_gap_suspended:
                # Delayed activity or gap notices from the suspended recognition stay retired.
                lane.capture_id = uuid4().hex
                lane.native_gap_suspended = False
            lane.sender = asyncio.create_task(self._send(lane))
            return True
        finally:
            self._lane_transitions.pop(lane.speaker, None)

    async def _close_candidate_recognition(self, lane) -> None:
        if lane.recognition_closing is None:
            lane.recognition_closing = asyncio.create_task(self._close_candidate_recognition_owned(lane))
        await asyncio.shield(lane.recognition_closing)
        lane.recognition_closing = None

    async def _close_candidate_recognition_owned(self, lane) -> None:
        if lane.sender is not None:
            lane.sender.cancel()
        if lane.task is not None:
            try:
                if getattr(lane.task, "close_confirmed", False) is not True:
                    await lane.task.close()
                if getattr(lane.task, "close_confirmed", True) is not True:
                    raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")
            except Exception:
                # Without release proof no later unmute can admit another task.
                self._fail(CloudAsrError("ASR-CLOSE-UNCONFIRMED"))
                raise
            lane.task = None
        if lane.sender is not None:
            await asyncio.gather(lane.sender, return_exceptions=True)
            lane.sender = None
        lane.samples = 0
        lane.capture_generation_start_sample = 0
        lane.last_pcm_captured_at_ns = None
        lane.clocks.clear()

    @staticmethod
    def _source_state(lane):
        state = getattr(lane.source, "capture_state", None)
        return ((state.state_code, state.capture_generation) if state is not None
                else (lane.source.state_code, None))

    def _source_ready(self, lane) -> bool:
        return self._source_state(lane)[0] == "ready"

    def _check_lane_ready(self, lane) -> None:
        if not self._source_ready(lane):
            error = AudioSourceLost(lane.speaker)
            self._attach_capture_failure(error, lane)
            raise error
        if lane.task is not None:
            lane.task.check_ready_to_send()

    def _try_lane_recovery(self, lane, error) -> bool:
        if (not isinstance(error, CloudAsrError) or error.retryable is not True
                or not self.ready or not self._accepts(lane)
                or self._stop_requested() or self._recovery_key_getter is None
                or self._lane_recovery_used is None):
            return False
        capture_timing = queue_timing = None
        recovery = _LaneRecovery.ORDINARY
        if isinstance(error, AudioFrameGap) and error.speaker is lane.speaker:
            fault = WorkerFault.AUDIO_CONTINUITY
            capture_timing = error.capture_timing
            queue_timing = error.queue_timing
            if capture_timing and capture_timing.get("native_discontinuity"):
                recovery = (_LaneRecovery.INTERVIEWER_NATIVE_GAP if lane.speaker is TranscriptSpeaker.INTERVIEWER
                            else _LaneRecovery.CANDIDATE_NATIVE_GAP)
        elif error.code == "ASR-CONNECTION-LOST":
            fault = WorkerFault.NETWORK
        else:
            return False
        source_code, source_generation = self._source_state(lane)
        if self._stop_requested() or self._candidate_close_requested(lane):
            return True
        if source_code != "ready":
            if fault is WorkerFault.AUDIO_CONTINUITY:
                return False  # Preserve the observed local gap and its actual speaker.
            self._fail(AudioSourceLost(lane.speaker))
            return True
        # A native reopen must deliver fresh PCM before that endpoint can
        # recover again. Keep the history bits for ordinary and desktop recovery.
        spent = self._lane_recovery_reserved
        network_owner = self._network_recovery_owner
        peer_disconnect = (fault is WorkerFault.NETWORK and network_owner is not None
                           and network_owner.speaker is not lane.speaker)
        asr_disconnect = getattr(error, "asr_disconnect", None)
        age_ms = (asr_disconnect or {}).get("connection_age_ms", 0)
        pcm_age_ns = None if lane.last_pcm_captured_at_ns is None else max(0, monotonic_ns() - lane.last_pcm_captured_at_ns)
        if asr_disconnect is not None:
            asr_disconnect["ordinary_recovery_spent"] = bool(spent & _LaneRecovery.ORDINARY)
            if pcm_age_ns is not None:
                asr_disconnect["last_sent_pcm_age_ms"] = pcm_age_ns // 1_000_000
        # An acknowledged task that was still sending PCM after a stable stretch
        # has reached a distinct outage. A replacement that fails early has not.
        after_stable_connection = (fault is WorkerFault.NETWORK and age_ms >= _ASR_ESTABLISHED_CONNECTION_MS
                                   and pcm_age_ns is not None and pcm_age_ns <= _RECENT_SENT_PCM_NS)
        network_reopen = peer_disconnect or after_stable_connection
        if lane.speaker in self._lane_transitions or (spent & _LaneRecovery.ORDINARY and not network_reopen):
            return False
        early_native_repeat = False
        suspend_candidate = False
        if recovery == _LaneRecovery.ORDINARY:
            # A recovered optional microphone gap is local. The first cloud
            # disconnect can still use the shared ordinary reopen.
            network_after_candidate_gap = (fault is WorkerFault.NETWORK
                                           and spent == _LaneRecovery.CANDIDATE_NATIVE_GAP)
            if spent and not (network_after_candidate_gap or network_reopen):
                return False
        elif spent & recovery:
            # Before first PCM admission, only the original ready recorder can prove its generation.
            generation = lane.generation or source_generation
            if (not generation or capture_timing.get("capture_generation") != generation
                    or source_generation not in (None, generation)):
                return False
            fresh_samples = lane.samples - lane.capture_generation_start_sample
            fresh = (fresh_samples > 0 and lane.last_pcm_captured_at_ns is not None
                     and monotonic_ns() - lane.last_pcm_captured_at_ns <= _RECENT_SENT_PCM_NS)
            verified = (capture_timing.get("native_timestamp_verified") is True
                        and capture_timing.get("dropped_blocks") == 0)
            early_native_repeat = fresh_samples < _NATIVE_GAP_REARM_SAMPLES
            if not fresh or early_native_repeat and (lane.native_early_retry_used or not verified):
                if recovery != _LaneRecovery.CANDIDATE_NATIVE_GAP or not verified:
                    return False
                suspend_candidate = True
        recent = lane.last_network_progress
        delay = worker_reopen_delay(fault, self.settings.recovery_mode,
                                    recent_network_ok=recent is not None and
                                    monotonic() - recent <= RECENT_ASR_PROGRESS_SECONDS)
        if self._stop_requested() or self._candidate_close_requested(lane):
            return True
        if delay is None:
            return False
        if suspend_candidate:
            # Keep the interviewer's task alive when the optional input runs out of recovery attempts.
            self._revoke_candidate_pcm(lane)
            lane.native_gap_suspended = True
            self._lane_transitions[lane.speaker] = asyncio.create_task(self._suspend_candidate_recognition(lane))
            if self._on_gap is not None:
                self._on_gap(lane.speaker, "suspended", error.code, capture_timing=capture_timing)
            return True
        if spent & recovery and recovery != _LaneRecovery.ORDINARY:
            delay = max(delay, _NATIVE_GAP_REPEAT_DELAY_SECONDS)
        self._lane_recovery_reserved = spent | recovery
        if fault is WorkerFault.NETWORK:
            # Two sockets failing during one recovery can each reopen once.
            self._network_recovery_owner = None if peer_disconnect else lane
        lane.accepting = False  # Revocation precedes any old close or later callback.
        self._lane_transitions[lane.speaker] = asyncio.create_task(
            self._recover_lane(lane, delay, error.code, recovery, capture_timing=capture_timing,
                               queue_timing=queue_timing, native_early_retry_used=early_native_repeat,
                               asr_disconnect=asr_disconnect))
        return True

    async def _suspend_candidate_recognition(self, lane):
        try:
            await self._close_candidate_recognition(lane)
        except Exception:
            # The close owner already published the unconfirmed release via self.failure.
            pass
        finally:
            self._lane_transitions.pop(lane.speaker)

    async def _recover_lane(self, old, delay, code, recovery, *, capture_timing=None, queue_timing=None,
                            native_early_retry_used=False, asr_disconnect=None):
        loop = asyncio.get_running_loop()
        lane = old
        expires_at = loop.time() + _LANE_RECOVERY_CLOSE_TIMEOUT_SECONDS
        deadline = asyncio.timeout_at(expires_at)
        old_released = False
        candidate = old.speaker is TranscriptSpeaker.CANDIDATE

        def current():
            if (not self.ready or self._closed or self._stop_requested()
                    or not any(item is lane for item in self._lanes)):
                return False
            # A native result may return in the same turn as expiry, before
            # the timer callback can run. Check before making it observable.
            if loop.time() >= expires_at:
                raise TimeoutError
            return True

        def require_replacement_open():
            if self._candidate_close_requested(lane):
                # The transport rechecks this after its connector returns,
                # before sending run-task on the original replacement socket.
                raise CloudAsrError("ASR-START-NOT-CONFIRMED")

        async def settle_replacement_mute():
            if self._candidate_close_requested(lane):
                self._revoke_candidate_pcm(lane)
                if lane.task is not None:
                    await self._close_candidate_recognition(lane)

        try:
            async with deadline:
                if not current() or self._stop_requested():
                    return
                # The final STOP read admits the attempt. Publish it before
                # cancellation, IPC or any yield; a queued task spends nothing.
                self._lane_recovery_used.value |= recovery
                if not candidate:
                    old.cancel.cancel()
                if self._on_gap is not None and not self._candidate_close_requested(old):
                    details = {} if capture_timing is None else {"capture_timing": capture_timing}
                    if queue_timing is not None:
                        details["queue_timing"] = queue_timing
                    if asr_disconnect is not None:
                        details["asr_disconnect"] = asr_disconnect
                    self._on_gap(old.speaker, "reconnecting", code, **details)
                if not current():
                    return
                if candidate:
                    self._revoke_candidate_pcm(old)
                    await self._close_candidate_recognition(old)
                    if not current():
                        return
                    if self._candidate_close_requested(old):
                        # Only recognition was retired. The original endpoint
                        # can stay muted, but its old recognition identity
                        # cannot confirm audio activity after the next unmute.
                        old.capture_id = uuid4().hex
                        old.accepting = True
                        return
                await self._close_lane(old)
                if not current():
                    return
                if not candidate and getattr(old.task, "close_confirmed", False) is not True:
                    raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")
                old_released = True

                # Only a confirmed release starts the original backoff and
                # full reopen allowance. Neither borrows time from retirement.
                expires_at = loop.time() + delay + _LANE_OPEN_TIMEOUT_SECONDS
                deadline.reschedule(expires_at)
                await asyncio.sleep(delay)
                if not current():
                    return
                endpoint = self._devices[0 if old.speaker is TranscriptSpeaker.INTERVIEWER else 1]
                # The healthy lane may pause or resume while this owner waits.
                slot = next(index for index, item in enumerate(self._lanes) if item is lane)
                lane = self._new_lane(old.speaker)
                # One closely spaced gap can recur before an otherwise healthy
                # recording sends two seconds. Carry that spent retry to the
                # replacement until it demonstrates a full new interval.
                lane.native_early_retry_used = native_early_retry_used
                self._lanes[slot] = lane  # STOP now owns this candidate before its first await.
                if not current():
                    return
                devices = await list_capture_devices(lane.source, wait_current=current)
                if not current():
                    return
                _require_original_endpoint(lane.speaker, endpoint, devices)
                if not self._candidate_close_requested(lane):
                    key = self._recovery_key_getter()
                    if not current():
                        return
                    if not self._candidate_close_requested(lane):
                        self._create_task(lane, key, require_open=require_replacement_open if candidate else None)
                        del key
                        try:
                            await self._open_lane(lane)
                        except Exception:
                            if not self._candidate_close_requested(lane):
                                raise
                if not current():
                    return
                await settle_replacement_mute()
                await self._start_capture(lane, endpoint, original=True, current=current)
                if not current():
                    return
                await settle_replacement_mute()
                if not current():
                    return
                self._check_lane_ready(lane)
                if self._on_gap is not None and not self._candidate_close_requested(lane):
                    self._on_gap(lane.speaker, "resumed", code)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if not self._closed and not self._stop_requested():
                # An unconfirmed original close cannot qualify for recheck.
                if not isinstance(error, CloudAsrError):
                    failure = CloudAsrError("ASR-LANE-RECOVERY-FAILED")
                    if capture_failure := getattr(error, "capture_failure", None):
                        failure.capture_failure = capture_failure
                        failure.capture_speaker = lane.speaker.value
                    error = failure
                elif error.retryable and not old_released:
                    error = CloudAsrError(error.code)
                error.capture_speaker = lane.speaker.value
                self._fail(error)
        finally:
            if self._network_recovery_owner is old:
                self._network_recovery_owner = None
            self._lane_transitions.pop(old.speaker)

    def _accepts(self, lane):
        return self._accepting and lane.accepting and not self._closed and not self._stop_requested()

    def _candidate_close_requested(self, lane):
        return (lane.speaker is TranscriptSpeaker.CANDIDATE
                and (self._candidate_close_pending or self._candidate_mute_requested is not None
                     and self._candidate_mute_requested()))

    def _accepts_pcm(self, lane):
        return (self._accepts(lane) and lane.asr_admitted_after_qpc_ns is not None
                and not lane.overflowed and not self._candidate_close_requested(lane))

    def _sink(self, lane):
        def sink(frame):
            packet = frame.capture_qpc_bounds_ns
            untimed_gap = packet is None and frame.capture_discontinuity
            capture = self._source_state(lane) if untimed_gap else None
            with lane.frame_lock:
                if not self._accepts_pcm(lane) or frame.capture_generation < lane.generation:
                    return
                if lane.waiting_for_candidate_permission:
                    # A packet arriving just after the ACK may have started
                    # while permission was still closed. Fence the first
                    # observed release in the native clock domain as well.
                    lane.asr_admitted_after_qpc_ns = perf_counter_ns()
                    lane.waiting_for_candidate_permission = False
                boundary = lane.asr_admitted_after_qpc_ns
                identity = frame.capture_generation, frame.sequence
                admitted = lane.qpc_window_admitted_frame
                if boundary:
                    if packet is None:
                        if (capture is None or admitted is None or identity[0] != admitted[0]
                                or identity <= admitted or capture[0] != "ready"
                                or capture[1] not in (None, identity[0])):
                            return
                        # Preserve the gap's FIFO position without accepting
                        # any samples whose capture time is unverified.
                        frame = replace(frame, samples=None)
                    elif not boundary <= packet[0] < packet[1]:
                        return
                wake = not lane.queue
                if len(lane.queue) == _FRAME_CAPACITY:
                    lane.overflowed = True
                    wake = True  # Report the exact loss even if a send is blocked.
                else:
                    lane.queue.append(frame)
                    if (boundary and packet is not None and not frame.capture_discontinuity
                            and not frame.gap_before_frames and (admitted is None or identity > admitted)):
                        count = np.size(frame.samples)
                        if frame.sample_rate > 0 and frame.channels > 0 and count > 0 and count % frame.channels == 0:
                            lane.qpc_window_admitted_frame = identity
                # Keep PCM in the bounded lane, never in pending loop handles.
                if wake and not lane.wake_pending:
                    lane.wake_pending = True
                    self._loop.call_soon_threadsafe(self._wake_sender, lane)
        return sink

    def _wake_sender(self, lane):
        with lane.frame_lock:
            lane.wake_pending = False
            if not self._accepts(lane):
                return
            lost = lane.overflowed
            if not lost and lane.queue:
                lane.frame_ready.set()
            if lost:
                now = monotonic_ns()
                timing = {"queued_frames": len(lane.queue)}
                if lane.queue:
                    earliest = lane.queue[0].captured_at_monotonic_ns
                    latest = lane.queue[-1].captured_at_monotonic_ns
                    timing["queued_span_ms"] = max(0, latest - earliest) // 1_000_000
                    timing["oldest_wait_ms"] = max(0, now - earliest) // 1_000_000
                if lane.sending_since_ns is not None:
                    timing["send_wait_ms"] = (now - lane.sending_since_ns) // 1_000_000
        if lost:
            self._lane_failed(lane, AudioFrameGap(lane.speaker, queue_timing=timing))

    @staticmethod
    def _time(lane, sample, *, ending=False) -> tuple[int, int]:
        for start, end, start_ns, end_ns, generation in reversed(lane.clocks):
            inside = start < sample <= end if ending else start <= sample < end
            if inside:
                return start_ns + round((sample - start) * (end_ns - start_ns) / (end - start)), generation
        if lane.clocks and sample == lane.clocks[-1][1]:
            return lane.clocks[-1][3], lane.clocks[-1][4]
        if lane.clocks and sample == 0 == lane.clocks[0][0]:
            return lane.clocks[0][2], lane.clocks[0][4]
        raise CloudAsrError("ASR-AUDIO-CLOCK", retryable=True)

    def _admit_pcm_clock(self, lane, clock):
        if not self._accepts_pcm(lane):
            return False
        for active in self._lanes:
            # An intentionally retired lane is already revoked. During startup,
            # only lanes that completed their original open can have a sender.
            if (active is not lane and active.sender is not None and self._accepts(active)
                    and not self._source_ready(active)):
                raise AudioSourceLost(active.speaker)
        state_code, current_generation = self._source_state(lane)
        if state_code != "ready":
            raise AudioSourceLost(lane.speaker)
        generation = clock[4]
        if current_generation is not None and current_generation != generation:
            return False
        if not self._accepts_pcm(lane):
            return False  # Desktop intent can change while a native state lock is held.
        # The receiver can see a result while the websocket write drains.
        # Move the clock and generation at the original send admission.
        previous_generation = lane.generation
        if generation != previous_generation:
            lane.generation = generation
            lane.capture_generation_start_sample = clock[0]
            lane.last_pcm_captured_at_ns = None
            lane.last_sound_sent = None
        elif lane.clocks:
            first, last, start_ns, end_ns, _ = clock
            previous_end_ns = lane.clocks[-1][3]
            if start_ns < previous_end_ns:
                # Buffered reads can return faster than their PCM duration.
                # Keep the admitted samples in order without closing a real gap.
                clock = (first, last, previous_end_ns, previous_end_ns + (end_ns - start_ns), generation)
        lane.clocks.append(clock)
        lane.samples = clock[1]
        for utterance, onset in lane.onsets.items():
            if onset.generation == previous_generation and lane.candidate_onset_is_retired(onset):
                # A new capture cannot confirm this frontier. Settle its wait
                # and preview, but keep its old clock binding until the final.
                self.on_empty(lane.speaker, utterance)
            elif onset.pending_sample == clock[0] and onset.generation == generation:
                # The start belongs to this chunk even if its clock is later evicted.
                lane.onsets[utterance] = _Onset(clock[2], generation)
                if lane.speaker is TranscriptSpeaker.CANDIDATE and self._on_candidate_onset_confirmed is not None:
                    self._on_candidate_onset_confirmed(utterance, clock[2])
        return self._accepts_pcm(lane)

    async def _sentence(self, lane, sentence):
        task = lane.task
        if task is None or not self._accepts_pcm(lane) or sentence.task_id != task.task_id:
            return
        # An empty interim without a begin marker carries no speech onset.
        if not sentence.text and not sentence.is_onset and not sentence.is_final:
            return
        # The transport awaits one callback at a time. Hold publication at its
        # bounded receive queue until both required local capture owners open.
        await self._startup_finished.wait()
        if not self._accepts_pcm(lane) or lane.task is not task:
            return
        lane.last_network_progress = monotonic()
        try:
            utterance = sentence.task_id + ":" + str(sentence.sentence_id)
            if sentence.is_final and not sentence.text:
                onset = lane.onsets.pop(utterance, None)
                if not lane.candidate_onset_is_retired(onset):
                    self.on_empty(lane.speaker, utterance)
                return
            begin_sample = round(sentence.begin_ms * 16)
            if begin_sample > lane.samples:
                raise CloudAsrError("ASR-AUDIO-CLOCK", retryable=True)
            onset = lane.onsets.get(utterance)
            position = onset
            if position is None:
                start, generation = self._time(lane, begin_sample)
                # The current frontier can announce open speech, but its
                # preceding end time cannot prove the next chunk's start.
                pending_sample = begin_sample if begin_sample == lane.samples else None
                position = _Onset(start, generation, pending_sample)
            start, generation = position.start_ns, position.generation
            if sentence.is_final:
                end, end_generation = self._time(lane, round((sentence.end_ms or sentence.begin_ms) * 16),
                                                 ending=True)
                if generation != end_generation:
                    raise CloudAsrError("ASR-AUDIO-GAP", retryable=True)
            if not self._accepts_pcm(lane):
                return
            if generation != lane.generation:
                if sentence.is_final and onset is not None:
                    del lane.onsets[utterance]
                    if not lane.candidate_onset_is_retired(onset):
                        self.on_empty(lane.speaker, utterance)
                return
            if sentence.is_final and (position.pending_sample is not None or end < start):
                raise CloudAsrError("ASR-AUDIO-CLOCK", retryable=True)
            if onset is None:
                if len(lane.onsets) >= 64:
                    raise CloudAsrError("ASR-AUDIO-UTTERANCE-LIMIT", retryable=True)
                lane.onsets[utterance] = position
                self.on_onset(lane.speaker, utterance, start)
            if not self._accepts_pcm(lane):
                return
            if sentence.is_final:
                lane.onsets.pop(utterance, None)
                self.on_final(ConfirmedTranscript(self.scope, lane.speaker, lane.capture_id,
                    generation, utterance, 0, sentence.text, start, end,
                    sentence.received_ns))
            elif sentence.text:
                self.on_partial(lane.speaker, utterance, sentence.text, start)
        except Exception as error:
            self._fail(error)
            raise

    async def _send(self, lane):
        check_ready = getattr(lane.task, "check_ready_to_send", None)
        try:
            while self._accepts(lane):
                if not self._source_ready(lane):
                    # A lost endpoint requires a new device selection/start,
                    # rather than spending the network-reconnect budget on it.
                    raise AudioSourceLost(lane.speaker)
                try:
                    await asyncio.wait_for(lane.frame_ready.wait(), 0.02)
                    with lane.frame_lock:
                        if not self._accepts_pcm(lane):
                            return
                        frame = lane.queue.popleft()
                        if not lane.queue:
                            # The producer shares this lock and schedules a
                            # new wake if its next frame arrives to an empty lane.
                            lane.frame_ready.clear()
                    if frame.capture_generation < lane.generation:
                        continue  # A delayed old frame cannot turn the lane's generation backwards.
                    if frame.gap_before_frames or frame.capture_discontinuity:
                        if frame.samples is None:
                            state, generation = self._source_state(lane)
                            if state != "ready" or generation not in (None, frame.capture_generation):
                                continue  # This metadata-only gap belongs to the prior native open.
                        raise AudioFrameGap(lane.speaker, capture_timing=_capture_gap_timing(frame))
                    if ((native_gap := frame.native_capture_gap) is not None and native_gap.padded_frames
                            and self._on_gap is not None):
                        self._on_gap(lane.speaker, "padded", "ASR-AUDIO-GAP", capture_timing=_capture_gap_timing(frame))
                    try:
                        processed = self._preprocessor.process(frame)
                    except NonFiniteAudioError:
                        raise CloudAsrError("ASR-PCM-NONFINITE") from None
                    values = processed.samples
                    if not np.isfinite(values).all():
                        raise CloudAsrError("ASR-PCM-NONFINITE")
                    pcm = (values * 32767).astype("<i2").tobytes()
                    end_ns = processed.captured_at_monotonic_ns
                except TimeoutError:
                    # Both capture sources already supply endpoint silence.
                    # A delayed callback must not get a second PCM interval
                    # here and then send its original samples when it arrives.
                    if check_ready is not None and self._accepts(lane):
                        check_ready()  # Observe receiver EOF even without a queued frame.
                    continue
                start_ns = max(0, end_ns - len(pcm) * 1_000_000_000 // 32000)
                for offset in range(0, len(pcm), 16384):
                    # The peer lane can fail while this lane awaits a send.
                    if not self._accepts_pcm(lane):
                        return
                    chunk = pcm[offset:offset + 16384]
                    samples = len(chunk) // 2
                    clock = (lane.samples, lane.samples + samples,
                        start_ns + offset * 1_000_000_000 // 32000,
                        start_ns + (offset + len(chunk)) * 1_000_000_000 // 32000,
                        processed.capture_generation)
                    lane.sending_since_ns = monotonic_ns()
                    try:
                        await lane.task.send_pcm(
                            chunk, on_admitted=lambda clock=clock: self._admit_pcm_clock(lane, clock),
                        )
                    finally:
                        lane.sending_since_ns = None
                    if not self._accepts_pcm(lane):
                        return
                    if lane.samples == clock[0]:
                        break  # The original capture changed before this chunk was admitted.
                    lane.last_pcm_captured_at_ns = end_ns
                    sent = values[offset // 2:offset // 2 + samples]
                    if sent.max() >= _SOUND_PEAK or sent.min() <= -_SOUND_PEAK:
                        lane.last_sound_sent = monotonic()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # A pending send can fail after pause or STOP revoked this lane.
            # Only the original close owner can report a cleanup failure.
            if lane.asr_admitted_after_qpc_ns is not None and not self._candidate_close_requested(lane):
                self._lane_failed(lane, error)

    async def close(self):
        if self._closing is None:
            if self.ready and self._stop_requested():
                # Native owners only admit faults while the exact capture is
                # active. STOP may reach us before the sender reports one.
                for lane in self._lanes:
                    if lane.accepting and getattr(lane.source, "capture_failure", None):
                        endpoint = self._devices[0 if lane.speaker is TranscriptSpeaker.INTERVIEWER else 1]
                        remember_audio_device_loss(self._startup_failure_slot, lane.speaker.value, "ASR-AUDIO-SOURCE",
                                                   endpoint_slot=self._lost_audio_endpoint, endpoint=endpoint)
                        break
            self._closed = True
            self.ready = self._accepting = False
            self._startup_finished.set()
            for lane in self._lanes:
                lane.cancel.cancel()
            self._closing = asyncio.create_task(self._close_owned())
        await asyncio.shield(self._closing)

    async def _close_owned(self):
        self._key = ""
        pending = [*self._startup, *self._lane_transitions.values()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        results = await asyncio.gather(*(self._close_lane(lane) for lane in self._lanes),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _close_lane(self, lane):
        if lane.closing is None:
            lane.accepting = False
            lane.cancel.cancel()
            lane.closing = asyncio.create_task(self._close_lane_owned(lane))
        await asyncio.shield(lane.closing)

    async def _close_lane_owned(self, lane):
        if lane.sender is not None:
            lane.sender.cancel()
        operations = [lane.source.close()]
        if lane.recognition_closing is not None:
            operations.append(asyncio.shield(lane.recognition_closing))
        elif lane.task is not None:
            operations.append(lane.task.close())
        results = await asyncio.gather(*operations, return_exceptions=True)
        if lane.sender is not None:
            await asyncio.gather(lane.sender, return_exceptions=True)
        with lane.frame_lock:
            lane.queue.clear()
            lane.frame_ready.clear()
        lane.clocks.clear()
        lane.onsets.clear()
        for result in results:
            if isinstance(result, BaseException):
                raise result
        receipt = results[0]
        if isinstance(receipt, CaptureStopReceipt) and not receipt.owner_close_confirmed:
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")
        if lane.task is not None and getattr(lane.task, "close_confirmed", True) is not True:
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")
