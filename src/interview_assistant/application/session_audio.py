"""Two capture/ASR lanes inside the isolated session worker.

Short ASR outages retain a bounded FIFO from the still-open native recorder so
the replacement recognition task can replay verified frames. The outer process
owner still enforces the two-second STOP and owns process-level recovery.
"""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from math import ceil, isfinite
from threading import Lock
from time import monotonic, monotonic_ns, perf_counter_ns
from uuid import uuid4

import numpy as np

from ..asr.cloud_protocol import (
    CloudAsrConfig,
    CloudAsrError,
    current_pack_hints,
    project_language_hints,
)
from ..asr.cloud_transport import CloudAsrTask
from ..audio.buffer_limits import MAX_BUFFER_SECONDS
from ..audio.device_selection import resolve_audio_device_selection
from ..audio.endpoint_microphone import (
    MicrophoneEndpointUnavailable,
    SoundCardEndpointMicrophoneSource,
)
from ..audio.fallbacks import LoopbackEndpointUnavailable, SoundCardLoopbackSource
from ..audio.preprocess import AudioPreprocessor, NonFiniteAudioError
from ..audio.soundcard_helper import CaptureStopReceipt
from ..audio.types import AudioDevice, AudioFrame
from ..audio.recovery import ASR_RATE, AudioWindow, NS, SentAudio
from ..domain import CancellationToken
from ..session.speaker_transcripts import ConfirmedTranscript, TranscriptSpeaker
from .process_lifecycle import remember_audio_device_loss, remember_worker_failure

# Resume can spend up to 10s enumerating twice, 25s starting recognition,
# and 5s opening the original recorder. Leave room for local handoffs.
_LANE_OPEN_TIMEOUT_SECONDS = 45.0
_RECENT_SOUND_SECONDS = 1.5
_SOUND_PEAK = 0.01
_LIVE_NS = NS
# Keep automatic questions waiting briefly if live input is still behind.
_MAX_CATCHUP_SECONDS = 2.0
# Both live recorders emit idle callbacks even without a hardware packet.
# A stalled native read is distinct from silence or a slow cloud write.
_CALLBACK_TIMEOUT_NS = 5 * NS
_OPENING_NS = 30 * NS
_RETRY_MIN_SECONDS = 0.15
_RETRY_MAX_SECONDS = 30.0


def _capture_released(receipt):
    if not isinstance(receipt, CaptureStopReceipt):
        return True  # In-process adapters may raise on failure and return None on success.
    return (receipt.owner_close_confirmed and receipt.process_exit_confirmed
            and receipt.reader_exit_confirmed is not False and receipt.parent_handles_closed is not False
            and not receipt.unconfirmed_parent_handles and receipt.outcome != "failed")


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
    begin_sample: int = 0


@dataclass
class _Lane:
    speaker: TranscriptSpeaker
    source: object
    task: object = None
    queue: AudioWindow = field(default_factory=AudioWindow)
    unconfirmed: AudioWindow = field(default_factory=AudioWindow)
    live_limit_ns: int = _LIVE_NS
    replay_remaining: int = 0
    replay_pauses: deque[int] = field(default_factory=deque)
    catchup_timer: asyncio.TimerHandle | None = None
    source_closing: asyncio.Task | None = None
    first_pcm_origin_ns: int | None = None
    first_pcm_ms: int | None = None
    frame_lock: Lock = field(default_factory=Lock)
    frame_ready: asyncio.Event = field(default_factory=asyncio.Event)
    wake_pending: bool = False
    overflowed: bool = False
    clocks: deque[tuple[int, int, int, int, int]] = field(default_factory=lambda: deque(maxlen=16_384))
    onsets: dict[str, _Onset] = field(default_factory=dict)
    samples: int = 0
    last_pcm_captured_at_ns: int | None = None
    native_gap_suspended: bool = False
    capture_id: str = field(default_factory=lambda: uuid4().hex)
    generation: int = 0
    accepting: bool = False
    cancel: CancellationToken = field(default_factory=CancellationToken)
    closing: asyncio.Task | None = None
    # A lane can finish capture release while recognition cleanup still fails.
    # Keep that proof so a SessionAudio retry never closes the native source twice.
    capture_close_confirmed: bool = False
    close_confirmed: bool = False
    recognition_closing: asyncio.Task | None = None
    sender: asyncio.Task | None = None
    last_sound_sent: float | None = None
    # During a short ASR outage the physical source remains open and appends
    # verified frames here. Recognition admission is revoked separately so an
    # old task cannot send while the replacement task is being opened.
    recovery_buffering: bool = False
    recovery_limit_ns: int = 10 * NS
    recovery_dropped_blocks: int = 0
    recovery_partial_heads: set[int] = field(default_factory=set)
    recovery_count_known: bool = True
    recovery_dropped_ns: int = 0
    recovery_device_gap: bool = False
    recovery_trim_reasons: tuple[str, ...] = ()
    recovered_at: float = 0.0
    recovery_started_ns: int = 0
    consecutive_failures: int = 0
    # None revokes PCM. Zero is an original newly opened native endpoint.
    asr_admitted_after_qpc_ns: int | None = 0
    waiting_for_candidate_permission: bool = False
    # Last valid window admission as (capture generation, producer sequence).
    qpc_window_admitted_frame: tuple[int, int] | None = None
    last_sequence: tuple[int, int] | None = None
    sending_since_ns: int | None = None
    last_callback_ns: int | None = None
    zero_start_sample: int | None = None
    # Observed capture intervals, with the actual duration of zero PCM.
    # Persist through a socket replacement, never through a permission reset.
    quiet_spans: deque[tuple[int, int, int, bool]] = field(default_factory=lambda: deque(maxlen=16_384))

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
        if native_gap.after_synthetic_idle:
            timing["after_synthetic_idle"] = True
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
    CAPTURE_BUFFERING = "capture_buffering"
    FIRST_PCM = "first_pcm"
    WAITING_PCM = "waiting_pcm"
    VERIFYING_NETWORK = "verifying_network"
    RECOGNITION_STARTED = "recognition_started"
    CAPTURE_OPENED = "capture_opened"


@dataclass(frozen=True, slots=True)
class PreparedCaptureDevices:
    """Immutable inventory only. Neither a recorder nor an ASR credential."""

    project_id: str
    loopback_id: str | None
    microphone_id: str | None
    candidate_enabled: bool
    loopbacks: tuple[AudioDevice, ...]
    microphones: tuple[AudioDevice, ...]
    timings: tuple[tuple[str, int], ...]

    def matches(self, settings) -> bool:
        return (self.project_id == settings.active_project_id
                and self.loopback_id == settings.loopback_device_id
                and self.microphone_id == settings.microphone_device_id
                and self.candidate_enabled == (settings.effective_candidate_context_mode != "off"))


@dataclass
class _OpeningRoute:
    """One recorder resolves its own current inventory before admitting PCM."""

    speaker: TranscriptSpeaker
    saved: str | None
    original: bool
    recovering: bool = False
    devices: tuple[AudioDevice, ...] | None = None
    selected: str = ""
    temporary_output: str = ""

    def select(self, devices) -> str:
        devices = tuple(devices)
        loopback = self.speaker is TranscriptSpeaker.INTERVIEWER
        selection = resolve_audio_device_selection(
            microphone_devices=() if loopback else devices, loopback_devices=devices if loopback else (),
            saved_microphone_device_id=None if loopback else self.saved,
            saved_loopback_device_id=self.saved if loopback else None)
        self.devices = devices
        selected = selection.loopback_device_id if loopback else selection.microphone_device_id
        if self.original and selected != self.saved:
            raise OriginalEndpointUnavailable(self.speaker)
        if not selected:
            return ""
        if self.saved and selected != self.saved:
            if loopback and self.saved.startswith("soundcard-loopback:"):
                if self.recovering:
                    selected, self.temporary_output = SessionAudio._default_output(devices, self.saved)
                else:
                    self.temporary_output = next(item.name for item in devices if item.device_id == selected)
            elif self.recovering and not loopback:
                # Reopening a running scene must not transfer an active microphone.
                return ""
        self.selected = selected
        return selected


async def prepare_capture_devices(settings, *, stop_requested=lambda: False,
                                  source_factory=None) -> PreparedCaptureDevices:
    """List enabled endpoints serially on the shared native probe, without opening audio."""
    project = settings.active_project_id
    output, microphone = settings.loopback_device_id, settings.microphone_device_id
    candidate_enabled = settings.effective_candidate_context_mode != "off"
    snapshots, timings = {}, []
    for speaker in TranscriptSpeaker:
        if speaker is TranscriptSpeaker.CANDIDATE and not candidate_enabled:
            continue
        if stop_requested():
            raise asyncio.CancelledError
        source = (source_factory or create_capture_source)(speaker)
        try:
            before = monotonic_ns()
            snapshots[speaker] = tuple(await list_capture_devices(source))
            timings.append((f"{speaker.value.lower()}_enumerate", (monotonic_ns() - before) // 1_000_000))
        finally:
            receipt = await source.close()
            if not _capture_released(receipt):
                raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")
    if stop_requested():
        raise asyncio.CancelledError
    loopbacks = snapshots[TranscriptSpeaker.INTERVIEWER]
    microphones = snapshots.get(TranscriptSpeaker.CANDIDATE, ())
    resolve_audio_device_selection(microphone_devices=microphones, loopback_devices=loopbacks,
                                   saved_microphone_device_id=microphone, saved_loopback_device_id=output)
    return PreparedCaptureDevices(project, output, microphone, candidate_enabled, loopbacks, microphones, tuple(timings))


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
        if not _capture_released(receipt):
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")


class SessionAudio:
    def __init__(self, settings, pack, asr_key, *, on_onset, on_final,
                 on_empty, on_partial, scope, source_factory=None, task_factory=None, usage=None,
                 required_endpoint: tuple[TranscriptSpeaker, str] | None = None,
                 preferred_endpoint: tuple[TranscriptSpeaker, str] | None = None,
                 recovery_key_getter=None, lane_recovery_used=None, on_gap=None, stop_requested=lambda: False,
                 on_startup_progress=lambda _stage: None, require_network_stability=False,
                 paused_interviewer_endpoint: str | None = None, startup_failure_slot=None,
                 lost_audio_endpoint=None, on_candidate_onset_confirmed=None, candidate_muted=False,
                 candidate_mute_requested: Callable[[], bool] | None = None, prepare_before_capture=None,
                 prepared_devices: PreparedCaptureDevices | None = None, clicked_at: float = 0.0,
                 read_recovery_seconds=None, on_replay_drained=None,
                 recovering_scene: bool = False, scene_microphone_id: str | None = None):
        self.settings, self.pack, self.scope = settings, pack, scope
        self._read_recovery_seconds = read_recovery_seconds
        self._on_replay_drained = on_replay_drained
        self._key = asr_key
        self.on_onset, self.on_final = on_onset, on_final
        self._on_candidate_onset_confirmed = on_candidate_onset_confirmed
        self.on_empty, self.on_partial = on_empty, on_partial
        self._source_factory = source_factory or create_capture_source
        self._task_factory = task_factory
        self._usage = usage
        self._required_endpoint = required_endpoint
        self._preferred_endpoint = preferred_endpoint
        self._recovering_scene = recovering_scene
        self._scene_microphone_id = scene_microphone_id
        self._recovery_key_getter = recovery_key_getter
        self._lane_recovery_used = lane_recovery_used
        self.temporary_loopback_name = ""
        self._candidate_endpoint = ""
        self.candidate_unavailable = False
        self._on_gap = on_gap
        self._gap_callback_error = ""
        self._stop_requested = stop_requested
        self._on_startup_progress = on_startup_progress
        self._prepare_before_capture = prepare_before_capture
        self._prepared_devices = prepared_devices
        self._clicked_at = clicked_at
        self.startup_ms: dict[str, int] = {}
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
        self._opening_routes: dict[TranscriptSpeaker, _OpeningRoute] = {}

    @property
    def devices(self):
        """Actual-open endpoint IDs: loopback, then microphone if enabled."""
        return self._devices

    @property
    def interviewer_paused(self) -> bool:
        return self._interviewer_paused

    def loopback_route(self):
        if not self._devices or not self._devices[0] or not self.temporary_loopback_name:
            return {}
        return {"loopback_endpoint": self._devices[0],
                "temporary_loopback_name": self.temporary_loopback_name}

    @property
    def device_options(self):
        """Display metadata from the same enumeration used for this start."""
        # Open can fail after enumeration. Keep the validated live choices
        # available to the settings UI in that case as well.
        return {
            name: tuple((item.device_id, item.name) for item in route.devices)
            for name, speaker in (("loopbacks", TranscriptSpeaker.INTERVIEWER),
                                  ("microphones", TranscriptSpeaker.CANDIDATE))
            # Disabled or failed probes say nothing about which devices still exist.
            if (route := self._opening_routes.get(speaker)) and route.devices is not None}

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
            elif lane.last_pcm_captured_at_ns is None:
                state = "waiting_pcm"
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
        if (self._closed or self._stop_requested() or lane.recovery_buffering or lane.asr_admitted_after_qpc_ns is None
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
                and not lane.recovery_buffering
                and not self._try_lane_recovery(lane, error)):
            if (lane.speaker is TranscriptSpeaker.CANDIDATE and self.ready and self._on_gap is not None
                    and lane.speaker not in self._lane_transitions and isinstance(error, CloudAsrError)
                    and error.code != "ASR-CLOSE-UNCONFIRMED"):
                # A failed optional input never authorizes another microphone.
                # Keep the interviewer live and wait for explicit retry.
                self._revoke_candidate_pcm(lane)
                lane.native_gap_suspended = True
                self._lane_transitions[lane.speaker] = asyncio.create_task(self._suspend_candidate_recognition(lane))
                details = {key: value for key in ("capture_timing", "queue_timing", "asr_disconnect")
                           if (value := getattr(error, key, None)) is not None}
                self._notify_gap(lane.speaker, "suspended", self._suspension_code(error), **details)
                return
            if isinstance(error, CloudAsrError):
                error.capture_speaker = lane.speaker.value
            self._fail(error)

    @staticmethod
    def _suspension_code(error):
        if isinstance(error, (AudioSourceLost, OriginalEndpointUnavailable)):
            return "ASR-AUDIO-SOURCE"
        if isinstance(error, AudioFrameGap):
            return error.code
        return "ASR-CONNECTION-LOST" if error.code == "ASR-CONNECTION-LOST" else "ASR-LANE-RECOVERY-FAILED"

    def _notify_gap(self, *args, **kwargs):
        """Deliver an observational gap event without taking recovery ownership.

        UI/diagnostic observers are outside the audio recovery owner.  A broken
        observer must be recorded and ignored so it cannot leave a lane frozen
        in ``recovery_buffering`` before its replacement task is installed.
        """
        callback = self._on_gap
        if callback is None:
            return
        try:
            callback(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - observer is non-authoritative
            self._gap_callback_error = type(error).__name__

    def _recovery_ns(self):
        seconds = (self._read_recovery_seconds() if self._read_recovery_seconds is not None
                   else getattr(self.settings, "audio_recovery_buffer_seconds", 10.0))
        if type(seconds) not in (int, float) or not isfinite(seconds):
            seconds = 10.0
        # Recovery capacity is a safety bound.  Round half-up toward the next
        # whole second so a bypassed fractional setting never allocates less
        # than requested (Python's round would map 2.5 to 2).
        return ceil(min(MAX_BUFFER_SECONDS, max(1.0, seconds))) * NS

    def _new_lane(self, speaker):
        return _Lane(speaker, self._source_factory(speaker), cancel=_CaptureCancellation(self._stop_requested),
                     recovery_limit_ns=self._recovery_ns())

    async def _timed_startup(self, lane, step, operation, *args, **kwargs):
        before = monotonic_ns()
        result = await operation(*args, **kwargs)
        if not lane.native_gap_suspended:
            self.startup_ms[f"{lane.speaker.value.lower()}_{step}"] = max(0, monotonic_ns() - before) // 1_000_000
        return result

    async def start(self):
        if self._closed or self.failure is not None:
            raise RuntimeError("session_audio_already_started")
        self._loop = asyncio.get_running_loop()
        self.failure = self._loop.create_future()
        started_ns = monotonic_ns()
        origin = self._clicked_at
        origin_ns = (int(origin * 1_000_000_000) if type(origin) in (float, int)
                     and 0 < origin <= started_ns / 1_000_000_000 else started_ns)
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
            inventory = self._prepared_devices
            # Recovery must prove the original device and the replacement
            # network's stability before it is allowed to open either source.
            recovering = (self._recovering_scene or self._interviewer_paused or self._required_endpoint is not None
                          or self._require_network_stability)
            warm = (inventory is not None and inventory.matches(self.settings)
                    and inventory.project_id == self.scope.project_id and not recovering
                    and self._prepare_before_capture is None)
            speaker, endpoint = self._required_endpoint or (None, None)
            routes = self._opening_routes
            if warm:
                self.startup_ms.update(inventory.timings)
            for lane in self._lanes:
                if self._closed or self._stop_requested():
                    raise asyncio.CancelledError
                loopback = lane.speaker is TranscriptSpeaker.INTERVIEWER
                saved = self.settings.loopback_device_id if loopback else self.settings.microphone_device_id
                if not recovering and self._preferred_endpoint and self._preferred_endpoint[0] is lane.speaker:
                    saved = self._preferred_endpoint[1]
                original = lane.speaker is speaker
                if self._recovering_scene and not loopback:
                    # Automatic replacement inherits only the microphone
                    # actually opened in this scene, never a settings default.
                    saved = self._scene_microphone_id
                    original = False  # An absent optional input suspends only this lane.
                route = routes[lane.speaker] = _OpeningRoute(
                    lane.speaker, endpoint if original else saved, original, recovering=recovering)
                if self._recovering_scene and not loopback and not saved:
                    self._suspend_missing_microphone(lane)
                    continue
                # Native recorders already resolve the live endpoints in their
                # owning thread. Use that single lookup for warm selection.
                if warm and isinstance(lane.source, (SoundCardLoopbackSource, SoundCardEndpointMicrophoneSource)):
                    continue
                enumeration = asyncio.create_task(self._timed_startup(
                    lane, "enumerate", list_capture_devices, lane.source))
                self._startup = [enumeration]
                if not route.select(await enumeration):
                    if not loopback:
                        self._suspend_missing_microphone(lane)
                    else:
                        raise CloudAsrError("ASR-AUDIO-DEVICE-MISSING")
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError
            active = [lane for lane in self._lanes if not lane.native_gap_suspended]
            if not warm:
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
            for lane in active:
                if lane.speaker is TranscriptSpeaker.CANDIDATE and (
                        self._candidate_muted_at_start or (warm and self._candidate_close_requested(lane))):
                    lane.asr_admitted_after_qpc_ns = None
                else:
                    lane.first_pcm_origin_ns = origin_ns
                    if not (warm and lane.speaker is TranscriptSpeaker.CANDIDATE):
                        self._create_task(lane, self._key)
            recognizing = [lane for lane in self._lanes if lane.task is not None]
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError
            self._startup = []
            if warm:
                self._accepting = True
                captures = []
                for lane in active:
                    lane.live_limit_ns = _OPENING_NS
                    route = routes[lane.speaker]
                    captures.append(asyncio.create_task(self._timed_startup(
                        lane, "capture", self._start_capture, lane, route.selected,
                        buffer_only=True, select_current=route.select if not route.selected else None)))
                self._startup.extend(captures)
                for lane, capture in zip(active, captures, strict=True):
                    if lane.speaker is TranscriptSpeaker.CANDIDATE and lane.asr_admitted_after_qpc_ns is not None:
                        self._startup.append(asyncio.create_task(self._open_confirmed_microphone(
                            lane, capture, self._key)))
            self._key = ""
            self._startup.extend(asyncio.create_task(self._timed_startup(lane, "asr", self._open_lane, lane))
                                 for lane in recognizing)
            if self._prepare_before_capture is not None:
                # Native model loading can stall Python callbacks. Overlap it
                # with ASR handshakes, never with the first captured frames.
                # STOP and failed handshakes retire this same startup group.
                self._startup.append(asyncio.create_task(self._prepare_before_capture()))
            if warm:
                await self._wait_for_buffered_start(active, origin_ns)
                active = [lane for lane in active if not lane.native_gap_suspended]
            else:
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
            if not warm:
                self._on_startup_progress(AudioStartupStage.RECOGNITION_STARTED)
                self._accepting = True
                self._startup = [asyncio.create_task(self._timed_startup(
                    lane, "capture", self._start_capture, lane, routes[lane.speaker].selected,
                    original=lane.speaker is speaker))
                                 for lane in active]
                await asyncio.gather(*self._startup)
                active = [lane for lane in active if not lane.native_gap_suspended]
            self._startup = []
            if self._closed or not self._accepting:
                if self.failure.done():
                    raise self.failure.result()
                raise CloudAsrError("ASR-AUDIO-START-CANCELLED")
            if self._stop_requested():
                raise asyncio.CancelledError
            # Native device opens yield. Recheck all lanes at the boundary
            # where the initial ready publication would admit the scene.
            for lane in active:
                self._check_lane_ready(lane)
            if warm:
                # No sender exists until *every* remote task and recorder
                # succeeds. Keep the original per-lane FIFO during handoff.
                for lane in active:
                    _, generation = self._source_state(lane)
                    with lane.frame_lock:
                        if lane.overflowed:
                            raise AudioFrameGap(lane.speaker, queue_timing={"queued_frames": len(lane.queue)})
                        for frame in lane.queue:
                            if (frame.capture_discontinuity or frame.gap_before_frames
                                    or generation not in (None, frame.capture_generation)):
                                raise AudioFrameGap(lane.speaker, capture_timing=_capture_gap_timing(frame))
                        lane.live_limit_ns = min(lane.live_limit_ns, lane.queue.duration_ns + _LIVE_NS)
                for lane in active:
                    if lane.task is not None:
                        lane.sender = asyncio.create_task(self._send(lane))
            output = routes.get(TranscriptSpeaker.INTERVIEWER)
            microphone = routes.get(TranscriptSpeaker.CANDIDATE)
            self._devices = (output.selected if output else "",
                             microphone.selected if microphone and not self.candidate_unavailable else "")
            self.temporary_loopback_name = output.temporary_output if output else ""
            self._candidate_endpoint = (microphone.saved or "") if self.candidate_unavailable else self._devices[1]
            if self._devices[0]:
                self._interviewer_endpoint = self._devices[0]
            self.ready = True
            self._on_startup_progress(AudioStartupStage.CAPTURE_OPENED)
            self._startup_finished.set()
        except BaseException as error:
            # A normal STOP can cancel startup while a remote reply is still
            # in flight. Keep an earlier rejection, but don't record the
            # owner's cancellation as a new audio failure.
            if not (isinstance(error, asyncio.CancelledError) and (self._closed or self._stop_requested())):
                self._fail(error)
            original = self.failure.result() if self.failure.done() else error
            try:
                await self.close()
            except Exception as close_error:
                original.add_note("audio close failed: " + type(close_error).__name__)
            if isinstance(error, Exception) and original is not error:
                # Transport rollback remains observable through close(); the
                # original startup rejection owns the business classification.
                raise original from None
            raise

    def _suspend_missing_microphone(self, lane):
        self.candidate_unavailable = True
        lane.native_gap_suspended = True
        self._revoke_candidate_pcm(lane)

    async def _open_confirmed_microphone(self, lane, capture, key):
        # The interviewer handshake is already in flight. Do not establish a
        # second cloud task for a microphone absent from the current inventory.
        await capture
        if self._candidate_close_requested(lane):
            self._revoke_candidate_pcm(lane)
        if lane.native_gap_suspended or not self._accepts_pcm(lane):
            return
        self._create_task(lane, key)
        await self._timed_startup(lane, "asr", self._open_lane, lane)

    async def _wait_for_buffered_start(self, active, origin_ns):
        captures = self._startup[:len(active)]
        handshakes = self._startup[len(active):]
        pending = set(self._startup)
        selected = reported = False
        pcm_reported = waiting_reported = False
        while pending:
            # The native sources can fail while a remote handshake is still
            # pending. Also observe STOP and microphone revocation in silence.
            done, _ = await asyncio.wait((*pending, self.failure), timeout=0.02,
                                         return_when=asyncio.FIRST_COMPLETED)
            if self.failure.done():
                raise self.failure.result()
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError
            for task in self._startup:
                if task in done:
                    task.result()
                    pending.remove(task)
            for lane, capture in zip(active, captures, strict=True):
                if lane.native_gap_suspended:
                    continue
                if capture not in pending and not self._source_ready(lane):
                    raise AudioSourceLost(lane.speaker)
                if self._candidate_close_requested(lane):
                    with lane.frame_lock:
                        lane.queue.clear()
                        lane.frame_ready.clear()
            if not selected and not reported and all(
                    lane.native_gap_suspended or self._opening_routes[lane.speaker].selected for lane in active):
                self._on_startup_progress(AudioStartupStage.DEVICES_SELECTED)
                selected = True
            if not reported and pending:
                if not pending.intersection(captures):
                    self._on_startup_progress(AudioStartupStage.CAPTURE_BUFFERING)
                    reported = True
                elif not pending.intersection(handshakes):
                    self._on_startup_progress(AudioStartupStage.RECOGNITION_STARTED)
                    reported = True
            if pending and not pending.intersection(captures) and not pcm_reported:
                if any(key.endswith("_first_pcm") for key in self.startup_ms):
                    self._on_startup_progress(AudioStartupStage.FIRST_PCM)
                    pcm_reported = True
                elif not waiting_reported and monotonic_ns() - origin_ns >= 1_000_000_000:
                    self._on_startup_progress(AudioStartupStage.WAITING_PCM)
                    waiting_reported = True

    def _create_task(self, lane, key, *, require_open=None):
        async def sentence(value):
            if lane.task is task:
                await self._sentence(lane, value)

        def failed(error):
            if lane.task is task:
                self._transport_failed(lane, error)

        if self._task_factory is None:
            task = CloudAsrTask(
                self._config, key, sentence, pcm_is_current=lambda: lane.task is task and self._accepts_pcm(lane),
                stop_requested=lambda: self._closed or self._stop_requested(),
                require_open=require_open, on_failure=failed)
        else:
            task = self._task_factory(self._config, key, sentence)
        lane.task = task
        if self._usage is not None:
            self._usage.bind_asr_task(lane.task)

    async def _open_lane(self, lane):
        await lane.task.open()

    async def _start_capture(self, lane, device, *, original=False, current=None, buffer_only=False, select_current=None):
        if self._closed or self._stop_requested() or (current is not None and not current()):
            raise asyncio.CancelledError
        lane.accepting = True
        options = {"select_current": select_current} if select_current is not None else {}
        if isinstance(lane.source, SoundCardLoopbackSource) and current is not None:
            options["wait_current"] = current
        if isinstance(lane.source, SoundCardEndpointMicrophoneSource):
            options["recognition_boundary"] = lambda: lane.asr_admitted_after_qpc_ns
        try:
            await lane.source.start(self._sink(lane), lane.cancel, device_id=device, **options)
        except (LoopbackEndpointUnavailable, MicrophoneEndpointUnavailable) as error:
            if self._closed or self._stop_requested():
                raise asyncio.CancelledError from None
            if (isinstance(error, MicrophoneEndpointUnavailable)
                    and (buffer_only or self._recovering_scene and not self._startup_finished.is_set())):
                self._suspend_missing_microphone(lane)
                await self._close_lane(lane)
                return
            if original:
                unavailable = OriginalEndpointUnavailable(lane.speaker)
                self._attach_capture_failure(unavailable, lane)
                raise unavailable from error
            self._attach_capture_failure(error, lane)
            raise
        except Exception as error:
            self._attach_capture_failure(error, lane)
            raise
        lane.last_callback_ns = monotonic_ns()
        # A ready source can fill its queue while the other device is still
        # opening. Drain each source as soon as its own native open returns.
        if (not buffer_only and not lane.recovery_buffering and self._accepts_pcm(lane)
                and (current is None or current())):
            lane.sender = asyncio.create_task(self._send(lane))

    async def set_interviewer_paused(self, paused: bool, *, key_getter, on_pause=None,
                                    on_confirm=lambda: True) -> bool:
        """Retire/reopen one lane and synchronously confirm its admitted state."""
        speaker = TranscriptSpeaker.INTERVIEWER
        if paused and self._lanes and self._lanes[0].speaker is speaker and self._lanes[0].recovery_buffering:
            self._lanes[0].accepting = False
            await self._interrupt_recovery(self._lanes[0])
        if not self.ready or self._closed or self._stop_requested() or speaker in self._lane_transitions:
            return False
        if paused == self._interviewer_paused:
            return on_confirm()
        if paused:
            # Reject old capture/ASR callbacks before yielding to physical shutdown.
            lane = self._lanes[0]
            lane.accepting = False
            with lane.frame_lock:
                self._discard_pending_pcm_locked(lane)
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
            if not paused and not self._interviewer_paused and self.ready:
                # The device may have filled the live queue before start()
                # returned. Its first wake was owned by this manual transition.
                lane = self._lanes[0]
                if lane.overflowed:
                    self._wake_sender(lane)

    @staticmethod
    def _default_output(devices, failed):
        # Validate every stable ID. The selector's sorted fallback is not
        # evidence that Windows actually designated a default output.
        resolve_audio_device_selection(microphone_devices=(), loopback_devices=devices)
        defaults = [item for item in devices if item.is_default]
        if len(defaults) != 1 or defaults[0].device_id == failed:
            raise OriginalEndpointUnavailable(TranscriptSpeaker.INTERVIEWER)
        return defaults[0].device_id, defaults[0].name

    async def _recovery_endpoint(self, lane, endpoint, current):
        devices = await list_capture_devices(lane.source, wait_current=current)
        if not current():
            return endpoint, ""
        try:
            _require_original_endpoint(lane.speaker, endpoint, devices)
        except OriginalEndpointUnavailable:
            if lane.speaker is not TranscriptSpeaker.INTERVIEWER:
                raise
            # USB changes can produce a fleeting empty inventory. Recheck
            # the original before consulting the default in the new snapshot.
            devices = await list_capture_devices(lane.source, wait_current=current)
            if not current():
                return endpoint, ""
            try:
                _require_original_endpoint(lane.speaker, endpoint, devices)
            except OriginalEndpointUnavailable:
                return self._default_output(devices, endpoint)
        return endpoint, self.temporary_loopback_name if lane.speaker is TranscriptSpeaker.INTERVIEWER else ""

    async def _start_recovered_capture(self, lane, endpoint, name, current):
        try:
            await self._start_capture(lane, endpoint, original=True, current=current)
        except (OriginalEndpointUnavailable, OSError, RuntimeError) as failure:
            if (lane.speaker is not TranscriptSpeaker.INTERVIEWER or not current()
                    or isinstance(failure, CloudAsrError) and not isinstance(failure, OriginalEndpointUnavailable)):
                raise
            # The original can disappear between inventory and native start.
            # Keep its cloud connection, but never reuse an unconfirmed owner.
            await self._retire_source(lane)
            if not current():
                return
            with lane.frame_lock:
                if not lane.recovery_buffering:
                    lane.queue.clear()
                lane.frame_ready.clear()
                lane.overflowed = False
            lane.source = self._source_factory(lane.speaker)
            lane.source_closing = None
            lane.cancel = _CaptureCancellation(self._stop_requested)
            devices = await list_capture_devices(lane.source, wait_current=current)
            if not current():
                return
            try:
                endpoint, name = self._default_output(devices, endpoint)
            except OriginalEndpointUnavailable:
                # Preserve a recorder/driver fault when no different output
                # qualifies. A still-enumerated device is not a missing ID.
                raise failure from failure.__cause__
            await self._start_capture(lane, endpoint, original=True, current=current)
        if current() and lane.speaker is TranscriptSpeaker.INTERVIEWER:
            self._check_lane_ready(lane)
            self._interviewer_endpoint = endpoint
            self._devices = endpoint, self._devices[1]
            self.temporary_loopback_name = name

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
            endpoint, name = await self._recovery_endpoint(lane, self._interviewer_endpoint, current)
            if not current():
                return False
            key = key_getter()
            if not current():
                return False
            self._create_task(lane, key)
            del key
            await self._open_lane(lane)
            if not current():
                return False
            await self._start_recovered_capture(lane, endpoint, name, current)
        except OriginalEndpointUnavailable:
            # The original endpoint can disappear after the first inventory.
            await self._close_lane(lane)
            raise
        if not current():
            return False
        return True

    async def set_candidate_muted(self, muted: bool, *, key_getter, on_muted) -> bool:
        """Keep the native microphone open. Each unmute starts fresh cloud ASR."""
        speaker = TranscriptSpeaker.CANDIDATE
        original = self._lane_transitions.get(speaker)
        lane = next((item for item in self._lanes if item.speaker is speaker), None)
        if not self.ready or lane is None or self._closed or self._stop_requested():
            return False
        if muted and lane.recovery_buffering:
            if self._candidate_close_pending:
                return False
            self._candidate_close_pending = True
            try:
                await self._interrupt_recovery(lane)
            finally:
                self._candidate_close_pending = False
        elif original is not None and not muted and lane.native_gap_suspended:
            await asyncio.shield(original)
        if not self.ready or self._closed or self._stop_requested() or speaker in self._lane_transitions:
            return False
        if muted == (lane.asr_admitted_after_qpc_ns is None):
            return True
        if muted:
            self._revoke_candidate_pcm(lane)
        transition = asyncio.create_task(self._change_candidate_recognition(lane, muted, key_getter))
        self._lane_transitions[speaker] = transition
        if muted:
            on_muted()
        return await asyncio.shield(transition)

    @staticmethod
    def _discard_pending_pcm_locked(lane):
        # Admission must already be revoked. A slow close still owns its
        # resource, but must never own a replay backlog on behalf of the user.
        lane.queue.clear()
        lane.frame_ready.clear()
        lane.unconfirmed.clear()
        lane.quiet_spans.clear()
        lane.zero_start_sample = None
        lane.replay_remaining = 0
        lane.replay_pauses.clear()
        lane.recovery_partial_heads.clear()
        lane.recovery_count_known = True
        SessionAudio._cancel_catchup(lane)

    @staticmethod
    def _revoke_candidate_pcm(lane):
        # Revoke the original callback and queued PCM before yielding to close.
        with lane.frame_lock:
            lane.asr_admitted_after_qpc_ns = None
            lane.waiting_for_candidate_permission = False
            lane.qpc_window_admitted_frame = None
            lane.last_sequence = None
            SessionAudio._discard_pending_pcm_locked(lane)
            lane.live_limit_ns = _LIVE_NS
            lane.recovery_buffering = False
            lane.recovery_dropped_ns = lane.recovery_dropped_blocks = 0
            lane.recovery_device_gap = False
            lane.first_pcm_origin_ns = None
            lane.first_pcm_ms = None
            lane.overflowed = False
        lane.onsets.clear()
        lane.last_sound_sent = None

    async def _change_candidate_recognition(self, lane, muted, key_getter):
        try:
            if muted:
                await self._close_recognition(lane)
                return self.ready and not self._closed and not self._stop_requested()
            if not lane.accepting or not self._source_ready(lane) or lane.closing is not None:
                lane = await self._reopen_candidate_capture(lane)
                if not self.ready or not self._accepts(lane):
                    return False
            try:
                self._create_task(lane, key_getter())
                await self._open_lane(lane)
                if not self._accepts(lane):
                    return False  # STOP already owns the new task.
                self._check_lane_ready(lane)
            except Exception:
                await self._close_recognition(lane)
                raise
            with lane.frame_lock:
                lane.asr_admitted_after_qpc_ns = perf_counter_ns()
                lane.last_callback_ns = monotonic_ns()
                lane.qpc_window_admitted_frame = None
                # A successful handshake precedes the desktop's ACK. Only
                # after its shared permission opens can fresh samples qualify.
                lane.waiting_for_candidate_permission = self._candidate_close_requested(lane)
            if lane.native_gap_suspended:
                # Delayed activity or gap notices from the suspended recognition stay retired.
                lane.capture_id = uuid4().hex
                lane.native_gap_suspended = False
                self.candidate_unavailable = False
                self._devices = self._devices[0], self._candidate_endpoint
            lane.sender = asyncio.create_task(self._send(lane))
            return True
        finally:
            self._lane_transitions.pop(lane.speaker, None)

    async def _reopen_candidate_capture(self, old):
        """Reacquire the original microphone, or select one if none opened at startup."""
        await self._close_lane(old)
        if not self.ready or self._stop_requested():
            return old
        lane = self._new_lane(old.speaker)
        lane.asr_admitted_after_qpc_ns = None
        lane.native_gap_suspended = True
        self._lanes[self._lanes.index(old)] = lane

        def current():
            return self.ready and not self._closed and not self._stop_requested()

        try:
            devices = await list_capture_devices(lane.source, wait_current=current)
            if not current():
                return lane
            endpoint = self._candidate_endpoint
            if self.candidate_unavailable:
                endpoint = self._opening_routes[lane.speaker].select(devices)
                if not endpoint:
                    raise OriginalEndpointUnavailable(lane.speaker)
            else:
                _require_original_endpoint(lane.speaker, endpoint, devices)
            await self._start_capture(lane, endpoint, original=True, current=current)
            self._check_lane_ready(lane)
            self._candidate_endpoint = endpoint
        except Exception as error:
            await self._close_lane(lane)
            if isinstance(error, CloudAsrError):
                raise
            raise AudioSourceLost(lane.speaker) from error
        return lane

    async def _close_recognition(self, lane) -> None:
        if lane.recognition_closing is None:
            lane.recognition_closing = asyncio.create_task(self._close_recognition_owned(lane))
        owner = lane.recognition_closing
        try:
            await asyncio.shield(owner)
        except BaseException:
            # A completed failed owner must not poison every later retry. Keep
            # an unfinished owner for concurrent waiters, but once the owner
            # has settled, retire it so the next explicit call can invoke the
            # underlying task.close() again and obtain a fresh receipt.
            if owner.done() and lane.recognition_closing is owner:
                lane.recognition_closing = None
            raise
        else:
            if lane.recognition_closing is owner:
                lane.recognition_closing = None

    async def _close_recognition_owned(self, lane) -> None:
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
        lane.zero_start_sample = None
        lane.last_pcm_captured_at_ns = None
        lane.clocks.clear()

    @staticmethod
    def _source_state(lane):
        state = getattr(lane.source, "capture_state", None)
        return ((state.state_code, state.capture_generation) if state is not None
                else (lane.source.state_code, None))

    def _source_ready(self, lane) -> bool:
        return self._source_state(lane)[0] == "ready"

    @staticmethod
    def _capture_stalled(lane):
        last = lane.last_callback_ns
        return last is not None and monotonic_ns() - last >= _CALLBACK_TIMEOUT_NS

    def _check_lane_ready(self, lane) -> None:
        if not self._source_ready(lane):
            error = AudioSourceLost(lane.speaker)
            self._attach_capture_failure(error, lane)
            raise error
        if lane.task is not None:
            lane.task.check_ready_to_send()

    @staticmethod
    def _recoverable(error):
        if isinstance(error, (AudioSourceLost, OriginalEndpointUnavailable)):
            return True
        if not isinstance(error, CloudAsrError):
            return False
        return error.code in {"ASR-START-NOT-CONFIRMED", "ASR-TASK-NOT-SENDING"} or (
            error.retryable is True and error.code in {
                "ASR-CONNECTION-LOST", "ASR-CONNECT", "ASR-RECEIVE", "ASR-SEND", "ASR-RATE-LIMIT",
                "ASR-REMOTE-TASK-FINISHED", "ASR-REMOTE-REQUEST-TIMEOUT", "ASR-AUDIO-GAP",
                "ASR-AUDIO-QUEUE-FULL", "ASR-AUDIO-CLOCK", "ASR-AUDIO-UTTERANCE-LIMIT",
            })

    @staticmethod
    def _trim_recovery_locked(lane):
        blocks, duration = lane.queue.trim(lane.recovery_limit_ns, partial_heads=lane.recovery_partial_heads)
        lane.recovery_dropped_blocks += blocks
        lane.recovery_dropped_ns += duration
        if lane.queue.last_trim_reasons:
            lane.recovery_trim_reasons = tuple(dict.fromkeys(
                (*lane.recovery_trim_reasons, *lane.queue.last_trim_reasons)
            ))

    @staticmethod
    def _keep_valid_samples(lane, frame):
        if isinstance(frame, SentAudio):
            return frame if frame.has_device_pcm else None
        if frame.capture_discontinuity or frame.gap_before_frames:
            lane.recovery_device_gap = True
            frame = replace(frame, capture_discontinuity=False, gap_before_frames=0)
        if ((lane.recovery_buffering or lane.overflowed) and frame.samples is not None
                and frame.sample_rate > 0 and frame.channels > 0):
            # A callback during an outage cannot be observed by the sender.
            # With older speech at risk, store an all-zero device interval
            # as timing only. Keep the original first hardware packet.
            values = np.asarray(frame.samples)
            if (not frame.has_device_pcm or (lane.queue and frame.native_capture_gap is None
                    and values.dtype.kind in "iuf" and values.size
                    and values.size % frame.channels == 0 and not np.any(values))):
                duration = round(values.size * NS / (frame.channels * frame.sample_rate))
                SessionAudio._note_quiet(lane, SessionAudio._capture_end_ns(frame), duration,
                                         frame.has_device_pcm, queued=True)
                return None
        return frame if frame.has_device_pcm and frame.samples is not None and np.size(frame.samples) else None

    def _buffer_captured_pcm_locked(self, lane, pending):
        # Filter before the first trim, including overflow on the producer
        # thread. Synthetic driver idle must not evict actual device samples.
        captured, lane.queue = lane.queue, pending
        for item in captured:
            if (block := self._keep_valid_samples(lane, item)) is not None:
                pending.append(block)
        self._trim_recovery_locked(lane)

    def _try_lane_recovery(self, lane, error):
        if not self.ready or self._recovery_key_getter is None or not self._recoverable(error):
            return False
        if lane.speaker in self._lane_transitions:
            return True
        started_ns = monotonic_ns()
        if isinstance(error, (AudioSourceLost, OriginalEndpointUnavailable)):
            code = "ASR-AUDIO-SOURCE"
        elif error.code.startswith("ASR-AUDIO-"):
            code = "ASR-AUDIO-QUEUE-FULL" if error.code == "ASR-AUDIO-QUEUE-FULL" else "ASR-AUDIO-GAP"
        else:
            code = "ASR-CONNECTION-LOST"
        details = {name: getattr(error, name, None) for name in ("capture_timing", "queue_timing", "asr_disconnect")}
        # Preserve the existing native permission boundary. Closing that gate
        # would silently discard the very microphone audio we need to recover.
        limit = self._recovery_ns()
        with lane.frame_lock:
            if not lane.overflowed:
                lane.recovery_started_ns = started_ns
                lane.recovery_limit_ns = limit
            lane.recovery_buffering = True
            lane.replay_remaining = 0
            lane.replay_pauses.clear()
            self._cancel_catchup(lane)
            lane.overflowed = False
            lane.recovery_device_gap |= isinstance(error, AudioSourceLost) or (
                isinstance(error, AudioFrameGap) and error.capture_timing is not None)
            pending = lane.unconfirmed
            lane.recovery_device_gap |= pending.eviction_uncertain
            # ACKs can split and compact evicted sample ranges. They no
            # longer identify original frames, so omit an unknowable count.
            uncertain = pending.eviction_uncertain
            evicted_ns = pending.take_evicted_ns()
            lane.recovery_count_known &= not (uncertain or evicted_ns)
            lane.recovery_dropped_ns += evicted_ns
            lane.unconfirmed = AudioWindow()
            self._buffer_captured_pcm_locked(lane, pending)
            lane.frame_ready.clear()
        if self._lane_recovery_used is not None:
            self._lane_recovery_used.value = 1  # Only a receipt for the outer process restart policy.
        if self._on_gap is not None:
            self._notify_gap(lane.speaker, "reconnecting", code, **details)
        for utterance in tuple(lane.onsets):
            self.on_empty(lane.speaker, utterance)
        lane.onsets.clear()
        # A fresh discontinuity from the device says nothing about service
        # health. Silence between native packets is not a failed ASR retry.
        # Keep independent network, rate-limit and queue backoff intact.
        native_edge = (isinstance(error, AudioFrameGap) and code == "ASR-AUDIO-GAP"
                       and (error.capture_timing or {}).get("native_discontinuity") is True)
        if native_edge or monotonic() - lane.recovered_at > 20:
            lane.consecutive_failures = 0
        self._lane_transitions[lane.speaker] = asyncio.create_task(
            self._recover_lane(lane, code, details, error.code))
        return True

    async def _retire_source(self, lane):
        lane.accepting = False
        lane.cancel.cancel()
        if lane.source_closing is None:
            lane.source_closing = asyncio.create_task(lane.source.close())
        owner = lane.source_closing
        try:
            receipt = await asyncio.shield(owner)
        except BaseException as error:
            # Keep an in-flight close owner for concurrent callers, but retire
            # a settled failed owner so a later recovery attempt can obtain a
            # fresh source-close receipt instead of replaying the same error
            # forever. Cancellation still propagates unchanged.
            if owner.done() and lane.source_closing is owner:
                lane.source_closing = None
            if isinstance(error, asyncio.CancelledError):
                raise
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED") from error
        if not _capture_released(receipt):
            if owner.done() and lane.source_closing is owner:
                lane.source_closing = None
            raise CloudAsrError("ASR-CLOSE-UNCONFIRMED")

    async def _restore_source(self, lane, current):
        # A real unplug is different from a websocket outage. Reopen the same
        # recorder first so local audio can accumulate during the handshake.
        await self._retire_source(lane)
        if not current():
            return
        lane.source = self._source_factory(lane.speaker)
        lane.source_closing = None
        lane.cancel = _CaptureCancellation(self._stop_requested)
        lane.generation = 0
        lane.qpc_window_admitted_frame = None
        lane.last_sequence = None
        endpoint = (self._interviewer_endpoint if lane.speaker is TranscriptSpeaker.INTERVIEWER
                    else self._candidate_endpoint)
        try:
            endpoint, name = await self._recovery_endpoint(lane, endpoint, current)
            if current():
                await self._start_recovered_capture(lane, endpoint, name, current)
                self._check_lane_ready(lane)
        except CloudAsrError:
            raise
        except (OSError, RuntimeError) as error:
            raise AudioSourceLost(lane.speaker) from error

    def _publish_first_pcm_locked(self, lane):
        if lane.first_pcm_ms is not None:
            self.startup_ms[f"{lane.speaker.value.lower()}_first_pcm"] = lane.first_pcm_ms
            lane.first_pcm_ms = None

    def _resume_stream(self, lane, code, details, attempts, retry_wait_ms):
        with lane.frame_lock:
            self._publish_first_pcm_locked(lane)
            self._trim_recovery_locked(lane)
            lane.queue.align_burst_timing()
            lane.replay_remaining = len(lane.queue)
            pause_truncated = self._reserve_replay_pauses(lane)
            # Measure in this worker so a busy desktop event loop cannot
            # inflate the recommendation or miss a sub-second boundary.
            elapsed_ns = max(0, monotonic_ns() - lane.recovery_started_ns)
            demand_ns = lane.queue.duration_ns + lane.recovery_dropped_ns
            report = {
                "reconnect_ms": (elapsed_ns + 999_999) // 1_000_000,
                "required_ms": (max(elapsed_ns, demand_ns) + 999_999) // 1_000_000,
                "buffered_frames": lane.replay_remaining,
                "buffered_span_ms": round(lane.queue.duration_ns / 1_000_000),
                "buffer_limit_ms": lane.recovery_limit_ns // 1_000_000,
                "dropped_ms": (lane.recovery_dropped_ns + 999_999) // 1_000_000,
                "attempts": attempts,
                "retry_wait_ms": retry_wait_ms,
                "buffered_bytes": lane.queue.nbytes,
                "limit_triggered": list(lane.recovery_trim_reasons),
                "quality_warning": bool(lane.recovery_device_gap or lane.recovery_dropped_blocks
                                        or lane.recovery_dropped_ns or pause_truncated),
            }
            if lane.recovery_count_known:
                report["dropped_frames"] = lane.recovery_dropped_blocks
            lane.recovery_count_known = True
            lane.recovery_partial_heads.clear()
            lane.live_limit_ns = lane.queue.duration_ns + _LIVE_NS
            lane.recovery_dropped_ns = lane.recovery_dropped_blocks = 0
            lane.recovery_trim_reasons = ()
            lane.recovery_device_gap = False
            lane.recovery_buffering = False
            lane.capture_id = uuid4().hex
            lane.last_sound_sent = None
            lane.recovered_at = monotonic()
            if lane.queue:
                lane.frame_ready.set()
        if self._on_gap is not None:
            timing = dict(details["capture_timing"] or {})
            timing["recovery_buffer"] = report
            if report["quality_warning"]:
                timing["quality_warning"] = True
            self._notify_gap(lane.speaker, "resumed", code, **{**details, "capture_timing": timing})
        # The host can revoke the scene or mute from the notification.
        if self._accepts(lane) and not self._candidate_close_requested(lane):
            lane.sender = asyncio.create_task(self._send(lane))

    async def _recover_lane(self, lane, code, details, reason):
        owner = asyncio.current_task()

        def current():
            # A completed inventory Future can win a wait_for cancellation.
            # The pause still revokes this owner before its cleanup finishes.
            return (self.ready and not self._closed and not self._stop_requested()
                    and not owner.cancelling() and not self._candidate_close_requested(lane)
                    and self._lane_transitions.get(lane.speaker) is owner)

        def require_recovery_open():
            # The connector can return after mute intent but before the host
            # has processed the command. Only this recovery owner may start
            # its remote task. A manual unmute has its own ACK protocol.
            if not current() or not lane.recovery_buffering or not lane.accepting or lane.cancel.cancelled:
                raise asyncio.CancelledError
            if not self._source_ready(lane):
                raise AudioSourceLost(lane.speaker)
            # Reading the native state can wait on the capture thread's lock.
            if not current():
                raise asyncio.CancelledError

        attempts = retry_wait_ms = 0
        try:
            while current():
                await self._close_recognition(lane)
                if not current():
                    return
                delay = min(_RETRY_MAX_SECONDS, _RETRY_MIN_SECONDS * 2 ** min(8, lane.consecutive_failures))
                if reason == "ASR-RATE-LIMIT":
                    delay = max(5.0, delay)
                lane.consecutive_failures += 1
                attempts += 1
                retry_wait_ms += round(delay * 1000)
                await asyncio.sleep(delay)
                if not current():
                    return
                try:
                    if (not self._source_ready(lane) or not lane.accepting or lane.source_closing is not None
                            or self._capture_stalled(lane)):
                        lane.recovery_device_gap = True
                        await self._restore_source(lane, current)
                    if not current():
                        return
                    key = self._recovery_key_getter()
                    if not current():
                        return
                    self._create_task(lane, key, require_open=require_recovery_open)
                    del key
                    await self._open_lane(lane)
                    if not current():
                        return
                    self._check_lane_ready(lane)
                except CloudAsrError as error:
                    if not self._recoverable(error):
                        raise
                    reason = error.code
                    continue
                if current():
                    if (attempts == 1 and code == "ASR-AUDIO-GAP"
                            and (details["capture_timing"] or {}).get("native_discontinuity") is True):
                        lane.consecutive_failures = 0
                    self._resume_stream(lane, code, details, attempts, retry_wait_ms)
                return
        except Exception as error:
            if current():
                if (lane.speaker is TranscriptSpeaker.CANDIDATE and isinstance(error, CloudAsrError)
                        and error.code != "ASR-CLOSE-UNCONFIRMED" and self._on_gap is not None):
                    self._revoke_candidate_pcm(lane)
                    lane.native_gap_suspended = True
                    self._notify_gap(lane.speaker, "suspended", self._suspension_code(error))
                    await self._close_recognition(lane)
                else:
                    self._fail(error)
        finally:
            if self._lane_transitions.get(lane.speaker) is owner:
                self._lane_transitions.pop(lane.speaker)

    async def _interrupt_recovery(self, lane):
        # Both callers have already fenced the producer. Cancelling an open
        # can wait for socket rollback, so release retained samples first.
        with lane.frame_lock:
            self._discard_pending_pcm_locked(lane)
        owner = self._lane_transitions.get(lane.speaker)
        if owner is not None and lane.recovery_buffering:
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
            if self._lane_transitions.get(lane.speaker) is owner:
                self._lane_transitions.pop(lane.speaker)

    async def _suspend_candidate_recognition(self, lane):
        try:
            await self._close_recognition(lane)
        except Exception:
            # The close owner already published the unconfirmed release via self.failure.
            pass
        finally:
            self._lane_transitions.pop(lane.speaker)

    def _accepts(self, lane):
        return self._accepting and lane.accepting and not self._closed and not self._stop_requested()

    def _accepts_capture(self, lane):
        """Whether the native source may keep appending frames.

        Recognition admission is intentionally separate.  During a short ASR
        outage the source remains open and feeds the bounded recovery buffer,
        while the failed CloudAsrTask is being closed and replaced.
        """
        return (self._accepts(lane) and not self._candidate_close_requested(lane)
                and lane.asr_admitted_after_qpc_ns is not None)

    def _candidate_close_requested(self, lane):
        return (lane.speaker is TranscriptSpeaker.CANDIDATE
                and (self._candidate_close_pending or self._candidate_mute_requested is not None
                     and self._candidate_mute_requested()))

    def _accepts_pcm(self, lane):
        return (self._accepts(lane) and lane.asr_admitted_after_qpc_ns is not None
                and not lane.recovery_buffering and not lane.overflowed
                and not self._candidate_close_requested(lane))

    def _sink(self, lane):
        source = lane.source

        def sink(frame):
            packet = frame.capture_qpc_bounds_ns
            untimed_gap = packet is None and frame.capture_discontinuity
            capture = self._source_state(lane) if untimed_gap else None
            with lane.frame_lock:
                if source is not lane.source or not self._accepts_capture(lane) or frame.capture_generation < lane.generation:
                    return
                # Count native progress before the sample-time gate. A driver
                # idle callback can legitimately lack a QPC value after unmute.
                lane.last_callback_ns = monotonic_ns()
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
                        if (not frame.has_device_pcm and not frame.capture_discontinuity
                                and not frame.gap_before_frames
                                and lane.last_sequence == (identity[0], identity[1] - 1)):
                            # Count a contiguous idle callback without admitting
                            # untimed samples or concealing a real sequence gap.
                            lane.last_sequence = identity
                            return
                        if (capture is None or admitted is None or identity[0] != admitted[0]
                                or identity <= admitted or capture[0] != "ready"
                                or capture[1] not in (None, identity[0])):
                            return
                        # Preserve the gap's FIFO position without accepting
                        # any samples whose capture time is unverified.
                        frame = replace(frame, samples=None)
                    elif not boundary <= packet[0] < packet[1]:
                        return
                previous = lane.last_sequence
                if previous is not None and identity <= previous:
                    # Native/helper producers are idempotent at this boundary.
                    # Replaying the same or an older packet would duplicate PCM
                    # and corrupt the recovery clock, so discard it before any
                    # queue or missing-frame accounting.
                    return
                if previous is not None and previous[0] == identity[0]:
                    missing = identity[1] - previous[1] - 1
                    if missing > frame.gap_before_frames:
                        frame = replace(frame, gap_before_frames=missing)
                lane.last_sequence = identity
                wake = not lane.queue
                # First capture belongs to the hardware clock even if the
                # cloud socket is being replaced or the live FIFO is full.
                origin = lane.first_pcm_origin_ns
                if (origin is not None and frame.has_device_pcm and not frame.capture_discontinuity
                        and not frame.gap_before_frames
                        and type(frame.captured_at_monotonic_ns) is int
                        and origin <= frame.captured_at_monotonic_ns <= monotonic_ns()
                        and isinstance(frame.samples, np.ndarray) and frame.samples.size
                        and frame.sample_rate > 0 and frame.channels > 0 and frame.samples.size % frame.channels == 0
                        and frame.samples.dtype.kind in "iuf" and np.isfinite(frame.samples).all()):
                    lane.first_pcm_ms = (frame.captured_at_monotonic_ns - origin) // 1_000_000
                    lane.first_pcm_origin_ns = None
                    wake = True
                if lane.recovery_buffering or lane.overflowed:
                    if (block := self._keep_valid_samples(lane, frame)) is not None:
                        lane.queue.append(block)
                        self._trim_recovery_locked(lane)
                    return
                lane.queue.append(frame)
                if lane.queue.exceeds(lane.live_limit_ns):
                    # Latch the fault on the producer thread. Include this
                    # very packet and any packets delivered before the wake.
                    lane.overflowed = True
                    lane.recovery_started_ns = monotonic_ns()
                    lane.recovery_limit_ns = self._recovery_ns()
                    self._buffer_captured_pcm_locked(lane, AudioWindow())
                    wake = True
                else:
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
            if not self._accepts(lane) or lane.recovery_buffering:
                return
            lost = lane.overflowed
            if not lost and lane.queue:
                self._publish_first_pcm_locked(lane)
                lane.frame_ready.set()
            if lost:
                now = monotonic_ns()
                timing = {"queued_frames": len(lane.queue)}
                if lane.queue:
                    earliest = lane.queue[0].captured_at_monotonic_ns
                    timing["queued_span_ms"] = round(lane.queue.duration_ns / 1_000_000)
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
            if (active is not lane and active.sender is not None and self._accepts_pcm(active)
                    and not self._source_ready(active)):
                if not self.ready or self._on_gap is None:
                    raise AudioSourceLost(active.speaker)
                # A peer loss observed inside this sender's admission callback
                # belongs to the peer. Do not retire the healthy sender.
                self._lane_failed(active, AudioSourceLost(active.speaker))
                if not self._accepts_pcm(lane):
                    return False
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
            lane.last_pcm_captured_at_ns = None
            lane.last_sound_sent = None
        elif lane.clocks:
            first, last, start_ns, end_ns, _ = clock
            previous_end_ns = lane.clocks[-1][3]
            if start_ns < previous_end_ns:
                # A delayed read can straddle two queue drains. Maintain order
                # without inventing speech after the last observed capture.
                clock = (first, last, previous_end_ns, max(previous_end_ns, end_ns), generation)
        lane.clocks.append(clock)
        lane.samples = clock[1]
        for utterance, onset in lane.onsets.items():
            if onset.generation == previous_generation and lane.candidate_onset_is_retired(onset):
                # A new capture cannot confirm this frontier. Settle its wait
                # and preview, but keep its old clock binding until the final.
                self.on_empty(lane.speaker, utterance)
            elif onset.pending_sample == clock[0] and onset.generation == generation:
                # The start belongs to this chunk even if its clock is later evicted.
                lane.onsets[utterance] = replace(onset, start_ns=clock[2], pending_sample=None)
                if lane.speaker is TranscriptSpeaker.CANDIDATE and self._on_candidate_onset_confirmed is not None:
                    self._on_candidate_onset_confirmed(utterance, clock[2])
        return self._accepts_pcm(lane)

    @staticmethod
    def _acknowledge(lane, begin_sample, end_sample):
        if end_sample <= begin_sample:
            # A zero-width terminal settles its preview only. It does not
            # establish an acoustic frontier for any earlier utterance.
            return
        # A terminal proves only its own acoustic interval. The first
        # preview of earlier speech can still arrive after this terminal.
        pending = lane.unconfirmed
        pending.acknowledge(end_sample, begin_sample=begin_sample)
        # A finalized phrase may retire its leading digital silence, never
        # a nonzero sample or a block still owned by an open utterance.
        earliest = min((onset.begin_sample for onset in lane.onsets.values()
                        if onset.generation == lane.generation), default=begin_sample)
        while (pending and pending[0].end_sample <= min(earliest, begin_sample)
               and not pending[0].pcm.strip(b"\0")):
            pending.popleft()
        lane.consecutive_failures = 0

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
        try:
            utterance = sentence.task_id + ":" + str(sentence.sentence_id)
            onset = lane.onsets.get(utterance)
            begin, finish = sentence.begin_ms, sentence.end_ms
            if begin < 0 and finish != -1 and onset is not None and onset.generation == lane.generation:
                # Only the exact task and sentence can supply a missing start.
                begin = onset.begin_sample / 16
            if sentence.is_final and not sentence.text:
                lane.onsets.pop(utterance, None)
                if not lane.candidate_onset_is_retired(onset):
                    self.on_empty(lane.speaker, utterance)
                if finish is not None and 0 <= begin <= finish <= lane.samples / 16:
                    self._acknowledge(lane, round(begin * 16), round(finish * 16))
                return
            position = onset
            if begin < 0:
                if not sentence.is_final or finish is None or onset is not None:
                    return
                # Preserve a final's words at its proven end. It supplies no
                # interval ACK and must never use the next packet's start.
                begin = finish
                stamp, generation = self._time(lane, round(finish * 16), ending=True)
                position = _Onset(stamp, generation, begin_sample=round(finish * 16))
            begin_sample = round(begin * 16)
            if begin_sample > lane.samples:
                raise CloudAsrError("ASR-AUDIO-CLOCK", retryable=True)
            if position is None:
                start, generation = self._time(lane, begin_sample)
                # The current frontier can announce open speech, but its
                # preceding end time cannot prove the next chunk's start.
                pending_sample = begin_sample if begin_sample == lane.samples else None
                position = _Onset(start, generation, pending_sample, begin_sample)
            start, generation = position.start_ns, position.generation
            if sentence.is_final:
                end_sample = round((finish if finish is not None else begin) * 16)
                end, end_generation = self._time(lane, end_sample, ending=True)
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
                self._acknowledge(lane, begin_sample, end_sample)
            elif sentence.text:
                self.on_partial(lane.speaker, utterance, sentence.text, start)
        except Exception as error:
            if isinstance(error, CloudAsrError) and self.ready:
                self._lane_failed(lane, error)
                return
            self._fail(error)
            raise

    @staticmethod
    def _capture_end_ns(frame):
        captured_ns = frame.captured_at_monotonic_ns
        if not isinstance(frame, SentAudio):
            packet = frame.capture_qpc_bounds_ns
            # A queued raw frame can first reach this converter during
            # replay. SentAudio already carries its corrected time.
            if packet is not None and 0 < packet[0] < packet[1]:
                # A native backlog can drain one callback at a time, leaving
                # no shared queue to align. Convert verified QPC *age* only.
                # Ignore one coarse Windows clock tick and never advance a
                # capture time (including a burst already aligned in the FIFO).
                age = perf_counter_ns() - packet[1]
                if age > 0:
                    measured_end = max(0, monotonic_ns() - age)
                    if captured_ns - measured_end > 16_000_000:
                        captured_ns = measured_end
        return captured_ns

    def _prepare_block(self, lane, frame, replaying):
        captured_ns = self._capture_end_ns(frame)
        if not isinstance(frame, SentAudio):
            if frame.gap_before_frames or frame.capture_discontinuity:
                if frame.samples is None:
                    state, generation = self._source_state(lane)
                    if state != "ready" or generation not in (None, frame.capture_generation):
                        return None
                # A discontinuity can precede a completely valid new packet.
                # Keep the data once, without recycling the fault marker.
                with lane.frame_lock:
                    if (block := self._keep_valid_samples(lane, frame)) is not None:
                        lane.queue.appendleft(block)
                raise AudioFrameGap(lane.speaker, capture_timing=_capture_gap_timing(frame))
            if ((gap := frame.native_capture_gap) is not None
                    and gap.padded_frames > 0 and self._on_gap is not None):
                self._notify_gap(lane.speaker, "padded", "ASR-AUDIO-GAP", capture_timing=_capture_gap_timing(frame))
            if frame.samples is None or not np.size(frame.samples):
                return None
            try:
                values = self._preprocessor.process(frame).samples
            except NonFiniteAudioError:
                raise CloudAsrError("ASR-PCM-NONFINITE") from None
            if not np.isfinite(values).all():
                raise CloudAsrError("ASR-PCM-NONFINITE")
            pcm = (values * 32767).astype("<i2").tobytes()
        else:
            # Already normalized on its first trip. Do not quantize twice.
            pcm = frame.pcm
        generation = frame.capture_generation
        if replaying:
            # Only verified blocks retained before a physical reopen can
            # cross to its new clock. Stale producer callbacks remain fenced.
            _, active = self._source_state(lane)
            if active is not None:
                generation = active
        return SentAudio(pcm, captured_ns, generation,
                         frame.has_device_pcm, lane.samples + len(pcm) // 2)

    @staticmethod
    def _note_quiet(lane, end_ns, duration, compact=False, *, queued=False):
        if duration <= 0:
            return
        start = max(0, end_ns - duration)
        if lane.quiet_spans and end_ns < lane.quiet_spans[-1][1]:
            return False  # Replaying earlier samples must not reorder the timeline.
        while lane.quiet_spans and start <= lane.quiet_spans[-1][1] + 16_000_000:
            left, _, known, earlier = lane.quiet_spans.pop()
            duration += known
            compact |= earlier
            start = left
            if not queued:
                break
            # A driver may deliver several 20 ms idle blocks together.
            # Align compacted callbacks as the FIFO would, counting only
            # observed samples. A scheduling gap alone adds no silence.
            start = min(left, max(0, end_ns - duration))
        lane.quiet_spans.append((start, end_ns, duration, compact))
        return compact

    def _completed_zero(self, lane, block, limit):
        # Only after every chunk was admitted and its write completed. An
        # unlabelled nonzero sample, however quiet, is never silence evidence.
        duration = block.count * NS // 16000
        if lane.zero_start_sample is None:
            lane.zero_start_sample = block.start_sample
        first = lane.zero_start_sample
        pending = lane.unconfirmed
        # Keep short hardware SILENT runs for capture and onset alignment.
        # With older speech, a full VAD boundary already suffices.
        vad_ms = self.settings.cloud_asr_silence_ms
        older = bool(pending and pending[0].start_sample < first)
        guard = vad_ms if older else max(round(_RECENT_SOUND_SECONDS * 1000), vad_ms)
        # Leave space for a VAD interval when speech is already pending.
        # Otherwise a new syllable can evict speech before we see its ACK.
        squeeze = block.has_device_pcm and older and pending.exceeds(limit - vad_ms * 1_000_000)
        with lane.frame_lock:
            compact = self._note_quiet(lane, block.captured_at_monotonic_ns, duration, squeeze)
        if compact or block.end_sample - first >= guard * 16:
            pending.acknowledge(block.end_sample, begin_sample=first)
        pending.trim(limit, track_evictions=True)

    def _pause_between(self, previous, start_ns, spans, index, *, open_tail=False):
        # Only restore a pause that was observed but removed from this
        # socket's input. A scheduling stall alone proves nothing.
        needed = self.settings.cloud_asr_silence_ms * 1_000_000
        if start_ns > previous:
            for i in range(index, -1, -1):
                left, right, known, compact = spans[i]
                if right <= previous:
                    break
                overlap = min(known, min(start_ns, right) - max(previous, left))
                # A short idle gap fully surrounded by speech is not a VAD
                # boundary. At the live edge, however, the pause can continue
                # after reconnect. Real silent packets may cover part of a
                # verified full gap on the next replay. Fill only the rest.
                if overlap > 0 and (known >= needed or compact or open_tail):
                    return min(overlap, needed) * ASR_RATE // NS
        return 0

    def _reserve_replay_pauses(self, lane):
        # Compacted gaps must not turn seconds of retained sound into minutes
        # of repeated silence. Reserve every device sample first, then whole
        # observed separators, newest first, including the edge to live input.
        plan = lane.replay_pauses
        plan.clear()
        if not lane.queue or not lane.quiet_spans:
            return False
        remaining = lane.recovery_limit_ns * ASR_RATE // NS
        bounds = []
        preceding_sound = False
        for frame in lane.queue:
            end = self._capture_end_ns(frame)
            count = frame.count if isinstance(frame, SentAudio) else max(1, round(
                np.size(frame.samples) // max(1, frame.channels) * ASR_RATE / max(1, frame.sample_rate)))
            remaining -= count
            # Keep the first hardware SILENT packet as capture evidence.
            # Repeating idle before any sound cannot separate two utterances.
            if not preceding_sound:
                preceding_sound = (bool(frame.pcm.strip(b"\0")) if isinstance(frame, SentAudio)
                                   else bool(np.any(frame.samples)))
            bounds.append((end - count * NS // ASR_RATE, end, preceding_sound))
        spans = tuple(lane.quiet_spans)
        index = len(spans) - 1
        following = spans[-1][1]
        truncated = False
        for start, end, preceding_sound in reversed(bounds):
            while index >= 0 and spans[index][0] >= following:
                index -= 1
            pause = (self._pause_between(end, following, spans, index, open_tail=not plan)
                     if preceding_sound else 0)
            if pause > max(0, remaining):
                truncated = True
                pause = 0
            remaining -= pause
            plan.appendleft(pause)
            following = start
        plan.appendleft(0)  # No separator before the first retained packet.
        return truncated

    def _pause_samples(self, lane, start_ns):
        if lane.replay_pauses:
            pause = lane.replay_pauses.popleft()
            # Recheck actual space if a native timestamp was refined later.
            space = max(0, start_ns - lane.clocks[-1][3]) if lane.clocks else 0
            return min(pause, space * ASR_RATE // NS)
        with lane.frame_lock:
            if not lane.clocks or not lane.quiet_spans:
                return 0
            return self._pause_between(lane.clocks[-1][3], start_ns, lane.quiet_spans,
                                       len(lane.quiet_spans) - 1)

    @staticmethod
    def _cancel_catchup(lane):
        if lane.catchup_timer is not None:
            lane.catchup_timer.cancel()
            lane.catchup_timer = None

    def _finish_catchup(self, lane, task):
        # This timer also releases a wait if the next write never completes.
        # A new socket, a new recovery or STOP must never inherit this callback.
        if lane.task is not task:
            return
        self._cancel_catchup(lane)
        if self._accepts_pcm(lane) and self._on_replay_drained is not None:
            try:
                self._on_replay_drained(lane.speaker)
            except Exception as error:
                self._lane_failed(lane, error)

    async def _send(self, lane):
        task = lane.task
        check_ready = getattr(task, "check_ready_to_send", None)
        try:
            while self._accepts(lane) and lane.task is task:
                if lane.waiting_for_candidate_permission and self._candidate_close_requested(lane):
                    # An explicit unmute is still awaiting desktop confirmation.
                    # Do not open a replacement or exit the only sender if the
                    # device disappears between the handshake and that ACK.
                    lane.last_callback_ns = monotonic_ns()
                    await asyncio.sleep(0.02)
                    continue
                if not self._source_ready(lane):
                    raise AudioSourceLost(lane.speaker)
                try:
                    await asyncio.wait_for(lane.frame_ready.wait(), 0.02)
                except TimeoutError:
                    if self._accepts_pcm(lane):
                        if self.ready and self._capture_stalled(lane):
                            raise AudioSourceLost(lane.speaker)
                        if check_ready is not None:
                            check_ready()
                    continue
                with lane.frame_lock:
                    if not self._accepts_pcm(lane) or lane.task is not task:
                        return
                    if not lane.queue:
                        lane.frame_ready.clear()
                        continue
                    frame = lane.queue.take_for_send()
                    lane.live_limit_ns = min(lane.live_limit_ns, lane.queue.duration_ns + _LIVE_NS)
                    if not lane.queue:
                        lane.frame_ready.clear()
                replaying = lane.replay_remaining > 0
                if not replaying and frame.capture_generation < lane.generation:
                    continue
                if (not replaying and lane.clocks and frame.capture_generation != lane.generation
                        and (lane.onsets or lane.unconfirmed)):
                    # Some native recorders reopen internally without ever
                    # reporting a failed state to this coroutine. Rebase the
                    # old unconfirmed tail and the first new block together.
                    with lane.frame_lock:
                        lane.queue.appendleft(frame)
                    raise AudioFrameGap(lane.speaker, capture_timing=_capture_gap_timing(frame))
                block = self._prepare_block(lane, frame, replaying)
                if block is None:
                    continue
                pcm = block.pcm
                end_ns = block.captured_at_monotonic_ns
                start_ns = max(0, end_ns - len(pcm) * NS // 32000)
                pause = self._pause_samples(lane, start_ns)
                if pause:
                    # Give the separator its own range on the replacement
                    # socket, outside the audio cache. Preserve the exact
                    # original start/end of the following speech.
                    block = replace(block, end_sample=block.end_sample + pause)
                    start_ns -= pause * NS // 16000
                    pcm = bytes(pause * 2) + pcm
                # Register before the first await. An EOF can precede either
                # admission or completion of the write, even for a large block.
                # All live chunks advance the original socket's sample
                # clock below. Retain only hardware-backed chunks, including
                # actual SILENT packets, at those original sample offsets.
                zero = not block.pcm.strip(b"\0")
                limit = lane.recovery_limit_ns if replaying else self._recovery_ns()
                if block.has_device_pcm:
                    lane.unconfirmed.append(block)
                    # Keep an in-flight zero as well. A completed zero can be
                    # compacted before it evicts speech. A failed write still
                    # enters normal recovery and its usual bounded trim.
                    if not zero:
                        lane.unconfirmed.trim(limit, track_evictions=True)
                for offset in range(0, len(pcm), 16384):
                    if not self._accepts_pcm(lane) or lane.task is not task:
                        return
                    chunk = pcm[offset:offset + 16384]
                    samples = len(chunk) // 2
                    clock = (lane.samples, lane.samples + samples,
                        start_ns + offset * NS // 32000,
                        start_ns + (offset + len(chunk)) * NS // 32000, block.capture_generation)
                    lane.sending_since_ns = monotonic_ns()
                    try:
                        await task.send_pcm(
                            chunk, on_admitted=lambda clock=clock: self._admit_pcm_clock(lane, clock),
                        )
                    finally:
                        lane.sending_since_ns = None
                    if not self._accepts_pcm(lane) or lane.task is not task:
                        return
                    if lane.samples == clock[0]:
                        # Native generation changed while waiting for admission.
                        raise AudioFrameGap(lane.speaker)
                    if block.has_device_pcm and offset + len(chunk) > pause * 2:
                        lane.last_pcm_captured_at_ns = end_ns
                        sent = np.frombuffer(chunk, dtype="<i2")
                        if sent.max() >= _SOUND_PEAK * 32767 or sent.min() <= -_SOUND_PEAK * 32767:
                            lane.last_sound_sent = monotonic()
                if zero:
                    self._completed_zero(lane, block, limit)
                else:
                    lane.zero_start_sample = None
                if replaying:
                    lane.replay_remaining -= 1
                if (self._on_replay_drained is not None and not lane.replay_remaining
                        and (replaying or lane.catchup_timer is not None)):
                    with lane.frame_lock:
                        behind = lane.queue.duration_ns > _LIVE_NS
                    if not behind:
                        self._finish_catchup(lane, task)
                    elif lane.catchup_timer is None:
                        lane.catchup_timer = self._loop.call_later(
                            _MAX_CATCHUP_SECONDS, self._finish_catchup, lane, task)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if (lane.task is task and lane.asr_admitted_after_qpc_ns is not None
                    and not self._candidate_close_requested(lane)):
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
                self._cancel_catchup(lane)
                if self._prepared_devices is not None:
                    # Never retain pre-authorization PCM while waiting for
                    # the network's original open/close operation to settle.
                    with lane.frame_lock:
                        lane.queue.clear()
                        lane.frame_ready.clear()
            self._closing = asyncio.create_task(self._close_owned())
        try:
            await asyncio.shield(self._closing)
        except BaseException:
            # A failed close is retryable. Preserve a successful task as the
            # idempotent completion record, while allowing a later caller to
            # create a fresh owner for an unconfirmed release.
            if self._closing is not None and self._closing.done():
                self._closing = None
            raise

    async def _close_owned(self):
        self._key = ""
        pending = [*self._startup, *self._lane_transitions.values()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._lane_transitions.clear()
        results = await asyncio.gather(*(self._close_lane(lane) for lane in self._lanes),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _close_lane(self, lane):
        if lane.close_confirmed:
            return
        if lane.closing is not None and lane.closing.done():
            try:
                lane.closing.result()
            except BaseException:
                # The previous owner completed with an unconfirmed release.
                # Drop only that failed lane gate before the next retry.
                lane.closing = None
            else:
                lane.close_confirmed = True
                return
        if lane.closing is None:
            lane.accepting = False
            lane.cancel.cancel()
            lane.closing = asyncio.create_task(self._close_lane_owned(lane))
        await asyncio.shield(lane.closing)

    async def _close_lane_owned(self, lane):
        if lane.sender is not None:
            lane.sender.cancel()

        # Retain the exact source-close task. A confirmed capture release can
        # coexist with an ASR close failure, and must not be repeated on retry.
        source_in_operations = not lane.capture_close_confirmed
        if source_in_operations and lane.source_closing is None:
            lane.source_closing = asyncio.create_task(lane.source.close())
        operations = []
        source_index = None
        if source_in_operations:
            source_index = len(operations)
            operations.append(asyncio.shield(lane.source_closing))
        recognition_index = None
        if lane.recognition_closing is not None:
            recognition_index = len(operations)
            operations.append(asyncio.shield(lane.recognition_closing))
        elif lane.task is not None:
            recognition_index = len(operations)
            lane.recognition_closing = asyncio.create_task(lane.task.close())
            operations.append(asyncio.shield(lane.recognition_closing))
        results = await asyncio.gather(*operations, return_exceptions=True)
        if lane.sender is not None:
            await asyncio.gather(lane.sender, return_exceptions=True)
        with lane.frame_lock:
            self._discard_pending_pcm_locked(lane)
            lane.recovery_buffering = False
        lane.clocks.clear()
        lane.onsets.clear()

        source_exception = None
        source_unconfirmed = False
        recognition_exception = None
        recognition_unconfirmed = False
        if source_index is not None:
            source_result = results[source_index]
            if isinstance(source_result, BaseException):
                lane.source_closing = None
                source_exception = source_result
            elif not _capture_released(source_result):
                # An unconfirmed receipt is a retry signal, not a terminal
                # success. Recreate the source-close task on the next call.
                lane.source_closing = None
                # Native helper-parent ownership has a stable, source-level
                # error contract. Preserve that contract on every retry so a
                # second close cannot be misreported as an unrelated ASR
                # retirement failure while the exact parent handles remain
                # unconfirmed.
                if getattr(source_result, "error_code", "") == "helper_parent_handles_close_unconfirmed":
                    source_exception = RuntimeError("SoundCard helper 退出未确认。")
                else:
                    source_unconfirmed = True
            else:
                lane.capture_close_confirmed = True

        if recognition_index is not None:
            recognition_result = results[recognition_index]
            if isinstance(recognition_result, BaseException):
                lane.recognition_closing = None
                recognition_exception = recognition_result
            elif lane.task is not None and getattr(lane.task, "close_confirmed", True) is not True:
                lane.recognition_closing = None
                recognition_unconfirmed = True
            else:
                # A confirmed ASR close has released its transport and socket.
                # Do not retain the closed task on a lane that survives long
                # enough for diagnostics or a later capture transition.
                lane.task = None
            # Keep the closed recognition owner attached to the lane. The
            # caller uses its confirmed receipt for late-send diagnostics, and
            # the retained recognition_closing task remains the idempotent
            # close owner on a later SessionAudio retry.

        # Preserve the original operation ordering. Explicit operation errors
        # win over receipt validation, with source before recognition.
        close_failure = (source_exception or recognition_exception
                         or (CloudAsrError("ASR-CLOSE-UNCONFIRMED") if source_unconfirmed else None)
                         or (CloudAsrError("ASR-CLOSE-UNCONFIRMED") if recognition_unconfirmed else None))
        if close_failure is not None:
            raise close_failure
        lane.close_confirmed = True

