"""Optional fallback adapters used when PyAudioWPatch is unavailable."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from time import monotonic_ns
from uuid import uuid4

import numpy as np

from ..domain import CancellationToken
from .backends import AudioBackendError, _require_native_audio_idle, run_native_audio_operation
from .soundcard_helper import (
    HELPER_FORCE_STOP_GRACE_SECONDS,
    HELPER_GRACEFUL_STOP_SECONDS,
    HELPER_START_TIMEOUT_SECONDS,
    CaptureStopReceipt,
    SoundCardHelperHandle,
    SoundCardHelperStartError,
    SoundCardHelperUnstartedError,
    spawn_soundcard_helper,
    verify_helper_process,
)
from .soundcard_recorder import (
    SoundCardRecorderCleanupError,
    close_soundcard_recorder,
    open_soundcard_recorder,
    read_soundcard_frame,
    skip_invalidated_endpoint,
    soundcard_channels,
    soundcard_com_thread,
)
from .soundcard_recorder import soundcard_failure as _soundcard_failure
from .types import (
    AudioDevice,
    AudioDeviceKind,
    AudioFrame,
    AudioHealth,
    NativeCaptureGap,
    PhysicalCaptureState,
)


class SoundDeviceMicrophoneSource:
    backend_name = "sounddevice"
    kind = AudioDeviceKind.MICROPHONE

    def __init__(self, stream_id: str = "candidate") -> None:
        self.stream_id = stream_id
        self._stream = None
        self._sequence = 0
        self._generation = 0
        self._state_lock = threading.Lock()
        self._stream_stopped = False
        self._stop_task = None

    async def list_devices(self) -> Sequence[AudioDevice]:
        try:
            import sounddevice as sd
        except ImportError:
            return ()
        return await run_native_audio_operation(
            lambda: self._list_devices_sync(sd),
            label="sounddevice 麦克风枚举",
            owner=self,
        )

    @staticmethod
    def _list_devices_sync(sd) -> tuple[AudioDevice, ...]:
        devices = []
        for index, info in enumerate(sd.query_devices()):
            if int(info.get("max_input_channels", 0)) <= 0:
                continue
            devices.append(
                AudioDevice(
                    str(index),
                    str(info.get("name", f"设备 {index}")),
                    AudioDeviceKind.MICROPHONE,
                    SoundDeviceMicrophoneSource.backend_name,
                    int(float(info.get("default_samplerate", 48_000))),
                    min(int(info.get("max_input_channels", 1)), 2),
                )
            )
        return tuple(devices)

    async def health(self) -> AudioHealth:
        try:
            devices = tuple(await self.list_devices())
        except Exception as exc:
            return AudioHealth("unavailable", self.backend_name, str(exc), (), str(exc))
        return AudioHealth(
            "ready" if devices else "unavailable",
            self.backend_name,
            f"已发现 {len(devices)} 个麦克风设备。" if devices else "sounddevice 不可用。",
            devices,
        )

    async def start(
        self, sink: Callable[[AudioFrame], object], cancel: CancellationToken, device_id: str | None = None
    ) -> None:
        del cancel
        if self._stream is not None:
            raise RuntimeError("麦克风流已经启动，拒绝重复打开。")
        generation = self._generation
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("未安装 sounddevice，无法回退采集麦克风。") from exc

        devices = tuple(await self.list_devices())
        if generation != self._generation:
            raise RuntimeError("麦克风流启动已过期。")
        if self._stream is not None:
            raise RuntimeError("麦克风流已经启动，拒绝重复打开。")
        selected = (next((item for item in devices if item.device_id == device_id), None)
                    if device_id else next((item for item in devices if item.is_default),
                                           devices[0] if devices else None))
        if selected is None:
            raise RuntimeError("没有可用的 sounddevice 麦克风。")

        stream = None

        def callback(indata, frames, time_info, status):
            del frames, time_info, status
            if generation != self._generation or stream is None:
                return
            values = np.asarray(indata, dtype=np.float32).copy()
            channels = values.shape[1] if values.ndim == 2 else 1
            with self._state_lock:
                # Stop can revoke frame admission while samples are copied.
                if generation != self._generation or self._stream is not stream:
                    return
                frame = AudioFrame(
                    self.stream_id,
                    self._sequence,
                    values,
                    selected.sample_rate,
                    channels,
                    selected.device_id,
                    monotonic_ns(),
                    datetime.now(UTC),
                )
                self._sequence += 1
            try:
                sink(frame)
            except Exception as error:  # noqa: BLE001 - sounddevice aborts this callback
                with self._state_lock:
                    self._last_error = type(error).__name__
                    if self._stream is stream:
                        self._generation += 1
                return

        stream = sd.InputStream(
            device=int(selected.device_id),
            samplerate=selected.sample_rate,
            dtype="float32",
            channels=selected.channels,
            callback=callback,
        )
        self._stream = stream
        self._stream_stopped = False
        try:
            stream.start()
        except BaseException as start_error:
            with self._state_lock:
                self._generation += 1
            # Startup rollback closes the partially opened stream directly.
            # If close fails, a later stop retries that same cleanup.
            self._stream_stopped = True
            try:
                self._close_stream(stream)
            except BaseException as close_error:
                raise BaseExceptionGroup(
                    "sounddevice 启动失败且关闭报错。", [start_error, close_error],
                ) from None
            raise

    async def stop(self) -> None:
        task = self._stop_task
        if task is None or task.done():
            with self._state_lock:
                self._generation += 1
            stream = self._stream
            if stream is None:
                return
            task = self._stop_task = asyncio.create_task(self._stop_stream(stream))
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        await asyncio.shield(task)

    async def _stop_stream(self, stream) -> None:
        stop_error = None
        if not self._stream_stopped:
            try:
                stream.stop()
                self._stream_stopped = True
            except BaseException as error:
                stop_error = error
        try:
            self._close_stream(stream)
        except BaseException as close_error:
            if stop_error is not None:
                raise BaseExceptionGroup(
                    "sounddevice 停止和关闭均失败。", [stop_error, close_error],
                ) from None
            raise
        if stop_error is not None:
            raise stop_error

    def _close_stream(self, stream) -> None:
        stream.close()
        self._stream = None

    async def close(self):
        """Compatibility alias for the shared audio-source cleanup contract."""

        return await self.stop()


class LoopbackEndpointUnavailable(AudioBackendError):
    """The selected stable loopback endpoint is absent from the native inventory."""


class SoundCardLoopbackSource:
    backend_name = "SoundCard"
    kind = AudioDeviceKind.LOOPBACK
    # SoundCard's Windows helper may stop callbacks when playback stops.
    supports_synthetic_endpoint_silence = True

    def __init__(
        self,
        stream_id: str = "interviewer",
        *,
        use_helper_process: bool | None = None,
        helper_process_factory: Callable[..., SoundCardHelperHandle] | None = None,
    ) -> None:
        self.stream_id = stream_id
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._generation = 0
        self._state_lock = threading.Lock()
        self._last_error = ""
        self._capture_failure = None
        self._use_helper_process = use_helper_process
        self._helper_process_factory = helper_process_factory
        self._helper: SoundCardHelperHandle | None = None
        self._helper_event_thread: threading.Thread | None = None
        self._helper_event_thread_stop = threading.Event()
        self._helper_started = threading.Event()
        self._helper_graceful_closed = threading.Event()
        self._helper_process_exit = threading.Event()
        self._helper_owner_close_confirmed = False
        self._helper_error_code = ""
        self._helper_sink: Callable[[AudioFrame], object] | None = None
        self._helper_device_id = ""
        self._helper_start_generation = 0
        self._helper_stop_requested = False
        self._helper_forced = False
        self._active_capture_generation = 0
        self._last_helper_identity: tuple[int, int] | None = None
        self._accept_frames = False
        self._late_frames_discarded = 0
        self._last_stop_receipt: CaptureStopReceipt | None = None
        # One stop operation owns STOP, process joins and handle disposal.
        # Multiple shutdown callers may await it, but must never race to send
        # two STOP messages or close the same multiprocessing handle twice.
        self._stop_task: asyncio.Task[CaptureStopReceipt] | None = None
        self._ownership_confirmed = True
        self._start_in_progress_generation: int | None = None
        self._soundcard_module_is_native: bool | None = None
        # PyAudioWPatch historically persisted a numeric WASAPI index.  It is
        # not a SoundCard endpoint identity, so it is never reported as the
        # active source after the one-time compatibility selection below.
        self._legacy_selection_migrated = False
        self._in_process_opened = threading.Event()
        self._in_process_recorder_released = True

    @property
    def ownership_confirmed(self) -> bool:
        return bool(self._ownership_confirmed)

    @property
    def last_stop_receipt(self) -> CaptureStopReceipt | None:
        return self._last_stop_receipt

    @property
    def late_frames_discarded(self) -> int:
        return int(self._late_frames_discarded)

    @property
    def capture_state(self) -> PhysicalCaptureState:
        """Read the original open generation and readiness under one lock.

        Device enumeration health is not proof of an active recorder. A dead
        helper reader must revoke readiness even when no further frames arrive.
        This projection neither closes resources nor manufactures a new owner.
        """
        with self._state_lock:
            active = self._active_capture_generation
            if self._last_error or (active and self._helper_process_exit.is_set()):
                return PhysicalCaptureState(
                    active or self._start_in_progress_generation or self._generation, "failed")
            if active and self._accept_frames and not self._stop.is_set():
                return PhysicalCaptureState(active, "ready")
            if self._start_in_progress_generation is not None:
                return PhysicalCaptureState(self._start_in_progress_generation, "starting")
            receipt = self._last_stop_receipt
            return PhysicalCaptureState(receipt.generation if receipt is not None else 0, "stopped")

    @property
    def capture_failure(self) -> dict | None:
        with self._state_lock:
            return self._capture_failure

    @property
    def opened_endpoint(self):
        """Atomic actual-open identity, never the requested/default selector."""
        with self._state_lock:
            if self._active_capture_generation > 0 and self._helper_device_id:
                return self._active_capture_generation, self._helper_device_id
            return None

    @staticmethod
    def _loopback_microphones(sc):
        """Return SoundCard's real Windows loopback capture endpoints.

        ``soundcard`` exposes loopback devices as microphones with
        ``isloopback=True``.  A ``Speaker`` has no ``.loopback()`` method in
        the installed Windows backend; treating it as one made the previous
        fallback thread exit immediately while health still looked usable.
        """

        return tuple(
            microphone
            for microphone in sc.all_microphones(include_loopback=True)
            if bool(getattr(microphone, "isloopback", False))
        )

    async def list_devices(self, *, wait_current=None) -> Sequence[AudioDevice]:
        try:
            import soundcard as sc
        except ImportError:
            self._soundcard_module_is_native = False
            raise AudioBackendError('AUD-ENUM-BACKEND-001') from None
        # ``__file__`` is used only to select the process boundary.  The
        # objects returned by SoundCard are never retained by this coroutine;
        # the bounded worker below converts them to immutable AudioDevice
        # snapshots before the result crosses back to the event loop.
        self._soundcard_module_is_native = bool(getattr(sc, "__file__", ""))
        def enumerate_devices():
            with soundcard_com_thread():
                return self._list_devices_sync(sc)

        options = {"wait_current": wait_current} if wait_current is not None else {}
        return await run_native_audio_operation(
            enumerate_devices,
            label="SoundCard 系统回放枚举",
            owner=self, **options,
        )

    @staticmethod
    def _list_devices_sync(sc) -> tuple[AudioDevice, ...]:
        return SoundCardLoopbackSource._snapshot(sc, SoundCardLoopbackSource._loopback_microphones(sc))

    @staticmethod
    def _snapshot(sc, microphones) -> tuple[AudioDevice, ...]:
        if not microphones:
            return ()
        endpoint_ids = tuple(str(getattr(microphone, "id", "")) for microphone in microphones)
        if any(not endpoint_id.strip() for endpoint_id in endpoint_ids):
            raise RuntimeError("SoundCard 回放端点缺少稳定身份。")
        if len(set(endpoint_ids)) != len(endpoint_ids):
            raise RuntimeError("SoundCard 回放端点身份不明确。")
        default_speaker = sc.default_speaker()
        default_endpoint_id = str(getattr(default_speaker, "id", ""))
        result = []
        for microphone, endpoint_id in zip(microphones, endpoint_ids, strict=True):
            with skip_invalidated_endpoint():
                result.append(AudioDevice(
                    f"soundcard-loopback:{endpoint_id}",
                    str(microphone.name),
                    AudioDeviceKind.LOOPBACK,
                    SoundCardLoopbackSource.backend_name,
                    48_000,
                    min(2, max(1, soundcard_channels(microphone))),
                    # The render endpoint and loopback share a stable ID, unlike names.
                    is_default=bool(default_endpoint_id and endpoint_id == default_endpoint_id),
                ))
        return tuple(result)

    @classmethod
    def _select_snapshot(
        cls, devices: Sequence[AudioDevice], device_id: str | None
    ) -> AudioDevice:
        """Select only from immutable endpoint snapshots.

        This method is deliberately pure.  It must not call SoundCard, inspect
        a native microphone/speaker, or infer an endpoint from a display name
        after the bounded enumeration has returned.
        """

        snapshots = tuple(devices)
        if not snapshots:
            raise LoopbackEndpointUnavailable("没有可用的 SoundCard 回放设备。")
        if any(not isinstance(item, AudioDevice) for item in snapshots):
            raise RuntimeError("SoundCard 回放设备快照无效。")
        endpoint_ids = tuple(item.device_id for item in snapshots)
        if any(
            not isinstance(endpoint_id, str)
            or not endpoint_id.startswith("soundcard-loopback:")
            or not endpoint_id[len("soundcard-loopback:") :].strip()
            or endpoint_id[len("soundcard-loopback:") :]
            != endpoint_id[len("soundcard-loopback:") :].strip()
            for endpoint_id in endpoint_ids
        ):
            raise RuntimeError("SoundCard 回放端点身份无效。")
        if len(set(endpoint_ids)) != len(endpoint_ids):
            raise RuntimeError("SoundCard 回放端点身份不明确。")
        if any(
            item.kind is not AudioDeviceKind.LOOPBACK
            or item.backend != cls.backend_name
            or not isinstance(item.sample_rate, int)
            or item.sample_rate <= 0
            or not isinstance(item.channels, int)
            or item.channels not in (1, 2)
            for item in snapshots
        ):
            raise RuntimeError("SoundCard 回放设备快照参数无效。")

        requested_id = str(device_id or "").strip()
        prefix = "soundcard-loopback:"
        if requested_id.startswith(prefix):
            matches = tuple(item for item in snapshots if item.device_id == requested_id)
            if len(matches) != 1:
                raise LoopbackEndpointUnavailable(
                    "AUDIO-ENDPOINT-CONFIRMATION：已选择的系统回放端点已不可用，请在设置重新确认；不会替换音源。"
                )
            return matches[0]

        # A legacy numeric index cannot prove a WASAPI endpoint identity.
        # Keep the original selection visible for explicit user correction;
        # neither a default flag nor enumeration order can replace consent.
        raise RuntimeError("AUDIO-ENDPOINT-CONFIRMATION：请在设置中确认系统回放端点，不会自动替换音源。")

    @staticmethod
    def _snapshot_endpoint_id(snapshot: AudioDevice) -> str:
        prefix = "soundcard-loopback:"
        if not snapshot.device_id.startswith(prefix):
            raise RuntimeError("SoundCard 回放端点身份无效。")
        endpoint_id = snapshot.device_id[len(prefix) :]
        if not endpoint_id or snapshot.device_id != prefix + endpoint_id:
            raise RuntimeError("SoundCard 回放端点身份无效。")
        return endpoint_id

    def _reserve_start(self) -> int:
        """Reserve a generation before the first await in ``start``.

        Stop can therefore invalidate a start that is waiting for the bounded
        enumeration.  Without this reservation, a stop racing that await could
        return successfully and the late enumeration result could still spawn
        a new helper afterwards.
        """

        if self._stop_task is not None and not self._stop_task.done():
            raise RuntimeError("上一轮 SoundCard 资源尚未收敛，禁止重新打开采集。")
        with self._state_lock:
            if self._helper is not None or self._thread is not None:
                raise RuntimeError("上一轮 SoundCard 回放采集尚未退出，拒绝并发重开。")
            if self._start_in_progress_generation is not None:
                raise RuntimeError("SoundCard 回放采集启动已经在进行。")
            if not self._ownership_confirmed:
                raise RuntimeError("上一轮 SoundCard 资源归属尚未确认释放，禁止重新打开采集。")
            self._generation += 1
            generation = self._generation
            self._start_in_progress_generation = generation
            self._stop = threading.Event()
            self._active_capture_generation = 0
            self._last_helper_identity = None
            self._accept_frames = False
            self._last_stop_receipt = None
            self._late_frames_discarded = 0
            self._helper_sink = None
            self._helper_device_id = ""
            self._helper_start_generation = 0
            self._helper_stop_requested = self._helper_forced = False
            self._helper_error_code = ""
            self._helper_owner_close_confirmed = False
            self._last_error = ""
            self._capture_failure = None
            self._legacy_selection_migrated = False
        # A completed stop receipt is for the previous generation only.  It is
        # safe to detach its completed task once this new reservation exists.
        self._stop_task = None
        return generation

    def _ensure_start_current(self, generation: int, cancel: CancellationToken) -> None:
        if bool(getattr(cancel, "cancelled", False)):
            raise asyncio.CancelledError
        with self._state_lock:
            current = (
                self._generation == generation
                and self._start_in_progress_generation == generation
                and not self._stop.is_set()
                and self._ownership_confirmed
            )
        if not current:
            raise RuntimeError("SoundCard 回放采集启动已取消或过期。")

    def _mark_start_ready(self, generation: int) -> None:
        with self._state_lock:
            if (
                self._generation != generation
                or self._start_in_progress_generation != generation
                or self._stop.is_set()
            ):
                raise RuntimeError("SoundCard 回放采集启动已取消或过期。")
            self._active_capture_generation = generation
            self._accept_frames = True

    async def _abort_start(self, generation: int) -> None:
        """Invalidate a failed start and reap a helper if one was created."""

        with self._state_lock:
            # STOP already owns a retired reservation. Its late inventory or
            # helper acknowledgement has no rights over a successor's handles.
            if self._generation != generation or self._start_in_progress_generation != generation:
                return
            self._start_in_progress_generation = None
            self._accept_frames = False
            self._active_capture_generation = 0
            self._stop.set()
            has_resources = self._helper is not None or self._thread is not None
            if not has_resources:
                self._helper_sink = None
                self._helper_device_id = ""
        if not has_resources or self._last_stop_receipt is not None:
            return

        try:
            # stop() installs and shields the one owned stop before yielding.
            await self.stop()
        except BaseException as exc:
            # Only the original generation may record a late cleanup failure.
            with self._state_lock:
                receipt = self._last_stop_receipt
                if self._generation == generation or (receipt is not None and receipt.generation == generation):
                    self._last_error = self._last_error or type(exc).__name__

    async def health(self) -> AudioHealth:
        try:
            devices = tuple(await self.list_devices())
        except Exception as exc:
            return AudioHealth("unavailable", self.backend_name, str(exc), (), str(exc))
        with self._state_lock:
            last_error = self._last_error
        if last_error:
            return AudioHealth(
                "unavailable",
                self.backend_name,
                "SoundCard 回放采集线程已异常退出。",
                devices,
                last_error,
            )
        return AudioHealth(
            "ready" if devices else "unavailable",
            self.backend_name,
            f"已发现 {len(devices)} 个回放设备。" if devices else "SoundCard 不可用。",
            devices,
        )

    async def start(
        self, sink: Callable[[AudioFrame], object], cancel: CancellationToken,
        device_id: str | None = None, *, wait_current=None,
        select_current: Callable[[tuple[AudioDevice, ...]], str] | None = None,
    ) -> None:
        generation = self._reserve_start()
        try:
            if bool(getattr(cancel, "cancelled", False)):
                raise asyncio.CancelledError

            if select_current is not None:
                if self._use_helper_process is not False or wait_current is not None:
                    raise RuntimeError("Current selection requires the isolated session recorder")
                selected = None
            else:
                devices = await (self.list_devices() if wait_current is None else self.list_devices(wait_current=wait_current))
                if wait_current is not None and not wait_current():
                    raise asyncio.CancelledError
                self._ensure_start_current(generation, cancel)
                selected = self._select_snapshot(devices, device_id)
                self._ensure_start_current(generation, cancel)
                with self._state_lock:
                    self._helper_device_id = selected.device_id
                    self._helper_sink = sink

            # SoundCard normally owns WASAPI/COM in a separate process; an
            # already isolated session worker explicitly selects its thread.
            # A module
            # with no file is the dependency-free synthetic backend used by
            # offline tests; it can explicitly exercise the compatibility
            # worker without crossing a native microphone object boundary.
            use_helper = (
                bool(self._use_helper_process)
                if self._use_helper_process is not None
                else self._soundcard_module_is_native is not False
            )
            self._ensure_start_current(generation, cancel)
            if use_helper:
                await self._start_helper_process(
                    endpoint_id=self._snapshot_endpoint_id(selected),
                    channels=selected.channels,
                    generation=generation,
                )
            else:
                self._start_in_process(
                    selected=selected,
                    sink=sink,
                    stop=self._stop,
                    cancel=cancel,
                    generation=generation,
                    select_current=select_current,
                )
                deadline = asyncio.get_running_loop().time() + HELPER_START_TIMEOUT_SECONDS
                while not self._in_process_opened.is_set():
                    self._ensure_start_current(generation, cancel)
                    if self._last_error or not self._thread.is_alive():
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError("SoundCard recorder open timed out")
                    await asyncio.sleep(0.01)
                if self._last_error == LoopbackEndpointUnavailable.__name__:
                    raise LoopbackEndpointUnavailable("SoundCard recorder open failed: loopback_endpoint_unavailable")
                if self._last_error or not self._in_process_opened.is_set():
                    raise RuntimeError("SoundCard recorder open failed: " + self._last_error)
                self._mark_start_ready(generation)
            self._ensure_start_current(generation, cancel)
            if use_helper:
                # The helper path marks the active generation only after its
                # started event; this final check clears the reservation.
                with self._state_lock:
                    if self._active_capture_generation != generation:
                        raise RuntimeError("SoundCard helper 启动未确认。")
                    self._start_in_progress_generation = None
            else:
                with self._state_lock:
                    self._start_in_progress_generation = None
        except BaseException:
            await self._abort_start(generation)
            raise

    def _start_in_process(
        self,
        *,
        selected: AudioDevice | None,
        sink: Callable[[AudioFrame], object],
        stop: threading.Event,
        cancel: CancellationToken,
        generation: int,
        select_current,
    ) -> None:
        """Capture on one worker thread inside an already isolated process."""

        opened = threading.Event()
        self._in_process_opened = opened

        def active():
            return (not stop.is_set() and not bool(getattr(cancel, "cancelled", False))
                    and generation == self._generation)

        @soundcard_com_thread()
        def worker() -> None:
            try:
                # Native endpoint objects stay with the recorder thread.
                import soundcard as sc

                microphones = self._loopback_microphones(sc)
                device = selected
                if select_current is not None:
                    # Use the recorder's own lookup for the current default
                    # and identity. No native object leaves its owning thread.
                    devices = self._snapshot(sc, microphones)
                    device = self._select_snapshot(devices, select_current(devices))
                    with self._state_lock:
                        if not active():
                            return
                        self._helper_device_id = device.device_id
                endpoint_id = self._snapshot_endpoint_id(device)
                channels = device.channels
                matches = tuple(item for item in microphones if str(item.id) == endpoint_id)
                if not matches:
                    raise LoopbackEndpointUnavailable("loopback_endpoint_unavailable")
                if len(matches) != 1:
                    raise RuntimeError("loopback_endpoint_identity_ambiguous")
                microphone = matches[0]
                # The live snapshot defines this stream's output shape. A
                # later driver change is handled at WASAPI format negotiation.
                if not active():
                    return
                with self._in_process_recorder(microphone, channels, generation, active=active) as recorder:
                    # Opening the native recorder, rather than thread.start(),
                    # grants readiness even when quiet playback has no frames.
                    opened.set()
                    while active():
                        read_started_at_ns = monotonic_ns()
                        samples, discontinuity, capture_qpc, native_gap, native = read_soundcard_frame(recorder, numframes=960)
                        captured_at_ns = monotonic_ns()
                        values = np.asarray(samples, dtype=np.float32)
                        if not active():
                            break
                        frame = AudioFrame(
                            self.stream_id,
                            self._sequence,
                            values.copy(),
                            48_000,
                            channels,
                            device.device_id,
                            captured_at_ns,
                            datetime.now(UTC),
                            capture_generation=generation,
                            read_started_at_monotonic_ns=read_started_at_ns,
                            capture_discontinuity=discontinuity,
                            capture_qpc_bounds_ns=capture_qpc,
                            native_capture_gap=native_gap,
                            has_device_pcm=native,
                        )
                        # STOP can revoke this generation while NumPy copies the samples.
                        with self._state_lock:
                            if not active():
                                break
                        sink(frame)
                        self._sequence += 1
            except Exception as exc:
                # A dead fallback thread otherwise looks like a healthy but
                # silent device. Preserve the safe failure fields without
                # exposing the driver message or endpoint identifier.
                with self._state_lock:
                    if active():
                        self._last_error = type(exc).__name__
                        if self._capture_failure is None:
                            self._capture_failure = _soundcard_failure(exc, "read" if opened.is_set() else "open")
                return

        thread = threading.Thread(target=worker, name="soundcard-loopback-test", daemon=True)
        try:
            thread.start()
        except Exception as error:
            with self._state_lock:
                self._last_error = type(error).__name__
            raise
        # Only a successfully started recorder thread can own native resources.
        self._thread = thread

    @contextmanager
    def _in_process_recorder(self, microphone, channels, generation, *, active=None):
        # Native close confirmation belongs to this recorder even after STOP
        # revokes the generation and suppresses its late callbacks.
        with self._state_lock:
            self._in_process_recorder_released = False
        manager = None
        entered = False
        released = False
        try:
            manager = open_soundcard_recorder(microphone, channels, active=active)
            recorder = manager.__enter__()
            entered = True
            yield recorder
        except BaseException as exc:
            # Keep the first failure even if releasing its recorder also fails.
            released = manager is None and not isinstance(exc, SoundCardRecorderCleanupError)
            with self._state_lock:
                if generation == self._generation and (active is None or active()):
                    self._last_error = type(exc).__name__
                    self._capture_failure = _soundcard_failure(exc, "read" if entered else "open")
            raise
        finally:
            if released or (manager is not None and close_soundcard_recorder(manager, entered=entered)):
                with self._state_lock:
                    self._in_process_recorder_released = True

    async def _start_helper_process(self, *, endpoint_id: str, channels: int, generation: int) -> None:
        factory = self._helper_process_factory or spawn_soundcard_helper
        # Even a failed factory can transfer this generation's exact child.
        self._helper_started.clear()
        self._helper_graceful_closed.clear()
        self._helper_process_exit.clear()
        self._helper_event_thread_stop.clear()
        try:
            handle = factory(
                stream_id=self.stream_id,
                endpoint_id=endpoint_id,
                channels=channels,
                generation=generation,
            )
        except BaseException as exc:
            self._ownership_confirmed = isinstance(exc, SoundCardHelperUnstartedError)
            if isinstance(exc, SoundCardHelperStartError):
                self._helper = exc.handle
                self._helper_start_generation = generation
            with self._state_lock:
                self._last_error = type(exc.__cause__ or exc).__name__
            raise RuntimeError("SoundCard helper 启动失败。") from exc
        if not isinstance(handle, SoundCardHelperHandle):
            self._ownership_confirmed = False
            raise TypeError("SoundCard helper factory 必须返回 SoundCardHelperHandle")
        self._helper = handle
        self._helper_start_generation = generation
        thread = threading.Thread(
            target=self._consume_helper_events,
            name="soundcard-helper-events",
            daemon=True,
        )
        try:
            thread.start()
        except Exception as error:
            with self._state_lock:
                self._last_error = type(error).__name__
            raise
        self._thread = self._helper_event_thread = thread
        started = await asyncio.to_thread(
            self._helper_started.wait,
            HELPER_START_TIMEOUT_SECONDS,
        )
        if not started:
            error_code = self._helper_error_code or "helper_start_timeout"
            # The outer start owner performs the single cleanup operation.  It
            # must remain the owner of the original failure so a timeout is not
            # confused with a parent enumeration timeout.
            raise RuntimeError(f"SoundCard helper 未就绪：{error_code}")
        with self._state_lock:
            if (
                self._generation != generation
                or self._start_in_progress_generation != generation
                or self._stop.is_set()
            ):
                raise RuntimeError("SoundCard helper 启动已取消或过期。")
            self._active_capture_generation = generation
            self._accept_frames = True

    def _consume_helper_events(self, *, buffered_until_ns: int | None = None) -> None:
        handle = self._helper
        if handle is None:
            return
        receiver = handle.event_recv
        try:
            while not self._helper_event_thread_stop.is_set():
                if buffered_until_ns is not None and monotonic_ns() >= buffered_until_ns:
                    break
                try:
                    if not receiver.poll(0.1 if buffered_until_ns is None else 0):
                        process = handle.process
                        if buffered_until_ns is not None or (process is not None and not process.is_alive()):
                            break
                        continue
                    event = receiver.recv()
                except (EOFError, OSError):
                    break
                if not isinstance(event, dict):
                    continue
                kind = str(event.get("type", ""))
                raw_generation = event.get("generation", -1)
                if type(raw_generation) is not int or raw_generation < 0:
                    with self._state_lock:
                        self._last_error = "invalid_helper_generation"
                        self._capture_failure = self._capture_failure or {
                            "backend": "soundcard_helper", "stage": "read",
                            "error_type": "invalid_generation",
                        }
                        self._accept_frames = False
                    break
                event_generation = raw_generation
                if kind == "started":
                    with self._state_lock:
                        current = (
                            event_generation == self._helper_start_generation
                            and event_generation == self._generation
                            and not self._stop.is_set()
                        )
                    if current:
                        self._helper_started.set()
                elif kind == "frame":
                    self._handle_helper_frame(event, event_generation)
                elif kind == "graceful_closed":
                    self._helper_graceful_closed.set()
                    self._helper_owner_close_confirmed = True
                elif kind == "error":
                    code = str(event.get("error_code") or "helper_error")[:64]
                    self._helper_error_code = self._helper_error_code or code
                    with self._state_lock:
                        self._last_error = self._last_error or code
                        failure = event.get("capture_failure")
                        if (event_generation == self._helper_start_generation
                                and self._capture_failure is None and isinstance(failure, dict)):
                            self._capture_failure = failure
                elif kind == "process_exit":
                    self._helper_owner_close_confirmed = bool(
                        event.get("owner_close_confirmed", False)
                    )
                    if event.get("error_code") and not self._helper_error_code:
                        self._helper_error_code = str(event.get("error_code"))[:64]
                    self._helper_process_exit.set()
                    # This is the final event emitted by the child.
                    break
        finally:
            self._helper_process_exit.set()

    def _handle_helper_frame(self, event: dict[str, object], event_generation: int) -> None:
        sink = self._helper_sink

        def current():
            return (self._accept_frames and event_generation == self._active_capture_generation
                    and self._helper_sink is sink)

        with self._state_lock:
            if not current():
                self._late_frames_discarded += 1
                return
            device_id = self._helper_device_id
        if sink is None:
            return
        try:
            sequence = event.get("sequence")
            if sequence is None:
                sequence = self._sequence
            if type(sequence) is not int or sequence < 0:
                raise ValueError("invalid_helper_sequence")
            identity = (event_generation, sequence)
            with self._state_lock:
                if self._last_helper_identity is not None and identity <= self._last_helper_identity:
                    self._late_frames_discarded += 1
                    return
            sample_rate = event.get("sample_rate", 48_000)
            channels = event.get("channels", 1)
            captured_at = event.get("captured_at_monotonic_ns", monotonic_ns())
            if (type(sample_rate) is not int or not 1_000 <= sample_rate <= 768_000
                    or type(channels) is not int or not 1 <= channels <= 32
                    or type(captured_at) is not int or captured_at < 0):
                raise ValueError("invalid_helper_frame_shape")
            discontinuity = event.get("capture_discontinuity", False)
            has_device_pcm = event.get("has_device_pcm", True)
            if type(discontinuity) is not bool or type(has_device_pcm) is not bool:
                raise ValueError("invalid_helper_frame_flags")
            qpc = event.get("capture_qpc_bounds_ns")
            if qpc is not None and (
                not isinstance(qpc, (tuple, list)) or len(qpc) != 2
                or any(type(value) is not int or value < 0 for value in qpc)
                or qpc[0] > qpc[1]
            ):
                raise ValueError("invalid_helper_qpc_bounds")
            native_gap = event.get("native_capture_gap")
            if native_gap is not None and not isinstance(native_gap, NativeCaptureGap):
                raise ValueError("invalid_helper_native_gap")
            values = np.asarray(event.get("samples"), dtype=np.float32)
            if values.ndim not in (1, 2) or values.size == 0 or values.size % channels:
                raise ValueError("invalid_helper_samples_shape")
            if not np.isfinite(values).all():
                raise ValueError("invalid_helper_samples_values")
            frame = AudioFrame(
                self.stream_id,
                sequence,
                values.copy(),
                sample_rate,
                channels,
                device_id,
                captured_at,
                datetime.now(UTC),
                capture_generation=event_generation,
                capture_discontinuity=discontinuity,
                capture_qpc_bounds_ns=None if qpc is None else tuple(qpc),
                native_capture_gap=native_gap,
                has_device_pcm=has_device_pcm,
            )
            with self._state_lock:
                if not current():
                    self._late_frames_discarded += 1
                    return
            sink(frame)
            with self._state_lock:
                if current():
                    self._last_helper_identity = identity
                    self._sequence = max(self._sequence, sequence + 1)
        except Exception as exc:
            with self._state_lock:
                if current():
                    self._last_error = type(exc).__name__
                    self._capture_failure = self._capture_failure or {
                        "backend": "soundcard_helper", "stage": "read",
                        "error_type": type(exc).__name__,
                    }
                    self._accept_frames = False

    async def stop(self) -> CaptureStopReceipt:
        if self._last_stop_receipt is not None:
            receipt = self._last_stop_receipt
            if (receipt.error_code in {"capture_thread_timeout", "native_stop_timeout"}
                    and self._helper is None):
                return self._recheck_in_process_stop(receipt)
            if receipt.parent_handles_closed is False:
                # A wrapper can lose its native handle on failure. Calling it
                # twice cannot turn that first unconfirmed release into proof.
                return receipt
            reader = self._helper_event_thread
            reader_alive = reader is not None and reader.is_alive()
            if self._ownership_confirmed or reader_alive:
                return self._last_stop_receipt
            if reader is None and (not self._helper_start_generation or self._helper is None
                                   or self._helper.process.is_alive()):
                return self._last_stop_receipt
            # Once the original reader has exited, or the child has exited
            # without ever having a reader, recheck under the same stop owner.
            self._last_stop_receipt = None
            if self._stop_task is not None and self._stop_task.done():
                self._stop_task = None
        task = self._stop_task
        if task is None:
            async def owned_stop() -> CaptureStopReceipt:
                if self._helper is not None:
                    return await self._stop_helper_process()
                return await self._stop_in_process()
            task = asyncio.create_task(owned_stop(), name="soundcard-owned-stop")
            self._stop_task = task
        # A caller cancellation must not abandon the exact helper that this
        # source owns.  The receipt/task remains available to the later
        # session shutdown owner.
        return await asyncio.shield(task)

    def _recheck_in_process_stop(self, receipt: CaptureStopReceipt) -> CaptureStopReceipt:
        if receipt.process_exit_confirmed:
            return receipt
        try:
            _require_native_audio_idle(self)
        except RuntimeError:
            return receipt
        with self._state_lock:
            thread = self._thread
            if thread is None and receipt.error_code != "native_stop_timeout":
                return receipt
            if thread is not None and thread.is_alive():
                return receipt
            released = self._in_process_recorder_released
            # Keep the first stop outcome and its generation. The original
            # recorder's thread can supply release proof after the deadline.
            self._last_stop_receipt = replace(
                receipt, process_exit_confirmed=True, owner_close_confirmed=released,
            )
            if released:
                self._ownership_confirmed = True
                self._thread = None
                self._helper_sink = None
                self._helper_device_id = ""
            return self._last_stop_receipt

    async def _stop_in_process(self) -> CaptureStopReceipt:
        started_ns = monotonic_ns()
        with self._state_lock:
            generation = (
                self._active_capture_generation
                or self._start_in_progress_generation
                or self._generation
            )
            self._generation += 1
            self._start_in_progress_generation = None
            self._accept_frames = False
            self._active_capture_generation = 0
            self._stop.set()
        # An unfinished native inventory cannot prevent logical STOP. Keep it
        # associated with this receipt until the original native slot is idle.
        native_failure = None
        try:
            _require_native_audio_idle(self)
        except AudioBackendError as error:
            native_failure = error
        thread = self._thread
        if thread is not None and native_failure is None:
            await asyncio.to_thread(thread.join, HELPER_GRACEFUL_STOP_SECONDS)
        # A failed helper factory without a transferred child is opaque.
        # An empty in-process thread slot cannot prove that child exited.
        helper_unknown = thread is None and not self._ownership_confirmed
        exited = (not helper_unknown and native_failure is None
                  and (thread is None or not thread.is_alive()))
        with self._state_lock:
            confirmed = exited and self._in_process_recorder_released
            self._ownership_confirmed = confirmed
            error_code = ""
            if confirmed:
                self._thread = None
                self._helper_sink = None
                self._helper_device_id = ""
            else:
                error_code = ("helper_spawn_unconfirmed" if helper_unknown else
                              "native_stop_timeout" if native_failure is not None else
                              "capture_recorder_close_unconfirmed" if exited else "capture_thread_timeout")
                self._last_error = self._last_error or error_code
        receipt = CaptureStopReceipt(
            generation=generation,
            helper_pid=0,
            outcome="graceful" if confirmed else "failed",
            owner_close_confirmed=confirmed,
            process_exit_confirmed=exited,
            late_frames_discarded=self._late_frames_discarded,
            elapsed_ms=max(0, round((monotonic_ns() - started_ns) / 1_000_000)),
            error_code=error_code,
            error_message_redacted=error_code,
        )
        self._last_stop_receipt = receipt
        if native_failure is not None:
            raise native_failure
        if helper_unknown:
            raise RuntimeError("SoundCard helper 启动归属未确认。")
        if not exited:
            raise RuntimeError("SoundCard 回放采集线程未在限定时间内退出。")
        return receipt

    async def _stop_helper_process(self) -> CaptureStopReceipt:
        started_ns = monotonic_ns()
        handle = self._helper
        assert handle is not None
        process = handle.process
        pid = int(getattr(process, "pid", 0) or 0)
        event_thread = self._helper_event_thread
        reader_never_started = event_thread is None and self._helper_start_generation != 0
        with self._state_lock:
            generation = (
                self._helper_start_generation
                or self._active_capture_generation
                or self._start_in_progress_generation
                or self._generation
            )
            self._generation += 1
            self._start_in_progress_generation = None
            self._accept_frames = False
            self._active_capture_generation = 0
        error_code = self._helper_error_code
        if handle.unconfirmed_parent_copies:
            error_code = error_code or "helper_parent_handles_close_unconfirmed"
        graceful = False
        process_exit_confirmed = not process.is_alive()
        owner_close_confirmed = False
        if not process_exit_confirmed:
            if not self._helper_stop_requested:
                self._helper_stop_requested = True
                try:
                    handle.control_send.send(
                        {"type": "STOP", "generation": generation, "request_id": uuid4().hex}
                    )
                except (EOFError, OSError) as exc:
                    error_code = error_code or type(exc).__name__

            try:
                await asyncio.to_thread(process.join, HELPER_GRACEFUL_STOP_SECONDS)
            except (AssertionError, OSError) as exc:
                error_code = error_code or type(exc).__name__
            process_exit_confirmed = not process.is_alive()
        if not process_exit_confirmed:
            verified = verify_helper_process(
                pid=pid,
                expected_parent_pid=handle.expected_parent_pid,
                expected_executable=handle.expected_executable,
            )
            if not verified:
                error_code = error_code or "helper_identity_unverified"
            else:
                try:
                    process.terminate()
                    self._helper_forced = True
                except (OSError, AssertionError) as exc:
                    error_code = error_code or type(exc).__name__
                try:
                    await asyncio.to_thread(process.join, HELPER_FORCE_STOP_GRACE_SECONDS)
                except (AssertionError, OSError) as exc:
                    error_code = error_code or type(exc).__name__
                process_exit_confirmed = not process.is_alive()
                if not process_exit_confirmed:
                    # Re-verify the exact same PID before the second-level
                    # operation.  Never use a name-based or broad process kill.
                    verified_again = verify_helper_process(
                        pid=pid,
                        expected_parent_pid=handle.expected_parent_pid,
                        expected_executable=handle.expected_executable,
                    )
                    if verified_again:
                        try:
                            kill = getattr(process, "kill", process.terminate)
                            kill()
                            self._helper_forced = True
                            await asyncio.to_thread(
                                process.join,
                                HELPER_FORCE_STOP_GRACE_SECONDS,
                            )
                        except (OSError, AssertionError) as exc:
                            error_code = error_code or type(exc).__name__
                    else:
                        error_code = error_code or "helper_identity_unverified"
                    process_exit_confirmed = not process.is_alive()

        # A dead child can leave graceful_closed/process_exit queued in the
        # pipe while the parent reader is not scheduled yet.  Let the reader
        # drain those receipts before setting its stop flag; otherwise a clean
        # child exit can be misreported as an unconfirmed stop under load.
        # The process object remains the authoritative PID proof, while the
        # reader's exit proves its parent-side pipe ownership was released.
        reader_exit_confirmed = event_thread is None
        forced = self._helper_forced
        if reader_never_started and process_exit_confirmed and not handle.unconfirmed_parent_copies:
            # No reader owns the pipe. After the exact child exits, only
            # buffered events can remain and this stop owner may drain them.
            try:
                await asyncio.to_thread(
                    self._consume_helper_events, buffered_until_ns=monotonic_ns() + 500_000_000,
                )
            except Exception as error:
                # A failed read cannot supply recorder-close proof or prevent
                # closing the parent's endpoints after the child exits.
                error_code = error_code or type(error).__name__
        if event_thread is not None and process_exit_confirmed:
            await asyncio.to_thread(event_thread.join, 0.5)
            if event_thread.is_alive():
                self._helper_event_thread_stop.set()
                await asyncio.to_thread(event_thread.join, 0.25)
            reader_exit_confirmed = not event_thread.is_alive()
        # Recorder failure may arrive while this stop is joining the original
        # reader. Its first code stays independent from resource observations.
        error_code = self._helper_error_code or error_code
        if self._helper_graceful_closed.is_set() and process_exit_confirmed:
            graceful = True
            owner_close_confirmed = True
        owner_close_confirmed = (
            owner_close_confirmed or self._helper_owner_close_confirmed
        ) if reader_exit_confirmed else False
        if not reader_exit_confirmed:
            # Keep both the helper handle and the live reader reference under
            # ownership.  Clearing either one would let a later start race a
            # still-live reader and would falsely turn forced containment into
            # a clean/graceful stop.
            error_code = error_code or "helper_event_reader_exit_unconfirmed"
            outcome = "failed"
        elif graceful:
            outcome = "graceful"
        elif forced and process_exit_confirmed:
            outcome = "forced_process_containment"
        else:
            outcome = "failed"
        if outcome == "graceful" and error_code:
            outcome = "failed"
        if not process_exit_confirmed:
            error_code = error_code or "helper_process_exit_unconfirmed"
        elif reader_exit_confirmed and not (owner_close_confirmed or forced):
            error_code = error_code or "helper_owner_close_unconfirmed"
        capture_released = (
            reader_exit_confirmed
            and process_exit_confirmed
            and (graceful or forced or owner_close_confirmed)
        )
        parent_handles_closed = None
        unconfirmed_parent_handles = ()
        # The reader and child alone govern whether the parent owns these
        # handles exclusively. A missing recorder receipt must not leak them.
        if process_exit_confirmed and reader_exit_confirmed:
            unconfirmed_parent_handles = self._close_helper_handle(handle)
            parent_handles_closed = not unconfirmed_parent_handles
            if not parent_handles_closed:
                error_code = error_code or "helper_parent_handles_close_unconfirmed"
                outcome = "failed"
        # Abnormal or forced exit can release the recorder. A successor also
        # needs proof that this parent retired its own handles.
        self._ownership_confirmed = capture_released and parent_handles_closed is True
        receipt = CaptureStopReceipt(
            generation=generation,
            helper_pid=pid,
            outcome=outcome,
            owner_close_confirmed=owner_close_confirmed,
            process_exit_confirmed=process_exit_confirmed,
            late_frames_discarded=self._late_frames_discarded,
            elapsed_ms=max(0, round((monotonic_ns() - started_ns) / 1_000_000)),
            error_code=error_code,
            error_message_redacted="" if not error_code else error_code,
            parent_handles_closed=parent_handles_closed,
            reader_exit_confirmed=reader_exit_confirmed,
            forced=forced,
            unconfirmed_parent_handles=unconfirmed_parent_handles,
        )
        self._last_stop_receipt = receipt
        if outcome == "failed":
            raise RuntimeError("SoundCard helper 退出未确认。")
        return receipt

    def _close_helper_handle(self, handle: SoundCardHelperHandle) -> tuple[str, ...]:
        # The original stop has already proved the reader and child exited.
        self._helper_event_thread_stop.set()
        unconfirmed = ["spawn_copies"] if handle.unconfirmed_parent_copies else []
        for name, resource in (("control_send", handle.control_send),
                               ("event_recv", handle.event_recv), ("process", handle.process)):
            try:
                resource.close()
            except Exception:
                unconfirmed.append(name)
        if unconfirmed:
            return tuple(unconfirmed)
        self._helper = None
        self._helper_event_thread = None
        self._thread = None
        self._helper_sink = None
        self._helper_device_id = ""
        self._helper_start_generation = 0
        return ()

    async def close(self) -> CaptureStopReceipt:
        """Match the AudioSource close contract and release the capture thread."""

        return await self.stop()
