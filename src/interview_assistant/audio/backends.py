"""PyAudioWPatch WASAPI input and loopback adapter.

The adapter is optional and never starts a stream during import.  A caller must
select a device and pass a sink explicitly, which keeps microphone/loopback
capture visible and testable.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from time import monotonic_ns
from typing import TypeVar

import numpy as np

from ..domain import CancellationToken
from .types import AudioDevice, AudioDeviceKind, AudioFrame, AudioHealth


class AudioBackendError(RuntimeError):
    pass


_NativeResult = TypeVar("_NativeResult")
NATIVE_AUDIO_OPERATION_TIMEOUT_SECONDS = 5.0
_native_audio_lock = threading.Lock()
_native_audio_owner = None


class _NativeAudioOperation:
    """Strong process-wide ownership survives a timed-out/cancelled waiter."""

    def __init__(self, owner, thread, future):
        self.owner = owner
        self.thread = thread
        self.future = future


def native_audio_operation_active() -> bool:
    """Query physical release rather than the lifetime of an async waiter."""
    with _native_audio_lock:
        active = _native_audio_owner
        return active is not None and active.thread.is_alive()


def _require_native_audio_idle(owner) -> None:
    with _native_audio_lock:
        active = _native_audio_owner
        if active is not None and active.owner is owner and active.thread.is_alive():
            raise AudioBackendError('音频原生操作仍未退出，资源释放未确认。')


async def run_native_audio_operation(
    operation: Callable[[], _NativeResult],
    *,
    timeout_seconds: float = NATIVE_AUDIO_OPERATION_TIMEOUT_SECONDS,
    label: str = "音频原生操作",
    owner: object | None = None,
    wait_current: Callable[[], bool] | None = None,
) -> _NativeResult:
    """Run a possibly blocking audio-driver call outside the Qt event loop.

    PyAudioWPatch, sounddevice and SoundCard ultimately call native Windows
    audio APIs. Some disconnected/disabled endpoints have been observed to
    block inside those calls instead of raising. ``asyncio.to_thread`` would
    leave a non-daemon executor worker behind after a timeout, so use one
    process-wide capacity-one worker. Timeout only ends this waiter. Late
    results cannot complete a cancelled waiter or borrow a successor's Future.
    A live lane transition may wait for the exact thread to exit under its
    existing deadline. Its callback fences that wait and the native admission.
    """

    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[_NativeResult] = loop.create_future()

    def resolve(value: _NativeResult | None = None, error: BaseException | None = None) -> None:
        if result_future.done():
            return
        if error is not None:
            result_future.set_exception(error)
        else:
            result_future.set_result(value)  # type: ignore[arg-type]

    def worker() -> None:
        try:
            value = operation()
        except BaseException as exc:  # native wrappers can raise non-Exception errors
            try:
                loop.call_soon_threadsafe(resolve, None, exc)
            except RuntimeError:
                return
        else:
            try:
                loop.call_soon_threadsafe(resolve, value, None)
            except RuntimeError:
                return

    thread = threading.Thread(
        target=worker,
        name="audio-native-probe",
        daemon=True,
    )
    global _native_audio_owner
    while True:
        if wait_current is not None and not wait_current():
            raise asyncio.CancelledError
        with _native_audio_lock:
            previous = _native_audio_owner
            if previous is None or not previous.thread.is_alive():
                _native_audio_owner = _NativeAudioOperation(owner, thread, result_future)
                thread.start()
                break
        if wait_current is None:
            raise AudioBackendError('音频原生操作仍未退出，拒绝后继探测。')
        # A cancelled future or a returned enumeration result does not prove
        # that its original native thread has actually left the slot.
        await asyncio.sleep(0.01)
    try:
        result = await asyncio.wait_for(
            result_future,
            timeout=max(0.5, float(timeout_seconds)),
        )
        return result
    except TimeoutError as exc:
        raise AudioBackendError(
            f"{label}超过 {max(0.5, float(timeout_seconds)):.1f} 秒，已停止等待。"
        ) from exc
    finally:
        # The result/error callback can run just before the worker's final
        # return. Join only a completed operation; a timed-out/cancelled
        # native call remains strongly owned without extending its deadline.
        if result_future.done() and not result_future.cancelled():
            await asyncio.to_thread(thread.join, 0.1)


class PyAudioWindowsSource:
    """Own each PortAudio stream through confirmed close. Sinks must return promptly."""

    backend_name = "PyAudioWPatch/WASAPI"

    def __init__(self, kind: AudioDeviceKind, stream_id: str | None = None) -> None:
        self.kind = kind
        self.stream_id = stream_id or kind.value
        self._audio = None
        self._pyaudio_module = None
        self._stream = None
        self._sink: Callable[[AudioFrame], object] | None = None
        self._sequence = 0
        self._device_id = ""
        self._last_error = ""
        self._generation = 0
        self._state_lock = threading.Lock()
        self._starting = False
        self._stop_task = None
        self._close_task = None
        self._close_waiting_for_stream = False
        self._terminate_error: BaseException | None = None

    def _ensure_audio(self):
        if self._close_task is not None:
            raise AudioBackendError('音频源已进入关闭，拒绝迟到初始化。')
        if self._audio is not None:
            if self._terminate_error is not None:
                raise AudioBackendError('音频实例释放未确认，禁止复用。') from self._terminate_error
            return self._audio
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:  # pragma: no cover - exercised on minimal installs
            raise AudioBackendError("未安装 PyAudioWPatch。") from exc
        self._pyaudio_module = pyaudio
        generation = self._generation
        audio = pyaudio.PyAudio()
        self._audio = audio
        if generation != self._generation:
            # Construction may return after the original waiter timed out or
            # close fenced this source. Keep the handle if cleanup fails.
            self._terminate_audio(audio)
            raise AudioBackendError('音频设备初始化已过期。')
        return self._audio

    async def list_devices(self) -> Sequence[AudioDevice]:
        if self._close_task is not None:
            raise AudioBackendError('音频源已进入关闭，拒绝后继枚举。')
        return await run_native_audio_operation(
            self._list_devices,
            label=f"{self._kind_label()}设备枚举",
            owner=self,
        )

    def _list_devices(self) -> tuple[AudioDevice, ...]:
        try:
            audio = self._ensure_audio()
            wasapi = audio.get_host_api_info_by_type(self._pyaudio_module.paWASAPI)
            default_index = (
                wasapi.get("defaultInputDevice")
                if self.kind is AudioDeviceKind.MICROPHONE
                else wasapi.get("defaultOutputDevice")
            )
            devices: list[AudioDevice] = []
            for index in range(audio.get_device_count()):
                info = audio.get_device_info_by_index(index)
                if int(info.get("hostApi", -1)) != int(wasapi.get("index", -2)):
                    continue
                is_loopback = bool(info.get("isLoopbackDevice")) or "[loopback]" in str(
                    info.get("name", "")
                ).lower()
                if self.kind is AudioDeviceKind.LOOPBACK and not is_loopback:
                    continue
                if self.kind is AudioDeviceKind.MICROPHONE and (
                    is_loopback or int(info.get("maxInputChannels", 0)) <= 0
                ):
                    continue
                channels = int(info.get("maxInputChannels", 1))
                if channels <= 0:
                    continue
                devices.append(
                    AudioDevice(
                        device_id=str(index),
                        name=str(info.get("name", f"设备 {index}")),
                        kind=self.kind,
                        backend=self.backend_name,
                        sample_rate=int(float(info.get("defaultSampleRate", 48_000))),
                        channels=min(channels, 2),
                        is_default=index == default_index,
                        host_api="WASAPI",
                    )
                )
            return tuple(devices)
        except Exception as exc:
            self._last_error = str(exc)
            raise AudioBackendError(f"WASAPI 设备枚举失败：{exc}") from exc

    async def health(self) -> AudioHealth:
        try:
            devices = tuple(await self.list_devices())
        except Exception as exc:
            return AudioHealth("unavailable", self.backend_name, str(exc), (), str(exc))
        if not devices:
            return AudioHealth("degraded", self.backend_name, "没有可用的输入设备。", ())
        return AudioHealth("ready", self.backend_name, f"已发现 {len(devices)} 个设备。", devices)

    async def start(
        self,
        sink: Callable[[AudioFrame], object],
        cancel: CancellationToken,
        device_id: str | None = None,
    ) -> None:
        del cancel  # The stream is stopped explicitly by stop(); callbacks stay tiny.
        if self._starting or self._close_task is not None:
            raise AudioBackendError("音频流已经启动。")
        _require_native_audio_idle(self)
        if self._stream is not None:
            if self._sink is None:
                raise AudioBackendError('上一音频流关闭未确认，禁止重开。')
            raise AudioBackendError("音频流已经启动。")
        if self._stop_task is not None:
            if not self._stop_task.done() or self._stop_task.cancelled():
                raise AudioBackendError('上一音频关闭仍未确认。')
            error = self._stop_task.exception()
            if error is not None:
                raise AudioBackendError('上一音频关闭失败，禁止重开。') from error
            self._stop_task = None
        self._starting = True
        with self._state_lock:
            self._generation += 1
            attempt_generation = self._generation
        started = False
        try:
            devices = await run_native_audio_operation(
                self._list_devices,
                label=f"{self._kind_label()}设备枚举",
                owner=self,
            )
            if attempt_generation != self._generation:
                raise AudioBackendError("音频设备启动已过期。")
            candidates = self._start_candidates(devices, device_id)
            requested_id = str(device_id or "").strip()
            failures: list[str] = []
            last_exception: Exception | None = None
            for selected in candidates:
                try:
                    await run_native_audio_operation(
                        lambda selected=selected, attempt_generation=attempt_generation: self._open_selected_stream(
                            selected, sink, attempt_generation
                        ),
                        label=f"{self._kind_label()}设备打开",
                        owner=self,
                    )
                    if attempt_generation != self._generation or self._stream is None:
                        raise AudioBackendError("音频设备启动已过期。")
                    started = True
                    return
                except Exception as exc:
                    # Enumeration only proves that a logical endpoint exists.  A
                    # real PortAudio open is the authoritative usability probe;
                    # retry the remaining default candidates rather than silently
                    # treating a stale/disconnected device as capture-ready.
                    if attempt_generation != self._generation:
                        raise AudioBackendError("音频设备启动已过期。") from exc
                    last_exception = exc
                    self._last_error = str(exc)
                    if self._stream is not None:
                        raise AudioBackendError('原音频流关闭未确认，禁止打开后继设备。') from exc
                    failures.append(
                        f"ID={selected.device_id}（{selected.name}）：{self._short_error(exc)}"
                    )
                    with self._state_lock:
                        self._generation += 1
                        attempt_generation = self._generation

            attempted = "；".join(failures) or "没有可供探测的设备。"
            if requested_id:
                prefix = f"已选择的{self._kind_label()}设备 ID={requested_id} 无法启动"
            else:
                prefix = f"默认{self._kind_label()}设备及其回退候选均无法启动"
            raise AudioBackendError(
                f"{prefix}。已实际探测：{attempted}。"
                "请刷新设备列表，确认设备未断开/未被系统禁用，并在设置中显式选择可用设备后重试。"
            ) from last_exception
        finally:
            self._starting = False
            with self._state_lock:
                if not started and attempt_generation == self._generation:
                    # A native open can return after the start waiter ends.
                    self._generation += 1
                    self._sink = None

    def _start_candidates(
        self, devices: Sequence[AudioDevice], device_id: str | None
    ) -> tuple[AudioDevice, ...]:
        """Return an explicit device or a default-first, probeable candidate list.

        An empty setting deliberately does *not* mean that the first enumerated
        endpoint is known-good.  It means that the current WASAPI default is
        tried first and every other currently enumerated candidate is tried in
        a deterministic order.  An explicit stale ID is never silently mapped
        to a different physical device.
        """

        requested_id = str(device_id or "").strip()
        if requested_id:
            selected = next((item for item in devices if item.device_id == requested_id), None)
            if selected is not None:
                return (selected,)
            available = self._describe_devices(devices)
            raise AudioBackendError(
                f"已选择的{self._kind_label()}设备 ID={requested_id} 不在当前 WASAPI 列表中。"
                f"当前候选：{available}。请刷新设备列表后重新选择。"
            )

        defaults = [item for item in devices if item.is_default]
        remaining = [item for item in devices if not item.is_default]
        candidates = tuple([*defaults, *remaining])
        if candidates:
            return candidates
        raise AudioBackendError("没有可用的 WASAPI 输入或回放设备。")

    def _kind_label(self) -> str:
        return "麦克风" if self.kind is AudioDeviceKind.MICROPHONE else "系统回放"

    @staticmethod
    def _describe_devices(devices: Sequence[AudioDevice]) -> str:
        if not devices:
            return "无"
        return "；".join(
            f"ID={item.device_id}（{item.name}{'，默认' if item.is_default else ''}）"
            for item in devices
        )

    @staticmethod
    def _short_error(exc: Exception) -> str:
        text = " ".join(str(exc).split())
        return text[:180] + ("…" if len(text) > 180 else "")

    def _open_selected_stream(
        self, selected: AudioDevice, sink: Callable[[AudioFrame], object], generation: int
    ) -> None:
        """Open one candidate and clean up any partially opened native stream."""

        if generation != self._generation:
            raise AudioBackendError("音频设备启动已过期。")
        if self._stream is not None:
            raise AudioBackendError('原音频流关闭未确认，禁止打开后继设备。')
        audio = self._ensure_audio()
        pyaudio_module = self._pyaudio_module
        if pyaudio_module is None:  # Defensive guard for a failed lazy import.
            raise AudioBackendError("PyAudioWPatch 初始化未完成。")
        stream = None
        frame_count = max(160, round(selected.sample_rate * 0.02))

        def callback(in_data, count, time_info, status):
            del count, time_info, status
            if generation != self._generation or self._sink is not sink:
                return (None, pyaudio_module.paContinue)
            values = np.frombuffer(in_data, dtype=np.float32).copy()
            with self._state_lock:
                # Stop may revoke this stream while the frame is being copied.
                if generation != self._generation or self._stream is not stream or self._sink is not sink:
                    return (None, pyaudio_module.paContinue)
                frame = AudioFrame(
                    stream_id=self.stream_id,
                    sequence=self._sequence,
                    samples=values,
                    sample_rate=selected.sample_rate,
                    channels=selected.channels,
                    device_id=selected.device_id,
                    captured_at_monotonic_ns=monotonic_ns(),
                    wall_time_utc=datetime.now(UTC),
                )
                self._sequence += 1
            # PortAudio owns completion of an admitted callback. Holding the
            # state lock during the sink would block stop before its timeout.
            try:
                sink(frame)
            except Exception as error:  # noqa: BLE001 - callback must report and abort
                with self._state_lock:
                    self._last_error = type(error).__name__
                    if self._stream is stream and self._sink is sink:
                        self._generation += 1
                        self._sink = None
                return (None, pyaudio_module.paAbort)
            return (None, pyaudio_module.paContinue)

        # The default auto-start can fail before PortAudio returns the handle.
        stream = audio.open(
            format=pyaudio_module.paFloat32,
            channels=selected.channels,
            rate=selected.sample_rate,
            input=True,
            input_device_index=int(selected.device_id),
            frames_per_buffer=frame_count,
            stream_callback=callback,
            start=False,
        )
        with self._state_lock:
            self._stream = stream
        try:
            if generation != self._generation:
                raise AudioBackendError("音频设备启动已过期。")
            stream.start_stream()
            with self._state_lock:
                if generation != self._generation:
                    raise AudioBackendError("音频设备启动已过期。")
                self._sink = sink
                self._device_id = selected.device_id
        except BaseException as start_error:
            try:
                self._release_owned_stream(stream)
            except BaseException as cleanup_error:
                raise BaseExceptionGroup(
                    'PyAudio 启动失败且收尾报错。', [start_error, cleanup_error],
                ) from None
            raise

    async def stop(self) -> None:
        """Revoke frame admission and wait for the original stream to close."""
        task = self._stop_task
        if task is None or (
            task.done() and (task.cancelled() or task.exception() is not None)
            and self._native_release_can_retry()
        ):
            with self._state_lock:
                self._generation += 1
                self._sink = None
                self._sequence = 0
                self._device_id = ""
            task = self._stop_task = asyncio.create_task(self._stop_owned())
        await asyncio.shield(task)

    def _native_release_can_retry(self) -> bool:
        try:
            _require_native_audio_idle(self)
        except AudioBackendError:
            return False  # Keep the previous result while the original native owner runs.
        return True

    async def _stop_owned(self) -> None:
        _require_native_audio_idle(self)
        stream = self._stream
        if stream is not None:
            await run_native_audio_operation(
                lambda: self._release_owned_stream(stream),
                timeout_seconds=2.0,
                label="PyAudio 流关闭",
                owner=self,
            )

    def _release_owned_stream(self, stream) -> None:
        stop_error = None
        try:
            stream.stop_stream()
        except BaseException as error:
            stop_error = error
        try:
            stream.close()
        except BaseException as close_error:
            if stop_error is not None:
                raise BaseExceptionGroup('PyAudio 停止和关闭均失败。', [stop_error, close_error]) from None
            raise
        # The original worker can confirm this close after its waiter times
        # out. A retry can then observe release without closing twice.
        with self._state_lock:
            if self._stream is stream:
                self._stream = None
        if stop_error is not None:
            raise stop_error

    async def close(self) -> None:
        task = self._close_task
        if task is None or (
            task.done()
            and (self._close_waiting_for_stream or self._stream is not None
                 or (self._audio is not None and self._terminate_error is None))
            and self._native_release_can_retry()
        ):
            task = self._close_task = asyncio.create_task(self._close_owned())
        await asyncio.shield(task)

    async def _close_owned(self) -> None:
        self._close_waiting_for_stream = False
        failures = []
        try:
            await self.stop()
        except BaseException as error:
            if self._stream is not None:
                # PortAudio.terminate() closes its registered streams itself.
                # Keep retries with the original stream owner until release.
                self._close_waiting_for_stream = True
                raise
            failures.append(error)
        try:
            _require_native_audio_idle(self)
            audio = self._audio
            if self._terminate_error is not None:
                raise self._terminate_error
            if audio is not None:
                await run_native_audio_operation(
                    lambda: self._terminate_audio(audio), timeout_seconds=2.0,
                    label="PyAudio 资源释放", owner=self,
                )
        except BaseException as error:
            self._last_error = type(error).__name__
            failures.append(error)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise BaseExceptionGroup('PyAudio 资源释放未确认。', failures)

    def _terminate_audio(self, audio) -> None:
        # The capacity-one worker fences retries until it records the final
        # result, including when its original waiting task has timed out.
        try:
            audio.terminate()
        except BaseException as error:
            self._terminate_error = error
            raise
        self._audio = None
        self._pyaudio_module = None


def audio_backend_health() -> AudioHealth:
    """Synchronous probe used by setup/benchmark scripts."""

    try:
        source = PyAudioWindowsSource(AudioDeviceKind.MICROPHONE)
        try:
            devices = source._list_devices()
        finally:
            if source._audio is not None:
                try:
                    source._audio.terminate()
                except Exception as error:
                    raise AudioBackendError("WASAPI 设备枚举后资源释放未确认。") from error
                source._audio = None
        return AudioHealth("ready" if devices else "degraded", source.backend_name, "设备枚举完成。", devices)
    except AudioBackendError as exc:
        return AudioHealth("unavailable", PyAudioWindowsSource.backend_name, str(exc), (), str(exc))
