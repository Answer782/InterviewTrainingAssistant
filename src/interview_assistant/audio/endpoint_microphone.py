"""Explicit Windows capture-endpoint adapter; no device access during import.

Endpoint IDs identify Windows endpoints, not hardware across driver reinstalls.
Native-rate drivers are converted to the same 48 kHz capture contract.
"""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime

import numpy as np

from .backends import _require_native_audio_idle, run_native_audio_operation
from .soundcard_recorder import (
    SoundCardRecorderCleanupError,
    close_soundcard_recorder,
    open_soundcard_recorder,
    read_soundcard_frame,
    skip_invalidated_endpoint,
    soundcard_channels,
    soundcard_com_thread,
    soundcard_failure,
)
from .types import AudioDevice, AudioDeviceKind, AudioFrame, AudioHealth, PhysicalCaptureState


class EndpointIdentityError(RuntimeError):
    pass


class MicrophoneEndpointUnavailable(EndpointIdentityError):
    """The exact microphone disappeared before its recorder could open."""


class EndpointCleanupError(RuntimeError):
    pass


class SoundCardEndpointMicrophoneSource:
    kind = AudioDeviceKind.MICROPHONE
    backend_name = "CoreAudioEndpoint"
    PREFIX = "wasapi-mic:"
    ID_PREFIX = PREFIX

    def __init__(self, stream_id="candidate", *, soundcard=None,
                 start_timeout=10.0, stop_timeout=3.0,
                 retry_delays=(1.0, 2.0, 4.0, 8.0, 15.0)):
        if start_timeout <= 0 or stop_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        if not retry_delays or any(delay <= 0 for delay in retry_delays):
            raise ValueError("Retry delays must be positive")
        self.stream_id = stream_id
        self._sc = soundcard
        self._start_timeout = start_timeout
        self._stop_timeout = stop_timeout
        self._retry_delays = tuple(retry_delays)
        self._lock = threading.RLock()
        self._thread = None
        self._stop = threading.Event()
        self._opened = threading.Event()
        self._generation = 0
        self._capture_generation = 0
        self._state = "stopped"
        self._error = ""
        self._capture_failure = None
        self._release_failed = False

    @property
    def state_code(self):
        with self._lock:
            return self._state

    @property
    def capture_generation(self):
        with self._lock:
            return self._capture_generation

    @property
    def capture_state(self) -> PhysicalCaptureState:
        with self._lock:
            state = "starting" if self._state == "reconnecting" else self._state
            return PhysicalCaptureState(self._capture_generation, state)

    @property
    def last_error_code(self):
        with self._lock:
            return self._error

    @property
    def capture_failure(self) -> dict | None:
        with self._lock:
            return self._capture_failure

    def _module(self):
        if self._sc is None:
            import soundcard
            self._sc = soundcard
        return self._sc

    @classmethod
    def _endpoint_id(cls, device_id):
        if not isinstance(device_id, str) or not device_id.startswith(cls.ID_PREFIX):
            raise EndpointIdentityError("An explicitly confirmed endpoint ID is required")
        endpoint = device_id[len(cls.ID_PREFIX):]
        if not endpoint.strip() or endpoint.isdecimal() or endpoint != endpoint.strip():
            raise EndpointIdentityError("Invalid endpoint identity")
        return endpoint

    def _microphones(self):
        return tuple(self._module().all_microphones(include_loopback=False))

    @staticmethod
    def _channels(microphone):
        if getattr(microphone, "isloopback", False):
            raise EndpointIdentityError("Capture endpoint required")
        channels = min(2, soundcard_channels(microphone))
        if channels < 1:
            raise EndpointIdentityError("No capture channels")
        return channels

    def _snapshot(self, microphones):
        if not microphones:
            return ()
        ids = [mic.id for mic in microphones]
        if len(set(ids)) != len(ids):
            raise EndpointIdentityError("Ambiguous endpoint identity")
        default = self._module().default_microphone()
        default_endpoint_id = getattr(default, "id", None)
        result = []
        for mic in microphones:
            identity = self.ID_PREFIX + mic.id
            self._endpoint_id(identity)
            with skip_invalidated_endpoint():
                result.append(AudioDevice(identity, mic.name, self.kind,
                                          self.backend_name, 48_000,
                                          self._channels(mic),
                                          is_default=(mic.id == default_endpoint_id),
                                          host_api="WASAPI"))
        return tuple(result)

    async def list_devices(self, *, bounded=False, wait_current=None):
        def enumerate_devices():
            # SoundCard initializes COM itself on its very first import.
            # The apartment needs to be explicit on subsequent worker calls.
            self._module()
            with soundcard_com_thread():
                return self._snapshot(self._microphones())

        if bounded:
            # The desktop reappearance check owns no recorder and must never
            # leave a native call in asyncio's default executor on exit.
            return await run_native_audio_operation(
                enumerate_devices, label="麦克风端点枚举", owner=self, wait_current=wait_current,
            )
        return await asyncio.to_thread(enumerate_devices)

    async def health(self):
        # Never infer capture readiness from enumeration or from signal energy.
        with self._lock:
            state, error = self._state, self._error
        status = "ready" if state == "ready" else (
            "degraded" if state in ("starting", "reconnecting") else "unavailable")
        return AudioHealth(status, self.backend_name, state, (), error)

    @contextmanager
    def _recorder(self, mic, channels, active):
        manager = None
        entered = False
        try:
            # The native queue can absorb scheduling delays without changing the 20 ms reads.
            # Shared WASAPI capacity for delayed reads. The 20 ms application
            # read size and the native device period stay independent.
            manager = open_soundcard_recorder(mic, channels, blocksize=36_000, active=active)
            recorder = manager.__enter__()
            entered = True
            yield recorder
        except BaseException as exc:
            # Preserve the first failure before this recorder's close can fail.
            cleanup_failed = isinstance(exc, SoundCardRecorderCleanupError)
            with self._lock:
                if cleanup_failed:
                    self._release_failed = True
                if active():
                    if self._capture_failure is None:
                        self._capture_failure = soundcard_failure(exc, "read" if entered else "open")
                    if entered:
                        self._state, self._error = "reconnecting", type(exc).__name__
            if cleanup_failed:
                raise EndpointCleanupError("Recorder initialization cleanup failed") from exc
            raise
        finally:
            try:
                if manager is not None:
                    close_soundcard_recorder(manager, entered=entered)
            except BaseException as exc:
                # Unknown native ownership cannot be resolved by another open.
                with self._lock:
                    self._release_failed = True
                raise EndpointCleanupError("Recorder release failed") from exc

    async def start(self, sink, cancel, device_id=None, *, recognition_boundary=lambda: 0, select_current=None):
        endpoint = self._endpoint_id(device_id) if select_current is None else None
        with self._lock:
            # Even an exited thread remains owned until stop/close acknowledges it.
            if self._thread is not None:
                raise RuntimeError("Previous capture worker is still owned")
            if cancel.cancelled:
                raise RuntimeError("Capture already cancelled")
            self._generation += 1
            generation = self._generation
            stop, opened = threading.Event(), threading.Event()
            self._stop, self._opened = stop, opened
            self._state, self._error = "starting", ""
            thread = threading.Thread(
                target=self._worker,
                args=(sink, cancel, endpoint, device_id, generation, stop, opened, recognition_boundary, select_current),
                name="coreaudio-endpoint-microphone", daemon=True)
            self._thread = thread
            try:
                thread.start()
            except BaseException as exc:
                self._thread = None
                self._state, self._error = "failed", type(exc).__name__
                raise
        deadline = time.monotonic() + self._start_timeout
        try:
            while True:
                with self._lock:
                    if stop.is_set() or cancel.cancelled or generation != self._generation:
                        raise RuntimeError("Capture start interrupted")
                    if opened.is_set():
                        return
                    if self._state == "failed":
                        if self._error == MicrophoneEndpointUnavailable.__name__:
                            raise MicrophoneEndpointUnavailable("Confirmed microphone endpoint absent")
                        if self._error == EndpointIdentityError.__name__:
                            raise EndpointIdentityError("Confirmed microphone identity is invalid or ambiguous")
                        raise RuntimeError("Capture worker failed")
                    if time.monotonic() >= deadline:
                        self._state, self._error = "failed", "TimeoutError"
                        stop.set()
                        raise TimeoutError("Capture start timed out; worker remains owned")
                await asyncio.sleep(0.01)
        except BaseException:
            stop.set()
            raise

    @soundcard_com_thread()
    def _worker(self, sink, cancel, endpoint, device_id, generation, stop, opened, recognition_boundary, select_current):
        sequence = 0
        failures = 0

        def active():
            return not stop.is_set() and not cancel.cancelled and generation == self._generation

        try:
            while active():
                try:
                    microphones = self._microphones()
                    if endpoint is None:
                        # Only the first open may resolve the current route.
                        # Retries remain bound to the endpoint it confirmed.
                        device_id = select_current(self._snapshot(microphones))
                        if not device_id:
                            raise MicrophoneEndpointUnavailable("Confirmed microphone endpoint absent")
                        endpoint = self._endpoint_id(device_id)
                    matches = [mic for mic in microphones if mic.id == endpoint]
                    if not matches:
                        raise MicrophoneEndpointUnavailable("Confirmed microphone endpoint absent")
                    if len(matches) != 1:
                        raise EndpointIdentityError("Confirmed microphone endpoint ambiguous")
                    mic = matches[0]
                    channels = self._channels(mic)
                    if not active():
                        break
                    with self._recorder(mic, channels, active) as recorder:
                        with self._lock:
                            self._capture_generation += 1
                            capture_generation = self._capture_generation
                            if not active():
                                break
                            self._capture_failure = None
                            self._state, self._error = "ready", ""
                            opened.set()
                        while active():
                            boundary = recognition_boundary()
                            read_started_at_ns = time.monotonic_ns()
                            samples, discontinuity, capture_qpc, native_gap, native = read_soundcard_frame(
                                recorder, numframes=960)
                            captured_at_ns = time.monotonic_ns()
                            # A newer recognition task must make its own
                            # decision using the actual hardware-packet bounds.
                            if boundary is None or recognition_boundary() != boundary:
                                failures = 0
                                continue
                            values = np.asarray(samples, dtype=np.float32)
                            if values.ndim == 1 and channels == 1:
                                values = values.reshape(-1, 1)
                            if values.shape != (960, channels):
                                raise ValueError("Unexpected capture frame shape")
                            frame = AudioFrame(
                                self.stream_id, sequence, values.copy(), 48_000, channels, device_id,
                                captured_at_ns, datetime.now(UTC), capture_generation=capture_generation,
                                read_started_at_monotonic_ns=read_started_at_ns,
                                capture_discontinuity=discontinuity, capture_qpc_bounds_ns=capture_qpc,
                                native_capture_gap=native_gap, has_device_pcm=native,
                            )
                            if recognition_boundary() != boundary:
                                failures = 0
                                continue
                            # STOP and the final admission decision share the lock.
                            # An admitted callback stays on this owned worker.
                            with self._lock:
                                if not active():
                                    break
                            sink(frame)
                            sequence += 1
                            failures = 0
                except EndpointCleanupError:
                    with self._lock:
                        self._state, self._error = "failed", "EndpointCleanupError"
                    break
                except Exception as exc:
                    with self._lock:
                        if not active():
                            break
                        if self._capture_failure is None:
                            self._capture_failure = soundcard_failure(exc, "open")
                        if not opened.is_set() and (endpoint is None or isinstance(exc, EndpointIdentityError)):
                            # Initial selection must be reconfirmed by its caller.
                            self._state, self._error = "failed", type(exc).__name__
                            break
                        # An already opened source can still observe its own
                        # disappearing endpoint until the parent withdraws it.
                        self._state, self._error = "reconnecting", type(exc).__name__
                    delay = self._retry_delays[min(failures, len(self._retry_delays) - 1)]
                    failures += 1
                    deadline = time.monotonic() + delay
                    while active() and time.monotonic() < deadline:
                        stop.wait(min(0.05, max(0, deadline - time.monotonic())))
        except BaseException as exc:
            with self._lock:
                self._state, self._error = "failed", type(exc).__name__
        finally:
            with self._lock:
                if self._state != "failed":
                    self._state = "stopped"

    async def stop(self):
        with self._lock:
            thread = self._thread
            if thread is None:
                self._state = "stopped"
                return
            self._stop.set()
            self._generation += 1
        await asyncio.to_thread(thread.join, self._stop_timeout)
        with self._lock:
            if self._release_failed:
                self._state, self._error = "failed", "EndpointCleanupError"
                raise EndpointCleanupError("Recorder ownership could not be released")
            if thread.is_alive():
                self._state, self._error = "failed", "TimeoutError"
                raise TimeoutError("Capture stop timed out; worker remains owned")
            if self._thread is thread:
                self._thread = None
                self._state = "stopped"

    async def close(self):
        await self.stop()
        _require_native_audio_idle(self)
