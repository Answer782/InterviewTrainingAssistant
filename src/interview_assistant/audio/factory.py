"""Select a verified audio backend without changing the pipeline contract."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable

from .backends import AudioBackendError, PyAudioWindowsSource
from .fallbacks import SoundCardLoopbackSource, SoundDeviceMicrophoneSource
from .types import AudioDevice, AudioDeviceKind, AudioHealth


async def _close_audio_source(
    source: object, *, primary_error: BaseException | None = None
) -> object:
    """Close a preferred/fallback source without masking a probe failure.

    Older adapters expose only ``stop`` and newer adapters expose ``close``;
    both are accepted here.  A callable may be synchronous, async, or return
    an awaitable (including a Future), so cleanup follows the same bounded
    adapter contract as the capture coordinator.
    """

    close = getattr(source, "close", None)
    stop = getattr(source, "stop", None)
    operation = close if callable(close) else stop
    try:
        if not callable(operation):
            raise TypeError("音频源未提供释放接口")
        async_callable = inspect.iscoroutinefunction(operation) or (
            callable(operation)
            and inspect.iscoroutinefunction(type(operation).__call__)
        )
        result = operation() if async_callable else await asyncio.to_thread(operation)
        if inspect.isawaitable(result):
            result = await result
    except BaseException as cleanup_error:
        if primary_error is None:
            raise
        raise BaseExceptionGroup(
            "音频探测和释放同时失败。", [primary_error, cleanup_error]
        ) from primary_error
    if primary_error is not None:
        raise primary_error
    return result


async def list_confirmed_microphone_devices(*, bounded: bool = False) -> tuple[AudioDevice, ...]:
    """Preparation UI uses stable capture-endpoint identities, never indices."""
    from .endpoint_microphone import SoundCardEndpointMicrophoneSource
    source = SoundCardEndpointMicrophoneSource()
    try:
        return tuple(await (source.list_devices(bounded=True) if bounded else source.list_devices()))
    finally:
        await _close_audio_source(source)


def create_confirmed_microphone_source(device_id: str, *, stream_id: str = 'candidate'):
    from .endpoint_microphone import SoundCardEndpointMicrophoneSource
    if not str(device_id).startswith('wasapi-mic:') or len(str(device_id)) <= len('wasapi-mic:'):
        raise AudioBackendError('请在面试前确认麦克风端点；旧设备编号不能用于自动重连。')
    return SoundCardEndpointMicrophoneSource(stream_id=stream_id)


def _fallback_source(kind: AudioDeviceKind):
    if kind is AudioDeviceKind.MICROPHONE:
        return SoundDeviceMicrophoneSource()
    return SoundCardLoopbackSource()


async def list_audio_devices(kind: AudioDeviceKind) -> tuple[AudioDevice, ...]:
    """List devices from the preferred backend, then the deterministic fallback.

    Device enumeration is deliberately side-effect free with respect to streams:
    it may construct a backend object, but it never starts capture.  Returning
    the backend name with each device lets the UI explain which path will be
    used when PyAudio/WASAPI is unavailable.
    """

    # On Windows the installed SoundCard backend owns loopback endpoints as
    # microphones.  PyAudioWPatch can enumerate the same endpoint yet fail at
    # the actual PortAudio open (``-9999`` on this machine), which made setup
    # appear healthy but prevented every interview from starting.  Prefer the
    # endpoint-native implementation for loopback; microphone selection keeps
    # its existing PyAudio/fallback behavior for legacy callers.
    if kind is AudioDeviceKind.LOOPBACK:
        loopback = SoundCardLoopbackSource()
        primary_error = None
        try:
            health = await loopback.health()
            if getattr(health, 'last_error', ''):
                # An unavailable backend is not a successful empty inventory.
                # Keep native exception/device text out of public diagnostics;
                # the original source still owns cleanup, even on this failure.
                raise AudioBackendError('AUD-ENUM-BACKEND-001')
            return tuple(health.devices)
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            await _close_audio_source(loopback, primary_error=primary_error)

    preferred = PyAudioWindowsSource(kind)
    primary_error = None
    try:
        try:
            health = await preferred.health()
        except AudioBackendError:
            health = AudioHealth("unavailable", preferred.backend_name, "PyAudioWPatch 不可用。")
        if health.devices:
            return tuple(health.devices)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        # Includes unexpected exceptions and task cancellation during probe.
        await _close_audio_source(preferred, primary_error=primary_error)
    fallback = _fallback_source(kind)
    primary_error = None
    try:
        fallback_health = await fallback.health()
        return tuple(fallback_health.devices)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        await _close_audio_source(fallback, primary_error=primary_error)


async def create_audio_source(
    kind: AudioDeviceKind, *, on_created=None, on_not_created: Callable[[], None] | None = None,
):
    if kind is AudioDeviceKind.LOOPBACK:
        try:
            source = SoundCardLoopbackSource()
        except Exception:
            # This constructor only initializes local state. The first backend
            # operation comes after the successful construction and registration.
            if on_not_created is not None:
                on_not_created()
            raise
        primary_error = None
        try:
            # A startup checker must retain the exact source even when health
            # raises before this factory can return it. Default callers keep
            # the original create/health/transfer/close behavior.
            if on_created is not None:
                on_created(source)
            health = await source.health()
            if health.status == "ready":
                return source
            raise AudioBackendError(f"系统回放音频不可用：{health.detail}")
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            if primary_error is not None:
                await _close_audio_source(source, primary_error=primary_error)

    preferred = PyAudioWindowsSource(kind)
    transferred = False
    primary_error = None
    try:
        try:
            health = await preferred.health()
        except AudioBackendError:
            health = AudioHealth("unavailable", preferred.backend_name, "PyAudioWPatch 不可用。")
        if health.status == "ready":
            transferred = True
            return preferred
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if not transferred:
            await _close_audio_source(preferred, primary_error=primary_error)
    # A failed preferred probe can already own a PortAudio instance.  Release
    # it before constructing the fallback so both backends cannot hold the
    # device after a transient initialization failure.
    fallback = _fallback_source(kind)
    transferred = False
    primary_error = None
    try:
        fallback_health = await fallback.health()
        if fallback_health.status == "ready":
            transferred = True
            return fallback
        raise AudioBackendError(
            f"{kind.value} 音频不可用：首选={health.detail}；回退={fallback_health.detail}"
        )
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if not transferred:
            await _close_audio_source(fallback, primary_error=primary_error)
