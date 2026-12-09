"""Pure endpoint selection; enumeration and settings/capture owners stay outside.

Names only rank an array preference. They never prove that a microphone is
physical, that capture opened, or that a selected device produced audio.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .types import AudioDevice, AudioDeviceKind


class DeviceSelectionError(RuntimeError):
    """An endpoint snapshot is malformed or ambiguous; no selection is granted."""


@dataclass(frozen=True, slots=True)
class AudioDeviceSelection:
    microphone_device_id: str | None
    loopback_device_id: str | None


def _validated(devices: Sequence[AudioDevice], kind: AudioDeviceKind) -> tuple[AudioDevice, ...]:
    snapshots = tuple(devices)
    prefix, backend = (
        ('wasapi-mic:', 'CoreAudioEndpoint') if kind is AudioDeviceKind.MICROPHONE
        else ('soundcard-loopback:', 'SoundCard')
    )
    ids: set[str] = set()
    for item in snapshots:
        if (type(item) is not AudioDevice or item.kind is not kind or item.backend != backend
                or type(item.name) is not str or not item.name.strip()
                or type(item.device_id) is not str or not item.device_id.startswith(prefix)
                or type(item.is_default) is not bool
                or type(item.channels) is not int or item.channels not in (1, 2)
                or type(item.sample_rate) is not int or item.sample_rate <= 0
                or (kind is AudioDeviceKind.MICROPHONE and item.host_api != 'WASAPI')):
            raise DeviceSelectionError('AUDIO-DEVICE-SNAPSHOT-INVALID')
        endpoint = item.device_id[len(prefix):]
        if not endpoint or endpoint != endpoint.strip() or endpoint.isdecimal():
            raise DeviceSelectionError('AUDIO-DEVICE-ENDPOINT-INVALID')
        if item.device_id in ids:
            raise DeviceSelectionError('AUDIO-DEVICE-ENDPOINT-AMBIGUOUS')
        ids.add(item.device_id)
    return snapshots


def _select(devices: tuple[AudioDevice, ...], saved_id: str | None,
            kind: AudioDeviceKind) -> str | None:
    if saved_id is not None and type(saved_id) is not str:
        raise DeviceSelectionError('AUDIO-DEVICE-SAVED-ID-INVALID')
    if not devices:
        return None
    if any(item.device_id == saved_id for item in devices):
        return saved_id

    def rank(item: AudioDevice):
        array = (kind is AudioDeviceKind.MICROPHONE
                 and any(term in item.name.casefold() for term in ('麦克风阵列', 'microphone array')))
        return (not array, not item.is_default, item.device_id)

    return min(devices, key=rank).device_id


def resolve_audio_device_selection(
    *, microphone_devices: Sequence[AudioDevice], loopback_devices: Sequence[AudioDevice],
    saved_microphone_device_id: str | None = None,
    saved_loopback_device_id: str | None = None,
) -> AudioDeviceSelection:
    """Keep available saved IDs, otherwise rank current stable endpoints.

    Empty snapshots return None for that route. Callers retain responsibility
    for optional microphone degradation, required loopback failure, one durable
    settings commit and original owner retirement/rebinding before readiness.
    """
    microphones = _validated(microphone_devices, AudioDeviceKind.MICROPHONE)
    loopback = _validated(loopback_devices, AudioDeviceKind.LOOPBACK)
    return AudioDeviceSelection(
        _select(microphones, saved_microphone_device_id, AudioDeviceKind.MICROPHONE),
        _select(loopback, saved_loopback_device_id, AudioDeviceKind.LOOPBACK),
    )
