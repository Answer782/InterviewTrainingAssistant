"""Explicit public exports without opening legacy backend imports eagerly."""

from importlib import import_module

_EXPORTS = {'AudioBackendError': ('.backends', 'AudioBackendError'),
 'PyAudioWindowsSource': ('.backends', 'PyAudioWindowsSource'),
 'audio_backend_health': ('.backends', 'audio_backend_health'),
 'create_audio_source': ('.factory', 'create_audio_source'),
 'list_audio_devices': ('.factory', 'list_audio_devices'),
 'SoundCardLoopbackSource': ('.fallbacks', 'SoundCardLoopbackSource'),
 'SoundDeviceMicrophoneSource': ('.fallbacks', 'SoundDeviceMicrophoneSource'),
 'AudioPreprocessor': ('.preprocess', 'AudioPreprocessor'),
 'ProcessedAudioFrame': ('.preprocess', 'ProcessedAudioFrame'),
 'SilenceTrimResult': ('.preprocess', 'SilenceTrimResult'),
 'trim_silence': ('.preprocess', 'trim_silence'),
 'CaptureStopReceipt': ('.soundcard_helper', 'CaptureStopReceipt'),
 'AudioDevice': ('.types', 'AudioDevice'),
 'AudioDeviceKind': ('.types', 'AudioDeviceKind'),
 'AudioFrame': ('.types', 'AudioFrame'),
 'AudioGap': ('.types', 'AudioGap'),
 'AudioHealth': ('.types', 'AudioHealth')}

__all__ = ['AudioBackendError',
 'AudioDevice',
 'AudioDeviceKind',
 'AudioFrame',
 'AudioGap',
 'AudioHealth',
 'CaptureStopReceipt',
 'AudioPreprocessor',
 'SoundCardLoopbackSource',
 'SoundDeviceMicrophoneSource',
 'ProcessedAudioFrame',
 'SilenceTrimResult',
 'PyAudioWindowsSource',
 'audio_backend_health',
 'create_audio_source',
 'list_audio_devices',
 'trim_silence']


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module, attribute = target
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
