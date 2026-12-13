"""Own the real SoundCard recorder from WASAPI initialization through release."""

import sys
from collections import deque
from contextlib import contextmanager
from functools import lru_cache
from struct import Struct
from time import perf_counter_ns

from .types import NativeCaptureGap

_DATA_DISCONTINUITY = 0x1
_TIMESTAMP_ERROR = 0x4
_NS_PER_SECOND = 1_000_000_000
_PACKET_CLOCK_TOLERANCE_NS = 1_000_000
_MAX_LOOPBACK_GAP_FRAMES = 4
_MICROPHONE_GAP_CLOCK_TOLERANCE_NS = 2_000_000
_MAX_MICROPHONE_GAP_MS = 20
_MICROPHONE_QUALITY_WARNING_MS = 100
_MICROPHONE_GAP_WINDOW_NS = 5_000_000_000
_MAX_SYNTHETIC_SILENCE_NS = 160_000_000
_WAVE_FORMAT_EXTENSIBLE = Struct("<HHIIHHHHI16s")
_RPC_E_CHANGED_MODE = 0x80010106
_PCM_SUBTYPE = bytes.fromhex("0100000000001000800000aa00389b71")
_FLOAT_SUBTYPE = bytes.fromhex("0300000000001000800000aa00389b71")

_WASAPI_CAPTURE_OPERATIONS = {
    "_capture_available_frames": "GetNextPacketSize",
    "_capture_buffer": "GetBuffer",
    "_capture_release": "ReleaseBuffer",
    "_capture_client": "GetService",
    "deviceperiod": "GetDevicePeriod",
    "__enter__": "Start",
}


@contextmanager
def soundcard_com_thread():
    """Give each short-lived enumeration worker a valid COM apartment."""
    if sys.platform != "win32":
        yield
        return
    from ctypes import windll

    ole32 = windll.ole32
    status = ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    if status < 0 and (status & 0xffffffff) != _RPC_E_CHANGED_MODE:
        raise OSError(f"COM initialization failed ({status & 0xffffffff:#010x})")
    try:
        yield
    finally:
        if status >= 0:
            ole32.CoUninitialize()


class SoundCardRecorderCleanupError(RuntimeError):
    """An open failure left a native allocation whose release is unconfirmed."""

    def __init__(self, primary: BaseException | None):
        super().__init__("WASAPI recorder initialization cleanup failed")
        self.primary = primary


class _SoundCardOpenError(RuntimeError):
    def __init__(self, operation: str, status: int):
        super().__init__(operation)
        self.operation = operation
        self.hresult = status & 0xFFFFFFFF


class _CapturePacketReader:
    _pending_packet = (None, None, False)
    _previous_packet_end = None

    def _padding_for_gap(self, frames, clock_delta):
        if self._native_loopback:
            earliest = (frames - 1) * _NS_PER_SECOND // self.samplerate
            latest = ((frames + 1) * _NS_PER_SECOND + self.samplerate - 1) // self.samplerate
            return frames if 1 <= frames <= _MAX_LOOPBACK_GAP_FRAMES and earliest < clock_delta <= latest else 0
        if not 0 < frames <= self.samplerate * _MAX_MICROPHONE_GAP_MS // 1000 or clock_delta <= 0:
            return 0
        expected = frames * _NS_PER_SECOND // self.samplerate
        if abs(clock_delta - expected) > min(_MICROPHONE_GAP_CLOCK_TOLERANCE_NS, expected // 4):
            return 0
        return frames

    def _microphone_quality_warning(self, frames, start):
        # Keep only the recent tail needed to decide whether quality is poor.
        # A restart cannot recreate PCM that the device has already lost.
        recent = self._recent_microphone_gaps
        threshold = self.samplerate * _MICROPHONE_QUALITY_WARNING_MS // 1000
        total = self._recent_microphone_gap_frames + frames
        recent.append((start, frames))
        while (start - recent[0][0] >= _MICROPHONE_GAP_WINDOW_NS
               or total - recent[0][1] > threshold):
            total -= recent.popleft()[1]
        self._recent_microphone_gap_frames = total
        if total > threshold and start >= self._next_microphone_quality_warning:
            self._next_microphone_quality_warning = start + _MICROPHONE_GAP_WINDOW_NS
            return True
        return False

    def _capture_buffer(self):
        native = sys.modules["soundcard.mediafoundation"]
        ffi = native._ffi
        data, frames, flags = ffi.new("BYTE**"), ffi.new("UINT32*"), ffi.new("DWORD*")
        position, qpc = ffi.new("UINT64*"), ffi.new("UINT64*")
        client = self._ppCaptureClient[0]
        status = client[0].lpVtbl.GetBuffer(client, data, frames, flags, position, qpc)
        if status:
            raise _SoundCardOpenError("GetBuffer", status)
        frames, flags = frames[0], flags[0]
        # WASAPI scales the first sample's QPC value to 100 ns units.
        # perf_counter_ns() uses the same Windows counter, unlike monotonic_ns().
        start = qpc[0] * 100
        previous = self._previous_packet_end
        self._previous_packet_end = None
        bounds = None
        contiguous = False
        read_at = perf_counter_ns() if frames and start > 0 and not flags & _TIMESTAMP_ERROR else 0
        if 0 < start <= read_at:
            duration = (frames * _NS_PER_SECOND + self.samplerate - 1) // self.samplerate
            bounds = start, start + duration
            self._previous_packet_end = position[0] + frames, start + duration
            # Some endpoints flag adjoining packets. Accept that marker only
            # when both the exact sample position and the hardware clock agree.
            contiguous = (previous is not None and previous[0] == position[0]
                          and abs(start - previous[1]) <= _PACKET_CLOCK_TOLERANCE_NS)
        # SoundCard intentionally disregards the first hardware packet's flag.
        discontinuous = bool(frames and not self._is_first_frame and flags & _DATA_DISCONTINUITY and not contiguous)
        comparable = bounds is not None and previous is not None
        self._pad_frames = 0
        if discontinuous and comparable:
            self._pad_frames = self._padding_for_gap(position[0] - previous[0], start - previous[1])
        if self._pad_frames:
            bounds = previous[1], bounds[1]
        gap = None
        if discontinuous and not (self._pad_frames and self._native_loopback):
            gap = NativeCaptureGap(
                wasapi_flags=flags,
                native_position_delta_samples=position[0] - previous[0] if comparable else None,
                native_clock_delta_us=(start - previous[1]) // 1_000 if comparable else None,
                native_packet_age_us=(read_at - start) // 1_000 if bounds is not None else None,
                padded_frames=self._pad_frames,
                quality_warning=(not self._native_loopback and self._pad_frames > 0
                                 and self._microphone_quality_warning(self._pad_frames, start)),
            )
        # Timestamp errors and AUDCLNT_BUFFERFLAGS_SILENT do not make a
        # packet synthetic. Only a non-empty GetBuffer supplies device PCM.
        self._packet = bounds, gap, bool(frames)
        return data[0], frames, flags & ~_DATA_DISCONTINUITY

    def _record_chunk(self):
        self._packet = None, None, False
        chunk = self._read_native_or_silence(sys.modules["soundcard.mediafoundation"])
        # SoundCard can synthesize silence without ever calling GetBuffer.
        if self._packet[0] is None:
            self._previous_packet_end = None
        self._block_packets.append(self._packet)
        return chunk

    def _read_native_or_silence(self, native):
        channels = len(self.channelmap)
        default_period, minimum_period = self._device_periods
        while not self._capture_available_frames():
            if self._idle_start_time is None:
                self._idle_start_time = native.time.perf_counter_ns()
            native.time.sleep(minimum_period / 4)
            now = native.time.perf_counter_ns()
            if now - self._idle_start_time <= default_period * 4 * _NS_PER_SECOND:
                continue
            # Wait time is not evidence of silence if the driver published a
            # packet while this thread was asleep. Give that packet priority.
            if self._capture_available_frames():
                break
            now = native.time.perf_counter_ns()
            duration = min(now - self._idle_start_time, _MAX_SYNTHETIC_SILENCE_NS)
            self._idle_start_time = now  # Retire the full idle interval, including the unclipped part.
            frames = self.samplerate * duration // _NS_PER_SECOND
            return native.numpy.zeros(frames * channels, dtype="float32")

        self._idle_start_time = None
        data, frames, flags = self._capture_buffer()
        if not frames:
            return native.numpy.zeros(0, dtype="float32")
        self._is_first_frame = False
        try:
            padding = self._pad_frames * channels
            if flags & native._ole32.AUDCLNT_BUFFERFLAGS_SILENT:
                return native.numpy.zeros(frames * channels + padding, dtype="float32")
            if data == native._ffi.NULL:
                raise RuntimeError("Could not create capture buffer")
            buffer = native._ffi.buffer(data, frames * channels * 4)
            values = native.numpy.frombuffer(buffer, dtype="float32")
            if not padding:
                return values.copy()
            padded = native.numpy.empty(values.size + padding, dtype="float32")
            padded[:padding] = 0
            padded[padding:] = values
            return padded
        finally:
            self._capture_release(frames)

    def read_block(self, numframes):
        packets = self._block_packets = []
        if self._pending_chunk.size:
            packets.append(self._pending_packet)
        samples = self.record(numframes=numframes)
        # A tail retains the entire native packet's evidence. The portion
        # preceding a sampling boundary may have carried the only gap marker.
        self._pending_packet = None, None, False
        if self._pending_chunk.size:
            packet_bounds, packet_gap, native = packets[-1]
            # Report a padded gap once. A damaged tail must still carry its fault.
            self._pending_packet = packet_bounds, None if packet_gap and packet_gap.padded_frames else packet_gap, native
        has_device_pcm = any(native for _, _, native in packets)
        bounds = None
        if packets and all(packet is not None for packet, _, _ in packets):
            bounds = min(packet[0] for packet, _, _ in packets), max(packet[1] for packet, _, _ in packets)
        repaired = None
        for _, gap, _ in packets:
            if gap is not None:
                if not gap.padded_frames:
                    return samples, True, bounds, gap, has_device_pcm
                if repaired is None or gap.quality_warning:
                    repaired = gap
        return samples, False, bounds, repaired, has_device_pcm


@lru_cache(maxsize=1)
def _tracked_recorder_type(base):
    class TrackedRecorder(_CapturePacketReader, base):
        pass

    return TrackedRecorder


def read_soundcard_frame(recorder, *, numframes: int):
    if isinstance(recorder, _CapturePacketReader):
        return recorder.read_block(numframes)
    return recorder.record(numframes=numframes), False, None, None, True


def read_soundcard_block(recorder, *, numframes: int):
    return read_soundcard_frame(recorder, numframes=numframes)[:4]


def soundcard_failure(error: BaseException, stage: str) -> dict:
    """Return capture diagnostics without copying a driver exception message."""
    if isinstance(error, SoundCardRecorderCleanupError) and error.primary is not None:
        error = error.primary
    if isinstance(error, _SoundCardOpenError):
        return {"backend": "soundcard", "stage": stage, "error_type": type(error).__name__,
                "operation": error.operation, "hresult": error.hresult}
    operation = None
    hresult = None
    trace = error.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        if frame.f_globals.get("__name__") == "soundcard.mediafoundation":
            operation = _WASAPI_CAPTURE_OPERATIONS.get(frame.f_code.co_name, operation)
            if frame.f_code.co_qualname == "_COMLibrary.check_error":
                status = frame.f_locals.get("hresult")
                if type(status) is int and -(1 << 31) <= status <= 0xFFFFFFFF:
                    hresult = status & 0xFFFFFFFF
        trace = trace.tb_next
    result = {"backend": "soundcard", "stage": stage, "error_type": type(error).__name__}
    if operation:
        result["operation"] = operation
    # SoundCard 0.4.6 keeps this value even when the message omits it.
    if hresult is not None:
        result["hresult"] = hresult
    return result


def open_soundcard_recorder(microphone, channels: int, *, blocksize: int | None = None):
    """Configure the pinned Windows recorder while its client has a cleanup owner."""
    native = sys.modules.get("soundcard.mediafoundation")
    if type(microphone) is not getattr(native, "_Microphone", None):
        options = {} if blocksize is None else {"blocksize": blocksize}
        return microphone.recorder(samplerate=48_000, channels=channels, **options)

    client = microphone._audio_client()
    try:
        # SoundCard 0.4.6's constructor can raise with a live client and
        # allocated mix format. Keep its read and start methods, but own setup.
        recorder = object.__new__(_tracked_recorder_type(native._Recorder))
        recorder._ptr = client
        recorder.channelmap = list(range(channels))
        recorder.samplerate = 48_000
        recorder._native_loopback = microphone.isloopback
        recorder._recent_microphone_gaps = deque()
        recorder._recent_microphone_gap_frames = 0
        recorder._next_microphone_quality_warning = 0
        recorder._idle_start_time = None
        recorder._device_periods = recorder.deviceperiod
        if blocksize is None:
            blocksize = recorder._device_periods[0] * recorder.samplerate
        _initialize_capture(native, recorder, channels, blocksize, microphone.isloopback)
    except BaseException as error:
        try:
            native._com.release(client)
        except BaseException as release_error:
            primary = error.primary if isinstance(error, SoundCardRecorderCleanupError) else error
            raise SoundCardRecorderCleanupError(primary) from release_error
        raise
    return recorder


def _initialize_capture(native, recorder, channels, blocksize, loopback):
    client = recorder._ptr[0]
    methods = client[0].lpVtbl
    mix = native._ffi.new("WAVEFORMATEXTENSIBLE **")
    primary = None
    try:
        if status := methods.GetMixFormat(client, mix):
            raise _SoundCardOpenError("GetMixFormat", status)
        if mix[0] == native._ffi.NULL:
            raise RuntimeError("WASAPI returned no mix format")
        wave = mix[0].Format
        if wave.wFormatTag != 0xFFFE or wave.cbSize != 22:
            raise RuntimeError("Unsupported WASAPI mix format")
        # Windows packs WAVEFORMATEX to 18 bytes. SoundCard 0.4.6's
        # CFFI declaration pads it to 20 and aliases valid bits to the channel mask.
        packed = native._ffi.buffer(mix[0], _WAVE_FORMAT_EXTENSIBLE.size)
        tag, mix_channels, _, _, _, _, extra_size, _, channel_mask, subtype = (
            _WAVE_FORMAT_EXTENSIBLE.unpack(packed))
        if subtype not in (_PCM_SUBTYPE, _FLOAT_SUBTYPE):
            raise RuntimeError("Unsupported WASAPI mix format")
        rate = recorder.samplerate
        frame_bytes = channels * 4
        _WAVE_FORMAT_EXTENSIBLE.pack_into(
            packed, 0, tag, channels, rate, rate * frame_bytes, frame_bytes, 32, extra_size, 32,
            channel_mask if channels == mix_channels else 0, _FLOAT_SUBTYPE,
        )
        # Shared-mode format conversion, high-quality resampling and no persistence.
        flags = 0x00100000 | 0x80000000 | 0x08000000 | 0x00080000
        if loopback:
            flags |= 0x00020000
        duration = int(blocksize / rate * 10_000_000)
        if status := methods.Initialize(client, native._ole32.AUDCLNT_SHAREMODE_SHARED, flags,
                                        duration, 0, mix[0], native._ffi.NULL):
            raise _SoundCardOpenError("Initialize", status)
    except BaseException as error:
        primary = error
        raise
    finally:
        if mix[0] != native._ffi.NULL:
            try:
                native._ole32.CoTaskMemFree(mix[0])
            except BaseException as error:
                raise SoundCardRecorderCleanupError(primary) from error


def close_soundcard_recorder(manager, *, entered: bool) -> bool:
    """Return whether this call confirmed release of the original recorder."""
    native = sys.modules.get("soundcard.mediafoundation")
    if not isinstance(manager, getattr(native, "_Recorder", ())):
        if entered:
            manager.__exit__(*sys.exc_info())
        return entered

    # SoundCard 0.4.6 acquires IAudioClient before __enter__ and obtains the
    # capture interface before Start. A failed GetService owns only the first.
    audio_client = manager._ptr
    capture_client = getattr(manager, "_ppCaptureClient", None)
    status = None
    try:
        # A failed Start still owns both interfaces. Only a confirmed start
        # needs a Stop result in addition to the release of those interfaces.
        if capture_client is not None and entered:
            status = audio_client[0][0].lpVtbl.Stop(audio_client[0])
    finally:
        try:
            if capture_client is not None:
                native._com.release(capture_client)
        finally:
            native._com.release(audio_client)

    # SoundCard checks the status before Release and rejects S_FALSE. A
    # stopped or invalidated stream can still release both interfaces.
    if status is not None and status & 0xFFFFFFFF not in (0, 1, 0x88890004):
        native._com.check_error(status)
    return True
