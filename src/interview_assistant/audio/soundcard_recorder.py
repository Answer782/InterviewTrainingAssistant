"""Own the real SoundCard recorder from WASAPI initialization through release."""

import sys
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from struct import Struct
from time import perf_counter_ns

from .types import NativeCaptureGap

_CAPTURE_RATE = 48_000
_FORMAT_REJECTIONS = {0x88890008, 0x80070057}  # AUDCLNT_E_UNSUPPORTED_FORMAT, E_INVALIDARG
_DATA_DISCONTINUITY = 0x1
_TIMESTAMP_ERROR = 0x4
_NS_PER_SECOND = 1_000_000_000
_PACKET_CLOCK_TOLERANCE_NS = 1_000_000
_MAX_LOOPBACK_GAP_NS = 500_000  # At most half a millisecond, in both clocks.
_LOOPBACK_IDLE_EDGE_NS = 40_000_000  # Two public 20 ms reads.
_MAX_RENDER_LEAD_NS = 250_000_000
_MICROPHONE_GAP_CLOCK_TOLERANCE_NS = 2_000_000
_MAX_MICROPHONE_GAP_MS = 20
_MICROPHONE_QUALITY_WARNING_MS = 100
_MICROPHONE_GAP_WINDOW_NS = 5_000_000_000
_MAX_SYNTHETIC_SILENCE_NS = 160_000_000
_WAVE_FORMAT_EX = Struct("<HHIIHHH")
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
    """Give each enumeration or capture worker a valid COM apartment."""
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
    _loopback_idle = None
    _loopback_pad_total = 0
    _loopback_pad_tail = 0

    def _padding_for_gap(self, frames, clock_delta):
        if self._native_loopback:
            # Use only a positive, same-rate device position difference for
            # the count. QPC independently limits duration and corroborates it.
            if not (0 < frames * _NS_PER_SECOND <= self.samplerate * _MAX_LOOPBACK_GAP_NS
                    and 0 < clock_delta <= _MAX_LOOPBACK_GAP_NS):
                return 0
            expected = frames * _NS_PER_SECOND // self.samplerate
            tolerance = max((_NS_PER_SECOND + self.samplerate - 1) // self.samplerate, expected // 4)
            return frames if abs(clock_delta - expected) <= tolerance else 0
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

    def _observe_loopback_idle(self, begin, end):
        # Only the double-checked empty queue below establishes idle, never
        # a missing timestamp, a zero-sized GetBuffer or a long scheduling stall.
        previous = self._previous_packet_end
        if end - begin > _MAX_SYNTHETIC_SILENCE_NS:
            self._loopback_idle = None
        elif self._loopback_idle is not None:
            self._loopback_idle = (*self._loopback_idle[:3], end)
        elif previous is not None and previous[2]:
            self._loopback_idle = (previous[0], previous[1], begin, end)

    def _fresh_loopback_resume(self, idle, position, start, read_at):
        old_position, old_end, begin, end = idle
        # A render device can stop advancing while idle. Its position and
        # QPC must not retreat or show a larger outage than the observed
        # interval plus a bounded edge. Never pad this unmeasured interval.
        return (0 <= read_at - end <= _LOOPBACK_IDLE_EDGE_NS
                and 0 <= read_at - start <= _LOOPBACK_IDLE_EDGE_NS
                and 0 <= start - old_end <= end - begin + _LOOPBACK_IDLE_EDGE_NS
                and 0 <= position - old_position <=
                    (end - begin + _LOOPBACK_IDLE_EDGE_NS) * self._position_rate // _NS_PER_SECOND)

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
        idle, self._loopback_idle = self._loopback_idle, None
        bounds = None
        contiguous = False
        read_at = perf_counter_ns() if frames and start > 0 and not flags & _TIMESTAMP_ERROR else 0
        # A Bluetooth render clock can lead the CPU clock. Only compare packet
        # deltas in that case, never grant cloud sampling a future timestamp.
        lead = _MAX_RENDER_LEAD_NS if self._native_loopback else 0
        if read_at and 0 < start <= read_at + lead:
            duration = (frames * _NS_PER_SECOND + self.samplerate - 1) // self.samplerate
            if start <= read_at:
                bounds = start, start + duration
            # Device position uses mix-rate frames, while GetBuffer reports
            # converted frames. Never round a partial device frame into proof.
            step, fraction = divmod(frames * self._position_rate, self.samplerate)
            if step and not fraction:
                self._previous_packet_end = position[0] + step, start + duration, bounds is not None
                contiguous = (previous is not None and previous[0] == position[0]
                              and abs(start - previous[1]) <= _PACKET_CLOCK_TOLERANCE_NS)
        # SoundCard intentionally disregards the first hardware packet's flag.
        discontinuous = bool(frames and not self._is_first_frame and flags & _DATA_DISCONTINUITY and not contiguous)
        comparable = bounds is not None and previous is not None and previous[2]
        self._pad_frames = 0
        if discontinuous and comparable and self._position_rate == self.samplerate:
            self._pad_frames = self._padding_for_gap(position[0] - previous[0], start - previous[1])
        if self._native_loopback and self._pad_frames:
            # A cluster of small losses is not a single short edge. Never
            # add more than 1 ms in a normal 20 ms read.
            if self._loopback_pad_total + self._pad_frames > self.samplerate // 1000:
                self._pad_frames = 0
            else:
                self._loopback_pad_total += self._pad_frames
                self._padded_body_frames = frames
        if self._pad_frames:
            bounds = previous[1], bounds[1]
        gap = None
        if discontinuous:
            after_idle = (self._native_loopback and idle is not None and bounds is not None
                          and self._fresh_loopback_resume(idle, position[0], start, read_at))
            gap = NativeCaptureGap(
                wasapi_flags=flags,
                native_position_delta_samples=position[0] - previous[0] if comparable else None,
                native_clock_delta_us=(start - previous[1]) // 1_000 if comparable else None,
                native_packet_age_us=(read_at - start) // 1_000 if bounds is not None else None,
                padded_frames=self._pad_frames,
                after_synthetic_idle=after_idle,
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
        if not self._packet[2]:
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
            if self._native_loopback:
                self._observe_loopback_idle(self._idle_start_time, now)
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
            buffer = native._ffi.buffer(data, frames * channels * self._sample_bytes)
            values = _decode_pcm(native.numpy, buffer, self._pcm_bits)
            if not padding:
                return values.copy() if values.base is not None else values
            padded = native.numpy.empty(values.size + padding, dtype="float32")
            padded[:padding] = 0
            padded[padding:] = values
            return padded
        finally:
            self._capture_release(frames)

    def read_block(self, numframes):
        packets = self._block_packets = []
        self._loopback_pad_total = 0
        if self._pending_chunk.size:
            # A repaired packet can start in one read and leave part of
            # its inserted prefix for the next. Charge that prefix only,
            # never a genuine SILENT packet or its nonzero body.
            self._loopback_pad_total = min(self._loopback_pad_tail, numframes)
            self._loopback_pad_tail -= self._loopback_pad_total
            packets.append(self._pending_packet)
        else:
            self._loopback_pad_tail = 0
        samples = self.record(numframes=numframes)
        # A tail retains the entire native packet's evidence. The portion
        # preceding a sampling boundary may have carried the only gap marker.
        self._pending_packet = None, None, False
        if self._pending_chunk.size:
            packet_bounds, packet_gap, native = packets[-1]
            if packet_gap and packet_gap.padded_frames and self._native_loopback:
                tail_frames = self._pending_chunk.size // len(self.channelmap)
                self._loopback_pad_tail = max(0, tail_frames - self._padded_body_frames)
            # Diagnostics belong to the affected edge, not every split tail.
            # Keep all unhandled faults and the full packet's privacy bounds.
            if packet_gap and (packet_gap.padded_frames or packet_gap.after_synthetic_idle):
                packet_gap = None
            self._pending_packet = packet_bounds, packet_gap, native
        has_device_pcm = any(native for _, _, native in packets)
        bounds = None
        if packets and all(packet is not None for packet, _, _ in packets):
            bounds = min(packet[0] for packet, _, _ in packets), max(packet[1] for packet, _, _ in packets)
        repaired = None
        for _, gap, _ in packets:
            if gap is not None:
                if not (gap.padded_frames or gap.after_synthetic_idle):
                    return samples, True, bounds, gap, has_device_pcm
                if repaired is None or gap.quality_warning:
                    repaired = gap
                elif self._native_loopback:
                    # Keep one event per read, but account for each short pad.
                    # At an idle edge, do not claim comparability across it.
                    first = gap if gap.after_synthetic_idle else repaired
                    repaired = replace(first, padded_frames=repaired.padded_frames + gap.padded_frames)
        return samples, False, bounds, repaired, has_device_pcm


@lru_cache(maxsize=1)
def _tracked_recorder_type(base):
    class TrackedRecorder(_CapturePacketReader, base):
        pass

    return TrackedRecorder


def _decode_pcm(np, buffer, bits):
    """Decode native PCM to floats before SoundCard joins packets. Zero denotes IEEE float."""
    if not bits:
        return np.frombuffer(buffer, dtype="<f4")
    if bits == 8:
        return (np.frombuffer(buffer, dtype="u1").astype("float32") - 128) / 128
    if bits == 24:
        # Expand little-endian signed samples into the high 24 bits of int32.
        data = np.frombuffer(buffer, dtype="u1").reshape(-1, 3)
        expanded = np.zeros((len(data), 4), dtype="u1")
        expanded[:, 1:] = data
        return expanded.view("<i4").ravel().astype("float32") * (1 / 2**31)
    return np.frombuffer(buffer, dtype=f"<i{bits // 8}").astype("float32") * (1 / 2**(bits - 1))


def _convert_block(np, samples, channels, frames, rate, phase):
    """Keep the public frame shape stable across mono/stereo/headset profile changes."""
    if samples.shape[1] != channels:
        if channels == 1:
            samples = samples.mean(axis=1, keepdims=True)
        elif samples.shape[1] == 1:
            samples = np.repeat(samples, channels, axis=1)
        else:
            # Include all microphone array elements, even if the first pair is silent.
            samples = np.column_stack([samples[:, i::2].mean(axis=1) for i in range(2)])
    if rate == _CAPTURE_RATE:
        return samples
    positions = (np.arange(frames) * rate + phase) / _CAPTURE_RATE
    source = np.arange(len(samples))
    result = np.empty((frames, channels), dtype="float32")
    for i in range(channels):
        result[:, i] = np.interp(positions, source, samples[:, i])
    return result


def read_soundcard_frame(recorder, *, numframes: int):
    if not isinstance(recorder, _CapturePacketReader):
        return recorder.record(numframes=numframes), False, None, None, True
    if not recorder._native_format:
        return recorder.read_block(numframes)
    # Accumulate the fractional source frame, e.g. alternate 220 and 221 at
    # 11025 Hz. Keep packet times, discontinuity evidence and tails native.
    phase = recorder._phase
    count, recorder._phase = divmod(numframes * recorder.samplerate + phase, _CAPTURE_RATE)
    samples, discontinuity, bounds, gap, has_pcm = recorder.read_block(count)
    converted = _convert_block(sys.modules["soundcard.mediafoundation"].numpy, samples,
                               recorder._output_channels, numframes, recorder.samplerate, phase)
    return converted, discontinuity, bounds, gap, has_pcm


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


def open_soundcard_recorder(microphone, channels: int, *, blocksize: int | None = None, active=None):
    """Configure the pinned Windows recorder while its client has a cleanup owner."""
    native = sys.modules.get("soundcard.mediafoundation")
    if type(microphone) is not getattr(native, "_Microphone", None):
        options = {} if blocksize is None else {"blocksize": blocksize}
        return microphone.recorder(samplerate=48_000, channels=channels, **options)

    try:
        return _open_client(native, microphone, channels, blocksize, native_format=False)
    except _SoundCardOpenError as error:
        # Only retry a format rejection, after BOTH the mix allocation and
        # client were released. Never try a different endpoint or a stale start.
        if (error.operation != "Initialize" or error.hresult not in _FORMAT_REJECTIONS
                or (active is not None and not active())):
            raise
    return _open_client(native, microphone, channels, blocksize, native_format=True)


def _open_client(native, microphone, channels, blocksize, *, native_format):
    client = microphone._audio_client()
    try:
        # SoundCard 0.4.6's constructor can raise with a live client and
        # allocated mix format. Keep its read and start methods, but own setup.
        recorder = object.__new__(_tracked_recorder_type(native._Recorder))
        recorder._ptr = client
        recorder.channelmap = list(range(channels))
        recorder.samplerate = _CAPTURE_RATE
        recorder._native_format = native_format
        recorder._output_channels = channels
        recorder._sample_bytes = 4
        recorder._pcm_bits = 0
        recorder._phase = 0
        recorder._native_loopback = microphone.isloopback
        recorder._recent_microphone_gaps = deque()
        recorder._recent_microphone_gap_frames = 0
        recorder._next_microphone_quality_warning = 0
        recorder._idle_start_time = None
        recorder._device_periods = recorder.deviceperiod
        if blocksize is None:
            # A one-period loopback buffer overruns on a short scheduling
            # stall. Capacity does not change the device period or 20 ms reads.
            blocksize = 36_000 if microphone.isloopback else recorder._device_periods[0] * recorder.samplerate
        _initialize_capture(native, recorder, channels, blocksize, microphone.isloopback)
    except BaseException as error:
        try:
            native._com.release(client)
        except BaseException as release_error:
            primary = error.primary if isinstance(error, SoundCardRecorderCleanupError) else error
            raise SoundCardRecorderCleanupError(primary) from release_error
        raise
    return recorder


@contextmanager
def skip_invalidated_endpoint():
    """A headset can disappear between EnumAudioEndpoints and reading its properties."""
    try:
        yield
    except RuntimeError as error:
        if (isinstance(error, SoundCardRecorderCleanupError)
                or soundcard_failure(error, "enumerate").get("hresult") != 0x88890004):
            raise


def soundcard_channels(microphone):
    """SoundCard 0.4.6 asserts that the device property is always 40 bytes."""
    try:
        return int(microphone.channels)
    except (AssertionError, RuntimeError) as error:
        native = sys.modules.get("soundcard.mediafoundation")
        if (type(microphone) is not getattr(native, "_Microphone", None)
                or soundcard_failure(error, "enumerate").get("hresult") is not None):
            raise
    # A short property alone does not invalidate a shared-mode endpoint.
    # GetMixFormat is a read-only query, with no Initialize or Start.
    client = microphone._audio_client()
    try:
        with _mix_format(native, client[0]) as mix:
            return _parse_mix(native, mix)[0]
    finally:
        native._com.release(client)


@contextmanager
def _mix_format(native, client):
    methods = client[0].lpVtbl
    mix = native._ffi.new("WAVEFORMATEXTENSIBLE **")
    primary = None
    try:
        if status := methods.GetMixFormat(client, mix):
            raise _SoundCardOpenError("GetMixFormat", status)
        if mix[0] == native._ffi.NULL:
            raise RuntimeError("WASAPI returned no mix format")
        yield mix[0]
    except BaseException as error:
        primary = error
        raise
    finally:
        if mix[0] != native._ffi.NULL:
            try:
                native._ole32.CoTaskMemFree(mix[0])
            except BaseException as error:
                raise SoundCardRecorderCleanupError(primary) from error


def _parse_mix(native, mix):
    # WAVEFORMATEX is packed to 18 bytes. SoundCard's CFFI declaration pads
    # it to 20, aliasing valid bits to the channel mask in the extended form.
    header = native._ffi.buffer(mix, _WAVE_FORMAT_EX.size)
    tag, channels, rate, byte_rate, align, bits, extra = _WAVE_FORMAT_EX.unpack(header)
    mask = 0
    valid = bits
    if tag == 0xFFFE and extra == 22:
        packed = native._ffi.buffer(mix, _WAVE_FORMAT_EXTENSIBLE.size)
        valid, mask, subtype = _WAVE_FORMAT_EXTENSIBLE.unpack(packed)[-3:]
        if subtype not in (_FLOAT_SUBTYPE, _PCM_SUBTYPE):
            raise RuntimeError("Unsupported WASAPI mix format")
        tag = 3 if subtype == _FLOAT_SUBTYPE else 1
    elif tag not in (1, 3) or extra:
        raise RuntimeError("Unsupported WASAPI mix format")
    if (not 1 <= channels <= 32 or not 1_000 <= rate <= 768_000
            or bits not in ((8, 16, 24, 32) if tag == 1 else (32,))
            or valid > bits or align != channels * (bits // 8) or byte_rate != rate * align):
        raise RuntimeError("Unsupported WASAPI mix format")
    return channels, rate, bits if tag == 1 else 0, mask


def _initialize_capture(native, recorder, channels, blocksize, loopback):
    client = recorder._ptr[0]
    methods = client[0].lpVtbl
    with _mix_format(native, client) as mix:
        mix_channels, hz, pcm_bits, mask = _parse_mix(native, mix)
        flags = 0x00080000 | (0x00020000 if loopback else 0)  # NOPERSIST, LOOPBACK
        if recorder._native_format:
            # Shared mode accepts the exact mix returned by this fresh client.
            # Leave Windows' own short or extensible allocation untouched.
            request = mix
            recorder.samplerate = hz
            recorder.channelmap = list(range(mix_channels))
            recorder._pcm_bits = pcm_bits
            recorder._sample_bytes = (pcm_bits or 32) // 8
        else:
            request = native._ffi.new("WAVEFORMATEXTENSIBLE *")
            packed = native._ffi.buffer(request, _WAVE_FORMAT_EXTENSIBLE.size)
            frame_bytes = channels * 4
            _WAVE_FORMAT_EXTENSIBLE.pack_into(
                packed, 0, 0xFFFE, channels, _CAPTURE_RATE, _CAPTURE_RATE * frame_bytes, frame_bytes, 32, 22, 32,
                mask if channels == mix_channels else 0, _FLOAT_SUBTYPE,
            )
            flags |= 0x00100000 | 0x80000000 | 0x08000000
        recorder._position_rate = hz if loopback else recorder.samplerate
        duration = int(blocksize / _CAPTURE_RATE * 10_000_000)
        if status := methods.Initialize(client, native._ole32.AUDCLNT_SHAREMODE_SHARED, flags,
                                        duration, 0, request, native._ffi.NULL):
            raise _SoundCardOpenError("Initialize", status)


def close_soundcard_recorder(manager, *, entered: bool) -> bool:
    """Return whether this call confirmed release of the original recorder."""
    native = sys.modules.get("soundcard.mediafoundation")
    if not isinstance(manager, getattr(native, "_Recorder", ())):
        # A compatible context manager may allocate resources before its
        # __enter__ raises.  Its __exit__ remains the only authoritative
        # cleanup owner and must run even when ``entered`` is false.
        manager.__exit__(*sys.exc_info())
        return True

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
