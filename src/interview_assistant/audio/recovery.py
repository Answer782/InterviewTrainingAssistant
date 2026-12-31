"""Bounded, per-input audio retained in RAM until ASR confirms the samples."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .types import AudioFrame

NS = 1_000_000_000
ASR_RATE = 16_000
# Secondary safety limits for tiny callbacks or abnormally wide devices.
MAX_BYTES = 64 * 1024 * 1024
MAX_BLOCKS = 16_384
MAX_EVICTED_RANGES = 4_096


@dataclass(frozen=True, slots=True)
class SentAudio:
    pcm: bytes
    captured_at_monotonic_ns: int
    capture_generation: int
    has_device_pcm: bool
    # Relative to the task that first admitted this block. Rebased on replay.
    end_sample: int

    @property
    def count(self):
        return len(self.pcm) // 2

    @property
    def start_sample(self):
        return self.end_sample - self.count

    def prefix_until(self, end_sample):
        removed = self.end_sample - end_sample
        return replace(self, pcm=self.pcm[:-2 * removed], end_sample=end_sample,
                       captured_at_monotonic_ns=max(
                           0, self.captured_at_monotonic_ns - removed * NS // ASR_RATE))

    def suffix(self, count):
        return replace(self, pcm=self.pcm[-2 * count:])


def _size(block):
    if isinstance(block, SentAudio):
        return block.count, ASR_RATE, len(block.pcm)
    if block.samples is None:
        return 0, 1, 0
    values = np.asarray(block.samples)
    return values.size // max(1, block.channels), max(1, block.sample_rate), values.nbytes


class AudioWindow:
    """FIFO measured in decoded sample time, independent of callback scheduling.

    Owned by the producer lock for the live queue, or solely by the event
    loop for unconfirmed sends. Capture timestamps still drive transcripts.
    """

    def __init__(self):
        self._blocks = deque()
        self._samples_by_rate: dict[int, int] = {}
        self._aligned = 0
        # Only unconfirmed sends track evictions. Store sample bounds, never
        # audio. Consecutive evictions normally form a single interval.
        self._evicted: deque[tuple[int, int]] = deque()
        # Older sparse gaps carry only a span and a count of actual samples.
        self._older: tuple[int, int, int] | None = None
        self.eviction_uncertain = False
        self.duration_ns = self.nbytes = 0
        # The most recent trim records which admission limit forced eviction.
        # Keep this as a small immutable tuple so diagnostics can copy it
        # without retaining audio blocks or exposing mutable queue state.
        self.last_trim_reasons: tuple[str, ...] = ()

    def __len__(self):
        return len(self._blocks)

    def __iter__(self):
        return iter(self._blocks)

    def __getitem__(self, index):
        return self._blocks[index]

    def clear(self):
        self._blocks.clear()
        self._samples_by_rate.clear()
        self._aligned = 0
        self._evicted.clear()
        self._older = None
        self.eviction_uncertain = False
        self.duration_ns = self.nbytes = 0
        self.last_trim_reasons = ()

    def _account(self, block, direction):
        samples, rate, size = _size(block)
        # Round the aggregate per rate, never each callback. A second made
        # up of 44,100 Hz packets must not cross the limit by a few ns.
        previous = self._samples_by_rate.get(rate, 0)
        current = previous + direction * samples
        if current:
            self._samples_by_rate[rate] = current
        else:
            self._samples_by_rate.pop(rate, None)
        self.duration_ns += round(current * NS / rate) - round(previous * NS / rate)
        self.nbytes += direction * size

    def append(self, block):
        self._account(block, 1)
        self._blocks.append(block)

    def appendleft(self, block):
        self._account(block, 1)
        self._blocks.appendleft(block)
        self._aligned = 0

    def popleft(self):
        block = self._blocks.popleft()
        if self._aligned:
            self._aligned -= 1
        self._account(block, -1)
        return block

    def take_for_send(self):
        # An already-open recorder can deliver a batch after a scheduling
        # stall, just like a warming or recovering one. Visit each batch once.
        if not self._aligned and len(self._blocks) > 1:
            self.align_burst_timing()
        return self.popleft()

    def exceeds(self, limit_ns):
        return (self.duration_ns > limit_ns or self.nbytes > MAX_BYTES
                or len(self) > MAX_BLOCKS)

    def _trim_reasons(self, limit_ns):
        reasons = []
        if self.duration_ns > limit_ns:
            reasons.append("duration")
        if self.nbytes > MAX_BYTES:
            reasons.append("bytes")
        if len(self) > MAX_BLOCKS:
            reasons.append("blocks")
        return tuple(reasons)

    def trim(self, limit_ns, *, track_evictions=False, partial_heads: set[int] | None = None):
        """Keep the newest samples and count each affected input block once.

        A recovery episode can trim the same packet on many callbacks. Its
        suffix stays in the locked FIFO until trimmed again or replayed.
        Remember only its identity, never an extra reference to device PCM.

        ``track_evictions`` is an unconfirmed-send operation.  It requires
        :class:`SentAudio` blocks because eviction ranges are expressed in the
        normalized ASR sample clock carried by ``start_sample`` and
        ``end_sample``.  Raw :class:`AudioFrame` instances use their device
        sample rate and have no normalized range, so rejecting that combination
        explicitly is safer than allowing an ``AttributeError`` or recording a
        misleading loss interval.
        """
        # Validate before popleft so an unsupported raw or mixed queue is
        # rejected without changing duration, byte accounting, or ownership.
        if track_evictions and any(not isinstance(block, SentAudio) for block in self._blocks):
            raise TypeError("track_evictions_requires_sent_audio")
        before, removed = self.duration_ns, 0
        reasons: set[str] = set()
        while self._blocks and self.exceeds(limit_ns):
            reasons.update(self._trim_reasons(limit_ns))
            head = self.popleft()
            if partial_heads is not None and id(head) in partial_heads:
                partial_heads.remove(id(head))
            else:
                removed += 1
            count, rate, size = _size(head)
            keep = 0
            if count and size and len(self) < MAX_BLOCKS and not self.exceeds(limit_ns):
                # Allow sub-nanosecond rounding at non-integral sample periods.
                keep = min(((limit_ns - self.duration_ns + 1) * rate) // NS,
                           (MAX_BYTES - self.nbytes) // (size // count), count - 1)
            if track_evictions:
                start, end = head.start_sample, head.end_sample - keep
                if self._evicted and self._evicted[-1][1] == start:
                    start = self._evicted.pop()[0]
                self._evicted.append((start, end))
                self._compact_evictions()
            if keep > 0:
                if isinstance(head, SentAudio):
                    tail = head.suffix(keep)
                else:
                    values = np.asarray(head.samples).reshape(-1, head.channels)[-keep:].copy()
                    tail = replace(head, samples=values)
                if partial_heads is not None:
                    partial_heads.add(id(tail))
                self.appendleft(tail)
                break
        self.last_trim_reasons = tuple(name for name in ("duration", "bytes", "blocks")
                                       if name in reasons)
        return removed, before - self.duration_ns

    def align_burst_timing(self):
        """Anchor delayed batches at their last observed arrival, preserving real gaps."""
        latest = None
        aligned = deque()
        for block in reversed(self._blocks):
            end = block.captured_at_monotonic_ns
            if latest is not None and end > latest:
                end = latest
                block = replace(block, captured_at_monotonic_ns=end)
            samples, rate, _ = _size(block)
            latest = max(0, end - round(samples * NS / rate))
            aligned.appendleft(block)
        self._blocks = aligned
        self._aligned = len(aligned)

    def _compact_evictions(self):
        while len(self._evicted) > MAX_EVICTED_RANGES:
            start, end = self._evicted.popleft()
            first, _, samples = self._older or (start, start, 0)
            self._older = first, end, samples + end - start

    def _acknowledge_older(self, begin, end):
        if self._older is None:
            return
        left, right, samples = self._older
        overlap = min(end, right) - max(begin, left)
        if overlap <= 0:
            return
        if begin <= left and end >= right:
            self._older = None
            self.eviction_uncertain = False
            return
        # A partial terminal can touch an unknown mix of device and idle
        # samples in the compacted prefix. Report only a lower bound and
        # retain the quality warning, never charge the idle spans as loss.
        self.eviction_uncertain = True
        self._older = (end if begin <= left else left, begin if end >= right else right,
                       max(0, samples - overlap))

    def take_evicted_ns(self):
        """Report only samples that were still unconfirmed when the connection ended."""
        samples = sum(end - start for start, end in self._evicted)
        if self._older is not None:
            samples += self._older[2]
            self._older = None
        self.eviction_uncertain = False
        self._evicted.clear()
        return samples * NS // ASR_RATE

    def acknowledge(self, end_sample, *, begin_sample=0):
        """Remove [begin, end) only. Another sentence may still own an earlier span."""
        if end_sample <= begin_sample:
            return
        self._acknowledge_older(begin_sample, end_sample)
        if self._evicted and self._evicted[0][0] < end_sample and self._evicted[-1][1] > begin_sample:
            gaps = deque()
            for start, end in self._evicted:
                if end <= begin_sample or start >= end_sample:
                    gaps.append((start, end))
                    continue
                if start < begin_sample:
                    gaps.append((start, begin_sample))
                if end > end_sample:
                    gaps.append((end_sample, end))
            self._evicted = gaps
            self._compact_evictions()
        # Keep the common prefix path proportional to the number of confirmed
        # packets. Only out-of-order finals have to step over earlier packets.
        held = None
        if self._blocks and self._blocks[0].start_sample < begin_sample:
            held = deque()
            while self._blocks and self._blocks[0].end_sample <= begin_sample:
                held.append(self._blocks.popleft())  # Still accounted, restored below.
            if self._blocks and self._blocks[0].start_sample < begin_sample:
                prefix = self._blocks[0].prefix_until(begin_sample)
                held.append(prefix)
                self._account(prefix, 1)
        while self._blocks:
            head = self._blocks[0]
            remaining = head.end_sample - end_sample
            if remaining >= head.count:
                break
            self.popleft()
            if remaining > 0:
                self.appendleft(head.suffix(remaining))
                break
        if held:
            self._blocks.extendleft(reversed(held))
            # Splitting one frame in two must not bypass the block guard.
            if len(self) > MAX_BLOCKS:
                self.trim(self.duration_ns, track_evictions=True)
