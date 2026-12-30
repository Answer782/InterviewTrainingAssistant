"""Confirmed speaker transcripts and a fixed acoustic-time request boundary.

The existing conversation owner may own this projection after the existing
writer acknowledges raw sources. This module owns no database, question ID,
answer, task or provider. Raw revisions are immutable; prompt selection is a
separate view, and a request snapshot never changes when a late final arrives.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from ..pipeline.question_assembler import join_question_fragments

MAX_CONFIRMED_RECORDS = 16_384
MAX_CONFIRMED_BYTES = 32 * 1024 * 1024
MAX_JOIN_WAIT_NS = 500_000_000
RECENT_SPOKEN_SOURCE_LIMIT = 128
RECENT_INTERVIEWER_SOURCE_LIMIT = 10
SUMMARY_INTERVIEWER_SOURCE_LIMIT = RECENT_INTERVIEWER_SOURCE_LIMIT
TRANSCRIPT_DISPLAY_SOURCE_LIMIT = 300


class TranscriptSpeaker(StrEnum):
    INTERVIEWER = "INTERVIEWER"
    CANDIDATE = "CANDIDATE"


def confirmed_display_rows(fragments: Iterable[tuple[str, str, int]]) -> list[tuple[str, str]]:
    """Only a worker-assigned negative turn can unite teacher fragments."""
    rows: list[tuple[str, list[str]]] = []
    groups: dict[tuple[str, int], list[str]] = {}
    for speaker, text, turn in fragments:
        if speaker != TranscriptSpeaker.CANDIDATE and not (
                speaker == TranscriptSpeaker.INTERVIEWER and type(turn) is int and turn < 0):
            rows.append((speaker, [text]))
        elif text.strip():
            key = (speaker, turn)
            if key not in groups:
                groups[key] = []
                rows.append((speaker, groups[key]))
            groups[key].append(" ".join(text.splitlines()))
    return [(speaker, join_question_fragments(parts) if len(parts) > 1 else parts[0])
            for speaker, parts in rows]


@dataclass(frozen=True, slots=True)
class TranscriptScope:
    project_id: str
    pack_epoch: str
    session_id: str

    def __post_init__(self) -> None:
        if any(type(value) is not str or not value or len(value) > 256
               for value in (self.project_id, self.pack_epoch, self.session_id)):
            raise ValueError("transcript_scope_invalid")


@dataclass(frozen=True, slots=True)
class ConfirmedTranscript:
    """One raw final; role comes from the verified device lane, never text.

    ``received_ns`` is the first local receipt of this exact final, retained
    across writer retries. Capture clocks, rather than receipt order, determine
    the conversation ordering. No confidence is fabricated for cloud ASR.
    """

    scope: TranscriptScope
    speaker: TranscriptSpeaker
    capture_id: str
    capture_generation: int
    utterance_id: str
    segment_revision: int
    raw_text: str
    start_ns: int
    end_ns: int
    received_ns: int
    # Only the outgoing prompt may contain an unconfirmed microphone snapshot.
    is_partial: bool = False

    def __post_init__(self) -> None:
        if type(self.is_partial) is not bool or (self.is_partial and self.speaker != TranscriptSpeaker.CANDIDATE):
            raise ValueError("invalid_partial_transcript")
        if type(self.scope) is not TranscriptScope or type(self.speaker) is not TranscriptSpeaker:
            raise ValueError("transcript_source_invalid")
        if any(type(value) is not str or not value or len(value) > 256
               for value in (self.capture_id, self.utterance_id)):
            raise ValueError("transcript_identity_invalid")
        if any(type(value) is not int or value < 0 for value in (
                self.capture_generation, self.segment_revision,
                self.start_ns, self.end_ns, self.received_ns)):
            raise ValueError("transcript_clock_or_revision_invalid")
        if self.end_ns < self.start_ns:
            raise ValueError("transcript_clock_inverted")
        # An empty final may settle ASR ownership elsewhere. Every nonempty
        # final, including fillers and whitespace, remains unchanged here.
        if type(self.raw_text) is not str or not self.raw_text:
            raise ValueError("transcript_empty_final")

    @property
    def source_key(self) -> tuple[TranscriptSpeaker, str, int, str]:
        return self.speaker, self.capture_id, self.capture_generation, self.utterance_id

    @property
    def revision_key(self) -> tuple[TranscriptSpeaker, str, int, str, int]:
        return (*self.source_key, self.segment_revision)

    @property
    def source(self) -> str:
        return "microphone" if self.speaker is TranscriptSpeaker.CANDIDATE else "loopback"


@dataclass(frozen=True, slots=True)
class InterviewerFinalJoin:
    """A fixed receipt deadline and capture boundary, without a timer owner.

    The caller waits only for already observed candidate speech which can
    precede this interviewer utterance. It must freeze once at/before deadline
    and keep the result on the original request; later ledger changes cannot
    trigger a request or revise that frozen context.
    """

    interviewer: ConfirmedTranscript
    deadline_ns: int

    def __post_init__(self) -> None:
        if (type(self.interviewer) is not ConfirmedTranscript
                or self.interviewer.speaker is not TranscriptSpeaker.INTERVIEWER
                or type(self.deadline_ns) is not int
                or not self.interviewer.received_ns <= self.deadline_ns
                <= self.interviewer.received_ns + MAX_JOIN_WAIT_NS):
            raise ValueError("transcript_join_invalid")

    @classmethod
    def begin(cls, interviewer: ConfirmedTranscript, *, wait_ns: int = MAX_JOIN_WAIT_NS):
        if type(wait_ns) is not int or not 0 <= wait_ns <= MAX_JOIN_WAIT_NS:
            raise ValueError("transcript_join_wait_invalid")
        return cls(interviewer, interviewer.received_ns + wait_ns)

    def remaining_ns(self, now_ns: int) -> int:
        if type(now_ns) is not int or now_ns < self.interviewer.received_ns:
            raise ValueError("transcript_join_clock_invalid")
        return max(0, self.deadline_ns - now_ns)


class ConfirmedTranscriptLedger:
    """Bounded append-only raw projection borrowed by ConversationCoordinator.

    Capacity failure explicitly refuses admission without evicting originals.
    A failed admission must remain with the existing source/writer owner.
    Revisions and stale receipt attempts never overwrite recognized text.
    """

    def __init__(self, scope: TranscriptScope, *, max_records: int = MAX_CONFIRMED_RECORDS,
                 max_bytes: int = MAX_CONFIRMED_BYTES) -> None:
        if type(scope) is not TranscriptScope:
            raise ValueError("transcript_scope_invalid")
        if (type(max_records) is not int or not 1 <= max_records <= MAX_CONFIRMED_RECORDS
                or type(max_bytes) is not int or not 1 <= max_bytes <= MAX_CONFIRMED_BYTES):
            raise ValueError("transcript_capacity_invalid")
        self.scope = scope
        self._max_records = max_records
        self._max_bytes = max_bytes
        self._records: dict[tuple, ConfirmedTranscript] = {}
        self._latest: dict[tuple, ConfirmedTranscript] = {}
        self._bytes = 0

    def append_confirmed(self, record: ConfirmedTranscript) -> bool:
        """Append after durable ACK; exact retries are idempotent.

        Older revisions are retained as raw provenance but cannot displace the
        latest projection. Source admission must independently fence a retired
        capture generation before invoking this method.
        """
        if type(record) is not ConfirmedTranscript or record.scope != self.scope or record.is_partial:
            raise ValueError("transcript_scope_mismatch")
        existing = self._records.get(record.revision_key)
        if existing is not None:
            if existing != record:
                raise ValueError("transcript_revision_conflict")
            return False
        size = len(record.raw_text.encode("utf-8"))
        if len(self._records) >= self._max_records or self._bytes + size > self._max_bytes:
            raise ValueError("transcript_ledger_capacity")
        self._records[record.revision_key] = record
        self._bytes += size
        previous = self._latest.get(record.source_key)
        if previous is None or record.segment_revision > previous.segment_revision:
            self._latest[record.source_key] = record
        return True

    def raw_records(self) -> tuple[ConfirmedTranscript, ...]:
        return tuple(self._records.values())

    @staticmethod
    def _order(record: ConfirmedTranscript) -> tuple:
        return (record.start_ns, record.end_ns, record.speaker.value,
                record.capture_id, record.capture_generation, record.utterance_id)

    def latest_records(self) -> tuple[ConfirmedTranscript, ...]:
        return tuple(sorted(self._latest.values(), key=self._order))

    def freeze_candidate_context(self, join: InterviewerFinalJoin, *, now_ns: int
                                 ) -> tuple[ConfirmedTranscript, ...]:
        """Freeze candidate finals available by the fixed first-receipt budget.

        A later correction cannot erase a revision which was available at the
        original cutoff. Select the highest eligible revision as of that time.
        An interrupted candidate utterance remains eligible by its start clock;
        overlap can be labelled with ``overlaps_interviewer``. No cloud return
        ordering moves a later-started utterance before the follow-up.
        """
        if type(join) is not InterviewerFinalJoin or join.interviewer.scope != self.scope:
            raise ValueError("transcript_join_scope_mismatch")
        join.remaining_ns(now_ns)
        receipt_cutoff = min(now_ns, join.deadline_ns)
        latest: dict[tuple, ConfirmedTranscript] = {}
        for record in self._records.values():
            if (record.speaker is not TranscriptSpeaker.CANDIDATE
                    or record.received_ns > receipt_cutoff
                    or record.start_ns > join.interviewer.start_ns):
                continue
            previous = latest.get(record.source_key)
            if previous is None or record.segment_revision > previous.segment_revision:
                latest[record.source_key] = record
        return tuple(sorted(latest.values(), key=self._order))

    def freeze_confirmed_context(self, join: InterviewerFinalJoin, *, now_ns: int
                                 ) -> tuple[ConfirmedTranscript, ...]:
        """Both speakers as of the original final's receipt/capture boundary."""
        if type(join) is not InterviewerFinalJoin or join.interviewer.scope != self.scope:
            raise ValueError('transcript_join_scope_mismatch')
        join.remaining_ns(now_ns)
        receipt_cutoff = min(now_ns, join.deadline_ns)
        latest = {}
        for record in self._records.values():
            capture_cutoff = (join.interviewer.start_ns
                              if record.speaker is TranscriptSpeaker.CANDIDATE
                              else join.interviewer.end_ns)
            if record.received_ns > receipt_cutoff or record.start_ns > capture_cutoff:
                continue
            previous = latest.get(record.source_key)
            if previous is None or record.segment_revision > previous.segment_revision:
                latest[record.source_key] = record
        return tuple(sorted(latest.values(), key=self._order))

    @staticmethod
    def overlaps_interviewer(record: ConfirmedTranscript, join: InterviewerFinalJoin) -> bool:
        """Preserve an interrupted candidate utterance without guessing words."""
        return (record.start_ns <= join.interviewer.start_ns < record.end_ns)
