"""Bounded, disposable storage for one interview session.

The caller owns question assembly, provider tasks and cancellation. This store
only accepts their current identities and keeps immutable reading snapshots;
normal completion needs no disk write or durable acknowledgement.
"""

from __future__ import annotations

from .. import _course as course

from bisect import bisect_left, bisect_right, insort
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from heapq import merge
from itertools import islice
from threading import RLock
from uuid import uuid4

from ..answer_preferences import AnswerExpressionPreferences
from ..asr.cloud_protocol import MAX_CLOUD_TASK_FINALS
from ..domain import AnswerBasis, AnswerStatus
from ..session.speaker_transcripts import (
    RECENT_SPOKEN_SOURCE_LIMIT,
    SUMMARY_INTERVIEWER_SOURCE_LIMIT,
    ConfirmedTranscript,
    TranscriptScope,
    TranscriptSpeaker,
)

# Both live cloud tasks fit by count. A separate UTF-8 budget covers the raw
# and display bodies together, including revisions and replacement tasks.
MAX_SESSION_TRANSCRIPT_RECORDS = 2 * MAX_CLOUD_TASK_FINALS
MAX_SESSION_TRANSCRIPT_BYTES = 64 * 1024 * 1024


class SessionCapacityError(ValueError):
    """The current session is full; existing content has not been evicted."""


@dataclass(frozen=True, slots=True)
class MemoryQuestion:
    question_id: str
    revision: int
    raw_text: str
    display_text: str
    answer_id: str = ""
    answer_text: str = ""
    status: AnswerStatus = AnswerStatus.QUEUED
    recovery_attempted: bool = False
    fixed_card_status: str = ""
    fixed_card_id: str = ""
    local_references: tuple[tuple[str, str, str], ...] = ()
    manual: bool = False
    answer_basis: AnswerBasis = AnswerBasis.UNKNOWN
    is_screenshot: bool = False
    completed_at: datetime | None = None
    answer_preferences: AnswerExpressionPreferences | None = None


@dataclass(frozen=True, slots=True)
class MemoryTranscript:
    raw: ConfirmedTranscript
    display_text: str
    display_turn: int = 0


@dataclass(frozen=True, slots=True)
class MemorySummary:
    text: str
    sources: tuple[ConfirmedTranscript, ...]
    is_fact_source: bool = False


@dataclass(frozen=True, slots=True, order=True)
class _AcousticPosition:
    start_ns: int
    received_ns: int
    source_order: int
    revision: int
    item: MemoryTranscript = field(compare=False)


@dataclass(frozen=True, slots=True)
class _SummaryState:
    text: str
    candidate_start_ns: int = -1
    candidate_received_ns: int = -1
    interviewer_start_ns: int = -1

    @property
    def interviewer_only(self) -> bool:
        return self.candidate_start_ns == -1


@dataclass(frozen=True, slots=True)
class SpokenPromptContext:
    recent: tuple[ConfirmedTranscript, ...]
    interviewer_recent: tuple[ConfirmedTranscript, ...] | None = None
    summary: str = ""
    interviewer_only_summary: bool = False


@dataclass(frozen=True, slots=True)
class SpokenSummaryPlan:
    previous_text: str
    _base: _SummaryState | None = field(repr=False)
    _extends_base: bool = field(repr=False)

    @property
    def previous_includes_candidate(self) -> bool:
        return self._extends_base and self._base is not None and not self._base.interviewer_only


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    scope: TranscriptScope
    questions: tuple[MemoryQuestion, ...]
    transcripts: tuple[MemoryTranscript, ...]
    summary: MemorySummary | None

    @property
    def complete_answers(self) -> tuple[MemoryQuestion, ...]:
        return tuple(q for q in self.questions if q.status is AnswerStatus.COMPLETE)

    @property
    def latest_transcripts(self) -> tuple[MemoryTranscript, ...]:
        return self.select_latest_transcripts()

    def select_latest_transcripts(
        self, *, candidate_receipt_deadline_ns: int | None = None,
        candidate_onset_deadline_ns: int | None = None,
    ) -> tuple[MemoryTranscript, ...]:
        latest: dict[tuple, MemoryTranscript] = {}
        for item in self.transcripts:
            if item.raw.speaker is TranscriptSpeaker.CANDIDATE and (
                (candidate_receipt_deadline_ns is not None and item.raw.received_ns > candidate_receipt_deadline_ns)
                or (candidate_onset_deadline_ns is not None and item.raw.start_ns > candidate_onset_deadline_ns)
            ):
                continue
            previous = latest.get(item.raw.source_key)
            if previous is None or item.raw.segment_revision > previous.raw.segment_revision:
                latest[item.raw.source_key] = item
        return tuple(latest.values())


def _text_bytes(*values: str) -> int:
    return sum(len(value.encode("utf-8")) for value in values)


def _question_bytes(question: MemoryQuestion) -> int:
    return _text_bytes(question.raw_text, question.display_text, question.answer_text)


class InMemorySessionStore:
    """One session, one current revision per question, no recovery persistence.

    All mutations share the same short synchronous lock as ``clear``. An old
    callback therefore cannot restore discarded content after END or start.
    Limits also cover incomplete/cancelled questions and raw correction records,
    rather than leaving a second unbounded collection beside completed history.
    """

    def __init__(self, *, max_questions: int = 1024,
                 max_body_bytes: int = 64 * 1024 * 1024,
                 max_transcript_bytes: int = MAX_SESSION_TRANSCRIPT_BYTES,
                 max_transcript_records: int = MAX_SESSION_TRANSCRIPT_RECORDS) -> None:
        if min(max_questions, max_body_bytes, max_transcript_bytes,
               max_transcript_records) <= 0:
            raise ValueError("session_capacity_must_be_positive")
        self._max_questions = max_questions
        self._max_body_bytes = max_body_bytes
        self._max_transcript_bytes = max_transcript_bytes
        self._max_transcript_records = max_transcript_records
        self._lock = RLock()
        self._scope: TranscriptScope | None = None
        self._questions: dict[str, MemoryQuestion] = {}
        self._transcripts: dict[tuple, MemoryTranscript] = {}
        self._latest_transcripts: dict[tuple, MemoryTranscript] = {}
        self._acoustic_latest: dict[TranscriptSpeaker, list[_AcousticPosition]] = {
            speaker: [] for speaker in TranscriptSpeaker}
        self._acoustic_latest_by_source: dict[tuple, _AcousticPosition] = {}
        self._candidate_revisions: list[_AcousticPosition] = []
        self._candidate_revisions_by_source: dict[tuple, list[MemoryTranscript]] = {}
        self._max_candidate_duration_ns = 0
        self._acoustic_uncovered: dict[TranscriptSpeaker, list[_AcousticPosition]] = {
            speaker: [] for speaker in TranscriptSpeaker}
        self._summary: _SummaryState | None = None
        self._summary_sources: set[ConfirmedTranscript] = set()
        self._summary_snapshot: MemorySummary | None = None
        self._body_bytes = 0
        self._transcript_bytes = 0

    def start(self, project_id: str, pack_epoch: str) -> TranscriptScope:
        """Discard the previous session and bind a fresh UUID to this pack."""
        scope = TranscriptScope(project_id, pack_epoch, str(uuid4()))
        with self._lock:
            self.clear()
            self._scope = scope
        return scope

    def clear(self, scope: TranscriptScope | None = None) -> None:
        """Revoke the active session, or only the specified session if still current."""
        with self._lock:
            if scope is not None and scope != self._scope:
                return
            self._scope = None
            self._questions.clear()
            self._transcripts.clear()
            self._latest_transcripts.clear()
            self._acoustic_latest_by_source.clear()
            self._candidate_revisions.clear()
            self._candidate_revisions_by_source.clear()
            self._max_candidate_duration_ns = 0
            for columns in (self._acoustic_latest, self._acoustic_uncovered):
                for rows in columns.values():
                    rows.clear()
            self._summary = None
            self._summary_sources.clear()
            self._summary_snapshot = None
            self._body_bytes = self._transcript_bytes = 0

    def _current(self, scope: TranscriptScope, question_id: str,
                 revision: int) -> MemoryQuestion | None:
        question = self._questions.get(question_id) if scope == self._scope else None
        return question if question is not None and question.revision == revision else None

    def _save_question(self, question: MemoryQuestion) -> None:
        previous = self._questions.get(question.question_id)
        total = self._body_bytes + _question_bytes(question)
        if previous is not None:
            total -= _question_bytes(previous)
        elif len(self._questions) >= self._max_questions:
            raise SessionCapacityError("session_question_capacity")
        if total > self._max_body_bytes:
            raise SessionCapacityError("session_body_capacity")
        self._questions[question.question_id] = question
        self._body_bytes = total

    def put_question(self, scope: TranscriptScope, question_id: str, revision: int,
                     raw_text: str, *, display_text: str | None = None, manual: bool = False,
                     is_screenshot: bool = False,
                     answer_preferences: AnswerExpressionPreferences | None = None) -> bool:
        """Store assembler output; a higher revision invalidates the old answer.

        The assembler decides whether text belongs to this question. Equal and
        older revisions cannot edit a stored question or revive cancellation.
        """
        with self._lock:
            if scope != self._scope:
                return False
            previous = self._questions.get(question_id)
            if previous is not None and revision <= previous.revision:
                return False
            if not question_id or revision < 0:
                raise ValueError("session_question_identity_invalid")
            self._save_question(MemoryQuestion(question_id, revision, raw_text,
                                               raw_text if display_text is None else display_text,
                                                recovery_attempted=bool(previous and previous.recovery_attempted),
                                               manual=manual, is_screenshot=is_screenshot,
                                               answer_preferences=(previous.answer_preferences if previous is not None
                                                                   else answer_preferences)))
            return True

    def begin_answer(self, scope: TranscriptScope, question_id: str, revision: int,
                     answer_id: str | None = None) -> str | None:
        """Begin at most one answer for the current question revision."""
        with self._lock:
            question = self._current(scope, question_id, revision)
            if question is None or question.status is not AnswerStatus.QUEUED:
                return None
            answer_id = answer_id or str(uuid4())
            self._save_question(replace(question, answer_id=answer_id,
                                        status=AnswerStatus.STREAMING))
            return answer_id

    def fail_preparation(self, scope: TranscriptScope, question_id: str, revision: int) -> None:
        """Finish the current revision before it has a physical answer identity."""
        with self._lock:
            question = self._current(scope, question_id, revision)
            if question is not None and question.status is AnswerStatus.QUEUED:
                self._save_question(replace(question, status=AnswerStatus.FAILED))

    def append_answer(self, scope: TranscriptScope, question_id: str, revision: int,
                      answer_id: str, text: str) -> bool:
        with self._lock:
            question = self._current(scope, question_id, revision)
            if (question is None or question.answer_id != answer_id
                    or question.status is not AnswerStatus.STREAMING):
                return False
            self._save_question(replace(question, answer_text=question.answer_text + text))
            return True

    def _retry_target(self, scope: TranscriptScope, question_id: str, revision: int,
                      answer_id: str) -> MemoryQuestion | None:
        question = self._current(scope, question_id, revision)
        if (question is None or question.answer_id != answer_id or question.recovery_attempted
                or question.status is not AnswerStatus.STREAMING):
            return None
        return question

    def answer_retry_available(self, scope: TranscriptScope, question_id: str, revision: int,
                               answer_id: str) -> bool:
        with self._lock:
            return self._retry_target(scope, question_id, revision, answer_id) is not None

    def claim_answer_retry(self, scope: TranscriptScope, question_id: str, revision: int,
                           answer_id: str) -> bool:
        """Spend the sole retry on the current answer, including future revisions."""
        with self._lock:
            question = self._retry_target(scope, question_id, revision, answer_id)
            if question is None:
                return False
            self._questions[question_id] = replace(question, recovery_attempted=True)
            return True

    def complete_answer(self, scope: TranscriptScope, question_id: str, revision: int,
                        answer_id: str, *, status: AnswerStatus = AnswerStatus.COMPLETE,
                        fixed_card_status: str = "", fixed_card_id: str = "",
                        local_references: tuple[tuple[str, str, str], ...] = (),
                        answer_basis: AnswerBasis = AnswerBasis.UNKNOWN,
                        completed_at: datetime | None = None) -> bool:
        """Record one terminal result; only nonempty normal finals are history."""
        if status not in (AnswerStatus.COMPLETE, AnswerStatus.FAILED,
                          AnswerStatus.CANCELLED, AnswerStatus.TRUNCATED):
            raise ValueError("session_answer_terminal_status_required")
        with self._lock:
            question = self._current(scope, question_id, revision)
            if (question is None or question.answer_id != answer_id
                    or question.status is not AnswerStatus.STREAMING):
                return False
            if status is AnswerStatus.COMPLETE and not question.answer_text.strip():
                status = AnswerStatus.FAILED
            if status is AnswerStatus.COMPLETE:
                question = replace(question, fixed_card_status=fixed_card_status, fixed_card_id=fixed_card_id,
                                   local_references=local_references, answer_basis=answer_basis,
                                   completed_at=completed_at or datetime.now(UTC))
            self._save_question(replace(question, status=status))
            if status is AnswerStatus.COMPLETE:
                # A successful revision is the newest answer even when it reuses an older question ID.
                self._questions[question_id] = self._questions.pop(question_id)
            return True

    def cancel_question(self, scope: TranscriptScope, question_id: str, revision: int) -> bool:
        with self._lock:
            question = self._current(scope, question_id, revision)
            if question is None or question.status is AnswerStatus.CANCELLED:
                return False
            self._save_question(replace(question, status=AnswerStatus.CANCELLED))
            return True

    def transcript_matches(self, record: ConfirmedTranscript) -> tuple[MemoryTranscript | None, MemoryTranscript | None]:
        """Look up this exact revision and the latest revision of the same source."""
        with self._lock:
            if record.scope != self._scope:
                return None, None
            return self._transcripts.get(record.revision_key), self._latest_transcripts.get(record.source_key)

    def record_transcript(self, record: ConfirmedTranscript, *,
                          display_text: str | None = None, display_turn: int = 0) -> bool:
        """Keep every distinct raw revision, with optional separate display text.

        Raw revision identity is immutable. Exact source retries are no-ops;
        differing raw data under the same revision is a producer conflict.
        """
        with self._lock:
            if record.scope != self._scope or record.is_partial:
                return False
            previous = self._transcripts.get(record.revision_key)
            if previous is not None:
                if previous.raw != record:
                    raise ValueError("session_transcript_revision_conflict")
                return False
            item = MemoryTranscript(record, record.raw_text if display_text is None else display_text, display_turn)
            total = self._transcript_bytes + _text_bytes(record.raw_text, item.display_text)
            if (len(self._transcripts) >= self._max_transcript_records
                    or total > self._max_transcript_bytes):
                raise SessionCapacityError("session_transcript_capacity")
            self._transcripts[record.revision_key] = item
            self._transcript_bytes = total
            latest = self._latest_transcripts.get(record.source_key)
            previous_position = self._acoustic_latest_by_source.get(record.source_key)
            position = _AcousticPosition(
                record.start_ns, record.received_ns,
                previous_position.source_order if previous_position is not None else len(self._latest_transcripts),
                record.segment_revision, item,
            )
            if record.speaker is TranscriptSpeaker.CANDIDATE:
                self._max_candidate_duration_ns = max(self._max_candidate_duration_ns, record.end_ns - record.start_ns)
                insort(self._candidate_revisions, position)
                if latest is not None:
                    self._candidate_revisions_by_source.setdefault(record.source_key, [latest]).append(item)
            if latest is None or record.segment_revision > latest.raw.segment_revision:
                self._latest_transcripts[record.source_key] = item
                self._acoustic_latest_by_source[record.source_key] = position
                latest_positions = self._acoustic_latest[record.speaker]
                uncovered = self._acoustic_uncovered[record.speaker]
                invalidates_summary = bool(latest and latest.raw in self._summary_sources)
                if previous_position is not None:
                    latest_positions.pop(bisect_left(latest_positions, previous_position))
                    if not invalidates_summary:
                        uncovered.pop(bisect_left(uncovered, previous_position))
                insort(latest_positions, position)
                insort(uncovered, position)
                # Only superseding a covered source can invalidate the current
                # summary. Independent speech and older revisions keep it usable.
                if self._summary is not None and invalidates_summary:
                    self._body_bytes -= _text_bytes(self._summary.text)
                    self._summary = None
                    self._summary_snapshot = None
                    self._restore_uncovered()
            return True

    @staticmethod
    def _candidate_before(record: ConfirmedTranscript, receipt_ns: int | None,
                          onset_ns: int | None) -> bool:
        return ((receipt_ns is None or record.received_ns <= receipt_ns)
                and (onset_ns is None or record.start_ns <= onset_ns))

    def _candidate_as_of(self, receipt_ns: int | None,
                         onset_ns: int | None) -> Iterable[_AcousticPosition]:
        if receipt_ns is None and onset_ns is None:
            yield from reversed(self._acoustic_latest[TranscriptSpeaker.CANDIDATE])
            return
        index = self._candidate_revisions
        stop = len(index) if onset_ns is None else bisect_right(index, onset_ns, key=lambda row: row.start_ns)
        eligible_by_source: dict[tuple, MemoryTranscript] = {}
        for i in range(stop - 1, -1, -1):
            position = index[i]
            raw = position.item.raw
            if receipt_ns is not None and raw.received_ns > receipt_ns:
                continue
            key = raw.source_key
            if key not in eligible_by_source:
                latest = self._latest_transcripts[key]
                if not self._candidate_before(latest.raw, receipt_ns, onset_ns):
                    # Keep the best eligible revision of this exact source,
                    # even when a later correction moved its acoustic time.
                    latest = max(
                        (item for item in self._candidate_revisions_by_source[key]
                         if self._candidate_before(item.raw, receipt_ns, onset_ns)),
                        key=lambda item: item.raw.segment_revision,
                    )
                eligible_by_source[key] = latest
            if eligible_by_source[key] is position.item:
                yield position

    def _interviewer_rows(self, excluded_sources, onset_ns=None):
        rows = self._acoustic_latest[TranscriptSpeaker.INTERVIEWER]
        end = len(rows) if onset_ns is None else bisect_right(rows, onset_ns, key=lambda row: row.start_ns)
        return (row for index in range(end - 1, -1, -1)
                if (row := rows[index]).item.raw.source_key not in excluded_sources)

    def _recent_spoken(self, *, include_candidate: bool, use_summary: bool,
                       receipt_ns: int | None = None, onset_ns: int | None = None,
                       interviewer_limit: int | None = None, interviewer_onset_ns: int | None = None,
                       excluded_interviewer_sources: frozenset = frozenset()) -> tuple[ConfirmedTranscript, ...]:
        def interviewer_rows():
            return (row for row in self._interviewer_rows(excluded_interviewer_sources, interviewer_onset_ns)
                    if not use_summary or row.item.raw not in self._summary_sources)

        rows = interviewer_rows()
        if include_candidate:
            candidate = (row for row in self._candidate_as_of(receipt_ns, onset_ns)
                         if not use_summary or row.item.raw not in self._summary_sources)
            rows = merge(rows, candidate, reverse=True)
        if interviewer_limit is None:
            chosen = tuple(islice(rows, RECENT_SPOKEN_SOURCE_LIMIT))
        else:
            # Bound the original window before removing covered sources. An
            # in-flight or partial summary can leave gaps,
            # but a gap must never pull a much older source into this prompt.
            interviewers = tuple(
                row for row in islice(self._interviewer_rows(excluded_interviewer_sources, interviewer_onset_ns),
                                      interviewer_limit)
                if not use_summary or row.item.raw not in self._summary_sources
            )
            # Reserve the requested interviewer slots even in a long stretch
            # of candidate speech. Keep candidates from the existing mixed tail.
            if isinstance(excluded_interviewer_sources, course.SpeechExclusions):
                rows = (row for row in rows if row.item.raw.source_key not in excluded_interviewer_sources)
            oldest = interviewers[-1] if len(interviewers) == interviewer_limit else None
            candidate_tail = (row for row in islice(rows, RECENT_SPOKEN_SOURCE_LIMIT)
                              if row.item.raw.speaker == TranscriptSpeaker.CANDIDATE
                              and (oldest is None or row >= oldest))
            chosen = tuple(merge(interviewers, islice(candidate_tail, RECENT_SPOKEN_SOURCE_LIMIT - len(interviewers)),
                                 reverse=True))
        return tuple(row.item.raw for row in reversed(chosen))

    def exclude_course_summary(self, changed):
        with self._lock:
            if self._summary is not None and self._summary_covers_source(changed):
                self._body_bytes -= _text_bytes(self._summary.text)
                self._summary = None
                self._summary_snapshot = None
                self._restore_uncovered()

    def _summary_covers_source(self, source_keys) -> bool:
        if isinstance(source_keys, course.SpeechExclusions):
            # Extra sources never enter summaries; promotion revokes stale coverage.
            source_keys = source_keys.current
        return any((item := self._latest_transcripts.get(key)) is not None and item.raw in self._summary_sources
                   for key in source_keys)

    def spoken_prompt_context(
        self, scope: TranscriptScope, *, include_candidate: bool,
        candidate_receipt_deadline_ns: int | None,
        candidate_onset_deadline_ns: int | None, include_summary: bool = True,
        interviewer_limit: int | None = None, interviewer_onset_deadline_ns: int | None = None,
        excluded_interviewer_sources: frozenset = frozenset(),
    ) -> SpokenPromptContext:
        """Read only the bounded acoustic tail and the current summary provenance."""
        with self._lock:
            if scope != self._scope:
                return SpokenPromptContext(())
            summary = self._summary if include_summary else None
            if summary is not None and not summary.interviewer_only and (
                not include_candidate
                or (candidate_receipt_deadline_ns is not None
                    and summary.candidate_received_ns > candidate_receipt_deadline_ns)
                or (candidate_onset_deadline_ns is not None
                    and summary.candidate_start_ns > candidate_onset_deadline_ns)
            ):
                summary = None
            if summary is not None and (self._summary_covers_source(excluded_interviewer_sources)
                    or (interviewer_onset_deadline_ns is not None
                        and summary.interviewer_start_ns > interviewer_onset_deadline_ns)
                    or (interviewer_limit is not None and any(
                        row.item.raw in self._summary_sources for row in islice(
                            self._interviewer_rows(excluded_interviewer_sources, interviewer_onset_deadline_ns),
                            min(interviewer_limit, SUMMARY_INTERVIEWER_SOURCE_LIMIT))))):
                # An old revision can make one of its summarized utterances
                # current or recent again. Keep the exact source on this turn.
                summary = None
            interviewer_selection = dict(interviewer_limit=interviewer_limit,
                                         interviewer_onset_ns=interviewer_onset_deadline_ns,
                                         excluded_interviewer_sources=excluded_interviewer_sources)
            recent = self._recent_spoken(
                include_candidate=include_candidate, use_summary=summary is not None,
                receipt_ns=candidate_receipt_deadline_ns, onset_ns=candidate_onset_deadline_ns,
                **interviewer_selection,
            )
            interviewer_summary = summary is not None and summary.interviewer_only
            interviewer_recent = None
            if include_candidate and (summary is not None and not interviewer_summary
                                      or any(item.speaker is TranscriptSpeaker.CANDIDATE for item in recent)):
                interviewer_recent = self._recent_spoken(include_candidate=False, use_summary=interviewer_summary,
                                                         **interviewer_selection)
            return SpokenPromptContext(recent, interviewer_recent, summary.text if summary is not None else "",
                                       interviewer_summary)

    @contextmanager
    def spoken_summary_candidates(self, scope: TranscriptScope, *, include_candidate: bool,
                                  interviewer_limit: int | None = None,
                                  excluded_interviewer_sources: frozenset = frozenset()):
        """Yield oldest unsummarized records until the recent window, under one read."""
        with self._lock:
            if scope != self._scope:
                yield None, ()
                return
            speakers = tuple(TranscriptSpeaker) if include_candidate else (TranscriptSpeaker.INTERVIEWER,)
            recent = tuple(islice(merge(
                *(reversed(self._acoustic_latest[speaker]) for speaker in speakers), reverse=True,
            ), RECENT_SPOKEN_SOURCE_LIMIT))
            mixed_cutoff = recent[-1] if len(recent) == RECENT_SPOKEN_SOURCE_LIMIT else None
            cutoffs = dict.fromkeys(speakers, mixed_cutoff)
            if interviewer_limit is not None:
                recent_interviewer = tuple(islice(self._interviewer_rows(excluded_interviewer_sources),
                                                 interviewer_limit))
                cutoffs[TranscriptSpeaker.INTERVIEWER] = (
                    recent_interviewer[-1] if len(recent_interviewer) == interviewer_limit else None)
                recent = (*recent_interviewer, *(row for row in recent
                                                 if row.item.raw.speaker == TranscriptSpeaker.CANDIDATE))
            summary = self._summary
            extends = (summary is not None and (include_candidate or summary.interviewer_only)
                       and not self._summary_covers_source(excluded_interviewer_sources)
                       and all(row.item.raw not in self._summary_sources for row in recent))
            plan = SpokenSummaryPlan(summary.text if extends else "", summary, extends)
            index = self._acoustic_uncovered if extends else self._acoustic_latest
            yield plan, (
                row.item.raw for row in merge(
                    *(islice(index[speaker], bisect_left(index[speaker], cutoff))
                      for speaker, cutoff in cutoffs.items() if cutoff is not None)
                )
                if row.item.raw.source_key not in excluded_interviewer_sources
            )

    def _sources_current(self, sources: tuple[ConfirmedTranscript, ...]) -> bool:
        return bool(sources) and all(
            (latest := self._latest_transcripts.get(source.source_key)) is not None and latest.raw == source
            for source in sources
        )

    def _restore_uncovered(self) -> None:
        self._summary_sources.clear()
        self._acoustic_uncovered = {speaker: list(rows) for speaker, rows in self._acoustic_latest.items()}

    def _install_summary(self, text: str, sources: tuple[ConfirmedTranscript, ...], *, extend: bool) -> None:
        previous = self._summary
        total = self._body_bytes + _text_bytes(text) - (_text_bytes(previous.text) if previous is not None else 0)
        if total > self._max_body_bytes:
            raise SessionCapacityError("session_body_capacity")
        if not extend:
            self._summary_sources = set(sources)
            self._acoustic_uncovered = {
                speaker: [row for row in rows if row.item.raw not in self._summary_sources]
                for speaker, rows in self._acoustic_latest.items()
            }
        candidate_start = previous.candidate_start_ns if extend and previous is not None else -1
        candidate_received = previous.candidate_received_ns if extend and previous is not None else -1
        interviewer_start = previous.interviewer_start_ns if extend and previous is not None else -1
        for source in sources:
            if extend and source not in self._summary_sources:
                self._summary_sources.add(source)
                position = self._acoustic_latest_by_source[source.source_key]
                uncovered = self._acoustic_uncovered[source.speaker]
                uncovered.pop(bisect_left(uncovered, position))
            if source.speaker is TranscriptSpeaker.CANDIDATE:
                candidate_start = max(candidate_start, source.start_ns)
                candidate_received = max(candidate_received, source.received_ns)
            else:
                interviewer_start = max(interviewer_start, source.start_ns)
        self._summary = _SummaryState(text, candidate_start, candidate_received, interviewer_start)
        self._summary_snapshot = None
        self._body_bytes = total

    def commit_spoken_summary(self, scope: TranscriptScope, text: str, plan: SpokenSummaryPlan,
                              records: tuple[ConfirmedTranscript, ...]) -> bool:
        """Extend only the original summary from its still-current input batch."""
        with self._lock:
            if (scope != self._scope or self._summary is not plan._base
                    or not text.strip() or not self._sources_current(records)):
                return False
            self._install_summary(text, records, extend=plan._extends_base)
            return True

    def set_summary(self, scope: TranscriptScope, text: str, *,
                    sources: tuple[ConfirmedTranscript, ...]) -> bool:
        """Accept only a derived summary of still-current raw sources."""
        with self._lock:
            # Repeated references add no provenance and must not form an
            # unbounded collection beside the bounded raw transcript store.
            sources = tuple(dict.fromkeys(sources))
            if scope != self._scope or not text.strip() or not self._sources_current(sources):
                return False
            self._install_summary(text, sources, extend=False)
            self._summary_snapshot = MemorySummary(text, sources)
            return True

    def owns_scope(self, scope: TranscriptScope) -> bool:
        """Check the session identity without copying its retained contents."""
        with self._lock:
            return self._scope == scope

    def question(self, scope: TranscriptScope, question_id: str) -> MemoryQuestion | None:
        """Read one immutable question from its original session only."""
        with self._lock:
            return self._questions.get(question_id) if self._scope == scope else None

    def reading_answers(
        self, scope: TranscriptScope, question_id: str, revision: int | None, *, limit: int,
    ) -> tuple[MemoryQuestion | None, tuple[MemoryQuestion, ...]] | None:
        """Read the current revision and bounded complete-answer tail under one scope check."""
        with self._lock:
            if self._scope != scope:
                return None
            current = self._questions.get(question_id)
            if current is not None and current.revision != revision:
                current = None
            # Successful completion moves its question to the end of this map.
            recent = list(islice((item for item in reversed(self._questions.values())
                                  if item.status is AnswerStatus.COMPLETE), limit))
            recent.reverse()
            return current, tuple(recent)

    def candidate_transcripts_between(self, scope: TranscriptScope, first_ns: int,
                                      last_ns: int) -> tuple[ConfirmedTranscript, ...]:
        """Latest revisions overlapping this acoustic interval, including an interrupted reply."""
        with self._lock:
            if self._scope != scope:
                return ()
            rows = self._acoustic_latest[TranscriptSpeaker.CANDIDATE]
            # A reply starting earlier can still overlap the first question.
            # Keeping a high-water duration is safe even after shorter revisions.
            start = bisect_left(rows, first_ns - self._max_candidate_duration_ns, key=lambda row: row.start_ns)
            end = bisect_right(rows, last_ns, key=lambda row: row.start_ns)
            return tuple(raw for i in range(start, end) if (raw := rows[i].item.raw).end_ns >= first_ns)

    def recent_transcripts(self, scope: TranscriptScope, limit: int) -> tuple[MemoryTranscript, ...] | None:
        """Read the tail of latest source revisions in first-seen source order."""
        with self._lock:
            if self._scope != scope:
                return None
            tail = list(islice(reversed(self._latest_transcripts.values()), limit))
            tail.reverse()
            return tuple(tail)

    def snapshot(self, scope: TranscriptScope | None = None, *,
                 include_transcripts: bool = True, include_summary: bool = True) -> SessionSnapshot | None:
        with self._lock:
            if self._scope is None or (scope is not None and scope != self._scope):
                return None
            if include_summary and self._summary is not None and self._summary_snapshot is None:
                sources = tuple(row.item.raw for row in merge(*self._acoustic_latest.values())
                                if row.item.raw in self._summary_sources)
                self._summary_snapshot = MemorySummary(self._summary.text, sources)
            return SessionSnapshot(self._scope, tuple(self._questions.values()),
                                   tuple(self._transcripts.values()) if include_transcripts else (),
                                   self._summary_snapshot if include_summary else None)

    def complete_answers(self, scope: TranscriptScope) -> tuple[MemoryQuestion, ...]:
        """Browse all retained complete answers, including the first question."""
        snapshot = self.snapshot(scope, include_transcripts=False, include_summary=False)
        return () if snapshot is None else snapshot.complete_answers
