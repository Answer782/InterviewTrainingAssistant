"""Project-bound ownership for completed conversation and actual speech.

The coordinator is deliberately transport and storage independent.  It owns
only immutable, successfully completed turns and source-verified candidate
speech.  It never creates questions, calls a model, writes a database, or
promotes summaries/spoken claims to candidate facts.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from types import MethodType
from weakref import WeakMethod

from ..answer.prompt_builder import completed_turn_message
from ..domain import MAX_SCREENSHOT_BATCH_BYTES, AnswerStatus, CandidateSpeechContext, CompletedConversationTurn
from .speaker_transcripts import (
    ConfirmedTranscript,
    ConfirmedTranscriptLedger,
    InterviewerFinalJoin,
    TranscriptScope,
    TranscriptSpeaker,
)


def _text_hash(value: str) -> str:
    return sha256(value.encode('utf-8')).hexdigest()


@dataclass(frozen=True, slots=True)
class ConversationTurnReference:
    """Sanitized v18 recovery relation; it contains no prompt or answer body."""

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int
    answer_id: str
    outbound_sha256: str = ''
    answer_sha256: str = ''


@dataclass(frozen=True, slots=True)
class ConversationSummaryBatch:
    """Immutable older-turn input for an out-of-band summary worker."""

    project_id: str
    pack_epoch: str
    session_id: str
    history_version: int
    previous_summary_version: int
    previous_summary: str
    turns: tuple[CompletedConversationTurn, ...]


@dataclass(frozen=True, slots=True)
class SpeakerTranscriptReference:
    speaker: str
    capture_id: str
    capture_generation: int
    utterance_id: str
    segment_revision: int
    raw_sha256: str
    start_ns: int
    end_ns: int

    @classmethod
    def from_record(cls, record):
        return cls(record.speaker.value, record.capture_id, record.capture_generation,
                   record.utterance_id, record.segment_revision, _text_hash(record.raw_text),
                   record.start_ns, record.end_ns)


@dataclass(frozen=True, slots=True)
class SpokenSummaryBatch:
    project_id: str
    pack_epoch: str
    session_id: str
    history_version: int
    previous_summary: str
    records: tuple[ConfirmedTranscript, ...]
    source_latest_refs: tuple[SpeakerTranscriptReference, ...]
    source_digest: str
    source_text: str


@dataclass(frozen=True, slots=True)
class SpokenSummary:
    project_id: str
    pack_epoch: str
    session_id: str
    version: int
    text: str
    source_sha256: str
    source_latest_refs: tuple[SpeakerTranscriptReference, ...]
    covered_count: int
    is_fact_source: bool = False

    @property
    def source_digest(self):
        return self.source_sha256


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    """Non-factual navigation context produced from older completed turns."""

    project_id: str
    pack_epoch: str
    session_id: str
    version: int
    text: str
    covered_turns: tuple[ConversationTurnReference, ...]
    created_at: datetime
    is_fact_source: bool = False
    candidate_context_used: bool | None = None


@dataclass(frozen=True, slots=True)
class ConversationHistorySnapshot:
    project_id: str
    pack_epoch: str
    session_id: str
    history_version: int
    recent_turns: tuple[CompletedConversationTurn, ...]
    summary: ConversationSummary | None
    candidate_speech: tuple[CandidateSpeechContext, ...]


@dataclass(frozen=True, slots=True)
class _FrozenInterviewerContext:
    source: ConfirmedTranscript
    candidates: tuple[ConfirmedTranscript, ...]
    confirmed: tuple[ConfirmedTranscript, ...]


@dataclass(frozen=True)
class _QuestionBoundary:
    question_id: str
    revision: int
    started_ms: int


class ConversationCoordinator:
    MAX_RECENT_TURNS = 4
    MAX_QUESTION_IDENTITIES = 4096
    MAX_QUESTION_ID_BYTES = 512
    MAX_REVISION = (1 << 63) - 1
    MAX_PENDING_SUMMARY_TURNS = 32
    MAX_UTTERANCES = 24
    MAX_TEXT_BYTES = 8192
    MAX_OUTBOUND_BYTES = 512 * 1024
    MAX_ANSWER_BYTES = 128 * 1024
    MAX_SUMMARY_BYTES = 32 * 1024
    # A summary may recursively represent older summaries.  Provenance must
    # therefore be bounded independently of text bytes: an unbounded list of
    # references merely trades stale-summary risk for an in-memory leak.  When
    # this fence is reached we conservatively discard the old derived summary
    # and let a later batch rebuild only from still-verifiable pending turns.
    MAX_SUMMARY_REFERENCES = 128

    def __init__(
        self, *, backfill_recent_turns: Callable[[], tuple[CompletedConversationTurn, ...]] | None = None,
        topic_replay_usable: Callable[[tuple[str, str, int]], bool] | None = None,
        omit_replayed_spoken_context: bool = False,
    ) -> None:
        self._scope = ('', '', '')
        self._backfill_recent_turns = backfill_recent_turns
        self._topic_replay_usable = topic_replay_usable
        self._omit_replayed_spoken_context = omit_replayed_spoken_context
        self._recent_turns: OrderedDict[str, CompletedConversationTurn] = OrderedDict()
        self._summary_pending: list[CompletedConversationTurn] = []
        # This is a bounded in-memory remote-context queue, not a durable
        # history store.  When a summary remains unavailable for a long
        # session, oldest complete turns may cease to be candidates for the
        # remote prompt, but completed foreground answers must never be
        # rejected solely because of that background degradation.
        self._summary_dropped_turns = 0
        self._latest_revisions: dict[str, int] = {}
        # Capacity only: no unconfirmed revision, text, history or ACK lives
        # here. Failed/cancelled admissions retain their qid until scope exit.
        self._reserved_question_ids: set[str] = set()
        # END clears public history before its owned cleanup has settled.
        # Retain only this capacity binding so same-scope activation cannot
        # reset the confirmed/reserved identity budget during that interval.
        self._question_capacity_scope = ('', '', '')
        self._history_version = 0
        # Capacity one, synchronous projection hook; the original owner keeps
        # the only version. No task, duplicate snapshot or summary text escapes.
        self._summary_version_observer: Callable[[ConversationCoordinator], object] | WeakMethod | None = None
        self._summary: ConversationSummary | None = None
        self._boundaries: list[_QuestionBoundary] = []
        self._speech: OrderedDict[tuple[str, str], CandidateSpeechContext] = OrderedDict()
        self._interviewer_segments: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._invalidations: OrderedDict[tuple[str, str], tuple[CandidateSpeechContext, str]] = OrderedDict()
        self._restored: tuple[CandidateSpeechContext, ...] = ()
        self._restored_questions: tuple[tuple[str, int], ...] = ()
        self._segment_versions: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._capture_id = ''
        self._confirmed_transcripts: ConfirmedTranscriptLedger | None = None
        self._frozen_interviewers: dict[tuple, _FrozenInterviewerContext] = {}
        self._interviewer_join_keys: dict[tuple[str, int], tuple | None] = {}
        self._request_candidate_context: dict[tuple[str, int], tuple[CandidateSpeechContext, ...]] = {}
        self._request_confirmed_context: dict[tuple[str, int], tuple[ConfirmedTranscript, ...]] = {}
        self._image_question = None
        self._spoken_summary_version = 0
        self._spoken_summary_text = ''
        self._spoken_summary_digest = ''
        self._spoken_covered_keys: set[tuple] = set()
        self._spoken_oversized_revisions: dict[tuple, int] = {}
        self._spoken_source_refs: tuple[SpeakerTranscriptReference, ...] = ()

    def activate(self, project_id: str, pack_epoch: str, session_id: str) -> None:
        scope = (project_id, pack_epoch, session_id)
        if scope == self._scope and all(scope):
            return
        self.clear(retain_question_capacity=scope == self._question_capacity_scope)
        self._scope = scope
        self._question_capacity_scope = scope
        self._confirmed_transcripts = ConfirmedTranscriptLedger(TranscriptScope(*scope))

    def clear(self, *, retain_question_capacity: bool = False):
        self._scope = ('', '', '')
        self._recent_turns.clear()
        self._summary_pending.clear()
        self._summary_dropped_turns = 0
        if not retain_question_capacity:
            self._latest_revisions.clear()
            self._reserved_question_ids.clear()
            self._question_capacity_scope = ('', '', '')
        self._history_version = 0
        self._summary = None
        self._boundaries.clear()
        self._speech.clear()
        self._interviewer_segments.clear()
        self._invalidations.clear()
        self._restored = ()
        self._restored_questions = ()
        self._segment_versions.clear()
        self._capture_id = ''
        self._confirmed_transcripts = None
        self._frozen_interviewers.clear()
        self._interviewer_join_keys.clear()
        self._request_candidate_context.clear()
        self._request_confirmed_context.clear()
        self._image_question = None
        self._spoken_summary_version = 0
        self._spoken_summary_text = ''
        self._spoken_summary_digest = ''
        self._spoken_covered_keys.clear()
        self._spoken_oversized_revisions.clear()
        self._spoken_source_refs = ()

    def note_confirmed_transcript(self, record: ConfirmedTranscript) -> bool:
        """Project only the existing writer's acknowledged original source."""
        if self._confirmed_transcripts is None:
            raise ValueError('confirmed_transcript_scope_inactive')
        changed = self._confirmed_transcripts.append_confirmed(record)
        if changed:
            if record.source_key in self._spoken_covered_keys:
                # A correction invalidates derived wording which quoted that
                # source. The raw ledger remains complete for a fresh summary.
                self._spoken_summary_text = ''
                self._spoken_summary_digest = ''
                self._spoken_source_refs = ()
                self._spoken_covered_keys.clear()
                self._spoken_summary_version += 1
        return changed

    def spoken_summary_text(self):
        """Derived navigation context; it never supplies candidate facts."""
        return self._spoken_summary_text

    def spoken_summaries(self):
        if not self._spoken_summary_text:
            return ()
        return (SpokenSummary(*self._scope, self._spoken_summary_version,
            self._spoken_summary_text, self._spoken_summary_digest,
            self._spoken_source_refs, len(self._spoken_covered_keys)),)

    def spoken_summary_batch(self, *, max_source_bytes=32768):
        if type(max_source_bytes) is not int or not 1024 <= max_source_bytes <= 32768:
            raise ValueError('spoken_summary_source_budget')
        older = self.confirmed_transcripts()[:-self.MAX_UTTERANCES]

        def render(records):
            return json.dumps({
                'previous_derived_summary': self._spoken_summary_text,
                'previous_source_digest': self._spoken_summary_digest,
                'raw_speaker_transcripts': [{
                    'speaker': item.speaker.value, 'source': item.source,
                    'capture_id': item.capture_id, 'capture_generation': item.capture_generation,
                    'utterance_id': item.utterance_id, 'segment_revision': item.segment_revision,
                    'start_ns': item.start_ns, 'end_ns': item.end_ns,
                    'raw_text': item.raw_text,
                } for item in records],
            }, ensure_ascii=False, separators=(',', ':'))

        selected = []
        source = ''
        empty_size = len(render(()).encode('utf-8'))
        available = max_source_bytes - empty_size
        omitted = False
        for record in older:
            if record.source_key in self._spoken_covered_keys:
                continue
            cached_size = self._spoken_oversized_revisions.get(record.revision_key)
            if cached_size is not None and cached_size > available:
                omitted = True
                continue
            if len(selected) == 64:
                break
            proposal = (*selected, record)
            rendered = render(proposal)
            size = len(rendered.encode('utf-8'))
            if size > max_source_bytes:
                single_size = len(render((record,)).encode('utf-8')) if selected else size
                if single_size <= max_source_bytes:
                    break
                # Record the exact revision's standalone JSON cost. A different
                # prior summary or revision can make it fit on a later batch.
                self._spoken_oversized_revisions[record.revision_key] = single_size - empty_size
                omitted = True
                continue
            selected, source = list(proposal), rendered
        if not selected:
            if omitted:
                raise ValueError('spoken_summary_source_capacity')
            return None
        digest = _text_hash(source)
        return SpokenSummaryBatch(*self._scope, self._spoken_summary_version,
            self._spoken_summary_text, tuple(selected),
            tuple(SpeakerTranscriptReference.from_record(item) for item in selected), digest, source)

    def commit_spoken_summary(self, batch, digest, text):
        if (type(batch) is not SpokenSummaryBatch
                or (batch.project_id, batch.pack_epoch, batch.session_id) != self._scope
                or batch.history_version != self._spoken_summary_version
                or batch.previous_summary != self._spoken_summary_text
                or digest != batch.source_digest or _text_hash(batch.source_text) != digest
                or type(text) is not str or not text.strip()
                or len(text.encode('utf-8')) > 16 * 1024):
            return False
        latest = {record.source_key: record for record in self.confirmed_transcripts()}
        if any(latest.get(record.source_key) != record for record in batch.records):
            return False
        if batch.source_latest_refs != tuple(SpeakerTranscriptReference.from_record(item) for item in batch.records):
            return False
        self._spoken_summary_text = text.strip()
        self._spoken_summary_digest = _text_hash(self._spoken_summary_digest + ':' + digest)
        self._spoken_covered_keys.update(record.source_key for record in batch.records)
        self._spoken_source_refs = (*self._spoken_source_refs, *batch.source_latest_refs)[-128:]
        self._spoken_summary_version += 1
        return True

    def confirmed_transcripts(self) -> tuple[ConfirmedTranscript, ...]:
        return self._confirmed_transcripts.latest_records() if self._confirmed_transcripts else ()

    def confirmed_source_received_ns(self, capture_id, utterance_id, segment_revision):
        if self._confirmed_transcripts is not None:
            for item in self._confirmed_transcripts.raw_records():
                if (item.capture_id, item.utterance_id, item.segment_revision) == (
                        capture_id, utterance_id, segment_revision):
                    return item.received_ns
        return None

    def freeze_interviewer_context(self, record: ConfirmedTranscript, *, now_ns: int):
        """Bind a source once; a late candidate final never alters this result."""
        ledger = self._confirmed_transcripts
        if ledger is None:
            raise ValueError('confirmed_transcript_scope_inactive')
        if type(record) is not ConfirmedTranscript or record.scope != ledger.scope:
            raise ValueError('transcript_join_scope_mismatch')
        boundary = InterviewerFinalJoin.begin(record)
        key = record.revision_key
        frozen = self._frozen_interviewers.get(key)
        if frozen is not None:
            boundary.remaining_ns(now_ns)
            if frozen.source != record:
                raise ValueError('transcript_revision_conflict')
            return frozen.candidates
        if len(self._frozen_interviewers) >= 16_384:
            raise ValueError('confirmed_transcript_join_capacity')
        # Publish both bounded windows together under the complete capture identity.
        frozen = _FrozenInterviewerContext(
            record,
            ledger.freeze_candidate_context(boundary, now_ns=now_ns)[-self.MAX_UTTERANCES:],
            ledger.freeze_confirmed_context(boundary, now_ns=now_ns)[-self.MAX_UTTERANCES:],
        )
        self._frozen_interviewers[key] = frozen
        # Legacy question sources carry no capture identity. Never choose
        # between two generations by arrival order.
        short_key = (record.utterance_id, record.segment_revision)
        self._interviewer_join_keys[short_key] = key if short_key not in self._interviewer_join_keys else None
        return frozen.candidates

    def _candidate_context_items(self, records, *, question_id='', revision=0):
        records = tuple(records)[-self.MAX_UTTERANCES:]
        selected = []
        size = 0
        for record in reversed(records):
            amount = len(record.raw_text.encode('utf-8'))
            if size + amount > 32 * 1024:
                if not selected:
                    raise ValueError('candidate_prompt_context_capacity')
                break
            size += amount
            preceding = [item for item in self._boundaries
                         if item.started_ms * 1_000_000 <= record.start_ns]
            boundary = preceding[-1] if preceding else None
            qid, rev = (boundary.question_id, boundary.revision) if boundary else (question_id, revision)
            if not qid:
                continue
            selected.append(CandidateSpeechContext(
                *self._scope, qid, rev, 'candidate', record.utterance_id,
                record.segment_revision, record.raw_text, record.start_ns // 1_000_000,
                record.end_ns // 1_000_000, None, source='microphone',
                speaker='CANDIDATE', binding_verified=True,
            ))
        return tuple(reversed(selected))

    def request_candidate_speech(self, question_id, revision):
        """Read the immutable context fixed at logical-source admission."""
        return self._request_candidate_context.get((question_id, revision), ())

    def request_confirmed_transcripts(self, question_id, revision):
        """Both verified speakers, frozen with the original logical sources."""
        return self._request_confirmed_context.get((question_id, revision), ())

    def bind_image_question(self, question_id, revision, attachments, context):
        """Keep one active pixel payload outside completed text history."""
        from ..domain import ImageAttachment, ScreenshotSpeechContext
        self._validate_question_identity(question_id, revision)
        attachments, context = tuple(attachments), tuple(context)
        if (not all(self._scope) or not 1 <= len(attachments) <= 8
                or any(type(item) is not ImageAttachment for item in attachments)
                or sum(len(item.png_bytes) for item in attachments) > MAX_SCREENSHOT_BATCH_BYTES
                or len(context) > 128
                or any(type(item) is not ScreenshotSpeechContext
                       or (item.project_id, item.pack_epoch, item.session_id) != self._scope
                       or (item.question_id, item.revision) != (question_id, revision)
                       for item in context)
                or len({item.source_id for item in context}) != len(context)
                or sum(len(item.raw_text.encode('utf-8')) for item in context) > 32 * 1024):
            raise ValueError('image_question_scope_or_capacity')
        self._image_question = (question_id, revision, attachments, context)

    def image_question(self, question_id, revision):
        value = self._image_question
        return (value[2], value[3]) if value is not None and value[:2] == (question_id, revision) else None

    def clear_image_question(self, question_id=None, revision=None):
        value = self._image_question
        if value is None or (question_id is not None and value[:2] != (question_id, revision)):
            return False
        self._image_question = None
        return True

    @property
    def scope(self) -> tuple[str, str, str]:
        return self._scope

    @property
    def history_version(self) -> int:
        return self._history_version

    @property
    def summary_dropped_turns(self) -> int:
        """Older durable turns currently absent from in-memory summary input."""

        return self._summary_dropped_turns

    def _validate_question_identity(self, question_id: str, revision: int) -> None:
        if (not isinstance(question_id, str) or not question_id
                or len(question_id.encode('utf-8')) > self.MAX_QUESTION_ID_BYTES
                or type(revision) is not int or not 0 <= revision <= self.MAX_REVISION):
            raise ValueError('conversation_question_identity_invalid')

    def _check_question_capacity(self, question_id: str) -> None:
        if question_id in self._latest_revisions or question_id in self._reserved_question_ids:
            return
        if (len(self._latest_revisions)
                + len(self._reserved_question_ids.difference(self._latest_revisions))
                >= self.MAX_QUESTION_IDENTITIES):
            raise ValueError('conversation_question_capacity_exhausted')

    def reserve_question_identity(
        self, project_id: str, pack_epoch: str, session_id: str,
        question_id: str, revision: int,
    ) -> bool:
        """Reserve synchronously after logical ACK, before physical admission.

        The original event-loop owner calls this without an intervening await.
        It grants capacity only, never a completed revision or history turn.
        """
        if (project_id, pack_epoch, session_id) != self._scope or not all(self._scope):
            raise ValueError('conversation_question_scope_retired')
        self._validate_question_identity(question_id, revision)
        latest = self._latest_revisions.get(question_id)
        if latest is not None and revision < latest:
            raise ValueError('Stale question revision cannot enter conversation history')
        self._check_question_capacity(question_id)
        if latest is not None or question_id in self._reserved_question_ids:
            return False
        self._reserved_question_ids.add(question_id)
        return True

    def commit_completed_turn(
        self,
        turn: CompletedConversationTurn,
        *,
        status: AnswerStatus | str,
        finish_reason: str,
        final_complete: bool,
    ) -> bool:
        """Commit exactly one successful final turn.

        ``status`` and ``finish_reason`` are explicit because an answer body is
        not proof that a stream completed.  Duplicate delivery is idempotent;
        conflicting or stale identities fail closed.
        """

        self.validate_completed_turn(
            turn,
            status=status,
            finish_reason=finish_reason,
            final_complete=final_complete,
        )
        latest = self._latest_revisions.get(turn.question_id)
        existing = self._recent_turns.get(turn.question_id)
        if latest == turn.revision:
            return False

        # A newer answer for a still-exact question supersedes the prior
        # revision.  It becomes the newest conversational turn.
        if existing is not None:
            del self._recent_turns[turn.question_id]
        # The same question may already have aged into a pending or completed
        # summary.  A newer revision must not coexist with that obsolete
        # answer as conversational guidance.  Dropping the whole summary is
        # conservative but preserves the no-stale-revision invariant.
        self._summary_pending[:] = [
            item for item in self._summary_pending
            if item.question_id != turn.question_id
        ]
        if self._summary is not None and any(
            ref.question_id == turn.question_id
            for ref in self._summary.covered_turns
        ):
            self._summary = None
        self._latest_revisions[turn.question_id] = turn.revision
        self._reserved_question_ids.discard(turn.question_id)
        self._recent_turns[turn.question_id] = turn
        self._history_version += 1
        self._evict_for_summary()
        return True

    def validate_completed_turn(
        self,
        turn: CompletedConversationTurn,
        *,
        status: AnswerStatus | str,
        finish_reason: str,
        final_complete: bool,
    ) -> None:
        """Validate a terminal candidate without changing conversation state.

        The answer orchestrator uses this before its durable commit barrier,
        then calls :meth:`commit_completed_turn` only after storage confirms
        the exact completed answer.  This keeps history and persistence in one
        linear order without letting a partial stream enter the conversation.
        """

        normalized_status = status.value if isinstance(status, AnswerStatus) else str(status)
        if normalized_status != AnswerStatus.COMPLETE.value:
            raise ValueError('Only complete answers may enter conversation history')
        if finish_reason != 'stop' or not final_complete:
            raise ValueError('Incomplete or truncated answers cannot enter conversation history')
        self._validate_turn(turn)
        self._check_question_capacity(turn.question_id)
        latest = self._latest_revisions.get(turn.question_id)
        existing = self._recent_turns.get(turn.question_id)
        if latest is not None and turn.revision < latest:
            raise ValueError('Stale question revision cannot enter conversation history')
        if latest == turn.revision and existing != turn:
            raise ValueError('Question revision is already bound to different completed content')

    def _omit_topic_replay(self, turn: CompletedConversationTurn) -> bool:
        source = turn.topic_replay_source
        return (source is not None and self._topic_replay_usable is not None
                and not self._topic_replay_usable(source))

    def prompt_history_version(self) -> tuple[int, tuple[str, ...]]:
        """Fence completion changes and automatic context withdrawal at HTTP admission."""
        return self._history_version, tuple(
            turn.question_id for turn in self._recent_turns.values() if self._omit_topic_replay(turn))

    def prompt_user_message(self, turn: CompletedConversationTurn) -> str:
        """Build the completed question projection without changing its sent snapshot."""
        message = turn.final_outbound_user_message
        if self._omit_replayed_spoken_context and turn.spoken_context_start is not None:
            if not 0 < turn.spoken_context_start < len(message):
                return completed_turn_message(turn.raw_asr)
            message = message[:turn.spoken_context_start]
        if not self._omit_topic_replay(turn):
            return message
        if turn.topic_replay_span is None:
            return completed_turn_message(turn.raw_asr)
        start, stop = turn.topic_replay_span
        if not 0 <= start < stop <= len(message):
            return completed_turn_message(turn.raw_asr)
        return message[:start] + "topic_window_mode=CLEARED\n" + message[stop:]

    def prompt_pair(self, turn: CompletedConversationTurn, *, include_candidate_context: bool):
        if include_candidate_context or turn.candidate_context_used is False:
            return self.prompt_user_message(turn), turn.final_answer
        # An answer can repeat input from an earlier spoken or answer turn.
        # Retain its verified question, without parsing opaque model text.
        if self._omit_replayed_spoken_context or self._omit_topic_replay(turn):
            return completed_turn_message(turn.raw_asr), None
        return turn.candidate_free_user_message or completed_turn_message(turn.raw_asr), None

    def prompt_turns(self, project_id: str, pack_epoch: str, session_id: str, *,
                     include_candidate_context: bool = True):
        """Project completed pairs with only their currently usable context."""

        if (project_id, pack_epoch, session_id) != self._scope:
            return ()
        return tuple(
            self.prompt_pair(turn, include_candidate_context=include_candidate_context)
            for turn in self._recent_turns.values()
        )

    def outbound_message_fits(self, message: str) -> bool:
        """Apply the same exact UTF-8 bound at dispatch and history admission."""
        return len(message.encode('utf-8')) <= self.MAX_OUTBOUND_BYTES

    def _validate_turn(self, turn: CompletedConversationTurn) -> None:
        if not isinstance(turn, CompletedConversationTurn):
            raise ValueError('Completed turn has an invalid type')
        if (turn.project_id, turn.pack_epoch, turn.session_id) != self._scope or not all(self._scope):
            raise ValueError('Completed turn belongs to another conversation scope')
        self._validate_question_identity(turn.question_id, turn.revision)
        if (not turn.answer_id or not turn.raw_asr.strip()
                or not turn.final_outbound_user_message.strip() or not turn.final_answer.strip()):
            raise ValueError('Completed turn is missing final identity or content')
        if not self.outbound_message_fits(turn.final_outbound_user_message):
            raise ValueError('Completed outbound message exceeds conversation budget')
        if (turn.candidate_free_user_message is not None
                and not self.outbound_message_fits(turn.candidate_free_user_message)):
            raise ValueError('Completed interviewer-only message exceeds conversation budget')
        if len(turn.final_answer.encode('utf-8')) > self.MAX_ANSWER_BYTES:
            raise ValueError('Completed answer exceeds conversation budget')
        if (not isinstance(turn.committed_at, datetime)
                or turn.committed_at.tzinfo is None
                or turn.committed_at.utcoffset() is None):
            raise ValueError('Completed turn requires a timezone-aware commit time')

    def _evict_for_summary(self) -> None:
        # 2026-11-17: remote answer history is just the latest four complete
        # turns. Older actual speech has its own independent summary owner.
        # Do not turn discarded model answers into a second summary pipeline.
        while len(self._recent_turns) > self.MAX_RECENT_TURNS:
            self._recent_turns.popitem(last=False)
        self._summary_pending.clear()
        self._summary = None

    def completed_turns(self, project_id: str, pack_epoch: str, session_id: str):
        if (project_id, pack_epoch, session_id) != self._scope:
            return ()
        return tuple(self._recent_turns.values())

    def invalidate_question(self, question_id: str, revision: int) -> None:
        """Remove an obsolete answer without clearing another active question.

        The revision floor rejects a late commit of the removed version while
        leaving the replacement version eligible for normal completion.
        Spoken transcripts and their independent summary are unaffected.
        """
        self._validate_question_identity(question_id, revision)
        latest = self._latest_revisions.get(question_id)
        if latest is None or revision <= latest:
            return
        self._latest_revisions[question_id] = max(latest, revision - 1)
        removed = self._recent_turns.pop(question_id, None)
        if removed is not None and self._backfill_recent_turns is not None:
            # The same scene has already revoked this revision in its answer
            # store. Retain the wire messages for the surviving recent turns.
            self._recent_turns = OrderedDict(
                (turn.question_id, self._recent_turns.get(turn.question_id, turn))
                for turn in self._backfill_recent_turns()
                if turn.question_id != question_id
                and (turn.project_id, turn.pack_epoch, turn.session_id) == self._scope
                and self._latest_revisions.get(turn.question_id) == turn.revision
            )
        self._summary_pending[:] = [turn for turn in self._summary_pending
                                    if turn.question_id != question_id]
        if self._summary is not None and any(
                reference.question_id == question_id for reference in self._summary.covered_turns):
            self._summary = None
        self._history_version += 1

    def summary_batch(self, project_id: str, pack_epoch: str, session_id: str):
        """Return a frozen batch without consuming it or blocking a question."""

        if (project_id, pack_epoch, session_id) != self._scope:
            return None
        if not self._summary_pending:
            return None
        return ConversationSummaryBatch(
            *self._scope,
            self._history_version,
            self._summary.version if self._summary is not None else 0,
            self._summary.text if self._summary is not None else '',
            tuple(self._summary_pending),
        )

    def set_summary_version_observer(
        self, observer: Callable[[ConversationCoordinator], object] | None,
    ) -> None:
        """Bind one observer without retaining a bound Controller receiver."""
        self._summary_version_observer = (
            WeakMethod(observer) if isinstance(observer, MethodType) else observer
        )

    def _notify_summary_version(self) -> None:
        observer = self._summary_version_observer
        if isinstance(observer, WeakMethod):
            observer = observer()
        if observer is not None:
            # The derived summary/version is already committed. A real
            # publication fault must reach the original worker's failed
            # status, without rolling back provenance or replaying its RPC.
            observer(self)

    def commit_summary(self, batch: ConversationSummaryBatch, text: str, *, created_at=None) -> bool:
        """Commit a current summary result; summaries never become facts."""

        if not isinstance(batch, ConversationSummaryBatch) or batch.project_id != self._scope[0] \
                or batch.pack_epoch != self._scope[1] or batch.session_id != self._scope[2]:
            return False
        if batch.history_version != self._history_version:
            return False
        pending = tuple(self._summary_pending)
        if batch.turns != pending:
            return False
        cleaned = str(text or '').strip()
        if not cleaned or len(cleaned.encode('utf-8')) > self.MAX_SUMMARY_BYTES:
            return False
        created = created_at or datetime.now(UTC)
        if not isinstance(created, datetime) or created.tzinfo is None or created.utcoffset() is None:
            raise ValueError('Summary requires a timezone-aware creation time')
        # The generated text receives both ``previous_summary`` and the newly
        # evicted turns.  Its provenance must describe the same complete input
        # set; otherwise revision of an older source would leave a cumulative
        # summary incorrectly valid.  Preserve first-seen chronology, while
        # treating an exact identity/hash replay as idempotent.
        previous = self._summary
        inherited: tuple[ConversationTurnReference, ...] = ()
        if previous is not None:
            if (previous.version != batch.previous_summary_version
                    or previous.text != batch.previous_summary):
                return False
            inherited = previous.covered_turns
        refs_by_identity: OrderedDict[tuple[object, ...], ConversationTurnReference] = OrderedDict()
        for ref in (*inherited, *(self.reference_for(turn) for turn in batch.turns)):
            identity = (
                ref.project_id, ref.pack_epoch, ref.session_id, ref.question_id,
                ref.revision, ref.answer_id, ref.outbound_sha256, ref.answer_sha256,
            )
            refs_by_identity.setdefault(identity, ref)
        refs = tuple(refs_by_identity.values())
        if len(refs) > self.MAX_SUMMARY_REFERENCES:
            # The response was generated from a source set we cannot prove in
            # bounded memory.  Do not publish it with partial provenance.
            # Invalidating the old summary forces the next background worker
            # to rebuild from the pending, fully verifiable sources instead.
            self._summary = None
            self._history_version += 1
            self._notify_summary_version()
            return False
        self._summary = ConversationSummary(
            *self._scope, batch.previous_summary_version + 1, cleaned, refs, created, False,
            (previous is not None and previous.candidate_context_used is not False
             or any(turn.candidate_context_used is not False for turn in batch.turns)),
        )
        self._summary_pending.clear()
        self._history_version += 1
        self._notify_summary_version()
        return True

    @staticmethod
    def reference_for(turn: CompletedConversationTurn) -> ConversationTurnReference:
        return ConversationTurnReference(
            turn.project_id, turn.pack_epoch, turn.session_id,
            turn.question_id, turn.revision, turn.answer_id,
            _text_hash(turn.final_outbound_user_message), _text_hash(turn.final_answer),
        )

    def history_snapshot(self, project_id: str, pack_epoch: str, session_id: str):
        if (project_id, pack_epoch, session_id) != self._scope:
            return None
        return ConversationHistorySnapshot(
            *self._scope, self._history_version, tuple(self._recent_turns.values()),
            self._summary, self.snapshot(*self._scope),
        )

    def restore_completed_turns(
        self,
        references: Sequence[ConversationTurnReference | Mapping[str, object]],
        resolver: Callable[[ConversationTurnReference], CompletedConversationTurn | None],
        *,
        summary: ConversationSummary | None = None,
    ) -> None:
        """Resolve and verify v18 relations before atomically replacing history.

        Persisted relations are identities, not trusted conversation content.
        The resolver must reconstruct each turn from the currently validated
        project/pack records.  Any missing or changed relation rejects the
        entire restore and preserves existing in-memory state.
        """

        if not all(self._scope) or not callable(resolver):
            raise ValueError('Conversation scope and recovery resolver are required')
        refs = tuple(self._coerce_reference(value) for value in references)
        if len(refs) > self.MAX_RECENT_TURNS:
            raise ValueError('Recovery may restore at most four exact turns')
        def resolve_verified(ref: ConversationTurnReference) -> CompletedConversationTurn:
            if (ref.project_id, ref.pack_epoch, ref.session_id) != self._scope:
                raise ValueError('Recovery relation belongs to another scope')
            restored = resolver(ref)
            if restored is None:
                raise ValueError('Recovery relation cannot be resolved')
            self._validate_turn(restored)
            actual = self.reference_for(restored)
            if (actual.question_id, actual.revision, actual.answer_id) != (
                    ref.question_id, ref.revision, ref.answer_id):
                raise ValueError('Resolved recovery relation has changed identity')
            if ref.outbound_sha256 and ref.outbound_sha256 != actual.outbound_sha256:
                raise ValueError('Recovered outbound message failed verification')
            if ref.answer_sha256 and ref.answer_sha256 != actual.answer_sha256:
                raise ValueError('Recovered answer failed verification')
            return restored

        resolved = []
        seen_questions = set()
        for ref in refs:
            if ref.question_id in seen_questions:
                raise ValueError('Recovery contains duplicate question identity')
            seen_questions.add(ref.question_id)
            resolved.append(resolve_verified(ref))
        revision_turns = list(resolved)
        if summary is not None:
            self._validate_summary_for_restore(summary)
            if {ref.question_id for ref in summary.covered_turns}.intersection(
                turn.question_id for turn in resolved
            ):
                raise ValueError('Recovered summary overlaps a recent question revision')
            # Summary text is never trusted as a fact, but each provenance
            # relation must still resolve inside the currently active pack.
            for ref in summary.covered_turns:
                revision_turns.append(resolve_verified(ref))

        # Preserve confirmed identities aged out of the prompt and pending
        # admissions of this same scope. Restore must not reset stale fences
        # or manufacture room for another physical answer.
        merged_revisions = dict(self._latest_revisions)
        for turn in revision_turns:
            previous = merged_revisions.get(turn.question_id)
            if previous is not None and turn.revision < previous:
                raise ValueError('Stale recovered question revision')
            existing = self._recent_turns.get(turn.question_id)
            if (previous == turn.revision and existing is not None
                    and self.reference_for(existing) != self.reference_for(turn)):
                raise ValueError('Recovered question revision has conflicting completed content')
            merged_revisions[turn.question_id] = turn.revision
        if len(merged_revisions.keys() | self._reserved_question_ids) > self.MAX_QUESTION_IDENTITIES:
            raise ValueError('conversation_question_capacity_exhausted')

        # All validation precedes mutation.
        self._recent_turns = OrderedDict((turn.question_id, turn) for turn in resolved)
        self._latest_revisions = merged_revisions
        self._reserved_question_ids.difference_update(merged_revisions)
        self._summary_pending = []
        self._summary = summary
        self._history_version += 1

    def _coerce_reference(self, value) -> ConversationTurnReference:
        if isinstance(value, ConversationTurnReference):
            ref = value
        elif isinstance(value, Mapping):
            ref = ConversationTurnReference(
                str(value.get('project_id', self._scope[0])),
                str(value.get('pack_epoch', self._scope[1])),
                str(value.get('session_id', self._scope[2])),
                str(value.get('question_id', '')),
                value.get('revision', -1),
                str(value.get('answer_id', '')),
                str(value.get('outbound_sha256', '')),
                str(value.get('answer_sha256', '')),
            )
        else:
            raise ValueError('Invalid recovery relation')
        self._validate_question_identity(ref.question_id, ref.revision)
        if not ref.answer_id:
            raise ValueError('Recovery relation is incomplete')
        for digest in (ref.outbound_sha256, ref.answer_sha256):
            if digest and (len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError('Recovery relation contains an invalid hash')
        return ref

    def _validate_summary_for_restore(self, summary: ConversationSummary) -> None:
        if not isinstance(summary, ConversationSummary) or summary.is_fact_source:
            raise ValueError('Recovered summary cannot be a fact source')
        if (summary.project_id, summary.pack_epoch, summary.session_id) != self._scope:
            raise ValueError('Recovered summary belongs to another scope')
        if (summary.version < 1 or not summary.text.strip()
                or len(summary.text.encode('utf-8')) > self.MAX_SUMMARY_BYTES
                or not isinstance(summary.created_at, datetime)
                or summary.created_at.tzinfo is None or summary.created_at.utcoffset() is None):
            raise ValueError('Recovered summary is invalid')
        seen = set()
        for ref in summary.covered_turns:
            checked = self._coerce_reference(ref)
            if (checked.project_id, checked.pack_epoch, checked.session_id) != self._scope:
                raise ValueError('Recovered summary references another scope')
            if checked.question_id in seen:
                raise ValueError('Recovered summary has duplicate references')
            seen.add(checked.question_id)

    def bind_capture(self, capture_id):
        if not isinstance(capture_id, str) or not capture_id or len(capture_id) > 128:
            raise ValueError('Invalid conversation capture identity')
        if self._capture_id and self._capture_id != capture_id:
            self.detach_capture()
        self._capture_id = capture_id

    def detach_capture(self):
        """Keep reliable quotes, but don't assign a new clock to the old qid."""
        items = self.snapshot(*self._scope)
        keys = self._recent_questions()
        self._restored, self._restored_questions = items, keys
        self._speech.clear()
        self._boundaries.clear()
        self._interviewer_segments.clear()
        self._segment_versions.clear()
        self._capture_id = ''

    def _invalidate(self, key, reason):
        item = self._speech.pop(key)
        self._invalidations[key] = (item, reason)
        # Production drains after each event. Older revisions of the same
        # utterance are independently excluded by the durable latest-raw gate.
        while len(self._invalidations) > self.MAX_UTTERANCES:
            self._invalidations.popitem(last=False)

    def take_invalidations(self):
        values = tuple(self._invalidations.values())
        self._invalidations.clear()
        return values

    def restore_history(
        self, items: Sequence[CandidateSpeechContext], completed_questions: Sequence[tuple[str, int]],
    ) -> None:
        """Restore quotes, never reuse old monotonic clocks as live boundaries."""
        keys = tuple(completed_questions)[-4:]
        items = tuple(items)
        if (not all(self._scope) or any(not isinstance(k, tuple) or len(k) != 2
                or not isinstance(k[0], str) or not k[0]
                or type(k[1]) is not int or k[1] < 0 for k in keys)
                or len({k[0] for k in keys}) != len(keys)
                or len(items) > self.MAX_UTTERANCES):
            raise ValueError('Invalid actual speech history')
        seen = set()
        size = 0
        for item in items:
            if (not isinstance(item, CandidateSpeechContext)
                    or (item.project_id, item.pack_epoch, item.session_id) != self._scope
                    or (item.question_id, item.revision) not in keys
                    or not item.binding_verified or item.source != 'microphone'
                    or item.stream_id != 'candidate' or item.speaker != 'CANDIDATE'
                    or not 0.6 <= item.confidence <= 1.0
                    or not 0 < item.start_ms <= item.end_ms or item.segment_revision < 0
                    or not item.utterance_id
                    or not item.raw_text.strip() or len(item.raw_text.encode('utf-8')) > 4096
                    or (item.stream_id, item.utterance_id) in seen):
                raise ValueError('Unproven actual speech history')
            seen.add((item.stream_id, item.utterance_id))
            size += len(item.raw_text.encode('utf-8'))
        if size > self.MAX_TEXT_BYTES:
            raise ValueError('Actual speech history exceeds budget')
        self._restored, self._restored_questions = tuple(items), keys

    def note_interviewer_segment(self, segment):
        scope = (segment.scope.project_id, segment.scope.pack_epoch, segment.scope.session_id)
        if (scope != self._scope or segment.source != 'loopback'
                or segment.stream_id != 'interviewer' or segment.speaker != 'INTERVIEWER'):
            return
        key = (segment.stream_id, segment.utterance_id)
        previous = self._interviewer_segments.get(key)
        if previous is not None and previous <= segment.start_ms:
            return
        self._interviewer_segments[key] = segment.start_ms
        while len(self._interviewer_segments) > 64:
            self._interviewer_segments.popitem(last=False)
        # A late ASR result can reveal a boundary unknown when speech arrived.
        # Revoke uncertain associations, never silently move them to a new qid.
        for key, item in tuple(self._speech.items()):
            if item.end_ms >= segment.start_ms:
                self._invalidate(key, 'interviewer_boundary')

    def register_question(self, question_id, revision, started_ms, *, source_keys=()):
        if not question_id or revision < 0 or started_ms <= 0:
            return False
        for boundary in self._boundaries:
            if boundary.question_id == question_id:
                if boundary.revision > revision:
                    return False
                if boundary.revision == revision:
                    return boundary.started_ms == started_ms
        if any(qid == question_id and rev >= revision for qid, rev in self._restored_questions):
            return False
        if self._boundaries and started_ms < self._boundaries[-1].started_ms:
            return False
        for key, item in tuple(self._speech.items()):
            if item.end_ms >= started_ms or (item.question_id == question_id and item.revision < revision):
                self._invalidate(key, 'question_boundary')
        request_key = (question_id, revision)
        if request_key not in self._request_candidate_context:
            if len(self._request_candidate_context) >= 8192:
                raise ValueError('candidate_request_context_capacity')
            candidates = ()
            confirmed = {}
            source_keys = tuple(source_keys)
            for stream, utterance, segment_revision in source_keys:
                if stream == 'interviewer':
                    full_key = self._interviewer_join_keys.get((utterance, segment_revision))
                    if full_key is None:
                        continue
                    frozen = self._frozen_interviewers[full_key]
                    candidates = frozen.candidates
                    for item in frozen.confirmed:
                        previous = confirmed.get(item.source_key)
                        if previous is None or item.segment_revision > previous.segment_revision:
                            confirmed[item.source_key] = item
            if not source_keys:
                candidates = tuple(item for item in self.confirmed_transcripts()
                                   if item.speaker is TranscriptSpeaker.CANDIDATE
                                   and item.start_ns <= started_ms * 1_000_000)
                confirmed = {item.source_key: item for item in self.confirmed_transcripts()}
            self._request_candidate_context[request_key] = self._candidate_context_items(
                candidates, question_id=question_id, revision=revision,
            )
            selected = tuple(sorted(confirmed.values(), key=ConfirmedTranscriptLedger._order))[-self.MAX_UTTERANCES:]
            # Never cut a confirmed utterance to fit a prompt. Keep a recent
            # complete window; a single oversized final refuses this request.
            recent, size = [], 0
            for item in reversed(selected):
                amount = len(item.raw_text.encode('utf-8'))
                if size + amount > 32 * 1024:
                    if not recent:
                        self._request_candidate_context.pop(request_key, None)
                        raise ValueError('confirmed_prompt_context_capacity')
                    break
                size += amount
                recent.append(item)
            self._request_confirmed_context[request_key] = tuple(reversed(recent))
        self._boundaries.append(_QuestionBoundary(question_id, revision, started_ms))
        self._boundaries[:] = self._boundaries[-32:]
        return True

    def observe(self, segment, *, now_ms, binding_verified=False, question_pending=False):
        scope = (segment.scope.project_id, segment.scope.pack_epoch, segment.scope.session_id)
        if (not binding_verified or scope != self._scope or not all(scope) or segment.source != 'microphone'
                or segment.stream_id != 'candidate' or segment.speaker != 'CANDIDATE'
                or not segment.utterance_id or type(segment.segment_revision) is not int
                or segment.segment_revision < 0):
            return None
        key = (segment.stream_id, segment.utterance_id)
        previous = self._segment_versions.get(key, -1)
        if segment.segment_revision <= previous:
            return None
        self._segment_versions[key] = segment.segment_revision
        self._segment_versions.move_to_end(key)
        while len(self._segment_versions) > 256:
            self._segment_versions.popitem(last=False)
        if key in self._speech:
            self._invalidate(key, 'asr_revision')
        # A newer partial/low-confidence revision withdraws an old final quote.
        # Retain the revision watermark so a delayed old final cannot revive it.
        if (question_pending or not segment.is_final or not 0.6 <= segment.confidence <= 1.0
                or not segment.raw_text.strip() or len(segment.raw_text.encode('utf-8')) > 4096
                or not 0 < segment.start_ms <= segment.end_ms <= now_ms + 500):
            return None
        preceding = [b for b in self._boundaries if b.started_ms <= segment.start_ms]
        if not preceding:
            return None
        boundary = preceding[-1]
        if any(boundary.started_ms < start <= segment.end_ms
               for start in self._interviewer_segments.values()):
            # Even a PARTIAL interviewer utterance is an unresolved boundary.
            # It need not have entered the logical assembler's final buffer.
            return None
        if any(segment.start_ms < b.started_ms <= segment.end_ms for b in self._boundaries):
            # Acoustic interval spans question/revision boundary. Retain raw
            # transcript elsewhere but do not guess the context association.
            return None
        item = CandidateSpeechContext(*scope, boundary.question_id, boundary.revision,
            segment.stream_id, segment.utterance_id, segment.segment_revision,
            segment.raw_text, segment.start_ms, segment.end_ms, segment.confidence,
            source=segment.source, speaker=segment.speaker, binding_verified=True)
        self._speech[key] = item
        self._speech.move_to_end(key)
        while (len(self._speech) + len(self._restored) > self.MAX_UTTERANCES
               or sum(len(s.raw_text.encode('utf-8')) for s in (*self._restored, *self._speech.values())) > self.MAX_TEXT_BYTES):
            if self._restored:
                self._restored = self._restored[1:]
            else:
                self._speech.popitem(last=False)
        return item

    def _recent_questions(self):
        recent = []
        order = (*self._restored_questions, *((b.question_id, b.revision) for b in self._boundaries))
        for key in reversed(order):
            if key[0] not in [value[0] for value in recent]:
                recent.append(key)
            if len(recent) == 4:
                break
        return tuple(reversed(recent))

    def snapshot(
        self, project_id: str, pack_epoch: str, session_id: str,
    ) -> tuple[CandidateSpeechContext, ...]:
        if (project_id, pack_epoch, session_id) != self._scope:
            return ()
        if self._confirmed_transcripts is not None:
            records = tuple(item for item in self._confirmed_transcripts.latest_records()
                            if item.speaker is TranscriptSpeaker.CANDIDATE)
            if records:
                fallback = self._boundaries[-1] if self._boundaries else None
                return self._candidate_context_items(
                    records, question_id=fallback.question_id if fallback else '',
                    revision=fallback.revision if fallback else 0,
                )
        recent = self._recent_questions()
        restored = tuple(s for s in self._restored if (s.question_id, s.revision) in recent)
        live = tuple(sorted((s for s in self._speech.values() if (s.question_id, s.revision) in recent),
                            key=lambda s: (s.start_ms, s.end_ms, s.utterance_id)))
        return (*restored, *live)
