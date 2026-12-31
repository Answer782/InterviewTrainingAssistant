"""Allocate immutable questions from already-final interviewer sources.

The worker owns acoustic attribution, answer cancellation and old-turn
boundaries. This allocator has no second silence timer, SQL ACK or recovery.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
from uuid import uuid4

from ..discourse import is_feedback_only
from ..domain import MAX_NORMAL_LOGICAL_SOURCE_SEGMENTS
from .turns import SupplementPolicy

_MAX_LOGICAL_BYTES = 320 * 1024
_MAX_SEGMENT_BYTES = 32 * 1024
_MAX_SEEN = 512


def join_question_fragments(fragments: Iterable[str]) -> str:
    """Join a display view, preserving raw sources and English word boundaries."""
    parts = []
    previous = ""
    for fragment in fragments:
        value = fragment.strip()
        if not value:
            continue
        if previous and value[0].isascii() and value[0].isalnum():
            end = previous[-1]
            before_end = previous[-2:-1]
            # A period on a short technical token or before a number may
            # belong to an identifier or a decimal split across finals.
            sentence_end = end in "!?" or (end == "." and before_end.isascii() and before_end.isalpha()
                                            and len(previous.rsplit(maxsplit=1)) == 2)
            if (end.isascii() and end.isalnum()) or (sentence_end and value[0].isalpha()):
                parts.append(" ")
        parts.append(value)
        previous = value
    return "".join(parts)


@dataclass(frozen=True, slots=True)
class AssemblyScope:
    project_id: str
    pack_epoch: str
    session_id: str


class AsrEndpoint(str, Enum):
    """Source metadata; a final is immediately eligible regardless of endpoint."""
    LOCAL_DEBOUNCE = "local_debounce"
    CLOUD_SENTENCE_CONFIRMED = "cloud_sentence_confirmed"


@dataclass(frozen=True, slots=True)
class RawAsrSegment:
    scope: AssemblyScope
    stream_id: str
    utterance_id: str
    segment_revision: int
    source: str
    speaker: str
    raw_text: str
    start_ms: int
    end_ms: int
    is_final: bool = True
    confidence: float | None = 1.0
    endpoint: AsrEndpoint = AsrEndpoint.LOCAL_DEBOUNCE
    # Older persisted source rows carry only the millisecond clocks.
    capture_start_ns: int | None = None
    capture_end_ns: int | None = None
    # A same-source correction can withdraw a phrase while retaining its raw revision.
    feedback_only: bool = False
    transcript_source_key: tuple[str, str, int, str] | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.stream_id, self.utterance_id

    @property
    def acoustic_start_ns(self) -> int:
        return self.start_ms * 1_000_000 if self.capture_start_ns is None else self.capture_start_ns

    @property
    def acoustic_end_ns(self) -> int:
        return self.end_ms * 1_000_000 if self.capture_end_ns is None else self.capture_end_ns


@dataclass(frozen=True, slots=True)
class LogicalQuestion:
    scope: AssemblyScope
    question_id: str
    revision: int
    segments: tuple[RawAsrSegment, ...]
    last_speech_ms: int
    relation: str
    edited_text: str | None = None

    @property
    def text(self) -> str:
        return (self.edited_text.strip() if self.edited_text is not None
                else join_question_fragments(segment.raw_text for segment in self.segments
                                             if not segment.feedback_only))

    @property
    def raw_text(self) -> str:
        return "\n".join(segment.raw_text for segment in self.segments)


class QuestionCapacityError(ValueError):
    """Reject an oversized question before mutating its admitted sources."""


class QuestionAssembler:
    """One question/revision allocator; explicit worker merge decisions win."""

    def __init__(self, scope: AssemblyScope, *, supplement_policy: SupplementPolicy | None = None,
                 policy: SupplementPolicy | None = None):
        self.scope = scope
        if supplement_policy is not None and policy is not None and supplement_policy != policy:
            raise ValueError("conflicting supplement policies")
        self.supplement_policy = supplement_policy or policy or SupplementPolicy()
        self.current: LogicalQuestion | None = None
        self._pending: OrderedDict[tuple[str, str], RawAsrSegment] = OrderedDict()
        self._seen: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._pending_merge: bool | None = None
        self.reason = "empty"

    def resolve_merge_active(self, segment: RawAsrSegment, requested: bool | None) -> bool:
        """Apply the shared supplement window before admission.

        The worker remains the owner of semantic/model decisions. The policy
        only supplies deterministic timing bounds, so callers can keep an
        explicit ``False`` decision for an independently classified question.
        """
        if requested is None or self.current is None:
            return bool(requested)
        gap_ms = max(0, segment.start_ms - self.current.last_speech_ms)
        if gap_ms <= self.supplement_policy.min_wait_ms:
            # The first-second supplement grace applies to an automatic
            # continuation.  A caller that explicitly requested a new turn
            # (``requested=False``) has already made the boundary decision,
            # for example after an ASR recovery generation or a manual topic
            # switch.  Re-opening the grace window here would fold the new
            # interviewer sentence into the previous logical question.
            return requested is not False
        if gap_ms > self.supplement_policy.max_wait_ms:
            return False
        return bool(requested)

    @staticmethod
    def _ordered(values) -> tuple[RawAsrSegment, ...]:
        # Stable sorting keeps source order when acoustic clocks tie.
        return tuple(sorted(values, key=lambda item: (item.acoustic_start_ns, item.acoustic_end_ns)))

    @staticmethod
    def _check_capacity(segments, text: str | None = None) -> None:
        if len(segments) > MAX_NORMAL_LOGICAL_SOURCE_SEGMENTS:
            raise QuestionCapacityError("question_source_capacity")
        sizes = [len(item.raw_text.encode("utf-8")) for item in segments if not item.feedback_only]
        if any(size > _MAX_SEGMENT_BYTES for size in sizes):
            raise QuestionCapacityError("question_segment_capacity")
        if sum(sizes) > _MAX_LOGICAL_BYTES or (
                text is not None and len(text.encode("utf-8")) > _MAX_LOGICAL_BYTES):
            raise QuestionCapacityError("question_text_capacity")

    @property
    def pending_text(self) -> str:
        return join_question_fragments(item.raw_text for item in self._ordered(self._pending.values()))

    def _build_merged_question(self, previous: LogicalQuestion, fragments: tuple[RawAsrSegment, ...],
                               *, relation: str) -> LogicalQuestion:
        """Construct a revision without adopting it (also used for an old turn)."""
        if previous.scope != self.scope or any(item.scope != self.scope for item in fragments):
            raise ValueError("question_scope_mismatch")
        combined = {item.key: item for item in previous.segments}
        for item in fragments:
            existing = combined.get(item.key)
            if existing is None or item.segment_revision > existing.segment_revision:
                combined[item.key] = item
        segments = self._ordered(combined.values())
        edited = previous.edited_text
        if edited is not None:
            previous_keys = {item.key for item in previous.segments}
            edited = join_question_fragments((previous.text, *(item.raw_text for item in fragments
                                              if item.key not in previous_keys)))
        last_speech_ms = max((item.end_ms for item in segments if not item.feedback_only),
                             default=previous.last_speech_ms)
        question = LogicalQuestion(self.scope, previous.question_id, previous.revision + 1,
                                   segments, last_speech_ms, relation, edited)
        self._check_capacity(segments, question.text)
        return question

    def ingest(self, segment: RawAsrSegment, *, received_at_ms: int | None = None,
               merge_active: bool | None = None) -> bool:
        """Admit a final; duplicate/feedback sources never occupy pending."""
        if segment.scope != self.scope:
            self.reason = "stale_scope"
            return False
        if (not segment.is_final or segment.source != "loopback" or segment.speaker != "INTERVIEWER"
                or not segment.utterance_id or segment.segment_revision < 0
                or segment.start_ms < 0 or segment.end_ms < segment.start_ms):
            self.reason = "invalid_source"
            return False
        if is_feedback_only(segment.raw_text):
            self.reason = "feedback_only"
            return False
        retained = (*self._pending.values(), *(self.current.segments if self.current else ()))
        revision = max((item.segment_revision for item in retained if item.key == segment.key),
                       default=self._seen.get(segment.key, -1))
        revision = max(revision, self._seen.get(segment.key, -1))
        if segment.segment_revision <= revision:
            self.reason = "duplicate_segment"
            return False
        pending = dict(self._pending)
        pending[segment.key] = segment
        merge = bool(self._pending_merge or merge_active)
        if self.current is not None and (merge or any(item.key in pending for item in self.current.segments)):
            self._build_merged_question(self.current, self._ordered(pending.values()), relation="append")
        else:
            segments = self._ordered(pending.values())
            self._check_capacity(segments, join_question_fragments(item.raw_text for item in segments))
        # Validate the whole resulting question before advancing its sources or
        # dedupe floor: failure must not leave a truncated pending turn.
        self._pending[segment.key] = segment
        self._pending_merge = merge
        self._seen[segment.key] = segment.segment_revision
        self._seen.move_to_end(segment.key)
        if len(self._seen) > _MAX_SEEN:
            self._seen.popitem(last=False)
        self.reason = "final_ready"
        return True

    def submit(self, now_ms: int, *, force: bool = False,
               merge_active: bool | None = None) -> LogicalQuestion | None:
        """Submit finals now; endpoint timing belongs to the caller."""
        question = self.preview_submission(merge_active=merge_active)
        if question is not None:
            self.adopt_submission(question)
        return question

    def preview_submission(self, *, merge_active: bool | None = None) -> LogicalQuestion | None:
        if not self._pending:
            return None
        return self._assemble_pending(merge_active=merge_active)

    def _assemble_pending(self, *, merge_active: bool | None = None) -> LogicalQuestion:
        fragments = self._ordered(self._pending.values())
        correction = bool(self.current and any(item.key in self._pending for item in self.current.segments))
        merge = self._pending_merge if self._pending_merge is not None else bool(merge_active)
        if self.current is not None and (correction or merge):
            question = self._build_merged_question(self.current, fragments,
                relation="correction" if correction else "append")
        else:
            question = LogicalQuestion(self.scope, str(uuid4()), 0, fragments,
                                       max(item.end_ms for item in fragments), "new")
            self._check_capacity(fragments, question.text)
        return question

    def adopt_submission(self, question: LogicalQuestion) -> None:
        self.current = question
        self.clear_pending()
        self.reason = "submitted"

    def revise_current(self) -> LogicalQuestion | None:
        if self.current is not None:
            self.current = replace(self.current, revision=self.current.revision + 1, relation="manual_revision")
        return self.current

    def prepare_manual(self, text: str, now_ms: int, *, revise: bool = False) -> LogicalQuestion | None:
        """Explicit edits stay separate from their unchanged raw ASR sources."""
        question = self.preview_manual(text, now_ms, revise=revise)
        if question is not None:
            self.adopt_manual(question)
        return question

    def preview_manual(self, text: str, now_ms: int, *, revise: bool = False) -> LogicalQuestion | None:
        """Build a manual question without consuming pending sources or the current revision."""
        text = text.strip()
        if not text:
            return None
        self._check_capacity((), text)
        if self._pending:
            question = self._assemble_pending()
            return question if text == question.text else replace(question, edited_text=text, relation="manual_edit")
        if self.current is not None and text == self.current.text:
            if revise:
                return self.preview_manual_revision(self.current)
            return self.current
        return LogicalQuestion(self.scope, str(uuid4()), 0, (), now_ms, "manual_new", text)

    def preview_manual_revision(self, question: LogicalQuestion) -> LogicalQuestion:
        """Revise the exact same-scene question selected by the worker."""
        if question.scope != self.scope:
            raise ValueError("question_scope_mismatch")
        self._check_capacity((), question.text)
        return replace(question, revision=question.revision + 1, relation="manual_revision")

    def adopt_manual(self, question: LogicalQuestion) -> None:
        if self._pending:
            self.adopt_submission(question)
        else:
            self.current = question

    def clear_pending(self) -> None:
        self._pending.clear()
        self._pending_merge = None
        self.reason = "pending_cleared"

    def reset(self, scope: AssemblyScope) -> None:
        self.scope = scope
        self.current = None
        self.clear_pending()
        self._seen.clear()
        self.reason = "scope_reset"
