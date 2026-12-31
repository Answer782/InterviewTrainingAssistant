"""Disposable interview business owner, independent of Qt and session SQL.

Device/IPC entry points feed this owner confirmed records and commands. The
desktop owns the process deadline; a stuck cloud iterator never owns END.
"""
from __future__ import annotations

from .. import _course as course

import asyncio
import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from time import monotonic_ns
from uuid import UUID, uuid4

from ..answer.deepseek_api import DeepSeekApiUnavailable, cancel_open_request_task
from ..answer.deepseek_provider import (
    REQUEST_CLEANUP_ERRORS,
    DeepSeekAnswerProvider,
    DeepSeekContextLimit,
    DeepSeekProviderCleanupError,
    DeepSeekProviderUnavailable,
)
from ..answer.prompt_builder import candidate_free_request, completed_turn_message
from ..answer.tagged_stream import has_readable_text
from ..answer.topic_window import TOPIC_WINDOW_MAX_EVIDENCE, topic_window_is_usable
from ..answer_preferences import AnswerExpressionPreferences
from ..discourse import is_feedback_only
from ..domain import AnswerSection, AnswerStatus, CompletedConversationTurn, ImageAttachment
from ..pipeline.question_assembler import (
    AsrEndpoint,
    AssemblyScope,
    LogicalQuestion,
    QuestionAssembler,
    QuestionCapacityError,
    RawAsrSegment,
    join_question_fragments,
)
from ..pipeline.turns import EndpointPolicy, SupplementPolicy
from ..session.conversation import ConversationCoordinator
from ..session.speaker_transcripts import (
    MAX_JOIN_WAIT_NS,
    RECENT_INTERVIEWER_SOURCE_LIMIT,
    SUMMARY_INTERVIEWER_SOURCE_LIMIT,
    ConfirmedTranscript,
    TranscriptSpeaker,
)
from ..session.topic_router import TopicAdmission, TopicRouter, TopicScope
from ..storage.session_memory import InMemorySessionStore, SessionCapacityError, SpokenSummaryPlan
from .local_capacity import CAPACITY_PROFILES, CapacityProfile
from .session_answers import SessionAnswers
from .session_requests import spoken_context_items
from .voice_boundary import VoiceBoundary


@dataclass(frozen=True, slots=True)
class _ImageBatch:
    images: tuple[ImageAttachment, ...]
    answer_preferences: AnswerExpressionPreferences | None
    candidate_context_allowed: bool
    image_topic: str = ""


@dataclass(frozen=True, slots=True)
class _CourseReview:
    previous: LogicalQuestion
    records: tuple[ConfirmedTranscript, ...]
    candidate: str | None  # None invalidates a decision after a teacher correction.
    merged: bool
    deadline: int
    generation: int
    earlier: tuple[_CourseReview, ...] = ()
    stale_previews: tuple[str, ...] = ()

    def precedents(self, records=None) -> tuple[_CourseReview, ...]:
        # Either decision can change while a different interval is waiting
        # for transport. Keep only the flat, still-unsent chain.
        entry = replace(self, records=self.records if records is None else tuple(records), earlier=())
        return (*self.earlier, entry)


@dataclass(slots=True)
class _VoiceWait:
    resumed_ns: int
    recovery_id: int
    partial_deadline: float | None = None


class SessionWorker:
    """One live scene; no recovery audio, old-session restore, or write ACK.

    The assembler is the only question/revision allocator. Ordinary interview
    turns use publication boundaries. Course turns instead depend on the
    candidate's actual speech, never on how fast the model finished.
    """

    _IMAGE_VOICE_LIMIT = 8
    _IMAGE_VOICE_EXCERPT = 256
    _RECENT_ANSWERS_LIMIT = 8
    _SUMMARY_BATCH_LIMIT = 12
    _SUMMARY_RETRY_DELAY_NS = 60_000_000_000
    _REPLAY_FINAL_WAIT_SECONDS = 2.0

    def __init__(self, requests, provider, *, emit: Callable[[dict], None],
                 clock: Callable[[], int] = monotonic_ns, retry_answers: bool = True,
                 candidate_context_enabled: bool = True, candidate_muted: bool = False,
                 candidate_mute_requested: Callable[[], bool] | None = None,
                 read_final_delay_ms: Callable[[], int] | None = None,
                 endpoint_policy: EndpointPolicy | None = None,
                 supplement_policy: SupplementPolicy | None = None,
                 read_answer_preferences: Callable[[], AnswerExpressionPreferences] | None = None,
                 capacity: CapacityProfile = CAPACITY_PROFILES["standard"],
                 summarize_earlier_speech: bool = True,
                 stop_requested: Callable[[], bool] | None = None) -> None:
        self.requests, self.provider, self.emit, self.clock = requests, provider, emit, clock
        self._stop_requested = stop_requested
        self._candidate_context_enabled = candidate_context_enabled
        self._candidate_muted = candidate_muted
        self._candidate_mute_requested = candidate_mute_requested
        self._read_answer_preferences = read_answer_preferences
        self.endpoint_policy = endpoint_policy or EndpointPolicy()
        self.supplement_policy = supplement_policy or SupplementPolicy()
        self._read_final_delay_ms = (read_final_delay_ms
                                     if read_final_delay_ms is not None
                                     else lambda: self.endpoint_policy.auto_submit_wait_ms)
        self._summarize_earlier_speech = summarize_earlier_speech
        self.capacity = capacity
        self.memory = InMemorySessionStore(max_transcript_bytes=capacity.transcript_bytes,
                                           max_transcript_records=capacity.transcript_records)
        self.scope = self.memory.start(requests.project_id, requests.pack_epoch)
        self.conversation = ConversationCoordinator(
            backfill_recent_turns=self._backfill_recent_turns,
            topic_replay_usable=self._topic_replay_usable,
            omit_replayed_spoken_context=True,
        )
        self.conversation.activate(self.scope.project_id, self.scope.pack_epoch, self.scope.session_id)
        # Keep the course-mode flag on the worker as well as the boundary
        # owner.  Request preparation uses this flag to pass a selected
        # course topic through, and the previous refactor only initialized
        # ``_oral_boundary``.  That made every manual question in the course
        # project fail with ``AttributeError: _oral_course`` before the
        # request factory was called.
        self._oral_course = bool(getattr(requests, "_oral_course", False))
        self._oral_boundary = course.OralBoundary() if self._oral_course else None
        self._course_turn = VoiceBoundary(self._retire_after_cleanup_failure,
                                          supplement_policy=self.supplement_policy)
        self._course_review: _CourseReview | None = None
        # A zero-duration teacher turn can share its onset with a reply that
        # already justified a split. Do not spend that reply on the next turn.
        self._course_ties: dict[tuple, frozenset[tuple]] = {}
        if self._oral_boundary is not None:
            self.conversation._oral_boundary = self._oral_boundary
        self.assembler = QuestionAssembler(AssemblyScope(
            self.scope.project_id, self.scope.pack_epoch, self.scope.session_id),
            supplement_policy=self.supplement_policy)
        self.answers = SessionAnswers(provider, self.memory, self.conversation, self.scope,
                                      on_delta=self._delta, on_result=self._result,
                                      on_retry=self._retry, on_dispatch=self._answer_dispatched,
                                      on_standby=self._answer_standby,
                                      prepare_attempt=self._prepare_answer_attempt,
                                      dispatch_blocked=self._dispatch_blocked,
                                      wait_dispatch=self._resume_dispatch,
                                      broaden_full_pack=self._broaden_full_pack,
                                      retry_failed=retry_answers, stop_requested=stop_requested)
        self._prepare: asyncio.Task | None = None
        self._summary: asyncio.Task | None = None
        self._summary_retry_at_ns: int | None = 0
        # Keep only the standalone JSON cost of each omitted raw revision.
        # The current summary determines whether the original can fit again.
        self._summary_omitted_costs: dict[tuple, int] = {}
        self._provider_cleanup_error: BaseException | None = None
        self._end_cleanup_error: BaseException | None = None
        self._retired_answer_ids: tuple[str, ...] = ()
        self._request_build_lock = asyncio.Lock()
        self._candidate_changed = asyncio.Event()
        self._transcript_turn = 0
        self._candidate_open: dict[str, int] = {}
        self._candidate_previews: dict[str, ConfirmedTranscript] = {}
        self._spoken_epoch = 0
        self._pending_speech_epoch: tuple[int, bool] | None = None
        self._refresh_replayed_context = False
        self._extra_previews: set[str] = set()
        self._teacher_turns: dict[str, int] = {}
        self._source_turns: dict[tuple, int] = {}
        self._interviewer_open: dict[str, int] = {}
        self._extra_interviewer_open: set[str] = set()
        # A queued final keeps its receipt-time delay across live settings saves.
        self._pending_deadlines: dict[tuple, int] = {}
        self._interviewer_source_gap = False
        self._interviewer_ready = asyncio.Event()
        self._interviewer_ready.set()
        self._interviewer_changed = asyncio.Event()
        self._interviewer_resumed_ns = -1
        self._interviewer_recovery_id = 0
        self._automatic_wait: tuple[int, int, _VoiceWait] | None = None
        self._preparing_voice = False
        self._pending_finals: list[ConfirmedTranscript] = []
        self._image_batches: list[_ImageBatch] = []
        self._image_active = False
        self._image_voice: dict[tuple, ConfirmedTranscript] = {}
        self._image_voice_omitted = False
        self._image_voice_through_ns = -1
        self._ignore_voice_through_ns = -1
        self._last_body_ns: int | None = None
        # Routing spans retries of one answer. First-body latency only
        # describes the current physical attempt.
        self._answer_has_body = False
        self._answer_timing: tuple[int | None, int, int | None] | None = None
        self._first_body_ns: int | None = None
        self._previous_answer_text = ""
        self._finished_boundaries = deque(maxlen=4)
        # Exact source ownership lasts as long as stored questions in this
        # uninterrupted lane. Only acoustic inference uses the last four bounds.
        self._voice_questions: dict[str, LogicalQuestion] = {}
        self._live_logical = None
        self._streaming = False
        self._live_request = None
        self._live_sections = {section: "" for section in AnswerSection}
        self._closed = False
        self._topics = TopicRouter()
        self._topic_scope = TopicScope(self.scope.project_id, self.scope.pack_epoch, self.scope.session_id)
        self._topics.bind(self._topic_scope, getattr(getattr(requests, "pack", None), "resume_projects", ()))
        self._topic_sources: dict[str, int] = {}
        self._topic_expiry: asyncio.TimerHandle | None = None
        self._request_topic_sequence = 0
        self._downgraded_topic = None
        self.phase = "preparing"

    async def initialize(self) -> None:
        if not self._accepts_work():
            return
        if self.provider is not None:
            initialized = await self.requests.initialize_provider(self.provider, self.scope, self.conversation)
            if initialized is False:
                raise RuntimeError("ANSWER-PROVIDER-NOT-READY")
        if self._accepts_work():
            self.phase = "listening"
            self.emit({"kind": "ready", "session_id": self.scope.session_id})

    def _accepts_work(self) -> bool:
        # The original shared STOP revokes new business work immediately.
        # end()/close() still own the original tasks and their release proof.
        return not self._closed and (self._stop_requested is None or not self._stop_requested())

    @property
    def candidate_muted(self) -> bool:
        # A close can take effect while a preceding host command still owns
        # the command queue. Reopening still requires the local application.
        return self._candidate_muted or (
            self._candidate_mute_requested is not None and self._candidate_mute_requested())

    @property
    def _uses_candidate_context(self) -> bool:
        return self._candidate_context_enabled and not self.candidate_muted

    def set_candidate_muted(self, muted: bool) -> None:
        self._candidate_muted = muted
        if muted:
            self.audio_gap(TranscriptSpeaker.CANDIDATE)

    @property
    def image_busy(self) -> bool:
        return self._image_active or bool(self._image_batches)

    @property
    def _can_merge_voice(self) -> bool:
        logical = self._live_logical
        # An independently typed question has no ASR sources. Speech heard
        # during its answer belongs to the next voice question.
        independent = logical is not None and logical.edited_text is not None and not logical.segments
        if (self._oral_boundary is not None and logical is not None
                and (logical.question_id in self._oral_boundary.questions) != bool(self._topics.state.manual_topic_id)):
            return False
        if (self._oral_boundary is not None and logical is not None
                and any((record.source_key in self._oral_boundary.sources) != (
                    logical.question_id in self._oral_boundary.questions)
                        for record in self._pending_finals)):
            # A user can switch back while an opposite-scope final is still queued.
            # Keep FIFO instead of folding that final into the active answer.
            return False
        return not self._interviewer_source_gap and not independent

    def _dispatch_next_voice(self) -> None:
        if self._course_turn.current is not None:
            return
        if self._pending_finals:
            records, self._pending_finals = self._pending_finals, []
            if self._oral_boundary is not None:
                records, self._pending_finals = self._first_course_batch(records)
                deadline = self._pending_deadlines[self._voice_trigger(records).source_key]
            if self._assemble(records, merge=False):
                if self._oral_course and len(records) > 1:
                    # A new voice turn queued behind manual work may have
                    # silently joined several sources before any mic final.
                    active = self._live_logical
                    first = active.segments[0]
                    previous = replace(active, segments=(first,), last_speech_ms=first.end_ms)
                    rest = tuple(row for row in records if row.source_key != first.transcript_source_key)
                    self._course_review = _CourseReview(
                        previous, rest, "", True, deadline, self._oral_boundary.generation)
                self._restart_course_turn()
            elif self._pending_finals:
                self._dispatch_next_voice()

    def _can_decide_course_head(self):
        logical = self._live_logical
        if (not self._oral_course or not self._pending_finals or self._interviewer_source_gap
                or logical is None or not logical.segments or self.assembler.current is not logical):
            return False
        extra = logical.question_id in self._oral_boundary.questions
        # The head can have waited behind a manual answer while the user
        # changed chapters. Its own sources still belong to the original scope.
        return extra == (self._pending_finals[0].source_key in self._oral_boundary.sources)

    def _first_course_batch(self, records, *, separate_replies=True):
        # A later chapter must not disable a decision in the leading group.
        sources = self._oral_boundary.sources
        extra = records[0].source_key in sources
        cut = next((i for i, row in enumerate(records) if (row.source_key in sources) != extra), len(records))
        records, tail = records[:cut], records[cut:]
        if len(records) < 2 or not separate_replies or not self._uses_candidate_context:
            return records, tail
        ordered = sorted(records, key=lambda item: (item.start_ns, item.end_ns))
        replies = self._course_replies(ordered[0].start_ns, ordered[-1].start_ns, extra)
        for index, (previous, following) in enumerate(zip(ordered, ordered[1:]), 1):
            if any(previous.start_ns < item.start_ns <= following.start_ns
                   and item.end_ns >= previous.end_ns and item.raw_text.strip() for item in replies):
                keys = {item.source_key for item in ordered[:index]}
                # Preserve receipt order and each source's original delay.
                return ([item for item in records if item.source_key in keys],
                        [item for item in records if item.source_key not in keys] + tail)
        return records, tail

    @property
    def failure_error(self) -> BaseException | None:
        return self._provider_cleanup_error or self.answers.failure_error

    def _backfill_recent_turns(self) -> tuple[CompletedConversationTurn, ...]:
        complete = self.memory.complete_answers(self.scope)
        return tuple(
            CompletedConversationTurn(
                self.scope.project_id, self.scope.pack_epoch, self.scope.session_id,
                item.question_id, item.revision, item.raw_text,
                completed_turn_message(item.raw_text), item.answer_text,
                answer_id=item.answer_id, committed_at=item.completed_at,
            )
            for item in complete[-self.conversation.MAX_RECENT_TURNS:]
            if item.completed_at is not None
        )

    def recovery_answer_ids(self) -> tuple[str, ...]:
        """Report only the valid completed identities from this worker's scene."""
        if self._stop_requested is not None and self._stop_requested():
            return ()
        if self._closed:
            return self._retired_answer_ids
        complete = self.memory.complete_answers(self.scope)
        return tuple(item.answer_id for item in complete[-self._RECENT_ANSWERS_LIMIT:])

    def _retire_after_cleanup_failure(self, error: BaseException) -> None:
        # The pump may already have confirmed a failure before the host's next
        # poll. Preserve its identity and retain this independent cleanup fault.
        failure = self.failure_error
        self._provider_cleanup_error = failure or error
        if failure is not None and error is not failure and error is not self._end_cleanup_error:
            self._end_cleanup_error = (
                error if self._end_cleanup_error is None
                else DeepSeekProviderCleanupError(self._end_cleanup_error, error)
            )
        if self._closed:
            return
        # The host reports this failure after the worker revokes the scene.
        # Keep only the original valid identities for that report.
        self._retired_answer_ids = self.recovery_answer_ids()
        task = asyncio.current_task()
        if self._prepare is task:
            self._prepare = None
        if self._summary is task:
            self._summary = None
        self.end()

    def select_topic(self, topic_id: str) -> bool:
        if not self._accepts_work():
            return False
        try:
            admission = self._preview_topic(topic_id)
        except ValueError:
            return False
        self._commit_topic(admission)
        return True

    def _preview_topic(self, topic_id: str) -> TopicAdmission:
        if type(topic_id) is not str:
            raise ValueError("invalid_topic_id")
        return self._topics.preview("", explicit_topic=topic_id, clear_all=topic_id == "")

    def _commit_topic(self, admission: TopicAdmission) -> None:
        if (self._course_turn.current is not None
                and admission.before.manual_topic_id != admission.after.manual_topic_id):
            # Resolve received speech under the selection that actually owned
            # it. A response from the previous selection cannot change it later.
            self._finish_course_turn(merge=True)
        self._topics.commit(admission)
        if self._oral_boundary is not None:
            self._oral_boundary.switch(admission, self.clock())
        self._set_topic_expiry()

    def _topic_now(self) -> float:
        return self.clock() / 1_000_000_000

    def _set_topic_expiry(self) -> None:
        if self._topic_expiry is not None:
            self._topic_expiry.cancel()
            self._topic_expiry = None
        window = self._topics.window
        if window is None:
            self._topic_sources.clear()
        if not self._accepts_work():
            return
        self.emit({"kind": "automatic_topic", "session_id": self.scope.session_id,
                   "label": window.topic_label[:128] if window is not None else ""})
        if window is not None:
            # The process-owned timer only retires the window it was made for.
            delay = max(0.0, window.expires_at - self._topic_now()) + 0.001
            self._topic_expiry = asyncio.get_running_loop().call_later(delay, self._expire_topic, window)

    def _expire_topic(self, window) -> None:
        if not self._accepts_work() or self._topics.window is not window:
            return
        self._topics.usable_window(now=self._topic_now())
        self._set_topic_expiry()

    def _usable_topic(self):
        previous = self._topics.window
        window = self._topics.usable_window(now=self._topic_now())
        if previous is not None and window is None:
            self._set_topic_expiry()
        return window

    def _retire_topic_source(self, question_id: str, revision: int) -> None:
        retained = self._topic_sources.get(question_id)
        if retained is not None and revision > retained:
            # The active window can contain merged evidence from an earlier
            # completed answer even when its visible source is more recent.
            self._topics.clear_automatic()
            self._set_topic_expiry()

    def _topic_replay_usable(self, source: tuple[str, str, int]) -> bool:
        window_id, question_id, revision = source
        window = self._topics.window
        return (window is not None and window.window_id == window_id
                and self._topic_sources.get(question_id) == revision
                and topic_window_is_usable(
                    window, project_id=self.scope.project_id,
                    pack_epoch=self.scope.pack_epoch, now=self._topic_now()))

    async def _broaden_full_pack(self, request):
        if self.requests.downgrade_full_pack():
            self.emit({"kind": "material_strategy_downgraded", "session_id": self.scope.session_id})
            self.requests.start_semantic_model()
        broad = await self.requests.broaden_full_pack(request)
        # Keep the original answer identity for retry and dispatch callbacks.
        # Retain just the local admission decision for its terminal topic.
        if (self._accepts_work() and self._live_request is not None
                and self._live_request.answer_id == request.answer_id):
            self._downgraded_topic = replace(broad.evidence, query="", hits=())
            if (self._downgraded_topic.retrieval_mode == "EXCLUDED"
                    and self._request_topic_sequence == self._topics.state.sequence):
                self._topics.clear_automatic()
                self._set_topic_expiry()
        return broad

    def _prepare_answer_attempt(self, request):
        if self._refresh_replayed_context and self._live_request is not None and (
                request.answer_id == self._live_request.answer_id):
            self._refresh_replayed_context = False
            request = self._refresh_course_context(request, self._live_logical, self._answer_timing[0])
        if request.topic_window is not None and request.topic_window is not self._usable_topic():
            # An already admitted attempt stays immutable. A queued attempt
            # or a retry must observe the current scene before it can send.
            request = replace(request, topic_window=None, topic_window_mode="CLEARED")
        if not self._uses_candidate_context or not request.candidate_context_allowed:
            request = candidate_free_request(request)
        return request

    def _topic_request(self, request, sequence):
        # Course retrieval already resolves explicit references against the
        # admitted teacher transcript. Interview topic windows can attach
        # partial excerpts from an unrelated, completed question.
        if self._oral_course:
            return request
        state = self._topics.state
        if state.sequence != sequence or state.manual_topic_id or request.image_attachments:
            return request
        if request.evidence.retrieval_mode == "EXCLUDED":
            self._topics.clear_automatic()
            self._set_topic_expiry()
            return request
        window = self._usable_topic()
        if window is None:
            return request
        matches = self._topics.matching_topics(request.question)
        same_topic = not matches or (len(matches) == 1 and matches[0].project_id == window.topic_id)
        # A same-question revision supersedes its old completed evidence.
        if window.source_question_id != request.question_id and same_topic and self._topics.classify(
            request.question, now=self._topic_now(), current_anchors=request.evidence.topic_anchors,
            window=window, use_current=False,
        ).is_candidate:
            # Preserve the prompt's distinction between old candidate evidence and fresh hits.
            return replace(request, topic_window=window, topic_window_mode="CONTINUE_CANDIDATE")
        self._topics.clear_automatic()
        self._set_topic_expiry()
        return request

    def _remember_topic(self, request, local_references) -> None:
        if self._oral_course:
            return
        state = self._topics.state
        selection = self._downgraded_topic or request.evidence
        if (self._request_topic_sequence != state.sequence or state.manual_topic_id
                or request.image_attachments or selection.retrieval_mode == "EXCLUDED"):
            return
        matches = self._topics.matching_topics(request.question)
        if len(matches) > 1:
            return
        topic = matches[0] if matches else None
        window = self._usable_topic()
        previous = window if window is request.topic_window else None
        if request.broad_pack_evidence or request.full_pack_material:
            # A full-pack request may have downgraded in the answer pump.
            # Only the terminal receipt knows which complete excerpts fit.
            sent_ids = tuple(identifier for kind, identifier, _ in local_references
                             if kind in {"context", "priority"})
            try:
                hits = self.requests.retriever.resolve_evidence_ids(
                    sent_ids, maximum=TOPIC_WINDOW_MAX_EVIDENCE) if sent_ids else ()
            except ValueError:
                # Inconsistent receipts cannot seed future turns or hide this answer.
                self._topics.clear_automatic()
                self._set_topic_expiry()
                return
        else:
            hits = tuple(hit for hit in request.evidence.hits
                         if hit.source_kind in {"CONTEXT_PACK", "CONTEXT_PACK_PRIORITY"})
        evidence = replace(selection, hits=hits)
        if topic is not None:
            evidence = replace(evidence, topic_anchors=tuple(dict.fromkeys((topic.label, *evidence.topic_anchors))))
        supported = bool(hits and evidence.evidence_sufficient and (
            request.broad_pack_evidence or self._downgraded_topic is not None))
        if previous is not None or evidence.topic_anchors or request.fixed_candidate_ids or supported:
            updated = self._topics.build_automatic(
                question=request.question, question_id=request.question_id,
                question_revision=request.question_revision, evidence=evidence,
                fixed_candidate_ids=request.fixed_candidate_ids, now=self._topic_now(), previous=previous,
                topic_id=topic.project_id if topic is not None else "",
                topic_label=topic.label if topic is not None else previous.topic_label if previous else "",
            )
            if updated is not None:
                if previous is None:
                    self._topic_sources.clear()
                # Only admitted complete questions contribute. The existing
                # in-memory session question capacity also bounds this map.
                self._topic_sources[request.question_id] = request.question_revision
            self._set_topic_expiry()

    def onset(self, speaker: TranscriptSpeaker, utterance_id: str, start_ns: int) -> None:
        if not self._accepts_work():
            return
        if speaker is TranscriptSpeaker.CANDIDATE:
            if not self._uses_candidate_context:
                return
            if len(self._candidate_open) >= 64 and utterance_id not in self._candidate_open:
                raise ValueError("ASR-OPEN-UTTERANCE-LIMIT")
            self._bind_candidate_onset(utterance_id, start_ns)
        else:
            if len(self._interviewer_open) >= 64 and utterance_id not in self._interviewer_open:
                raise ValueError("ASR-OPEN-UTTERANCE-LIMIT")
            self._interviewer_open[utterance_id] = start_ns
            if self._oral_boundary is not None and self._oral_boundary.extra_at(
                    start_ns, self._topics.state.manual_topic_id):
                self._extra_interviewer_open.add(utterance_id)
            else:
                self._extra_interviewer_open.discard(utterance_id)

    def _bind_candidate_onset(self, utterance_id: str, start_ns: int) -> None:
        self._candidate_open[utterance_id] = start_ns
        if self._oral_boundary is not None and self._oral_boundary.extra_at(
                start_ns, self._topics.state.manual_topic_id):
            self._extra_previews.add(utterance_id)
        else:
            self._extra_previews.discard(utterance_id)

    def confirm_candidate_onset(self, utterance_id: str, start_ns: int) -> None:
        if not self._accepts_work() or self.candidate_muted:
            return
        previous = self._candidate_open.get(utterance_id)
        if previous is not None and previous != start_ns:
            # The original wait may already be active. Re-evaluate its cutoff
            # without reopening a settled or retired utterance.
            self._bind_candidate_onset(utterance_id, start_ns)
            preview = self._candidate_previews.get(utterance_id)
            if preview is not None:
                self._candidate_previews[utterance_id] = replace(
                    preview, start_ns=start_ns, end_ns=max(start_ns, preview.end_ns))
                self._spoken_epoch += 1
            self._candidate_changed.set()

    def preview_candidate(self, utterance: str, text: str, start: int) -> None:
        """Keep only the newest interim text, outside confirmed speech and summaries."""
        if (not self._oral_course or not self._uses_candidate_context or not self._accepts_work()
                or utterance not in self._candidate_open or not text.strip()):
            return
        now = self.clock()
        # The capture owner may have corrected an initially uncertain onset.
        # A later preview cannot move it across a manual chapter switch.
        start = self._candidate_open[utterance]
        previous = self._candidate_previews.get(utterance)
        text = text[:8192]
        self._candidate_previews[utterance] = ConfirmedTranscript(
            self.scope, TranscriptSpeaker.CANDIDATE, "temporary-preview", 0, utterance, 0,
            text, start, max(start, now), now, is_partial=True)
        # A repeated hypothesis can extend the overlap interval, but does
        # not require cancelling an identical, already prepared HTTP request.
        if (previous is None or previous.raw_text != text or previous.start_ns != start
                or (self._course_review and any(
                    segment.acoustic_start_ns < start and previous.end_ns < segment.acoustic_end_ns <= now
                    for question in (self._live_logical, self._course_review.previous,
                                     *(step.previous for step in self._course_review.earlier))
                    for segment in question.segments if not segment.feedback_only))):
            self._spoken_epoch += 1

    def _drop_preview(self, utterance: str) -> None:
        self._spoken_epoch += 1
        self._candidate_open.pop(utterance, None)
        self._candidate_previews.pop(utterance, None)
        self._extra_previews.discard(utterance)
        self._candidate_changed.set()

    def _previews(self, extra: bool) -> tuple[ConfirmedTranscript, ...]:
        return tuple(item for key, item in self._candidate_previews.items()
                     if extra or key not in self._extra_previews)

    def display_turn(self, item) -> int:
        return self._source_turns.get(item.raw.source_key, item.display_turn)

    def final(self, record: ConfirmedTranscript) -> bool:
        if not self._accepts_work() or record.scope != self.scope or record.is_partial:
            return False
        if self.candidate_muted and record.speaker is TranscriptSpeaker.CANDIDATE:
            return False
        exact, latest = self.memory.transcript_matches(record)
        if exact is not None:
            return exact.raw == record
        # A revision received after submission updates the original row.
        display_turn = latest.display_turn if latest is not None else self._transcript_turn
        try:
            accepted = self.memory.record_transcript(record, display_turn=display_turn)
        except SessionCapacityError:
            # End this preview and unblock its dependent work. The missing
            # transcript is a capacity rejection, not a capture-lane fault.
            self.settle_empty(record.speaker, record.utterance_id)
            self.emit({"kind": "error", "code": "ASR-TRANSCRIPT-CAPACITY"})
            return False
        if not accepted:
            return False
        higher_revision = latest is not None and record.segment_revision > latest.raw.segment_revision
        if self._oral_course and higher_revision and record.speaker is TranscriptSpeaker.INTERVIEWER:
            self._spoken_epoch += 1
        if self._oral_boundary is not None and latest is None:
            if (record.speaker is TranscriptSpeaker.CANDIDATE
                    and self._candidate_open.get(record.utterance_id) == record.start_ns):
                # Preserve the observed selection even for two commands in
                # the same coarse clock tick. A corrected onset is rebound above.
                if record.utterance_id in self._extra_previews:
                    self._oral_boundary.sources.add(record.source_key)
            elif (record.speaker is TranscriptSpeaker.INTERVIEWER
                  and self._interviewer_open.get(record.utterance_id) == record.start_ns):
                if record.utterance_id in self._extra_interviewer_open:
                    self._oral_boundary.sources.add(record.source_key)
            else:
                self._oral_boundary.admit_voice(record, self._topics.state.manual_topic_id)
        self.emit({"kind": "transcript", "speaker": record.speaker.value,
                   "raw_text": record.raw_text, "source_key": record.source_key,
                   "revision": record.segment_revision, "utterance_id": record.utterance_id,
                   "display_turn": self._source_turns.get(record.source_key, display_turn),
                   "capture_start_ns": record.start_ns,
                   "capture_end_ns": record.end_ns})
        if not self._accepts_work():
            return True  # The transcript was already admitted before STOP.
        if record.speaker is TranscriptSpeaker.CANDIDATE:
            if not self._uses_candidate_context:
                return True
            self._drop_preview(record.utterance_id)
            if (self._course_turn.current is not None and self._pending_finals
                    and self._live_logical is not None and (latest is None or higher_revision)
                    and (record.source_key in self._oral_boundary.sources)
                        == (self._live_logical.question_id in self._oral_boundary.questions)
                    and record.start_ns <= max(item.end_ns for item in self._pending_finals)
                    and any(not item.feedback_only and item.acoustic_end_ns <= record.end_ns
                            for item in self._live_logical.segments)):
                # A final can complete the reply while the classifier is in flight.
                self._restart_course_turn()
        else:
            self._interviewer_open.pop(record.utterance_id, None)
            self._extra_interviewer_open.discard(record.utterance_id)
            self._interviewer_changed.set()
            if self.image_busy:
                self._remember_image_voice(record)
            # Manual submission/cancel discard old input. An ended picture
            # suppresses new voice dispatch but still allows a proven correction.
            eligible = (self.provider is not None and record.start_ns > self._ignore_voice_through_ns
                        and (latest is None or higher_revision))
            if (not eligible and higher_revision and self._oral_course and self.provider is not None
                    and not self._interviewer_source_gap and self._live_logical is not None):
                # The manual cutoff bars old speech from starting a new answer.
                # An exact correction may still revoke a *different* stored turn.
                owner = self._voice_question_for_source(self._segment(record))
                eligible = owner is not None and owner.question_id != self._live_logical.question_id
            feedback = is_feedback_only(record.raw_text)
            if eligible and feedback and latest is not None and not self._interviewer_source_gap:
                self._withdraw_feedback_source(record)
            eligible = eligible and not feedback
            corrected_previous = (eligible and not self._interviewer_source_gap
                                  and self._revise_previous_question(record, same_source=latest is not None))
            if (eligible and not corrected_previous and not self.image_busy
                    and record.start_ns <= self._image_voice_through_ns):
                # Speech captured before/during a screenshot may only be
                # finalized by replay after the screenshot answer is finished.
                self._remember_image_voice(record)
                self._finish_image_voice()
            if (eligible and not corrected_previous and not self.image_busy
                    and record.start_ns > self._image_voice_through_ns):
                can_merge = self._can_merge_voice
                if (self._oral_boundary is not None and self._live_logical is not None
                        and (record.source_key in self._oral_boundary.sources) != (
                            self._live_logical.question_id in self._oral_boundary.questions)):
                    can_merge = False
                # A higher revision of the active source retains its owner,
                # even with another chapter waiting behind this answer.
                if (self._oral_course and higher_revision and not self._interviewer_source_gap
                        and self._live_logical is not None and self._live_logical is self.assembler.current
                        and record.source_key in self._question_transcript_sources(self._live_logical)):
                    can_merge = True
                if not can_merge and self._course_turn.current is not None:
                    self._finish_course_turn(merge=True)
                if (self._oral_course and can_merge and self._live_logical is not None
                        and self._live_logical.segments and self._live_logical is self.assembler.current):
                    self._course_final(record)
                elif self._streaming and can_merge and not self._answer_has_body:
                    self._assemble((record,), merge=True, before_first_body=True)
                elif self._streaming and (not can_merge or record.start_ns > self._last_body_ns):
                    self._queue_voice(record)
                else:
                    merge = (can_merge and self._last_body_ns is not None
                             and record.start_ns <= self._last_body_ns)
                    self._assemble((record,), merge=merge)
            self._try_images()
        self._schedule_summary()
        return True

    def settle_empty(self, speaker: TranscriptSpeaker, utterance_id: str) -> None:
        """Settle an open utterance without publishing transcript text."""
        if not self._accepts_work():
            return
        if speaker is TranscriptSpeaker.CANDIDATE:
            if self._uses_candidate_context:
                self._drop_preview(utterance_id)
        else:
            self._interviewer_open.pop(utterance_id, None)
            self._extra_interviewer_open.discard(utterance_id)
            self._interviewer_changed.set()
            self._try_images()
        self.emit({"kind": "transcript_empty", "speaker": speaker.value, "utterance_id": utterance_id})

    def discard_interviewer_input(self) -> None:
        """Revoke open and queued voice input while preserving dispatched work."""
        self._interviewer_open.clear()
        self._extra_interviewer_open.clear()
        self._interviewer_changed.set()
        self._course_turn.cancel()
        self._pending_finals.clear()
        self._pending_deadlines.clear()
        self.assembler.clear_pending()
        self._try_images()

    def set_audio_recovering(self, speaker: TranscriptSpeaker, recovering: bool) -> None:
        """Hold automatic voice requests until the interviewer's backlog drains.

        Final text and previous answer boundaries belong to the scene, not to
        a particular ASR connection. Only unsettled previews lose their owner.
        """
        if not self._accepts_work():
            return
        if speaker is TranscriptSpeaker.CANDIDATE:
            if recovering:
                self.audio_gap(speaker)
        elif recovering:
            self._interviewer_ready.clear()
            if self._can_decide_course_head():
                self._restart_course_turn()
            else:
                # Leave the last physically unsubmitted review available for
                # the next recovery generation, but revoke the old classifier.
                self._course_turn.cancel()
            self._interviewer_open.clear()
            self._extra_interviewer_open.clear()
            self._interviewer_changed.set()
            # A queued screenshot may be waiting only for an old preview.
            self._try_images()
        elif not self._interviewer_ready.is_set():
            self._interviewer_resumed_ns = self.clock()
            self._interviewer_recovery_id += 1
            self._interviewer_ready.set()

    def audio_gap(self, speaker: TranscriptSpeaker) -> None:
        """Set an explicit pause boundary, independent of automatic recovery."""
        if not self._accepts_work():
            return
        if speaker is TranscriptSpeaker.CANDIDATE:
            self._candidate_open.clear()
            self._spoken_epoch += 1
            self._candidate_previews.clear()
            self._extra_previews.clear()
            self._candidate_changed.set()
            if self._course_turn.current is not None:
                self._restart_course_turn()
        else:
            self._interviewer_ready.set()
            if self._streaming and (self._preparing_voice or self._automatic_wait is not None):
                self._retire_live_answer()
                self.emit({"kind": "answer_result", "status": AnswerStatus.CANCELLED.value,
                           "code": "", "snapshot": self.snapshot(), "replaces_visible_answer": True})
            self._ignore_voice_through_ns = self.clock()
            # Keep an already dispatched answer. New speech after the gap
            # cannot complete or revise its pre-gap question.
            self._interviewer_source_gap = True
            self._finished_boundaries.clear()
            self._voice_questions.clear()
            self.discard_interviewer_input()

    def _voice_deadline(self, record: ConfirmedTranscript) -> int:
        delay = self._read_final_delay_ms()
        if type(delay) is not int or delay < 0:
            delay = self.endpoint_policy.auto_submit_wait_ms
        return record.received_ns + delay * 1_000_000

    def _voice_trigger(self, records):
        if self._oral_course and len(records) > 1:
            # Arrival order is independent of a corrected source's queue
            # position, including when Windows reports identical timestamps.
            by_source = {row.source_key: row for row in records}
            for key in reversed(self._pending_deadlines):
                if key in by_source:
                    return by_source[key]
            return max(reversed(records), key=lambda item: item.received_ns)
        return records[-1]

    def _queue_voice(self, record: ConfirmedTranscript) -> bool:
        if self._oral_course:
            for i, old in enumerate(self._pending_finals):
                if old.source_key == record.source_key:
                    # Preserve FIFO and stable source order for equal clocks.
                    # The newest receipt still owns the batch's submit delay.
                    self._pending_finals[i] = record
                    self._pending_deadlines.pop(record.source_key, None)
                    self._pending_deadlines[record.source_key] = self._voice_deadline(record)
                    return True
        self._pending_finals = [item for item in self._pending_finals if item.source_key != record.source_key]
        if len(self._pending_finals) >= 64:
            self.emit({"kind": "error", "code": "ASR-QUESTION-CAPACITY"})
            return False
        self._pending_finals.append(record)
        self._pending_deadlines[record.source_key] = self._voice_deadline(record)
        return True

    def _course_final(self, record: ConfirmedTranscript) -> None:
        logical = self._live_logical
        if record.source_key in self._question_transcript_sources(logical):
            # A revision of the same ASR source is never a new question.
            self._course_turn.cancel()
            self._assemble((record,), merge=True)
            self._restart_course_turn()
        elif self._queue_voice(record):
            # The two ASR lanes can finish out of order. Keep the sources
            # separate until this final's existing submission deadline, even
            # if the previous question has not yet left the worker.
            self._restart_course_turn()

    def _restart_course_turn(self) -> None:
        if self._can_decide_course_head():
            self._course_turn.replace(self._decide_course_turn(self._live_logical))

    def _course_replies(self, first, last, extra):
        records = [item for item in self.memory.candidate_transcripts_between(self.scope, first, last)
                   if (item.source_key in self._oral_boundary.sources) == extra]
        records.extend(item for key, item in self._candidate_previews.items()
                       if (key in self._extra_previews) == extra and first <= item.end_ns and item.start_ns <= last)
        return records

    def _reply_after(self, item, onset, end, source):
        if item.end_ns < end:
            return False
        if item.start_ns != onset or end != onset:
            return item.start_ns > onset
        used = self._course_ties.get(source, ())
        return (item.source_key not in used and
                (item.speaker, "temporary-preview", 0, item.utterance_id) not in used)

    def _candidate_interval(self, logical, incoming):
        if not self._uses_candidate_context:
            return []
        # Match the onset interval used by _first_course_batch. An answer
        # can continue through an interruption or begin during the question's
        # last syllable, but its onset can belong to only one of two turns.
        onset = min(item.acoustic_start_ns for item in logical.segments if not item.feedback_only)
        first = min(item.acoustic_end_ns for item in logical.segments if not item.feedback_only)
        last = min(item.start_ns for item in incoming)
        extra = logical.question_id in self._oral_boundary.questions
        # With zero-duration finals the Windows clock can give a teacher
        # and the following reply the same tick. Retain that observed reply.
        source = next(item.transcript_source_key for item in logical.segments if not item.feedback_only)
        return [item for item in self._course_replies(first, last, extra)
                if self._reply_after(item, onset, first, source)]

    def _settle_course_ties(self, previous, records, merge):
        for row in records:
            self._course_ties.pop(row.source_key, None)
        first = min(records, key=lambda row: (row.start_ns, row.end_ns))
        if not merge and first.start_ns == first.end_ns:
            used = frozenset(item.source_key for item in self._candidate_interval(previous, records)
                             if item.start_ns == first.start_ns and item.raw_text.strip())
            left = next(item for item in previous.segments if not item.feedback_only)
            if left.acoustic_start_ns == first.start_ns:
                used |= self._course_ties.get(left.transcript_source_key, frozenset())
            if used:
                self._course_ties[first.source_key] = used

    def _candidate_between(self, logical: LogicalQuestion, incoming) -> str:
        records = self._candidate_interval(logical, incoming)
        # Never classify a truncated answer. The provider also checks the
        # combined size of this speech and both questions before dispatch.
        remaining = 32 * 1024
        for item in records:
            remaining -= len(item.raw_text.strip().encode("utf-8"))
            if remaining < 0:
                return ""
        records.sort(key=lambda item: (item.start_ns, item.received_ns))
        return join_question_fragments(item.raw_text for item in records)

    async def _decide_course_turn(self, logical: LogicalQuestion) -> None:
        task = asyncio.current_task()
        generation = self._oral_boundary.generation

        def current() -> bool:
            return (self._accepts_work() and self._course_turn.current is task
                    and self._live_logical is logical and self._can_decide_course_head()
                    and self._oral_boundary.generation == generation)

        merge = True
        batch = None
        candidate = None
        extend = None
        try:
            head, _ = self._first_course_batch(self._pending_finals, separate_replies=False)
            last = self._voice_trigger(head)
            await self._wait_for_voice_dispatch(
                last.received_ns, self._pending_deadlines[last.source_key], current=current)
            if not current():
                return
            batch, _ = self._first_course_batch(self._pending_finals)
            review = self._course_review
            records = sorted(batch, key=lambda item: (item.start_ns, item.end_ns))
            candidate = self._candidate_between(logical, records)
            if (review is not None and review.generation == generation
                    and (not candidate or (review.merged and candidate != review.candidate))
                    and not self._first_course_batch([*review.records, *batch])[1]):
                # No reply separates the incoming teacher fragments. Their
                # first boundary is still provisional until native dispatch.
                # A previously merged, still-valid spoken reply may instead
                # support a fresh decision against the now complete question.
                extend = review
            else:
                incoming = join_question_fragments(item.raw_text for item in records)
                merge = not await self._course_turn.new_question(
                    self.answers.provider, session_id=self.scope.session_id, previous_question=logical.text,
                    incoming_question=incoming, candidate_text=candidate,
                    current=lambda: (current() and self._uses_candidate_context and self._interviewer_ready.is_set()
                                     and self._candidate_between(logical, records) == candidate))
        except REQUEST_CLEANUP_ERRORS:
            # VoiceBoundary owns the cleanup failure receipt.
            raise
        except Exception:
            # An unavailable classifier cannot silently discard the first half
            # of a question. Keep every original source for the answer model.
            merge = True
        if current():
            if batch is not None and batch != self._first_course_batch(self._pending_finals)[0]:
                self._restart_course_turn()
                return
            self._finish_course_turn(merge=merge, decide_batch=True, extend=extend, judged=candidate)

    def _finish_course_turn(self, *, merge: bool, decide_batch: bool = False,
                            extend: _CourseReview | None = None, judged=None) -> None:
        self._course_turn.cancel()
        # Cancelling a review of an unsent answer must not consume a waiting
        # question from the other chapter as if it were a supplement.
        if self._pending_finals and not self._can_decide_course_head():
            return
        records, self._pending_finals = self._pending_finals, []
        if records:
            records, self._pending_finals = self._first_course_batch(records, separate_replies=decide_batch)
            previous = self._live_logical
            prior = self._course_review
            deadline = self._pending_deadlines[self._voice_trigger(records).source_key]
            if self._assemble(records, merge=merge,
                              course_stage="voice_course_append" if merge else "voice_course_new") and decide_batch:
                self._settle_course_ties(previous, records, merge)
                if extend is not None:
                    self._course_review = replace(extend, records=(*extend.records, *records), deadline=deadline)
                else:
                    evidence = self._candidate_between(previous, records)
                    # A changing hypothesis invalidates the old decision. Keep
                    # the conservative merge until that hypothesis settles.
                    stale = tuple(item.utterance_id for item in self._candidate_interval(previous, records)
                                  if item.is_partial) if judged != evidence else ()
                    self._course_review = _CourseReview(
                        previous, tuple(records), evidence, merge, deadline, self._oral_boundary.generation,
                        prior.precedents() if prior and prior.generation == self._oral_boundary.generation else (),
                        stale)
            self._restart_course_turn()
        self._try_images()

    def _corrected_course_review(self, logical, deadline):
        review = self._course_review
        if (review is None or logical.relation != "correction" or deadline is None
                or self._live_logical is None or logical.question_id != self._live_logical.question_id
                or review.generation != self._oral_boundary.generation):
            return None
        # Only keep still-active sources, always using their latest exact
        # revision. A correction to feedback may withdraw one whole fragment.
        active = {item.transcript_source_key for item in logical.segments if not item.feedback_only}
        incoming = tuple(self.memory.transcript_matches(item)[1].raw
                         for item in review.records if item.source_key in active)
        if not incoming:
            return None
        previous = review.previous
        if review.merged:
            sources = self._question_transcript_sources(previous)
            segments = tuple(item for item in logical.segments if item.transcript_source_key in sources)
            if not active.intersection(sources):
                return None
            previous = replace(previous, segments=segments,
                               last_speech_ms=max(item.end_ms for item in segments if not item.feedback_only))
        return replace(review, previous=previous, records=incoming, candidate=None, deadline=deadline)

    def _latest_review_records(self, records):
        latest = (self.memory.transcript_matches(item)[1].raw for item in records)
        return tuple(item for item in latest if not is_feedback_only(item.raw_text))

    def _course_review_active(self, review: _CourseReview) -> bool:
        # A following chapter cannot suppress a correction to this unsent
        # question. Only its own scope and generation authorize a recheck.
        return (self._course_review is review and self._live_logical is not None
                and self._live_logical is self.assembler.current and not self._interviewer_source_gap
                and self._oral_boundary.generation == review.generation
                and not self._can_decide_course_head())

    def _evidence_changed(self, review, candidate):
        return candidate != review.candidate or any(
            key not in self._candidate_previews for key in review.stale_previews)

    @staticmethod
    def _review_prefix(owner, sources):
        segments = tuple(row for row in owner.segments if row.transcript_source_key in sources)
        end = max((row.end_ms for row in segments if not row.feedback_only), default=None)
        return replace(owner, segments=segments, last_speech_ms=end) if end is not None else None

    def _review_unsent_course_turn(self) -> bool:
        review = self._course_review
        if review is None or not self._course_review_active(review):
            return False
        # A withdrawn preview or shared mute can revoke an earlier split,
        # including while a later one was being classified.
        index = 0
        while index < len(review.earlier):
            step = review.earlier[index]
            owner = self._voice_questions.get(step.previous.question_id)
            records = self._latest_review_records(step.records)
            if owner is None or not owner.text or not records:
                index += 1
                continue
            if step.merged:
                # The live owner also covers this step's right-hand side.
                # Reconstruct the left with its latest authoritative revisions.
                owner = self._review_prefix(owner, self._question_transcript_sources(step.previous))
                if owner is None:
                    index += 1
                    continue
                if owner.segments == step.previous.segments:
                    owner = step.previous
            if records != step.records:
                step = replace(step, records=records, candidate=None)
                review = self._course_review = replace(review, earlier=(
                    *review.earlier[:index], step, *review.earlier[index + 1:]))
            head, tail = self._first_course_batch(list(records))
            candidate = self._candidate_between(owner, head)
            if self._evidence_changed(step, candidate) or owner is not step.previous:
                self._course_turn.replace(self._recheck_course_turn(review, owner, head, candidate, index))
                return True
            if tail:
                # A reply may also appear inside a formerly silent batch.
                right_owner = self._voice_question_for_source(self._segment(head[0]))
                keys = {row.source_key for row in head}
                if step.merged:
                    keys.update(self._question_transcript_sources(owner))
                left = self._review_prefix(right_owner, keys) if right_owner else None
                if left is not None:
                    rest = _CourseReview(left, tuple(tail), "", True, step.deadline, step.generation)
                    review = self._course_review = replace(review, earlier=(
                        *review.earlier[:index], replace(step, records=tuple(head)), rest,
                        *review.earlier[index + 1:]))
            index += 1
        previous = (review.previous if review.merged
                    else self._voice_questions.get(review.previous.question_id))
        if previous is None or not previous.text:
            self._course_review = None
            return False
        # Recovered speech may expose several boundaries at once. Decide only
        # the first interval, retaining the complete provisional question until
        # every remaining interval has been checked before physical dispatch.
        while True:
            head, tail = self._first_course_batch(list(review.records))
            candidate = self._candidate_between(previous, head)
            if previous is not review.previous or self._evidence_changed(review, candidate):
                self._course_turn.replace(self._recheck_course_turn(review, previous, head, candidate))
                return True
            if not tail:
                return False
            right = {item.source_key for item in tail}
            left = tuple(item for item in self._live_logical.segments if item.transcript_source_key not in right)
            previous = replace(self._live_logical, segments=left,
                               last_speech_ms=max(item.end_ms for item in left if not item.feedback_only))
            review = self._course_review = replace(
                review, previous=previous, records=tuple(tail), candidate="", merged=True,
                earlier=review.precedents(head), stale_previews=())

    async def _recheck_course_turn(self, review: _CourseReview, previous: LogicalQuestion,
                                   head: list[ConfirmedTranscript], candidate: str,
                                   prior_index: int | None = None) -> None:
        task = asyncio.current_task()
        step = review if prior_index is None else review.earlier[prior_index]
        records = step.records
        incoming = sorted(head, key=lambda item: (item.start_ns, item.end_ns))

        def current():
            if (not self._accepts_work() or self._course_turn.current is not task
                    or not self._course_review_active(review)):
                return False
            owner = self._voice_questions.get(previous.question_id)
            if not step.merged:
                return owner is previous
            # An earlier combined owner's left side can be revised while
            # its split is in flight. Its right-side records alone are insufficient.
            prefix = self._review_prefix(owner, self._question_transcript_sources(previous)) if owner else None
            return prefix is not None and prefix.segments == previous.segments

        def same_interval():
            return (self._interviewer_ready.is_set()
                    and (prior_index is None or self._latest_review_records(records) == records)
                    and self._first_course_batch(list(records))[0] == head
                    and self._candidate_between(previous, head) == candidate)

        try:
            merge = not await self._course_turn.new_question(
                self.answers.provider, session_id=self.scope.session_id, previous_question=previous.text,
                incoming_question=join_question_fragments(item.raw_text for item in incoming),
                candidate_text=candidate,
                current=lambda: current() and self._uses_candidate_context and same_interval())
        except REQUEST_CLEANUP_ERRORS:
            raise
        except Exception:
            merge = True
        if not current():
            return
        self._course_turn.cancel()
        if not same_interval():
            return  # A newer projection will be checked before transport.
        retired = set()
        if prior_index is not None:
            if merge == step.merged:
                self._settle_course_ties(previous, head, merge)
                updated = replace(step, previous=previous, candidate=candidate, stale_previews=())
                self._course_review = replace(review, earlier=(
                    *review.earlier[:prior_index], updated, *review.earlier[prior_index + 1:]))
                return
            # Rebind all later sources to the changed decision. The usual
            # acoustic review will re-evaluate each surviving reply in turn.
            suffix = (*review.earlier[prior_index:], review)
            records = self._latest_review_records(item for part in suffix for item in part.records)
            retired = {part.previous.question_id for part in suffix[1:]} - {previous.question_id}
            review = replace(step, earlier=review.earlier[:prior_index], records=records, deadline=review.deadline)
        review = self._course_review = replace(review, previous=previous, candidate=candidate, stale_previews=())
        if merge == review.merged:
            self._settle_course_ties(previous, head, merge)
            return
        active = self._live_logical
        ordered = sorted(records, key=lambda item: (item.start_ns, item.end_ns))
        try:
            if merge:
                logical = self.assembler._build_merged_question(
                    previous, tuple(self._segment(item) for item in ordered), relation="append")
            else:
                # The permanent assembler already saw the sources. Allocate the
                # new identity in a clean preview without rewinding its dedupe floor.
                preview = QuestionAssembler(self.assembler.scope,
                                            supplement_policy=self.supplement_policy)
                for item in ordered:
                    preview.ingest(self._segment(item), merge_active=False)
                logical = preview.preview_submission(merge_active=False)
            if logical is None or (invalidated := self._store_question(logical)) is None:
                return
        except (QuestionCapacityError, SessionCapacityError):
            self.emit({"kind": "error", "code": "ASR-QUESTION-CAPACITY"})
            return
        self._settle_course_ties(previous, records, merge)
        for key in (retired | {active.question_id}) - {previous.question_id}:
            self._voice_questions.pop(key, None)
        if not merge:
            # Return the superseded, unsent sources to their original teacher
            # row. Never resurrect an answer already revoked by a revision.
            owner = self._voice_questions[previous.question_id]
            previous = replace(previous, revision=owner.revision + 1, relation="correction")
            self._store_question(previous)
            self.memory.cancel_question(self.scope, previous.question_id, previous.revision)
            self.conversation.invalidate_question(previous.question_id, previous.revision)
            self._retire_topic_source(previous.question_id, previous.revision)
            self._emit_question_event("previous_question_corrected", previous, "",
                                      replaces_visible_answer=False, stage="voice_exact_transcript_source")
        self.assembler.adopt_submission(logical)
        self._publish_dispatch(
            logical, self._voice_trigger(records).received_ns, submit_at_ns=review.deadline,
            speech_end_ns=max(item.acoustic_end_ns for item in logical.segments if not item.feedback_only),
            interviewer_submission=True, invalidated_answer_id=invalidated,
            voice_boundary="voice_course_append" if merge else "voice_course_new")
        self._course_review = replace(review, previous=previous, merged=merge)

    def _assemble(self, records, *, merge: bool, before_first_body: bool = False,
                  course_stage: str = "") -> bool:
        trigger = self._voice_trigger(records)
        deadline = self._pending_deadlines.get(trigger.source_key)
        if deadline is None:
            deadline = self._voice_deadline(trigger)
        for item in records:
            self._pending_deadlines.pop(item.source_key, None)
        if not self._accepts_work():
            return False
        try:
            effective_merge = merge
            for record in sorted(records, key=lambda item: (item.start_ns, item.end_ns)):
                segment = self._segment(record)
                # A reconnect/audio-gap is a hard acoustic boundary.  The
                # shared supplement policy may otherwise turn an explicit
                # ``merge=False`` into ``True`` for a short inter-utterance
                # interval, folding the first post-recovery question into the
                # last pre-gap question.  Keep the first recovered source
                # independent, then clear the fence after this submission.
                requested_merge = False if self._interviewer_source_gap else effective_merge
                effective_merge = self.assembler.resolve_merge_active(segment, requested_merge)
                self.assembler.ingest(segment, received_at_ms=record.received_ns // 1_000_000,
                                      merge_active=effective_merge)
            logical = self.assembler.preview_submission(merge_active=effective_merge)
            if logical is None or not self._accepts_work():
                return False
            invalidated_answer_id = self._store_question(logical)
        except (QuestionCapacityError, SessionCapacityError):
            # Source text is already recorded. A refused logical question
            # must not become the current question or abort the audio lane.
            self.assembler.clear_pending()
            self.emit({"kind": "error", "code": "ASR-QUESTION-CAPACITY"})
            return False
        if invalidated_answer_id is None:
            self.assembler.clear_pending()
            return False
        self.assembler.adopt_submission(logical)
        if course_stage:
            voice_boundary = course_stage
        elif logical.relation == "correction":
            voice_boundary = "voice_exact_transcript_source"
        elif before_first_body:
            voice_boundary = "voice_before_first_body"
        elif logical.relation == "append":
            voice_boundary = "voice_onset_at_or_before_body"
        elif self._interviewer_source_gap:
            voice_boundary = "voice_after_audio_gap"
        elif self._last_body_ns is not None and all(
                record.start_ns > self._last_body_ns for record in records):
            voice_boundary = "voice_onset_after_body"
        else:
            voice_boundary = "voice_new_question"
        self._interviewer_source_gap = False
        # Eligibility uses the acoustic end of the whole revision. Its
        # receipt deadline still comes from the finals that triggered it.
        self._publish_dispatch(logical, trigger.received_ns, submit_at_ns=deadline,
                               speech_end_ns=max(item.acoustic_end_ns for item in logical.segments
                                                 if not item.feedback_only),
                               interviewer_submission=True, invalidated_answer_id=invalidated_answer_id,
                               voice_boundary=voice_boundary)
        return True

    def _segment(self, record):
        # Capture IDs and utterance IDs can contain colons. The capture length
        # keeps the disposable assembler key injective over the raw source tuple.
        source = (f"cloud-unscored:{len(record.capture_id)}:{record.capture_id}:"
                  f"{record.capture_generation}:{record.utterance_id}")
        return RawAsrSegment(
            self.assembler.scope, "interviewer", source,
            record.segment_revision, "loopback", "INTERVIEWER", record.raw_text,
            record.start_ns // 1_000_000, record.end_ns // 1_000_000,
            confidence=None, endpoint=AsrEndpoint.CLOUD_SENTENCE_CONFIRMED,
            capture_start_ns=record.start_ns, capture_end_ns=record.end_ns,
            transcript_source_key=record.source_key)

    def _voice_question_for_source(self, segment: RawAsrSegment) -> LogicalQuestion | None:
        return next((item for item in reversed(self._voice_questions.values())
                     if any(old.key == segment.key for old in item.segments)), None)

    def _withdraw_feedback_source(self, record: ConfirmedTranscript) -> None:
        """Apply a higher revision of this exact source before filtering feedback."""
        self._pending_deadlines.pop(record.source_key, None)
        self._pending_finals = [item for item in self._pending_finals
                                if item.source_key != record.source_key]
        if self._course_turn.current is not None:
            self._course_turn.cancel()
            self._restart_course_turn()
        segment = replace(self._segment(record), feedback_only=True)
        current = self.assembler.current
        logical = self._voice_question_for_source(segment)
        if logical is None or logical.edited_text is not None:
            return
        updated = self.assembler._build_merged_question(logical, (segment,), relation="correction")
        if updated.text == logical.text:
            return
        visible = logical is self._live_logical
        request = self._live_request if visible else None
        if (invalidated_answer_id := self._store_question(updated)) is None:
            return
        stamp = self._last_body_ns if visible else None
        for index, (previous, boundary) in enumerate(self._finished_boundaries):
            if previous.question_id == updated.question_id:
                self._finished_boundaries[index] = (updated, boundary)
                break
        else:
            if stamp is not None:
                self._finished_boundaries.append((updated, stamp))
        if current is logical:
            self.assembler.current = updated
        if visible and updated.text and not self.image_busy:
            self._publish_dispatch(
                updated, record.received_ns, submit_at_ns=self._voice_deadline(record),
                speech_end_ns=max(item.acoustic_end_ns for item in updated.segments if not item.feedback_only),
                interviewer_submission=True,
                invalidated_answer_id=invalidated_answer_id, voice_boundary="voice_exact_transcript_source")
            self._restart_course_turn()
            return

        self.memory.cancel_question(self.scope, updated.question_id, updated.revision)
        self.conversation.invalidate_question(updated.question_id, updated.revision)
        self._retire_topic_source(updated.question_id, updated.revision)
        if visible:
            # Revoke the old answer without dropping unrelated queued finals or
            # raising the manual/cancel voice cutoff.
            self._course_turn.cancel()
            self._retire_live_answer()
        self._emit_question_event(
            "previous_question_corrected", updated,
            invalidated_answer_id or (str(request.answer_id) if request else ""),
            replaces_visible_answer=visible, stage="voice_exact_transcript_source")
        if visible:
            self.emit({"kind": "answer_result", "status": AnswerStatus.CANCELLED.value,
                       "code": "", "snapshot": self.snapshot()})
            self._dispatch_next_voice()

    def _revise_previous_question(self, record: ConfirmedTranscript, *, same_source: bool) -> bool:
        """A late old supplement must never become part of a newer question.

        Exact sources retain ownership beyond the four remembered acoustic
        boundaries. Correcting an old question invalidates its obsolete answer
        without replacing or submitting the current question.
        """
        current = self.assembler.current
        if current is None:
            return False
        segment = self._segment(record)
        logical = self._voice_question_for_source(segment) if same_source else None
        voice_boundary = "voice_exact_transcript_source" if logical is not None else "voice_retained_body_boundary"
        if logical is not None and logical.edited_text is not None:
            return True
        if logical is None and not self._oral_course:
            logical = next((previous for previous, last_ns in self._finished_boundaries
                            if previous.segments and previous.text
                            and min(old.acoustic_start_ns for old in previous.segments)
                            <= record.start_ns <= last_ns), None)
        if logical is None:
            if self.image_busy or record.start_ns <= self._image_voice_through_ns:
                return False  # Only a proven older correction affects history during image work.
            # Beyond the retained acoustic window, show raw rather than guess
            # that an ancient delayed final is a supplement to the current one.
            earliest = min((old.acoustic_start_ns for old in current.segments),
                           default=current.last_speech_ms * 1_000_000)
            if record.start_ns < earliest:
                self.emit({"kind": "error", "code": "ASR-LATE-QUESTION-NOT-RETAINED"})
                return True
            return False
        active = self._live_logical
        # The voice assembler remains on the previous question during an
        # image. Compare the actual answer owner before touching its revision.
        if (active is not None and logical.question_id == active.question_id
                and (self._streaming or not self.image_busy)):
            return False
        previous_revision = max((old.segment_revision for old in logical.segments
                                 if old.key == segment.key), default=-1)
        if previous_revision >= record.segment_revision:
            return True
        try:
            updated = self.assembler._build_merged_question(logical, (segment,), relation="late_supplement")
            visible_answer_id = self.snapshot().get("answer_id")
            invalidated_answer_id = self._store_question(updated)
        except (QuestionCapacityError, SessionCapacityError):
            self.emit({"kind": "error", "code": "ASR-QUESTION-CAPACITY"})
            return True
        if invalidated_answer_id is None:
            return True  # The stored question already advanced past this retained boundary.
        self.memory.cancel_question(self.scope, updated.question_id, updated.revision)
        self.conversation.invalidate_question(updated.question_id, updated.revision)
        for index, (previous, last_ns) in enumerate(self._finished_boundaries):
            if previous.question_id == updated.question_id:
                self._finished_boundaries[index] = (updated, last_ns)
                break
        if current is logical:
            self.assembler.current = updated
        if active is not None and logical.question_id == active.question_id:
            # An image may be queued behind an open utterance. Retiring the
            # old visible answer must also clear its live-body fallback.
            self._live_request = None
            self._live_sections = {section: "" for section in AnswerSection}
        self._retire_topic_source(updated.question_id, updated.revision)
        self._emit_question_event(
            "previous_question_corrected", updated, invalidated_answer_id,
            replaces_visible_answer=bool(invalidated_answer_id and invalidated_answer_id == visible_answer_id),
            stage=voice_boundary,
        )
        return True

    def manual(self, question: str = "", hint: str = "", *, topic_id: str | None = None,
               on_refusal: Callable[[str], None] | None = None) -> bool:
        if not self._accepts_work():
            return False
        if self.provider is None:
            if on_refusal is not None:
                on_refusal("MANUAL-ANSWER-DISABLED")
            return False
        # Omitted topic means retain the worker's selection; an explicit empty
        # value clears it. Desktop and phone do not own a second topic state.
        try:
            topic = self._preview_topic(topic_id) if topic_id is not None else None
        except ValueError:
            return False
        text = question.strip()
        selected = topic.after.manual_topic_id if topic is not None else self._topics.state.manual_topic_id
        implicit_question = not text
        now = self.clock()
        now_ms = now // 1_000_000
        if not text and hint.strip():
            target = self._hint_target(now_ms)
            logical = self.assembler.preview_manual_revision(target) if target is not None else None
        else:
            text = text or (self.assembler.current.text if self.assembler.current else "")
            logical = self.assembler.preview_manual(text, now_ms, revise=True)
        # A cancelled or failed ordinary question can leave an older chapter
        # answer as the hint target. Check the actual target before mutating it.
        if logical is None or (implicit_question and self._oral_boundary is not None and not selected
                               and logical.question_id in self._oral_boundary.questions):
            if on_refusal is not None:
                on_refusal("MANUAL-QUESTION-REQUIRED")
            return False
        if not self._accepts_work():
            return False
        if (not implicit_question and not selected and self._oral_boundary is not None
                and logical.question_id in self._oral_boundary.questions and logical.segments):
            # Explicitly reusing the text can revise the answer, but it cannot
            # transfer chapter-four audio into an ordinary voice continuation.
            # The original transcript, source marker and display row stay intact.
            logical = replace(logical, segments=(), edited_text=text, last_speech_ms=now_ms)
        # A rejected question cannot supersede the live answer or queued inputs.
        invalidated_answer_id = self._store_question(logical, manual=True)
        if invalidated_answer_id is None:
            return False
        self._course_turn.cancel()
        if topic is not None:
            self._commit_topic(topic)
        self.assembler.adopt_manual(logical)
        self._pending_finals.clear()
        self._pending_deadlines.clear()
        self._ignore_voice_through_ns = now
        self._image_batches.clear()
        self._image_active = False
        self._finish_image_voice()
        self._publish_dispatch(logical, now, speech_end_ns=now, hint=hint, manual=True,
                               invalidated_answer_id=invalidated_answer_id)
        return True

    def _hint_target(self, now_ms: int) -> LogicalQuestion | None:
        live = self._live_logical
        if self._streaming and live is not None and live.relation != "screenshot":
            return live
        # The assembler can still hold the last cancelled voice question.
        # Only complete same-scene memory can select a fallback identity.
        stored = next((question for question in reversed(self.memory.complete_answers(self.scope))
                       if not question.is_screenshot), None)
        if stored is None:
            return None
        originals = (live, self.assembler.current, *(question for question, _ in self._finished_boundaries))
        for question in originals:
            if (question is not None and question.question_id == stored.question_id
                    and question.revision == stored.revision):
                return question
        # History can outlive the acoustic references. Keep the stored text
        # and identity without guessing its raw segments.
        return LogicalQuestion(self.assembler.scope, stored.question_id, stored.revision, (),
                               now_ms, "manual_revision", stored.raw_text)

    def queue_images(self, images: tuple[ImageAttachment, ...]) -> bool:
        if (not self._accepts_work() or self.provider is None
                or not images or len(images) > self.capacity.image_count):
            return False
        if (len(self._image_batches) >= 4
                or sum(len(item.png_bytes) for batch in self._image_batches for item in batch.images)
                + sum(len(item.png_bytes) for item in images) > self.capacity.image_bytes):
            return False
        # The success receipt owns this batch even if its answer must wait.
        preferences = self._read_answer_preferences() if self._read_answer_preferences else None
        batch = _ImageBatch(images, preferences, self._uses_candidate_context,
                            self._topics.state.manual_topic_id if self._oral_boundary else "")
        if not self.image_busy and not self._image_waiting():
            return self._dispatch_image_batch(batch)
        # Finals already waiting on a text answer's body boundary arrived
        # before this batch. Only later finals belong to the image period.
        self._image_batches.append(batch)
        self._interviewer_changed.set()
        return True

    def _image_waiting(self) -> bool:
        # A partial from a replay can be abandoned by the remote recognizer.
        # It cannot hold up an explicitly requested image indefinitely.
        live_preview = self._interviewer_ready.is_set() and any(
            start > self._interviewer_resumed_ns for start in self._interviewer_open.values())
        return bool(live_preview or self._streaming or self._prepare is not None
                    or self._course_turn.current is not None)

    def _try_images(self) -> None:
        if not self._accepts_work() or self._image_active:
            return
        if not self._image_batches:
            self._finish_image_voice()
            return
        if self._image_waiting():
            return
        try:
            if self._dispatch_image_batch(self._image_batches[0]):
                self._image_batches.pop(0)
        except SessionCapacityError:
            # These batches were already acknowledged. Close the picture period
            # and report their failure without interrupting the original answer.
            self._image_batches.clear()
            self._image_voice_through_ns = self.clock()
            self._finish_image_voice()
            self.phase = "screenshot_capacity"
            self.emit({"kind": "error", "code": "SCREEN-QUESTION-CAPACITY"})

    def _dispatch_image_batch(self, batch: _ImageBatch) -> bool:
        if not self._accepts_work():
            return False
        now = self.clock()
        logical = LogicalQuestion(self.assembler.scope, str(uuid4()), 0, (),
                                  now // 1_000_000, "screenshot", "屏幕截图题")
        invalidated_answer_id = self._store_question(logical, answer_preferences=batch.answer_preferences)
        if invalidated_answer_id is None:
            return False
        self._image_active = True
        self._publish_dispatch(logical, now, speech_end_ns=now, images=batch.images,
                               candidate_context_allowed=batch.candidate_context_allowed, image_topic=batch.image_topic,
                               invalidated_answer_id=invalidated_answer_id)
        return True

    def _remember_image_voice(self, record: ConfirmedTranscript) -> None:
        # Retain references to the latest originals for the local notice. The
        # speech dispatch path never consumes or replays these references.
        previous = self._image_voice.get(record.source_key)
        if previous is not None and previous.segment_revision >= record.segment_revision:
            return
        if previous is None and len(self._image_voice) >= self._IMAGE_VOICE_LIMIT:
            del self._image_voice[next(iter(self._image_voice))]
            self._image_voice_omitted = True
        self._image_voice[record.source_key] = record

    def _finish_image_voice(self, *, publish: bool = True) -> None:
        if not self._image_voice:
            return
        texts = tuple(record.raw_text for record in self._image_voice.values())
        truncated = self._image_voice_omitted or any(len(text) > self._IMAGE_VOICE_EXCERPT for text in texts)
        self._image_voice.clear()
        self._image_voice_omitted = False
        if publish:
            self.emit({"kind": "screenshot_voice", "session_id": self.scope.session_id,
                       "texts": tuple(text[:self._IMAGE_VOICE_EXCERPT] for text in texts),
                       "truncated": truncated})

    def _store_question(self, logical: LogicalQuestion, *, manual: bool = False,
                        answer_preferences: AnswerExpressionPreferences | None = None) -> str | None:
        previous = next((item for item in self.memory.complete_answers(self.scope)
                         if item.question_id == logical.question_id), None) if logical.revision else None
        if answer_preferences is None and not logical.revision and self._read_answer_preferences:
            answer_preferences = self._read_answer_preferences()
        if not self.memory.put_question(
                self.scope, logical.question_id, logical.revision, logical.text,
                manual=manual, is_screenshot=logical.relation == "screenshot",
                answer_preferences=answer_preferences):
            return None
        if logical.segments:
            self._voice_questions[logical.question_id] = logical
        else:
            self._voice_questions.pop(logical.question_id, None)
        return previous.answer_id if previous else ""

    def _emit_question_event(self, kind: str, logical: LogicalQuestion, invalidated_answer_id: str,
                             **fields: object) -> None:
        event = {"kind": kind, "session_id": self.scope.session_id, "question_id": logical.question_id,
                 "revision": logical.revision, "text": logical.text,
                 "invalidated_answer_id": invalidated_answer_id, **fields}
        sources = tuple(item.transcript_source_key for item in logical.segments
                        if item.transcript_source_key is not None)
        if sources:
            turn = self._teacher_turns.setdefault(logical.question_id, -len(self._teacher_turns) - 1)
            self._source_turns.update(dict.fromkeys(sources, turn))
            event.update(interviewer_turn=turn, interviewer_sources=sources)
        if invalidated_answer_id:
            # A complete answer was revoked in memory. Publish any history
            # backfill now, since preparation might never yield an answer result.
            event.update(project_id=self.scope.project_id, pack_epoch=self.scope.pack_epoch,
                         recent_answers=self.snapshot()["recent_answers"])
        self.emit(event)

    def _publish_dispatch(self, logical: LogicalQuestion, received_ns: int, *, speech_end_ns: int,
                          invalidated_answer_id: str, images=(), hint="", interviewer_submission=False,
                          manual=False, candidate_context_allowed=True, voice_boundary=None, submit_at_ns=None,
                          image_topic=None) -> None:
        self._course_review = self._corrected_course_review(logical, submit_at_ns)
        self._cancel_queued_question()
        self.answers.cancel()
        cancel_open_request_task(self._prepare)
        self._automatic_wait = None
        self._pending_speech_epoch = None
        self._refresh_replayed_context = False
        self._preparing_voice = interviewer_submission
        # Invalidate old answer writes before waiting for retrieval/500ms join.
        self.conversation.invalidate_question(logical.question_id, logical.revision)
        self._retire_topic_source(logical.question_id, logical.revision)
        same_question = self._live_logical is not None and self._live_logical.question_id == logical.question_id
        # Retain the old rendering only. It is never the current answer,
        # a source of facts or a completed conversation turn.
        if same_question and interviewer_submission and logical.relation == "append":
            prior = "\n\n".join(text for section, text in self._live_sections.items()
                                if section is not AnswerSection.FOLLOW_UP and has_readable_text(text))
            self._previous_answer_text = prior or self._previous_answer_text
        else:
            self._previous_answer_text = ""
        if not same_question:
            self._last_body_ns = None
        # A supplement to the same question still uses its last published
        # body as the cutoff while the replacement request is being prepared.
        self._live_logical = logical
        self._answer_has_body = False
        self._first_body_ns = None
        self._live_request = None
        self._streaming = True
        self._live_sections = {section: "" for section in AnswerSection}
        self.phase = "preparing_answer"
        route = {"stage": voice_boundary} if voice_boundary is not None else {}
        self._emit_question_event("question", logical, invalidated_answer_id, manual=manual, **route)
        topic = self._topics.state
        if self._oral_boundary is not None:
            topic = self._oral_boundary.admit_question(logical, topic,
                                                        self._question_transcript_sources(logical), manual,
                                                        image_topic, self.memory)
        # Capture on the synchronized admission path, before the task can
        # await spoken context, previous cleanup or evidence.
        admitted = self.memory.question(self.scope, logical.question_id)
        self._prepare = asyncio.create_task(self._prepare_request(
            logical, received_ns, speech_end_ns, images, hint, topic,
            interviewer_submission=interviewer_submission, submit_at_ns=submit_at_ns,
            answer_preferences=admitted.answer_preferences,
            include_candidate=candidate_context_allowed and self._uses_candidate_context))
        self._prepare.add_done_callback(self._prepared_done)

    def _prepared_done(self, task) -> None:
        if self._prepare is task:
            self._prepare = None
            if self._accepts_work() and not self._streaming:
                self._try_images()

    async def _wait_for_candidate(self, speech_end_ns: int, deadline_ns: int) -> None:
        # Compare both capture clocks at their original resolution.
        while (self._accepts_work() and self._uses_candidate_context
               and any(start <= speech_end_ns for start in self._candidate_open.values())):
            remaining = (deadline_ns - self.clock()) / 1_000_000_000
            if remaining <= 0:
                return
            self._candidate_changed.clear()
            try:
                await asyncio.wait_for(self._candidate_changed.wait(), remaining)
            except TimeoutError:
                return

    async def _wait_until_final_deadline(self, deadline_ns: int) -> None:
        remaining = deadline_ns - self.clock()
        # Windows asyncio can release timer handles one coarse tick early.
        # Measure elapsed sleep against the monotonic timer, even when the
        # input timestamps come from a replay clock that has stopped moving.
        due = monotonic_ns() + remaining
        while remaining > 0:
            await asyncio.sleep(max(0.001, remaining / 1_000_000_000))
            remaining = due - monotonic_ns()

    def _unsettled_replay(self, wait: _VoiceWait) -> bool:
        if (wait.resumed_ns < 0 or not self._interviewer_open or self.image_busy
                or not self._can_merge_voice or not self._live_logical or not self._live_logical.segments):
            return False
        if wait.partial_deadline is not None and asyncio.get_running_loop().time() >= wait.partial_deadline:
            return False
        first = min(segment.acoustic_start_ns for segment in self._live_logical.segments)
        return any(first <= start <= wait.resumed_ns for start in self._interviewer_open.values())

    async def _wait_for_voice_dispatch(self, received_ns: int, submit_at_ns: int | None,
                                       wait: _VoiceWait | None = None, *,
                                       current: Callable[[], bool] | None = None) -> _VoiceWait | None:
        """Restart the original final delay once per recovery, including after slow builds."""
        if submit_at_ns is None:
            return None  # Manual and screenshot requests never need an ASR connection.
        while self._accepts_work() and (current() if current else self._prepare is asyncio.current_task()):
            decision = self._course_turn.current
            if decision is not None and decision is not asyncio.current_task() and not decision.done():
                # A student may finish speaking during a long auto-submit
                # delay. Do not send the old question while deciding its owner.
                await asyncio.wait((decision,))
                continue
            if not self._interviewer_ready.is_set():
                await self._interviewer_ready.wait()
                continue  # The lane may already be reconnecting again.
            if wait is None or wait.recovery_id != self._interviewer_recovery_id:
                wait = _VoiceWait(self._interviewer_resumed_ns, self._interviewer_recovery_id)
                await self._wait_until_final_deadline(submit_at_ns + max(0, wait.resumed_ns - received_ns))
                continue
            # A drained socket is not evidence that recognition has finished.
            # Only wait on a known open utterance for this recovered question.
            # Do not delay healthy speech, later questions or an image batch.
            if not self._unsettled_replay(wait):
                if decision is None and self._review_unsent_course_turn():
                    continue
                return wait
            # Share one bounded wait across the delay, cleanup and build gates.
            # Empty results and a new disconnection release this immediately.
            loop = asyncio.get_running_loop()
            if wait.partial_deadline is None:
                wait.partial_deadline = loop.time() + self._REPLAY_FINAL_WAIT_SECONDS
            if loop.time() >= wait.partial_deadline:
                return wait
            self._interviewer_changed.clear()
            try:
                async with asyncio.timeout_at(wait.partial_deadline):
                    await self._interviewer_changed.wait()
            except TimeoutError:
                pass
        raise asyncio.CancelledError("voice_submission_retired")

    def _spoken_snapshot(self, logical, *, candidate_allowed, extra, deadline, onset_deadline):
        excluded = self._question_transcript_sources(logical)
        if self._oral_boundary is not None and not extra:
            excluded = course.SpeechExclusions(excluded, self._oral_boundary.sources)
        spoken = self.memory.spoken_prompt_context(
            self.scope, include_candidate=candidate_allowed,
            candidate_receipt_deadline_ns=None if self._oral_course else deadline,
            candidate_onset_deadline_ns=None if self._oral_course else onset_deadline,
            include_summary=self._summarize_earlier_speech,
            interviewer_limit=RECENT_INTERVIEWER_SOURCE_LIMIT,
            interviewer_onset_deadline_ns=onset_deadline,
            excluded_interviewer_sources=excluded,
        )
        previews = self._previews(extra) if candidate_allowed else ()
        # Keep an interviewer-only projection for a later mute, including
        # sources covered by a then-usable mixed summary.
        interviewer = spoken.interviewer_recent
        if interviewer is None and previews:
            interviewer = tuple(item for item in spoken.recent if item.speaker is TranscriptSpeaker.INTERVIEWER)
        projection = spoken_context_items(self.scope, logical, interviewer) if interviewer is not None else None
        return ((*spoken.recent, *previews), spoken.summary, spoken.interviewer_only_summary, projection)

    def _refresh_course_context(self, request, logical, onset_deadline):
        """Refresh unsent speech. Retire notes selected against a stale teacher reference."""
        allowed = request.candidate_context_allowed and self._uses_candidate_context
        recent, summary, interviewer_only, projection = self._spoken_snapshot(
            logical, candidate_allowed=allowed, extra=bool(request.manual_topic_id),
            deadline=None, onset_deadline=onset_deadline)
        speech = spoken_context_items(self.scope, logical, recent)
        if (request.broad_pack_evidence and not request.manual_topic_id and course.reference_lookup(request.question)
                and course.latest_teacher(request.recent_spoken_context) != course.latest_teacher(speech)):
            request = replace(request, broad_pack_evidence=(),
                              evidence=replace(request.evidence, evidence_sufficient=False))
        return replace(request, candidate_context_allowed=allowed, spoken_context_summary=summary,
                       spoken_summary_interviewer_only=interviewer_only,
                       interviewer_spoken_context=projection, recent_spoken_context=speech,
                       screenshot_context=speech if request.image_attachments else ())

    async def _prepare_request(self, logical, received_ns, speech_end_ns, images, hint, topic,
                               *, interviewer_submission: bool, submit_at_ns: int | None,
                               answer_preferences: AnswerExpressionPreferences | None,
                               include_candidate: bool) -> None:
        task = asyncio.current_task()
        try:
            if not self._accepts_work() or self._prepare is not task:
                return
            deadline = received_ns + MAX_JOIN_WAIT_NS
            if submit_at_ns is not None:
                # The microphone join budget runs within the user's delay.
                deadline = min(deadline, submit_at_ns)
            if include_candidate and (interviewer_submission or images) and not self._oral_course:
                await self._wait_for_candidate(speech_end_ns, deadline)
            voice_wait = await self._wait_for_voice_dispatch(received_ns, submit_at_ns)
            async with self._request_build_lock:
                # Optional research can still be closing after an earlier
                # preparation was replaced. The next request cannot pass it.
                if not self._accepts_work() or self._prepare is not task:
                    return
                # Preparation can send research through the same pool as the
                # cancelled foreground answer. Join its original owner first.
                await self.answers.wait()
                if not self._accepts_work() or self._prepare is not task:
                    return
                voice_wait = await self._wait_for_voice_dispatch(received_ns, submit_at_ns, voice_wait)
                onset_deadline = speech_end_ns if interviewer_submission else None
                candidate_allowed = include_candidate
                interviewer_only_summary = False
                interviewer_speech = None
                frozen_epoch = self._spoken_epoch

                async def freeze_spoken_context() -> tuple[tuple[ConfirmedTranscript, ...], str]:
                    nonlocal candidate_allowed, interviewer_only_summary, interviewer_speech, frozen_epoch
                    if (not self._accepts_work() or self._prepare is not task
                            or self._live_logical is not logical):
                        return (), ""
                    candidate_allowed = include_candidate and self._uses_candidate_context
                    frozen_epoch = self._spoken_epoch
                    recent, summary, interviewer_only_summary, interviewer_speech = self._spoken_snapshot(
                        logical, candidate_allowed=candidate_allowed, extra=bool(topic.manual_topic_id),
                        deadline=deadline, onset_deadline=onset_deadline)
                    return recent, summary

                # Retrieval may consult a prior teacher reference. It is a local
                # aid only. Freeze the actual spoken prompt later, including any
                # candidate preview or teacher correction arriving during search.
                prior = ()
                if (self._oral_course and interviewer_submission and not images
                        and not topic.manual_topic_id and course.reference_lookup(logical.text)):
                    prior = self._spoken_snapshot(
                        logical, candidate_allowed=False, extra=False, deadline=deadline,
                        onset_deadline=onset_deadline)[0]
                request = await self.requests.build(
                    self.scope, logical, hint="" if images else hint, transcripts=prior,
                    topic_id=(topic.manual_topic_id if self._oral_course else ""), images=images,
                    answer_preferences=answer_preferences,
                    freeze_spoken_context=freeze_spoken_context)
                request = replace(request, candidate_context_allowed=candidate_allowed,
                                  spoken_summary_interviewer_only=interviewer_only_summary,
                                  interviewer_spoken_context=interviewer_speech)
            voice_wait = await self._wait_for_voice_dispatch(received_ns, submit_at_ns, voice_wait)
            if self._accepts_work() and self._prepare is task and self._live_logical is logical:
                if self._oral_course and frozen_epoch != self._spoken_epoch:
                    request = self._refresh_course_context(request, logical, onset_deadline)
                if self._oral_course:
                    self._pending_speech_epoch = self._speech_version()
                request = self._topic_request(request, topic.sequence)
                self._request_topic_sequence = topic.sequence
                self._downgraded_topic = None
                self._live_request = request
                self.phase = "answering_image" if images else "answering"
                self._answer_timing = (speech_end_ns if interviewer_submission else None,
                                       received_ns, None)
                self._first_body_ns = None
                if interviewer_submission and voice_wait is not None:
                    self._automatic_wait = received_ns, submit_at_ns, voice_wait
                if not self.answers.submit(request):
                    raise ValueError("ANSWER-REQUEST-NOT-ACCEPTED")
                if interviewer_submission:
                    # The pending candidate final may arrive during request
                    # preparation. End the display turn only at submission.
                    self._transcript_turn += 1
                    self.emit({"kind": "question_submitted", "revision": logical.revision})
        except asyncio.CancelledError:
            if (self._prepare is task and self._accepts_work() and self._live_logical is logical):
                # A dependency can cancel itself without a user cancellation.
                # Do not leave this question looking active with no task.
                self._retire_live_answer()
                self.emit({"kind": "answer_result", "status": AnswerStatus.CANCELLED.value,
                           "code": "", "snapshot": self.snapshot(), "replaces_visible_answer": True})
            raise
        except REQUEST_CLEANUP_ERRORS as error:
            self._retire_after_cleanup_failure(error)
        except Exception as error:
            if (self._prepare is task and self._accepts_work()
                    and self._live_logical is logical):
                self._streaming = False
                self.phase = "failed"
                self.memory.fail_preparation(self.scope, logical.question_id, logical.revision)
                if self._image_active:
                    self._live_request = None
                    self._image_active = False
                    self._image_voice_through_ns = self.clock()
                self.emit({"kind": "error", "code": "ANSWER-PREPARE", "type": type(error).__name__,
                           "question_id": logical.question_id, "revision": logical.revision,
                           "status": AnswerStatus.FAILED.value})
        finally:
            if self._prepare is task:
                self._preparing_voice = False
                self._prepare = None
                if self._accepts_work() and not self._streaming:
                    # Preparation failed before any body was published.
                    # Waiting finals belong to a fresh question.
                    self._dispatch_next_voice()
                    self._try_images()

    def _speech_version(self) -> tuple[int, bool]:
        # The shared mute intent can change before its queued command runs.
        # Revisit the split as well as stripping the outgoing speech.
        return self._spoken_epoch, self._uses_candidate_context

    def _dispatch_blocked(self, request) -> bool:
        """Close the final transport race before the first real HTTP write."""
        if request is not self._live_request:
            return False
        # A final, an empty utterance or a mic restart can retire a preview
        # while the provider waits for its connection, including on images.
        if self._pending_speech_epoch is not None and self._pending_speech_epoch != self._speech_version():
            return True
        return (self._automatic_wait is not None and (
            not self._interviewer_ready.is_set()
            or self._automatic_wait[2].recovery_id != self._interviewer_recovery_id
            or self._course_turn.current is not None or self._unsettled_replay(self._automatic_wait[2])))

    async def _resume_dispatch(self, request) -> None:
        if not self._dispatch_blocked(request):
            return
        if self._automatic_wait is not None:
            received, due, wait = self._automatic_wait
            wait = await self._wait_for_voice_dispatch(
                received, due, wait, current=lambda: request is self._live_request)
            if not self._accepts_work() or request is not self._live_request:
                return
            self._automatic_wait = received, due, wait
        if self._accepts_work() and request is self._live_request:
            if self._pending_speech_epoch is not None:
                self._pending_speech_epoch = self._speech_version()
            self._refresh_replayed_context = self._oral_course

    def _answer_dispatched(self, request) -> None:
        if self._accepts_work() and self._live_request is request and self._answer_timing is not None:
            self._course_review = None
            self._automatic_wait = None
            self._pending_speech_epoch = None
            self._answer_timing = (*self._answer_timing[:2], self.clock())

    def _answer_standby(self, request, timed_out: bool) -> None:
        # This is still the original question. Keep the first dispatch clock
        # and the previous readable text intact until the replacement speaks.
        if self._accepts_work() and self._live_request is request and self._first_body_ns is None:
            model = self.provider.standby_model or "待命模型"
            if self.provider.standby_locked(request.session_id):
                stage, detail = "ANSWER-STANDBY-LOCKED", f"本场余下普通题用 {model}"
            elif timed_out:
                stage, detail = "ANSWER-STANDBY-TIMEOUT", f"首选首字超时，本题由 {model} 接替"
            else:
                stage, detail = "ANSWER-STANDBY-UNAVAILABLE", f"首选服务不可用，本题由 {model} 接替"
            self.emit({"kind": "phase", "phase": "answering", "session_id": self.scope.session_id,
                       "stage": stage, "detail": detail})

    def _delta(self, delta) -> None:
        request = self._live_request
        if not self._accepts_work() or request is None or delta.answer_id != request.answer_id:
            return
        self._automatic_wait = None
        self._pending_speech_epoch = None
        self._course_review = None
        self._live_sections[delta.section] += delta.text
        self.emit({"kind": "answer_delta", "answer_id": str(delta.answer_id),
                   "section": delta.section.value, "text": delta.text})
        if delta.section is AnswerSection.FOLLOW_UP or not has_readable_text(delta.text):
            return
        self._last_body_ns = self.clock()  # Publication, never DOM/Qt rendering.
        self._answer_has_body = True
        self._previous_answer_text = ""
        if self._first_body_ns is None:
            self._first_body_ns = self._last_body_ns
        if self._oral_course or not self._can_merge_voice:
            return
        boundary = self._last_body_ns
        ready = tuple(record for record in self._pending_finals
                      if record.start_ns <= boundary)
        self._pending_finals = [record for record in self._pending_finals if record not in ready]
        if ready:
            self._assemble(ready, merge=True)

    def _retry(self, request) -> None:
        if not self._accepts_work():
            return
        if self._pending_finals and self._course_turn.current is None:
            # These finals started after the last published body. With that
            # stream failed, they can now replace the old request before retry.
            self._dispatch_next_voice()
            if self._live_request is not request:
                return
        self._live_request = request
        self._live_sections = {section: "" for section in AnswerSection}
        if self._answer_timing is not None:
            self._answer_timing = (*self._answer_timing[:2], None)
        self._first_body_ns = None
        self.emit({"kind": "answer_retry", "answer_id": str(request.answer_id)})

    def _result(self, result) -> None:
        request = self._live_request
        if not self._accepts_work() or request is None or result.answer_id != request.answer_id:
            return
        self._streaming = False
        self._automatic_wait = None
        self._pending_speech_epoch = None
        self._course_review = None
        if (self._can_merge_voice and not self._image_active
                and self._live_logical is not None and self._last_body_ns is not None):
            retained = [(logical, stamp) for logical, stamp in self._finished_boundaries
                        if logical.question_id != self._live_logical.question_id]
            self._finished_boundaries.clear()
            self._finished_boundaries.extend((*retained, (self._live_logical, self._last_body_ns)))
        self.phase = {
            AnswerStatus.COMPLETE: "listening",
            AnswerStatus.TRUNCATED: "answer_truncated",
            AnswerStatus.FAILED: "answer_failed",
        }.get(result.status, "listening")
        if result.status is AnswerStatus.COMPLETE:
            self._remember_topic(request, result.local_references)
            if self._summary_retry_at_ns is None and not request.image_attachments:
                self._summary_retry_at_ns = 0
                self._schedule_summary()
        timing = self._answer_timing
        self._downgraded_topic = None
        self._answer_timing = None
        first_body, self._first_body_ns = self._first_body_ns, None
        latency = {}
        if timing is not None:
            speech_end, final_at, dispatched = timing
            finished_at = self.clock()
            if speech_end is not None:
                # The capture clock maps provider sample offsets onto the
                # local clock. An inverted boundary is unavailable evidence.
                if speech_end <= final_at:
                    latency["capture_end_to_final_ms"] = (final_at - speech_end) // 1_000_000
                if dispatched is not None and final_at <= dispatched:
                    latency["final_to_dispatch_ms"] = (dispatched - final_at) // 1_000_000
            if dispatched is not None and dispatched <= finished_at:
                latency["dispatch_to_result_ms"] = (finished_at - dispatched) // 1_000_000
            if first_body is not None:
                if dispatched is not None and dispatched <= first_body:
                    latency["dispatch_to_first_body_ms"] = (first_body - dispatched) // 1_000_000
                latency["first_body_to_result_ms"] = max(0, finished_at - first_body) // 1_000_000
        event = {"kind": "answer_result", "status": result.status.value,
                 "code": result.failure_code, "latency_ms": latency, "snapshot": self.snapshot()}
        if request.image_attachments:
            # The reading snapshot owns the answer, never the original PNGs.
            self._live_request = None
        if result.response_byte_limit is not None:
            event["response_byte_limit"] = asdict(result.response_byte_limit)
        self.emit(event)
        if self._image_active:
            self._image_active = False
            self._image_voice_through_ns = self.clock()
        if self._pending_finals and self._course_turn.current is None:
            boundary = (self._last_body_ns if not self._oral_course and self._can_merge_voice
                        and self._last_body_ns is not None else -1)
            before = [record for record in self._pending_finals
                      if record.start_ns <= boundary]
            self._pending_finals = [record for record in self._pending_finals if record.start_ns > boundary]
            if before and self._assemble(before, merge=True):
                return
            self._dispatch_next_voice()
        self._try_images()

    def snapshot(self) -> dict:
        # The logical revision owns the current place even when there is no physical answer ID.
        logical = self._live_logical
        stored = self.memory.reading_answers(
            self.scope, logical.question_id if logical else "", logical.revision if logical else None,
            limit=self._RECENT_ANSWERS_LIMIT,
        )
        if stored is None:
            return {"session_id": "", "phase": "stopped", "raw_text": ""}
        current, complete_answers = stored
        if current is None and not self._streaming and complete_answers:
            current = complete_answers[-1]
        complete = bool(current and current.status is AnswerStatus.COMPLETE)
        raw_text = (current.answer_text if complete
                    else "\n\n".join(value for value in self._live_sections.values() if value))

        def material(item):
            return {"fixed_card_status": item.fixed_card_status, "fixed_card_id": item.fixed_card_id,
                    "local_references": item.local_references, "manual": item.manual,
                    "answer_basis": item.answer_basis.value} if item else {}

        preview = {}
        if (self._previous_answer_text and not complete and current is not None and logical is not None
                and current.question_id == logical.question_id and current.revision == logical.revision):
            preview = {"previous_answer_text": self._previous_answer_text, "answer_updating": self._streaming}
        return {"session_id": self.scope.session_id, "phase": self.phase, **preview,
                "project_id": self.scope.project_id, "pack_epoch": self.scope.pack_epoch,
                "question": current.display_text if current else "",
                "question_id": current.question_id if current else "",
                "revision": current.revision if current else None,
                "answer_id": current.answer_id if current else "",
                "raw_text": raw_text, "complete": complete,
                **material(current),
                "recent_answers": [{"question": item.display_text, "raw_text": item.answer_text,
                                    "question_id": item.question_id, "revision": item.revision,
                                    "answer_id": item.answer_id, "complete": True, **material(item)}
                                   for item in complete_answers]}

    def _cancel_queued_question(self) -> None:
        logical = self._live_logical
        if logical is not None:
            item = self.memory.question(self.scope, logical.question_id)
            if item and item.revision == logical.revision and item.status is AnswerStatus.QUEUED:
                self.memory.cancel_question(self.scope, item.question_id, item.revision)

    def _retire_live_answer(self) -> None:
        self._previous_answer_text = ""
        self._course_review = None
        self._cancel_queued_question()
        self._automatic_wait = None
        self._pending_speech_epoch = None
        self._refresh_replayed_context = False
        self._preparing_voice = False
        self.answers.cancel()
        self._streaming = False
        # Revoke publishing before touching the task, which may finish its
        # original native close under the request build lock.
        self._live_logical = None
        cancel_open_request_task(self._prepare)
        self._live_request = None
        self._downgraded_topic = None
        self._answer_timing = None
        self._first_body_ns = None
        self._live_sections = {section: "" for section in AnswerSection}
        self._last_body_ns = None
        self._answer_has_body = False
        self.phase = "listening"

    def cancel(self, *, publish: bool = True) -> None:
        logical = self._live_logical
        self._course_turn.cancel()
        self._pending_finals.clear()
        self._pending_deadlines.clear()
        self._image_batches.clear()
        self._image_active = False
        self._ignore_voice_through_ns = self.clock()
        self._retire_live_answer()
        self._finish_image_voice(publish=publish and self._accepts_work())
        if publish and self._accepts_work():
            snapshot = self.snapshot()
            replaced = (logical is not None and (logical.question_id, logical.revision)
                        != (snapshot["question_id"], snapshot["revision"]))
            self.emit({"kind": "answer_result", "status": AnswerStatus.CANCELLED.value,
                       "code": "", "snapshot": snapshot, "replaces_visible_answer": replaced})

    def end(self) -> None:
        # The host revokes synchronously and then joins in close(). Do not
        # interrupt the original cleanup when that second call arrives.
        if self._closed:
            return
        self._closed = True
        self._topics.note_recovery_boundary(self._topic_scope)
        self._set_topic_expiry()
        self.cancel(publish=False)
        self.answers.end()
        if self._summary is not None:
            self._summary.cancel()
        self._summary_omitted_costs.clear()
        if self._oral_boundary is not None:
            self._oral_boundary.clear()
        self._candidate_open.clear()
        self._candidate_previews.clear()
        self._extra_previews.clear()
        self._teacher_turns.clear()
        self._course_ties.clear()
        self._source_turns.clear()
        self._interviewer_open.clear()
        self._extra_interviewer_open.clear()
        self._finished_boundaries.clear()
        self._voice_questions.clear()
        self.assembler.reset(self.assembler.scope)
        self._live_request = None
        self._downgraded_topic = None
        self._live_sections.clear()
        self.phase = "stopped"

    async def close(self) -> None:
        self.end()
        await self._course_turn.close()
        await asyncio.gather(*(task for task in (self._prepare, self._summary) if task),
                             return_exceptions=True)
        # A superseded build may outlive the current preparation slot while
        # it closes its research connection. Wait on the same gate before
        # closing the shared client.
        async with self._request_build_lock:
            pass
        # A stop can preempt the host's runtime error poll. Carry any already
        # observed request-close fault into the worker's final receipt as well.
        failure = self.failure_error
        cleanup_errors = [self._end_cleanup_error] if self._end_cleanup_error is not None else []
        try:
            await self.answers.wait()
        except Exception as error:
            if failure is None:
                failure = error
            elif error is not failure and all(error is not retained for retained in cleanup_errors):
                cleanup_errors.append(error)
        try:
            if self.provider is not None:
                await self.provider.aclose()
        except Exception as error:
            if failure is None:
                raise
            if error is not failure and all(error is not retained for retained in cleanup_errors):
                cleanup_errors.append(error)
        if failure is not None:
            if cleanup_errors:
                close_error = (cleanup_errors[0] if len(cleanup_errors) == 1
                               else BaseExceptionGroup("session provider cleanup failed", cleanup_errors))
                raise DeepSeekProviderCleanupError(failure, close_error) from failure
            raise failure

    @staticmethod
    def _question_transcript_sources(logical: LogicalQuestion | None) -> frozenset[tuple[str, str, int, str]]:
        return frozenset(segment.transcript_source_key for segment in logical.segments
                         if segment.transcript_source_key is not None) if logical is not None else frozenset()

    def _schedule_summary(self) -> None:
        if (not self._summarize_earlier_speech or not self._accepts_work() or self.provider is None
                or (self._summary is not None and not self._summary.done())
                or self._summary_retry_at_ns is None
                or self.clock() < self._summary_retry_at_ns):
            return
        omitted = self._summary_omitted_costs
        previously_omitted = len(omitted)
        batch = []
        excluded = self._question_transcript_sources(self._live_logical)
        boundary = self._oral_boundary
        if boundary is not None:
            # The one shared summary may only represent ordinary speech.
            excluded = course.SpeechExclusions(excluded, boundary.sources)
        with self.memory.spoken_summary_candidates(
            self.scope, include_candidate=self._uses_candidate_context,
            interviewer_limit=SUMMARY_INTERVIEWER_SOURCE_LIMIT,
            excluded_interviewer_sources=excluded,
        ) as (plan, records):
            if plan is None:
                return
            empty_size = len(self._summary_source((), "").encode("utf-8"))
            available = 32 * 1024 - len(self._summary_source((), plan.previous_text).encode("utf-8"))
            used = 0
            for record in records:
                cost = omitted.get(record.revision_key)
                if cost is None:
                    cost = len(self._summary_source((record,), "").encode("utf-8")) - empty_size
                if cost > available:
                    omitted[record.revision_key] = cost
                    continue
                # json.dumps separates each list item with a comma and a space.
                used += cost + (2 if batch else 0)
                if used > available:
                    break
                batch.append(record)
                if len(batch) == self._SUMMARY_BATCH_LIMIT:
                    break
        if batch:
            self._summary = asyncio.create_task(self._summarize(tuple(batch), plan, boundary.generation if boundary else 0))
        if len(omitted) != previously_omitted:
            self.emit({"kind": "error", "code": "SPOKEN-SUMMARY-SOURCE-LIMIT"})

    @staticmethod
    def _summary_source(records, previous_text):
        return json.dumps({"previous_derived_summary": previous_text,
                           "new_raw_records": [{"speaker": item.speaker.value,
                                                "raw_text": item.raw_text} for item in records]},
                          ensure_ascii=False)

    async def _summarize(self, records: tuple[ConfirmedTranscript, ...], plan: SpokenSummaryPlan, generation: int = 0) -> None:
        # A single derived summary never delays foreground dispatch or becomes facts.
        if not self._accepts_work():
            return
        try:
            while True:
                contains_candidate = plan.previous_includes_candidate or any(
                    item.speaker is TranscriptSpeaker.CANDIDATE for item in records)

                def stop_requested(contains_candidate=contains_candidate) -> bool:
                    return (not self._accepts_work() or (self.candidate_muted and contains_candidate)
                            or (self._oral_boundary is not None and generation != self._oral_boundary.generation))

                if stop_requested():
                    return
                dispatch_guard = ({"stop_requested": stop_requested}
                                  if isinstance(self.provider, DeepSeekAnswerProvider) else {})
                try:
                    text = await self.provider.summarize_spoken_context(
                        UUID(self.scope.session_id), self._summary_source(records, plan.previous_text),
                        uuid4().hex, **dispatch_guard)
                    if stop_requested():
                        return
                    if not text.strip():
                        raise DeepSeekProviderUnavailable("口述摘要为空。", code="empty_summary")
                    if len(text.encode("utf-8")) > 8192:
                        raise DeepSeekProviderUnavailable("口述摘要超过存储上限。", code="summary_output_limit")
                    break
                except DeepSeekProviderUnavailable as error:
                    if len(records) == 1 or error.code not in {"summary_length", "summary_output_limit"}:
                        raise
                    records = records[:len(records) // 2]
            self.memory.commit_spoken_summary(self.scope, text, plan, records)
            # A corrected source can reject this summary while the task is
            # in flight. Recheck the remaining current records either way.
            self._summary = None
            self._schedule_summary()
        except REQUEST_CLEANUP_ERRORS as error:
            self._retire_after_cleanup_failure(error)
        except Exception as error:
            if self._accepts_work():
                self._summary_retry_at_ns = self.clock() + self._SUMMARY_RETRY_DELAY_NS
                if isinstance(error, (DeepSeekApiUnavailable, DeepSeekProviderUnavailable)) and error.code == "http_402":
                    # The text provider must confirm recovery before background
                    # requests resume. A separate screenshot provider cannot.
                    self._summary_retry_at_ns = None
                    stage = "summary_billing_unavailable"
                elif isinstance(error, TimeoutError):
                    stage = "summary_timeout"
                elif isinstance(error, DeepSeekContextLimit):
                    stage = "summary_input_limit"
                elif isinstance(error, DeepSeekProviderUnavailable) and error.code in {
                    "summary_length", "summary_output_limit", "summary_incomplete", "summary_filtered", "empty_summary",
                }:
                    stage = error.code
                else:
                    stage = "summary_request_failed"
                self.emit({"kind": "error", "code": "SPOKEN-SUMMARY-UNAVAILABLE", "stage": stage})
