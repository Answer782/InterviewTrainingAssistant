"""Build requests from one frozen pack, without a session database.

The caller owns history, summaries and cancellation. Local evidence and fixed
cards remain prompt inputs; only the answer provider produces answer text.
"""

from __future__ import annotations

from .. import _course as course

import asyncio
import inspect
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from hashlib import sha256
from itertools import chain
from pathlib import Path
from uuid import UUID

from ..answer.deepseek_api import cancel_open_request_task
from ..answer.deepseek_provider import REQUEST_CLEANUP_ERRORS, DeepSeekAnswerProvider
from ..answer.web_policy import decide_web_route
from ..answer.web_research import MAX_WEB_SOURCES, DeepSeekWebResearchProvider
from ..answer_preferences import AnswerExpressionPreferences
from ..config import AppSettings
from ..discourse import discourse_text
from ..domain import (
    AnswerRequest,
    Evidence,
    ImageAttachment,
    RetrievalBundle,
    ScreenshotSpeechContext,
)
from ..knowledge.answer_library import AnswerLibrary, _answer_language, classify_answer_scope
from ..knowledge.context_retriever import (
    DEFAULT_COMPOUND_EVIDENCE_LIMIT,
    ContextPackRetriever,
    _evidence_fact_key,
    _query_label,
    _run_retrieval,
)
from ..knowledge.context_semantic_candidates import ContextSemanticCandidateAdapter
from ..knowledge.hybrid_rank import filter_unrelated_material, merge_qwen_candidates
from ..knowledge.passage_retriever import (
    PASSAGE_LIMIT,
    PASSAGE_MODE,
    PRIMARY_PASSAGE_LIMIT,
    PassageRetriever,
    broad_selection_retriever,
    prepared_passage_retriever,
)
from ..knowledge.project_registry import PreparedProjectPack
from ..knowledge.query_alias_rules import MAX_QUERY_ALIAS_QUERY_CHARACTERS
from ..knowledge.question_intents import (
    asks_for_education,
    asks_for_personal_intro,
    explicit_question_parts,
)
from ..knowledge.qwen_passage_ranker import QwenEndpoint, QwenPassageRanker
from ..pipeline.question_assembler import AsrEndpoint, LogicalQuestion
from ..session.conversation import ConversationCoordinator
from ..session.speaker_transcripts import (
    RECENT_SPOKEN_SOURCE_LIMIT,
    ConfirmedTranscript,
    TranscriptScope,
    TranscriptSpeaker,
)

_LOG = logging.getLogger(__name__)

# Queries are assembled from public vocabulary, never the complete interviewer
# text, retrieved private evidence, hints, transcripts or a derived summary.
_PUBLIC_TERMS = re.compile(
    r"(?<![A-Za-z0-9])(?:SPI|UART|I2C|I2S|DDR[2-5]?|SRAM|DRAM|APB|AXI|AHB|FPGA|ASIC|RTL|UVM|"
    r"CDC|STA|CMOS|MOSFET|Verilog|SystemVerilog|Python|C\+\+|Linux|ARM|RISC-V|"
    r"USB|PCIe|JTAG|IEEE|JEDEC)(?![A-Za-z0-9])|"
    r"数字电路|模拟电路|集成电路|芯片测试|芯片设计|芯片验证|时序分析|建立时间|保持时间|"
    r"亚稳态|跨时钟域|静态时序|锁存器|触发器|运算放大器|信号完整性|阻抗匹配",
    re.IGNORECASE,
)

_READY_VALID_PAIR = re.compile(r"(?<![a-z0-9_])(?:valid\s*/\s*ready|ready\s*/\s*valid)(?![a-z0-9_])", re.I | re.A)
_READY_BEAT = re.compile(
    r"(?<![a-z0-9_])redina[ \t]*拍(?=[ \t]*(?:没来|没有来|未到)(?:$|[\s，,。.!！？?；;]))", re.I | re.A,
)
_TRANSACTION_DRIVER = re.compile(
    r"(?:(?<![a-z0-9_])driver(?![a-z0-9_])|驱动).{0,24}"
    r"(?:一笔|事务|(?<![a-z0-9_])(?:request|transaction)(?![a-z0-9_]))", re.I | re.A,
)
_TRANSACTION_SCOREBOARD = re.compile(r"(?<![a-z0-9_])scoreboard(?![a-z0-9_])|记分板|计分板", re.I | re.A)
_READY_BEAT_CONFLICT = re.compile(
    r"同事|人名|名字|作者|团队成员|摄影|拍照|拍卖|剧组|镜头|拼写|叫作|命名|别改写|不要改写"
    r"|\b(?:coworker|photograph\w*|author|spelling)\b", re.I | re.A,
)
_READY_BEAT_BOUNDARY = re.compile(r"[。?!？！；;\r\n]+|\.(?=\s)")


def _ready_beat_lookup(question: str) -> tuple[str, tuple[str, ...]]:
    """Suggest a single confirmed speech variant without editing its question."""
    if len(question) > MAX_QUERY_ALIAS_QUERY_CHARACTERS:
        return question, ()
    spots = tuple(_READY_BEAT.finditer(question))
    if len(spots) != 1 or not _READY_BEAT.search(discourse_text(question)):
        return question, ()
    (spot,) = spots
    prefix = _READY_BEAT_BOUNDARY.split(question[:spot.start()])[-1]
    suffix, *following = _READY_BEAT_BOUNDARY.split(question[spot.end():], maxsplit=2)
    clause = discourse_text(prefix + spot[0] + suffix)
    if not _TRANSACTION_SCOREBOARD.search(clause) and (
            not following or not _TRANSACTION_SCOREBOARD.search(discourse_text(following[0]))):
        return question, ()
    if not _TRANSACTION_DRIVER.search(discourse_text(prefix)) or _READY_BEAT_CONFLICT.search(clause):
        return question, ()
    # Only the search view changes. A span-specific suggestion is carried by
    # the existing ASR gate; all request and history identities keep raw text.
    canonical = "ready 那拍"
    lookup = question[:spot.start()] + canonical + question[spot.end():]
    return lookup, (f"「{spot[0]}」 -> 「{canonical}」",)


_SpokenContext = tuple[tuple[ConfirmedTranscript, ...], str]


def split_spoken_context(
    records: Iterable[ConfirmedTranscript],
) -> tuple[tuple[ConfirmedTranscript, ...], tuple[ConfirmedTranscript, ...]]:
    """Split confirmed sources into older oral history and the bounded recent window by acoustic time."""
    ordered = tuple(sorted(records, key=lambda record: (record.start_ns, record.received_ns)))
    return ordered[:-RECENT_SPOKEN_SOURCE_LIMIT], ordered[-RECENT_SPOKEN_SOURCE_LIMIT:]


def spoken_context_items(scope, logical, transcripts):
    """Bind the bounded raw-speech prompt to the original question identity."""
    latest: dict[tuple, ConfirmedTranscript] = {}
    for raw in transcripts:
        if raw.scope != scope:
            raise ValueError("session_request_transcript_scope")
        previous = latest.get(raw.source_key)
        if previous is None or raw.segment_revision > previous.segment_revision:
            latest[raw.source_key] = raw
    # A newly frozen partial can add one item to an already full window.
    # Give original interviewer sources precedence over optional self speech.
    ordered = sorted(latest.values(), key=lambda record: (record.start_ns, record.received_ns))
    if len(ordered) > RECENT_SPOKEN_SOURCE_LIMIT:
        by_priority = sorted(ordered, key=lambda r: r.speaker == TranscriptSpeaker.INTERVIEWER)
        retained = {r.source_key for r in by_priority[-RECENT_SPOKEN_SOURCE_LIMIT:]}
        ordered = [r for r in ordered if r.source_key in retained]
    recent = ordered
    chosen, used = {}, 0
    # Preserve interviewer continuity before spending the shared byte budget
    # on optional candidate context. Render the admitted records chronologically.
    for raw in chain((item for item in reversed(recent) if item.speaker == TranscriptSpeaker.INTERVIEWER),
                     (item for item in reversed(recent) if item.speaker == TranscriptSpeaker.CANDIDATE)):
        size = len(raw.raw_text.encode("utf-8"))
        if not raw.raw_text.strip() or size > 32 * 1024 or used + size > 32 * 1024:
            continue
        source_id = sha256(repr(raw.revision_key).encode("utf-8")).hexdigest()
        chosen[raw.revision_key] = ScreenshotSpeechContext(
            scope.project_id, scope.pack_epoch, scope.session_id,
            logical.question_id, logical.revision, source_id, raw.speaker.value, raw.raw_text,
            is_partial=raw.is_partial)
        used += size
    return tuple(chosen[raw.revision_key] for raw in recent if raw.revision_key in chosen)


class SessionRequestFactory:
    """Freeze pack settings and reuse the prepared pack's semantic index.

    ``retriever``/``library`` support offline tests. Production construction
    uses the prepared library and semantic adapter directly, with no FTS SQL.
    Research uses the session provider's official public search transport.
    """

    def __init__(self, prepared: PreparedProjectPack, settings: AppSettings, *,
                 provider: DeepSeekAnswerProvider | None = None,
                 research: DeepSeekWebResearchProvider | None = None,
                 retriever=None, library=None, passage_model_root: Path | None = None,
                 qwen_endpoint: QwenEndpoint | None = None, qwen_app_managed: bool = False,
                 defer_passage_index: bool = False) -> None:
        self.prepared = prepared
        self._oral_course = course.is_course(prepared)
        settings = course.effective_settings(prepared, settings)
        self.pack = prepared.context
        self._ready_beat_grounded = bool(_READY_VALID_PAIR.search(self.pack.text))
        descriptor = prepared.descriptor
        if (descriptor is None or descriptor.project_id != self.pack.project_id
                or not prepared.pack_epoch or prepared.pack_epoch != self.pack.pack_epoch):
            raise ValueError("session_request_pack_identity")
        self.library = prepared.answer_library if library is None else library
        self.library.require_project_isolation(self.pack.project_id, strict_required=True)
        self._full_pack_answers = settings.answer_material_strategy == "full_pack"
        self._broad_pack_answers = settings.answer_material_strategy == "broad"
        defer = retriever is None and (self._full_pack_answers or defer_passage_index)
        self._deferred_passage_root = passage_model_root if defer else None
        self._passage_setup = asyncio.Lock()
        self._use_qwen = settings.semantic_retrieval_model == "qwen4b"
        self._gte_query_character_limit = 0 if self._use_qwen else settings.gte_query_character_limit
        self._qwen_gpu = settings.qwen_use_gpu
        self._qwen_query_character_limit = settings.qwen_query_character_limit
        self._qwen_wait_seconds = settings.qwen_wait_seconds
        self._qwen_endpoint = qwen_endpoint
        self._qwen_app_managed = qwen_app_managed
        self.retriever = retriever
        if self.retriever is None and self._deferred_passage_root is None:
            self.retriever = prepared_passage_retriever(prepared, passage_model_root)
        if self.retriever is None:
            self.retriever = ContextPackRetriever(
                self.pack, semantic_candidates=ContextSemanticCandidateAdapter.from_prepared(prepared))
        if self.retriever.pack is not self.pack:
            raise ValueError("session_request_retriever_pack")
        self._course_split_sources = course.split_method_sources(self.retriever) if self._oral_course else {}
        self._qwen = self._make_qwen(passage_model_root)
        self._qwen_started = False
        self.preferences = AnswerExpressionPreferences.from_settings(settings, project_id=self.pack.project_id)
        self.strict_unverified_personal_facts = settings.strict_unverified_personal_facts
        self.provider = None
        self.research = research
        self._research_enabled = bool(settings.web_research_enabled and settings.deepseek_external_enabled)
        self._research_wait = min(3.0, max(0.05, settings.web_research_max_wait_seconds))
        if provider is not None:
            self.bind_provider(provider)
        self._catalog_snapshot = (self.library.fixed_answer_catalog_snapshot()
                                  if isinstance(self.library, AnswerLibrary) else None)
        self._catalog = (self._catalog_snapshot.rendered if self._catalog_snapshot is not None
                         else self.library.fixed_answer_catalog())
        self._topics = {item.project_id: item.label for item in self.pack.resume_projects}

    def bind_provider(self, provider: DeepSeekAnswerProvider) -> None:
        """Attach the authorized scene's answer and research clients exactly once."""
        if self.provider is not None:
            raise ValueError("session_request_provider_already_bound")
        if self.research is None and self._research_enabled:
            research_client = getattr(provider, "research_client", provider.client)
            if research_client is not None:
                self.research = DeepSeekWebResearchProvider(
                    getattr(provider, "research_model", provider.model), client=research_client,
                )
        if (self.research is not None
                and self.research.client is not getattr(provider, "research_client", provider.client)):
            raise ValueError("session_request_research_client_mismatch")
        self.provider = provider

    @property
    def project_id(self) -> str:
        return self.pack.project_id

    def _make_qwen(self, model_root: Path | None) -> QwenPassageRanker | None:
        if self._use_qwen and model_root is not None and isinstance(self.retriever, PassageRetriever):
            if self._qwen_app_managed:
                if self._qwen_endpoint is None:
                    return None
                return QwenPassageRanker(
                    self.prepared, self.retriever, model_root, endpoint=self._qwen_endpoint, build_index=False,
                    use_gpu=self._qwen_gpu, query_character_limit=self._qwen_query_character_limit,
                    query_wait_seconds=self._qwen_wait_seconds,
                )
            return QwenPassageRanker(self.prepared, self.retriever, model_root, use_gpu=self._qwen_gpu,
                                    query_character_limit=self._qwen_query_character_limit,
                                    query_wait_seconds=self._qwen_wait_seconds)
        return None

    async def _prepare_local_passage_retriever(self) -> None:
        if self._deferred_passage_root is None:
            return
        async with self._passage_setup:
            model_root = self._deferred_passage_root
            if model_root is None:
                return
            # Full-pack answers can still defer until a local question. A
            # missing optional index leaves the same-pack lexical path intact.
            retriever = await _run_retrieval(prepared_passage_retriever, self.prepared, model_root)
            if retriever is not None:
                if retriever.pack is not self.pack:
                    raise ValueError("session_request_retriever_pack")
                self.retriever = retriever
                self._course_split_sources = course.split_method_sources(retriever) if self._oral_course else {}
                self._qwen = self._make_qwen(model_root)
                self.start_semantic_model()
            self._deferred_passage_root = None

    async def prepare_for_capture(self) -> None:
        """Warm this pack's optional passage index before the first audio frame."""
        if not self._full_pack_answers:
            await self._prepare_local_passage_retriever()

    def start_semantic_model(self) -> None:
        if self._qwen is not None and not self._full_pack_answers and not self._qwen_started:
            self._qwen.start()
            self._qwen_started = True

    async def prepare_standby(self) -> None:
        """Use only a preloaded GTE retriever and the desktop's existing Qwen cache."""
        if self._deferred_passage_root is not None or not isinstance(self.retriever, PassageRetriever):
            raise ValueError("standby_passage_index_unavailable")
        await self.prepare_for_capture()
        if self._use_qwen:
            if (not self._qwen_app_managed or self._qwen is None or not self._qwen_endpoint.ready
                    or not await self._qwen.warm_pack(wait_for_index=False)):
                raise ValueError("standby_qwen_cache_unavailable")
            # A full-pack question may downgrade later. Reuse this loaded
            # index then too, without starting a second background load.
            self._qwen_started = True
        if not self._full_pack_answers:
            await self.retriever.prepare_lexical_fields()

    def downgrade_full_pack(self) -> bool:
        """Use broad material for the rest of the scene without saving a preference."""
        if not self._full_pack_answers:
            return False
        self._full_pack_answers = False
        self._broad_pack_answers = True
        return True

    async def close_semantic_model(self) -> None:
        if self._qwen is not None:
            await self._qwen.close()

    @property
    def pack_epoch(self) -> str:
        return self.prepared.pack_epoch

    def _check_scope(self, scope: TranscriptScope) -> None:
        if (scope.project_id, scope.pack_epoch) != (self.pack.project_id, self.prepared.pack_epoch):
            raise ValueError("session_request_scope_mismatch")
        UUID(scope.session_id)

    async def initialize_provider(self, provider: DeepSeekAnswerProvider, scope: TranscriptScope,
                                  conversation: ConversationCoordinator) -> bool:
        """Install the externally activated conversation with no remote handshake."""
        self._check_scope(scope)
        if conversation.scope != (scope.project_id, scope.pack_epoch, scope.session_id):
            raise ValueError("session_request_conversation_scope")
        if (self.research is not None
                and self.research.client is not getattr(provider, "research_client", provider.client)):
            raise ValueError("session_request_research_client_mismatch")
        return await provider.initialize_local_session(
            UUID(scope.session_id), self.pack.text, self.pack.sha256,
            project_id=scope.project_id, pack_epoch=scope.pack_epoch,
            conversation_coordinator=conversation)

    def _spoken_context(self, scope, logical, transcripts, summary):
        if len(summary.encode("utf-8")) > 8192:
            raise ValueError("session_request_summary_capacity")
        return spoken_context_items(scope, logical, transcripts)

    def _public_query(self, question: str, evidence) -> str:
        route = decide_web_route(question, local_evidence_sufficient=evidence.evidence_sufficient)
        if not route.should_search:
            return ""
        terms = list(dict.fromkeys(match.group(0).upper() for match in _PUBLIC_TERMS.finditer(question)))
        company = self.prepared.descriptor.company
        if company and company in question:
            terms.insert(0, company)
        return " ".join((*terms[:8], "官方 最新公开资料")) if terms else ""

    async def _research(self, question, evidence):
        if not self._research_enabled or self.research is None:
            return evidence
        query = self._public_query(question, evidence)
        if not query:
            return evidence
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        assert task is not None
        deadline = loop.time() + self._research_wait
        timeout_reason = "session_public_research_deadline"
        expired = False
        timeout_cancelled = False

        def expire() -> None:
            nonlocal expired, timeout_cancelled
            # Search and HTTPX cleanup stay on the original preparation task.
            # The research cutoff stops reading but cannot shorten native close.
            expired = True
            timeout_cancelled = cancel_open_request_task(task, message=timeout_reason)

        timer = loop.call_at(deadline, expire)
        try:
            result = await self.research.search(query, self.pack.project_id)
            if expired or loop.time() >= deadline:
                return evidence
            sources = (source for source in result.sources[:MAX_WEB_SOURCES]
                       if source.url.startswith(("https://", "http://")))
            # Apply the four-source cap after giving auditable excerpts priority.
            # The stable sort preserves the provider order within each kind.
            ranked_sources = sorted(sources, key=lambda source: not source.snippet.strip())
            hits = tuple(Evidence(
                f"web:{sha256(source.url.encode()).hexdigest()}", source.title[:512], source.url,
                source.snippet[:4000], 1.0 / (index + 1), "WEB_PUBLIC",
            ) for index, source in enumerate(ranked_sources[:4]))
            local_hits = evidence.hits
            if hits and evidence.retrieval_mode == PASSAGE_MODE:
                local_hits = local_hits[:PRIMARY_PASSAGE_LIMIT]
            return replace(evidence, hits=(*local_hits, *hits),
                           evidence_sufficient=evidence.evidence_sufficient or any(hit.text.strip() for hit in hits))
        except REQUEST_CLEANUP_ERRORS:
            raise
        except asyncio.CancelledError as error:
            if timeout_cancelled and error.args == (timeout_reason,) and task.cancelling() <= 1:
                return evidence
            raise
        except Exception:
            # Optional public evidence cannot discard a complete local question.
            return evidence
        finally:
            timer.cancel()
            if timeout_cancelled:
                task.uncancel()

    async def _select_material(self, lookup, question, topic_id, *, full_pack, images, broad, previous=""):
        if images or (full_pack and not topic_id):
            return RetrievalBundle(_query_label(question), (), False), ()
        # A pack exclusion applies to the original question, even when the
        # selected GTE tail or an ASR spelling suggestion drops the term.
        if (not full_pack and isinstance(self.retriever, ContextPackRetriever)
                and self.retriever._is_hard_negative(question)):
            return RetrievalBundle(_query_label(question), (), False, retrieval_mode="EXCLUDED"), ()
        # Pinned topic retrieval uses the same lexical path with or without
        # the passage index. Load it when its availability changes the limit.
        if not topic_id or self.pack.maximum_evidence_chunks < DEFAULT_COMPOUND_EVIDENCE_LIMIT:
            await self._prepare_local_passage_retriever()
        auto_pick = not full_pack and not topic_id and isinstance(self.retriever, ContextPackRetriever)
        if self._oral_course and auto_pick:
            # Scope and hard exclusions are checked against the unmodified question.
            lookup = course.material_query(lookup, previous)
        if self._gte_query_character_limit and not topic_id and isinstance(self.retriever, PassageRetriever):
            lookup = lookup[-self._gte_query_character_limit:]
        qwen = self._qwen if auto_pick else None
        qwen_task = asyncio.create_task(qwen.rank_query(lookup)) if qwen is not None else None
        try:
            return await self._select_local_material(lookup, question, topic_id, auto_pick, qwen_task,
                                                     full_pack=full_pack, broad=broad)
        finally:
            if qwen_task is not None and not qwen_task.done():
                qwen_task.cancel()
                await asyncio.gather(qwen_task, return_exceptions=True)

    async def _select_local_material(self, lookup, question, topic_id, auto_pick, qwen_task, *, full_pack, broad):
        evidence_limit = self._evidence_limit()
        first_pass = broad_selection_retriever(self.retriever) if broad and auto_pick else self.retriever
        evidence = await first_pass.retrieve_many(lookup, limit=evidence_limit, topic_project_id=topic_id or None)
        parts = explicit_question_parts(lookup) if auto_pick else ()
        clause_leads: list[Evidence] = []
        if parts:
            required = {}
            fact_keys = getattr(self.retriever, "_fact_keys", {})

            def retain(hit: Evidence) -> None:
                key = fact_keys.get(hit.evidence_id) or _evidence_fact_key(hit)
                required.setdefault(key, hit)

            personal_intro = asks_for_personal_intro(question, parts)
            for part in parts:
                hits = ()
                if personal_intro or asks_for_education(part):
                    hits = self.retriever.verified_profile_sources(part, limit=2)
                if not hits:
                    hits = (await self.retriever.retrieve_many(part, limit=2)).hits
                if hits:
                    clause_leads.append(hits[0])
                for hit in hits:
                    retain(hit)
            if personal_intro:
                # A separately spoken project name may be less complete than
                # the combined question. Preserve verified facts it already found.
                verified = self.retriever.verified_profile_evidence_ids()
                retained = tuple(hit for hit in evidence.hits if hit.evidence_id in verified)[:3]
                for hit in retained:
                    retain(hit)
            for hit in evidence.hits:
                retain(hit)
            evidence = replace(evidence, hits=tuple(required.values())[:evidence_limit])
        broad_pack_evidence = ()
        alternate_order = ()
        ranking = None
        if not full_pack and not topic_id and isinstance(self.retriever, PassageRetriever):
            evidence = self.retriever.with_intro_sources(question, evidence, evidence_limit)
        if auto_pick and isinstance(self.retriever, PassageRetriever):
            evidence = await self.retriever.with_supplemental_sources(lookup, parts, evidence, evidence_limit)
        if qwen_task is not None:
            ranking = await qwen_task
            evidence, alternate_order = merge_qwen_candidates(
                self.retriever, lookup, evidence, ranking, clause_leads=tuple(clause_leads),
            )
        ordinary = (filter_unrelated_material(lookup, evidence, ranking)
                    if auto_pick and isinstance(self.retriever, PassageRetriever) else evidence)
        # Without a semantic passage order or a single admitted lead, the
        # lexical half-pack fallback is just file order. It cannot establish
        # course relevance. Keep semantic paraphrase ranking independent of
        # whether an exact word occurs in the question.
        if broad and auto_pick and (
            not self._oral_course or evidence.hits or isinstance(first_pass, PassageRetriever)
        ):
            broad_pack_evidence = await first_pass.retrieve_half_pack(
                lookup, evidence.hits, alternate_order, minimum_leading=evidence_limit if ordinary.hits else 0,
            )
        if self._oral_course:
            # A selected chapter adds its separately verified dossier in
            # build(). Shared hits still pass the same whole-method gate.
            # Keep pinned hits on the regular evidence budget after the dossier.
            methods = course.select_methods(
                question, broad_pack_evidence or ordinary.hits,
                split_sources=self._course_split_sources, lookup=lookup if auto_pick else None,
            )
            broad_pack_evidence = () if topic_id else methods
            ordinary = replace(ordinary, query=_query_label(question),
                               hits=methods if topic_id else (),
                               evidence_sufficient=bool(methods and ordinary.hits))
        # A weak half-pack is scope, not evidence that this topic was answered.
        evidence = ordinary
        if qwen_task is not None and _LOG.isEnabledFor(logging.DEBUG):
            selected = broad_pack_evidence or evidence.hits
            _LOG.debug("Local material ranking: qwen_returned=%s ranking=%s evidence_ids=%s",
                       ranking is not None, "qwen+gte" if alternate_order else "gte",
                       tuple(item.evidence_id for item in selected))
        return evidence, broad_pack_evidence

    def _evidence_limit(self) -> int:
        if isinstance(self.retriever, PassageRetriever):
            return PASSAGE_LIMIT
        return min(DEFAULT_COMPOUND_EVIDENCE_LIMIT, self.pack.maximum_evidence_chunks)

    async def broaden_full_pack(self, request: AnswerRequest) -> AnswerRequest:
        """Re-select the current question's local evidence without rerunning public search."""
        topic_id = request.manual_topic_id
        lookup = _ready_beat_lookup(request.question)[0] if request.asr_correction_candidates else request.question
        evidence, broad = await self._select_material(
            lookup, request.question, topic_id, full_pack=False, images=False, broad=True,
        )
        public = tuple(item for item in request.evidence.hits if item.source_kind == "WEB_PUBLIC")
        hits = public if broad else (*evidence.hits, *public)
        evidence = replace(evidence, hits=hits)
        if evidence.retrieval_mode == "EXCLUDED":
            request = replace(
                request, fixed_answer_catalog="", fixed_answer_catalog_snapshot=None,
                fixed_candidate_ids=(), fixed_route_eligible_ids=(), fixed_candidate_mode="FORBID",
                manual_topic_id="", manual_topic_label="", manual_topic_mode="NONE",
                forced_topic_material="", interview_context="", topic_window=None, topic_window_mode="NONE",
                previous_evidence=None,
            )
        return replace(request, evidence=evidence, full_pack_material="", broad_pack_evidence=broad,
                       retrieval_confidence=evidence.confidence, topic_anchors=evidence.topic_anchors)

    async def build(self, scope: TranscriptScope, logical_question: LogicalQuestion, *,
                    hint: str = "", topic_id: str = "",
                    transcripts: tuple[ConfirmedTranscript, ...] = (), summary: str = "",
                    images: tuple[ImageAttachment, ...] = (),
                    answer_preferences: AnswerExpressionPreferences | None = None,
                    freeze_spoken_context: Callable[[], _SpokenContext | Awaitable[_SpokenContext]] | None = None,
                    ) -> AnswerRequest:
        """Build once, optionally obtaining the scene's oral context after evidence is ready."""
        self._check_scope(scope)
        logical = logical_question
        if (logical.scope.project_id, logical.scope.pack_epoch, logical.scope.session_id) != (
                scope.project_id, scope.pack_epoch, scope.session_id):
            raise ValueError("session_request_logical_scope")
        if topic_id and topic_id not in self._topics:
            raise ValueError("session_request_topic_scope")
        # Screenshot questions normally bypass local evidence, but the private
        # course's explicit chapter switch still has to reach its screenshot
        # prompt. Keep that selection as prompt metadata only.
        course_screenshot_topic_id = topic_id if images and self._oral_course else ""
        speech = self._spoken_context(scope, logical, transcripts, summary) if freeze_spoken_context is None else ()
        images = tuple(images)
        question = logical.text
        if not question.strip():
            if not images:
                raise ValueError("session_request_empty_question")
            question = "请解答图片中的全部题目。"
        # A supplemented question is one complete prompt. No latest-clause
        # weighting or revision-added hint silently demotes its earlier parts.
        lookup, asr_candidates = question, ()
        if (not images and self._ready_beat_grounded and logical.edited_text is None and logical.segments
                and all(segment.is_final and segment.scope == logical.scope and segment.source == "loopback"
                        and segment.speaker == "INTERVIEWER"
                        and segment.endpoint is AsrEndpoint.CLOUD_SENTENCE_CONFIRMED
                        for segment in logical.segments)):
            lookup, asr_candidates = _ready_beat_lookup(question)
        full_pack = self._full_pack_answers and not images
        # A pinned topic still needs its scoped excerpts if its separate
        # dossier cannot fit the per-request evidence budget.
        previous = ""
        if (self._oral_course and not topic_id and not images and transcripts
                and course.reference_lookup(question)):
            # Worker-provided history has already passed the chapter and source fences.
            # Never include the student's answer or the current turn in search.
            prior = self._spoken_context(scope, logical, transcripts, "")
            previous = course.latest_teacher(prior)
        evidence, broad_pack_evidence = await self._select_material(
            lookup, question, topic_id, full_pack=full_pack, images=bool(images),
            broad=self._broad_pack_answers, previous=previous,
        )
        if asr_candidates:
            evidence = replace(evidence, query=_query_label(question))
        if not images:
            evidence = await self._research(question, evidence)
            if broad_pack_evidence:
                evidence = replace(evidence, hits=tuple(item for item in evidence.hits if item.source_kind == "WEB_PUBLIC"))
        use_library = not images and evidence.retrieval_mode != "EXCLUDED"
        if not use_library:
            topic_id = ""
        request_topic_id = course_screenshot_topic_id or topic_id
        candidates = self.library.fixed_candidates(
            question, limit=self.pack.fixed_candidate_limit, topic_project_id=topic_id or None,
        ) if use_library else ()
        route_ids = self.library.fixed_route_ids(question, topic_project_id=topic_id or None) if use_library else ()
        material = self.retriever.full_topic_material(topic_id) if topic_id else ""
        precise_hint = "" if images else hint.strip()
        if freeze_spoken_context is not None:
            frozen = freeze_spoken_context()
            transcripts, summary = await frozen if inspect.isawaitable(frozen) else frozen
            speech = self._spoken_context(scope, logical, transcripts, summary)
            if previous and previous != course.latest_teacher(speech):
                # A teacher correction or a new chapter fence can retire the
                # search reference while local retrieval is still running.
                broad_pack_evidence = ()
                evidence = replace(evidence, evidence_sufficient=False)
        return AnswerRequest(
            question, evidence, UUID(scope.session_id), project_id=scope.project_id,
            pack_epoch=scope.pack_epoch, question_id=logical.question_id,
            question_revision=logical.revision, answer_preferences=answer_preferences or self.preferences,
            answer_language=_answer_language(question), answer_scope=course.SCOPE if self._oral_course else classify_answer_scope(question),
            route_mode="FULL", response_policy="LOCAL_THEN_DEEPSEEK",
            fixed_answer_catalog=self._catalog if use_library else "",
            fixed_answer_catalog_snapshot=self._catalog_snapshot if use_library else None,
            fixed_candidate_ids=tuple(item.entry_id for item in candidates),
            fixed_route_eligible_ids=tuple(route_ids),
            fixed_candidate_mode="ALLOW_CANDIDATES" if candidates else "FORBID",
            asr_correction_mode="ALLOW_CANDIDATES" if asr_candidates else "FORBID",
            asr_correction_candidates=asr_candidates,
            interview_context=(course.ANCHOR if self._oral_course else
                               self.retriever.anchor_for_topic(topic_id) if topic_id
                               else self.retriever.anchor if use_library else ""),
            user_hint=precise_hint, human_precise_hint=precise_hint,
            hint_source="manual" if precise_hint else "",
             manual_topic_id=request_topic_id, manual_topic_label=self._topics.get(request_topic_id, ""),
             manual_topic_mode="FORCE" if request_topic_id else "NONE", forced_topic_material=material,
            image_attachments=images, screenshot_context=speech if images else (),
            recent_spoken_context=speech, spoken_context_summary=summary,
            strict_unverified_personal_facts=self.strict_unverified_personal_facts,
            full_pack_material=self.pack.text if full_pack else "",
            broad_pack_evidence=broad_pack_evidence,
            literal_answer_body=True,
            retrieval_confidence=evidence.confidence, topic_anchors=evidence.topic_anchors)
