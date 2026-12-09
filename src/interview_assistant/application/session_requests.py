"""Build requests from one frozen pack, without a session database.

The caller owns history, summaries and cancellation. Local evidence and fixed
cards remain prompt inputs; only the answer provider produces answer text.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from ..answer.deepseek_api import cancel_open_request_task
from ..answer.deepseek_provider import REQUEST_CLEANUP_ERRORS, DeepSeekAnswerProvider
from ..answer.web_policy import decide_web_route
from ..answer.web_research import MAX_WEB_SOURCES, DeepSeekWebResearchProvider
from ..answer_preferences import AnswerExpressionPreferences
from ..config import AppSettings
from ..discourse import discourse_text
from ..domain import AnswerRequest, Evidence, ImageAttachment, RetrievalBundle, ScreenshotSpeechContext
from ..knowledge.answer_library import AnswerLibrary, _answer_language, classify_answer_scope
from ..knowledge.context_retriever import DEFAULT_COMPOUND_EVIDENCE_LIMIT, ContextPackRetriever, _query_label
from ..knowledge.context_semantic_candidates import ContextSemanticCandidateAdapter
from ..knowledge.passage_retriever import (
    PASSAGE_LIMIT,
    PASSAGE_MODE,
    PRIMARY_PASSAGE_LIMIT,
    PassageRetriever,
    prepared_passage_retriever,
)
from ..knowledge.project_registry import PreparedProjectPack
from ..knowledge.qwen_passage_ranker import QwenPassageRanker
from ..knowledge.query_alias_rules import MAX_QUERY_ALIAS_QUERY_CHARACTERS
from ..knowledge.question_intents import asks_for_education, asks_for_personal_intro, explicit_question_parts
from ..pipeline.question_assembler import AsrEndpoint, LogicalQuestion
from ..session.conversation import ConversationCoordinator
from ..session.speaker_transcripts import (
    RECENT_SPOKEN_SOURCE_LIMIT,
    ConfirmedTranscript,
    TranscriptScope,
)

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
    """Split confirmed sources into older oral history and the latest 24 by acoustic time."""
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
    _, recent = split_spoken_context(latest.values())
    chosen, used = [], 0
    for raw in reversed(recent):
        size = len(raw.raw_text.encode("utf-8"))
        if not raw.raw_text.strip() or size > 32 * 1024 or used + size > 32 * 1024:
            continue
        source_id = sha256(repr(raw.revision_key).encode("utf-8")).hexdigest()
        chosen.append(ScreenshotSpeechContext(
            scope.project_id, scope.pack_epoch, scope.session_id,
            logical.question_id, logical.revision, source_id, raw.speaker.value, raw.raw_text))
        used += size
    return tuple(reversed(chosen))


class SessionRequestFactory:
    """Freeze pack settings and reuse the prepared pack's semantic index.

    ``retriever``/``library`` support offline tests. Production construction
    uses the prepared library and semantic adapter directly, with no FTS SQL.
    Research uses the session provider's official public search transport.
    """

    def __init__(self, prepared: PreparedProjectPack, settings: AppSettings, *,
                 provider: DeepSeekAnswerProvider | None = None,
                 research: DeepSeekWebResearchProvider | None = None,
                 retriever=None, library=None, passage_model_root: Path | None = None) -> None:
        self.prepared = prepared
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
        self.retriever = retriever
        if self.retriever is None:
            self.retriever = prepared_passage_retriever(prepared, passage_model_root) or ContextPackRetriever(
                self.pack, semantic_candidates=ContextSemanticCandidateAdapter.from_prepared(prepared))
        if self.retriever.pack is not self.pack:
            raise ValueError("session_request_retriever_pack")
        self._qwen = (QwenPassageRanker(prepared, self.retriever, passage_model_root)
                      if settings.semantic_retrieval_model == "qwen4b"
                      and passage_model_root is not None and isinstance(self.retriever, PassageRetriever) else None)
        self.preferences = AnswerExpressionPreferences.from_settings(settings, project_id=self.pack.project_id)
        self.strict_unverified_personal_facts = settings.strict_unverified_personal_facts
        self.provider = provider
        self.research = research
        self._research_enabled = bool(settings.web_research_enabled and settings.deepseek_external_enabled)
        self._research_wait = min(3.0, max(0.05, settings.web_research_max_wait_seconds))
        if self.research is None and provider is not None and self._research_enabled:
            research_client = getattr(provider, "research_client", provider.client)
            if research_client is not None:
                self.research = DeepSeekWebResearchProvider(
                    getattr(provider, "research_model", provider.model), client=research_client,
                )
        if (provider is not None and self.research is not None
                and self.research.client is not getattr(provider, "research_client", provider.client)):
            raise ValueError("session_request_research_client_mismatch")
        self._catalog_snapshot = (self.library.fixed_answer_catalog_snapshot()
                                  if isinstance(self.library, AnswerLibrary) else None)
        self._catalog = (self._catalog_snapshot.rendered if self._catalog_snapshot is not None
                         else self.library.fixed_answer_catalog())
        self._topics = {item.project_id: item.label for item in self.pack.resume_projects}

    @property
    def project_id(self) -> str:
        return self.pack.project_id

    def start_semantic_model(self) -> None:
        if self._qwen is not None and not self._full_pack_answers:
            self._qwen.start()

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

    async def _select_material(self, lookup, question, topic_id, evidence_limit, *, full_pack, images, broad):
        if full_pack and not topic_id:
            evidence = RetrievalBundle(_query_label(question), (), False)
        else:
            evidence = await self.retriever.retrieve_many(lookup, limit=evidence_limit,
                                                         topic_project_id=topic_id or None)
        auto_pick = (not full_pack and not images and not topic_id
                     and isinstance(self.retriever, ContextPackRetriever)
                     and not self.retriever._is_hard_negative(question))
        parts = explicit_question_parts(lookup) if auto_pick else ()
        if parts:
            required: dict[str, Evidence] = {}
            personal_intro = asks_for_personal_intro(question, parts)
            for part in parts:
                hits = ()
                if personal_intro or asks_for_education(part):
                    hits = self.retriever.verified_profile_sources(part, limit=2)
                if not hits:
                    hits = (await self.retriever.retrieve_many(part, limit=2)).hits
                for hit in hits:
                    required.setdefault(hit.evidence_id, hit)
            if personal_intro:
                # A separately spoken project name may be less complete than
                # the combined question. Preserve verified facts it already found.
                verified = self.retriever.verified_profile_evidence_ids()
                retained = tuple(hit for hit in evidence.hits if hit.evidence_id in verified)[:3]
                for hit in retained:
                    required.setdefault(hit.evidence_id, hit)
            for hit in evidence.hits:
                required.setdefault(hit.evidence_id, hit)
            evidence = replace(evidence, hits=tuple(required.values())[:evidence_limit])
        broad_pack_evidence = ()
        alternate_order = ()
        if not images:
            if not full_pack and not topic_id and isinstance(self.retriever, PassageRetriever):
                evidence = self.retriever.with_intro_sources(question, evidence, evidence_limit)
            if auto_pick and isinstance(self.retriever, PassageRetriever):
                evidence = await self.retriever.with_lexical_sources(lookup, parts, evidence, evidence_limit)
            if auto_pick and self._qwen is not None:
                evidence, alternate_order = await self._qwen.rank(lookup, evidence)
            if broad and auto_pick:
                if alternate_order:
                    broad_pack_evidence = await self.retriever.retrieve_half_pack(lookup, evidence.hits, alternate_order)
                else:
                    broad_pack_evidence = await self.retriever.retrieve_half_pack(lookup, evidence.hits)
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
            lookup, request.question, topic_id, self._evidence_limit(), full_pack=False, images=False, broad=True,
        )
        public = tuple(item for item in request.evidence.hits if item.source_kind == "WEB_PUBLIC")
        hits = public if broad else (*evidence.hits, *public)
        evidence = replace(evidence, hits=hits)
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
        speech = self._spoken_context(scope, logical, transcripts, summary) if freeze_spoken_context is None else ()
        images = tuple(images)
        question = logical.text
        if not question.strip():
            if not images:
                raise ValueError("session_request_empty_question")
            question = "请解答图片中的全部题目。"
        # A supplemented question is one complete prompt. No latest-clause
        # weighting or revision-added hint silently demotes its earlier parts.
        evidence_limit = self._evidence_limit()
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
        evidence, broad_pack_evidence = await self._select_material(
            lookup, question, topic_id, evidence_limit, full_pack=full_pack, images=bool(images),
            broad=self._broad_pack_answers,
        )
        if asr_candidates:
            evidence = replace(evidence, query=_query_label(question))
        if not images:
            evidence = await self._research(question, evidence)
            if broad_pack_evidence:
                evidence = replace(evidence, hits=tuple(item for item in evidence.hits if item.source_kind == "WEB_PUBLIC"))
        candidates = self.library.fixed_candidates(
            question, limit=self.pack.fixed_candidate_limit, topic_project_id=topic_id or None,
        )
        route_ids = self.library.fixed_route_ids(question, topic_project_id=topic_id or None)
        material = self.retriever.full_topic_material(topic_id) if topic_id else ""
        precise_hint = "" if images else hint.strip()
        if freeze_spoken_context is not None:
            frozen = freeze_spoken_context()
            transcripts, summary = await frozen if inspect.isawaitable(frozen) else frozen
            speech = self._spoken_context(scope, logical, transcripts, summary)
        return AnswerRequest(
            question, evidence, UUID(scope.session_id), project_id=scope.project_id,
            pack_epoch=scope.pack_epoch, question_id=logical.question_id,
            question_revision=logical.revision, answer_preferences=answer_preferences or self.preferences,
            answer_language=_answer_language(question), answer_scope=classify_answer_scope(question),
            route_mode="FULL", response_policy="LOCAL_THEN_DEEPSEEK",
            fixed_answer_catalog=self._catalog,
            fixed_answer_catalog_snapshot=self._catalog_snapshot,
            fixed_candidate_ids=tuple(item.entry_id for item in candidates),
            fixed_route_eligible_ids=tuple(route_ids),
            fixed_candidate_mode="ALLOW_CANDIDATES" if candidates else "FORBID",
            asr_correction_mode="ALLOW_CANDIDATES" if asr_candidates else "FORBID",
            asr_correction_candidates=asr_candidates,
            interview_context=(self.retriever.anchor_for_topic(topic_id) if topic_id else self.retriever.anchor),
            user_hint=precise_hint, human_precise_hint=precise_hint,
            hint_source="manual" if precise_hint else "",
            manual_topic_id=topic_id, manual_topic_label=self._topics.get(topic_id, ""),
            manual_topic_mode="FORCE" if topic_id else "NONE", forced_topic_material=material,
            image_attachments=images, screenshot_context=speech if images else (),
            recent_spoken_context=speech, spoken_context_summary=summary,
            strict_unverified_personal_facts=self.strict_unverified_personal_facts,
            full_pack_material=self.pack.text if full_pack else "",
            broad_pack_evidence=broad_pack_evidence,
            literal_answer_body=True,
            retrieval_confidence=evidence.confidence, topic_anchors=evidence.topic_anchors)
