"""Use optional local passage embeddings while keeping pack and topic owners."""

import logging
import re
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from ..domain import RetrievalBundle
from .context_retriever import (
    _PERSONAL_QUERY_RE,
    _QUERY_STOP_TERMS,
    DEFAULT_COMPOUND_EVIDENCE_LIMIT,
    ContextPackRetriever,
    _check_retrieval_cancelled,
    _query_label,
    _run_retrieval,
    _weighted_terms,
)
from .passage_lexical import PassageLexicalField
from .context_semantic_candidates import ContextSemanticCandidateAdapter
from .passage_index import (
    PassageIndex,
    gte_asset_directory,
    gte_encoder,
    imported_index_path,
    index_path,
    passage_title,
)
from .passage_nomination import _REQUEST, PRESERVED_NOMINATION_PREFIX, nominate, nomination_views
from .question_intents import (
    _NEGATION, _PAST_QUESTION_REPORT, _QUOTED_WORDS,
    is_personal_intro_title, late_unpunctuated_retrieval_view, requests_personal_intro_material,
)

PASSAGE_MODE = "PASSAGE"
PRIMARY_PASSAGE_LIMIT = 32
PASSAGE_LIMIT = 48
_LATE_QUESTION_MIN_CHARS = 200
_MAX_PASSAGE_QUERY_LENGTH = 4096
_MINIMUM_SUPPORT = 0.60
_SEMANTIC_ONLY_SUPPORT = 0.62
_EXTRA_PASSAGE_MARGIN = 0.08
_FILLER = re.compile(r"^(?:嗯|呃|啊|well)[，,。\s]+", re.I)
_PIVOT_PREFIX_FILLER = re.compile(
    r"^(?:(?:[嗯呃额哦啊]+|好[的了]?|行|对|那么|那好|就是说|怎么说呢|well|uh+|um+|ok(?:ay)?|right)"
    r"[，、。,.!！\s]+)+", re.I,
)
# A speaker can explicitly mark the end of their preamble. Earlier questions,
# conditions and references still belong to the complete interview prompt.
_QUESTION_PIVOT = re.compile(
    r"(?:^|[，。；,.;]\s*)(?:(?:我?(?:真正|实际|主要|这次|现在|接下来)|我)想问的是|"
    r"我的问题是|回到(?:这个)?问题|说回正题|my question is|what I(?: really)? want to know is)"
    r"[，、：:,\s]*", re.I,
)
_RETAIN_PREAMBLE = re.compile(
    r"[?？]|请问|请(?:说|讲|介绍|比较|解释|回答|分析)|能否|能不能|先.{0,24}(?:谈|讲|说|介绍|回答)|"
    r"为什么|怎么|如何|什么|哪些|前提|假如|假设|如果|只有|已知|给定|当.{1,48}时|注意|"
    r"\b(?:and|also|suppose|assume|if|why|how|explain|compare|tell me)\b", re.I,
)
_FOCUS_REFERENCE = re.compile(
    r"^(?:它|这些|这个|这种|这项|这么|该|上述|前面|刚才|同样|这两|两者|"
    r"\b(?:(?:does|did|can|could|will|would|is|was|are|were)\s+)?(?:it|this|that|these|those|the same)\b)", re.I,
)
_SUFFIX = re.compile(r"[，,]\s*(?:请你说一下|could you walk me through that)[。？?]?$", re.I)
_CLAUSE = re.compile(r"[?!？！；;]+\s*|[，,]\s*(?=另外|再问|顺便问|最后|还想问)|\b(?:also|and separately)\b", re.I)
_CONTEXTUAL_TAIL = re.compile(
    r"^(?:(?:另外|再问|顺便问|最后|还想问)[，,\s]*)?"
    r"(?:怎么|如何|怎样)(?:(?:结合|根据|按照?|考虑)[^，,。！？?；;]{1,36})?"
    r"(?:取舍|权衡|决定|判断|对比|比较|验证|测试|实现|处理|调整|设计|选择|做)"
    r"(?:的|呢|吗)?$"
)
_SENTENCE_END = re.compile(r"[。!！\n]|\.(?=\s)")
_PRECEDING_SENTENCE_END = re.compile(r"[。！!？?；;\n]|\.(?=\s|$)")
_OPENING_PREMISE = re.compile(r"^\s*(?:假设|假如|已知|给定|assume\b|suppose\b|given\b)", re.I)
_EXPLICIT_CANDIDATE_OWNER = re.compile(r"候选人(?:本人|自己|自身|个人|的)")
_LOG = logging.getLogger(__name__)


def _spoken_query_focus(query: str) -> str:
    """Find a retrieval-only view of the question after a marked preamble."""
    trimmed = _PIVOT_PREFIX_FILLER.sub("", query).strip()
    pivot = _QUESTION_PIVOT.search(trimmed)
    if pivot is None:
        return query
    focus = trimmed[pivot.end():].strip()
    if (len(focus) < 6 or _RETAIN_PREAMBLE.search(trimmed[:pivot.start()])
            or _FOCUS_REFERENCE.match(focus)):
        return query
    return focus


def _trailing_request(query: str) -> str:
    """Take a bounded late question after a sentence boundary."""
    suffix = query[-256:]
    for boundary in _SENTENCE_END.finditer(suffix):
        tail = suffix[boundary.end():].strip()
        if len(tail) < 12:
            break
        closing = _SENTENCE_END.search(tail)
        first = tail[:closing.start()] if closing else tail
        if (("?" in first or "？" in first or _REQUEST.search(first))
                and not _FOCUS_REFERENCE.match(first)):
            return tail
    return ""


def _contextual_late_request(focus: str, late: str) -> str:
    """Keep the setup sentence next to a late request in the ranking view."""
    head, _, _ = focus.rpartition(late)
    boundaries = list(_PRECEDING_SENTENCE_END.finditer(head))
    if boundaries and boundaries[-1].end() == len(head.rstrip()):
        boundaries.pop()
    start = boundaries[-1].end() if boundaries else max(0, len(head) - 140)
    if 4 <= len(head[start:].strip()) <= 140:
        return focus[start:].strip()
    return late


def _keep_trailing_tokens(views: tuple[str, ...]) -> bool:
    long_views = tuple(view for view in views if len(view) >= _LATE_QUESTION_MIN_CHARS)
    return bool(long_views) and not any(
        _PRECEDING_SENTENCE_END.search(view[:_LATE_QUESTION_MIN_CHARS])
        or _QUESTION_PIVOT.search(view)
        or _OPENING_PREMISE.match(view)
        for view in long_views
    )


@dataclass
class _ViewScores:
    body: np.ndarray
    title: np.ndarray
    heading: np.ndarray
    semantic: np.ndarray
    lexical: np.ndarray

    def relevance(self):
        return 0.92 * self.semantic + 0.08 * self.lexical


class PassageRetriever(ContextPackRetriever):
    """Rank real local text and author-provided alternatives in the same corpus."""

    def __init__(self, prepared, assets: Path, index_file: Path):
        super().__init__(prepared.context, semantic_candidates=ContextSemanticCandidateAdapter.from_prepared(prepared))
        with index_file.open("rb") as stream:
            self.passage_index = PassageIndex.load(
                stream, epoch=prepared.pack_epoch, evidence_ids=tuple(item.evidence_id for item in self._chunks),
            )
        self.encoder = gte_encoder(assets)
        if index_file == imported_index_path(prepared):
            self.passage_index = self.passage_index.with_imported_aliases(
                self._chunks, prepared.answer_library, self.encoder,
            )
        self._acronyms = tuple(
            (re.compile(r"(?<![A-Za-z0-9])" + r"\s*".join(term) + r"(?![A-Za-z0-9])", re.I),
             term.upper())
            for term in self._pack_anchors if re.fullmatch(r"[a-z][a-z0-9]{1,5}", term)
        )
        verified_entry_ids = {
            entry.entry_id for entry in prepared.answer_library._entries()
            if entry.fact_level in {"confirmed_experience", "partially_confirmed_experience"}
        }
        confirmed = set(self.verified_profile_evidence_ids())
        confirmed.update(
            evidence_id for entry_id in verified_entry_ids
            for evidence_id in self.semantic_mapping.get(entry_id, ())
        )
        self._confirmed_sources = np.array([item.evidence_id in confirmed for item in self._chunks], dtype=np.bool_)
        titled_intro = tuple(item for item in self._chunks if is_personal_intro_title(passage_title(item)))
        self._intro_sources = titled_intro or tuple(item for _, item in self._core_fallback(question="自我介绍"))

    def with_intro_sources(self, question: str, evidence: RetrievalBundle, limit: int) -> RetrievalBundle:
        """Include a few verified same-pack opening excerpts after the leading facts."""
        if not self._intro_sources or self._is_hard_negative(question) or not requests_personal_intro_material(question):
            return evidence
        known = {self._fact_keys[item.evidence_id] for item in evidence.hits}
        additional = []
        for item in self._intro_sources:
            fact = self._fact_keys[item.evidence_id]
            if fact not in known:
                additional.append(item)
                known.add(fact)
            if len(additional) == 2:
                break
        if not additional:
            return evidence
        hits = (*evidence.hits[:12], *additional, *evidence.hits[12:])[:limit]
        return replace(evidence, hits=hits)

    @cached_property
    def _lexical_fields(self):
        return (
            PassageLexicalField((item.text for item in self._chunks), length_weight=0.65),
            PassageLexicalField((passage_title(item) for item in self._chunks), length_weight=0.25),
        )

    async def with_supplemental_sources(self, question, parts, evidence, limit):
        """Supplement an admitted question before ordinary and wide selection diverge."""
        if evidence.retrieval_mode != PASSAGE_MODE or not evidence.hits or self._is_hard_negative(question):
            return evidence
        views = tuple(dict.fromkeys(part for part in (parts or (question,)) if 6 <= len(part) <= 500))[:4]
        if views:
            evidence = await _run_retrieval(self._with_lexical_sources, views, evidence, limit)
        tail = late_unpunctuated_retrieval_view(_spoken_query_focus(question))
        return await self._with_late_question_sources(tail, evidence, limit) if tail else evidence

    async def _with_late_question_sources(self, tail, evidence, limit):
        short = (await self.retrieve_many(tail[-60:], limit=4)).hits[:3]
        long = (await self.retrieve_many(tail[-108:], limit=4)).hits[:3]
        short_order = tuple(self._fact_keys[hit.evidence_id] for hit in short)
        long_order = tuple(self._fact_keys[hit.evidence_id] for hit in long)
        short_ranks = {fact: short_order.index(fact) for fact in short_order}
        long_ranks = {fact: long_order.index(fact) for fact in long_order}
        common = tuple(hit for hit in short if self._fact_keys[hit.evidence_id] in long_ranks)
        known = {self._fact_keys[hit.evidence_id] for hit in evidence.hits}
        additions = []
        for hit in (*common, *long, *short):
            key = self._fact_keys[hit.evidence_id]
            if key not in known:
                additions.append(hit)
                known.add(key)
                if len(additions) == 2:
                    break
        hits = evidence.hits
        if additions:
            hits = (*hits[:16], *additions, *hits[16:])[:limit]
        admitted = {self._fact_keys[hit.evidence_id]: hit for hit in hits}
        preferred = min(short_ranks.keys() & long_ranks.keys() & admitted.keys(),
                        key=lambda fact: (short_ranks[fact] + long_ranks[fact], long_ranks[fact]),
                        default=None)
        if preferred is not None:
            lead = admitted[preferred]
            # Reuse the admitted excerpt, since the two views may match
            # different excerpts that express the same fact.
            hits = (lead, *(hit for hit in hits if hit is not lead))
        return replace(evidence, hits=hits) if hits != evidence.hits else evidence

    def _with_lexical_sources(self, views, evidence, limit):
        body_index, title_index = self._lexical_fields
        chosen = {self._fact_keys[item.evidence_id] for item in evidence.hits}
        additions = []
        for part in views:
            _check_retrieval_cancelled()
            terms = _weighted_terms(part)
            body = body_index.score(terms)
            title = title_index.score(terms)
            combined = body + 1.1 * title
            best = float(combined.max())
            if best <= 0 or not body.any() or not title.any():
                continue
            corroborated = (body >= 0.7 * body.max()) & (title >= 0.5 * title.max())
            for ordinal in np.argsort(-combined, kind="stable")[:3]:
                if combined[ordinal] < best * 0.8:
                    break
                item = self._chunks[ordinal]
                key = self._fact_keys[item.evidence_id]
                if corroborated[ordinal] and key not in chosen:
                    additions.append(replace(item, score=float(combined[ordinal] / best)))
                    chosen.add(key)
                    break
            if len(additions) == 2:
                break
        if not additions:
            return evidence
        return replace(evidence, hits=(*evidence.hits[:16], *additions, *evidence.hits[16:])[:limit])

    def _local_forms(self, text, late_question=""):
        question = _SUFFIX.sub("", _FILLER.sub("", text.strip()))
        for pattern, canonical in self._acronyms:
            question = pattern.sub(canonical, question)
        for spoken, equivalents in self._reviewed_equivalents:
            if len(equivalents) == 1:
                question = question.replace(spoken, equivalents[0])
        parts = tuple(part.strip("。 ，,\t") for part in _CLAUSE.split(question))
        # ASR can insert a question mark before a follow-up that omits its
        # object. Keep that object's preceding clause in the derived view.
        clauses = (
            f"{parts[index - 1]}。{part}" if index and _CONTEXTUAL_TAIL.fullmatch(part) else part
            for index, part in enumerate(parts[:6]) if len(part) >= 6
        )
        views = tuple(dict.fromkeys((question, *clauses)))
        if not late_question or late_question in views:
            return views
        head, _, _ = text.rpartition(late_question)
        if _RETAIN_PREAMBLE.search(head):
            return (views[0], late_question, *views[1:])
        return (late_question, *views)

    def _specific_terms(self, query):
        count = len(self._chunks)
        signal = np.zeros(count, dtype=np.float32)
        weight_sum = 0.0
        for term, weight in _weighted_terms(query):
            if term in _QUERY_STOP_TERMS:
                continue
            rows = self._inverted.get(term)
            rarity = np.log1p(count / (len(rows) if rows else 3))
            if rows:
                signal[list(rows)] += rarity * weight
            weight_sum += rarity * weight
        return signal / max(1.0, weight_sum)

    def _half_pack_order(self, query):
        focus = _spoken_query_focus(query)
        if len(focus) > _MAX_PASSAGE_QUERY_LENGTH:
            yield from super()._half_pack_order(query)
            return
        views = self._local_forms(focus)
        if len(focus) >= _LATE_QUESTION_MIN_CHARS and (late := _trailing_request(focus)) and late not in views:
            context = _contextual_late_request(focus, late)
            views = tuple(dict.fromkeys((*views, late, context)))
        ranked = self._score_forms(views).relevance().max(axis=0)
        for index in np.argsort(-ranked, kind="stable"):
            yield self._chunks[index]

    def _retrieve_many_sync(self, normalized, limit, topic_project_id=None):
        bundle = self._retrieve_passages(normalized, limit, topic_project_id)
        if not bundle.hits or topic_project_id is not None or len(normalized) < _LATE_QUESTION_MIN_CHARS:
            return bundle
        focus = _spoken_query_focus(normalized)
        if (not _LATE_QUESTION_MIN_CHARS <= len(focus) <= _MAX_PASSAGE_QUERY_LENGTH
                or self._is_hard_negative(normalized)):
            return bundle
        late = _trailing_request(focus)
        if not late or late in self._local_forms(focus):
            return bundle
        ranked = self._retrieve_passages(normalized, limit, late_question=late)
        # The complete question owns admission. A late view may improve the
        # ranking, but a weaker result must keep the original evidence.
        return replace(bundle, hits=ranked.hits) if len(ranked.hits) >= len(bundle.hits) else bundle

    def _retrieve_passages(self, normalized, limit, topic_project_id=None, *, late_question=""):
        if topic_project_id is not None or not self._chunks or self._is_hard_negative(normalized):
            return super()._retrieve_many_sync(normalized, min(limit, DEFAULT_COMPOUND_EVIDENCE_LIMIT), topic_project_id)
        focus = _spoken_query_focus(normalized)
        if len(focus) > _MAX_PASSAGE_QUERY_LENGTH:
            bundle = super()._retrieve_many_sync(normalized, min(limit, DEFAULT_COMPOUND_EVIDENCE_LIMIT))
            return self._supplement_long_question(bundle, focus, limit)
        if _PERSONAL_QUERY_RE.search(focus):
            fallback = super()._retrieve_many_sync(focus, min(limit, DEFAULT_COMPOUND_EVIDENCE_LIMIT))
            # “候选人” can name a role in a procedure. If the profile route
            # is empty and there is no explicit ownership, try normal retrieval.
            if (fallback.hits or _EXPLICIT_CANDIDATE_OWNER.search(focus)
                    or any(match.group() != "候选人" for match in _PERSONAL_QUERY_RE.finditer(focus))):
                bundle = replace(fallback, query=_query_label(normalized))
                return self._nominate(bundle, focus, limit, late_question=late_question)

        baseline_views = self._local_forms(focus, late_question)
        scores = self._score_forms(baseline_views)
        support = float(scores.semantic.max())
        if support < _MINIMUM_SUPPORT:
            return RetrievalBundle(_query_label(normalized), (), False)
        anchors = self._topic_anchors(focus)
        # A near-threshold semantic match alone can attach a full pack excerpt
        # to a public question. Corroboration must hold for the same passage.
        if (support < _SEMANTIC_ONLY_SUPPORT and not anchors
                and not np.any((scores.semantic >= _MINIMUM_SUPPORT) & (scores.lexical > 0.0))):
            return self._agreed_passage(normalized, scores)
        hits = self._primary_hits(scores.relevance(), scores.semantic, limit)
        bundle = RetrievalBundle(_query_label(normalized), hits,
                                 support >= 0.64 or bool(anchors), min(support, 1.0), anchors, PASSAGE_MODE)
        # Both rankings should use the same scoped question. Reintroducing a
        # discarded preamble here can change the evidence and repeat inference.
        bundle = self._nominate(bundle, focus, limit, baseline_views, scores)
        return self._with_body_sources(bundle, scores, limit)

    def _agreed_passage(self, question, scores):
        """Allow one narrow paraphrase match when body and combined scores agree."""
        combined = scores.semantic.max(axis=0)
        body = scores.body.max(axis=0)
        if combined.size >= 2:
            lead, next_lead = np.argsort(-combined, kind="stable")[:2]
            body_lead, next_body = np.argsort(-body, kind="stable")[:2]
            combined_gap = combined[lead] - combined[next_lead]
            body_gap = body[body_lead] - body[next_body]
            regular_match = body[lead] >= 0.625 and combined_gap >= 0.010 and body_gap >= 0.015
            # A weaker absolute score is useful only when both rankings
            # isolate the same passage well ahead of their alternatives.
            isolated_match = body[lead] >= 0.615 and min(combined_gap, body_gap) >= 0.04
            if lead == body_lead and (regular_match or isolated_match):
                value = float(combined[lead])
                hit = replace(self._chunks[lead], score=value)
                return RetrievalBundle(_query_label(question), (hit,), False, value, (), PASSAGE_MODE)
        return RetrievalBundle(_query_label(question), (), False)

    def _with_body_sources(self, bundle, scores, limit):
        """Reserve evidence whose body is more specific than its section heading."""
        if limit <= 16 and len(bundle.hits) == limit:
            return bundle
        gap = scores.body - scores.heading
        relevance = scores.body + 0.4 * gap
        known = {self._fact_keys[item.evidence_id] for item in bundle.hits[:16]}
        additions = []
        for row, index in enumerate(relevance[:6].argmax(axis=1)):
            if scores.body[row, index] < 0.66 or gap[row, index] < 0.10:
                continue
            item = self._chunks[index]
            key = self._fact_keys[item.evidence_id]
            if key not in known:
                additions.append(replace(item, score=float(scores.semantic[row, index])))
                known.add(key)
                if len(additions) == 2:
                    break
        if not additions:
            return bundle
        remaining = tuple(item for item in bundle.hits[16:] if self._fact_keys[item.evidence_id] not in known)
        return replace(bundle, hits=(*bundle.hits[:16], *additions, *remaining)[:limit])

    def _supplement_long_question(self, bundle, focus, limit):
        # The original evidence can carry earlier scenarios or prerequisites.
        # Use any remaining places for the late request, in the same pack.
        remaining = limit - len(bundle.hits)
        if remaining <= 0 or not (tail := _trailing_request(focus)):
            return bundle
        # Keep an explicit early question and its own premise in the same
        # retrieval view. A quoted or reported question is only context.
        prefix = _PIVOT_PREFIX_FILLER.sub("", focus[:256]).strip()
        visible = _QUOTED_WORDS.sub(lambda match: " " * len(match[0]), prefix)
        first = re.search(r"[？?]", visible)
        if first and not (_NEGATION.match(visible) or _PAST_QUESTION_REPORT.match(visible)):
            tail = f"{prefix[:first.end()]}。{tail}"
        late = self._retrieve_many_sync(tail, min(remaining, 6) if bundle.hits else remaining)
        if not late.hits:
            return bundle
        if not bundle.hits:
            return replace(late, query=bundle.query)
        hits = {self._fact_keys[item.evidence_id]: item for item in bundle.hits}
        for item in late.hits:
            hits.setdefault(self._fact_keys[item.evidence_id], item)
        return replace(bundle, hits=tuple(hits.values()))

    def _score_forms(self, views):
        _check_retrieval_cancelled()
        embeddings = (self.encoder.encode(views, keep_tail=True) if _keep_trailing_tokens(views)
                      else self.encoder.encode(views))
        body, title, heading = self.passage_index.score_components(embeddings)
        _check_retrieval_cancelled()
        semantic = 0.65 * body + 0.35 * heading
        lexical = np.vstack([self._specific_terms(view) for view in views])
        return _ViewScores(body, title, heading, semantic, lexical)

    def _nominate(self, bundle, question, limit, original_views=(), scores=None, *, late_question=""):
        # Both base routes return unique facts, capped at the requested limit.
        # Nomination can only append after the preserved prefix.
        if not bundle.hits or len(bundle.hits) == limit <= PRESERVED_NOMINATION_PREFIX:
            return bundle
        rank_views, personal = nomination_views(
            question, original_views or self._local_forms(question, late_question), self._topic_anchors,
        )
        if rank_views != original_views:
            # A different quantized ONNX batch shape can change the original
            # ranking, even when individual query strings are unchanged.
            scores = self._score_forms(rank_views)
        return nominate(bundle, limit, self._chunks, self._fact_keys, self._confirmed_sources,
                        personal, scores.body, scores.title, scores.heading, scores.relevance(), scores.lexical)

    def _primary_hits(self, ranked, scores, limit):
        leads = np.argsort(-ranked, axis=1, kind="stable")[:, :3].ravel().tolist()
        merged = ranked.max(axis=0)
        order = dict.fromkeys((*leads, *np.argsort(-merged, kind="stable").tolist()))
        # Keep the proven primary ranking. Use spare budget for evidence close
        # to the strongest match for at least one question clause.
        minimum_extra = np.maximum(scores.max(axis=1, keepdims=True) - _EXTRA_PASSAGE_MARGIN, _MINIMUM_SUPPORT)
        eligible_extra = (scores >= minimum_extra).any(axis=0)
        maximum = min(limit, PASSAGE_LIMIT)
        winners = {}
        for ordinal in order:
            if len(winners) >= PRIMARY_PASSAGE_LIMIT and not eligible_extra[ordinal]:
                continue
            item = self._chunks[ordinal]
            fact = self._fact_keys[item.evidence_id]
            winners.setdefault(fact, replace(item, score=float(merged[ordinal])))
            if len(winners) == maximum:
                break
        return tuple(winners.values())


def prepared_passage_retriever(prepared, model_root: Path | None) -> PassageRetriever | None:
    if model_root is None:
        return None
    # A prebuilt index may include reviewed aliases in addition to the
    # author-provided aliases available during an ordinary import.
    files = (index_path(model_root, prepared.pack_epoch), imported_index_path(prepared))
    available = [file for file in files if file is not None and file.is_file()]
    assets = gte_asset_directory(model_root) if available else None
    if assets is not None:
        for file in available:
            try:
                return PassageRetriever(prepared, assets, file)
            except Exception as exc:
                _LOG.warning("Local passage index unavailable: %s", type(exc).__name__)
    return None
