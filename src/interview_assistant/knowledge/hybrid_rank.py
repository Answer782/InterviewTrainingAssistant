"""Refine the shared Qwen-led head using evidence both models already ranked."""

import re
from collections import Counter
from dataclasses import replace

from ..domain import Evidence, RetrievalBundle
from .passage_retriever import (
    PASSAGE_MODE,
    PRIMARY_PASSAGE_LIMIT,
    PassageRetriever,
    _spoken_query_focus,
)
from .question_intents import explicit_question_parts, requests_personal_intro_material
from .qwen_passage_ranker import _QUERY, _VIEW_BYTES, QwenQueryRanking

_CONSENSUS_HEAD = 8
_PROTECTED_MODES = frozenset({"MULTI_ANCHORED", "PERSONAL_CORE"})
_QUANTITY = re.compile(
    r"(?<![\w.+\-−])([+\-−]?\d+(?:\.\d+)?)\s*"
    r"([a-zA-ZµμΩ°]+(?:/[a-zA-ZµμΩ]+)?|[%％‰]|毫秒|秒|分钟|小时|天|人|元|万元|亿元|千克|公斤|米)"
    r"(?![a-zA-Z0-9])", re.ASCII,
)


def filter_unrelated_material(query: str, evidence: RetrievalBundle,
                              ranking: QwenQueryRanking | None) -> RetrievalBundle:
    """Withhold weak, unanchored ordinary matches only when both models have voted."""
    if (ranking is None or ranking.confidence >= 0.38 or evidence.confidence >= 0.70
            or evidence.retrieval_mode != PASSAGE_MODE or evidence.topic_anchors
            or not evidence.hits or requests_personal_intro_material(query) or explicit_question_parts(query)):
        return evidence
    return RetrievalBundle(evidence.query, (), False)


def merge_qwen_candidates(retriever: PassageRetriever, query: str, original: RetrievalBundle,
                          ranking: QwenQueryRanking | None, *,
                          clause_leads: tuple[Evidence, ...] = ()) -> tuple[RetrievalBundle, tuple[Evidence, ...]]:
    """Lead with Qwen's material and retain GTE's verified compound or personal evidence."""
    if ranking is None:
        return original, ()
    keys = retriever._fact_keys
    order = ranking.order
    gte_facts = {keys.get(item.evidence_id, item.evidence_id) for item in original.hits[:16]}
    shared = any(keys.get(item.evidence_id, item.evidence_id) in gte_facts for item in order[:4])
    # Distinguish silence from disagreement. With no GTE hit we can use a
    # bounded Qwen prefix, but a conflicting GTE ranking needs stronger proof.
    strong = ranking.confidence >= 0.46
    if not strong:
        threshold = 0.39 if shared else 0.42
        if (original.hits and not shared) or not ranking.confidence >= threshold:
            return original, ()
    lead = original.hits[:16] if original.retrieval_mode in _PROTECTED_MODES else ()
    if not lead and explicit_question_parts(query):
        lead = original.hits[:4]
    # Without GTE candidates the Qwen head is the entire ordinary selection.
    # Let it grow to a quarter of a large pack within the normal passage cap.
    head = 16
    if strong and not original.hits:
        head = min(PRIMARY_PASSAGE_LIMIT, max(16, len(order) // 4))
    facts = {}
    for item in (*lead, *order[:head], *original.hits):
        facts.setdefault(keys.get(item.evidence_id, item.evidence_id), item)
    combined = replace(original, hits=tuple(facts.values()))
    if not original.hits:
        return _section_order(retriever, original, combined, order, preserve=5 if strong else len(combined.hits))
    if not strong:
        # A weak model admitted only by corroboration may move a fact on
        # agreement, but cannot override a disagreement by weighted votes.
        return prioritize_shared_evidence(retriever, query, original, combined, order), order
    if original.retrieval_mode in _PROTECTED_MODES:
        return combined, order
    fused = _fuse(retriever, query, original, combined, ranking, clause_leads)
    return _section_order(retriever, original, fused, order)


_SECTION_BOUNDARY = re.compile(r"\s+[·>/]\s+|｜")


def _section_order(retriever, original, fused, order, *, preserve=5):
    """Recover related detail from a structured pack without expanding the evidence budget."""
    # The leading five votes include clause leads, exact quantities and owners.
    # Only redistribute the remaining places when sections have their own
    # summaries and several named subsections. A flat pack needs no expansion.
    if len(order) <= len(fused.hits) or len(fused.hits) <= 5:
        return fused, order
    window = order[:128]
    scopes = getattr(retriever, "_passage_scopes", {})
    if len({scopes.get(item.evidence_id) for item in (*window, *fused.hits)}) > 1:
        return fused, order
    paths = [(item.source_name, *_SECTION_BOUNDARY.split(item.location)) for item in window]
    counts = Counter(paths)
    children = {path for path in counts if path[:-1] in counts}
    if len(children) < 3:
        return fused, order

    def section(path):
        return path[:-1] if path in children else path

    # A broad section may occur many times. Let its strongest few matches
    # vote, then favour specific notes over repeated general headings.
    votes = Counter()
    for position, path in enumerate(paths[:8]):
        votes[section(path)] += 1 / (position + 1)
    winner = votes.most_common(1)[0][0]
    keys = retriever._fact_keys
    gte = {keys[item.evidence_id]: rank for rank, item in enumerate(original.hits)}
    first = {}
    scores = []
    size = len(window)
    for rank, (item, path) in enumerate(zip(window, paths, strict=True)):
        score = rank
        # Same-heading notes often describe a decision and its outcome.
        if path in children and counts[path] <= 4:
            score = 0.35 * rank + 0.65 * first.setdefault(path, rank)
        if (other := gte.get(keys[item.evidence_id])) is not None:
            score = 0.75 * score + 0.25 * other
        if path in children:
            score -= 0.4 * size
        if section(path) == winner:
            score -= 0.6 * size
        scores.append(score)
    # Retain verified GTE hits even when outside the bounded Qwen window.
    existing = {keys[item.evidence_id]: item for item in fused.hits}
    ranked = {keys[item.evidence_id]: item for item in fused.hits[:preserve]}
    window_keys = {keys[item.evidence_id] for item in window}
    ranked.update((key, item) for key, item in existing.items() if key not in window_keys)
    for index in sorted(range(size), key=scores.__getitem__):
        item = window[index]
        fact = keys[item.evidence_id]
        ranked.setdefault(fact, existing.get(fact, item))
    for item in order[size:]:
        ranked.setdefault(keys[item.evidence_id], item)
    result = tuple(ranked.values())
    return replace(fused, hits=result[:len(fused.hits)]), result


def _fuse(retriever, query, original, combined, ranking, clause_leads):
    """Fuse ranks by distinct fact, never by raw similarity across different encoders."""
    keys = retriever._fact_keys

    def fact(item):
        return keys.get(item.evidence_id, item.evidence_id)

    # Both similarities use different scales. Compare their distance from a
    # model-specific reference, with bounded influence even for very short queries.
    weight = min(0.90, max(0.45, 0.75 + (ranking.confidence - 0.55) - (original.confidence - 0.70)))
    votes = {}
    for share, items in ((weight, ranking.order), (1 - weight, original.hits)):
        seen = set()
        for item in items:
            key = fact(item)
            if key not in seen:
                votes[key] = votes.get(key, 0.0) + share * 4 / (4 + len(seen))
                seen.add(key)

    ownership = getattr(retriever, "_topic_ownership", None)
    owner = ownership.owner(query) if ownership is not None else None
    scopes = retriever._passage_scopes if isinstance(owner, str) else {}
    quantities = set(_QUANTITY.findall(query))

    def priority(item):
        score = votes[fact(item)]
        # Prefer a declared unique project over a different declared owner.
        # Unknown or shared material is still eligible. Values are compared
        # with sign, decimal point and case-sensitive unit, without conversion.
        if scopes and isinstance(scope := scopes.get(item.evidence_id), str):
            score += 0.25 if scope == owner else -0.25
        if quantities and not quantities.isdisjoint(_QUANTITY.findall(item.text)):
            score += 0.15
        return score

    ordered = sorted(combined.hits, key=priority, reverse=True)
    if clause_leads and len(ordered) > 5:
        # Reserve only missing clause leads inside the leading evidence window.
        # A weak clause cannot replace the strongest fact for the full question.
        leading = {fact(item) for item in clause_leads[:4]}
        leading.intersection_update(fact(item) for item in ordered)
        for item in ordered:
            leading.add(fact(item))
            if len(leading) >= 5:
                break
        ordered.sort(key=lambda item: fact(item) not in leading)
    return replace(combined, hits=tuple(ordered))


def prioritize_shared_evidence(
    retriever: PassageRetriever,
    query: str,
    original: RetrievalBundle,
    sequential: RetrievalBundle,
    qwen_order: tuple[Evidence, ...],
) -> RetrievalBundle:
    """Promote an adjacent fact only when both rankings prefer it."""
    if len(sequential.hits) < 2 or not original.hits or not qwen_order:
        return sequential

    protected_count = 16 if original.retrieval_mode in _PROTECTED_MODES else 0
    if len(_spoken_query_focus(query).encode("utf-8")) > _VIEW_BYTES - len(_QUERY):
        protected_count = max(protected_count, 4, 2 * len(explicit_question_parts(query)))
    protected = {item.evidence_id for item in original.hits[:protected_count]}
    prefix = list(sequential.hits[:_CONSENSUS_HEAD])
    movable = {item.evidence_id for item in prefix} - protected
    if len(movable) < 2:
        return sequential

    keys = retriever._fact_keys
    gte_by_fact: dict[tuple[str, str], int] = {}
    for rank, item in enumerate(original.hits):
        if (fact := keys.get(item.evidence_id)) is not None:
            gte_by_fact.setdefault(fact, rank)
    # Reuse the existing GTE leads. Computing a full-pack GTE rank here
    # would run the encoder again on a path also used by ordinary selection.
    gte_ranks = {key: gte_by_fact[fact] for key in movable
                 if (fact := keys.get(key)) in gte_by_fact}
    qwen_ranks = {item.evidence_id: rank for rank, item in enumerate(qwen_order)
                  if item.evidence_id in gte_ranks}
    for i in range(len(prefix) - 2, -1, -1):
        a, b = prefix[i].evidence_id, prefix[i + 1].evidence_id
        if (a in qwen_ranks and b in qwen_ranks and gte_ranks[b] < gte_ranks[a]
                and qwen_ranks[b] < qwen_ranks[a]):
            prefix[i], prefix[i + 1] = prefix[i + 1], prefix[i]
    head = tuple(prefix)
    if head == sequential.hits[:_CONSENSUS_HEAD]:
        return sequential
    return replace(sequential, hits=(*head, *sequential.hits[_CONSENSUS_HEAD:]))
