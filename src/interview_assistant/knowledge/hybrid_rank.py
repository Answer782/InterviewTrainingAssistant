"""Refine the shared Qwen-led head using evidence both models already ranked."""

from dataclasses import replace

from ..domain import Evidence, RetrievalBundle
from .passage_retriever import PassageRetriever, _spoken_query_focus
from .question_intents import explicit_question_parts
from .qwen_passage_ranker import QwenQueryRanking, _QUERY, _VIEW_BYTES

_CONSENSUS_HEAD = 8
_PROTECTED_MODES = frozenset({"MULTI_ANCHORED", "PERSONAL_CORE"})


def merge_qwen_candidates(retriever: PassageRetriever, query: str, original: RetrievalBundle,
                          ranking: QwenQueryRanking | None) -> tuple[RetrievalBundle, tuple[Evidence, ...]]:
    """Lead with Qwen's material and retain GTE's verified compound or personal evidence."""
    if ranking is None:
        return original, ()
    keys = retriever._fact_keys
    order = ranking.order
    gte_facts = {keys.get(item.evidence_id, item.evidence_id) for item in original.hits[:16]}
    shared = any(keys.get(item.evidence_id, item.evidence_id) in gte_facts for item in order[:4])
    # Weak Qwen near-matches need corroboration on the same fact. An otherwise
    # empty GTE list can still receive strong same-pack Qwen evidence.
    if ranking.confidence < 0.46 and not (shared and ranking.confidence >= 0.39):
        return original, ()
    lead = original.hits[:16] if original.retrieval_mode in _PROTECTED_MODES else ()
    if not lead and explicit_question_parts(query):
        lead = original.hits[:4]
    facts = {}
    for item in (*lead, *order[:16], *original.hits):
        facts.setdefault(keys.get(item.evidence_id, item.evidence_id), item)
    combined = replace(original, hits=tuple(facts.values()))
    return prioritize_shared_evidence(retriever, query, original, combined, order), order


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
