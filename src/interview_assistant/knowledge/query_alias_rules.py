"""Bounded, pack-local query aliases with explicit scope and ambiguity.

This module expands retrieval terms only. It never rewrites an ASR transcript,
authorizes a fixed card, or proves that a retained source answers the question.
The manifest and prepared pack epoch own the immutable rules; each evaluation
returns its own receipt instead of storing a mutable last-query result.
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from .topic_ownership import normalize_topic_spacing, topic_name_pattern

MAX_QUERY_ALIAS_RULES = 256
MAX_QUERY_ALIAS_TERMS = 32
MAX_QUERY_ALIAS_TERM_CHARACTERS = 128
MAX_QUERY_ALIAS_QUERY_CHARACTERS = 4096
_RULE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_TERM_FIELDS = (
    "canonical_terms", "query_forms", "require_any", "require_all",
    "reject_any", "ambiguous_forms",
    "clause_domain_any", "clause_conflicts_any",
)


@lru_cache(maxsize=512)
def _retrieval_pattern(term: str, whole_name: bool) -> re.Pattern[str] | None:
    if (whole_name or " " in normalize_topic_spacing(term)
            or term.isascii() and 2 <= len(term) <= 4 and term.isalnum()):
        return topic_name_pattern(term)
    return None


def contains_retrieval_term(text: str, term: str, *, whole_name: bool = False) -> bool:
    """Match reviewed phrases, names and acronyms without folding the text."""

    if not term:
        return False
    pattern = _retrieval_pattern(term, whole_name)
    return pattern.search(text) is not None if pattern is not None else term in text


def retrieval_term_edges(text: str, term: str, *, whole_name: bool = False) -> tuple[int, int] | None:
    """First match end and last match start for compound split screening."""
    if not term:
        return None
    pattern = _retrieval_pattern(term, whole_name)
    if pattern is not None:
        matches = pattern.finditer(text)
        first = next(matches, None)
        if first is None:
            return None
        last = deque(matches, maxlen=1)
        return first.end(), last[0].start() if last else first.start()
    start = text.find(term)
    return (start + len(term), text.rfind(term)) if start >= 0 else None


@dataclass(frozen=True, slots=True)
class QueryAliasRule:
    rule_id: str
    canonical_terms: tuple[str, ...]
    query_forms: tuple[str, ...]
    require_any: tuple[str, ...] = ()
    require_all: tuple[tuple[str, ...], ...] = ()
    reject_any: tuple[str, ...] = ()
    ambiguous_forms: tuple[str, ...] = ()
    clause_domain_any: tuple[str, ...] = ()
    clause_conflicts_any: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class QueryAliasDecision:
    rule_id: str
    status: str
    matched_forms: tuple[str, ...] = ()
    retained_terms: tuple[str, ...] = ()
    missing_terms: tuple[str, ...] = ()
    ambiguous_forms: tuple[str, ...] = ()
    matched_clause_domain: tuple[str, ...] = ()
    matched_clause_conflicts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class QueryAliasExpansion:
    anchors: tuple[str, ...]
    decisions: tuple[QueryAliasDecision, ...]
    status: str = "evaluated"


def _read_terms(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_QUERY_ALIAS_TERMS:
        raise ValueError("query alias rule terms must be bounded lists")
    values: list[str] = []
    for value in raw:
        if not isinstance(value, str) or len(value) > MAX_QUERY_ALIAS_TERM_CHARACTERS:
            raise ValueError("query alias rule term has invalid type or length")
        # Check before strip: a leading C1 separator or bidi control must not
        # disappear into an apparently valid alias during manifest loading.
        if any(unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
               for character in value):
            raise ValueError("query alias rule term contains controls or separators")
        term = value.strip().lower()
        if not term:
            raise ValueError("query alias rule term is empty")
        values.append(term)
    return tuple(dict.fromkeys(values))


def _read_all_groups(raw: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(raw, list) or len(raw) > MAX_QUERY_ALIAS_TERMS:
        raise ValueError("query alias rule all-conditions must be a bounded list")
    groups: list[tuple[str, ...]] = []
    total = 0
    for value in raw:
        group = _read_terms([value] if isinstance(value, str) else value)
        if not group:
            raise ValueError("query alias rule all-condition groups cannot be empty")
        total += len(group)
        if total > MAX_QUERY_ALIAS_TERMS:
            raise ValueError("query alias rule all-condition terms exceed the bound")
        groups.append(group)
    return tuple(groups)


def parse_query_alias_rules(raw: object) -> tuple[QueryAliasRule, ...]:
    """Reject malformed optional declarations rather than partly widening scope."""

    if not isinstance(raw, list) or len(raw) > MAX_QUERY_ALIAS_RULES:
        raise ValueError("query alias rules must be a bounded list")
    rules: list[QueryAliasRule] = []
    seen_ids: set[str] = set()
    allowed_keys = {"rule_id", *_TERM_FIELDS}
    for value in raw:
        if not isinstance(value, dict) or set(value) - allowed_keys:
            raise ValueError("query alias rule has invalid or unknown fields")
        rule_id = value.get("rule_id")
        if not isinstance(rule_id, str) or not _RULE_ID_RE.fullmatch(rule_id):
            raise ValueError("query alias rule ID is invalid")
        if rule_id in seen_ids:
            raise ValueError("query alias rule IDs must be unique")
        terms = {
            field: (_read_all_groups(value.get(field, [])) if field == "require_all"
                    else _read_terms(value.get(field, [])))
            for field in _TERM_FIELDS
        }
        if not terms["canonical_terms"] or not terms["query_forms"]:
            raise ValueError("query alias rule needs canonical and query terms")
        if not terms["require_any"] and not terms["require_all"]:
            raise ValueError("query alias rule needs an explicit scope condition")
        if not set(terms["ambiguous_forms"]).issubset(terms["query_forms"]):
            raise ValueError("ambiguous forms must be declared query forms")
        if bool(terms["clause_domain_any"]) != bool(terms["clause_conflicts_any"]):
            raise ValueError("clause domain and conflict terms must be declared together")
        if set(terms["clause_domain_any"]) & set(terms["clause_conflicts_any"]):
            raise ValueError("clause domain and conflict terms must be disjoint")
        rules.append(QueryAliasRule(rule_id=rule_id, **terms))
        seen_ids.add(rule_id)
    return tuple(rules)


def evaluate_query_alias_rules(
    rules: tuple[QueryAliasRule, ...],
    clause: str,
    *,
    original_query: str,
    pack_lower: str,
    available_canonicals: frozenset[str] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    term_matches: Callable[[str, str], bool] = contains_retrieval_term,
) -> QueryAliasExpansion:
    """Match a clause, with all scope conditions checked against the whole query.

    A later clause may supply the scope for an earlier spoken alias. Neither
    an unavailable canonical term nor an oversized query gets invented source
    evidence. Ambiguous forms retain all declared, current-pack alternatives;
    their receipt remains explicit and is not a claim of semantic correctness.
    """

    if (len(clause) > MAX_QUERY_ALIAS_QUERY_CHARACTERS
            or len(original_query) > MAX_QUERY_ALIAS_QUERY_CHARACTERS):
        return QueryAliasExpansion((), (), "query_over_limit")
    query = clause.lower()
    scope = original_query.lower()
    anchors: list[str] = []
    decisions: list[QueryAliasDecision] = []
    for rule in rules:
        if check_cancelled is not None:
            check_cancelled()
        matched = tuple(term for term in rule.query_forms if term_matches(query, term))
        # Unmatched rules provide no information and need no per-query record.
        if not matched:
            continue
        if any(term_matches(scope, term) for term in rule.reject_any):
            decisions.append(QueryAliasDecision(rule.rule_id, "rejected_context", matched))
            continue
        if (rule.require_any and not any(
            term_matches(scope, term) for term in rule.require_any
        )) or not all(
            any(term_matches(scope, term) for term in group) for group in rule.require_all
        ):
            decisions.append(QueryAliasDecision(rule.rule_id, "scope_not_met", matched))
            continue
        own_domain = tuple(term for term in rule.clause_domain_any
                           if term_matches(query, term))
        conflicting_domain = tuple(term for term in rule.clause_conflicts_any
                                   if term_matches(query, term))
        # A relative follow-up can inherit whole-question scope, but an
        # explicitly different clause cannot. Inspecting the whole question
        # for this veto would wrongly discard real multi-topic questions.
        if conflicting_domain and not own_domain:
            decisions.append(QueryAliasDecision(
                rule.rule_id, "clause_domain_conflict", matched,
                matched_clause_conflicts=conflicting_domain,
            ))
            continue
        retained = tuple(term for term in rule.canonical_terms if (
            term_matches(pack_lower, term)
            if available_canonicals is None else term in available_canonicals
        ))
        missing = tuple(term for term in rule.canonical_terms if term not in retained)
        ambiguous = tuple(term for term in matched if term in rule.ambiguous_forms)
        status = (
            "canonical_missing" if not retained else "ambiguous_retained" if ambiguous else "applied"
        )
        decisions.append(QueryAliasDecision(
            rule.rule_id, status, matched, retained, missing, ambiguous,
            own_domain, conflicting_domain,
        ))
        anchors.extend(retained)
    return QueryAliasExpansion(tuple(dict.fromkeys(anchors)), tuple(decisions))
