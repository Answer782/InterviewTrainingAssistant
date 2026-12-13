"""Bounded local review of an already authenticated fact ledger, without rewriting claims."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations_with_replacement
from unicodedata import normalize


FACT_KINDS = {
    "independent": "本人独立完成", "lead": "本人主要负责", "participant": "本人参与",
    "team": "团队整体成果", "theory": "课程及理论知识", "background": "一般背景资料",
    "conditional": "有条件或有时间范围的实验结论", "unverified": "尚未核实的信息",
}
_REVIEW_STATES = {"open", "needs_review", "pending", "conflict", "unresolved", "待确认", "待核实", "有冲突"}
_RESOLVED = {"clear", "none", "resolved", "closed", "已解决", "已确认", "无冲突"}
_ROLES = {
    "independent": ("本人独立完成", "我独立完成", "由我独立完成", "独立完成"),
    "lead": ("本人主要负责", "我主要负责", "本人主责", "由我主导"),
    "participant": ("本人仅参与", "我仅参与", "本人参与", "我参与"),
    "team": ("团队整体完成", "由团队完成", "团队完成", "团队成果"),
}
_AMOUNT = re.compile(r"(?<![\w.])[-+]?\d{1,20}(?:\.\d{1,15})?(?![\d.])", re.ASCII)
_NUMBER = re.compile(r"[-+]?\d{1,20}(?:\.\d{1,15})?")
_MAX_WARNINGS = 32


def _field(value, limit=160):
    if not isinstance(value, str) or len(value) > limit:
        return ""
    return " ".join(normalize("NFKC", value).split())


def _id(value):
    # Reports contain short references, never an excerpt, a source path or a full ledger row.
    return _field(value, 128) or "未标明编号"


def _legacy_role(text):
    for kind, prefixes in _ROLES.items():
        for prefix in prefixes:
            if text.startswith(prefix):
                return kind, text[len(prefix):].strip("了 :。.")
    return "", ""


def _measurement(fact, text, subject):
    metric = _field(fact.get("metric"))
    value = fact.get("value")
    unit = _field(fact.get("unit"), 40)
    if metric and subject and type(value) in (str, int, float):
        raw = _field(str(value), 40)
        if _NUMBER.fullmatch(raw):
            return (subject, metric, unit), Decimal(raw)
    # For unlabelled legacy facts compare only identical wording around a single
    # quantity. Never pair dates, version strings, ranges or arbitrary near matches.
    if not text or len(text) > 240:
        return None
    numbers = _AMOUNT.findall(text)
    if len(numbers) == 1:
        before, _, after = text.partition(numbers[0])
        before, after = before.rstrip(), after.strip(" 。.")
        if before and (after or metric) and not before.lower().endswith(("版本", "日期", "编号")):
            return (subject, metric or before, unit or after), Decimal(numbers[0])
    return None


@dataclass(frozen=True, slots=True)
class FactReview:
    counts: tuple[tuple[str, int], ...]
    warning_count: int
    warnings: tuple[str, ...]
    fact_ids: tuple[str, ...]


class FactReviewBuilder:
    """Compare exact subjects inside one authenticated project generation."""

    def __init__(self):
        self._counts = Counter()
        self._groups = {}
        self._warnings = []
        self._ids = {}
        self._total = 0

    def _warn(self, message, *ids):
        self._total += 1
        if len(self._warnings) < _MAX_WARNINGS:
            self._warnings.append(f"{message} · {'、'.join(ids)}")
            self._ids.update(dict.fromkeys(ids))

    def _compare(self, category, rows):
        if len(rows) < 2:
            return
        # At most eight presence masks for condition, version and period.
        # Compare only shared qualifiers. A missing qualifier must not hide a
        # conflict. Keeping two different witnesses avoids a quadratic join.
        by_mask = {}
        for scope, value, fact_id in rows:
            mask = frozenset(i for i, field in enumerate(scope) if field)
            by_mask.setdefault(mask, []).append((scope, value, fact_id))
        for left, right in combinations_with_replacement(by_mask, 2):
            common = sorted(left & right)
            seen = {}
            for mask in (left,) if left == right else (left, right):
                for scope, value, fact_id in by_mask[mask]:
                    key = tuple(scope[i] for i in common)
                    witnesses = seen.setdefault(key, {})
                    if mask == right:
                        previous = next((ref for other, ref in witnesses.items() if other != value), None)
                        if previous:
                            reason = "（条件或版本缺失）" if left != right or not common else ""
                            self._warn(category + reason, previous, fact_id)
                    if mask == left and len(witnesses) < 2:
                        witnesses.setdefault(value, fact_id)

    def add(self, fact):
        fact_id = _id(fact["fact_id"])
        kind = _field(fact.get("fact_kind"))
        text = _field(fact.get("content"), 1024)
        subject = _field(fact.get("subject"))
        legacy_role, task = _legacy_role(text)
        if not kind:
            kind = legacy_role or {"general_knowledge": "theory", "transferable_method": "background"}.get(
                _field(fact.get("fact_level")), "")
        self._counts[kind if kind in FACT_KINDS else "unspecified"] += 1
        if kind == "unverified" or _field(fact.get("conflict_status")).lower() in _REVIEW_STATES:
            self._warn("事实待核实", fact_id)
        scope = tuple(_field(fact.get(field)) for field in ("conditions", "version", "time_range"))
        if kind in _ROLES and (subject or task):
            self._groups.setdefault(("职责描述不一致", subject or task), []).append((scope, kind, fact_id))
        measurement = _measurement(fact, text, subject)
        if measurement:
            key, number = measurement
            self._groups.setdefault(("同一指标数值不一致", key), []).append((scope, number, fact_id))

    def finish(self, conflict_report):
        for (category, _), rows in self._groups.items():
            self._compare(category, rows)
        conflicts = conflict_report.get("conflicts")
        if isinstance(conflicts, list):
            for index, item in enumerate(conflicts[:20_000], 1):
                row = item if isinstance(item, dict) else {}
                status = _field(row.get("status") or row.get("conflict_status")).lower()
                if status not in _RESOLVED:
                    self._warn("冲突报告待复核", _id(row.get("fact_id") or f"报告第 {index} 条"))
            if len(conflicts) > 20_000:
                self._warn("冲突报告较长，请另行核实", "第 20001 条起")
        return FactReview(tuple(sorted(self._counts.items())), self._total,
                          tuple(self._warnings), tuple(self._ids))
