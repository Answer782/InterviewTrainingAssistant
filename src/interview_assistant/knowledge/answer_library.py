"""Reviewed card sources and conservative matching for remote answers.

The library supplies bounded facts, authored text and route evidence. Current
fixed cards are emitted by DeepSeek and checked against the approved original;
this module does not complete a local answer or display a preliminary opener.
Historical route labels remain data until their explicit retirement mapping.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

import yaml

from ..answer.fixed_card_selection import is_fixed_card_id_token
from ..answer_preferences import explicit_answer_language
from ..domain import FixedAnswerCard, FixedAnswerCatalog
from .answer_durations import AuthoredAnswerDurations, authored_answer_durations
from .project_registry import (
    ForeignSemanticIndex,
    PackRegistryError,
    manifest_employer_names,
    manifest_long_candidate_ids,
    manifest_topics,
    requires_top_level_index_digest,
    targets_other_employer,
)
from .query_alias_rules import contains_retrieval_term
from .question_intents import explicit_question_parts
from .semantic_index import SemanticOnnxIndex, semantic_answer_library_sha256, sha256_file
from .topic_ownership import ResumeTopicOwnership, TopicOwner, combine_topic_owners

MATCHER_VERSION = "lexical-v8-semantic-onnx"
MatchKind = Literal[
    "EXACT_ALIAS",
    "DURATION_NORMALIZED_EXACT",
    "HIGH_CONFIDENCE_FUZZY",
    "AMBIGUOUS",
    "UNMATCHED",
]


_DURATION_SUFFIX_RE = re.compile(
    r"(?:限时|控制在|控制为|大约(?:说|讲|用)?|大概(?:说|讲|用)?|用时|预计用|用|说|讲)"
    r"(?:[0-9]+|[一二三四五六七八九十百]+)(?:秒|分钟?|分)(?:钟)?(?:左右|以内)?$"
)
_SHORT_RESPONSE_SUFFIX_RE = re.compile(
    r"(?:简单|简要|简短)(?:地)?(?:说|讲|介绍)(?:两句|几句|一下)?$"
)


def normalize_question(value: str, *, preserve_term_boundaries: bool = False) -> str:
    value = value.lower().strip()
    # Default scope needs word boundaries even where card matching joins text.
    value = re.sub(r"[\s，。！？、,!.?：:;；\"'“”‘’（）()【】\[\]{}]+",
                   " " if preserve_term_boundaries else "", value).strip()
    # Conservative cross-pack ASR equivalences.  These are lexical
    # equivalences only; the active pack's required/forbidden-term gates and
    # score margin still decide whether a fixed card is safe to expose.
    for source, target in (
        ("怎么", "如何"),
        ("怎样", "如何"),
        ("啥", "什么"),
        ("测式", "测试"),
        ("验正", "验证"),
        ("准确信率", "准确率"),
        ("时沿", "时延"),
        ("模形", "模型"),
        ("项木", "项目"),
        # Narrow technical/ASR equivalences used for dynamic retrieval.  They
        # are deliberately not a free-form thesaurus: each replacement is a
        # stable term pair whose meaning is unchanged in this interview
        # domain.  Fixed personal answers still require an authored alias.
        ("３×３", "3x3"),
        ("3×3", "3x3"),
        ("三乘三", "3x3"),
        ("图象", "图像"),
        ("中值滤波器", "中值滤波"),
        ("格雷编码", "格雷码"),
        ("graycode", "gray码"),
        ("灰码", "格雷码"),
        ("先进先出队列", "fifo"),
        ("先进先出", "fifo"),
        ("异步队列", "异步fifo"),
        ("静态时序分析", "sta"),
        ("静态时序", "sta"),
        ("串行外设接口", "spi"),
        ("数字集成电路", "数字ic"),
        ("采样边沿", "采样沿"),
    ):
        value = value.replace(source, target)
    # Chinese ASR often appends a sentence-final particle after a complete
    # question.  These particles do not identify a different interview
    # intent, so discard only a trailing run; never remove them in the middle
    # of a question where they could be part of a meaningful phrase.
    value = re.sub(r"(?:呢|啊|呀|吧|哦|哈|嘛|吗)+$", "", value)
    return value


def _strip_match_duration_suffix(value: str) -> str:
    """Remove only terminal speaking-time wording for fixed-card matching."""

    result = value
    for pattern in (_DURATION_SUFFIX_RE, _SHORT_RESPONSE_SUFFIX_RE):
        stripped = pattern.sub("", result)
        if stripped:
            result = stripped
    return result


_KNOWLEDGE_CATEGORIES = frozenset(
    {
        "knowledge",
        "course_theory",
        "ai_testing",
        "testing",
        "deployment",
        "reliability",
        "security",
        "c_code",
        "english_technical",
    }
)

# These categories contain authored theory/tool cards rather than personal
# fixed answers.  They may use topic-aware natural-language matching, while
# LOCAL_FINAL personal cards remain on the strict alias path only.
_TOPIC_CATEGORIES = _KNOWLEDGE_CATEGORIES | frozenset({"honesty", "learning", "project"})
_GENERIC_TOPIC_TERMS = frozenset(
    {"pytest", "python", "模型", "数据", "推理", "版本", "测试", "验证", "指标"}
)

# BGE-small gives useful paraphrase scores for short spoken Chinese.  The
# semantic layer remains conservative and all project-specific vocabulary is
# supplied by the active pack's authored patterns and term gates.
_SEMANTIC_MATCH_THRESHOLD = 0.68
_SEMANTIC_MISSING_TERM_THRESHOLD = 0.80
_SEMANTIC_SEARCH_LIMIT = 512
# The runtime JSON representation is intentionally bounded: a corrupt or
# accidentally selected file must not make the GUI consume unbounded memory.
# A generated answer library can legitimately reach about 120 MiB,
# so 64 MiB was no longer a viable production ceiling.  Keep this value shared
# with the strict-pack acceptance checks; do not remove the bound.
_MAX_ANSWER_LIBRARY_BYTES = 256 * 1024 * 1024
_MAX_MANIFEST_BYTES = 2 * 1024 * 1024

# Full-question rules are a finite literal grammar, never regex/globs.  The
# per-slot bounds plus a bounded input keep matching linear in the authored
# rule size and the input length without a Cartesian-product expansion.
_MAX_FIXED_QUESTION_FORMS = 32
_MAX_FIXED_QUESTION_GROUPS = 12
_MAX_FIXED_QUESTION_ALTERNATIVES = 16
_MAX_FIXED_QUESTION_LITERAL = 80
_MAX_FIXED_FULL_QUESTION = 256
_FixedQuestionForms = tuple[tuple[tuple[str, ...], ...], ...]


def _compile_fixed_full_question_forms(rule: object) -> _FixedQuestionForms | None:
    """Validate/normalize optional pack-owned full-consumption literal rules.

    ``full_question_forms`` is a list of forms, each form a sequence of slots,
    each slot a nonempty list of literal alternatives.  An explicit ``""``
    is an optional alternative.  A malformed opt-in must not silently revert
    to the old broad token matcher, including for exact aliases.
    """

    if not isinstance(rule, dict) or "full_question_forms" not in rule:
        return None
    raw_forms = rule["full_question_forms"]
    if not isinstance(raw_forms, list) or not 1 <= len(raw_forms) <= _MAX_FIXED_QUESTION_FORMS:
        raise ValueError("fixed_full_question_forms_invalid")
    forms = []
    for raw_form in raw_forms:
        if not isinstance(raw_form, list) or not 1 <= len(raw_form) <= _MAX_FIXED_QUESTION_GROUPS:
            raise ValueError("fixed_full_question_forms_invalid")
        groups = []
        for raw_group in raw_form:
            if (
                not isinstance(raw_group, list)
                or not 1 <= len(raw_group) <= _MAX_FIXED_QUESTION_ALTERNATIVES
            ):
                raise ValueError("fixed_full_question_forms_invalid")
            alternatives = []
            for literal in raw_group:
                if not isinstance(literal, str) or len(literal) > _MAX_FIXED_QUESTION_LITERAL:
                    raise ValueError("fixed_full_question_forms_invalid")
                normalized = normalize_question(literal)
                if not normalized and literal != "":
                    raise ValueError("fixed_full_question_forms_invalid")
                alternatives.append(normalized)
            groups.append(tuple(dict.fromkeys(alternatives)))
        # Every form must consume something even in its shortest derivation;
        # an all-optional form is not a declaration of a specific intent.
        if all("" in group for group in groups):
            raise ValueError("fixed_full_question_forms_invalid")
        if sum(max(map(len, group)) for group in groups) > _MAX_FIXED_FULL_QUESTION:
            raise ValueError("fixed_full_question_forms_invalid")
        forms.append(tuple(groups))
    return tuple(dict.fromkeys(forms))


def _matches_fixed_full_question(target: str, forms: _FixedQuestionForms) -> bool:
    """Match all normalized text with bounded slot-position dynamic programming."""

    if not target or len(target) > _MAX_FIXED_FULL_QUESTION:
        return False
    for form in forms:
        positions = {0}
        for group in form:
            # Prefix matches alone must never admit a trailing new condition.
            # A position survives only by consuming a declared literal slot.
            positions = {
                offset + len(literal)
                for offset in positions
                for literal in group
                if target.startswith(literal, offset)
            }
            if not positions:
                break
        if len(target) in positions:
            return True
    return False


def _read_bounded_bytes(path: Path, *, maximum_bytes: int) -> bytes:
    """Bound bytes on the opened descriptor, including concurrent growth."""

    size = path.stat().st_size
    if size < 0 or size > maximum_bytes:
        raise ValueError(f"资料包文本超过{maximum_bytes}字节限制。")
    with path.open("rb") as handle:
        data = handle.read(maximum_bytes + 1)
    if len(data) > maximum_bytes:
        raise ValueError(f"资料包文本超过{maximum_bytes}字节限制。")
    return data


class _UniqueAnswerYamlLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value) or any(type(key) is not str for key in result):
            raise yaml.YAMLError("answer_library_yaml_mapping_keys_invalid")
        return result


def parse_authored_answer_library(data: bytes) -> object:
    """Decode the authored library with unique string keys at every level."""
    return yaml.load(data, Loader=_UniqueAnswerYamlLoader)


def _unique_answer_json_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("answer_library_json_duplicate_key")
    return result


def answer_library_documents_equal(authored: object, generated: object) -> bool:
    """Compare the compiler's parsed values without comparing formatting."""
    if type(authored) is not type(generated):
        return False
    if isinstance(authored, dict) and isinstance(generated, dict):
        return authored.keys() == generated.keys() and all(
            answer_library_documents_equal(authored[key], value) for key, value in generated.items()
        )
    if isinstance(authored, list) and isinstance(generated, list):
        return len(authored) == len(generated) and all(
            answer_library_documents_equal(left, right) for left, right in zip(authored, generated, strict=True)
        )
    if isinstance(authored, float) and isinstance(generated, float):
        # Preserve the sign of zero, which is visible in authored values.
        return math.isfinite(generated) and authored.hex() == generated.hex()
    return authored == generated


def strict_answer_card_ids(items: Sequence[object]) -> tuple[str, ...]:
    """Reserve every declared ID, including cards omitted from matching."""
    ids: dict[str, None] = {}
    for item in items:
        value = item.get("id") if isinstance(item, dict) else None
        entry_id = value.strip() if isinstance(value, str) else ""
        if (not is_fixed_card_id_token(entry_id) or not entry_id.isprintable()
                or entry_id.upper() == "NONE"):
            raise ValueError("answer_library_entry_id_invalid")
        if entry_id in ids:
            raise ValueError("answer_library_entry_id_duplicate")
        ids[entry_id] = None
    return tuple(ids)


def validate_fixed_route_terms(route: object) -> None:
    """Reject declared terms that the token matcher would otherwise discard."""

    def valid_terms(values: object) -> bool:
        return isinstance(values, list) and all(
            isinstance(value, str) and normalize_question(value) for value in values
        )

    if not isinstance(route, dict):
        raise ValueError("fixed_route_field_invalid:fixed_route")
    for key in ("required_any", "required_all", "intent_any", "exclude_any"):
        if not valid_terms(route.get(key, [])):
            raise ValueError(f"fixed_route_field_invalid:fixed_route.{key}")
    groups = route.get("required_groups", [])
    if not isinstance(groups, list) or any(not group or not valid_terms(group) for group in groups):
        raise ValueError("fixed_route_field_invalid:fixed_route.required_groups")


def has_required_fixed_route(route: object) -> bool:
    """A declarative token route must include at least one real required anchor."""

    if not isinstance(route, dict):
        return False
    groups = route.get("required_groups")
    return bool(
        any(
            isinstance(values, list) and any(isinstance(value, str) and normalize_question(value) for value in values)
            for values in (route.get("required_any"), route.get("required_all"))
        )
        or (
            isinstance(groups, list) and groups and all(
                isinstance(group, list) and group
                and all(isinstance(value, str) and normalize_question(value) for value in group)
                for group in groups
            )
        )
    )


def strict_answer_card_material(item: Mapping[str, object]) -> AuthoredAnswerDurations:
    """Validate authored card fields before selecting or publishing a body."""
    bodies = authored_answer_durations(item, strict=True)

    def is_string_list(values: object) -> bool:
        return isinstance(values, list) and all(isinstance(value, str) for value in values)

    def require_string_lists(data: Mapping[str, object], keys: tuple[str, ...]) -> None:
        for key in keys:
            if not is_string_list(data.get(key, [])):
                raise ValueError("answer_library_card_metadata_invalid")

    require_string_lists(item, (
        "question_patterns", "question_patterns_zh", "question_patterns_en",
        "required_terms", "required_any_terms", "forbidden_terms", "followups",
        "followup_points", "evidence_ids", "hard_negatives", "confirmed_facts",
        "forbidden_claims", "pronunciation_notes", "semantic_queries",
    ))
    aliases = item.get("match_aliases", {})
    if not isinstance(aliases, dict) or type(aliases.get("strip_duration_suffix", False)) is not bool:
        raise ValueError("answer_library_card_metadata_invalid")
    require_string_lists(aliases, ("zh", "en", "asr", "hard_negatives"))
    if any(key in item and not isinstance(item[key], str) for key in (
        "question", "category", "response_policy", "opener_10_15s", "opener_10_15s_zh",
        "opener_10_15s_en", "display_warning", "fact_level", "chinese_translation",
    )):
        raise ValueError("answer_library_card_metadata_invalid")
    if str(item.get("response_policy", "")).strip().upper() == "LOCAL_FINAL":
        if not bodies.rapid:
            raise ValueError("answer_library_body_missing")
        validate_fixed_route_terms(item.get("fixed_route", {}))
    return bodies


def _topic_question_mode(target: str) -> str:
    """Infer only the broad intent needed to select an authored topic card."""

    if any(token in target for token in ("什么是", "是什么", "是啥", "什么叫", "含义", "定义", "什么意思")):
        return "definition"
    if any(token in target for token in ("指标", "判据", "验收", "评估", "衡量")):
        return "metrics"
    if any(token in target for token in ("故障", "异常", "失败", "出问题", "怎么定位", "如何定位")):
        return "failure"
    if "回归" in target and any(token in target for token in ("怎么", "如何", "纳入", "自动化", "设计")):
        return "regression"
    if any(token in target for token in ("怎么测试", "如何测试", "测试方案", "怎么验证", "如何验证", "怎么做", "如何做", "怎么判断", "如何判断", "怎么分析", "如何分析", "怎么处理", "如何处理")):
        return "design"
    if any(token in target for token in ("为什么", "为何", "原因", "作用", "风险", "哪个", "哪些", "区别", "比较", "对比", "说明", "表示", "意味着")):
        return "overview"
    if any(token in target for token in ("面试中", "面试官", "怎么回答", "如何回答", "怎么理解", "如何理解")):
        return "overview"
    return ""


def _topic_fallback_entry(target: str, entries: tuple[_Entry, ...]) -> tuple[_Entry, float] | None:
    """Select an authored theory card for natural questions not in its exact aliases.

    A large pack can store detailed cards in forms such as
    ``请解释RAG的核心概念``.  Real interview speech is usually shorter,
    such as ``RAG是什么``.  This fallback bridges those forms only when a
    required topic term is present and the card's generated suffix agrees with
    the question type.  It never considers LOCAL_FINAL cards or project cards,
    so a vague technical question cannot become a fabricated personal claim.
    """

    mode = _topic_question_mode(target)
    if not mode:
        return None
    candidates: list[tuple[int, int, float, float, _Entry]] = []
    for entry in entries:
        # Project cards must always be selected through the topic router and
        # evidence planner.  A generic definition such as “FPGA 是什么” is
        # not proof that the interviewer is asking about a personal project.
        if (
            entry.category not in _TOPIC_CATEGORIES
            or entry.category == "project"
            or entry.response_policy == "LOCAL_FINAL"
        ):
            continue
        # Topic intent cannot bypass the card author's lexical admission.
        required = _applicable_terms(entry.required_terms, target)
        required_any = _applicable_terms(entry.required_any_terms, target)
        if required and not all(term in target for term in required):
            continue
        if required_any and not any(term in target for term in required_any):
            continue
        if any(term in target for term in _applicable_terms(entry.forbidden_terms, target)):
            continue
        forms = _matching_forms(
            target, duration_tolerant=entry.duration_tolerant, category=entry.category,
        )
        lexical_score = max(
            (AnswerLibrary._score(form, pattern) for form in forms for pattern in entry.patterns),
            default=0.0,
        )
        negative_score = max(
            (AnswerLibrary._score(form, pattern) for form in forms for pattern in entry.hard_negatives),
            default=0.0,
        )
        if entry.hard_negatives and (
            any(negative and negative in form for form in forms for negative in entry.hard_negatives)
            or (negative_score > 0.70 and negative_score >= max(0.0, lexical_score - 0.02))
        ):
            continue
        all_required_terms = tuple(
            dict.fromkeys((*entry.required_terms, *entry.required_any_terms))
        )
        topic_terms = tuple(term for term in all_required_terms if term and term in target)
        if not topic_terms:
            continue
        # A bare "Pytest是什么" or "模型是什么" is too broad to choose a
        # subtopic card.  The safe topic frame or DeepSeek should handle it.
        if len(topic_terms) == 1 and topic_terms[0] in _GENERIC_TOPIC_TERMS:
            # Legacy topic cards often use a broad gate such as ``数据`` or
            # ``测试``.  They must not steal a concrete hardware question
            # merely because the question contains one generic word.
            if entry.entry_id.startswith("topic_"):
                continue
        suffix = next(
            (
                value
                for value in ("definition", "design", "metrics", "failure", "regression", "overview")
                if entry.entry_id.endswith(f"_{value}")
            ),
            "",
        )
        suffix_match = suffix == mode
        # Cards without a generated suffix (for example generalization or
        # accuracy) are valid only when their authored patterns actually
        # contain the user's topic and the question is a definition/design.
        pattern_score = max(
            (
                AnswerLibrary._score(target, pattern)
                for pattern in entry.patterns
                if any(term in pattern for term in topic_terms)
            ),
            default=0.0,
        )
        if suffix and not suffix_match:
            # A family with the requested mode is safer than a neighboring
            # card with the same required term but a different answer shape.
            continue
        if not suffix and mode not in {"definition", "design", "overview"}:
            continue
        # Prefer the explicit generated card, then the most specific topic,
        # then the closest authored wording.
        rank = 3 if suffix_match else 1
        specificity = max(len(term) for term in topic_terms)
        # Character n-gram similarity is intentionally conservative, but it
        # is weak for short spoken Chinese questions.  Give a small bonus to
        # distinctive technical signals that occur in both the query and the
        # authored form (for example “采样/空闲/模式” or “消抖/超时”).
        signal_score = _topic_signal_score(target, entry.patterns)
        candidates.append((rank, specificity, signal_score, pattern_score, entry))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    best = candidates[0]
    if (
        len(candidates) > 1
        and best[0:2] == candidates[1][0:2]
        and best[2] == candidates[1][2] == 0.0
        and abs(best[3] - candidates[1][3]) < 0.08
    ):
        return None
    return best[4], max(0.94, best[2], best[3])


_TOPIC_SIGNAL_TERMS = (
    "模式", "采样", "空闲", "边沿", "边界", "窗口", "行缓存", "像素",
    "消抖", "超时", "按键", "事件", "状态机", "格雷", "灰码", "亚稳态",
    "跨时钟", "满空", "读空", "写满", "复位", "接口", "握手", "反压",
    "地址", "lane", "参数", "频率", "吞吐", "时延", "验证", "仿真",
    "波形", "异常", "综合", "时序", "建立", "保持", "功耗", "面积",
    "代码", "指针", "存储", "golden", "贡献", "负责", "改进", "岗位",
)


def _topic_signal_score(target: str, patterns: tuple[str, ...]) -> float:
    """Score shared domain signals for short, reordered spoken questions."""

    target_signals = {term for term in _TOPIC_SIGNAL_TERMS if term in target}
    if not target_signals:
        return 0.0
    best = 0.0
    for pattern in patterns:
        shared = sum(1 for term in target_signals if term in pattern)
        best = max(best, shared / max(len(target_signals), 1))
    return best


def _knowledge_question_forms(normalized: str) -> tuple[str, ...]:
    """Add safe natural-language forms for theory and tool questions.

    The corpus deliberately stores canonical questions such as ``什么是
    GPIO``.  Interview ASR commonly produces ``GPIO 是啥`` or ``关于 GPIO
    是什么``.  These forms are only enabled for knowledge cards, never for
    personal/project fixed cards, so broad coverage cannot turn a project
    question into a personal fixed answer.
    """

    value = normalize_question(normalized)
    if not value:
        return ()
    forms: list[str] = [value]
    stripped = re.sub(
        r"^(?:关于|对于|请问|请教|请简单说明|请简单介绍一下|简单介绍一下|介绍一下|说说|讲讲|解释一下)",
        "",
        value,
    )
    stripped = stripped.strip()
    if stripped and stripped != value:
        forms.append(stripped)
    definition = re.fullmatch(r"(.+?)(?:是什么|是啥|是甚么|是什么东西)", stripped)
    if definition:
        subject = definition.group(1).strip("的")
        if subject:
            forms.append(f"什么是{subject}")
    called = re.fullmatch(r"什么叫(.+)", stripped)
    if called:
        subject = called.group(1).strip("的")
        if subject:
            forms.append(f"什么是{subject}")
    return tuple(dict.fromkeys(forms))


def _matching_forms(
    normalized: str,
    *,
    duration_tolerant: bool,
    category: str = "",
) -> tuple[str, ...]:
    forms = [normalized]
    if duration_tolerant:
        base = normalize_question(_strip_match_duration_suffix(normalized))
        if base and base != normalized:
            forms.append(base)
    if category in _TOPIC_CATEGORIES:
        for form in tuple(forms):
            forms.extend(_knowledge_question_forms(form))
    return tuple(dict.fromkeys(forms))


def answer_question_patterns(item: dict[str, object]) -> tuple[str, ...]:
    """Read the owned question spellings before matching normalization."""
    category = str(item.get("category", "general")).strip()
    # Keep a translated display alias from competing with its paired card.
    if category == "english_technical":
        keys = ("question_patterns", "question_patterns_en")
    elif category == "course_theory":
        keys = ("question_patterns", "question_patterns_zh")
    else:
        keys = ("question_patterns", "question_patterns_zh", "question_patterns_en")
    raw = []
    for key in keys:
        values = item.get(key, [])
        if isinstance(values, (list, tuple)):
            raw.extend(values)
    if item.get("question"):
        raw.append(item["question"])
    aliases = item.get("match_aliases")
    if isinstance(aliases, dict):
        for key in ("zh", "en", "asr"):
            values = aliases.get(key, [])
            if isinstance(values, (list, tuple)):
                raw.extend(values)
    return tuple(text for value in raw if (text := str(value).strip()))


def _fixed_manifest_route_score(target: str, entry: _Entry, *, exact_alias: bool = False) -> float:
    """Apply a pack's fixed-card constraints before scoring a match.

    Interview packs describe their own company and project vocabulary in the
    card data. Cards without ``fixed_route`` remain exact-alias-only.
    """

    rule = entry.fixed_route
    if not isinstance(rule, dict):
        return 1.0 if exact_alias and rule is None else 0.0
    if "full_question_forms" in rule:
        shape_target = normalize_question(_strip_match_duration_suffix(target)) if entry.duration_tolerant else target
        if entry.fixed_route_full_question_forms is None or not _matches_fixed_full_question(
            shape_target, entry.fixed_route_full_question_forms,
        ):
            return 0.0

    def values(key: str) -> tuple[str, ...]:
        raw = rule.get(key, ())
        if not isinstance(raw, (list, tuple)):
            return ()
        return tuple(
            normalized
            for value in raw
            if (normalized := normalize_question(str(value)))
        )

    if any(term in target for term in values("exclude_any")):
        return 0.0
    # An authored alias supplies its own positive evidence. The complete
    # question shape and explicit exclusions above still bind that alias.
    if exact_alias:
        return 1.0
    required_any = values("required_any")
    required_all = values("required_all")
    intent_any = values("intent_any")
    raw_groups = rule.get("required_groups", ())
    if not isinstance(raw_groups, (list, tuple)):
        return 0.0
    required_groups: list[tuple[str, ...]] = []
    for raw_group in raw_groups:
        if not isinstance(raw_group, (list, tuple)):
            return 0.0
        group = tuple(
            normalized
            for value in raw_group
            if (normalized := normalize_question(str(value)))
        )
        if not group:
            return 0.0
        required_groups.append(group)
    if not required_any and not required_all and not required_groups:
        # An empty/malformed declared rule cannot become a match-all route.
        return 0.0
    if required_any and not any(term in target for term in required_any):
        return 0.0
    if required_all and not all(term in target for term in required_all):
        return 0.0
    if required_groups and not all(
        any(term in target for term in group) for group in required_groups
    ):
        return 0.0
    if intent_any and not any(term in target for term in intent_any):
        return 0.0
    try:
        score = float(rule.get("score", 0.955))
    except (TypeError, ValueError):
        score = 0.955
    return max(0.90, min(0.99, score))


def _fixed_candidate_rule_score(target: str, entry: _Entry) -> float:
    """Return a conservative fixed-card candidate score.

    This is intentionally a whitelist, not a second free-form matcher.  Its
    only job is to decide which (at most three) authored cards DeepSeek may
    inspect.  DeepSeek still makes the final intent decision from the complete
    question.  Questions with project-detail or internship-detail markers are
    excluded before any catalog text can reach the model.
    """

    if any(negative and negative in target for negative in entry.hard_negatives):
        return 0.0
    if any(term in target for term in _applicable_terms(entry.forbidden_terms, target)):
        return 0.0
    # Exact aliases are handled before this function.  A fuzzy fixed-card
    # candidate requires an explicit pack-owned rule; undeclared legacy ID
    # suffixes are never interpreted by shared production code.
    return _fixed_manifest_route_score(target, entry)


def _applicable_terms(terms: tuple[str, ...], target: str) -> tuple[str, ...]:
    """Do not apply Chinese-only gates to an English-only question."""

    if re.search(r"[\u4e00-\u9fff]", target):
        return terms
    return tuple(term for term in terms if not re.search(r"[\u4e00-\u9fff]", term))


def _answer_language(question: str, requested: str = "auto") -> Literal["zh", "en"]:
    """Choose the display language without treating ASR noise as a command."""

    value = str(requested or "auto").strip().lower().replace("_", "-")
    if value in {"en", "en-us", "english", "英文", "英语"}:
        return "en"
    if value in {"zh", "zh-cn", "chinese", "中文"}:
        return "zh"
    raw = str(question or "").strip()
    explicit = explicit_answer_language(raw)
    if explicit is not None:
        return explicit
    if re.match(
        r"^(?:please|why|how|what|when|where|who|which|can|could|would|will|"
        r"do|does|did|is|are|tell|introduce|explain|describe|compare|discuss)\b",
        raw, re.I,
    ):
        return 'en'
    letters = len(re.findall(r"[a-zA-Z]", raw))
    han = len(re.findall(r"[\u4e00-\u9fff]", raw))
    return "en" if letters >= 8 and han == 0 else "zh"


@dataclass(frozen=True, slots=True)
class LibraryMatch:
    """A conservative, versioned fixed-answer match.

    ``answer_15s`` and ``answer_45s`` remain as compatibility aliases for
    old project packs.  New callers should use the explicit 30/60/90 second
    variants so a fixed answer never needs a remote provider to be useful.
    """

    entry_id: str
    category: str
    answer_30s: str
    answer_60s: str
    answer_90s: str
    follow_up_points: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    score: float
    opener_10_15s: str = ""
    confirmed_facts: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    # v4 bilingual answer-card fields. Legacy fields remain above so v2/v3
    # packs can still be loaded without a destructive migration.
    response_policy: Literal["LOCAL_FINAL", "LOCAL_THEN_DEEPSEEK"] = "LOCAL_THEN_DEEPSEEK"
    fact_level: str = ""
    answer_60s_zh: str = ""
    answer_60s_en: str = ""
    opener_10_15s_zh: str = ""
    opener_10_15s_en: str = ""
    chinese_translation: str = ""
    pronunciation_notes: tuple[str, ...] = ()
    code_card: dict[str, object] | None = None
    match_kind: MatchKind = "HIGH_CONFIDENCE_FUZZY"

    @property
    def answer_15s(self) -> str:
        return self.answer_30s

    @property
    def answer_45s(self) -> str:
        return self.answer_90s or self.answer_60s or self.answer_30s


@dataclass(frozen=True, slots=True)
class _Entry:
    entry_id: str
    category: str
    patterns: tuple[str, ...]
    required_terms: tuple[str, ...]
    required_any_terms: tuple[str, ...]
    forbidden_terms: tuple[str, ...]
    answer_30s: str
    answer_60s: str
    answer_90s: str
    follow_up_points: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    opener_10_15s: str
    hard_negatives: tuple[str, ...]
    confirmed_facts: tuple[str, ...]
    forbidden_claims: tuple[str, ...]
    response_policy: Literal["LOCAL_FINAL", "LOCAL_THEN_DEEPSEEK"] = "LOCAL_THEN_DEEPSEEK"
    display_warning: str = ""
    fact_level: str = ""
    answer_60s_zh: str = ""
    answer_60s_en: str = ""
    opener_10_15s_zh: str = ""
    opener_10_15s_en: str = ""
    chinese_translation: str = ""
    pronunciation_notes: tuple[str, ...] = ()
    code_card: dict[str, object] | None = None
    duration_tolerant: bool = False
    # A pack-owned, data-driven fuzzy whitelist rule.  It only exposes an
    # authored fixed candidate to DeepSeek; it cannot create a local answer.
    fixed_route: dict[str, object] | None = None
    fixed_route_full_question_forms: _FixedQuestionForms | None = None
    # Index-only authored paraphrases; never authorize a fixed alias match.
    semantic_patterns: tuple[str, ...] = ()
    topic_owner: TopicOwner = None

    @property
    def canonical_fixed_body(self) -> str:
        # The provider catalog and the local original reader share one body.
        return self.answer_90s or self.answer_60s_zh or self.answer_60s or self.answer_30s


@dataclass(frozen=True, slots=True)
class LocalAnswerDecision:
    """The bounded local decision made before any network request.

    ``confidence_score`` is a matcher score, not a calibrated probability.
    ``confidence_band`` is intentionally conservative until an independently
    labelled evaluation set has calibrated it. ``route_mode`` is
    ``LOCAL_FINAL`` for a fully authored 60-second card, ``CONTINUE`` when a
    confirmed local opener may be continued, or ``FULL`` when DeepSeek must
    supply the complete answer.
    """

    question_id: str
    intent_id: str
    category: str
    confidence_score: float
    confidence_band: Literal["high", "medium", "low"]
    route_mode: Literal["LOCAL_FINAL", "FIXED_REMOTE", "CONTINUE", "FULL"]
    opener_10_15s: str
    evidence_ids: tuple[str, ...]
    confirmed_facts: tuple[str, ...]
    forbidden_claims: tuple[str, ...]
    reference_30s: str = ""
    reference_60s: str = ""
    reference_90s: str = ""
    matcher_version: str = MATCHER_VERSION
    answer_scope: str = "INTERVIEW"
    response_policy: Literal["LOCAL_FINAL", "LOCAL_THEN_DEEPSEEK"] = "LOCAL_THEN_DEEPSEEK"
    answer_language: Literal["zh", "en"] = "zh"
    answer_60s_zh: str = ""
    answer_60s_en: str = ""
    chinese_translation: str = ""
    pronunciation_notes: tuple[str, ...] = ()
    code_card: dict[str, object] | None = None
    match_kind: MatchKind = "UNMATCHED"
    question_revision: int = 0


class AnswerLibrary:
    def __init__(
        self,
        path: Path,
        *,
        semantic_index_path: Path | None = None,
        semantic_model_path: Path | None = None,
        manifest_snapshot: dict[str, object] | None = None,
        pack_epoch: str = "",
    ) -> None:
        self.path = path
        self._cached_signature: tuple[int, ...] | None = None
        self._cached_entries: tuple[_Entry, ...] = ()
        self._resume_topic_ids: frozenset[str] = frozenset()
        self._runtime_answer_source: tuple[Path, str] | None = None
        self._load_error = ""
        self.semantic_index_path = semantic_index_path
        self.semantic_model_path = semantic_model_path
        self._semantic: SemanticOnnxIndex | None = None
        self._pack_epoch = str(pack_epoch or "").strip().lower()
        self._material_fingerprint = ""
        self._fixed_catalog_signature: tuple[int, ...] | None = None
        self._fixed_catalog_cache: FixedAnswerCatalog | None = None
        self._manifest_cache_signature: tuple[int, ...] | None = None
        self._manifest_cache: dict[str, object] = dict(manifest_snapshot or {})
        self._manifest_from_registry = manifest_snapshot is not None
        self._snapshot_frozen = False
        self._frozen_asset_hashes: dict[str, str] = {}

    @property
    def pack_epoch(self) -> str:
        """Generation of the pack currently bound to this library."""
        return self._pack_epoch

    @property
    def material_fingerprint(self) -> str:
        """Full pack fingerprint captured by the registry activation fence."""
        return self._material_fingerprint

    def bind_pack_generation(self, pack_epoch: str, *, material_fingerprint: str = "") -> bool:
        """Bind the library and optional semantic layer to one pack epoch.

        Registry preparation calls this after computing the candidate epoch
        and before activation.  A reused library therefore cannot retain a
        failed semantic load from an older material generation.
        """
        generation = str(pack_epoch or "").strip().lower()
        changed = generation != self._pack_epoch
        if self._snapshot_frozen and changed:
            raise RuntimeError("cannot change the generation of a frozen answer library")
        self._pack_epoch = generation
        if material_fingerprint:
            self._material_fingerprint = str(material_fingerprint).strip().lower()
        semantic = self._semantic
        if semantic is not None:
            semantic.bind_generation(generation)
        return changed

    def freeze_snapshot(self) -> None:
        """Pin validated pack-owned inputs for one activated session.

        Project-pack activation verifies a complete generation before calling
        this method.  Runtime matching must then continue to use those exact
        manifest and answer-card bytes even if an authoring or deployment tool
        replaces files on disk.  A new session obtains a new library instance
        and validates the newer generation independently.
        """
        if self._snapshot_frozen:
            return
        self._manifest_data()
        self._entries()
        semantic = self._semantic_index()
        if semantic is not None:
            semantic.load()
        # Capture once inside the registry's before/after generation fence.
        # Frozen diagnostics must identify the retained generation after disk replacement.
        self._frozen_asset_hashes = {
            name: self._asset_hash(path) for name, path in (
                ("answer_library", self.path),
                ("semantic_index", self.semantic_index_path),
                ("semantic_model", self.semantic_model_path),
            )
        }
        self._snapshot_frozen = True

    def _manifest_data(self) -> dict[str, object]:
        """Read only the manifest owned by this answer-library directory.

        The manifest carries project-wide isolation gates in addition to the
        per-card hard negatives stored in YAML.  Cache it by file metadata so
        a project switch or an atomic pack replacement cannot keep stale
        company boundaries in memory.
        """

        if self._manifest_from_registry or self._snapshot_frozen:
            return dict(self._manifest_cache)
        manifest_root = self.path.parent.parent / "knowledge"
        candidates = (
            manifest_root / "context_manifest.json",
            manifest_root / "context_manifest_v4.json",
        )
        signature: list[int] = []
        for manifest_path in candidates:
            try:
                stat = manifest_path.stat()
            except OSError:
                signature.extend((0, 0))
            else:
                signature.extend((stat.st_mtime_ns, stat.st_size))
        cache_signature = tuple(signature)
        if cache_signature == self._manifest_cache_signature:
            return dict(self._manifest_cache)

        manifest: dict[str, object] = {}
        for manifest_path in candidates:
            try:
                raw = json.loads(
                    _read_bounded_bytes(manifest_path, maximum_bytes=_MAX_MANIFEST_BYTES).decode("utf-8-sig")
                )
                if isinstance(raw, dict):
                    manifest = raw
            except FileNotFoundError:
                # The old side file is a compatibility input only when no
                # primary manifest exists.
                continue
            except (OSError, ValueError, RecursionError):
                pass
            break
        self._manifest_cache_signature = cache_signature
        self._manifest_cache = dict(manifest)
        return manifest

    @property
    def runtime_answer_source(self) -> tuple[Path, str] | None:
        """Return the path and digest of the bytes used to load the cards."""
        self._entries()
        return self._runtime_answer_source

    def _is_global_hard_negative(self, question: str, target: str) -> bool:
        """Apply the pack exclusions before either fixed or exact matches."""
        manifest = self._manifest_data()
        if "公" in question and targets_other_employer(question, manifest_employer_names(manifest)):
            return True
        retrieval = manifest.get("retrieval", {})
        if not isinstance(retrieval, dict):
            return False
        return any(
            normalized in target
            for value in retrieval.get("hard_negatives", [])
            if (normalized := normalize_question(str(value)))
        )

    def _fixed_entry_allowed_for_topic(
        self,
        entry: _Entry,
        topic_project_id: str,
    ) -> bool:
        """Limit ranking hints to the selected resume topic and public cards."""
        topic_id = str(topic_project_id or "").strip()
        return topic_id in self._resume_topic_ids and entry.topic_owner in (None, topic_id)

    def _semantic_index(self) -> SemanticOnnxIndex | None:
        """Create the optional semantic layer without making it a startup gate."""

        if self._semantic is not None:
            return self._semantic
        if self.semantic_index_path is None or self.semantic_model_path is None:
            return None
        self._semantic = SemanticOnnxIndex(
            self.semantic_index_path,
            self.semantic_model_path,
            pack_epoch=self._pack_epoch,
        )
        return self._semantic

    @staticmethod
    def _asset_hash(path: Path | None) -> str:
        if path is None:
            return ""
        try:
            return sha256_file(path)
        except OSError:
            return ""

    def _effective_asset_hash(self, name: str, path: Path | None) -> str:
        if self._snapshot_frozen:
            return self._frozen_asset_hashes[name]
        return self._asset_hash(path)

    def isolation_info(self) -> dict[str, object]:
        """Return identity and integrity fields without parsing the large YAML."""

        manifest = self._manifest_data()
        semantic_manifest = manifest.get("semantic_index", {})
        manifest_semantic_hash = (
            str(semantic_manifest.get("sha256", "")).strip().lower()
            if isinstance(semantic_manifest, dict)
            else ""
        )
        answer_hash = self._effective_asset_hash("answer_library", self.path)
        semantic_hash = self._effective_asset_hash("semantic_index", self.semantic_index_path)
        return {
            "project_id": str(manifest.get("project_id", "")).strip(),
            "answer_library_sha256": answer_hash,
            "manifest_answer_library_sha256": str(
                manifest.get("answer_library_sha256", "")
            ).strip().lower(),
            "semantic_index_present": bool(semantic_hash),
            "semantic_index_sha256": semantic_hash,
            "manifest_semantic_index_sha256": manifest_semantic_hash,
            "manifest_top_level_semantic_index_sha256": str(
                manifest.get("semantic_index_sha256", "")
            ).strip().lower(),
        }

    def require_project_isolation(
        self,
        project_id: str,
        *,
        strict_required: bool,
    ) -> dict[str, object]:
        """Validate the pack that this process is about to activate.

        Formal interview projects fail closed: a missing or malformed manifest
        is not permission to reuse a legacy/shared pack. The default/shared
        bootstrap projects intentionally retain their lightweight compatibility
        behavior.
        """

        expected = str(project_id).strip()
        info = self.isolation_info()
        manifest_project_id = str(info.get("project_id", "")).strip()
        if manifest_project_id and manifest_project_id != expected:
            raise RuntimeError(
                "资料包隔离校验失败：答案库清单属于 "
                f"{manifest_project_id}，不能加载到 {expected}。"
            )
        if not strict_required:
            return info
        if manifest_project_id != expected:
            raise RuntimeError("资料包隔离校验失败：正式项目缺少匹配的答案库清单项目 ID。")
        if not str(info.get("manifest_answer_library_sha256", "")).strip():
            raise RuntimeError("资料包隔离校验失败：正式项目缺少答案库哈希。")
        if str(info.get("answer_library_sha256", "")).lower() != str(
            info.get("manifest_answer_library_sha256", "")
        ).lower():
            raise RuntimeError("资料包隔离校验失败：答案库哈希与当前项目清单不一致。")
        manifest = self._manifest_data()
        json_path = self.path.with_suffix('.json')
        entries = self._entries()
        if self._load_error.startswith("fixed_full_question_forms_"):
            raise RuntimeError(f"资料包隔离校验失败：固定卡完整题形态无法加载（{self._load_error}）。")
        if self._load_error in {"answer_library_entry_id_invalid", "answer_library_entry_id_duplicate"}:
            raise RuntimeError(f"资料包隔离校验失败：卡片 ID 无效或重复（{self._load_error}）。")
        if self._load_error in {"answer_library_body_type_invalid", "answer_library_card_metadata_invalid"}:
            raise RuntimeError(f"资料包隔离校验失败：卡片正文或资料字段类型无效（{self._load_error}）。")
        if self._load_error == "answer_library_body_missing":
            raise RuntimeError(f"资料包隔离校验失败：固定卡缺少可用的短稿或中稿（{self._load_error}）。")
        if self._load_error.startswith("fixed_route_field_invalid:"):
            raise RuntimeError(f"资料包隔离校验失败：固定卡路由字段类型无效（{self._load_error}）。")
        if self._load_error == "answer_library_json_derivation_mismatch":
            raise RuntimeError("资料包隔离校验失败：JSON 运行答案库与审核 YAML 内容不一致。")
        if self._load_error == "answer_library_yaml_identity_mismatch":
            raise RuntimeError("资料包隔离校验失败：审核 YAML 答案库与当前清单不一致。")
        if self._load_error == "answer_library_yaml_invalid":
            raise RuntimeError("资料包隔离校验失败：YAML 运行答案库无法加载或内容与清单不一致。")
        try:
            manifest_long_candidate_ids(manifest, known_ids={entry.entry_id for entry in entries})
        except PackRegistryError as exc:
            raise RuntimeError('资料包隔离校验失败：长资料卡声明无效或不属于当前答案库。') from exc
        json_hash = str(manifest.get('answer_library_json_sha256', '')).strip().lower()
        if self._load_error == "answer_library_json_invalid":
            raise RuntimeError("资料包隔离校验失败：JSON运行答案库无法加载。")
        if json_hash or self._load_error == "answer_library_json_identity_mismatch":
            if not json_hash or self._runtime_answer_source != (json_path, json_hash):
                raise RuntimeError("资料包隔离校验失败：JSON运行答案库未绑定到当前清单。")
        elif self._runtime_answer_source != (self.path, info["manifest_answer_library_sha256"]):
            raise RuntimeError("资料包隔离校验失败：YAML运行答案库无法加载或内容与清单不一致。")
        if not bool(info.get("semantic_index_present")):
            raise RuntimeError("资料包隔离校验失败：正式项目缺少语义索引 knowledge/semantic_index.npz。")
        if not str(info.get("manifest_semantic_index_sha256", "")).strip():
            raise RuntimeError("资料包隔离校验失败：正式项目缺少语义索引哈希。")
        if str(info.get("semantic_index_sha256", "")).lower() != str(
            info.get("manifest_semantic_index_sha256", "")
        ).lower():
            raise RuntimeError("资料包隔离校验失败：语义索引哈希与当前项目清单不一致。")
        manifest = self._manifest_data()
        # Schema-6 formal packs remain the protected v1.3.38 baseline until
        # the v1.4 candidate is promoted.  The compact top-level digest is a
        # schema-7 publication contract, so do not retroactively make the
        # unchanged baseline unloadable.
        if requires_top_level_index_digest(manifest):
            top_level_hash = str(
                info.get("manifest_top_level_semantic_index_sha256", "")
            ).strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", top_level_hash):
                raise RuntimeError("资料包隔离校验失败：正式项目缺少顶层语义索引哈希。")
            if top_level_hash != str(info.get("semantic_index_sha256", "")).strip().lower():
                raise RuntimeError("资料包隔离校验失败：顶层语义索引哈希与实际文件不一致。")
        if bool(manifest.get("semantic_identity_required", False)):
            self._require_semantic_identity(expected, manifest, info)
        return info

    def _require_semantic_identity(
        self,
        project_id: str,
        manifest: dict[str, object],
        info: dict[str, object],
    ) -> None:
        """Verify that a strict pack's vector rows belong to its own library.

        File hashes alone cannot detect a semantically valid index copied from
        another project and re-listed in a new manifest.  Strict packs bind the
        NPZ metadata and exact non-local entry-id set to the active project,
        answer library and context hash.
        """

        if self.semantic_index_path is None or not self.semantic_index_path.is_file():
            raise RuntimeError("资料包隔离校验失败：严格项目语义索引文件不存在。")
        try:
            import numpy as np

            with np.load(self.semantic_index_path, allow_pickle=False) as data:
                raw_metadata = data["metadata"].item()
                actual_entry_ids = tuple(str(value) for value in data["entry_ids"].tolist())
                actual_patterns = tuple(str(value) for value in data['patterns'].tolist()) if 'patterns' in data else ()
            metadata = json.loads(str(raw_metadata))
        except Exception as exc:  # noqa: BLE001 - strict packs fail closed
            raise RuntimeError("资料包隔离校验失败：语义索引元数据无法读取。") from exc
        if not isinstance(metadata, dict):
            raise RuntimeError("资料包隔离校验失败：语义索引元数据格式无效。")
        if str(metadata.get("project_id", "")).strip() != project_id:
            raise ForeignSemanticIndex(metadata.get("project_id"), self.semantic_index_path.name)
        declared_epoch = str(manifest.get("pack_epoch", "")).strip().lower()
        index_epoch = str(metadata.get("pack_epoch", "")).strip().lower()
        # ``pack_epoch`` was added after some indexed packs had already been
        # generated.  The field is deliberately optional for those legacy
        # indexes because putting the derived epoch into the NPZ metadata can
        # create a self-referential hash cycle.  When both sides declare an
        # epoch, however, validate it strictly so a copied index cannot pass
        # as the current pack.
        if declared_epoch and index_epoch:
            if not re.fullmatch(r"[0-9a-f]{64}", index_epoch) or declared_epoch != index_epoch:
                raise RuntimeError("资料包隔离校验失败：语义索引 pack_epoch 与当前资料包不一致。")
        answer_hash = str(info.get("answer_library_sha256", "")).strip().lower()
        if semantic_answer_library_sha256(metadata) != answer_hash:
            raise RuntimeError("资料包隔离校验失败：语义索引未绑定当前答案库。")
        context_hash = str(manifest.get("pack_sha256", "")).strip().lower()
        if context_hash and str(metadata.get("context_sha256", "")).strip().lower() != context_hash:
            raise RuntimeError("资料包隔离校验失败：语义索引未绑定当前资料上下文。")
        calculated_ids_hash = sha256("\n".join(actual_entry_ids).encode("utf-8")).hexdigest()
        if calculated_ids_hash != str(metadata.get("entry_ids_sha256", "")).strip().lower():
            raise RuntimeError("资料包隔离校验失败：语义索引 entry-id 集合哈希不一致。")
        semantic_manifest = manifest.get("semantic_index", {})
        if isinstance(semantic_manifest, dict):
            for key in ("record_count", "entry_ids_sha256", "project_id", "answer_library_sha256", "context_sha256"):
                expected_value = semantic_manifest.get(key)
                if expected_value in (None, ""):
                    continue
                actual_value = metadata.get(key)
                if str(actual_value).strip().lower() != str(expected_value).strip().lower():
                    raise RuntimeError(f"资料包隔离校验失败：语义索引元数据字段 {key} 不一致。")
        expected_ids = {
            entry.entry_id
            for entry in self._entries()
            if entry.response_policy != "LOCAL_FINAL"
        }
        multi_pattern = metadata.get('row_layout') == 'entry_pattern_rows_v1'
        if multi_pattern:
            patterns_by_id = {entry.entry_id: set(entry.patterns) | set(entry.semantic_patterns) for entry in self._entries()
                              if entry.response_policy != 'LOCAL_FINAL'}
            if len(actual_entry_ids) != len(actual_patterns):
                raise RuntimeError('资料包隔离校验失败：语义题号与问法行数不一致。')
            rows = tuple(zip(actual_entry_ids, actual_patterns, strict=True))
            row_keys = tuple((entry_id, normalize_question(pattern)) for entry_id, pattern in rows)
            if (len(rows) != len(set(rows))
                    or any(not pattern or pattern not in patterns_by_id.get(entry_id, set())
                           for entry_id, pattern in row_keys)):
                raise RuntimeError('资料包隔离校验失败：语义问法不属于对应条目或行重复。')
            row_hash = sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            if row_hash != metadata.get('entry_pattern_rows_sha256'):
                raise RuntimeError('资料包隔离校验失败：语义题号与问法绑定哈希不一致。')
            if int(metadata.get('record_count', -1)) != len(rows):
                raise RuntimeError('资料包隔离校验失败：语义索引实际行数不一致。')
        if (not multi_pattern and len(actual_entry_ids) != len(set(actual_entry_ids))) or set(actual_entry_ids) != expected_ids:
            raise RuntimeError("资料包隔离校验失败：语义索引行与当前答案库条目不一致。")

    def package_info(self) -> dict[str, object]:
        """Return small, non-sensitive diagnostics for the active answer pack.

        The UI uses this to prove which library was loaded at startup. The
        manifest is advisory; the hash is calculated from the bytes actually
        read by this process, so a stale manifest cannot make an old library
        look current.
        """

        isolation = self.isolation_info()
        answer_hash = str(isolation["answer_library_sha256"])
        entries = self._entries()
        fixed_entries = tuple(entry for entry in entries if entry.response_policy == "LOCAL_FINAL")
        fallback_alias_count = sum(len(entry.patterns) for entry in fixed_entries)
        fixed_catalog = self.fixed_answer_catalog()
        manifest = self._manifest_data()
        manifest_semantic_hash = str(isolation["manifest_semantic_index_sha256"])
        model_hash = self._effective_asset_hash("semantic_model", self.semantic_model_path)
        return {
            "project_id": str(manifest.get("project_id", "")),
            "pack_version": str(manifest.get("pack_version", "")),
            "fixed_intent_count": int(
                manifest.get("fixed_intent_count", len(fixed_entries)) or len(fixed_entries)
            ),
            "fixed_alias_count": int(
                manifest.get("fixed_alias_count", fallback_alias_count) or fallback_alias_count
            ),
            "matcher_version": str(manifest.get("matcher_version", MATCHER_VERSION)),
            "answer_library_sha256": answer_hash,
            "manifest_answer_library_sha256": str(manifest.get("answer_library_sha256", "")),
            "manifest_semantic_index_sha256": manifest_semantic_hash,
            "fixed_catalog_char_count": len(fixed_catalog),
            "fixed_catalog_sha256": sha256(fixed_catalog.encode("utf-8")).hexdigest()
            if fixed_catalog
            else "",
            "semantic_index_present": bool(isolation["semantic_index_present"]),
            "semantic_model_present": bool(model_hash),
            "semantic_index_sha256": str(isolation["semantic_index_sha256"]),
            "semantic_model_sha256": model_hash,
            "pack_epoch": self._pack_epoch,
            "material_fingerprint": self._material_fingerprint,
            "semantic_index_record_count": int(
                (manifest.get("semantic_index") or {}).get("record_count", 0)
                if isinstance(manifest.get("semantic_index"), dict)
                else 0
            ),
        }

    def _entries(self) -> tuple[_Entry, ...]:
        if self._snapshot_frozen:
            return self._cached_entries
        manifest = self._manifest_data()
        routing = manifest.get('routing', {})
        strict = isinstance(routing, dict) and routing.get('runtime_isolation') == 'strict'
        try:
            stat = self.path.stat()
        except OSError:
            self._cached_signature = None
            self._cached_entries = ()
            self._runtime_answer_source = None
            self._load_error = "answer_library_missing"
            return ()
        json_path = self.path.with_suffix(".json")
        try:
            json_stat = json_path.stat() if json_path.is_file() else None
        except OSError:
            json_stat = None
        signature = (
            stat.st_mtime_ns,
            stat.st_size,
            json_stat.st_mtime_ns if json_stat is not None else 0,
            json_stat.st_size if json_stat is not None else 0,
            *(self._manifest_cache_signature or ()),
        )
        if signature == self._cached_signature:
            return self._cached_entries

        raw: object = {}
        self._load_error = ""
        self._runtime_answer_source = None
        source = None
        loaded = False
        expected_json_hash = str(manifest.get('answer_library_json_sha256', '')).strip().lower()
        # A strict pack declares its runtime representation by content. Copying
        # or restoring that pack must not change which answers are admitted.
        use_json = (json_stat is not None or bool(expected_json_hash)) if strict else (
            json_stat is not None and json_stat.st_mtime_ns >= stat.st_mtime_ns
        )
        if use_json:
            if strict and (json_stat is None or not re.fullmatch(r'[0-9a-f]{64}', expected_json_hash)):
                self._load_error = "answer_library_json_identity_mismatch"
                self._cached_signature = signature
                self._cached_entries = ()
                return ()
            try:
                data = _read_bounded_bytes(json_path, maximum_bytes=_MAX_ANSWER_LIBRARY_BYTES)
                digest = sha256(data).hexdigest()
                if strict and digest != expected_json_hash:
                    self._load_error = "answer_library_json_identity_mismatch"
                    self._cached_signature = signature
                    self._cached_entries = ()
                    return ()
                raw = json.loads(
                    data.decode("utf-8"),
                    object_pairs_hook=_unique_answer_json_keys if strict else None,
                ) or {}
                del data
                source = (json_path, digest)
                loaded = True
            except (OSError, ValueError, RecursionError):
                self._load_error = "answer_library_json_invalid"
                if strict:
                    self._cached_signature = signature
                    self._cached_entries = ()
                    return ()
        if strict or not loaded:
            try:
                data = _read_bounded_bytes(self.path, maximum_bytes=_MAX_ANSWER_LIBRARY_BYTES)
                yaml_digest = sha256(data).hexdigest()
                expected_yaml_digest = str(manifest.get("answer_library_sha256", "")).strip().lower()
                if strict and expected_yaml_digest and yaml_digest != expected_yaml_digest:
                    return self._reject_entries(signature, "answer_library_yaml_identity_mismatch")
                authored = (
                    parse_authored_answer_library(data)
                    if strict else yaml.safe_load(data.decode("utf-8"))
                )
                del data
            except Exception:  # noqa: BLE001 - a broken pack must not crash the GUI
                return self._reject_entries(signature, "answer_library_yaml_invalid")
            if loaded:
                # A manifest may name hashes for two independently edited files.
                # Bind the runtime representation to the original, verified YAML
                # using parsed values so key order and indentation stay immaterial.
                try:
                    if not answer_library_documents_equal(authored, raw):
                        return self._reject_entries(signature, "answer_library_json_derivation_mismatch")
                except RecursionError:
                    return self._reject_entries(signature, "answer_library_json_derivation_mismatch")
            else:
                raw = authored or {}
                source = (self.path, yaml_digest)
            del authored
        items = raw.get("answers", []) if isinstance(raw, dict) else []
        strict_ids = None
        if strict:
            if not isinstance(raw, dict) or not isinstance(raw.get("answers"), list):
                return self._reject_entries(signature, "answer_library_entry_id_invalid")
            try:
                strict_ids = strict_answer_card_ids(items)
            except ValueError as exc:
                return self._reject_entries(signature, str(exc))
        try:
            topics = manifest_topics(manifest)
        except PackRegistryError:
            topics = ()
        ownership = ResumeTopicOwnership(topics)
        entries: list[_Entry] = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            try:
                bodies = strict_answer_card_material(item) if strict else authored_answer_durations(item)
            except ValueError as exc:
                return self._reject_entries(signature, str(exc))
            category = str(item.get("category", "general")).strip()
            aliases = item.get("match_aliases", {})
            aliases = aliases if isinstance(aliases, dict) else {}
            raw_patterns = answer_question_patterns(item)
            patterns = tuple(
                dict.fromkeys(
                    normalized for pattern in raw_patterns
                    if (normalized := normalize_question(pattern))
                )
            )
            response_policy = str(item.get("response_policy", "LOCAL_THEN_DEEPSEEK")).strip().upper()
            if response_policy not in {"LOCAL_FINAL", "LOCAL_THEN_DEEPSEEK"}:
                if strict:
                    return self._reject_entries(signature, "answer_library_response_policy_invalid")
                response_policy = "LOCAL_THEN_DEEPSEEK"
            rule = item.get("fixed_route")
            compiled = None
            if response_policy == "LOCAL_FINAL":
                try:
                    compiled = _compile_fixed_full_question_forms(rule)
                except ValueError as exc:
                    return self._reject_entries(signature, str(exc))
                if compiled is None and routing.get("declarative_fixed_full_question_forms_required") is True:
                    return self._reject_entries(signature, "fixed_full_question_forms_missing")
                if routing.get("declarative_fixed_routes_required") is True and not has_required_fixed_route(rule):
                    return self._reject_entries(signature, "declarative_fixed_route_missing")
            pronunciation_notes = tuple(
                str(value).strip()
                for value in item.get("pronunciation_notes", [])
                if str(value).strip()
            )
            code_card = item.get("code_card")
            if not isinstance(code_card, dict):
                code_card = None
            if patterns and bodies.rapid:
                entry_id = (strict_ids[index] if strict_ids is not None
                            else str(item.get("id", f"legacy-{index + 1:03d}")).strip())
                evidence_ids = tuple(str(value) for value in item.get("evidence_ids", []))
                topic_owner = None
                if response_policy == "LOCAL_FINAL" and topics:
                    # Keep field boundaries and authored name spacing before matcher normalization.
                    topic_owner = combine_topic_owners((
                        ownership.card_id_owner(entry_id),
                        *(ownership.owner(value, heading=True)
                          for value in (category, *raw_patterns, *evidence_ids)),
                    ))
                opener_zh = str(item.get("opener_10_15s_zh", item.get("opener_10_15s", ""))).strip()
                opener_en = str(item.get("opener_10_15s_en", "")).strip()
                opener = _make_opener(opener_zh or bodies.rapid)
                entries.append(
                    _Entry(
                        entry_id=entry_id,
                        category=category,
                        patterns=patterns,
                        required_terms=tuple(normalize_question(str(term)) for term in item.get("required_terms", []) if normalize_question(str(term))),
                        required_any_terms=tuple(normalize_question(str(term)) for term in item.get("required_any_terms", []) if normalize_question(str(term))),
                        forbidden_terms=tuple(normalize_question(str(term)) for term in item.get("forbidden_terms", []) if normalize_question(str(term))),
                        answer_30s=bodies.rapid,
                        answer_60s=bodies.medium,
                        answer_90s=bodies.detail,
                        follow_up_points=tuple(str(point) for point in item.get("followups", item.get("followup_points", []))),
                        evidence_ids=evidence_ids,
                        opener_10_15s=opener,
                        hard_negatives=tuple(
                            normalize_question(str(value))
                            for value in [
                                *(item.get("hard_negatives", []) or []),
                                *(aliases.get("hard_negatives", []) or []),
                            ]
                            if normalize_question(str(value))
                        ),
                        confirmed_facts=tuple(
                            str(value).strip()
                            for value in item.get("confirmed_facts", [])
                            if str(value).strip()
                        ),
                        forbidden_claims=tuple(
                            str(value).strip()
                            for value in item.get("forbidden_claims", [])
                            if str(value).strip()
                        ),
                        response_policy=response_policy,  # type: ignore[arg-type]
                        display_warning=" ".join(str(item.get("display_warning", "")).split())[:300],
                        fact_level=str(item.get("fact_level", "")).strip(),
                        answer_60s_zh=bodies.medium_zh,
                        answer_60s_en=bodies.medium_en,
                        opener_10_15s_zh=opener_zh or opener,
                        opener_10_15s_en=opener_en,
                        chinese_translation=str(item.get("chinese_translation", "")).strip(),
                        pronunciation_notes=pronunciation_notes,
                        code_card=code_card,
                        duration_tolerant=bool(aliases.get("strip_duration_suffix", False)),
                        fixed_route=dict(rule) if isinstance(rule, dict) else None,
                        fixed_route_full_question_forms=compiled,
                        semantic_patterns=tuple(dict.fromkeys(
                            normalize_question(value) for value in (item.get('semantic_queries') or [])
                            if isinstance(value, str) and normalize_question(value)
                        )) if isinstance(item.get('semantic_queries', []), list) else (),
                        topic_owner=topic_owner,
                    )
                )
        self._cached_signature = signature
        self._cached_entries = tuple(entries)
        self._resume_topic_ids = frozenset(topic.project_id for topic in topics)
        self._runtime_answer_source = source
        self._fixed_catalog_signature = None
        self._fixed_catalog_cache = None
        return self._cached_entries

    def _reject_entries(self, signature: tuple[int, ...], code: str) -> tuple[_Entry, ...]:
        self._load_error = code
        self._cached_signature = signature
        self._cached_entries = ()
        self._fixed_catalog_signature = None
        self._fixed_catalog_cache = None
        return ()

    def fixed_card_index(self) -> tuple[tuple[str, str], ...]:
        """Read the names of fixed cards eligible for this pack's catalog review."""
        return tuple((entry.entry_id, entry.category) for entry in self._entries()
                     if entry.response_policy == "LOCAL_FINAL")

    def fixed_card_original(self, card_id: str) -> tuple[Path, str, str] | None:
        """Return the admitted source path, digest and canonical body of one fixed card."""
        selected = card_id.strip()
        if not selected:
            return None
        matches = tuple(entry for entry in self._entries()
                        if entry.response_policy == "LOCAL_FINAL" and entry.entry_id == selected)
        source = self._runtime_answer_source
        if source is None or len(matches) != 1:
            return None
        return (*source, matches[0].canonical_fixed_body)

    def fixed_card_display_warning(self, card_id: object) -> str:
        """Return current-pack UI warning metadata for a selected fixed card."""

        selected = str(card_id or "").strip()
        if not selected or selected.upper() == "NONE":
            return ""
        for entry in self._entries():
            if entry.entry_id == selected and entry.response_policy == "LOCAL_FINAL":
                return entry.display_warning
        return ""

    def fixed_candidates(
        self,
        question: str,
        *,
        limit: int = 3,
        topic_project_id: str | None = None,
        revision_added_text: str = "",
    ) -> tuple[LibraryMatch, ...]:
        """Return at most three ranked suggestions from eligible fixed routes."""
        return self._eligible_fixed_matches(
            question, limit=min(3, int(limit)), topic_project_id=topic_project_id,
            revision_added_text=revision_added_text,
        )

    def fixed_route_ids(
        self, question: str, *, topic_project_id: str | None = None,
        revision_added_text: str = "",
    ) -> tuple[str, ...]:
        """Authorise current-question routes independently of ranking hints."""
        return tuple(item.entry_id for item in self._eligible_fixed_matches(
            question, limit=128, topic_project_id=topic_project_id,
            revision_added_text=revision_added_text,
        ))

    def _eligible_fixed_matches(
        self,
        question: str,
        *,
        limit: int = 3,
        topic_project_id: str | None = None,
        revision_added_text: str = "",
    ) -> tuple[LibraryMatch, ...]:
        """Return a small whitelist of fixed cards that may fit ``question``.

        Exact authored aliases remain strongest.  Natural, longer interview
        wording is admitted only by the explicit intent rules above.  This
        method never returns dynamic cards and never authorizes a local final
        answer by itself.
        """

        # The exact same-scope added clause is supplied by the logical
        # question store. The old fixed-card trigger remains in the merged
        # text, but this revision must answer the new clause rather than
        # replay an entire card that was written for revision zero.
        if str(revision_added_text or "").strip():
            return ()
        target = normalize_question(question)
        if not target or int(limit) <= 0 or explicit_question_parts(question):
            return ()
        if self._is_global_hard_negative(question, target):
            return ()
        ranked: list[tuple[float, MatchKind, _Entry]] = []
        for entry in self._entries():
            if entry.response_policy != "LOCAL_FINAL":
                continue
            if topic_project_id is not None and not self._fixed_entry_allowed_for_topic(
                entry,
                topic_project_id,
            ):
                continue
            # Keep broad paraphrases for exclusion only. They cannot supply
            # positive evidence for a fixed alias.
            if entry.hard_negatives:
                excluded_forms = _matching_forms(
                    target, duration_tolerant=entry.duration_tolerant, category=entry.category,
                )
                if any(negative and negative in form for form in excluded_forms for negative in entry.hard_negatives):
                    continue
            if any(term in target for term in _applicable_terms(entry.forbidden_terms, target)):
                continue
            forms = _matching_forms(target, duration_tolerant=entry.duration_tolerant)
            exact_form = next((form for form in forms if form in entry.patterns), None)
            if exact_form is not None:
                match_kind: MatchKind = (
                    "EXACT_ALIAS" if exact_form == target else "DURATION_NORMALIZED_EXACT"
                )
                score = _fixed_manifest_route_score(target, entry, exact_alias=True)
            else:
                score = _fixed_candidate_rule_score(target, entry)
                match_kind = "HIGH_CONFIDENCE_FUZZY"
            if score < 0.90:
                continue
            ranked.append((score, match_kind, entry))

        ranked.sort(key=lambda item: (-item[0], item[2].entry_id))
        matches: list[LibraryMatch] = []
        for score, match_kind, entry in ranked[: min(128, max(1, int(limit)))]:
            matches.append(
                LibraryMatch(
                    entry_id=entry.entry_id,
                    category=entry.category,
                    answer_30s=entry.answer_30s,
                    answer_60s=entry.answer_60s,
                    answer_90s=entry.answer_90s,
                    follow_up_points=entry.follow_up_points,
                    evidence_ids=entry.evidence_ids,
                    score=score,
                    opener_10_15s=entry.opener_10_15s,
                    confirmed_facts=entry.confirmed_facts,
                    forbidden_claims=entry.forbidden_claims,
                    response_policy=entry.response_policy,
                    fact_level=entry.fact_level,
                    answer_60s_zh=entry.answer_60s_zh,
                    answer_60s_en=entry.answer_60s_en,
                    opener_10_15s_zh=entry.opener_10_15s_zh,
                    opener_10_15s_en=entry.opener_10_15s_en,
                    chinese_translation=entry.chinese_translation,
                    pronunciation_notes=entry.pronunciation_notes,
                    code_card=entry.code_card,
                    match_kind=match_kind,
                )
            )
        return tuple(matches)

    def fixed_answer_catalog(self, candidate_ids: tuple[str, ...] | None = None) -> str:
        """Return the rendered authored catalog for read-only and older callers."""

        return self.fixed_answer_catalog_snapshot(candidate_ids).rendered

    def fixed_answer_catalog_snapshot(self, candidate_ids: tuple[str, ...] | None = None) -> FixedAnswerCatalog:
        """Freeze complete authored cards and their display text from one library read."""
        entries = self._entries()
        signature = self._cached_signature
        if (candidate_ids is None and signature == self._fixed_catalog_signature
                and self._fixed_catalog_cache is not None):
            return self._fixed_catalog_cache
        allowed_ids = None
        if candidate_ids is not None:
            allowed_ids = set(dict.fromkeys(str(value).strip() for value in candidate_ids if str(value).strip()))
        fixed_entries = tuple(
            entry
            for entry in entries
            if entry.response_policy == "LOCAL_FINAL"
            and (allowed_ids is None or entry.entry_id in allowed_ids)
        )
        cards: list[FixedAnswerCard] = []
        for entry in fixed_entries:
            aliases = "；".join(entry.patterns) or "（无）"
            confirmed = "；".join(entry.confirmed_facts) or "（无额外已确认事实）"
            forbidden = "；".join(entry.forbidden_claims) or "（无）"
            # A fixed card has exactly one remote authority: its detailed
            # canonical body.  Short historical variants are useful only for
            # local display/backward compatibility; including them alongside
            # the canonical body makes the remote card authority ambiguous
            # and can select an obsolete short answer.  The controller and
            # terminal proof gate also prefer answer_90s, so the catalog must
            # carry that same single source of truth.
            metadata = (
                f"类别：{entry.category}\n"
                f"事实等级：{entry.fact_level or '未标注'}\n"
                f"识别问法（仅用于判断当前问题意图）：{aliases}\n"
                f"已确认事实边界：{confirmed}\n"
                f"禁止声称：{forbidden}"
            )
            cards.append(FixedAnswerCard(entry.entry_id, entry.canonical_fixed_body or "（未提供）", metadata))
        catalog = FixedAnswerCatalog(tuple(cards))
        if candidate_ids is None:
            self._fixed_catalog_signature = signature
            self._fixed_catalog_cache = catalog
        return catalog

    def match(self, question: str, threshold: float = 0.88, margin: float = 0.10) -> LibraryMatch | None:
        target = normalize_question(question)
        if not target:
            return None
        # This is a pack-wide safety barrier, not only a fixed-card rule.
        # Keeping it before exact aliases makes ``match`` and
        # ``fixed_candidates`` agree, so a hard-negative cannot accidentally
        # surface a personal card through the fast exact-match path.
        if self._is_global_hard_negative(question, target):
            return None
        entries = self._entries()
        multi_intent = bool(explicit_question_parts(question))
        # A unique, explicitly authored question pattern is stronger evidence
        # than a margin comparison against a nearby generated card.  Without
        # this fast path, a canonical question can be rejected merely
        # because another card shares a long technical prefix.  Multiple
        # exact owners remain ambiguous and continue through the safe-drop
        # path below.
        exact_entries: list[tuple[_Entry, MatchKind]] = []
        for entry in entries:
            if multi_intent and entry.response_policy == "LOCAL_FINAL":
                continue
            forms = _matching_forms(
                target,
                duration_tolerant=entry.duration_tolerant,
                category=entry.category,
            )
            required_terms = _applicable_terms(entry.required_terms, target)
            required_any_terms = _applicable_terms(entry.required_any_terms, target)
            if required_terms and not all(term in target for term in required_terms):
                continue
            if required_any_terms and not any(term in target for term in required_any_terms):
                continue
            if any(term in target for term in _applicable_terms(entry.forbidden_terms, target)):
                continue
            matched_form = next((form for form in forms if form in entry.patterns), None)
            if matched_form is None or any(form in entry.hard_negatives for form in forms):
                continue
            match_kind: MatchKind = (
                "EXACT_ALIAS" if matched_form == target else "DURATION_NORMALIZED_EXACT"
            )
            exact_entries.append((entry, match_kind))
        if len(exact_entries) == 1:
            entry, match_kind = exact_entries[0]
            return LibraryMatch(
                entry_id=entry.entry_id,
                category=entry.category,
                answer_30s=entry.answer_30s,
                answer_60s=entry.answer_60s,
                answer_90s=entry.answer_90s,
                follow_up_points=entry.follow_up_points,
                evidence_ids=entry.evidence_ids,
                score=1.0,
                opener_10_15s=entry.opener_10_15s,
                confirmed_facts=entry.confirmed_facts,
                forbidden_claims=entry.forbidden_claims,
                response_policy=entry.response_policy,
                fact_level=entry.fact_level,
                answer_60s_zh=entry.answer_60s_zh,
                answer_60s_en=entry.answer_60s_en,
                opener_10_15s_zh=entry.opener_10_15s_zh,
                opener_10_15s_en=entry.opener_10_15s_en,
                chinese_translation=entry.chinese_translation,
                pronunciation_notes=entry.pronunciation_notes,
                code_card=entry.code_card,
                match_kind=match_kind,
            )
        if len(exact_entries) > 1:
            return None
        semantic_scores: dict[str, float] = {}
        semantic = self._semantic_index()
        if semantic is not None:
            try:
                # Semantic retrieval is a paraphrase aid for dynamic cards.
                # Fixed personal cards remain exact-alias-only below.
                for hit in semantic.search(target, limit=_SEMANTIC_SEARCH_LIMIT):
                    semantic_scores[hit.entry_id] = max(
                        semantic_scores.get(hit.entry_id, 0.0), hit.score
                    )
            except Exception:
                # A missing/corrupt optional model must degrade to the proven
                # lexical path, never make an interview question fail.
                semantic_scores = {}

        # First use the vector signal.  The previous implementation applied
        # required_any_terms before looking at the vector, so an ASR phrase
        # such as “时钟不一样的时候数据怎么保证不丢” could never reach the
        # authored CDC card because it did not literally contain “跨时钟域”.
        # A semantic hit may relax that gate only at a higher threshold and
        # only for a dynamic card; it can never authorize LOCAL_FINAL.
        semantic_candidates: list[tuple[float, float, _Entry]] = []
        for entry in entries:
            if entry.response_policy == "LOCAL_FINAL":
                continue
            semantic_score = semantic_scores.get(entry.entry_id, 0.0)
            if semantic_score < _SEMANTIC_MATCH_THRESHOLD:
                continue
            required_terms = _applicable_terms(entry.required_terms, target)
            required_any_terms = _applicable_terms(entry.required_any_terms, target)
            terms_ok = (
                (not required_terms or all(term in target for term in required_terms))
                and (not required_any_terms or any(term in target for term in required_any_terms))
            )
            if not terms_ok and semantic_score < _SEMANTIC_MISSING_TERM_THRESHOLD:
                continue
            if any(term in target for term in _applicable_terms(entry.forbidden_terms, target)):
                continue
            forms = _matching_forms(
                target,
                duration_tolerant=entry.duration_tolerant,
                category=entry.category,
            )
            lexical_score = max(
                (self._score(form, pattern) for form in forms for pattern in entry.patterns),
                default=0.0,
            )
            negative_score = max(
                (self._score(form, pattern) for form in forms for pattern in entry.hard_negatives),
                default=0.0,
            )
            if (
                entry.hard_negatives
                and negative_score > 0.70
                and negative_score >= max(0.0, lexical_score - 0.02)
            ):
                continue
            signal_score = _topic_signal_score(target, entry.patterns)
            bridge_bonus = 0.025 if signal_score >= 0.5 else 0.0
            base_score = max(semantic_score, lexical_score)
            semantic_candidates.append((base_score + bridge_bonus, base_score, entry))

        semantic_candidates.sort(key=lambda item: item[0], reverse=True)
        if semantic_candidates:
            ranked_score, score, entry = semantic_candidates[0]
            next_ranked_score = semantic_candidates[1][0] if len(semantic_candidates) > 1 else 0.0
            curated = _topic_signal_score(target, entry.patterns) >= 0.5
            # Authored bridge cards are allowed to beat a near-tied generated
            # long-tail card.  Otherwise require a clear vector margin so a
            # semantically broad question still goes to DeepSeek as FULL.
            clear_semantic_match = (
                score >= _SEMANTIC_MATCH_THRESHOLD
                and (
                    curated
                    or ranked_score - next_ranked_score >= 0.04
                    or score >= 0.78 and ranked_score - next_ranked_score >= 0.025
                )
            )
            if clear_semantic_match:
                return LibraryMatch(
                    entry_id=entry.entry_id,
                    category=entry.category,
                    answer_30s=entry.answer_30s,
                    answer_60s=entry.answer_60s,
                    answer_90s=entry.answer_90s,
                    follow_up_points=entry.follow_up_points,
                    evidence_ids=entry.evidence_ids,
                    score=score,
                    opener_10_15s=entry.opener_10_15s,
                    confirmed_facts=entry.confirmed_facts,
                    forbidden_claims=entry.forbidden_claims,
                    response_policy=entry.response_policy,
                    fact_level=entry.fact_level,
                    answer_60s_zh=entry.answer_60s_zh,
                    answer_60s_en=entry.answer_60s_en,
                    opener_10_15s_zh=entry.opener_10_15s_zh,
                    opener_10_15s_en=entry.opener_10_15s_en,
                    chinese_translation=entry.chinese_translation,
                    pronunciation_notes=entry.pronunciation_notes,
                    code_card=entry.code_card,
                    match_kind="HIGH_CONFIDENCE_FUZZY",
                )

        # If the vector layer is absent or deliberately ambiguous, retain the
        # old authored topic fallback.  It is intentionally after semantics so
        # a concrete SRAM/CDC question cannot be stolen by a broad data card.
        topic_match = _topic_fallback_entry(target, entries)
        if topic_match is not None:
            entry, topic_score = topic_match
            return LibraryMatch(
                entry_id=entry.entry_id,
                category=entry.category,
                answer_30s=entry.answer_30s,
                answer_60s=entry.answer_60s,
                answer_90s=entry.answer_90s,
                follow_up_points=entry.follow_up_points,
                evidence_ids=entry.evidence_ids,
                score=topic_score,
                opener_10_15s=entry.opener_10_15s,
                confirmed_facts=entry.confirmed_facts,
                forbidden_claims=entry.forbidden_claims,
                response_policy=entry.response_policy,
                fact_level=entry.fact_level,
                answer_60s_zh=entry.answer_60s_zh,
                answer_60s_en=entry.answer_60s_en,
                opener_10_15s_zh=entry.opener_10_15s_zh,
                opener_10_15s_en=entry.opener_10_15s_en,
                chinese_translation=entry.chinese_translation,
                pronunciation_notes=entry.pronunciation_notes,
                code_card=entry.code_card,
                match_kind="HIGH_CONFIDENCE_FUZZY",
            )

        # Finally use lexical fuzzy matching for dynamic cards only.  Fixed
        # cards deliberately never enter this path: their authored aliases
        # above are the sole authority for LOCAL_FINAL.
        candidates: list[tuple[float, _Entry]] = []
        for entry in entries:
            if entry.response_policy == "LOCAL_FINAL":
                continue
            required_terms = _applicable_terms(entry.required_terms, target)
            required_any_terms = _applicable_terms(entry.required_any_terms, target)
            if required_terms and not all(term in target for term in required_terms):
                continue
            if required_any_terms and not any(term in target for term in required_any_terms):
                continue
            if any(term in target for term in _applicable_terms(entry.forbidden_terms, target)):
                continue
            forms = _matching_forms(
                target,
                duration_tolerant=entry.duration_tolerant,
                category=entry.category,
            )
            lexical_score = max(
                (self._score(form, pattern) for form in forms for pattern in entry.patterns),
                default=0.0,
            )
            negative_score = max(
                (self._score(form, pattern) for form in forms for pattern in entry.hard_negatives),
                default=0.0,
            )
            if (
                entry.hard_negatives
                and negative_score > 0.70
                and negative_score >= max(0.0, lexical_score - 0.02)
            ):
                continue
            score = lexical_score
            candidates.append((score, entry))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates or candidates[0][0] < threshold:
            return None
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < margin:
            return None
        score, entry = candidates[0]
        return LibraryMatch(
            entry_id=entry.entry_id,
            category=entry.category,
            answer_30s=entry.answer_30s,
            answer_60s=entry.answer_60s,
            answer_90s=entry.answer_90s,
            follow_up_points=entry.follow_up_points,
            evidence_ids=entry.evidence_ids,
            score=score,
            opener_10_15s=entry.opener_10_15s,
            confirmed_facts=entry.confirmed_facts,
            forbidden_claims=entry.forbidden_claims,
            response_policy=entry.response_policy,
            fact_level=entry.fact_level,
            answer_60s_zh=entry.answer_60s_zh,
            answer_60s_en=entry.answer_60s_en,
            opener_10_15s_zh=entry.opener_10_15s_zh,
            opener_10_15s_en=entry.opener_10_15s_en,
            chinese_translation=entry.chinese_translation,
            pronunciation_notes=entry.pronunciation_notes,
            code_card=entry.code_card,
            match_kind="HIGH_CONFIDENCE_FUZZY",
        )

    def decide(
        self,
        question: str,
        *,
        question_id: str = "",
        question_revision: int = 0,
        bypass_fixed: bool = False,
        threshold: float = 0.88,
        margin: float = 0.10,
        language: str = "auto",
    ) -> LocalAnswerDecision:
        """Return a safe local opener and the DeepSeek route mode.

        A forced re-answer and every uncertain/missed match use ``FULL``.
        The caller can therefore display the opener immediately without
        accidentally presenting an unverified project claim as final.
        """

        safe = _SAFE_OPENER
        if bypass_fixed:
            answer_scope = classify_answer_scope(question)
            return LocalAnswerDecision(
                question_id=question_id,
                intent_id="",
                category=("general_knowledge" if answer_scope == "GENERAL" else "unknown"),
                confidence_score=0.0,
                confidence_band="low",
                route_mode="FULL",
                opener_10_15s=(
                    _general_opener_for(question)
                    if answer_scope == "GENERAL"
                    else _safe_opener_for(question)
                ),
                evidence_ids=(),
                confirmed_facts=(),
                forbidden_claims=(),
                answer_scope=answer_scope,
                answer_language=_answer_language(question, language),
                match_kind="UNMATCHED",
                question_revision=max(0, int(question_revision)),
            )
        matched = self.match(question, threshold=threshold, margin=margin)
        if matched is None:
            answer_scope = classify_answer_scope(question)
            return LocalAnswerDecision(
                question_id=question_id,
                intent_id="",
                category=("general_knowledge" if answer_scope == "GENERAL" else "unknown"),
                confidence_score=0.0,
                confidence_band="low",
                route_mode="FULL",
                opener_10_15s=(
                    _general_opener_for(question)
                    if answer_scope == "GENERAL"
                    else _safe_opener_for(question)
                ),
                evidence_ids=(),
                confirmed_facts=(),
                forbidden_claims=(),
                answer_scope=answer_scope,
                answer_language=_answer_language(question, language),
                match_kind="UNMATCHED",
                question_revision=max(0, int(question_revision)),
            )
        # Scores below this line are useful retrieval hints but not safe
        # enough to expose a specific personal fact before DeepSeek responds.
        high = matched.score >= 0.94
        answer_language = _answer_language(question, language)
        local_final = matched.response_policy == "LOCAL_FINAL" and (
            matched.match_kind in {"EXACT_ALIAS", "DURATION_NORMALIZED_EXACT"}
            or (matched.match_kind == "HIGH_CONFIDENCE_FUZZY" and matched.score >= 0.94)
        )
        if answer_language == "en" and matched.answer_60s_en:
            opener_source = (
                matched.answer_60s_en
                if matched.category in _KNOWLEDGE_CATEGORIES
                else matched.opener_10_15s_en or matched.answer_60s_en
            )
            opener = _make_opener(opener_source)
        elif matched.category in _KNOWLEDGE_CATEGORIES and matched.answer_60s_zh:
            # Course and technical cards often have a deliberately short
            # generic bridge in ``opener_10_15s``.  The first sentence of the
            # authored 60-second answer is more useful to the candidate and
            # still remains fact-bounded because it came from the same card.
            opener = _make_opener(matched.answer_60s_zh)
        else:
            opener = matched.opener_10_15s if high or local_final else safe
        return LocalAnswerDecision(
            question_id=question_id,
            intent_id=matched.entry_id,
            category=matched.category,
            confidence_score=matched.score,
            confidence_band="high" if high else "medium",
            route_mode=("LOCAL_FINAL" if local_final else "CONTINUE" if high else "FULL"),
            opener_10_15s=opener,
            evidence_ids=matched.evidence_ids if high or local_final else (),
            confirmed_facts=matched.confirmed_facts if high or local_final else (),
            forbidden_claims=matched.forbidden_claims if high or local_final else (),
            reference_30s=matched.answer_30s,
            reference_60s=matched.answer_60s,
            reference_90s=matched.answer_90s,
            answer_scope="INTERVIEW",
            response_policy=matched.response_policy,
            answer_language=answer_language,
            answer_60s_zh=matched.answer_60s_zh or matched.answer_60s,
            answer_60s_en=matched.answer_60s_en,
            chinese_translation=matched.chinese_translation,
            pronunciation_notes=matched.pronunciation_notes,
            code_card=matched.code_card,
            match_kind=matched.match_kind,
            question_revision=max(0, int(question_revision)),
        )

    @staticmethod
    def _score(left: str, right: str) -> float:
        if left == right:
            return 1.0
        if left in right or right in left:
            return min(len(left), len(right)) / max(len(left), len(right))
        left_bigrams = {left[index : index + 2] for index in range(max(0, len(left) - 1))}
        right_bigrams = {right[index : index + 2] for index in range(max(0, len(right) - 1))}
        if not left_bigrams or not right_bigrams:
            return 0.0
        return len(left_bigrams & right_bigrams) / len(left_bigrams | right_bigrams)


_SAFE_OPENER = (
    "我会先从这个问题的目标和判断标准说起，再结合输入输出、边界条件和验证方法展开；"
    "涉及个人经历的部分，我只基于已经确认的项目事实来回答。"
)

_GENERAL_OPENER = (
    "我先直接回答这个问题的核心结论，再按定义、原因、例子和限制展开；"
    "如果涉及最新信息，我会把已知事实和不确定性分开说明。"
)

# These are routing anchors, not an attempt to enumerate all knowledge.  A
# question with no local card is still allowed to be an interview question
# when it visibly belongs to the role's technical vocabulary.  Everything
# else receives a general-assistant prompt to avoid applying the candidate's
# first-person interview persona to casual questions.
_INTERVIEW_SCOPE_TERMS = (
    "面试", "面试官", "岗位", "jd", "企业文化", "简历", "候选人", "自我介绍",
    "项目", "实习", "经历", "个人贡献", "团队协作", "个人", "籍贯", "现居", "居住", "家在哪",
    "offer", "考研", "英语口语", "英语能力", "到岗", "工作地点", "上海", "职业规划", "课程", "知识点",
    "fpga", "中值滤波", "中值滤波器", "apb", "sram", "spi", "fifo", "异步fifo", "格雷码", "cpol", "cpha",
    "stm32", "密码锁", "flash", "matlab", "rgb", "yiq", "hsi", "bjt", "从机", "主机", "scl", "sda", "时钟拉伸",
    "ebers", "ltspice", "ai测试", "模型测试", "机器学习", "深度学习", "神经网络",
    "大模型", "llm", "rag", "agent", "多模态", "准确率", "召回率", "精确率",
    "鲁棒性", "泛化", "数据集", "数据质量", "标注", "漂移", "ood", "分布外",
    "推理", "训练", "部署", "量化", "显存", "吞吐", "时延", "p95", "p99", "回归",
    "回归测试", "自动化测试", "测试方案", "测试用例", "缺陷", "故障定位",
    "pytest", "python", "pytorch", "tensorflow", "selenium", "jmeter", "junit",
    "cicd", "ci/cd", "linux", "sql", "接口测试", "性能测试", "压力测试",
    "并发", "api", "websocket", "异步", "验证", "仿真", "时序", "硬件",
    "嵌入式", "数字电路", "模拟电路", "芯片", "asic", "rtl", "cpu", "gpu", "npu", "c语言", "手撕", "代码", "算法",
    "gpio", "通用输入输出", "uart", "i2c", "i2s", "pwm", "adc", "dac",
    "dma", "定时器", "中断", "看门狗", "复用", "上下拉", "开漏", "波特率",
    "setup", "hold", "sta", "综合", "建立时间", "保持时间", "建立时序", "保持时序", "时序约束",
    "有限状态机", "状态机", "锁存器", "触发器", "组合逻辑", "时序逻辑",
    "亚稳态", "跨时钟域", "cdc", "阻塞赋值", "非阻塞赋值", "testbench",
    "测试平台", "边界条件", "混淆矩阵", "f1", "精确率", "准确率", "数据泄漏",
    "过拟合", "欠拟合", "特征工程", "embedding", "transformer", "attention",
    "提示注入", "向量数据库", "召回率", "量化", "蒸馏", "微调", "损失函数", "采样定理", "卷积", "傅里叶", "奈奎斯特", "信噪比", "阻抗匹配", "s参数", "pn结", "mos管", "半导体", "微波", "天线", "电磁场", "通信系统", "数字信号",
)

_SHORT_INTERVIEW_SCOPE_TERMS = tuple(
    term for term in _INTERVIEW_SCOPE_TERMS if term.isascii() and 2 <= len(term) <= 4 and term.isalnum()
)
_OTHER_INTERVIEW_SCOPE_TERMS = tuple(
    term for term in _INTERVIEW_SCOPE_TERMS if term not in _SHORT_INTERVIEW_SCOPE_TERMS
)


def classify_answer_scope(question: str) -> str:
    """Classify an unmatched question without pretending to understand it.

    This coarse boundary chooses the default prompt scope. DeepSeek remains
    responsible for the actual answer, and a fixed card can take precedence.
    """

    target = normalize_question(question)
    if any(term in target for term in _OTHER_INTERVIEW_SCOPE_TERMS):
        return "INTERVIEW"
    boundary_view = normalize_question(question, preserve_term_boundaries=True)
    if any(contains_retrieval_term(boundary_view, term) for term in _SHORT_INTERVIEW_SCOPE_TERMS):
        return "INTERVIEW"
    return "GENERAL"


def _general_opener_for(question: str) -> str:
    """Return a substantive, fact-bounded opener for a general question.

    This is intentionally a small deterministic planner, not a pretend local
    language model.  It contains a few high-confidence everyday facts and
    otherwise turns the actual subject into a useful answer plan.  DeepSeek
    still receives the same question at once and is responsible for the
    complete answer, especially for open-domain or time-sensitive questions.
    """

    raw = " ".join(str(question or "").strip().split())
    target = normalize_question(raw)
    if not target:
        return _make_opener(_GENERAL_OPENER)

    arithmetic = _general_arithmetic_opener(target)
    if arithmetic:
        return _make_opener(arithmetic)
    if any(term in target for term in ("春天", "季节")) and any(
        term in target for term in ("变暖", "变热", "温度", "为什么暖")
    ):
        return _make_opener(
            "核心结论是：春天变暖的原因是地球公转和地轴倾角共同改变了太阳高度与日照时长，"
            "单位面积接收的太阳能增加；我再补充季节差异和例外情况。"
        )
    if "番茄炒蛋" in target:
        return _make_opener(
            "番茄炒蛋的关键是先把鸡蛋炒到刚凝固再盛出，随后炒出番茄汁，最后回锅短时间混合，"
            "这样鸡蛋嫩、番茄有汁；我再补充火候和调味。"
        )
    if "天气" in target:
        return _make_opener(
            "天气判断必须绑定具体地点和日期，不能只凭一句‘今天’下结论；我会先确认位置和时间，"
            "再结合温度、降水、风力和体感给出穿衣或出行建议。"
        )
    if any(term in target for term in ("翻译", "译成英文", "译成中文", "英语怎么说")):
        return _make_opener(
            "翻译不能只做逐字替换，首先要保留原句的事实、语气和上下文，再选择自然表达；"
            "我会给出主译文，并说明容易产生歧义的词。"
        )
    if any(term in target for term in ("什么是", "是什么", "含义", "定义", "什么意思")):
        subject = _general_subject(raw)
        return _make_opener(
            f"关于‘{subject or '这个概念'}’，我会先给出一句准确的核心定义，再说明它解决什么问题、"
            "用一个具体例子解释，最后补充适用边界，而不是只堆术语。"
        )
    if any(term in target for term in ("如何", "怎么", "怎样", "步骤", "方法")):
        subject = _general_subject(raw)
        return _make_opener(
            f"关于‘{subject or '这个问题'}’，最稳妥的做法是先明确目标和限制，再按步骤执行并检查结果；"
            "我会给出可以直接操作的顺序、关键注意点和失败时的替代方案。"
        )
    return _make_opener(
        f"这个问题的核心是先回答‘{_general_subject(raw) or '它本身'}’到底是什么、为什么重要以及如何判断结果；"
        "我会直接给结论，再补充例子、依据和边界，不把回答停在空泛框架上。"
    )


def _general_subject(question: str) -> str:
    value = " ".join(str(question or "").strip().split())
    value = re.sub(
        r"^(请问|请|能否|可以|帮我|告诉我|解释一下|介绍一下|简单说说|为什么|如何|怎么|怎样)",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"(是什么|什么是|什么意思|吗|呢|啊|呀|吧)[？?。！!]*$", "", value)
    return value.strip(" ，,：:；;")[:28]


def _general_arithmetic_opener(question: str) -> str:
    match = re.fullmatch(
        r"([0-9]+(?:\.[0-9]+)?)\s*([+\-×x*/÷])\s*([0-9]+(?:\.[0-9]+)?)",
        question,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    left, operator, right = match.groups()
    a, b = float(left), float(right)
    if operator == "+":
        result = a + b
    elif operator == "-":
        result = a - b
    elif operator in {"×", "x", "*"}:
        result = a * b
    elif b != 0:
        result = a / b
    else:
        return "除数不能为零；我会先说明这个边界，再处理其他条件。"
    rendered = str(int(result)) if result.is_integer() else f"{result:.6g}"
    return f"这个算式可以直接得到明确结果：{left}{operator}{right}={rendered}；我也会说明计算过程并检查单位和边界。"


def _safe_opener_for(question: str) -> str:
    """Build a topic-aware bridge for a miss without inventing experience.

    This is intentionally a planner, not free-form generation: it only chooses
    a bounded, fact-safe speaking frame from the question's visible keywords.
    DeepSeek still supplies the formal answer and receives the original
    question plus this opener and retrieved evidence.
    """

    target = normalize_question(question)
    # A long question may intentionally combine otherwise unrelated layers
    # (for example an FPGA/SPI implementation detail with model evaluation
    # and performance verification).  Give the candidate a neutral bridge
    # that names the structure of the question, but do not bind it to a
    # project or claim a personal implementation.  This keeps the FULL route
    # useful while leaving the factual answer to the remote provider.
    compound_groups = (
        any(term in target for term in ("fpga", "sram", "spi", "fifo", "异步", "时序")),
        any(term in target for term in ("ai", "模型", "数据集", "机器学习", "推理", "训练")),
        any(term in target for term in ("回归", "性能", "p99", "时延", "吞吐", "压测")),
    )
    if sum(compound_groups) >= 2:
        return _make_opener(
            "这是一个组合问题，我会先把各个技术层次拆开，分别说明目标、输入输出和关键约束，"
            "再说明它们之间的接口、验证方法、性能指标和边界；涉及个人经历的部分只引用已确认事实。"
        )
    if "fpga" in target and "sram" in target:
        return _make_opener(
            "这是一个 FPGA 与 SRAM 的组合问题，我会先分开说明像素窗口、存储访问和时序接口，再核对地址边界、读写冲突、吞吐和复位后的状态；"
            "最后用波形、golden 结果和边界样本闭环验证。"
        )
    if "spi" in target and "i2c" in target:
        return _make_opener(
            "SPI和I2C的比较要先看总线结构和时序：SPI通常是全双工、独立片选、速度较高，I2C使用地址、开漏和上拉支持共享；"
            "验证要覆盖连接、仲裁、边界速率和异常恢复。"
        )
    technical_frames = (
        (
            ("gpio", "通用输入输出", "上下拉", "复用"),
            "GPIO是通用输入输出口，核心不只是读写高低电平，还要配置方向、上下拉、复用和电气约束；验证要覆盖默认态、切换、浮空和电平边界。",
        ),
        (
            ("uart", "异步串行"),
            "UART是异步串行通信，按起始位、数据位、校验位和停止位组成帧；验证重点是波特率误差、帧格式、边界字节、丢帧和错误恢复。",
        ),
        (
            ("i2c", "两线式", "开漏"),
            "I2C用开漏线和上拉实现多设备共享，关键是起始停止、地址、ACK、仲裁和时钟拉伸；验证要覆盖无应答、总线忙和总线恢复。",
        ),
        (
            ("pwm", "脉宽调制"),
            "PWM通过周期和占空比控制平均能量，验证不能只看频率，还要检查计数边界、更新时刻、极端占空比和输出毛刺。",
        ),
        (
            ("adc", "模数转换"),
            "ADC把模拟量量化为数字码，关键是参考电压、分辨率、采样保持、量化误差和输入阻抗；验证要覆盖满量程、零点、噪声和过载。",
        ),
        (
            ("dac", "数模转换"),
            "DAC把数字码转换为模拟输出，重点看分辨率、参考值、建立时间、单调性和输出范围；验证要覆盖零码、满码、跳变和负载影响。",
        ),
        (
            ("dma", "直接存储器访问"),
            "DMA让外设与内存直接搬运数据，核心要确认源目的地址、长度、对齐、缓存和完成中断；边界要测零长度、尾包和并发访问。",
        ),
        (
            ("中断", "interrupt"),
            "中断是外设事件通知 CPU 的机制，关键是触发条件、标志清除、优先级和响应时延；验证要覆盖嵌套、丢事件、重复进入和高负载。",
        ),
        (
            ("apb", "外设总线"),
            "APB是低复杂度、非流水的外设总线，访问通常分为 setup 和 access 阶段；验证要看 PSEL、PENABLE、PWRITE、等待/错误响应和读写切换边界。",
        ),
        (
            ("sram", "静态随机存取存储器"),
            "SRAM通过地址、片选、读写控制和数据总线完成存取，关键是建立保持时序、读写冲突、未选中高阻和边界地址；验证要覆盖全地址、数据交替和复位后状态。",
        ),
        (
            ("setup", "hold", "建立时间", "保持时间"),
            "建立时间和保持时间描述数据相对时钟边沿的稳定窗口；验证要结合时序约束、延迟、抖动和最坏角，不能只看功能仿真是否通过。",
        ),
        (
            ("状态机", "有限状态机", "fsm"),
            "状态机把输入事件映射为有限状态和转移，重点是状态覆盖、非法状态恢复、复位初值和输出时序；验证要覆盖转移边界和连续事件。",
        ),
        (
            ("亚稳态", "跨时钟域", "cdc", "metastability"),
            "跨时钟域的核心风险是采样时序不确定和亚稳态传播；常用同步触发器、握手或异步 FIFO，验证要覆盖频率比变化、复位释放和数据不丢不重。",
        ),
        (
            ("阻塞赋值", "非阻塞赋值", "blocking", "nonblocking"),
            "Verilog 中阻塞赋值更接近顺序执行，非阻塞赋值在时钟沿统一更新；验证要看组合/时序职责、竞态、锁存器推断和仿真与综合的一致性。",
        ),
        (
            ("信号完整性", "signal integrity", "串扰", "反射"),
            "信号完整性关注边沿、阻抗、反射、串扰和电源噪声对波形的影响；分析要结合传输线、终端、布局和测量带宽，再用眼图或时域波形判断裕量。",
        ),
        (
            ("卷积", "convolution"),
            "卷积可以理解为用滑动窗口和权重对邻域做加权累加，在图像里对应局部特征提取，在信号里对应系统对输入的响应；验证要看边界填充、步长、维度和参考结果。",
        ),
        (
            ("傅里叶", "fourier", "频域", "fft"),
            "傅里叶分析把时域信号分解到频域，重点是频率分辨率、采样长度、窗函数和混叠；验证要固定采样率与参考信号，并检查幅值、相位和边界泄漏。",
        ),
        (
            ("采样定理", "奈奎斯特", "nyquist"),
            "采样定理要求带限信号的采样频率至少高于最高频率的两倍，并配合抗混叠滤波；验证要改变采样率、频率和滤波边界，观察是否出现不可逆的混叠。",
        ),
        (
            ("信噪比", "snr"),
            "信噪比是信号功率与噪声功率的相对量，必须先统一带宽、功率定义和测量窗口；测试要区分白噪声、窄带干扰和量化噪声，不能只报一个脱离条件的数值。",
        ),
        (
            ("阻抗匹配", "s参数", "反射系数"),
            "阻抗匹配的目标是减少反射并提高功率传输，但实际还要平衡带宽、损耗、噪声和稳定性；验证应结合S参数、频率扫描、负载变化和端口参考面。",
        ),
        (
            ("pn结", "pn 结", "耗尽层", "mos管", "阈值电压"),
            "PN结和MOS器件的行为取决于载流子、势垒、电场和偏置条件；回答时要先说明工作区和假设，再结合伏安特性、温度、工艺参数与边界条件判断，而不能把理想公式当成所有工作区。",
        ),
        (
            ("bjt", "ebers", "晶体管"),
            "BJT分析要先确定发射结和集电结偏置，再判断截止、放大、饱和或反向工作区；Ebers–Moll模型适合把两结电流统一起来，验证时还要区分理想参数、仿真模型和实测边界。",
        ),
        (
            ("selenium", "webdriver", "页面自动化"),
            "Selenium测试的核心是稳定定位、明确等待和可观察断言，不能只依赖固定 sleep；用例要覆盖正常流程、空值、重复点击、异步加载和异常页面，并保留截图、日志与浏览器版本。",
        ),
        (
            ("jmeter", "性能测试计划", "并发用户"),
            "JMeter性能测试要先定义并发模型、阶梯加压和业务成功判据，再同时观察吞吐、错误率、P95/P99时延、资源和稳定性；结果必须区分客户端瓶颈、服务端瓶颈和数据准备问题。",
        ),
        (
            ("ci/cd", "cicd", "持续集成", "持续交付"),
            "CI/CD测试链要把提交、构建、静态检查、单元/接口回归、制品留存和发布门禁串起来；关键不是流水线跑绿，而是失败可定位、环境可复现、结果可审计并能安全回滚。",
        ),
        (
            ("api", "接口测试", "api契约", "接口契约"),
            "API测试要从契约出发，覆盖方法、字段类型、默认值、状态码、鉴权、幂等、超时和错误结构；正常响应只是起点，还要验证空输入、非法参数、重复请求、并发和版本兼容。",
        ),
        (
            ("sql", "数据库查询", "查重", "联表"),
            "SQL相关测试要先明确数据关系和结果判据，再检查过滤、联表、聚合、NULL、重复数据、事务和权限；除了结果正确，还要关注索引、执行计划、并发隔离和大数据量下的时延。",
        ),
        (
            ("linux", "shell", "命令行"),
            "Linux测试环境排查通常按进程、端口、日志、文件权限、磁盘、内存和网络逐层缩小范围；每一步都应记录命令、时间、版本和现象，避免只凭一次重启把问题暂时掩盖。",
        ),
        (
            ("c语言", "手撕", "代码", "算法"),
            "C语言代码题我会先确认输入输出、边界和内存所有权，再写清晰的循环或状态不变量；随后说明时间空间复杂度，并用空输入、单元素、重复值、极值和非法输入做最小验证。",
        ),
        (
            ("混淆矩阵", "precision", "recall", "精确率", "召回率", "f1"),
            "分类指标必须先明确正类和业务代价：混淆矩阵给出 TP、FP、FN、TN，precision 关注预测为正的可靠性，recall 关注正样本漏检，再结合阈值和分层数据判断。",
        ),
        (
            ("数据泄漏", "过拟合", "欠拟合", "ood", "分布外"),
            "模型泛化问题要先排查数据泄漏和训练/测试分布差异，再看过拟合、欠拟合和分布外样本；验证要按时间、设备、用户或场景分层，而不是只报一个总分。",
        ),
        (
            ("rag", "检索增强", "向量数据库", "embedding"),
            "RAG要把召回和生成分开评估：先看切分、向量表示、召回率和引用覆盖，再看生成是否忠实、是否幻觉；还要验证权限隔离、过期知识和提示注入。",
        ),
        (
            ("量化", "int8", "fp16", "蒸馏"),
            "模型压缩不能只看模型文件变小，还要同时比较精度、分布外鲁棒性、吞吐、P95时延、显存和不同设备输出差异，并固定校准集和回滚标准。",
        ),
        (
            ("pytest", "fixture", "parametrize"),
            "Pytest 的核心是把测试输入、环境准备和断言分开：fixture 管理可复用前置，parametrize 覆盖数据变体，断言要具体到输出、异常和边界，并保留失败上下文。",
        ),
    )
    for terms, opener in technical_frames:
        if any(term in target for term in terms):
            return _make_opener(opener)
    # Project names and resume-project combinations must come from the active
    # manifest, topic router and authored cards.  Keeping a historical list
    # here made a generic miss in one company silently sound like another
    # company's FPGA/MATLAB/STM32 experience.
    if any(term in target for term in ("准确", "鲁棒", "泛化", "模型", "数据", "标注", "召回", "推理", "部署", "异构")):
        return _make_opener(
            "我会先明确模型任务、数据和正确判据，再按准确性、鲁棒性、泛化、性能与回归分层说明；涉及个人经历的部分只引用已确认事实。"
        )
    if any(term in target for term in ("pytest", "python", "pytorch", "tensorflow", "selenium", "jmeter", "cicd", "java", "junit")):
        return _make_opener(
            "这部分我会先区分已确认经历和通用方法，再说明如何用固定输入、边界用例、明确断言和结果留痕建立可复现的测试闭环。"
        )
    if any(term in target for term in ("故障", "异常", "超时", "回归", "性能", "并发", "安全", "注入", "压力", "恢复")):
        return _make_opener(
            "我会先固定版本、输入和环境，明确用户可见的失败判据，再从数据、模型、服务、设备和恢复链路逐层定位，最后补回归样本。"
        )
    if any(term in target for term in ("文化", "企业", "岗位", "自我介绍", "优势", "不足", "职业", "实习", "协作", "压力")):
        return _make_opener(
            "我先给出直接结论，再用与当前目标岗位相关的项目证据说明需求拆解、边界验证和协作方式；没有确认的经历会明确区分。"
        )
    return _make_opener(_SAFE_OPENER)


def _make_opener(value: str, maximum_characters: int = 80) -> str:
    """Keep a library answer's first visible piece short and speakable.

    A local opener is displayed immediately after an ASR final while the
    DeepSeek request is running in parallel.  A legacy card containing only a
    short label must therefore be expanded into a fact-safe bridge; otherwise
    the candidate would finish speaking before the remote continuation is
    ready.  This does not generate project facts.
    """

    minimum_characters = 45
    text = " ".join(str(value).split())
    if len(text) < minimum_characters:
        prefix = text.rstrip("。！？；，, ")
        text = (
            f"{prefix}。"
            "我会继续说明目标、实现、验证证据和边界，"
            "没有做过的内容会明确区分，避免把通用原理说成个人经历。"
        )
    if len(text) <= maximum_characters:
        return text
    cut = text[:maximum_characters]
    # Prefer a complete sentence; otherwise leave a natural clause boundary.
    candidates = [cut.rfind(mark) for mark in "。！？；，, "]
    boundary = max(candidates)
    if boundary >= minimum_characters - 1:
        cut = cut[: boundary + 1]
    else:
        cut = cut[:minimum_characters]
    result = cut.rstrip(" ，,；;:")
    if len(result) >= maximum_characters:
        result = result[: maximum_characters - 1]
    return result + "。"


__all__ = [
    "AnswerLibrary",
    "LibraryMatch",
    "LocalAnswerDecision",
    "answer_question_patterns",
    "classify_answer_scope",
    "normalize_question",
    "strict_answer_card_material",
]
