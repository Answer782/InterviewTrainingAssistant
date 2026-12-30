"""Fast in-memory retrieval over the single Codex context pack.

The context pack remains the complete source of truth on disk.  This module
does not discover other files, rewrite the pack, or upload it to a Provider. It
builds a short-lived lexical index for the active interview so each question
can send only the relevant source excerpts to DeepSeek.
"""

from __future__ import annotations

import asyncio
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import chain
from threading import BoundedSemaphore, Event

from ..domain import Evidence, RetrievalBundle
from .chunker import TextChunk, card_heading_tokens, chunk_sections
from .context_pack import ContextPack
from .context_semantic_candidates import ContextSemanticCandidateAdapter
from .project_registry import targets_other_employer
from .query_alias_rules import (
    MAX_QUERY_ALIAS_QUERY_CHARACTERS,
    contains_retrieval_term,
    evaluate_query_alias_rules,
    retrieval_term_edges,
)
from .topic_dossier import MAX_TOPIC_DOSSIER_CHARACTERS
from .topic_ownership import (
    _PROJECT_MARKER_RE,
    ResumeTopicOwnership,
    TopicOwner,
    combine_topic_owners,
    normalize_topic_spacing,
)

DEFAULT_COMPOUND_EVIDENCE_LIMIT = 10

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_LATIN_TERM_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+#./-]*|\d+(?:\.\d+)?")
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})[ \t]+(.+?)\s*$")
_PARAGRAPH_BREAK_RE = re.compile(r"\n(?:[^\S\n]*\n)+")
_COMPOUND_BOUNDARY_RE = re.compile(r"[，,；;。！？?!]|以及|同时|并且|另外|还有|结合")
_COMPOUND_JOINER_RE = re.compile(r"和|与|、")
_COMPOUND_GROUP_LIMIT = 6
_COMPOUND_SPLIT_PROBE_LIMIT = 24


def _query_label(query: str) -> str:
    """Retain the existing compact diagnostics without folding the matching input."""
    return " ".join(query.split())


def _compound_cut_candidates(
    piece: str, terms: frozenset[str], topic_names: frozenset[str],
) -> Iterable[int]:
    if not _COMPOUND_JOINER_RE.search(piece):
        return
    lowered = piece.lower()
    left_ends, right_starts = set(), set()
    for term in terms:
        _check_retrieval_cancelled()
        edges = retrieval_term_edges(lowered, term, whole_name=term in topic_names)
        if edges is not None:
            left_ends.add(edges[0])
            right_starts.add(edges[1])
    if not left_ends:
        return
    prefix = sorted(left_ends)
    suffix = sorted(right_starts)
    previous = None
    # Unicode lowercase may expand a code point. Pair the unchanged joiners
    # by order so scanning uses normalized positions while slicing uses raw.
    for original, folded in zip(
        _COMPOUND_JOINER_RE.finditer(piece), _COMPOUND_JOINER_RE.finditer(lowered), strict=True,
    ):
        _check_retrieval_cancelled()
        left = bisect_right(prefix, folded.start())
        right = bisect_left(suffix, folded.end())
        # A prefix gains a term only after its first end; a suffix loses one
        # only after its last start. Unchanged thresholds imply the same
        # anchor and alias inputs on both sides of these joiners.
        if not left or right == len(suffix) or (left, right) == previous:
            continue
        if len(piece[:original.start()].strip()) < 2 or len(piece[original.end():].strip()) < 2:
            continue
        previous = left, right
        yield original.start()


_CONFIRMED_PROFILE_QUERY = (
    r"自我介绍|介绍(?:一下|下)?(?:你|您)?自己|(?:说说|谈谈)(?:你|您)?(?:自己|的个人情况)|"
    r"\b(?:introduce\s+yourself|tell\s+(?:me|us)\s+(?:(?:a\s+bit|a\s+little|something)\s+)?about\s+yourself)\b|"
    r"(?:你|您)(?:真正)?(?:做过|做到|参与|负责|的(?:经历|项目|贡献|学历|专业|学校|实习))"
)
_PERSONAL_QUERY_RE = re.compile(
    r"候选人|简历|我的经历|你的经历|实习经历|项目经历|我的项目|你的项目|"
    r"我负责|我做过|我参与|教育背景|学校|专业|毕业|" + _CONFIRMED_PROFILE_QUERY,
    re.IGNORECASE,
)
_CONFIRMED_PROFILE_QUERY_RE = re.compile(_CONFIRMED_PROFILE_QUERY, re.IGNORECASE)
_JOB_REQUIREMENTS_RE = re.compile(r"(?:岗位|职位).{0,8}(?:职责|要求)|任职要求")
_CORE_HEADINGS = (
    "候选人基本情况",
    "候选人已确认资料",
    "候选人简历摘录",
    "候选人当前",
    "当前简历",
    "本场事实边界",
    "事实边界与回答规则",
    "已确认技能",
)
_CONFIRMED_PROFILE_HEADINGS = ("已确认个人事实", "当前事实边界", "课程和经验边界")
_PRIORITY_HEADING_RE = re.compile(r"(?:PRIORITY_SOURCE|最高优先级用户资料)", re.IGNORECASE)
_PRIORITY_SOURCE_ID_RE = re.compile(r"PRIORITY_SOURCE\s+([^｜\s]+)", re.IGNORECASE)
_SOURCE_QUESTION_RE = re.compile(
    r"^\s*(?:Q[：:]\s*|面试官[：:]\s*[“\"])(.{2,180}?)[”\"]?\s*$",
    re.IGNORECASE,
)
_SOURCE_CHAPTER_RE = re.compile(r"^\s*[一二三四五六七八九十百]+[、.．]\s*[^。！？?]{2,80}\s*$")
_RETRIEVAL_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="context-retrieval")
_RETRIEVAL_SLOTS = BoundedSemaphore(8)
_RETRIEVAL_STOP: ContextVar[Event | None] = ContextVar("context_retrieval_stop", default=None)


def _check_retrieval_cancelled() -> None:
    stop = _RETRIEVAL_STOP.get()
    if stop is not None and stop.is_set():
        raise asyncio.CancelledError


def _observe_retrieval_result(result: asyncio.Future) -> None:
    if not result.cancelled():
        result.exception()


async def _run_retrieval(operation, *arguments):
    if not _RETRIEVAL_SLOTS.acquire(blocking=False):
        raise RuntimeError("context_retrieval_busy")
    stop = Event()

    def run():
        token = _RETRIEVAL_STOP.set(stop)
        try:
            _check_retrieval_cancelled()
            return operation(*arguments)
        finally:
            _RETRIEVAL_STOP.reset(token)

    try:
        native = _RETRIEVAL_EXECUTOR.submit(run)
    except BaseException:
        _RETRIEVAL_SLOTS.release()
        raise
    # A cancelled executor Future leaves its queue record behind. Let the
    # worker check stop and retire the wrapper before admitting more work.
    native.add_done_callback(lambda _future: _RETRIEVAL_SLOTS.release())
    result = asyncio.wrap_future(native)
    result.add_done_callback(_observe_retrieval_result)
    try:
        return await asyncio.shield(result)
    except asyncio.CancelledError:
        stop.set()
        # Once the native wrapper is running it may already own an inference.
        # If it is still queued, it will see stop before calling the operation.
        if native.running():
            while not result.done():
                try:
                    await asyncio.shield(result)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        raise


_QUERY_STOP_TERMS = frozenset(
    {
        "什么", "怎么", "如何", "为何", "为什么", "哪些", "哪个", "是否", "可以",
        "请问", "介绍", "一下", "简单", "详细", "这个", "那个", "涉及", "相关",
        "问题", "情况", "内容", "方面", "进行", "需要", "设计", "开发", "实现",
        "验证", "测试", "启动", "原理", "机制", "区别", "作用", "以及", "还有",
        "时候", "当前", "项目", "岗位", "公司", "面试", "我们", "你们", "他们",
    }
)
_SHARED_TECHNICAL_LEXICON = frozenset(
    {
        # Universal technical vocabulary only. Company names, role names,
        # resume-project labels and ASR aliases must come from the active
        # manifest, never from this shared runtime module.
        "fpga", "中值滤波",
        "图像", "图像处理", "图像增强", "3x3", "apb", "sram", "golden", "spi", "fifo", "异步fifo",
        "cpol", "cpha", "sclk", "mosi", "miso", "cs", "格雷码", "gray", "cdc",
        "跨时钟域", "亚稳态", "同步器", "stm32", "密码锁", "flash", "superloop",
        "消抖", "短按", "长按", "状态机", "verilog", "systemverilog", "rtl", "testbench",
        "组合逻辑", "时序逻辑", "锁存器", "触发器", "寄存器", "建立时间", "保持时间",
        "时钟树", "复位", "同步复位", "异步复位", "毛刺", "竞争冒险", "流水线",
        "握手", "反压", "吞吐率", "延迟", "带宽", "综合", "sta", "静态时序",
        "形式验证", "功耗", "低功耗", "p&r", "布局布线", "dft", "atpg", "scan",
        "扫描链", "cp", "ft", "晶圆测试", "成品测试", "asic", "soc", "芯片",
        "cmos", "mos", "bjt", "ebers-moll", "ltspice", "matlab",
        "半导体", "数字电路", "模拟电路", "卡诺图", "真值表",
        "阻塞赋值", "非阻塞赋值", "setup", "access", "penable", "psel", "pready",
        "i2c", "scl", "sda", "uart", "can", "amba", "axi", "ahb", "中断", "dma",
        "ram", "rom", "缓存", "指针", "满空", "写满", "读空", "奇偶校验", "crc",
        "仿真", "波形", "vivado", "约束", "时钟域", "频率", "占空比", "抖动",
        "yig", "yiq", "rgb", "hsi", "亮度", "色调", "算法", "c语言",
    }
)
# Qwen commonly spells numbers and near-homophones differently from the
# reviewed pack.  These pairs affect evidence lookup only: the ASR transcript
# and the question sent to DeepSeek retain their original wording.  A target
# is admitted only when it exists in the active pack, so the mapping cannot
# create cross-project evidence or make an unrelated source authoritative.
_REVIEWED_QUERY_EQUIVALENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("修改密码", ("改密", "密码锁")),
    ("图片", ("图像",)),
    ("六十四位存储器", ("sram", "64位")),
    ("十六位像素", ("16位", "像素", "lane")),
    ("红外遥控", ("nec", "红外")),
    ("实体件", ("实体按键",)),
)


def _evidence_fact_key(item: Evidence) -> tuple[str, str]:
    """Deduplicate exact facts while keeping provenance and claim boundaries.

    A reviewed source may occur as an atom, a navigation card and a dynamic
    card projection. Only known metadata wrappers are removed from the
    comparison key; the selected immutable Evidence is never rewritten.
    Internal spaces, punctuation, signs, numbers and factual qualifiers stay
    exact. Explicit fact levels and scopes are part of the identity.
    """

    value = item.text.replace("\r\n", "\n").replace("\r", "\n").strip()
    first_line = value.split("\n", 1)[0]
    fact_match = re.fullmatch(r"事实等级：([A-Za-z0-9_-]+)。适用范围：(.*)", first_line)
    if fact_match:
        fact_level, claim_scope = fact_match.groups()
    elif re.match(r"来源(?:类别)?：PROJECT-[A-Za-z0-9_-]+(?::\d|；)", first_line):
        # Original personal atoms and their source-labelled navigation use
        # the same source_bound contract as a projection without a new scope.
        fact_level, claim_scope = "source_bound", ""
    else:
        fact_level, claim_scope = "unlabelled", ""
    metadata_line = re.compile(
        r"^(?:事实等级：[A-Za-z0-9_-]+。适用范围：[^\n]*|"
        r"来源：PROJECT-[A-Za-z0-9_-]+:\d[\d:;,-]*；主题：[^\n]*|"
        r"来源类别：[A-Za-z0-9_-]+；[^\n]*|"
        r"(?:原文位置|来源位置|检索问法|检索等价问法（只用于本地查找）|复核依据)：[^\n]*)\n"
    )
    for _ in range(16):
        match = metadata_line.match(value)
        if match is None:
            break
        value = value[match.end():].lstrip("\n")
    wrapper_prefix = re.compile(
        r"^(?:可核对的答题依据：|来源核对后的答题依据：|"
        r"原始项目(?:深挖|资料)\s+[A-Za-z0-9_-]+:\d[\d:;,-]*：|"
        r"可直接回答：|你可以这样答：|答：)"
    )
    for _ in range(8):
        match = wrapper_prefix.match(value)
        if match is None:
            break
        value = value[match.end():].lstrip()
    value = re.sub(
        r"\s*只按来源 [A-Za-z0-9_-]+ 展开；未知的岗位和个人经历不补写。\s*$",
        "", value,
    ).strip()
    # A metadata-only record or a tiny ambiguous fragment has no standalone
    # fact identity. Keep its original record separate rather than collapsing
    # distinct source receipts or incomplete conditions into an empty key.
    if len(value) < 16:
        value = item.text
    return (f"{item.source_kind}|{fact_level}|{claim_scope}", value)


def _unique_fact_evidence(
    items: Iterable[Evidence],
    fact_keys: Mapping[str, tuple[str, str]],
    limit: int,
) -> tuple[Evidence, ...]:
    selected: list[Evidence] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = fact_keys[item.evidence_id]
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= limit:
            break
    return tuple(selected)


@dataclass(frozen=True, slots=True)
class ContextPackIndexInfo:
    """Display-safe information about the in-memory index."""

    sha256: str
    char_count: int
    chunk_count: int
    section_count: int


@dataclass(frozen=True, slots=True)
class CompoundQueryGroup:
    """One retrieval group with its untouched original clause references.

    Ordinals are one-based. An anchor split may produce two groups from one
    clause; a merged tail may put several clauses in one bounded group.
    Neither operation establishes semantic coverage of those clauses.
    """

    ordinal: int
    query: str
    clause_ordinals: tuple[int, ...]
    clauses: tuple[str, ...]
    merged_tail: bool = False
    anchor_split: bool = False


class ContextPackRetriever:
    """Retrieve relevant excerpts from one already-loaded ``ContextPack``.

    SQLite FTS remains useful for legacy imported documents.  The Codex pack
    has a separate index because it is the sole fixed input for the active
    interview and must not be confused with a directory scan or a collection
    of independently selected source files.
    """

    def __init__(
        self,
        pack: ContextPack,
        *,
        maximum_characters: int = 900,
        overlap: int = 120,
        semantic_candidates: ContextSemanticCandidateAdapter | None = None,
        semantic_entry_evidence_ids: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.pack = pack
        self._topic_names = frozenset(
            name.strip().lower() for topic in pack.resume_projects
            for name in (topic.label, topic.project_id) if name.strip()
        )
        # The shared vocabulary covers stable interview concepts.  A pack may
        # add a reviewed project/company vocabulary through its manifest; the
        # retriever only accepts those terms when they are also present in the
        # loaded pack, so a stale manifest cannot create evidence by itself.
        self._topic_lexicon = tuple(sorted(
            {
                *_SHARED_TECHNICAL_LEXICON,
                *(str(term).strip().lower() for term in pack.topic_anchors if str(term).strip()),
            },
            key=lambda term: (-len(term), term),
        ))
        self._hard_negatives = tuple(
            str(term).strip().lower()
            for term in pack.retrieval_hard_negatives
            if str(term).strip()
        )
        self._asr_query_aliases = tuple(
            (
                str(canonical).strip().lower(),
                tuple(str(alias).strip().lower() for alias in aliases if str(alias).strip()),
            )
            for canonical, aliases in pack.asr_aliases
            if str(canonical).strip()
        )
        self._topic_ownership = ResumeTopicOwnership(pack.resume_projects)
        priority_headings = None
        if pack.priority_sources is not None:
            priority_headings = {source.heading_offset: source.source_id for source in pack.priority_sources}
            if pack.priority_index_offset >= 0:
                priority_headings[pack.priority_index_offset] = ""
        sections = _markdown_sections(pack.text, priority_headings=priority_headings)
        self.sections = tuple((section.location, section.body) for section in sections)
        chunks = chunk_sections(
            self.sections,
            maximum_characters=max(300, int(maximum_characters)),
            overlap=max(0, min(int(overlap), max(0, int(maximum_characters) - 1))),
            source_ids=tuple(section.source_id for section in sections),
        )
        self._chunks = tuple(self._to_evidence(chunk) for chunk in chunks)
        self._priority_source_ids = {
            evidence.evidence_id: chunk.source_id
            for chunk, evidence in zip(chunks, self._chunks, strict=True) if chunk.source_id
        }
        self._fact_keys = {
            item.evidence_id: _evidence_fact_key(item) for item in self._chunks
        }
        # Count each selectable fact once, using the same body units as the
        # ranked prefix. Markdown headings can outweigh short factual records.
        body_lengths = {}
        for item in self._chunks:
            body_lengths.setdefault(self._fact_keys[item.evidence_id], len(item.text))
        self._half_body_target = (sum(body_lengths.values()) + 1) // 2
        self._legacy_topic_spans: dict[str, list[tuple[int, int]]] = {}
        self._legacy_topic_chunks: dict[str, list[Evidence]] = {}
        self._scoped_navigation: tuple[tuple[_MarkdownSection, tuple[int, ...], tuple[TopicOwner, ...]], ...] = ()
        self._topic_navigation_cache: dict[str, str] = {}
        if pack.resume_projects:
            legacy = not pack.topic_dossiers
            if legacy:
                self._legacy_topic_spans = _legacy_topic_spans(
                    pack.text, self._topic_ownership, priority_headings=priority_headings,
                )
            heading_scopes = tuple(
                combine_topic_owners(self._topic_ownership.owner(title, heading=True) for title in section.headings)
                for section in sections
            )
            # Classify whole source paragraphs before reading overlapping
            # chunks. A suffix cannot lose the marker at its paragraph's start.
            paragraph_scopes = tuple(
                _paragraph_topic_owners(section.body, heading_owner, self._topic_ownership)
                for section, heading_owner in zip(sections, heading_scopes, strict=True)
            )
            self._scoped_navigation = tuple(
                sorted(
                    ((section, *scope)
                     for section, scope in zip(sections, paragraph_scopes, strict=True)
                     if not section.source_question),
                    key=lambda row: row[0].source_id is None,
                ),
            )
            fallback_scopes = tuple(combine_topic_owners(owners) for _ends, owners in paragraph_scopes) if legacy else ()
            chunk_scopes: list[TopicOwner] = []
            for chunk, evidence in zip(chunks, self._chunks, strict=True):
                ends, owners = paragraph_scopes[chunk.section_index]
                first = bisect_right(ends, chunk.section_start)
                last = bisect_left(ends, chunk.section_start + len(chunk.content))
                chunk_scopes.append(combine_topic_owners(owners[first:last + 1]))
                if legacy:
                    section_owner = fallback_scopes[chunk.section_index]
                    if isinstance(section_owner, str) and section_owner not in self._legacy_topic_spans:
                        # Keep the legacy fallback's exact chunk selection. The
                        # whole section has already passed the ownership gate.
                        scope = combine_topic_owners((heading_scopes[chunk.section_index],
                                                      self._topic_ownership.owner(chunk.content[:1200])))
                        if scope == section_owner:
                            self._legacy_topic_chunks.setdefault(section_owner, []).append(evidence)
            self._chunk_project_scopes = tuple(chunk_scopes)
        else:
            self._chunk_project_scopes = (None,) * len(chunks)
        self._core_profile, self._confirmed_profile = self._index_core_profile()
        self._confirmed_profile_ids = frozenset(item.evidence_id for _, item, _ in self._confirmed_profile)
        self._search_locations = tuple(
            item.location
            if item.location.startswith("PRIORITY_SOURCE ")
            else item.location.split(" > ", 1)[-1]
            if " > " in item.location else item.location
            for item in self._chunks
        )
        self._haystacks = tuple(
            normalize_topic_spacing(f"{location}\n{item.text}".lower())
            for location, item in zip(self._search_locations, self._chunks, strict=True)
        )
        self._pack_lower = pack.text.lower()
        self._pack_anchors = tuple(term for term in self._topic_lexicon
                                   if self._contains_anchor(self._pack_lower, term))
        self._reviewed_equivalents = tuple(
            (spoken, tuple(term for term in equivalents if term in self._pack_lower))
            for spoken, equivalents in _REVIEWED_QUERY_EQUIVALENTS
            if any(term in self._pack_lower for term in equivalents)
        )
        self._available_asr_aliases = tuple(
            (canonical, aliases) for canonical, aliases in self._asr_query_aliases
            if self._contains_anchor(self._pack_lower, canonical)
        )
        self._available_alias_canonicals = frozenset(
            term for rule in pack.query_alias_rules for term in rule.canonical_terms
            if self._contains_anchor(self._pack_lower, term)
        )
        self._compound_literal_terms = frozenset({
            *self._pack_anchors,
            *(spoken for spoken, _terms in self._reviewed_equivalents),
            *(alias for _canonical, aliases in self._available_asr_aliases for alias in aliases),
        })
        self._compound_alias_terms = frozenset(
            term for rule in pack.query_alias_rules
            if self._available_alias_canonicals.intersection(rule.canonical_terms)
            for term in (*rule.query_forms, *rule.clause_domain_any, *rule.clause_conflicts_any)
        )
        # The first implementation scanned every chunk for every question.
        # That is acceptable for a small resume, but a large pack can contain
        # thousands of bounded chunks and the controller must be able to hand
        # relevant evidence to DeepSeek before the formal request starts.  A
        # compact inverted index keeps the same lexical scoring semantics
        # while making retrieval proportional to the query's candidate terms.
        literal_anchors = frozenset({
            *self._topic_lexicon,
            *(canonical for canonical, _aliases in self._asr_query_aliases),
            *(canonical for rule in pack.query_alias_rules for canonical in rule.canonical_terms),
            *(term for _spoken, equivalents in _REVIEWED_QUERY_EQUIVALENTS for term in equivalents),
            *(topic.label.strip().lower() for topic in pack.resume_projects if topic.label.strip()),
        })
        anchor_needles = tuple((term, normalize_topic_spacing(term)) for term in literal_anchors)
        inverted: dict[str, list[int]] = {}
        for ordinal, item in enumerate(self._chunks):
            terms = {term for term, _weight in _weighted_terms(
                f"{self._search_locations[ordinal]} {item.text}"
            )}
            # Tokenization is a scoring aid, not the identity of an admitted
            # anchor. A CJK phrase inside a longer run or ``empty`` inside
            # ``full/empty`` may never become a separate lexical token. If
            # some other chunk supplies that token, using only its postings
            # would silently exclude these literal matches. Complete the
            # index for the finite reviewed anchor set once at activation;
            # ranking weights, transcript and original evidence stay exact.
            terms.difference_update(literal_anchors)
            # Haystacks already fold horizontal space. Skip boundary matching
            # when the complete normalized term is absent.
            haystack = self._haystacks[ordinal]
            terms.update(term for term, needle in anchor_needles
                         if needle in haystack and self._contains_anchor(haystack, term))
            for term in terms:
                postings = inverted.setdefault(term, [])
                if not postings or postings[-1] != ordinal:
                    postings.append(ordinal)
        self._inverted = {term: tuple(postings) for term, postings in inverted.items()}
        self._document_frequency = {
            term: len(postings) for term, postings in self._inverted.items()
        }
        self._anchor = build_context_anchor(pack.text, pack.sha256, priority_headings=priority_headings)
        self._semantic_candidates = semantic_candidates
        self._semantic_mapping: dict[str, tuple[int, ...]] = {}
        if semantic_candidates is not None:
            if (
                semantic_candidates.project_id != pack.project_id
                or semantic_candidates.context_sha256 != pack.sha256
                or semantic_candidates.base_context_sha256 != (pack.base_sha256 or pack.sha256)
                or semantic_candidates.pack_epoch != pack.pack_epoch
            ):
                raise ValueError("context_semantic_retriever_identity_mismatch")
            entry_ids = semantic_candidates.entry_ids
            discovered: dict[str, list[int]] = {}
            for ordinal, item in enumerate(self._chunks):
                # Card identifiers are explicit heading tokens. Finding a
                # matching word in prose or a parent heading is insufficient
                # to make that prose this dynamic card's source evidence.
                for entry_id in card_heading_tokens(item.location) & entry_ids:
                    discovered.setdefault(entry_id, []).append(ordinal)
            if semantic_entry_evidence_ids is not None:
                by_id = {item.evidence_id: ordinal for ordinal, item in enumerate(self._chunks)}
                for entry_id, evidence_ids in semantic_entry_evidence_ids.items():
                    values = tuple(evidence_ids)
                    if entry_id not in entry_ids or not values or len(values) > 64:
                        raise ValueError("context_semantic_source_mapping_invalid")
                    if any(value not in by_id for value in values):
                        raise ValueError("context_semantic_source_mapping_identity_mismatch")
                    discovered[entry_id] = [by_id[value] for value in values]
            self._semantic_mapping = {
                entry_id: tuple(dict.fromkeys(ordinals))
                for entry_id, ordinals in discovered.items()
            }

    @property
    def semantic_mapping(self) -> dict[str, tuple[str, ...]]:
        """Expose the generation-local, recoverable card-to-source mapping."""

        return {
            entry_id: tuple(self._chunks[ordinal].evidence_id for ordinal in ordinals)
            for entry_id, ordinals in self._semantic_mapping.items()
        }

    @property
    def semantic_diagnostics(self) -> dict[str, object]:
        adapter = self._semantic_candidates
        if adapter is None:
            return {"status": "disabled", "mapped_entry_count": 0}
        return {
            **adapter.diagnostics,
            "mapped_entry_count": len(self._semantic_mapping),
            "unmapped_entry_count": len(adapter.entry_ids - self._semantic_mapping.keys()),
        }

    @property
    def info(self) -> ContextPackIndexInfo:
        return ContextPackIndexInfo(
            sha256=self.pack.sha256,
            char_count=self.pack.char_count,
            chunk_count=len(self._chunks),
            section_count=len(self.sections),
        )

    @property
    def anchor(self) -> str:
        """Return a small stable navigation prefix, never the full pack."""

        return self._anchor

    def anchor_for_topic(self, topic_project_id: str) -> str:
        """Reuse the pack's original paragraph ownership for manual navigation."""

        if self._resume_project(topic_project_id) is None:
            raise ValueError("该简历项目不属于当前面试资料包。")
        existing = self._topic_navigation_cache.get(topic_project_id)
        if existing is not None:
            return existing

        def eligible_rows() -> Iterable[tuple[str, str]]:
            admitted = {None, topic_project_id}
            for section, ends, owners in self._scoped_navigation:
                if self._topic_ownership.owner(section.location, heading=True) not in admitted:
                    continue
                start = 0
                excerpt: list[str] = []
                available = 220
                for end, owner in zip(ends, owners, strict=True):
                    if owner in admitted:
                        fragment = " ".join(section.body[start:end].split())[:available]
                        if fragment:
                            excerpt.append(fragment)
                            available -= len(fragment) + 1
                            if available <= 0:
                                break
                    start = end
                if excerpt:
                    yield section.location, " ".join(excerpt)

        # The provider bounds a request's interview frame at 6,000 characters.
        anchor = _render_context_anchor(
            eligible_rows(), self.pack.sha256, maximum_characters=6000,
            empty_message="当前范围没有可用的 Markdown 章节；本题仅使用检索片段。",
        )
        self._topic_navigation_cache[topic_project_id] = anchor
        return anchor

    def resolve_evidence_ids(
        self,
        evidence_ids: Sequence[str],
        *,
        maximum: int = 6,
    ) -> tuple[Evidence, ...]:
        """Re-resolve persisted evidence references against this pack only.

        Recovery stores IDs rather than prompt/evidence bodies.  The IDs are
        deliberately pack-prefixed, so a snapshot from another project or a
        changed pack cannot be made valid by looking in SQLite or a shared
        index.  Missing IDs are reported to the caller instead of silently
        dropping them and weakening the isolation guarantee.
        """

        requested = tuple(
            dict.fromkeys(
                str(value or "").strip()
                for value in tuple(evidence_ids)[: max(0, int(maximum))]
                if str(value or "").strip()
            )
        )
        if not requested:
            return ()
        prefix = f"context:{self.pack.sha256[:16]}:"
        if any(not value.startswith(prefix) for value in requested):
            raise ValueError("上下文证据引用不属于当前资料包。")
        by_id = {item.evidence_id: item for item in self._chunks}
        resolved: list[Evidence] = []
        for evidence_id in requested:
            item = by_id.get(evidence_id)
            if item is None:
                raise ValueError("上下文证据引用在当前资料包中不存在。")
            resolved.append(item)
        return tuple(resolved)

    def priority_source_id(self, evidence_id: str) -> str:
        """Return the source owning an already resolved priority evidence ID."""
        return self._priority_source_ids.get(evidence_id, "")

    def full_topic_material(
        self,
        topic_project_id: str,
        *,
        maximum_characters: int = MAX_TOPIC_DOSSIER_CHARACTERS,
    ) -> str:
        """Return the complete material owned by one resume-project topic.

        Normal retrieval intentionally returns only a few ranked excerpts. A
        topic button has a different meaning: it is an explicit human route
        decision, so the current question's normal evidence is supplemented
        with the complete project section from this *already loaded* pack.
        The extraction is manifest-scoped and never reads ``shared`` or any
        path outside ``ContextPack.text``.

        Pack builders conventionally mark project sections with
        ``PROJECT-<short-name>``. The legacy extraction uses the same
        manifest owners and excludes foreign or ambiguous descendants.
        Older packs may still use the scoped chunk fallback. A size limit is a
        safety gate, not a silent truncation: an over-sized project raises so
        the caller can fail closed instead of sending an incomplete card.
        """

        normalized_id = str(topic_project_id or "").strip()
        topic = self._resume_project(normalized_id)
        if topic is None:
            raise ValueError("该简历项目不属于当前面试资料包。")

        if getattr(self.pack, 'topic_dossiers', ()):
            material = dict(self.pack.topic_dossiers).get(normalized_id)
            if material is None:
                raise ValueError('当前项目没有经过哈希验证的完整档案，不能降级猜测标题。')
            if len(material) > max(20_000, int(maximum_characters)):
                raise ValueError('当前项目完整档案超过安全上下文上限。')
            return material
        limit = max(20_000, int(maximum_characters))
        spans = self._legacy_topic_spans.get(normalized_id, ())
        if any(stop - start > limit for start, stop in spans):
            raise ValueError("当前简历项目资料超过安全上下文上限，已拒绝发送不完整资料。")
        blocks: Iterable[tuple[str | None, str]]
        if spans:
            blocks = ((None, self.pack.text[start:stop]) for start, stop in spans)
        else:
            blocks = ((" ".join(item.text.split()), f"## {item.location}\n{item.text}")
                      for item in self._legacy_topic_chunks.get(normalized_id, ()))
        selected: dict[str, str] = {}
        length = 0
        for key, block in blocks:
            key = block if key is None else key
            if key not in selected:
                length += len(block) + (2 if selected else 0)
                if length > limit:
                    raise ValueError("当前简历项目资料超过安全上下文上限，已拒绝发送不完整资料。")
                selected[key] = block
        if not selected:
            raise ValueError("当前资料包没有找到该简历项目的完整资料。")
        return "\n\n".join(selected.values())

    async def retrieve(
        self,
        query: str,
        limit: int = 6,
        *,
        topic_project_id: str | None = None,
    ) -> RetrievalBundle:
        normalized = str(query or "").strip()
        if not normalized:
            return RetrievalBundle(normalized, (), False)
        if topic_project_id is not None and not self._has_resume_project(topic_project_id):
            return RetrievalBundle(_query_label(normalized), (), False, 0.0, (), "NONE")
        return await _run_retrieval(
            self._retrieve_sync,
            normalized,
            max(1, int(limit)),
            topic_project_id,
        )

    async def retrieve_many(
        self,
        query: str,
        limit: int = DEFAULT_COMPOUND_EVIDENCE_LIMIT,
        *,
        topic_project_id: str | None = None,
    ) -> RetrievalBundle:
        """Retrieve a combined evidence set for a compound question.

        The old pack used one lexical pass, which often let a long compound
        question be dominated by its first project name.  Split only on
        natural conjunctions/punctuation, retrieve each subtopic, then rank
        the merged evidence again.  The source text remains local until the
        controller sends these bounded excerpts to DeepSeek.
        """

        normalized = str(query or "").strip()
        if not normalized:
            return RetrievalBundle(normalized, (), False)
        if topic_project_id is not None and not self._has_resume_project(topic_project_id):
            return RetrievalBundle(_query_label(normalized), (), False, 0.0, (), "NONE")
        return await _run_retrieval(
            self._retrieve_many_sync,
            normalized,
            max(1, int(limit)),
            topic_project_id,
        )

    async def retrieve_half_pack(self, query: str, leading: tuple[Evidence, ...],
                                 alternate_order: tuple[Evidence, ...] = (), *,
                                 minimum_leading: int | None = None) -> tuple[Evidence, ...]:
        """Keep ranked leads when present and fill to half even for weak matches."""
        if not self._chunks or not query.strip() or self._is_hard_negative(query):
            return ()
        return await _run_retrieval(self._select_half_pack, query, leading, alternate_order, minimum_leading)

    def _half_pack_order(self, query: str) -> Iterable[Evidence]:
        for _, item in self._rank(query):
            yield item

    def _select_half_pack(self, query: str, leading: tuple[Evidence, ...],
                          alternate_order: tuple[Evidence, ...] = (),
                          minimum_leading: int | None = None) -> tuple[Evidence, ...]:
        target = self._half_body_target
        leading_floor = len(leading) if minimum_leading is None else min(len(leading), minimum_leading)
        selected: list[Evidence] = []
        seen = set()
        body_characters = 0
        for index, item in enumerate(chain(leading, alternate_order or self._half_pack_order(query), self._chunks), 1):
            _check_retrieval_cancelled()
            fact = self._fact_keys.get(item.evidence_id)
            if fact is not None and fact not in seen:
                selected.append(item)
                seen.add(fact)
                body_characters += len(item.text)
            # On small packs the common leading evidence may already exceed half.
            if index >= leading_floor and body_characters >= target:
                break
        return tuple(selected)

    def verified_profile_sources(self, query: str, *, limit: int) -> tuple[Evidence, ...]:
        """Select course or background facts only from this pack's verified profile."""
        if self._is_hard_negative(query):
            return ()
        anchors = self._topic_anchors(query)
        terms = tuple((term, weight) for term, weight in _weighted_terms(query)
                      if term not in _QUERY_STOP_TERMS)
        ranked = []
        for _, item, _ in self._confirmed_profile:
            _check_retrieval_cancelled()
            text = item.text.lower()
            if anchors and not any(self._contains_anchor(text, term) for term in anchors):
                continue
            score = sum(weight for term, weight in terms if term in text)
            if score:
                ranked.append((score, item))
        ranked.sort(key=lambda pair: -pair[0])
        return _unique_fact_evidence((item for _, item in ranked), self._fact_keys, limit)

    def verified_profile_evidence_ids(self) -> frozenset[str]:
        return self._confirmed_profile_ids

    async def retrieve_many_with_diagnostics(
        self,
        query: str,
        limit: int = DEFAULT_COMPOUND_EVIDENCE_LIMIT,
        *,
        topic_project_id: str | None = None,
    ) -> tuple[RetrievalBundle, dict[str, object]]:
        """Return the same retrieval and attempt-local group allocation audit.

        This opt-in inspection API does not repeat ranking or store a mutable
        last-query result. Candidate retention describes budget allocation,
        never proof that the source answers an original clause correctly.
        """

        normalized = str(query or "").strip()
        return await _run_retrieval(
            self._retrieve_many_with_diagnostics_sync,
            normalized,
            max(1, int(limit)),
            topic_project_id,
        )

    def _retrieve_sync(
        self,
        normalized: str,
        limit: int,
        topic_project_id: str | None = None,
    ) -> RetrievalBundle:
        if self._is_hard_negative(normalized):
            return RetrievalBundle(_query_label(normalized), (), False, 0.0, (), "NONE")
        anchors = self._topic_anchors(normalized, topic_project_id=topic_project_id)
        ranked = self._rank(
            normalized,
            anchors=anchors,
            topic_project_id=topic_project_id,
        )
        personal_core = False
        if not ranked and _PERSONAL_QUERY_RE.search(normalized):
            ranked = self._core_fallback(topic_project_id, question=normalized)
            personal_core = bool(ranked)
            if personal_core:
                anchors = tuple(dict.fromkeys((*anchors, "personal_context")))
        selected = _unique_fact_evidence(
            (item for _score, item in ranked), self._fact_keys, limit,
        )
        confidence = min(1.0, ranked[0][0]) if ranked else 0.0
        mode = ("PERSONAL_CORE" if personal_core else "ANCHORED" if selected and anchors
                else "SEMANTIC" if selected else "NONE")
        return RetrievalBundle(
            _query_label(normalized),
            selected,
            bool(selected) and confidence >= 0.45,
            confidence,
            anchors,
            mode,
        )

    def _retrieve_many_sync(
        self,
        normalized: str,
        limit: int,
        topic_project_id: str | None = None,
    ) -> RetrievalBundle:
        return self._retrieve_many_with_diagnostics_sync(
            normalized, limit, topic_project_id, include_diagnostics=False,
        )[0]

    def _retrieve_many_with_diagnostics_sync(
        self,
        normalized: str,
        limit: int,
        topic_project_id: str | None = None,
        *,
        include_diagnostics: bool = True,
    ) -> tuple[RetrievalBundle, dict[str, object]]:
        groups = self._compound_groups(normalized)
        if topic_project_id is not None and not self._has_resume_project(topic_project_id):
            bundle = RetrievalBundle(_query_label(normalized), (), False, 0.0, (), "NONE")
            if not include_diagnostics:
                return bundle, {}
            diagnostics = self._compound_diagnostics(normalized, limit, groups, {}, ())
            diagnostics["status"] = "invalid_topic"
            return bundle, diagnostics
        if self._is_hard_negative(normalized):
            bundle = RetrievalBundle(_query_label(normalized), (), False, 0.0, (), "NONE")
            if not include_diagnostics:
                return bundle, {}
            diagnostics = self._compound_diagnostics(normalized, limit, groups, {}, ())
            diagnostics["status"] = "hard_negative"
            return bundle, diagnostics
        if len(groups) <= 1:
            bundle = self._retrieve_sync(normalized, limit, topic_project_id)
            if not include_diagnostics:
                return bundle, {}
            top = (
                {1: bundle.hits[0]}
                if groups and bundle.hits and bundle.retrieval_mode != "PERSONAL_CORE" else {}
            )
            diagnostics = self._compound_diagnostics(normalized, limit, groups, top, bundle.hits)
            diagnostics["status"] = "single_query" if groups else "empty_query"
            if bundle.retrieval_mode == "PERSONAL_CORE":
                diagnostics["personal_core_fallback_group_ordinals"] = [1]
            return bundle, diagnostics
        ranked: dict[tuple[str, str], Evidence] = {}
        all_anchors: list[str] = []
        personal_core: list[Evidence] = []
        per_part_first: list[Evidence] = []
        group_top: dict[int, Evidence] = {}
        fallback_groups: list[int] = []
        clause_scores: dict[str, dict[str, float]] = {}
        ranking_contexts: dict[int, str] = {}
        for group in groups:
            _check_retrieval_cancelled()
            part = group.query
            anchors = self._topic_anchors(
                part, topic_project_id=topic_project_id, original_query=normalized,
            )
            all_anchors.extend(anchors)
            part_ranked = self._rank(
                part,
                anchors=anchors,
                topic_project_id=topic_project_id,
            )
            if (part_ranked and len(anchors) == 1 and group.anchor_split and not group.merged_tail
                    and len(group.clauses) == 1 and part != group.clauses[0]):
                context_query = group.clauses[0]
                if context_query not in clause_scores:
                    context_anchors = self._topic_anchors(
                        context_query, topic_project_id=topic_project_id,
                        original_query=normalized,
                    )
                    clause_scores[context_query] = {
                        item.evidence_id: score for score, item in self._rank_lexical(
                            context_query, anchors=context_anchors,
                            topic_project_id=topic_project_id,
                        )
                    }
                context_scores = clause_scores[context_query]
                if context_scores:
                    # A one-anchor enumerated noun can match unrelated facts.
                    # Rerank its already admitted candidates with its own
                    # unsplit clause; do not borrow another clause or expand
                    # candidate scope. Multi-anchor subquestions already have
                    # their own conditions and keep their independent ranking.
                    # At most six local lexical maps exist.
                    ranking_contexts[group.ordinal] = context_query
                    contextual = []
                    for score, item in part_ranked:
                        score = score * 0.65 + context_scores.get(item.evidence_id, 0.0) * 0.35
                        contextual.append((score, Evidence(
                            item.evidence_id, item.source_name, item.location,
                            item.text, score, item.source_kind,
                        )))
                    part_ranked = sorted(
                        contextual, key=lambda pair: (-pair[0], pair[1].evidence_id),
                    )
            if part_ranked:
                per_part_first.append(part_ranked[0][1])
                group_top[group.ordinal] = part_ranked[0][1]
            if not part_ranked and _PERSONAL_QUERY_RE.search(part):
                fallback = tuple(item for _score, item in self._core_fallback(topic_project_id, question=part))
                personal_core.extend(fallback)
                if fallback:
                    fallback_groups.append(group.ordinal)
            for score, item in part_ranked:
                _check_retrieval_cancelled()
                key = self._fact_keys[item.evidence_id]
                current = ranked.get(key)
                adjusted = Evidence(
                    item.evidence_id,
                    item.source_name,
                    item.location,
                    item.text,
                    max(item.score, score),
                    item.source_kind,
                )
                if current is None or adjusted.score > current.score:
                    ranked[key] = adjusted
        anchored_hits = bool(ranked)
        for item in personal_core:
            ranked.setdefault(self._fact_keys[item.evidence_id], item)
        selected = tuple(sorted(ranked.values(), key=lambda item: (-item.score, item.evidence_id))[:limit])
        if per_part_first:
            # Reserve one ranked fact per bounded retrieval group when the
            # result budget permits. A merged tail shares one reservation;
            # this does not prove every original clause has factual coverage.
            required = tuple(dict.fromkeys(self._fact_keys[item.evidence_id] for item in per_part_first))
            selected = tuple(
                [ranked[key] for key in required[:limit]]
                + [item for item in selected if self._fact_keys[item.evidence_id] not in required][:max(0, limit - len(required))]
            )
        if personal_core and not any(
            self._fact_keys[item.evidence_id] in {self._fact_keys[e.evidence_id] for e in selected}
            for item in personal_core
        ):
            # A technical subquestion may score higher than the personal
            # subquestion. Keep one current-pack fact source within the same
            # bounded result instead of dropping the candidate's evidence.
            selected = (personal_core[0], *selected[:limit - 1])
        anchors = tuple(dict.fromkeys(all_anchors))
        confidence = min(1.0, max(item.score for item in selected)) if selected else 0.0
        bundle = RetrievalBundle(
            _query_label(normalized),
            selected,
            bool(selected) and confidence >= 0.45,
            confidence,
            anchors,
            "MULTI_ANCHORED" if selected and anchored_hits else
            "PERSONAL_CORE" if selected and personal_core else "NONE",
        )
        if not include_diagnostics:
            return bundle, {}
        diagnostics = self._compound_diagnostics(
            normalized, limit, groups, group_top, selected,
            ranking_contexts=ranking_contexts,
        )
        diagnostics["personal_core_fallback_group_ordinals"] = fallback_groups
        return bundle, diagnostics

    def _compound_parts(self, query: str) -> list[str]:
        """Compatibility text view of the immutable clause/group plan."""

        return [group.query for group in self._compound_groups(query)]

    def _compound_groups(self, query: str) -> tuple[CompoundQueryGroup, ...]:
        """Split explicit multi-topic conjunctions only when both sides anchor.

        A raw split on every Chinese 和 would corrupt terms such as 饱和.
        Bare enumeration items may also lose their governing technical
        context. Split 和/与/、 only when both sides have different evidence
        anchors, retaining the complete tail and untouched provider question.
        """

        basic = tuple(piece for value in _COMPOUND_BOUNDARY_RE.split(query) if (piece := value.strip()))
        head_count = _COMPOUND_GROUP_LIMIT - 1 if len(basic) > _COMPOUND_GROUP_LIMIT else len(basic)
        groups = [
            CompoundQueryGroup(index, piece, (index,), (piece,))
            for index, piece in enumerate(basic[:head_count], 1)
        ]
        # The per-question source budget is bounded, but excess clauses are
        # still part of the interviewer question. Keep the complete tail as
        # the sixth retrieval group instead of silently dropping conditions.
        if len(basic) > _COMPOUND_GROUP_LIMIT:
            tail = basic[_COMPOUND_GROUP_LIMIT - 1:]
            groups.append(CompoundQueryGroup(
                _COMPOUND_GROUP_LIMIT,
                "；".join(tail),
                tuple(range(_COMPOUND_GROUP_LIMIT, len(basic) + 1)),
                tail,
                merged_tail=True,
            ))
        terms = self._compound_literal_terms
        if len(query) <= MAX_QUERY_ALIAS_QUERY_CHARACTERS:
            terms |= self._compound_alias_terms
        probes = _COMPOUND_SPLIT_PROBE_LIMIT
        unsplittable: set[str] = set()
        changed = True
        while changed and probes and len(groups) < _COMPOUND_GROUP_LIMIT:
            changed = False
            for index, group in enumerate(groups):
                piece = group.query
                if piece in unsplittable:
                    continue
                for cut in _compound_cut_candidates(piece, terms, self._topic_names):
                    probes -= 1
                    left, right = piece[:cut].strip(), piece[cut + 1:].strip()
                    left_anchors = set(self._topic_anchors(left, original_query=query))
                    right_anchors = set(self._topic_anchors(right, original_query=query))
                    if not left_anchors or not right_anchors or left_anchors == right_anchors:
                        if not probes:
                            break
                        continue
                    groups[index:index + 1] = [
                        CompoundQueryGroup(0, part, group.clause_ordinals, group.clauses,
                                           group.merged_tail, anchor_split=True)
                        for part in (left, right)
                    ]
                    changed = True
                    break
                if changed or not probes:
                    break
                unsplittable.add(piece)
        return tuple(
            CompoundQueryGroup(index, group.query, group.clause_ordinals, group.clauses,
                               group.merged_tail, group.anchor_split)
            for index, group in enumerate(groups, 1)
        )

    def _compound_diagnostics(
        self,
        query: str,
        limit: int,
        groups: tuple[CompoundQueryGroup, ...],
        group_top: Mapping[int, Evidence],
        selected: Sequence[Evidence],
        *,
        ranking_contexts: Mapping[int, str] | None = None,
    ) -> dict[str, object]:
        """Describe textual grouping and exact candidate retention separately."""

        by_fact = {self._fact_keys[item.evidence_id]: item for item in selected}
        top_keys = {self._fact_keys[item.evidence_id] for item in group_top.values()}
        represented = sorted({value for group in groups for value in group.clause_ordinals})
        rows: list[dict[str, object]] = []
        for group in groups:
            top = group_top.get(group.ordinal)
            retained = by_fact.get(self._fact_keys[top.evidence_id]) if top else None
            alias_expansion = evaluate_query_alias_rules(
                self.pack.query_alias_rules, group.query,
                original_query=query, pack_lower=self._pack_lower,
                available_canonicals=self._available_alias_canonicals,
                check_cancelled=_check_retrieval_cancelled,
                term_matches=self._contains_anchor,
            )
            rows.append({
                "group_ordinal": group.ordinal,
                "retrieval_query": group.query,
                "original_clause_ordinals": list(group.clause_ordinals),
                "original_clauses": list(group.clauses),
                "merged_tail": group.merged_tail,
                "anchor_split": group.anchor_split,
                "ranking_context_used": group.ordinal in (ranking_contexts or {}),
                "ranking_context_query": (ranking_contexts or {}).get(group.ordinal),
                "top_candidate_evidence_id": top.evidence_id if top else None,
                "retained_candidate_evidence_id": retained.evidence_id if retained else None,
                "ranked_candidate_retained": retained is not None,
                "query_alias_status": alias_expansion.status,
                "query_alias_anchors": list(alias_expansion.anchors),
                "query_alias_decisions": [
                    {
                        "rule_id": decision.rule_id,
                        "status": decision.status,
                        "matched_forms": list(decision.matched_forms),
                        "retained_terms": list(decision.retained_terms),
                        "missing_terms": list(decision.missing_terms),
                        "ambiguous_forms": list(decision.ambiguous_forms),
                        "matched_clause_domain": list(decision.matched_clause_domain),
                        "matched_clause_conflicts": list(decision.matched_clause_conflicts),
                    }
                    for decision in alias_expansion.decisions
                ],
            })
        limitations: list[str] = []
        if any(group.merged_tail for group in groups):
            limitations.append("tail_clauses_share_one_group_reservation")
        if len(groups) > limit:
            limitations.append("group_count_exceeds_evidence_limit")
        if len(group_top) < len(groups):
            limitations.append("one_or_more_groups_have_no_ranked_candidate")
        if len(top_keys) < len(group_top):
            limitations.append("groups_share_exact_top_fact")
        if any(not row["ranked_candidate_retained"] for row in rows):
            limitations.append("one_or_more_group_candidates_not_retained")
        return {
            "status": "compound_query",
            "query": _query_label(query),
            "project_id": self.pack.project_id,
            "pack_epoch": self.pack.pack_epoch,
            "context_sha256": self.pack.sha256,
            "group_limit": _COMPOUND_GROUP_LIMIT,
            "evidence_limit": limit,
            "original_clause_count": len(represented),
            "represented_original_clause_ordinals": represented,
            "group_count": len(groups),
            "groups": rows,
            "reservation_granularity": "retrieval_group",
            "distinct_top_candidate_fact_count": len(top_keys),
            "retained_group_candidate_count": sum(bool(row["ranked_candidate_retained"]) for row in rows),
            "personal_core_fallback_group_ordinals": [],
            "allocation_limitations": limitations,
            "semantic_clause_coverage": "not_evaluated",
            "independent_clause_evidence_guarantee": False,
        }

    def _rank(
        self,
        query: str,
        *,
        anchors: tuple[str, ...] | None = None,
        topic_project_id: str | None = None,
    ) -> list[tuple[float, Evidence]]:
        anchors = (self._topic_anchors(query, topic_project_id=topic_project_id)
                   if anchors is None else anchors)
        lexical = self._rank_lexical(query, anchors=anchors, topic_project_id=topic_project_id)
        if self._semantic_candidates is None or self._is_hard_negative(query):
            return lexical
        _check_retrieval_cancelled()
        semantic = self._rank_semantic(
            query, anchors=anchors, topic_project_id=topic_project_id,
            lexical_evidence_ids=frozenset(item.evidence_id for _score, item in lexical),
        )
        combined = {item.evidence_id: (score, item) for score, item in lexical}
        for score, item in semantic:
            existing = combined.get(item.evidence_id)
            if existing is not None:
                # A semantic hint is a small reranking signal for an already
                # proven lexical source. Giving every proposed card a high
                # fixed base score displaced exact original-source evidence.
                score = existing[0] + min(0.10, score * 0.10)
                item = Evidence(item.evidence_id, item.source_name, item.location,
                                item.text, score, item.source_kind)
            if existing is None or score > existing[0]:
                combined[item.evidence_id] = (score, item)
        return sorted(combined.values(), key=lambda pair: (-pair[0], pair[1].evidence_id))

    def _rank_semantic(
        self,
        query: str,
        *,
        anchors: tuple[str, ...],
        topic_project_id: str | None,
        lexical_evidence_ids: frozenset[str],
    ) -> list[tuple[float, Evidence]]:
        adapter = self._semantic_candidates
        if adapter is None:
            return []
        query_terms = tuple((term, weight) for term, weight in _weighted_terms(query)
                            if term not in _QUERY_STOP_TERMS)
        total_weight = sum(weight for _term, weight in query_terms)
        is_personal = bool(_PERSONAL_QUERY_RE.search(query))
        ranked: list[tuple[float, Evidence]] = []
        candidates = adapter.candidates(query)
        _check_retrieval_cancelled()
        for candidate in candidates:
            _check_retrieval_cancelled()
            # A semantic-only proposal needs the existing stronger missing-
            # term gate. Explicit topic anchors remain evidence constraints,
            # not merely hints that a model score can bypass.
            if not anchors and candidate.score < 0.80:
                continue
            if is_personal and candidate.fact_level not in {
                "confirmed_experience", "transferable_method", "partially_confirmed_experience",
            }:
                continue
            pattern = candidate.pattern.lower()
            pattern_coverage = sum(weight for term, weight in query_terms if term in pattern) / max(1.0, total_weight)
            for ordinal in self._semantic_mapping.get(candidate.entry_id, ()):
                item = self._chunks[ordinal]
                # An anchor establishes topic scope, not relevance of a new
                # source. Weak model hints may rerank proven lexical hits,
                # but cannot introduce generic same-topic evidence and push
                # a specific fact outside the bounded evidence budget.
                if item.evidence_id not in lexical_evidence_ids and candidate.score < 0.80:
                    continue
                scope = self._chunk_project_scopes[ordinal]
                if topic_project_id is not None and scope not in {None, topic_project_id}:
                    continue
                haystack = self._haystacks[ordinal]
                if anchors and not any(self._contains_anchor(haystack, term) for term in anchors):
                    continue
                coverage = sum(weight for term, weight in query_terms if term in haystack) / max(1.0, total_weight)
                # Expansion without a lexical match can fill a gap, but has
                # no fixed bonus capable of outranking an exact source. Its
                # admissibility still obeys the stronger semantic-only gate.
                score = candidate.score * 0.55 + pattern_coverage * 0.25 + coverage * 0.20
                ranked.append((score, Evidence(
                    item.evidence_id, item.source_name, item.location, item.text,
                    score, item.source_kind,
                )))
        return sorted(ranked, key=lambda pair: (-pair[0], pair[1].evidence_id))

    def _rank_lexical(
        self,
        query: str,
        *,
        anchors: tuple[str, ...] | None = None,
        topic_project_id: str | None = None,
    ) -> list[tuple[float, Evidence]]:
        expanded = query
        anchors = (
            self._topic_anchors(expanded, topic_project_id=topic_project_id)
            if anchors is None
            else anchors
        )
        if not anchors:
            return []
        weighted_terms = dict(
            (term, weight)
            for term, weight in _weighted_terms(expanded)
            if term not in _QUERY_STOP_TERMS
        )
        # Manifest anchors may be longer than a CJK bigram or combine Latin
        # and Chinese text (for example ``SPI四线接口``).  They are reviewed
        # topic units, so add them explicitly instead of expecting the generic
        # tokenizer to recreate the exact phrase.
        for anchor in anchors:
            weighted_terms[anchor] = max(weighted_terms.get(anchor, 0.0), 5.0)
        terms = tuple(weighted_terms.items())
        if not terms:
            return []
        query_lower = normalize_topic_spacing(query.lower())
        total_weight = sum(weight for _term, weight in terms)
        ranked: list[tuple[float, Evidence]] = []
        candidate_ordinals: set[int] = set()
        # Very common Chinese bigrams (for example the equivalent of “测试”
        # or “设计”) occur in most chunks and would turn the inverted index
        # back into a full scan.  Keep rare query terms as the first-stage
        # candidate gate; the final score still evaluates every query term,
        # so this changes latency without changing the ranking rule for the
        # useful, topic-bearing part of a question.  Broad questions with no
        # rare term deliberately fall back to the complete posting union.
        # Candidate discovery is anchored only by the reviewed domain
        # vocabulary.  The previous fallback accepted any rare Chinese
        # bigram found in the pack.  In a large interview corpus an unrelated
        # sentence such as ``原神的启动设计涉及什么`` can accidentally share
        # one generic bigram with an FPGA heading and thereby retrieve project
        # evidence.  Query terms still participate in ranking after a real
        # anchor is found, but they may never create that anchor themselves.
        anchor_terms = anchors
        for term in anchor_terms:
            _check_retrieval_cancelled()
            postings = self._inverted.get(term, ())
            if postings:
                candidate_ordinals.update(postings)
                continue
            # Mixed Latin/CJK and long reviewed anchors are not always stored
            # as one lexical token.  Use their indexed pieces only to discover
            # candidates; the exact full anchor is still required below.
            for piece, _weight in _weighted_terms(term):
                candidate_ordinals.update(self._inverted.get(piece, ()))
        anchor_weight = sum(
            weight for term, weight in terms if term in anchors
        ) or float(len(anchors))
        longest_anchor_length = max((len(term) for term in anchors), default=0)
        primary_anchors = tuple(
            term for term in anchors if len(term) == longest_anchor_length
        )
        for ordinal in candidate_ordinals:
            _check_retrieval_cancelled()
            if topic_project_id is not None:
                scope = self._chunk_project_scopes[ordinal]
                # ``None`` is shared theory/role material inside this same
                # pack and is allowed.  A named different project or a mixed
                # project chunk is never allowed to satisfy a manual topic
                # selection.
                if scope not in {None, topic_project_id}:
                    continue
            item = self._chunks[ordinal]
            haystack = self._haystacks[ordinal]
            matched_anchors = {term for term in anchors if self._contains_anchor(haystack, term)}
            matched_anchor_weight = sum(weighted_terms[term] for term in matched_anchors)
            if matched_anchor_weight <= 0:
                continue
            matched_weight = sum(
                weight for term, weight in terms
                if term in matched_anchors or (term not in anchors and term in haystack)
            )
            exact_bonus = 0.45 if len(query_lower) >= 4 and query_lower in haystack else 0.0
            primary_anchor_match = any(
                term in matched_anchors for term in primary_anchors
            )
            if primary_anchor_match:
                exact_bonus += 0.25
            leaf_heading = item.location.rsplit(" > ", 1)[-1].lower()
            heading_bonus = 0.15 if any(
                self._contains_anchor(leaf_heading, term) for term in anchors
            ) else 0.0
            coverage = matched_weight / max(total_weight, 1.0)
            anchor_coverage = matched_anchor_weight / max(anchor_weight, 1.0)
            # P00/P07/P99 are the user-designated highest-priority fact
            # sources.  A small 0.12 tie-breaker was insufficient once the
            # generated long-tail pack contained many overlapping project
            # chunks: a relevant P99 excerpt could fall below the controller's
            # ten-hit request budget.  This material bonus keeps a matching
            # priority excerpt ahead of derived QA while the same anchor and
            # coverage gates still prevent unrelated priority text from
            # entering the candidate set.
            # Priority sources win ties only when they contain the query's
            # most specific reviewed anchor.  A generic term such as
            # ``状态机`` or ``芯片`` must not push an unrelated P99 chunk above
            # the exact ``密码业务状态机`` topic section.
            source_id = self.priority_source_id(item.evidence_id).upper()
            priority_bonus = (
                0.40 if primary_anchor_match and source_id
                and source_id not in {"P00", "P07", "P99"}
                else 0.05 if primary_anchor_match and source_id else 0.0
            )
            job_source_bonus = (
                0.25 if _JOB_REQUIREMENTS_RE.search(query)
                and ("岗位原文" in item.location or source_id.endswith("-JD"))
                else 0.0
            )
            score = (
                coverage * 0.55 + anchor_coverage * 0.45 + exact_bonus
                + heading_bonus + priority_bonus + job_source_bonus
            )
            if score < 0.34:
                continue
            ranked.append((score, Evidence(
                item.evidence_id,
                item.source_name,
                item.location,
                item.text,
                score,
                item.source_kind,
            )))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].evidence_id))
        return ranked

    def _topic_anchors(
        self,
        query: str,
        *,
        topic_project_id: str | None = None,
        original_query: str | None = None,
    ) -> tuple[str, ...]:
        """Return only topic-bearing terms that also exist in this pack."""

        normalized = str(query or "").lower()
        if not normalized:
            return ()
        anchors: list[str] = []
        for term in self._pack_anchors:
            _check_retrieval_cancelled()
            if self._contains_anchor(normalized, term):
                anchors.append(term)
        for spoken, equivalents in self._reviewed_equivalents:
            if spoken in normalized:
                anchors.extend(equivalents)
        # Manifest aliases are reviewed within this pack. Expand only the
        # local lookup terms; the ASR text and question sent to DeepSeek stay
        # untouched. If one spoken form maps to several canonical terms, keep
        # all of them rather than guessing which technical concept was meant.
        for canonical, aliases in self._available_asr_aliases:
            _check_retrieval_cancelled()
            if any(self._contains_anchor(normalized, alias) for alias in aliases):
                anchors.append(canonical)
        alias_expansion = evaluate_query_alias_rules(
            self.pack.query_alias_rules, query,
            original_query=query if original_query is None else original_query,
            pack_lower=self._pack_lower,
            available_canonicals=self._available_alias_canonicals,
            check_cancelled=_check_retrieval_cancelled,
            term_matches=self._contains_anchor,
        )
        anchors.extend(alias_expansion.anchors)
        if topic_project_id is not None:
            topic = self._resume_project(topic_project_id)
            if topic is not None:
                label = topic.label.strip().lower()
                # The selected topic label is an explicit route, but its full
                # wording often appears only in the dossier heading. A short
                # follow-up such as "为什么 full 要翻两位" then finds no card
                # even though the pack has many FIFO excerpts. Expand only
                # reviewed terms already present in that label and this pack;
                # never use another project or rewrite the raw ASR question.
                topic_terms = tuple(
                    term for term in self._pack_anchors
                    if self._contains_anchor(label, term)
                )
                if topic_terms:
                    anchors.extend(topic_terms)
                elif label and self._contains_anchor(self._pack_lower, label):
                    anchors.append(label)
        # Do not promote arbitrary rare n-grams to anchors.  Chinese query
        # runs are split into overlapping bigrams by ``_weighted_terms`` for
        # scoring; those fragments are not independently meaningful intents.
        # New project/interface/course anchors must be explicitly added to
        # ``_SHARED_TECHNICAL_LEXICON`` or the active manifest and covered by
        # a regression test.
        return tuple(dict.fromkeys(anchors))

    def _contains_anchor(self, text: str, term: str) -> bool:
        return contains_retrieval_term(text, term, whole_name=term in self._topic_names)

    def _resume_project(self, project_id: str):
        normalized = str(project_id or "").strip()
        for topic in self.pack.resume_projects:
            if topic.project_id == normalized:
                return topic
        return None

    def _has_resume_project(self, project_id: str) -> bool:
        return self._resume_project(project_id) is not None

    def _is_hard_negative(self, query: str) -> bool:
        # Keep the existing deny gate for multiline queries. The compact
        # display form must never be used to establish a positive match.
        normalized = _query_label(str(query or "").lower())
        return bool(normalized) and (
            any(term in normalized for term in self._hard_negatives)
            or targets_other_employer(normalized, self.pack.employer_names)
        )

    def _index_core_profile(self) -> tuple[
        tuple[tuple[float, Evidence, TopicOwner], ...], tuple[tuple[float, Evidence, TopicOwner], ...]
    ]:
        direct_resume = []
        reviewed_core = []
        confirmed = []
        for item, owner in zip(self._chunks, self._chunk_project_scopes, strict=True):
            _check_retrieval_cancelled()
            if "原始资料附录：" in item.location and "简历" in item.location:
                direct_resume.append((0.16, replace(item, score=0.16), owner))
            elif any(heading in item.location for heading in _CORE_HEADINGS):
                row = (0.12, replace(item, score=0.12), owner)
                reviewed_core.append(row)
                confirmed.append(row)
            elif any(heading in item.location for heading in _CONFIRMED_PROFILE_HEADINGS):
                confirmed.append((0.12, replace(item, score=0.12), owner))
        # Direct resume sources lead both views. Other records retain pack order.
        return (*direct_resume, *reviewed_core), (*direct_resume, *confirmed)

    def _core_fallback(
        self, topic_project_id: str | None = None,
        *, question: str = "",
    ) -> list[tuple[float, Evidence]]:
        _check_retrieval_cancelled()
        # A generic word such as “学校” alone does not request the candidate's facts.
        candidates = self._confirmed_profile if _CONFIRMED_PROFILE_QUERY_RE.search(question) else self._core_profile
        # Apply the same manual-topic gate as ranking, including mixed-project rejection.
        return [(score, item) for score, item, owner in candidates
                if topic_project_id is None or owner in {None, topic_project_id}]

    def _to_evidence(self, chunk: TextChunk) -> Evidence:
        is_priority = chunk.source_id is not None
        return Evidence(
            evidence_id=f"context:{self.pack.sha256[:16]}:{chunk.ordinal}",
            source_name=(f"priority:{chunk.location}" if is_priority else self.pack.path.name),
            location=chunk.location,
            text=chunk.content,
            score=0.0,
            source_kind="CONTEXT_PACK_PRIORITY" if is_priority else "CONTEXT_PACK",
        )


def build_context_anchor(
    text: str, digest: str = "", *, maximum_characters: int = 7000,
    priority_headings: Mapping[int, str] | None = None,
) -> str:
    """Build a stable index/outline for the remote prompt.

    The anchor is deliberately not treated as evidence.  It gives DeepSeek
    the project structure and retrieval contract while the exact facts arrive
    in per-question ``CONTEXT_PACK`` excerpts.
    """

    # The navigation index is bounded and should list structural chapters,
    # not hundreds of source Q/A rows that would crowd out later chapters.
    sections = _markdown_sections(text, include_source_questions=False, priority_headings=priority_headings)
    ordered_sections = sorted(sections, key=lambda section: section.source_id is None)
    rows = ((section.location, " ".join(section.body.split())[:220]) for section in ordered_sections)
    return _render_context_anchor(rows, digest, maximum_characters=maximum_characters)


def _render_context_anchor(
    rows: Iterable[tuple[str, str]], digest: str, *, maximum_characters: int,
    empty_message: str = "资料包没有可解析的 Markdown 章节；本题仅使用检索片段。",
) -> str:
    lines = [
        "<LOCAL_CONTEXT_INDEX>",
        "完整资料包保存在本机，不会被本索引替代或删除。",
        "以下只是章节导航；候选人个人事实必须以本题提供的 CONTEXT_PACK 原文片段为准。",
    ]
    if digest:
        lines.append(f"资料包 SHA-256：{digest}")
    limit = max(1000, int(maximum_characters))
    closing = "</LOCAL_CONTEXT_INDEX>"
    prefix_limit = limit - len(closing) - 1
    lines.append("章节导航：")
    first_row = len(lines)
    length = sum(len(line) + 1 for line in lines) - 1
    for location, excerpt in rows:
        row = f"- {location}：{excerpt}"
        lines.append(row)
        length += len(row) + 1
        if length >= prefix_limit:
            break
    if len(lines) == first_row:
        lines[-1] = empty_message
    value = "\n".join(lines)
    if len(value) > prefix_limit:
        value = value[:prefix_limit].rstrip()
    return f"{value}\n{closing}"


def _topic_heading(level: int, title: str) -> bool:
    # Ordinary document titles can name several projects. Only an explicit
    # project marker makes a level-one title an ownership declaration.
    return level != 1 or _PROJECT_MARKER_RE.search(title.casefold()) is not None


def _legacy_topic_spans(
    text: str, ownership: ResumeTopicOwnership, *, priority_headings: Mapping[int, str] | None = None,
) -> dict[str, list[tuple[int, int]]]:
    """Locate complete topic material once without retaining copies of the original text."""
    ancestry: list[tuple[int, TopicOwner]] = []
    spans: dict[str, list[tuple[int, int]]] = {}
    topic: str | None = None
    start = 0
    has_body = False
    headings = tuple(
        (offset, offset + len(line), *heading)
        for offset, line, heading in _markdown_lines(text, honor_code_fences=True, priority_headings=priority_headings)
        if heading is not None
    )

    def flush(stop: int) -> None:
        if topic is None or not has_body:
            return
        first = start
        while first < stop and text[first].isspace():
            first += 1
        while stop > first and text[stop - 1].isspace():
            stop -= 1
        spans.setdefault(topic, []).append((first, stop))

    for index, (offset, body_start, level, title) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        while ancestry and ancestry[-1][0] >= level:
            ancestry.pop()
        owner = ownership.owner(title, heading=True) if _topic_heading(level, title) else None
        inherited = combine_topic_owners(scope for _level, scope in ancestry)
        heading_scope = combine_topic_owners((inherited, owner))
        body = text[body_start:end] if isinstance(heading_scope, str) else ""
        selected = combine_topic_owners((heading_scope, ownership.owner(body))) if body else heading_scope
        belongs = isinstance(selected, str)
        if topic is not None and (selected != topic or inherited != topic):
            # A new topic boundary closes the current slice. An ordinary
            # sibling can resume it after a foreign subtree ends.
            flush(offset)
            topic = None
            has_body = False
        if belongs:
            if topic is None:
                topic = selected
                start = offset
            has_body = has_body or bool(body.strip())
        ancestry.append((level, owner))
    flush(len(text))
    return spans


def _weighted_terms(value: str) -> tuple[tuple[str, float], ...]:
    terms: dict[str, float] = {}
    for token in _LATIN_TERM_RE.findall(value.lower()):
        if len(token) >= 2:
            terms[token] = max(terms.get(token, 0.0), 3.0)
    for run in _CJK_RUN_RE.findall(value):
        if len(run) <= 2:
            terms[run] = max(terms.get(run, 0.0), 2.5)
        else:
            terms[run] = max(terms.get(run, 0.0), 3.5)
            for index in range(len(run) - 1):
                bigram = run[index : index + 2]
                terms[bigram] = max(terms.get(bigram, 0.0), 2.0)
    return tuple(terms.items())


def _heading_matches(actual: str, expected: str) -> bool:
    return expected in actual or actual in expected


def _markdown_lines(
    text: str, *, honor_code_fences=False, priority_headings: Mapping[int, str] | None = None,
) -> Iterable[tuple[int, str, tuple[int, str] | None]]:
    for offset, line, heading, fenced in _markdown_layout(text, priority_headings=priority_headings):
        yield offset, line, None if honor_code_fences and fenced else heading


def _markdown_layout(
    text: str, *, priority_headings: Mapping[int, str] | None = None,
) -> Iterable[tuple[int, str, tuple[int, str] | None, bool]]:
    """Keep historical layout headings even when they are comments inside a code block."""
    offset = 0
    fence = ""
    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
        # An unclosed example cannot continue into a separate loader-owned source.
        if priority_headings is not None and offset in priority_headings:
            fence = ""
        if marker := re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line):
            run, suffix = marker.groups()
            if fence and run.startswith(fence) and not suffix.strip():
                fence = ""
            elif not fence and (run[0] == "~" or "`" not in suffix):
                fence = run
        match = _MARKDOWN_HEADING_RE.match(line)
        heading = (len(match[1]), match[2].strip() or "未命名章节") if match else None
        yield offset, line, heading, bool(fence)
        offset += len(raw_line)


def _push_heading(parents: list[tuple[int, str]], level: int, title: str) -> None:
    if level == 2 and title.startswith("PRIORITY_SOURCE "):
        parents[:] = [(0, title)]
    else:
        while parents and parents[-1][0] >= level:
            parents.pop()
        parents.append((level, title))


@dataclass(frozen=True, slots=True)
class _MarkdownSection:
    location: str
    body: str
    source_id: str | None
    headings: tuple[str, ...]
    source_question: bool


def _paragraph_topic_owners(
    body: str, heading_owner: TopicOwner, ownership: ResumeTopicOwnership,
) -> tuple[tuple[int, ...], tuple[TopicOwner, ...]]:
    ends: list[int] = []
    owners: list[TopicOwner] = []
    start = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(body):
        ends.append(match.end())
        owners.append(combine_topic_owners((heading_owner, ownership.owner(body[start:match.start()]))))
        start = match.end()
    ends.append(len(body))
    owners.append(combine_topic_owners((heading_owner, ownership.owner(body[start:]))))
    return tuple(ends), tuple(owners)


def _markdown_sections(
    text: str, *, include_source_questions: bool = True, priority_headings: Mapping[int, str] | None = None,
    honor_code_fences: bool = False,
) -> tuple[_MarkdownSection, ...]:
    title = "正文"
    current: list[str] = []
    sections: list[_MarkdownSection] = []
    parents: list[tuple[int, str]] = []
    scope_parents: list[tuple[int, str]] = []
    source_id: str | None = None
    source_heading = ""
    scope_headings: tuple[str, ...] = ()
    source_question = False

    def flush() -> None:
        body = "\n".join(current).strip()
        if body:
            section_source = source_id
            if priority_headings is None and _PRIORITY_HEADING_RE.search(title):
                match = _PRIORITY_SOURCE_ID_RE.search(title)
                section_source = match.group(1) if match else ""
            location = title
            headings = scope_headings
            if source_heading and title != source_heading and not title.startswith(source_heading + " > "):
                location = f"{source_heading} > {title}"
                headings = (source_heading, *headings)
            sections.append(_MarkdownSection(location, body, section_source, headings, source_question))

    def source_root() -> str | None:
        return next(
            (value for _level, value in parents if value.startswith("PRIORITY_SOURCE ")),
            None,
        )

    for offset, line, heading, fenced in _markdown_layout(str(text or ""), priority_headings=priority_headings):
        boundary = priority_headings.get(offset) if priority_headings is not None else None
        if heading and not (honor_code_fences and fenced):
            flush()
            level, heading_text = heading
            if boundary is not None:
                source_id = boundary
                source_heading = heading_text if boundary else ""
            # GTE and Qwen caches are bound to these exact locations and
            # chunk ordinals. Only the ownership stack ignores fenced comments.
            _push_heading(parents, level, heading_text)
            title = " > ".join(value for _level, value in parents)
            if not fenced:
                _push_heading(scope_parents, level, heading_text)
                scope_headings = tuple(value for depth, value in scope_parents if _topic_heading(depth, value))
            source_question = False
            current = []
        else:
            root = source_root() if include_source_questions else None
            question = _SOURCE_QUESTION_RE.match(line) if root else None
            chapter = _SOURCE_CHAPTER_RE.match(line) if root and not question else None
            if question or chapter:
                # Plain-text source files are appended below a Markdown source
                # boundary. Their Q/A pairs and chapter lines are independent
                # units: inheriting the previous Markdown subheading can label
                # EMC as STM32, and a character window can mix two answers.
                flush()
                if question:
                    heading_text = f"问答：{question.group(1).strip()}"
                    current = [line]
                else:
                    heading_text = line.strip()
                    current = []
                title = f"{root} > {heading_text}"
                if not fenced:
                    scope_root = next((value for _level, value in scope_parents
                                       if value.startswith("PRIORITY_SOURCE ")), None)
                    if scope_root is not None:
                        # Independent Q/A rows drop the previous subsection,
                        # but still belong to an explicitly marked document.
                        document = tuple(value for depth, value in scope_parents
                                         if depth == 1 and _topic_heading(depth, value))
                        scope_headings = (scope_root, *document, heading_text)
                source_question = question is not None
                continue
            current.append(line)
    flush()
    return tuple(sections)
