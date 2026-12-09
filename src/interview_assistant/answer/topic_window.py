"""Conservative current-topic routing for short interview follow-ups.

The ASR transcript remains authoritative and is never rewritten here.  This
module only decides whether a bounded, same-project topic window may be offered
to DeepSeek as a *candidate*.  The model still has to decide whether the new
utterance continues that topic or starts a new one.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..domain import Evidence, RetrievalBundle, TopicWindow
from ..knowledge.topic_ownership import topic_name_pattern

# A topic window is intentionally short-lived.  It is useful during a normal
# interviewer follow-up, but must not turn an unrelated later question into a
# continuation merely because the interview has been running for a long time.
TOPIC_WINDOW_MAX_AGE_SECONDS = 90.0
TOPIC_WINDOW_MAX_TURNS = 4
TOPIC_WINDOW_MAX_ANCHORS = 8
TOPIC_WINDOW_MAX_EVIDENCE = 6

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_NEW_TOPIC_MARKERS = (
    "换个话题",
    "换一个话题",
    "另一个问题",
    "再问一个问题",
    "另外一个问题",
    "另一个项目",
    "除此之外",
    "不谈这个",
    "先不说这个",
    "回到另一个",
)
_PREVIOUS_TURN_MARKERS = (
    "上一题",
    "上一个问题",
    "上一个答案",
    "前面说",
    "前面提",
    "上面说",
    "上面提",
    "前述",
    "上述",
)
_FOLLOW_UP_LEAD = r"(?:(?:那么|那|所以|然后|好|嗯|啊|呃|哦|请)[\s，,]*)*"
_REFERENCE_HEAD = re.compile(
    rf"^{_FOLLOW_UP_LEAD}(?:"
    r"它们?|这部分|这一点|这两个模块|这两部分|(?:该|本|这份)项目|"
    r"(?:你(?:们)?|您)?刚才(?:的|说|讲|提|问|那|这|怎么|如何|怎样)|"
    r"刚才(?:你(?:们)?|您)(?:说|讲|提|问)|"
    r"(?:继续|再具体|进一步)(?:说|讲|解释|怎么|如何|怎样)|"
    r"(?:这个|那个)\s*(?=$|[，,。！？!?；;：:]|"
    r"项目|模块|接口|方案|设计|做法|方法|问题|的|怎么|如何|怎样|为什么|是否|能否|"
    r"具体|还有|是(?:怎么|如何|怎样|不是)))"
)
_NAMED_REFERENCE_HEAD = re.compile(rf"^{_FOLLOW_UP_LEAD}(?:这个|那个)\s*")
_ELLIPTIC_ACTION = re.compile(
    rf"^{_FOLLOW_UP_LEAD}(?:(?:怎么|如何|怎样)(?:验证|测试|实现|定位|解决|处理|做|设计)"
    r"|具体(?:讲讲|说说|说明|解释)(?:一下)?(?:难点|细节|边界|取舍))"
    r"(?:的|一下|一下呢|呢|吗)?[\s。！？!?]*$"
)
_FOLLOW_UP_ACTIONS = (
    "怎么验证",
    "如何验证",
    "怎样验证",
    "怎么测试",
    "如何测试",
    "怎样测试",
    "怎么实现",
    "如何实现",
    "怎样实现",
    "怎么定位",
    "如何定位",
    "怎样定位",
    "怎么解决",
    "如何解决",
    "为什么",
    "原因",
    "难点",
    "边界",
    "异常",
    "改进",
    "细节",
    "参数",
    "结果",
    "具体",
)
_GENERIC_BIGRAMS = frozenset(
    {
        "什么",
        "怎么",
        "如何",
        "为何",
        "为什么",
        "哪个",
        "哪些",
        "是否",
        "请问",
        "介绍",
        "一下",
        "这个",
        "那个",
        "涉及",
        "相关",
        "问题",
        "内容",
        "方面",
        "进行",
        "需要",
        "设计",
        "开发",
        "实现",
        "验证",
        "测试",
        "原理",
        "机制",
        "作用",
        "项目",
    }
)


@dataclass(frozen=True, slots=True)
class TopicRelation:
    """Local decision used to choose the prompt boundary."""

    mode: str
    score: float
    reason: str

    @property
    def is_candidate(self) -> bool:
        return self.mode == "CONTINUE_CANDIDATE"


def topic_window_is_usable(
    window: TopicWindow | None,
    *,
    project_id: str,
    pack_epoch: str,
    now: float,
    max_age_seconds: float = TOPIC_WINDOW_MAX_AGE_SECONDS,
) -> bool:
    """Validate the same-project, same-pack and age boundary."""

    if window is None:
        return False
    if not str(project_id or "").strip() or window.project_id != project_id:
        return False
    if not str(pack_epoch or "").strip() or window.pack_epoch != pack_epoch:
        return False
    if not window.window_id or not window.topic_label:
        return False
    if not window.anchors and not window.evidence and not window.fixed_candidate_ids:
        return False
    if int(window.turn_count) < 1 or int(window.turn_count) > TOPIC_WINDOW_MAX_TURNS:
        return False
    updated = float(window.updated_at)
    if updated <= 0.0:
        return False
    # Human-selected context is released by the shared router's semantic
    # boundary/explicit clear, not by elapsed time during a long answer.
    if window.manual_lock:
        return True
    expires_at = float(getattr(window, "expires_at", 0.0) or 0.0)
    if expires_at > 0.0 and float(now) > expires_at:
        return False
    age = max(0.0, float(now) - updated)
    return age <= max(0.0, float(max_age_seconds))


def classify_topic_relation(
    question: str,
    window: TopicWindow | None,
    *,
    project_id: str,
    pack_epoch: str,
    now: float,
    current_anchors: Sequence[str] = (),
) -> TopicRelation:
    """Classify a question as a possible continuation or a new topic.

    The local gate is intentionally conservative:

    * explicit new-topic wording always clears the window;
    * an anaphoric subject or omitted argument can use a live window;
    * a short question with independently overlapping anchors can use a live window; and
    * an unrelated or unsupported question receives no old topic evidence.

    A ``CONTINUE_CANDIDATE`` result is not a semantic verdict.  It authorizes
    the prompt to show the prior topic to DeepSeek with instructions to accept
    or reject the continuation.
    """

    if not topic_window_is_usable(
        window,
        project_id=project_id,
        pack_epoch=pack_epoch,
        now=now,
    ):
        return TopicRelation("NONE", 0.0, "没有同项目、同资料包且未过期的当前主题窗口")

    normalized = _compact(question)
    if not normalized:
        return TopicRelation("NONE", 0.0, "当前 ASR 为空")
    if _contains_any(normalized, _NEW_TOPIC_MARKERS):
        return TopicRelation("NONE", 0.0, "检测到明确的新话题表达")

    assert window is not None
    window_anchor_keys = tuple(
        key for key in (_compact(value) for value in window.anchors) if len(key) >= 2
    )
    current_anchor_keys = tuple(
        key for key in (_compact(value) for value in current_anchors) if len(key) >= 2
    )
    anchor_overlap = _anchors_overlap(current_anchor_keys, window_anchor_keys)
    # A determiner naming a fresh subject or a pronoun referring to an object
    # introduced within this question does not identify the prior topic.
    text = question.strip()
    named_reference = _NAMED_REFERENCE_HEAD.match(text)
    same_named_anchor = named_reference is not None and any(
        topic_name_pattern(anchor.casefold()).match(text.casefold(), named_reference.end())
        for anchor in window.anchors if len(anchor.strip()) >= 2
    )
    references_previous = (
        bool(_REFERENCE_HEAD.match(text) or _ELLIPTIC_ACTION.fullmatch(text))
        or _contains_any(normalized, _PREVIOUS_TURN_MARKERS)
        or same_named_anchor
    )
    has_follow_up_action = _contains_any(normalized, _FOLLOW_UP_ACTIONS)
    short_question = len(normalized) <= 30

    # With a different current anchor, only an explicit contextual dependency
    # can justify offering the previous topic as a limited candidate.
    disjoint_topic = bool(current_anchor_keys) and not anchor_overlap
    if disjoint_topic and not (references_previous and short_question):
        return TopicRelation("NONE", 0.0, "当前问题出现与窗口不重叠的主题锚点")

    # Common phrasing can support a candidate but cannot authorize evidence
    # from a different question on its own.
    candidate = ((references_previous and short_question)
                 or (anchor_overlap and (short_question or has_follow_up_action)))
    if not candidate:
        return TopicRelation("NONE", 0.0, "没有足够的当前主题承接信号")

    score = 0.0
    reasons: list[str] = []
    if references_previous:
        score += 0.55
        reasons.append("指向前文或省略对象")
    if has_follow_up_action:
        score += 0.18
        reasons.append("追问动作")
    if anchor_overlap:
        score += 0.28
        reasons.append("主题锚点重叠")
    if _question_overlap(normalized, window.source_question):
        score += 0.16
        reasons.append("与上一问有有效词组重叠")

    return TopicRelation(
        "CONTINUE_CANDIDATE",
        min(1.0, score),
        "、".join(reasons) or "当前主题候选",
    )


def topic_window_retrieval_query(query: str, window: TopicWindow) -> str:
    """Add only bounded topic anchors to a local retrieval query.

    This string is never used as the durable ASR question and must be paired
    with the original question as the audit query by the caller.
    """

    anchors = "；".join(str(value).strip() for value in window.anchors[:4] if str(value).strip())
    if not anchors:
        return str(query or "").strip()
    return f"{str(query or '').strip()}\n当前主题窗口候选锚点：{anchors}"


def build_topic_window(
    *,
    project_id: str,
    pack_epoch: str,
    question: str,
    question_id: str,
    question_revision: int,
    evidence: RetrievalBundle | None,
    fixed_candidate_ids: Sequence[str] = (),
    now: float,
    previous: TopicWindow | None = None,
    topic_id: str = "",
    topic_label: str = "",
    subtopic: str = "",
    relation_mode: str = "AUTO_CANDIDATE",
    manual_lock: bool = False,
) -> TopicWindow | None:
    """Create or advance one bounded window using only active-pack evidence."""

    if previous is not None and not topic_window_is_usable(
        previous,
        project_id=project_id,
        pack_epoch=pack_epoch,
        now=now,
    ):
        previous = None
    current_evidence = tuple(evidence.hits[:TOPIC_WINDOW_MAX_EVIDENCE]) if evidence else ()
    current_anchors = tuple(
        str(value).strip()
        for value in (evidence.topic_anchors if evidence else ())
        if str(value).strip()
    )
    current_fixed = tuple(
        dict.fromkeys(str(value).strip() for value in fixed_candidate_ids if str(value).strip())
    )[:3]
    if not current_anchors and not current_evidence and not current_fixed and previous is None:
        return None

    anchors = _merge_strings(
        current_anchors,
        previous.anchors if previous is not None else (),
        limit=TOPIC_WINDOW_MAX_ANCHORS,
    )
    fixed = _merge_strings(
        current_fixed,
        previous.fixed_candidate_ids if previous is not None else (),
        limit=3,
    )
    evidence_items = _merge_evidence(
        current_evidence,
        previous.evidence if previous is not None else (),
    )
    confidence = max(
        float(evidence.confidence) if evidence is not None else 0.0,
        float(previous.confidence) if previous is not None else 0.0,
    )
    label = str(topic_label or "").strip()[:240] or _topic_label(
        anchors, fixed, evidence_items
    )
    if not label:
        return None
    window_id = previous.window_id if previous is not None else f"{project_id}:{question_id}"
    turn_count = (int(previous.turn_count) + 1) if previous is not None else 1
    effective_topic_id = (
        str(topic_id or "").strip()[:128]
        or (previous.topic_id if previous is not None else "")
        or (fixed[0] if fixed else "")
    )
    effective_subtopic = (
        str(subtopic or "").strip()[:240]
        or (previous.subtopic if previous is not None else "")
    )
    effective_relation = str(relation_mode or "AUTO_CANDIDATE").strip()[:64]
    if previous is not None and not str(relation_mode or "").strip():
        effective_relation = previous.relation_mode or "AUTO_CANDIDATE"
    effective_manual_lock = bool(manual_lock or (previous.manual_lock if previous else False))
    evidence_ids = tuple(
        dict.fromkeys(
            str(item.evidence_id).strip()
            for item in evidence_items
            if str(item.evidence_id).strip()
        )
    )[:TOPIC_WINDOW_MAX_EVIDENCE]
    return TopicWindow(
        project_id=project_id,
        pack_epoch=pack_epoch,
        window_id=window_id,
        topic_label=label,
        source_question=str(question or "").strip()[:800],
        source_question_id=str(question_id or "").strip(),
        source_revision=max(0, int(question_revision)),
        anchors=anchors,
        evidence=evidence_items,
        fixed_candidate_ids=fixed,
        confidence=min(1.0, max(0.0, confidence)),
        created_at=previous.created_at if previous is not None else float(now),
        updated_at=float(now),
        turn_count=min(TOPIC_WINDOW_MAX_TURNS, max(1, turn_count)),
        topic_id=effective_topic_id,
        subtopic=effective_subtopic,
        relation_mode=effective_relation,
        manual_lock=effective_manual_lock,
        evidence_ids=evidence_ids,
        expires_at=float(now) + TOPIC_WINDOW_MAX_AGE_SECONDS,
    )


def topic_window_retrieval_bundle(
    bundle: RetrievalBundle,
    window: TopicWindow,
) -> RetrievalBundle:
    """Use prior same-topic excerpts only when current retrieval is empty."""

    if bundle.hits or not window.evidence:
        return bundle
    return RetrievalBundle(
        query=bundle.query,
        hits=window.evidence[:TOPIC_WINDOW_MAX_EVIDENCE],
        evidence_sufficient=True,
        confidence=min(0.75, max(float(bundle.confidence), float(window.confidence))),
        topic_anchors=window.anchors,
        retrieval_mode="TOPIC_WINDOW",
    )


def _compact(value: object) -> str:
    return "".join(
        character.casefold()
        for character in str(value or "")
        if character.isalnum() or bool(_CJK_RE.fullmatch(character))
    )


def _contains_any(value: str, phrases: Sequence[str]) -> bool:
    return any(_compact(phrase) and _compact(phrase) in value for phrase in phrases)


def _anchors_overlap(current: Sequence[str], previous: Sequence[str]) -> bool:
    return any(
        left in right or right in left
        for left in current
        for right in previous
        if len(left) >= 2 and len(right) >= 2
    )


def _question_overlap(current: str, previous: str) -> bool:
    current_bigrams = _meaningful_bigrams(current)
    previous_bigrams = _meaningful_bigrams(previous)
    return len(current_bigrams & previous_bigrams) >= 2


def _meaningful_bigrams(value: str) -> set[str]:
    compact = _compact(value)
    return {
        compact[index : index + 2]
        for index in range(max(0, len(compact) - 1))
        if compact[index : index + 2] not in _GENERIC_BIGRAMS
    }


def _merge_strings(
    first: Sequence[str], second: Sequence[str], *, limit: int
) -> tuple[str, ...]:
    result: list[str] = []
    for value in (*first, *second):
        normalized = " ".join(str(value or "").split()).strip()
        if not normalized or normalized in result:
            continue
        result.append(normalized[:160])
        if len(result) >= limit:
            break
    return tuple(result)


def _merge_evidence(
    first: Sequence[Evidence], second: Sequence[Evidence]
) -> tuple[Evidence, ...]:
    result: list[Evidence] = []
    seen: set[tuple[str, str, str]] = set()
    for item in (*first, *second):
        key = (str(item.source_kind), str(item.location), str(item.text))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= TOPIC_WINDOW_MAX_EVIDENCE:
            break
    return tuple(result)


def _topic_label(
    anchors: Sequence[str], fixed_candidate_ids: Sequence[str], evidence: Sequence[Evidence]
) -> str:
    values = [str(value).strip() for value in anchors[:3] if str(value).strip()]
    if not values:
        values = [str(value).strip() for value in fixed_candidate_ids[:2] if str(value).strip()]
    if not values and evidence:
        values = [str(evidence[0].location).strip()]
    return " / ".join(values)[:240]
