"""Conservative aggregation of interviewer final utterances.

ASR final events are not guaranteed to align with a human question.  This
small stateful component lets the UI replace a still-running answer when a
nearby utterance is clearly a continuation, while keeping unrelated questions
separate.  It never calls a model and is safe to unit test with synthetic
timestamps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .turns import SupplementPolicy


@dataclass(frozen=True, slots=True)
class FollowUpDecision:
    text: str
    question_id: str
    revision: int
    merged: bool
    reason: str


class FollowUpAggregator:
    """Merge only semantically related finals inside bounded time windows."""

    def __init__(
        self,
        *,
        policy: SupplementPolicy | None = None,
        immediate_window_ms: int = 2_500,
        short_window_ms: int = 6_000,
        long_window_ms: int = 15_000,
    ) -> None:
        # Keep the historical constructor defaults for embedders that have
        # not migrated yet. Production callers pass the immutable session
        # policy, whose bounds are 1 s and 10 s.
        if policy is not None:
            self.policy = policy
            immediate_window_ms = policy.min_wait_ms
            long_window_ms = policy.max_wait_ms
            short_window_ms = min(max(policy.min_wait_ms * 6, policy.min_wait_ms), policy.max_wait_ms)
        else:
            self.policy = SupplementPolicy(min_wait_ms=1_000, max_wait_ms=10_000)
        if int(immediate_window_ms) < 0 or int(short_window_ms) < 0 or int(long_window_ms) < 0:
            raise ValueError("follow-up windows must not be negative")
        if int(immediate_window_ms) > int(short_window_ms) or int(short_window_ms) > int(long_window_ms):
            raise ValueError("follow-up windows must be ordered")
        self.immediate_window_ms = int(immediate_window_ms)
        self.short_window_ms = int(short_window_ms)
        self.long_window_ms = int(long_window_ms)
        self._question_id = ""
        self._text = ""
        self._last_final_ms: int | None = None
        self._revision = 0
        self._candidate_final_ms: int | None = None

    def reset(self) -> None:
        self._question_id = ""
        self._text = ""
        self._last_final_ms = None
        self._revision = 0
        self._candidate_final_ms = None

    def notify_candidate_final(self, timestamp_ms: int) -> None:
        self._candidate_final_ms = int(timestamp_ms)

    def accept(self, text: str, timestamp_ms: int) -> FollowUpDecision | None:
        value = _clean(text)
        if not value:
            return None
        now = int(timestamp_ms)
        if not self._question_id or self._last_final_ms is None:
            return self._start(value, now, "new_question")
        elapsed = now - self._last_final_ms
        candidate_spoke = (
            self._candidate_final_ms is not None
            and self._candidate_final_ms > self._last_final_ms
            and self._candidate_final_ms < now
        )
        if elapsed < 0 or elapsed > self.long_window_ms or candidate_spoke:
            return self._start(value, now, "new_question")
        if _starts_explicit_new_topic(value):
            return self._start(value, now, "explicit_new_topic")
        if not self._is_related(value, elapsed):
            return self._start(value, now, "different_topic")
        self._revision += 1
        self._text = f"{self._text} {value}".strip()
        self._last_final_ms = now
        return FollowUpDecision(
            text=self._text,
            question_id=self._question_id,
            revision=self._revision,
            merged=True,
            reason="follow_up_merged",
        )

    def _start(self, value: str, now: int, reason: str) -> FollowUpDecision:
        import uuid

        self._question_id = str(uuid.uuid4())
        self._text = value
        self._last_final_ms = now
        self._revision = 0
        self._candidate_final_ms = None
        return FollowUpDecision(value, self._question_id, 0, False, reason)

    def _is_related(self, value: str, elapsed: int) -> bool:
        compact = _compact(value)
        # The 0.8-second endpoint deliberately favors latency.  A second
        # interviewer final arriving almost immediately afterwards is much
        # more likely to be the other half of the same sentence than a new
        # topic, so merge it before applying the conservative semantic gate.
        if elapsed <= self.immediate_window_ms:
            return True
        if any(marker in compact for marker in _FOLLOW_UP_MARKERS):
            return True
        if elapsed <= self.short_window_ms:
            # Short fragments containing a reference word are usually a
            # second half of one interviewer question.  A topic overlap is a
            # stronger signal than the clock alone.
            if any(marker in compact for marker in _REFERENCE_MARKERS):
                return True
            overlap = _token_overlap(self._text, value)
            # A complex interviewer question can be split at a natural pause
            # without an explicit "另外/还有" marker.  Require topic overlap
            # and either a short continuation or an unfinished first clause;
            # this remains conservative for two unrelated complete questions.
            if overlap >= 0.18 and (len(compact) <= 90 or _ends_open(self._text)):
                return True
            if overlap >= 0.12 and _ends_open(self._text) and _starts_as_continuation(value):
                return True
        elif elapsed <= self.long_window_ms:
            # In the wider window only a clear syntactic continuation may
            # merge.  This covers a second final produced after a longer ASR
            # scheduling delay without merging an unrelated topic by time
            # alone.
            if _ends_open(self._text) and _starts_as_continuation(value):
                return True
        return False


_FOLLOW_UP_MARKERS = (
    "刚才", "另外", "还有", "以及", "并且", "如果", "那对于", "再问", "补充", "具体来说",
    "also", "and what about", "what if", "in addition", "follow up", "follow-up",
)
_REFERENCE_MARKERS = ("这个", "它", "上述", "前面", "这个问题", "that", "this", "it", "then")
_OPEN_ENDINGS = (
    "如何", "怎么", "怎样", "为什么", "以及", "并且", "如果", "当", "在", "对于",
    "包括", "分别", "能否", "是否", "以及如何", "以及怎么", "还要考虑",
)
_CONTINUATION_STARTS = (
    "以及", "并且", "如果", "另外", "还有", "同时", "此外", "其中", "这时", "那么",
    "再结合", "在这个基础上", "具体来说", "从这个角度", "还要考虑",
    "and", "also", "if", "in addition", "besides", "what about", "then",
)
_EXPLICIT_NEW_TOPIC_START = re.compile(
    r"^(?:现在|接下来|下面|那)?(?:换个|换到|转到|改讲|另一个|另外一个|下一个)(?:项目|话题|问题)?"
    r"|^(?:再问|我再问)一个(?:问题)?"
)


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).strip(" ，,。！？!?；;\n")


def _compact(value: str) -> str:
    return re.sub(r"[\s，,。！？!?；;：:]+", "", str(value or "").lower())


def _token_overlap(left: str, right: str) -> float:
    def grams(value: str) -> set[str]:
        compact = _compact(value)
        if len(compact) < 2:
            return {compact} if compact else set()
        return {compact[index : index + 2] for index in range(len(compact) - 1)}

    a, b = grams(left), grams(right)
    return len(a & b) / max(1, len(a | b))


def _ends_open(value: str) -> bool:
    compact = _compact(value)
    return any(compact.endswith(marker) for marker in _OPEN_ENDINGS)


def _starts_as_continuation(value: str) -> bool:
    compact = _compact(value)
    return any(compact.startswith(marker) for marker in _CONTINUATION_STARTS)


def _starts_explicit_new_topic(value: str) -> bool:
    return bool(_EXPLICIT_NEW_TOPIC_START.search(_compact(value)))


__all__ = ["FollowUpAggregator", "FollowUpDecision"]
