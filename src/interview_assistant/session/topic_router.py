"""Pack-scoped topic admission, independent of Qt and transport state.

Preview is side-effect free: a failed answer queue admission must not change
the selected topic. Commit uses a sequence fence, including explicit clears.
No clock expiry is used for a manual selection during a long spoken answer.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite

from ..discourse import (
    Relation,
    analyze_discourse,
    discourse_text,
    is_anchored_attribute_question,
    is_standalone_definition,
    negated_reference,
)
from ..domain import ResumeProjectTopic, RetrievalBundle, TopicWindow
from ..knowledge.topic_ownership import matching_topic_names, topic_name_pattern
from .topic_projection import PublicTopic

# A label may combine a distinctive Latin anchor with a generic Chinese
# suffix, such as APB plus 验证. The suffix must not claim an unrelated turn.
_GENERIC_CHINESE_TOPIC_ANCHORS = frozenset({
    '项目', '系统', '算法', '方案', '模块', '接口', '设计', '开发', '处理',
    '验证', '测试', '恢复', '通信', '链路', '状态机', '日志', '融合',
    '校正', '测量', '仲裁', '取消', '隔离',
})
_EXPLICIT_TOPIC_TRANSITION = re.compile(
    r'(?:请|现在|下面|接下来|然后|我们)?\s*(?:转到|切到|换到|改讲|改为|接着讲|开始讲)'
)


def topic_clock_allows_restore(
    snapshot: Mapping[str, object], *, now_wall: float, now_monotonic: float
) -> bool:
    """Admit a durable automatic hint only in a verifiable clock epoch.

    Wall and monotonic elapsed time must agree. A legacy snapshot without both
    samples cannot prove that its monotonic timestamps belong to this boot.
    The tolerance covers sampling jitter, while a clock jump or reboot drops
    only the hint; it does not prevent recovery of the session itself.
    """

    if bool(snapshot.get("manual_lock", False)):
        return True
    try:
        wall = float(snapshot["clock_wall_at_snapshot"])
        mono = float(snapshot["clock_monotonic_at_snapshot"])
        updated = float(snapshot["updated_at"])
        expires = float(snapshot["expires_at"])
        current_wall = float(now_wall)
        current_mono = float(now_monotonic)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if not all(isfinite(value) for value in (
        wall, mono, updated, expires, current_wall, current_mono
    )):
        return False
    if min(wall, mono, updated, expires) <= 0.0 or expires < updated:
        return False
    wall_elapsed = current_wall - wall
    mono_elapsed = current_mono - mono
    if wall_elapsed < 0.0 or mono_elapsed < 0.0:
        return False
    if abs(wall_elapsed - mono_elapsed) > 2.0:
        return False
    return mono >= updated and current_mono >= updated and current_mono <= expires


@dataclass(frozen=True, slots=True)
class TopicScope:
    project_id: str
    pack_epoch: str
    session_id: str


@dataclass(frozen=True, slots=True)
class TopicState:
    scope: TopicScope
    sequence: int = 0
    manual_topic_id: str = ''
    release_reason: str = ''
    clear_barrier: int = 0


@dataclass(frozen=True, slots=True)
class TopicAdmission:
    before: TopicState
    after: TopicState
    request_topic_id: str
    clear_evidence: bool = False


class TopicRouter:
    """Own automatic context and manual topic selection for one pack scope.

    ``preview`` is deliberately side-effect free: retrieval or prompt assembly
    may fail after routing, so a selection becomes visible only when ``commit``
    proves no newer topic operation won the race. Desktop and phone adapters
    must use this owner instead of editing topic state independently.
    """

    def __init__(self) -> None:
        self.state = TopicState(TopicScope('', '', ''))
        self._topics: dict[str, ResumeProjectTopic] = {}
        self._window: TopicWindow | None = None

    @property
    def window(self) -> TopicWindow | None:
        return self._window

    def public_topics(
        self, scope: TopicScope,
    ) -> tuple[PublicTopic | None, PublicTopic | None]:
        """Copy this bound owner's facts, without binding or expiring its window.

        An old Runtime publication must never borrow a successor Router's
        catalog or window. Projection has no admission or persistence effects.
        """
        if scope != self.state.scope or not all((scope.project_id, scope.pack_epoch, scope.session_id)):
            return None, None
        selected = self._topics.get(self.state.manual_topic_id)
        manual = (
            PublicTopic(selected.project_id, selected.label[:128] or selected.project_id,
                        relation_mode="MANUAL", source="user", confidence=1.0)
            if selected is not None else None
        )
        window = self._window
        automatic = None
        if window is not None and (window.project_id, window.pack_epoch) == (
                scope.project_id, scope.pack_epoch):
            automatic = PublicTopic(
                window.topic_id or window.window_id,
                window.topic_label[:128] or "未知",
                subtopic=window.subtopic[:128],
                relation_mode=window.relation_mode[:64] or "UNKNOWN",
                source="automatic", confidence=window.confidence,
            )
        return manual, automatic

    def bind(self, scope: TopicScope, topics: tuple[ResumeProjectTopic, ...]) -> None:
        catalog = {topic.project_id: topic for topic in topics}
        if len(catalog) != len(topics) or any(not key for key in catalog):
            raise ValueError('Invalid topic catalog')
        if scope != self.state.scope or catalog != self._topics:
            self.state = TopicState(scope, self.state.sequence + 1,
                                    release_reason='scope_changed',
                                    clear_barrier=self.state.clear_barrier + 1)
            self._window = None
        self._topics = catalog

    def preview(self, question: str, *, explicit_topic: str | None = None,
                clear_all: bool = False) -> TopicAdmission:
        before = self.state
        selected = before.manual_topic_id
        reason = before.release_reason
        clear = clear_all
        discourse = analyze_discourse(question)
        text = discourse_text(question)
        mentioned = self._mentioned_topics(text)
        if clear_all:
            selected, reason = '', 'user_cleared_topic'
        elif explicit_topic is not None:
            if explicit_topic and explicit_topic not in self._topics:
                raise ValueError('该简历项目不属于当前面试资料包。')
            selected = explicit_topic
            reason = '' if selected else 'user_released_manual_topic'
            clear = selected != before.manual_topic_id
        else:
            if discourse.explicit_topic_change:
                selected, reason, clear = '', 'explicit_topic_change', True
            elif (selected and mentioned - {selected}
                  and not is_standalone_definition(text)
                  and (discourse.relation not in {
                      Relation.INCOMPLETE, Relation.FEEDBACK, Relation.END
                  } or _EXPLICIT_TOPIC_TRANSITION.search(text))):
                selected, reason, clear = '', 'different_resume_topic', True
        request_topic = selected
        if explicit_topic is None and selected:
            # Visible manual selection and per-request dossier are independent.
            # General self-contained questions do not clear history or force a
            # project. Only contextual questions/anchored nominal references
            # inherit the complete dossier; retrieval cannot narrow it here.
            reliable = (discourse.relation == Relation.FOLLOWUP or
                        (selected in mentioned and (
                            discourse.relation == Relation.REFERENCE or
                            (discourse.complete_question and is_anchored_attribute_question(text)))))
            if not reliable:
                request_topic = ''
        after = replace(before, sequence=before.sequence + 1,
                        manual_topic_id=selected, release_reason=reason,
                        clear_barrier=before.clear_barrier + int(clear))
        return TopicAdmission(before, after, request_topic, clear)

    def commit(self, admission: TopicAdmission) -> TopicState:
        # Compare the full immutable state, not only its sequence. This also
        # rejects a preview retained from another pack or restored session.
        if admission.before != self.state:
            raise ValueError('Stale topic admission')
        self.state = admission.after
        if admission.clear_evidence:
            self._window = None
        return self.state

    def clear_automatic(self) -> None:
        self._window = None

    def restore_automatic(self, window: TopicWindow | None) -> None:
        if isinstance(window, TopicWindow) and (
                window.project_id != self.state.scope.project_id
                or window.pack_epoch != self.state.scope.pack_epoch):
            raise ValueError('Stale automatic topic scope')
        self._window = window

    def usable_window(self, *, now: float) -> TopicWindow | None:
        from ..answer.topic_window import topic_window_is_usable

        if not topic_window_is_usable(
                self._window,
                project_id=self.state.scope.project_id,
                pack_epoch=self.state.scope.pack_epoch,
                now=now):
            self._window = None
        return self._window

    def classify(self, question: str, *, now: float,
                 current_anchors=(), window=None, use_current: bool = True):
        from ..answer.topic_window import classify_topic_relation

        candidate = self.usable_window(now=now) if use_current else window
        return classify_topic_relation(
            question,
            candidate,
            project_id=self.state.scope.project_id,
            pack_epoch=self.state.scope.pack_epoch,
            now=now,
            current_anchors=current_anchors,
        )

    def build_automatic(
        self,
        *,
        question: str,
        question_id: str,
        question_revision: int,
        evidence: RetrievalBundle | None,
        fixed_candidate_ids=(),
        now: float,
        previous: TopicWindow | None = None,
        topic_id: str = '',
        topic_label: str = '',
        subtopic: str = '',
        relation_mode: str = 'AUTO_CANDIDATE',
        manual_lock: bool = False,
    ) -> TopicWindow | None:
        """Build and own the sole automatic window for this bound scope."""

        from ..answer.topic_window import build_topic_window

        window = build_topic_window(
            project_id=self.state.scope.project_id,
            pack_epoch=self.state.scope.pack_epoch,
            question=question,
            question_id=question_id,
            question_revision=question_revision,
            evidence=evidence,
            fixed_candidate_ids=fixed_candidate_ids,
            now=now,
            previous=previous,
            topic_id=topic_id,
            topic_label=topic_label,
            subtopic=subtopic,
            relation_mode=relation_mode,
            manual_lock=manual_lock,
        )
        self._window = window
        return window

    def note_recovery_boundary(self, scope: TopicScope) -> None:
        if scope != self.state.scope:
            raise ValueError('Stale topic recovery scope')
        self.state = replace(self.state, sequence=self.state.sequence + 1,
            manual_topic_id='', release_reason='recovery_topic_boundary',
            clear_barrier=self.state.clear_barrier + 1)
        self._window = None

    def request_window_mode(self, *, has_candidate: bool) -> str:
        if has_candidate:
            return 'CONTINUE_CANDIDATE'
        if self.state.release_reason in {'user_cleared_topic', 'recovery_topic_boundary'}:
            return 'CLEARED'
        return 'NONE'

    def matching_topics(self, question: str) -> tuple[ResumeProjectTopic, ...]:
        """Return unnegated, pack-owned matches without choosing among them."""
        mentioned = self._mentioned_topics(discourse_text(question))
        return tuple(topic for key, topic in self._topics.items() if key in mentioned)

    def _mentioned_topics(self, text: str) -> set[str]:
        patterns = []
        owners: dict[str, set[str]] = {}
        for topic_id, topic in self._topics.items():
            for token in re.findall(r'[a-z][a-z0-9+.#-]{1,}', topic.label.casefold()):
                owners.setdefault(token, set()).add(topic_id)
        for topic_id, topic in self._topics.items():
            # Only manifest labels authorize anchors; no company or resume
            # project constants are embedded in this shared production path.
            label = topic.label.casefold()
            latin = re.findall(r'[a-z][a-z0-9+.#-]{1,}', label)
            if label:
                patterns.append((topic_id, topic_name_pattern(label)))
            patterns.extend(
                (topic_id, topic_name_pattern(word))
                for word in latin if owners[word] == {topic_id}
            )
            # Chinese names come from this pack's catalog, never from historical
            # case constants. Shared names cannot disambiguate two projects.
            patterns.extend(
                (topic_id, topic_name_pattern(word))
                for word in re.findall(r'[\u4e00-\u9fff]{2,}', label)
                if word not in _GENERIC_CHINESE_TOPIC_ANCHORS
                and sum(word in t.label.casefold() for t in self._topics.values()) == 1
            )
        return matching_topic_names(text, patterns, is_negated=negated_reference)
