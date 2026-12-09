"""Resolve topic ownership from one pack's declared IDs and labels."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from enum import Enum
from functools import lru_cache
from heapq import merge

from ..domain import ResumeProjectTopic


class _Conflict(Enum):
    UNKNOWN_OR_MIXED_TOPIC = 1


TopicOwner = str | _Conflict | None
_PROJECT_MARKER_RE = re.compile(r"(?<![a-z0-9_-])project-[a-z0-9_-]+")
_ID_TOKENS_RE = re.compile(r"[a-z0-9]+")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")


def combine_topic_owners(owners: Iterable[TopicOwner]) -> TopicOwner:
    known = {owner for owner in owners if owner is not None}
    if len(known) > 1:
        return _Conflict.UNKNOWN_OR_MIXED_TOPIC
    return next(iter(known), None)


def normalize_topic_spacing(value: str) -> str:
    """Fold horizontal spaces only, leaving original clause boundaries intact."""
    return _HORIZONTAL_SPACE_RE.sub(" ", value)


@lru_cache(maxsize=512)
def topic_name_pattern(term: str, *, word_characters: str = "a-z0-9") -> re.Pattern[str]:
    """Match a name in the original text view without joining separate clauses."""
    literal = _HORIZONTAL_SPACE_RE.pattern.join(map(re.escape, _HORIZONTAL_SPACE_RE.split(term)))
    if term[:1].isascii():
        literal = rf"(?<![{word_characters}]){literal}"
    if term[-1:].isascii():
        literal = rf"{literal}(?![{word_characters}])"
    return re.compile(literal)


def matching_topic_names(
    text: str,
    patterns: Iterable[tuple[str, re.Pattern[str]]],
    *,
    is_negated: Callable[[str, int], bool] | None = None,
) -> set[str]:
    """Resolve places where a complete name contains a shorter topic name."""
    def spans(owner: str, pattern: re.Pattern[str]) -> Iterator[tuple[int, int, str]]:
        offset = 0
        while match := pattern.search(text, offset):
            yield match.start(), -match.end(), owner
            # A name that starts inside another occurrence can still extend it.
            offset = match.start() + 1

    owners: set[str] = set()
    covering_start = covering_end = -1
    # Start-ordered iterators put longer names first at the same start. Keep
    # identical spans for collision detection, and disjoint mentions as evidence.
    for start, negative_end, owner in merge(*(spans(owner, pattern) for owner, pattern in patterns)):
        end = -negative_end
        if end < covering_end or (end == covering_end and start != covering_start):
            continue
        covering_start, covering_end = start, end
        # A negated complete label still owns its span. Its inner short name
        # must not become an independent affirmative mention.
        if owner not in owners and (is_negated is None or not is_negated(text, start)):
            owners.add(owner)
    return owners


class ResumeTopicOwnership:
    """Share explicit markers and label resolution across local evidence paths."""

    def __init__(self, projects: tuple[ResumeProjectTopic, ...]) -> None:
        self._names: dict[str, tuple[str, ...]] = {}
        prefixes: dict[str, set[str]] = {}
        labels: dict[str, set[str]] = {}
        ids: dict[str, set[str]] = {}
        for project in projects:
            project_id = str(project.project_id or "").strip()
            if not project_id:
                continue
            id_term = project_id.casefold()
            label = normalize_topic_spacing(str(project.label or "").strip().casefold())
            self._names[project_id] = (id_term, label) if label and label != id_term else (id_term,)
            tokens = _ID_TOKENS_RE.findall(id_term)
            if tokens:
                ids.setdefault("project-" + "-".join(tokens), set()).add(project_id)
                for count in range(1, len(tokens)):
                    prefixes.setdefault("project-" + "-".join(tokens[:count]), set()).add(project_id)
            label_tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", project.label or "")
            if label_tokens:
                labels.setdefault("project-" + "-".join(label_tokens).casefold(), set()).add(project_id)
        # Exact declarations retain priority over legacy shortened markers.
        self._markers = {**prefixes, **labels, **ids}
        self._max_marker_words = max((marker.count("-") for marker in self._markers), default=0)
        self._heading_patterns = tuple(
            (owner, topic_name_pattern(name, word_characters="a-z0-9_-"))
            for owner, names in self._names.items() for name in names
        )
        self._body_patterns = tuple(
            (owner, topic_name_pattern(name))
            for owner, names in self._names.items() for name in names
        )

    def owner(self, text: str, *, heading: bool = False) -> TopicOwner:
        """Resolve complete markers before considering independent topic names."""
        value = text.casefold()
        owners: set[str] = set()
        for match in _PROJECT_MARKER_RE.finditer(value):
            matched = self._markers.get(match[0].replace("_", "-"))
            if matched is None:
                # An unknown longer marker cannot borrow a declared prefix.
                return _Conflict.UNKNOWN_OR_MIXED_TOPIC
            owners.update(matched)
        value = _PROJECT_MARKER_RE.sub(" ", value)
        if heading:
            value = normalize_topic_spacing(value)
            title = value.strip("[] ")
            exact = {project_id for project_id, names in self._names.items() if title in names}
            if exact:
                # A declared full label can contain a different topic's short name.
                return combine_topic_owners(owners | exact)
        owners.update(matching_topic_names(value, self._heading_patterns if heading else self._body_patterns))
        return combine_topic_owners(owners)

    def card_id_owner(self, card_id: str) -> TopicOwner:
        """Recognize legacy card IDs such as ``archive_fpga_intro`` by components."""
        owner = self.owner(card_id, heading=True)
        if owner is not None:
            return owner
        words = _ID_TOKENS_RE.findall(card_id.casefold())
        owners: set[str] = set()
        start = 0
        while start < len(words):
            for stop in range(min(len(words), start + self._max_marker_words), start, -1):
                matched = self._markers.get("project-" + "-".join(words[start:stop]))
                if matched is not None:
                    # The longest declaration at this position owns its components.
                    owners.update(matched)
                    start = stop
                    break
            else:
                start += 1
        return combine_topic_owners(owners)
