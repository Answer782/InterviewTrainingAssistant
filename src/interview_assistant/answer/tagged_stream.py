"""Incremental parser for DeepSeek's hidden answer section markers."""

from __future__ import annotations

from dataclasses import dataclass

from ..domain import AnswerSection

_TAG_NAMES = {
    "RAPID": AnswerSection.RAPID,
    "DETAIL": AnswerSection.DETAIL,
    "FOLLOW_UP": AnswerSection.FOLLOW_UP,
}
_MAX_MARKER_LENGTH = 64


@dataclass(frozen=True, slots=True)
class TaggedText:
    section: AnswerSection
    text: str


class TaggedAnswerStreamParser:
    """Strip section markers of up to 64 characters across network chunks.

    Marker names are case-insensitive and allow whitespace before and after
    the name and before the optional closing slash.
    """

    def __init__(self, *, initial_section: AnswerSection = AnswerSection.RAPID) -> None:
        # Legacy tagged callers can retain their opening section. Final-only
        # providers must place untagged remote prose in their formal body from
        # the first delta, so UI, SQLite and completion hashes describe it alike.
        if not isinstance(initial_section, AnswerSection):
            raise ValueError("invalid_initial_answer_section")
        self._initial_section = initial_section
        self.section = initial_section
        self._pending = ""
        self._parts: dict[AnswerSection, list[str]] = {
            AnswerSection.RAPID: [],
            AnswerSection.DETAIL: [],
            AnswerSection.FOLLOW_UP: [],
        }

    def reset(self) -> None:
        self.section = self._initial_section
        self._pending = ""
        for parts in self._parts.values():
            parts.clear()

    def feed(self, fragment: str) -> tuple[TaggedText, ...]:
        if not fragment:
            return ()
        value = self._pending + fragment
        self._pending = ""
        emitted: list[TaggedText] = []
        cursor = 0
        literal_start = 0
        while (start := value.find("<", cursor)) >= 0:
            candidate = value[start + 1:start + _MAX_MARKER_LENGTH]
            marker, delimiter, _ = candidate.partition(">")
            body = marker.lstrip().removeprefix("/").lstrip()
            name = body.rstrip().upper()
            section = _TAG_NAMES.get(name)
            if delimiter and section is not None:
                self._emit(value[literal_start:start], emitted)
                self.section = section
                cursor = start + len(marker) + 2
                literal_start = cursor
                continue
            if not delimiter and len(candidate) < _MAX_MARKER_LENGTH - 1 and (
                section is not None
                or (not body[-1:].isspace() and any(tag.startswith(name) for tag in _TAG_NAMES))
            ):
                self._emit(value[literal_start:start], emitted)
                self._pending = value[start:]
                return tuple(emitted)
            # A comparison or unknown token can precede a real marker before
            # the next '>'. Revisit each '<' instead of consuming the whole run.
            cursor = start + 1
        self._emit(value[literal_start:], emitted)
        return tuple(emitted)

    def finish(self) -> tuple[TaggedText, ...]:
        pending = self._pending
        self._pending = ""
        if not pending:
            return ()
        # At a normal provider terminal boundary, a merely *possible* marker
        # prefix is not protocol syntax: only complete, recognised tags are
        # consumed by ``feed``.  Discarding ``<``, ``<D`` or ``</F`` here
        # silently truncates an otherwise complete answer.  A missing normal
        # terminal is rejected by the provider before it calls ``finish``;
        # this parser must preserve every undecidable literal character.
        emitted: list[TaggedText] = []
        self._emit(pending, emitted)
        return tuple(emitted)

    def text(self, section: AnswerSection) -> str:
        return "".join(self._parts[section])

    def result(self) -> tuple[str, str, tuple[str, ...]]:
        rapid = self.text(AnswerSection.RAPID).strip()
        detail = self.text(AnswerSection.DETAIL).strip()
        follow = self.text(AnswerSection.FOLLOW_UP).strip()
        follow_up = tuple(item.strip() for item in follow.replace("\n", "｜").split("｜") if item.strip())
        return rapid, detail, follow_up

    def _emit(self, text: str, emitted: list[TaggedText]) -> None:
        if not text:
            return
        self._parts[self.section].append(text)
        emitted.append(TaggedText(self.section, text))
