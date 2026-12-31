"""Incremental filtering of answer protocol before the first visible delta."""
from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import re
import unicodedata

from ..domain import AnswerSection

_TAG_NAMES = {
    "RAPID": AnswerSection.RAPID,
    "DETAIL": AnswerSection.DETAIL,
    "FOLLOW_UP": AnswerSection.FOLLOW_UP,
}
# Only actual control fields own a hidden body. An underscore occurs in
# ordinary math (0<x_1>y), generics and XML too.
_HIDDEN = frozenset({
    "INTERNAL", "SYSTEM", "PROTOCOL", "META", "HIDDEN", "THOUGHT", "THINK", "REASONING",
    "FIXED_CARD_ID", "ANSWER_BASIS", "INTERVIEW_ANSWER_BUNDLE", "FORCED_TOPIC_MATERIAL",
    "WHITEBOARD_CODE_REFERENCE", "INTERVIEW_CONTEXT", "PREVIOUS_SUMMARY", "OLDER_TURNS",
    "ACCUMULATED_SUMMARY", "COMPLETED_INTERVIEW_QUESTION", "NEXT_HISTORY_FRAGMENT",
    "OLDER_SPOKEN_CONTEXT_SUMMARY", "RECENT_CONFIRMED_SPEAKER_CONTEXT", "SESSION_SUMMARY",
    "LOCAL_CONTEXT_INDEX", "FIXED_ANSWER_CATALOG",
    "已完成历史摘录", "旧历史摘要摘录",
    "已完成历史摘录，非资料事实", "旧历史摘要摘录，非资料事实",
})
# These can appear outside a negotiated fixed-card header, e.g. for
# screenshots or ordinary course questions. They never own a hidden body.
_STANDALONE = frozenset({
    "NONE", "|IM_END|", "|ENDOFTEXT|", "｜END▁OF▁SENTENCE｜", "｜BEGIN▁OF▁SENTENCE｜",
})
_MARKERS = (*_TAG_NAMES, *_HIDDEN, *_STANDALONE)
_MAX_MARKER_LENGTH = 64
_MAX_CONTROL_LENGTH = 130
# Bounded lookahead for ambiguous inline delimiters and adjacent section fences.
_SECTION_LOOKAHEAD = 8192
_TILDE_END = re.compile(r"[\r\n] {0,3}(~{3,})[^\S\r\n]*(?=[\r\n<]|\Z)")
_TICK_END = re.compile(r"[\r\n] {0,3}(`{3,})[^\S\r\n]*(?=[\r\n<]|\Z)")
_TICK_EDGE = re.compile(r"`+|[\r\n]")
_SPECIAL = re.compile(r"<|`+|~+")
# Wire-only routing fields must never be accepted as ordinary answer prose.
# The provider uses this guard after the streaming scanner so a model that
# repeats a user-message field in plain text fails closed before the answer is
# committed.  The field names are intentionally specific to avoid touching
# ordinary mathematical identifiers.
_INTERNAL_METADATA_NAMES = (
    "fixed_candidate_mode", "fixed_candidate_ids", "retrieval_confidence",
    "topic_anchors", "route_mode", "response_policy", "pack_epoch", "project_id",
    "answerServicePrimary", "answerServiceBackup",
)
_INTERNAL_METADATA_STANDALONE = ("CONTINUE_CANDIDATE", "CLEARED")
_INTERNAL_METADATA_ECHO = re.compile(
    r"(?ix)(?<![A-Za-z0-9_])(?:"
    + "|".join(re.escape(name) for name in _INTERNAL_METADATA_NAMES)
    # JSON, Markdown and model prose may quote a wire-only field name.  The
    # quote belongs to the protocol spelling, so it must be rejected together
    # with the separator instead of being allowed through as visible prose.
    + r")(?![A-Za-z0-9_])\s*[\"'`]?\s*[：:=]"
    r"|(?<![A-Za-z0-9_])(?:CONTINUE_CANDIDATE|CLEARED)(?![A-Za-z0-9_])"
)


def _placeholder(name: str) -> bool:
    return len(name) >= 2 and not name.strip("*")


def _control_end(candidate: str) -> int:
    """Find a bounded closing bracket, ignoring > inside a quoted attribute."""
    quote = ""
    for index, char in enumerate(candidate):
        if quote:
            if char == quote:
                quote = ""
        elif char == ">":
            return index
        elif char == "<":
            return -2
        elif char in ("'", '"'):
            quote = char
    return -1


def _control_name(candidate: str) -> str:
    # Known protocol fields can echo the attributes in our own prompts.
    # Never treat a generic XML element or comparison as a control merely
    # because it contains an underscore or a space.
    body = candidate.strip().removeprefix("/").strip().removesuffix("/").rstrip()
    # The history digest openers carry a provenance suffix that is
    # intentionally absent from their matching closing tags.
    if body in ("已完成历史摘录，非资料事实", "旧历史摘要摘录，非资料事实"):
        return body.partition("，")[0]
    parts = body.upper().split(None, 1)
    if len(parts) == 2 and parts[0] not in _HIDDEN:
        return body.upper()
    return parts[0] if parts else ""


def _possible_marker(candidate: str, *, final: bool) -> bool:
    name = _control_name(candidate)
    if not name or not name.strip("*"):
        return not final or _placeholder(name)
    # Preserve ambiguous short literals such as '<D' at end of input.
    # Stop/length can arrive halfway through a real control word.
    if final and len(name) < 4 and name not in _MARKERS:
        return False
    return any(token.startswith(name) for token in _MARKERS)


def _closed_section_fence(text: str, width: int, *, final: bool, tick_body: bool = False) -> bool:
    # A control in the info string is never an example in the code body.
    if not tick_body and "<" in re.split(r"[\r\n]", text, maxsplit=1)[0]:
        return False
    for match in (_TICK_END if tick_body else _TILDE_END).finditer(text):
        if len(match[1]) < width or (match.end() == len(text) and not final):
            continue
        if text[match.end():match.end() + 1] != "<":
            return True
        tail = text[match.end() + 1:match.end() + _MAX_CONTROL_LENGTH]
        end = _control_end(tail)
        if end >= 0:
            name = _control_name(tail[:end])
            if name in _MARKERS or _placeholder(name):
                return True
    return False


def _closed_inline_ticks(text: str, width: int, *, final: bool) -> bool:
    for match in _TICK_EDGE.finditer(text):
        if match[0][0] != "`":
            break
        if len(match[0]) == width and (match.end() < len(text) or final):
            return True
    return False


class _ProtocolScanner:
    """Bounded, single-pass tokenizer shared by streaming and final responses."""

    def __init__(self, *, preserve_sections: bool = False, leading_only: bool = False):
        self.preserve_sections = preserve_sections
        self.leading_only = leading_only
        self.pending = ""
        self.hidden = ""
        self.depth = 0
        self._long_name = ""
        self._long_closing = False
        self._long_quote = ""
        self._long_slash = False
        self.code = ""
        self._block_code = False
        self._fence_tail = False
        self._indent = 0
        self._slashes = 0
        self._section_indent = 4
        self._ambiguous: StringIO | None = None
        self._lookahead_at = 0
        self._rejected_width = 0
        self._guard_ticks = False
        self._literal_ticks: bool | None = None
        self._rejected_tick_width = 0

    def _observe(self, text: str) -> None:
        """Track at most a Markdown line indent and the escape parity across chunks."""
        if not text:
            return
        if self._section_indent <= 3:
            self._section_indent = min(4, self._section_indent + len(text)) if not text.strip(" ") else 4
        # A block closer must occupy its own line. Keep only a flag while
        # scanning optional whitespace that may span arbitrarily many chunks.
        if self._fence_tail and (edge := re.search(r"[\r\n]|\S", text)):
            self._fence_tail = False
            if edge[0] in "\r\n":
                self.code = ""
        last_break = max(text.rfind("\n"), text.rfind("\r"))
        if last_break >= 0:
            if len(self.code) < 3:
                self.code = ""  # Inline spans end with this line.
            self._block_code = bool(self.code)
            self._indent = 0
            text = text[last_break + 1:]
            self._slashes = 0
        if self._indent <= 3:
            self._indent = min(4, self._indent + len(text)) if not text.strip(" ") else 4
        count = len(text) - len(text.rstrip("\\"))
        self._slashes = (count + (self._slashes if count == len(text) else 0)) % 2

    def _hidden_field(self, name: str, closing: bool, self_closing: bool) -> None:
        if self_closing:
            return
        if self.hidden:
            if name == self.hidden:
                self.depth += -1 if closing else 1
                if not self.depth:
                    self.hidden = ""
        elif not closing:
            self.hidden, self.depth = name, 1

    def _skip_long_header(self, value: str, cursor: int) -> int:
        """Consume known private attributes without buffering arbitrarily long input."""
        if _placeholder(self._long_name):
            # Discard a long star delimiter only. Never give it a hidden body
            # or swallow later prose when its closing bracket is absent.
            while cursor < len(value) and (value[cursor] in "*/" or value[cursor].isspace()):
                cursor += 1
            if cursor < len(value):
                self._long_name = ""
                cursor += int(value[cursor] == ">")
            return cursor
        while cursor < len(value):
            char = value[cursor]
            if self._long_quote:
                if char == self._long_quote:
                    self._long_quote = ""
            elif char in ("'", '"'):
                self._long_quote = char
                self._long_slash = False
            elif char in "<>":
                # An unquoted '<' starts a new token. Keep the incomplete
                # private body hidden and let the next scan see this '<'.
                self._hidden_field(self._long_name, self._long_closing, self._long_slash)
                self._long_name = ""
                return cursor + int(char == ">")
            elif not char.isspace():
                self._long_slash = char == "/"
            cursor += 1
        return cursor

    def scan(self, fragment: str, *, final: bool = False):
        if self._ambiguous is not None:
            # Geometric checks keep one-character fragments linear in total.
            if not final and self._ambiguous.tell() + len(fragment) < self._lookahead_at:
                self._ambiguous.write(fragment)
                return
            fragment, self._ambiguous = self._ambiguous.getvalue() + fragment, None
        value, self.pending = self.pending + fragment, ""
        cursor = literal = observed = 0
        while self._long_name or (match := _SPECIAL.search(value, cursor)):
            if self._long_name:
                cursor = literal = observed = self._skip_long_header(value, cursor)
                if self._long_name:
                    return
                continue
            start, cursor = match.span()
            if self.leading_only and not self.hidden and value[literal:start].strip():
                break
            # Markdown indentation belongs to the emitted text, not hidden protocol.
            if not self.hidden:
                self._observe(value[observed:start])
            observed = start
            token = match.group()
            if token != "<":
                self._fence_tail = False
                if self.hidden:
                    continue
                if cursor == len(value) and not final and len(token) < _MAX_CONTROL_LENGTH:
                    # Delimiters can be fragmented too (including a closing fence).
                    self.pending = token
                    value = value[:start]
                    break
                if (token[0] == "`" and len(token) >= 3 and not self.code
                        and self._rejected_tick_width and self._indent <= 3):
                    # A late closer of a rejected run must not start a new block.
                    if len(token) >= self._rejected_tick_width:
                        self._rejected_tick_width = 0
                    continue
                if token[0] == "~" and self._rejected_width and not self.code:
                    # A late or too-short closer of the rejected block cannot
                    # begin a new block and turn a protocol suffix into code.
                    if self._indent <= 3 and len(token) >= self._rejected_width:
                        self._rejected_width = 0
                    continue
                if token[0] == "~" and self._indent > 3:
                    if self._section_indent > 3 or self.code or len(token) < 3:
                        continue
                    # An adjacent section can open its own closed code block.
                    # A bare "~~~" must not expose the following control field.
                    suffix = value[start:start + _SECTION_LOOKAHEAD]
                    if not _closed_section_fence(suffix, len(token), final=final and len(value) == start + len(suffix)):
                        if not final and len(suffix) < _SECTION_LOOKAHEAD:
                            self._ambiguous = StringIO()
                            self._ambiguous.write(suffix)
                            self._lookahead_at = min(_SECTION_LOOKAHEAD, 2 * len(suffix))
                            if literal < start:
                                yield value[literal:start]
                            return
                        self._rejected_width = len(token)
                        continue
                    self._slashes = 0
                if not self.code and self._slashes:
                    token = token[1:]
                    if not token:
                        continue
                if self.code:
                    if not self._block_code and token == self.code:
                        self.code = ""
                    elif self._block_code and self._indent <= 3 and token.startswith(self.code):
                        self._observe(token)
                        observed = cursor
                        self._fence_tail = True
                elif token[0] == "`" or len(token) >= 3:
                    self.code = token
                    self._literal_ticks = None
                    self._guard_ticks = token[0] == "`" and (len(token) < 3 or self._indent > 3)
                    self._block_code = False
                continue
            if self.code and not self._fence_tail:
                if self._block_code and not self._guard_ticks:
                    continue
                # Only closed inline spans and closed mid-line fences
                # authorize literal protocol examples. At a real line-start
                # fence, a control in the info string is outside the body.
                if self.code[0] == "`" and self._literal_ticks is None:
                    suffix = value[start:start + _SECTION_LOOKAHEAD]
                    at_end = final and start + len(suffix) == len(value)
                    closed = (
                        _closed_section_fence(suffix, len(self.code), final=at_end, tick_body=True)
                        if self._block_code else _closed_inline_ticks(suffix, len(self.code), final=at_end)
                    )
                    if (not closed and not final and len(suffix) < _SECTION_LOOKAHEAD
                            and (self._block_code or ("\r" not in suffix and "\n" not in suffix))):
                        self._ambiguous = StringIO()
                        self._ambiguous.write(suffix)
                        self._lookahead_at = min(_SECTION_LOOKAHEAD, 2 * len(suffix))
                        if literal < start:
                            yield value[literal:start]
                        return
                    self._literal_ticks = closed
                if self._literal_ticks:
                    continue
                if self._guard_ticks:
                    if len(self.code) >= 3:
                        self._rejected_tick_width = len(self.code)
                    self.code = ""
                    self._block_code = False
            candidate = value[start + 1:start + _MAX_CONTROL_LENGTH]
            end = _control_end(candidate)
            if end < 0:
                if (end == -1 and len(candidate) == _MAX_CONTROL_LENGTH - 1
                        and ((name := _control_name(candidate)) in _HIDDEN or _placeholder(name))):
                    if not self.hidden and literal < start:
                        yield value[literal:start]
                    self.code = ""
                    self._fence_tail = False
                    self._long_name = name
                    self._long_closing = candidate.lstrip().startswith("/")
                    self._long_quote = ""
                    self._long_slash = False
                    continue
                if end == -1 and len(candidate) < _MAX_CONTROL_LENGTH - 1 and _possible_marker(candidate, final=final):
                    if not final:
                        self.pending = value[start:]
                    value = value[:start]
                    break
                continue
            marker = candidate[:end]
            body = marker.strip()
            closing = body.startswith("/")
            name = _control_name(marker)
            # Responses may place a protocol suffix directly after the
            # closing fence. An ordinary HTML tag is still literal code.
            if self._fence_tail and (name in _MARKERS or _placeholder(name)):
                self.code = ""
                self._fence_tail = False
            self_closing = body.endswith("/")
            section = _TAG_NAMES.get(name) if len(marker) + 2 <= _MAX_MARKER_LENGTH else None
            if section is not None and not (self.hidden or closing or self_closing):
                self._section_indent = 0
                self._rejected_width = 0
                self._rejected_tick_width = 0
            if (name not in _HIDDEN and name not in _STANDALONE and not _placeholder(name)
                    and (section is None or self.preserve_sections)):
                if self.leading_only and not self.hidden:
                    break
                if section is not None and not self.hidden:
                    # Keep the delimiter bytes out of the new section's indent.
                    cursor = observed = start + len(marker) + 2
                    self._indent = 4
                continue
            if not self.hidden and literal < start:
                yield value[literal:start]
            literal = cursor = observed = start + len(marker) + 2
            if name in _HIDDEN:
                self._hidden_field(name, closing, self_closing)
            elif not self.hidden and section is not None and not self_closing:
                yield section
            # Star placeholders are just delimiters. Keep the prose inside.
        if not self.hidden:
            self._observe(value[observed:])
        if not self.hidden and literal < len(value):
            yield value[literal:]


def strip_protocol(text: str, *, leading_only: bool = False) -> str:
    scanner = _ProtocolScanner(preserve_sections=True, leading_only=leading_only)
    return "".join(scanner.scan(text, final=True))


def contains_internal_metadata_echo(text: str) -> bool:
    """Return whether plain answer text repeats a wire-only routing field."""
    return bool(_INTERNAL_METADATA_ECHO.search(text or ""))


def internal_metadata_prefix_start(text: str) -> int | None:
    """Return the start of a trailing wire-field prefix, if one is pending.

    Streaming providers can split a field name and its separator across many
    deltas.  Keeping only this bounded suffix private prevents a partial field
    from being shown before the terminal guard rejects the response.
    """
    value = text or ""
    lowered = value.casefold()
    prefix_names = (*_INTERNAL_METADATA_NAMES, *_INTERNAL_METADATA_STANDALONE)
    max_length = max(map(len, prefix_names))
    start_floor = max(0, len(value) - max_length - 2)
    for start in range(start_floor, len(value)):
        if start and (value[start - 1].isalnum() or value[start - 1] == "_"):
            continue
        suffix = lowered[start:]
        # A streamed JSON key can begin with its opening quote.  Keep the
        # quote in the private tail so it cannot be displayed before the
        # separator arrives, while comparing the field name without it.
        name_suffix = suffix.lstrip("\"'`")
        for name in prefix_names:
            candidate = name.casefold()
            # Do not hold ordinary prose such as the word ``answer`` merely
            # because it is a prefix of ``answerServicePrimary``.  Underscore
            # fields become unambiguous at their first separator, while the
            # camel-case field needs a longer prefix.  A quoted JSON key is a
            # strong signal and can safely use a shorter prefix.
            quoted = suffix[:1] in {'"', "'", '`'}
            # Standalone wire markers have no separator to distinguish a
            # prefix, so retain even their first character across a streamed
            # frame.  This prevents ``CONT`` + ``INUE_CANDIDATE`` (or
            # ``C`` + ``LEARED``) from briefly reaching the UI.  Ordinary
            # routing keys keep the longer thresholds below to avoid holding
            # common prose words unnecessarily.
            minimum = 1 if name in _INTERNAL_METADATA_STANDALONE else (
                3 if quoted else (6 if "_" in candidate else 8)
            )
            if len(name_suffix) >= minimum and candidate.startswith(name_suffix):
                return start
            if name_suffix.startswith(candidate):
                remainder = name_suffix[len(candidate):]
                if not remainder or not remainder.strip(" \t\"'`"):
                    return start
    return None


@dataclass(frozen=True, slots=True)
class TaggedText:
    section: AnswerSection
    text: str


class TaggedAnswerStreamParser:
    """Route sectioned replies, or keep one literal body with its whitespace."""

    def __init__(self, *, initial_section: AnswerSection = AnswerSection.RAPID,
                 literal_body: bool = False) -> None:
        if not isinstance(initial_section, AnswerSection):
            raise ValueError("invalid_initial_answer_section")
        self._initial_section = initial_section
        self._literal_body = literal_body
        self.reset()

    def reset(self) -> None:
        self.section = self._initial_section
        self.saw_section = False
        self._scanner = _ProtocolScanner()
        self._parts: dict[AnswerSection, list[str]] = {section: [] for section in _TAG_NAMES.values()}

    def feed(self, fragment: str) -> tuple[TaggedText, ...]:
        if not fragment:
            return ()
        return self._consume(fragment, final=False)

    def finish(self) -> tuple[TaggedText, ...]:
        return self._consume("", final=True)

    def _consume(self, fragment: str, *, final: bool) -> tuple[TaggedText, ...]:
        emitted = []
        for token in self._scanner.scan(fragment, final=final):
            if isinstance(token, AnswerSection):
                self.saw_section = True
                if not self._literal_body:
                    self.section = token
            else:
                self._parts[self.section].append(token)
                emitted.append(TaggedText(self.section, token))
        return tuple(emitted)

    def text(self, section: AnswerSection) -> str:
        return "".join(self._parts[section])

    def result(self) -> tuple[str, str, tuple[str, ...]]:
        if self._literal_body:
            return "", self.text(self._initial_section), ()
        rapid = self.text(AnswerSection.RAPID).strip()
        detail = self.text(AnswerSection.DETAIL).strip()
        follow = self.text(AnswerSection.FOLLOW_UP).strip()
        follow_up = tuple(item.strip() for item in re.split(r"[｜|,，\n]", follow) if item.strip())
        return rapid, detail, follow_up


def has_readable_text(text: str) -> bool:
    """Count a visible base without rewriting emoji, code, math or spacing."""
    return any(
        not char.isspace() and char not in "\u115f\u1160\u2800\u3164\uffa0"
        and unicodedata.category(char) not in {"Cc", "Cf", "Cs", "Mn", "Me"}
        for char in text
    )
