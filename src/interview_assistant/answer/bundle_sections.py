"""Parse the retained numbered reply format without reformatting its Markdown."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_BUNDLE_MEMBERS = 64
MAX_RESPONSE_TEXT_BYTES = 512 * 1024

_ITEM_HEADING = re.compile(
    r"^ {0,3}(?P<heading>(?:[>#][ \t]*|[-*][ \t]+)*)"
    r"(?P<wrapper>\*{1,3}|_{1,3}|`{1,2})?ITEM[ \t]+(?P<ordinal>[0-9]+)"
    r"(?![A-Za-z0-9])(?(wrapper)[:：]?(?P=wrapper))",
    re.IGNORECASE,
)
_INLINE_DIVIDER = re.compile(r"[ \t]*(?:[:：][ \t]*)?")
_ATX_CLOSING_HASHES = re.compile(r"#+[ \t]*")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True, slots=True)
class BundleSections:
    bodies: dict[int, str]
    missing: tuple[int, ...]
    reason_code: str

    @property
    def complete(self) -> bool:
        return not self.reason_code


def parse_bundle_sections(text: str, member_count: int) -> BundleSections:
    """Share heading recognition and body validation from coverage to storage.

    An item starts with a line-level numbered heading, optionally decorated
    with Markdown or followed by inline body text. Keep every byte of its
    body, apart from the line ending that separates it from the next heading.
    """
    if not 1 <= member_count <= MAX_BUNDLE_MEMBERS:
        return BundleSections({}, (), "invalid_bundle_headings")
    expected = tuple(range(1, member_count + 1))
    if len(text.encode("utf-8")) > MAX_RESPONSE_TEXT_BYTES:
        return BundleSections({}, expected, "response_too_large")

    headings: list[tuple[int, int, int]] = []
    ordinal_digits = len(str(member_count))
    fence = ""
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(raw_line)
        line = raw_line.rstrip("\r\n")
        fence_match = _FENCE.match(line)
        if fence:
            if fence_match and fence_match[1].startswith(fence) and not fence_match[2].strip():
                fence = ""
            continue
        fence = _opening_fence(fence_match)
        if fence:
            continue
        match = _ITEM_HEADING.match(line)
        if match is None:
            continue
        digits = match["ordinal"].lstrip("0")
        ordinal = int(digits) if 0 < len(digits) <= ordinal_digits else 0
        tail = line[match.end():]
        divider = _INLINE_DIVIDER.match(tail)
        assert divider is not None  # An empty divider is valid.
        inline = divider.end()
        # The divider already consumed the separator. Closing hashes require
        # whitespace immediately before them, including after an optional colon.
        has_atx_closer = (
            "#" in match["heading"] and inline > 0 and tail[inline - 1] in " \t"
            and _ATX_CLOSING_HASHES.fullmatch(tail, inline) is not None
        )
        if inline == len(tail) or has_atx_closer:
            body_start = offset
        else:
            body_start = start + match.end() + inline
            fence = _opening_fence(_FENCE.match(tail[inline:]))
        headings.append((ordinal, start, body_start))

    bodies: dict[int, str] = {}
    seen: set[int] = set()
    invalid_headings = False
    for index, (ordinal, _, start) in enumerate(headings):
        if ordinal not in expected or ordinal in seen:
            bodies.pop(ordinal, None)
            invalid_headings = True
            continue
        seen.add(ordinal)
        end = len(text)
        if index + 1 < len(headings):
            end = headings[index + 1][1]
            if text.endswith("\r\n", start, end):
                end -= 2
            elif text.endswith(("\r", "\n"), start, end):
                end -= 1
        body = text[start:end]
        if body.strip():
            bodies[ordinal] = body

    missing = tuple(ordinal for ordinal in expected if ordinal not in bodies)
    reason = "invalid_bundle_headings" if invalid_headings else "missing_bundle_items" if missing else ""
    return BundleSections(bodies, missing, reason)


def _opening_fence(match: re.Match[str] | None) -> str:
    if match and (match[1][0] == "~" or "`" not in match[2]):
        return match[1]
    return ""
