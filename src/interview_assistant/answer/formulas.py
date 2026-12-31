"""Bounded TeX tokenization, shared by live text and the Markdown renderer."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

MAX_FORMULAS = 128
MAX_TEX_LENGTH = 4096

# The scanner and the block renderer must agree on which text is literal code.
FENCE = re.compile(r"^ {0,3}(`{3,}+|~{3,}+)([^`]*)$")
_BACKTICKS = re.compile(r"`+")
_CODE_MARKER = re.compile(r"\\[\\`]|`+")
_LINE = re.compile(r"[^\n\r]*(?:\r\n?|\n|\Z)")
_MATH_MARKER = re.compile(
    r"\\[\\$()[\]]|\$|\\(?:begin|end)\{"
    r"(?:(?:equation|align|alignat|gather|multline|eqnarray|[pbBvV]?matrix|[dr]?cases)\*?"
    r"|array|smallmatrix|split|aligned|alignedat|gathered)\}"
)
_PAIRS = {r"\(": r"\)", r"\[": r"\]", "$": "$", "$$": "$$"}
_HAN = re.compile(r"[\u3400-\u9fff]")
_PRICE_PROSE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:[，、；。\u3400-\u9fff]|[,;:]\s+[A-Za-z]{2,}\b)")
_TEX_START = re.compile(
    r"\\[A-Za-z]+|[A-Za-z]['′]{0,2}\s*(?:\(|\^|_\{|_\d|\\[A-Za-z])|\|[A-Za-z]\|"
)
# Keep the accepted syntax in sync with the Markdown layout pass.  A note must
# contain actual text and a closing parenthesis, otherwise a truncated stream
# could satisfy the guard with only ``（读作：``.
_READING_NOTE = re.compile(r"[（(]\s*读作\s*[：:]\s*[^）)\r\n]{1,400}[）)]", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Formula:
    """Keep the exact marked source separate from the input to the typesetter."""

    tex: str
    source: str
    display: bool


def code_spans(text: str) -> dict[int, tuple[int, int, int]]:
    """Map a backtick opener to its body and end using the next run of equal width."""
    next_run: dict[int, tuple[int, int]] = {}
    spans: dict[int, tuple[int, int, int]] = {}
    for run in reversed(list(_BACKTICKS.finditer(text))):
        width = run.end() - run.start()
        if width in next_run:
            close, after = next_run[width]
            spans[run.start()] = (run.end(), close, after)
        next_run[width] = run.span()
    return spans


def fence_closer(marker: str) -> re.Pattern[str]:
    return re.compile(r"^ {0,3}" + marker[0] + "{" + str(len(marker)) + r",}\s*$")


def _prose(text: str) -> Iterator[tuple[int, int]]:
    """Yield uninterrupted ranges outside code, preserving original CR/LF offsets."""
    start = 0
    if "`" in text or "~~~" in text:
        closing = None
        for row in _LINE.finditer(text):
            line = row[0].rstrip("\r\n")
            if closing is not None:
                if closing.fullmatch(line):
                    closing = None
                    start = row.end()
                continue
            if fence := FENCE.fullmatch(line):
                yield start, row.start()
                closing = fence_closer(fence[1])
            elif "`" in line:
                spans = code_spans(line)
                for marker in _CODE_MARKER.finditer(line):
                    pos = row.start() + marker.start()
                    if pos >= start and (span := spans.get(marker.start())):
                        yield start, pos
                        start = row.start() + span[2]
        if closing is not None:
            return
    yield start, len(text)


def _dollar_close(text: str, start: int, end: int) -> bool:
    """A price followed by another price or a reference is not a formula."""
    following = text[end + 1:end + 2]
    if text[end - 1].isspace() or following.isdigit():
        return False
    body = text[start:end]
    if "\n" in body or "\r" in body:
        return False
    if _PRICE_PROSE.match(body) or _HAN.match(body) or body.endswith(("**", "~~")):
        return False
    if _HAN.search(body) and not re.search(r"[\\=<>^_+*/]", body):
        return False
    # Adjacent shell variables such as $HOME:$PATH and $old..$new.
    if (following.isidentifier() or following == "{") and re.fullmatch(
        r"\{?[A-Za-z_]\w*\}?(?:[./\\][\w.\\/-]*)?[:=,;./\\+*-]", body
    ):
        return False
    return True


def split_math(text: str, *, streaming: bool = False) -> list[str | Formula]:
    """Recognize delimited math in one pass without splitting an equation into lines.

    Only suppress a clearly unfinished tail while streaming. A final, cancelled
    or truncated answer retains every unpaired marker as ordinary text.
    """
    if not text:
        return []
    if "$" not in text and r"\(" not in text and r"\[" not in text and r"\begin{" not in text:
        return [text]
    parts: list[str | Formula] = []
    cursor = count = 0
    for first, last in _prose(text):
        opener = closing = ""
        opening = start = consumed = first
        depth = 0
        for marker in _MATH_MARKER.finditer(text, first, last):
            pos, end = marker.span()
            if pos < consumed:
                continue
            token = marker[0]
            if pos - start > MAX_TEX_LENGTH or (closing == token == "$" and not _dollar_close(text, start, pos)):
                closing = ""
            # In $a$$b$ the middle two dollars close one span and open another.
            if token == "$" and closing != "$" and end < last and text[end] == "$":
                token = "$$"
                consumed = end = end + 1
            if closing and token == closing:
                if depth:
                    depth -= 1
                    continue
                source = text[opening:end]
                tex = source if token.startswith(r"\end") else text[start:pos].strip()
                if tex and len(tex) <= MAX_TEX_LENGTH:
                    if cursor < opening:
                        parts.append(text[cursor:opening])
                    parts.append(Formula(tex, source, token not in ("$", r"\)")))
                    cursor = end
                    count += 1
                    if count == MAX_FORMULAS:
                        if cursor < len(text):
                            parts.append(text[cursor:])
                        return parts
                closing = ""
                continue
            if closing:
                if token == opener and token.startswith(r"\begin"):
                    depth += 1
                # Re-sync at an unambiguous new opener after an unmatched one.
                if closing.startswith(r"\end") or token not in (r"\(", r"\["):
                    continue
            if token in _PAIRS:
                # Reject known price prose at the opener so a later TeX environment
                # cannot become part of an indefinitely pending single-dollar span.
                if token == "$" and (end == last or text[end].isspace() or _PRICE_PROSE.match(text, end, last)):
                    continue
                closing = _PAIRS[token]
            elif token.startswith(r"\begin"):
                closing = token.replace("begin", "end", 1)
            else:
                continue
            opener, opening, start, depth = token, pos, end, 0
        if streaming and last == len(text) and closing and last - start <= MAX_TEX_LENGTH:
            # A lone dollar can introduce a price or shell variable. Wait for
            # recognizable TeX syntax before hiding an unfinished inline span.
            tail = text[start:last]
            if closing != "$" or (
                _TEX_START.match(tail) and "\n" not in tail and "\r" not in tail and not _HAN.search(tail)
            ):
                parts.append(text[cursor:opening] + "…")
                return parts
    if cursor < len(text):
        parts.append(text[cursor:])
    return parts


def missing_reading_annotations(text: str, *, proximity: int = 160) -> tuple[str, ...]:
    """Return complete formulas without a nearby ``读作`` annotation.

    Course answers require one full spoken rendering beside each formula.  The
    check is intentionally local and syntax-aware.  It does not try to judge
    whether the Chinese reading is mathematically correct, and it leaves code
    spans and ordinary dollar prose alone through ``split_math``.
    """
    if not text:
        return ()
    parts = split_math(text)
    formulas = [part for part in parts if isinstance(part, Formula)]
    if not formulas:
        return ()
    # Build source positions from the same parser used by the renderer.  The
    # prose ranges exclude inline and fenced code, so a code example containing
    # ``（读作：…）`` cannot satisfy a real course formula.
    occurrences: list[tuple[int, int, Formula]] = []
    cursor = 0
    for part in parts:
        if not isinstance(part, Formula):
            cursor += len(part)
            continue
        start = text.find(part.source, cursor)
        if start < 0:
            return (part.source,)
        end = start + len(part.source)
        occurrences.append((start, end, part))
        cursor = end

    prose_ranges = tuple(_prose(text))
    note_spans: list[tuple[int, int]] = []
    for range_start, range_end in prose_ranges:
        segment = text[range_start:range_end]
        note_spans.extend((range_start + match.start(), range_start + match.end())
                          for match in _READING_NOTE.finditer(segment))

    def note_distance(start: int, end: int, note_start: int, note_end: int) -> int | None:
        if note_end <= start:
            distance = start - note_end
        elif note_start >= end:
            distance = note_start - end
        else:
            return None
        return distance if distance <= proximity else None

    # Assign each note to the nearest formula only once.  A single sentence at
    # the end of two formulas must not make both formulas appear annotated.
    note_owners: set[int] = set()
    for note_start, note_end in note_spans:
        candidates = []
        for index, (formula_start, formula_end, _formula) in enumerate(occurrences):
            distance = note_distance(formula_start, formula_end, note_start, note_end)
            if distance is not None:
                candidates.append((distance, index))
        if candidates:
            note_owners.add(min(candidates)[1])

    missing: list[str] = []
    # Deduplicate by the parsed TeX body rather than the source delimiter.
    # Thus ``$x=1$`` and ``\\(x=1\\)`` share one pronunciation note, while
    # different internal whitespace or TeX environments remain distinct.
    # A note may occur beside any occurrence of a repeated complete formula.
    # Compute the covered TeX bodies before walking in source order so a later
    # equivalent occurrence can satisfy an earlier one without forcing the
    # model to repeat the same pronunciation.
    annotated_tex = {
        occurrences[index][2].tex
        for index in note_owners
    }
    for index, (_start, _end, part) in enumerate(occurrences):
        # The course prompt permits repeating the same complete formula in one
        # answer without repeating its pronunciation.  Once the first
        # occurrence is annotated, later identical occurrences are covered by
        # that rule.  A note near one formula must not silently cover a
        # different formula.
        if part.tex in annotated_tex:
            continue
        if part.tex not in annotated_tex:
            missing.append(part.source)

    # split_math intentionally caps work at MAX_FORMULAS.  If the unparsed
    # remainder still contains a math opener, fail closed instead of claiming
    # that the tail was validated.
    if len(occurrences) >= MAX_FORMULAS:
        tail_start = occurrences[-1][1]
        if _MATH_MARKER.search(text, tail_start):
            missing.append("<formula-limit>")
    return tuple(missing)
