"""Small, shared answer renderer; input is text, never trusted HTML.

Paragraphs, headings, quotes, tables, nested lists, task markers, emphasis and code are
interpreted. Unfinished markers stay visible, and an open code fence displays its body
while streaming.
The caller retains the original answer and owns all business state.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from html import escape

from .formulas import _READING_NOTE as _READING_PARENTHESES
from .formulas import FENCE as _FENCE
from .formulas import Formula, fence_closer, split_math
from .formulas import code_spans as _code_spans

_SLOT = re.compile(r"[\ue000-\uf8ff]")
# Keep terminal punctuation on the equation's line, even outside emphasis.
_MATH_SLOT = re.compile(r"([\ue000-\uf8ff])((?:</(?:strong|em|del)>)*[。！？；、，：,.!?;:…）】》’”」』]+)?")
# A word-joiner brackets a presentation-only line break.  Qt keeps the
# character in its plain-text representation, allowing EquationLayout to
# remove the synthetic break when the answer is copied while the browser still
# lays the pronunciation annotation out on a separate visual row.
_VISUAL_BREAK = "\u2060"
_HTML_CODE_BLOCK = re.compile(r"<pre\b[^>]*>.*?</pre\s*>|<code\b[^>]*>.*?</code\s*>", re.DOTALL | re.IGNORECASE)
_HTML_BLOCK_OPEN = re.compile(r"<(?:p|li|td|th|h[1-6]|blockquote)\b[^>]*>\s*$", re.IGNORECASE)
_HTML_BLOCK_CLOSE = re.compile(r"^\s*</(?:p|li|td|th|h[1-6]|blockquote)\s*>", re.IGNORECASE)
_HTML_BREAK_END = re.compile(r"(?:<br\s*/?>)\s*$", re.IGNORECASE)
_LIST = re.compile(r"^(?P<indent>[ \t]*)(?:[-+*]|(?P<number>[0-9]{1,9})[.)])[ \t]+(?P<body>\S.*)$")
_TASK = re.compile(r"^\[([ xX])\][ \t]+(\S.*)$")
_MAX_LIST_DEPTH = 6
# Bound the layout grid as well as the serialized text. A short row can
# otherwise force both Qt and the phone to allocate a whole header width.
_MAX_TABLE_COLUMNS = 64
_MAX_TABLE_CELLS = 4096
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*)$")
_HEADING_CLOSER = re.compile(r"(?<![ \t])[ \t]+#+[ \t]*$")
_TABLE_TOKEN = re.compile(r"\\[\\|`]|`+|\|")
_DIVIDER = re.compile(r":?-{3,}:?")
_QUOTE = re.compile(r"^ {0,3}>[ \t]?(.*)$")
_RULE = re.compile(r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_INLINE_MARKER = re.compile(r"[\\`*_~]")
_BOLD_BOUNDARY = re.compile(r"\*\*|`")
_EMPHASIS = {
    "*": re.compile(r"(?<!\*)\*(?!\*)(?=\S)([^*]+?)(?<=\S)\*(?!\*)"),
    "_": re.compile(r"(?<!\w)_(?=\S)([^_]+?)(?<=\S)_(?!\w)"),
}


def _strike_closers(text: str) -> dict[int, int]:
    """Find the next eligible same-line closer, without rescanning each suffix."""
    pairs = {}
    closer = None
    line_end = len(text)
    for index in range(len(text) - 1, -1, -1):
        if text[index] == "\n":
            closer = None
            line_end = index
            continue
        # Leave two opening markers and at least one body character.
        if index + 5 <= line_end and text.startswith("~~", index + 3) and not text[index + 2].isspace():
            closer = index + 3
        if closer is not None and text.startswith("~~", index) and not text[index + 2].isspace():
            pairs[index] = closer
    return pairs


def _inline(text: str, *, allow_bold: bool = True) -> str:
    parts: list[str] = []
    code_spans = _code_spans(text) if "`" in text else {}
    strike_closers = _strike_closers(text) if "~~" in text else {}
    index = 0
    while marker := _INLINE_MARKER.search(text, index):
        start = marker.start()
        if start > index:
            parts.append(escape(text[index:start]))
        index = start
        char = marker[0]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in r"\`*_~":
            parts.append(text[index + 1])
            index += 2
            continue
        if span := code_spans.get(index):
            start, end, index = span
            parts.append('<code style="white-space:pre-wrap">' + escape(text[start:end]) + "</code>")
            continue
        if char == "*" and allow_bold and text.startswith("**", index):
            end = index + 2
            while boundary := _BOLD_BOUNDARY.search(text, end):
                end = boundary.start()
                if boundary[0] == "**":
                    break
                span = code_spans.get(end)
                end = span[2] if span else boundary.end()
            if boundary is not None and index + 2 < end:
                parts.append("<strong>" + _inline(text[index + 2:end], allow_bold=False) + "</strong>")
                index = end + 2
                continue
        if index in strike_closers:
            end = strike_closers[index]
            parts.append("<del>" + escape(text[index + 2:end]) + "</del>")
            index = end + 2
            continue
        pattern = _EMPHASIS.get(char)
        if pattern and (match := pattern.match(text, index)):
            parts.append("<em>" + escape(match[1]) + "</em>")
            index = match.end()
        else:
            parts.append(char)
            index += 1
    parts.append(escape(text[index:]))
    return "".join(parts)


def _table_cells(line: str) -> list[str]:
    if "|" not in line or line.startswith(("    ", "\t")):
        return []
    cells, parts = [], []
    code_spans = _code_spans(line) if "`" in line else {}
    start = 0
    for token in _TABLE_TOKEN.finditer(line):
        if token.start() < start:
            continue
        parts.append(line[start:token.start()])
        value = token[0]
        if span := code_spans.get(token.start()):
            start = span[2]
            parts.append(line[token.start():start])
            continue
        if value == "|":
            cells.append("".join(parts).strip())
            parts.clear()
        else:
            parts.append("|" if value == r"\|" else value)
        start = token.end()
    if not cells:
        return []
    cells.append(("".join(parts) + line[start:]).strip())
    if not cells[0]:
        cells.pop(0)
    if cells and not cells[-1]:
        cells.pop()
    return cells


def _table(lines: list[str], index: int) -> tuple[str, int] | None:
    if index + 1 == len(lines):
        return None
    divider = _table_cells(lines[index + 1])
    if (not divider or len(divider) > _MAX_TABLE_COLUMNS
            or not all(_DIVIDER.fullmatch(cell) for cell in divider)):
        return None
    header = _table_cells(lines[index])
    if len(header) != len(divider):
        return None
    alignment = ["center" if cell.startswith(":") and cell.endswith(":")
                 else "right" if cell.endswith(":") else "left" for cell in divider]

    def row(tag: str, cells: list[str]) -> str:
        missing = len(header) - len(cells)
        padding = f'<td colspan="{missing}"></td>' if missing else ""
        return "<tr>" + "".join(f'<{tag} align="{align}">{_inline(value)}</{tag}>'
                                for align, value in zip(alignment, cells)) + padding + "</tr>"

    start = index
    index += 2
    body = []
    overflow = False
    while index < len(lines):
        line = lines[index]
        cells = _table_cells(line)
        if (not cells or len(cells) > len(header) or _FENCE.fullmatch(line)
                or _HEADING.fullmatch(line) or _LIST.fullmatch(line) or _QUOTE.fullmatch(line)):
            break
        if (index - start) * len(header) > _MAX_TABLE_CELLS:
            overflow = True
        else:
            body.append(row("td", cells))
        index += 1
    if overflow:
        # Consume the entire run once. Retrying the table at each next line
        # can repeatedly render thousands of rows when dividers are repeated.
        text = "<br>".join(_inline(value) for value in lines[start:index])
        return '<p style="margin:0">' + text + "</p>", index
    return ('<table border="1" cellspacing="0" cellpadding="4" width="100%">'
            + "<thead>" + row("th", header) + "</thead><tbody>" + "".join(body) + "</tbody></table>", index)


def _list_item(line: str) -> re.Match[str] | None:
    if (item := _LIST.fullmatch(line)) and not _RULE.fullmatch(line.lstrip(" \t")):
        return item
    return None


def _list_indent(item: re.Match[str]) -> int:
    return len(item["indent"].expandtabs(4))


def _open_list(tag: str, number: int | None) -> str:
    start = f' start="{number}"' if number is not None else ""
    return f'<{tag}{start} style="margin-top:0;margin-bottom:0">'


def _render_list(lines: list[str], index: int, first: re.Match[str], depth: int = 1) -> tuple[str, int]:
    indent = _list_indent(first)
    ordered = first["number"] is not None
    tag = "ol" if ordered else "ul"
    expected_number = int(first["number"]) if ordered else None
    output = [_open_list(tag, expected_number)]
    multiple_runs = False
    item: re.Match[str] | None = first

    while item and _list_indent(item) == indent and (item["number"] is not None) == ordered:
        value = ""
        if ordered:
            number = int(item["number"])
            if number != expected_number:
                # Qt honors <ol start> but ignores <li value>.
                output.extend(("</ol>", _open_list(tag, number)))
                multiple_runs = True
            expected_number = number + 1
            value = f' value="{number}"'
        body = item["body"]
        task = _TASK.fullmatch(body)
        if task:
            body = ("☐ " if task[1] == " " else "☑ ") + task[2]
        output.extend((f"<li{value}>", _inline(body)))
        index += 1

        while index < len(lines) and (child := _list_item(lines[index])) and _list_indent(child) > indent:
            if depth == _MAX_LIST_DEPTH:
                output.extend(("<br>", _inline(lines[index])))
                index += 1
            else:
                nested, index = _render_list(lines, index, child, depth + 1)
                output.append(nested)
        output.append("</li>")
        item = _list_item(lines[index]) if index < len(lines) else None

    output.append(f"</{tag}>")
    block = "".join(output)
    # Phone navigation counts direct HTML children, so keep all runs in one block.
    return (f"<div>{block}</div>" if multiple_runs else block), index


def _protect_math(text: str, streaming: bool) -> tuple[str, dict[str, Formula]]:
    """Shield pipes, underscores and newlines before lists and tables are parsed."""
    parts = split_math(text, streaming=streaming)
    if len(parts) == 1 and isinstance(parts[0], str):
        return parts[0], {}
    # A single unused character cannot be forged by joining adjacent text fragments.
    reserved = {m[0] for m in _SLOT.finditer(text)}
    free = (chr(i) for i in range(0xE000, 0xF900) if chr(i) not in reserved)
    lookup: dict[str, Formula] = {}
    strings: list[str] = []
    for part in parts:
        if isinstance(part, str):
            strings.append(part)
        else:
            slot = next(free, None)
            if slot is None:
                return text, {}
            lookup[slot] = part
            strings.append(slot)
    return "".join(strings), lookup


def _render_math(
    block: str,
    lookup: dict[str, Formula],
    renderer: Callable[[Formula], str] | None,
    reading_mode: str | None = None,
    display_breaks: Collection[str] = (),
) -> str:
    """Restore formulas as whole non-breaking objects.

    ``EquationLayout`` supplies the intrinsic width and Qt decides whether the
    object fits after the preceding prose.  A display delimiter therefore does
    not force a new row by itself.  Pronunciation annotations are isolated
    after the Markdown block has been rendered.  The selected reading mode
    then adds a visual row without changing list, quote, heading or table
    ownership.
    """

    def replace(match: re.Match[str]) -> str:
        formula = lookup.get(match[1])
        if formula is None:
            return match[0]
        punctuation = match[2] or ""
        if renderer is None:
            return escape(formula.source) + punctuation
        rendered_formula = renderer(formula)
        if formula.display and formula.source in display_breaks:
            # A display equation that is wider than the current viewport must
            # remain an atomic row.  Short display equations stay inline and
            # are allowed to use the remaining space on the current row.
            return _VISUAL_BREAK + "<br>" + rendered_formula + punctuation + "<br>" + _VISUAL_BREAK
        if formula.display:
            # Keep the complete formula as one inline atom.  The desktop
            # EquationLayout and phone reader CSS can move that atom to the
            # next row when its intrinsic width does not fit.  The delimiter
            # itself must not force a new row, because short display formulas
            # are allowed to remain beside the preceding prose.
            return rendered_formula + punctuation
        return rendered_formula + punctuation

    rendered = _MATH_SLOT.sub(replace, block)
    return _isolate_reading_html(rendered, reading_mode) if reading_mode else rendered


def _isolate_reading_html(html: str, mode: str) -> str:
    """Keep reading annotations in their Markdown block while giving them a row.

    This runs after Markdown block parsing.  Applying it to the raw source would
    move a reading annotation out of a list item, quote or table cell and would
    also alter fenced and inline code.  ``<br>`` is visual only and the markers
    are removed by ``EquationLayout.restore`` when text is copied.
    """
    def protect_code(match: re.Match[str]) -> str:
        return match[0]

    def isolate_fragment(fragment: str) -> str:
        def replace(match: re.Match[str]) -> str:
            if mode == "phone":
                return '<span class="reader-reading">' + match[0] + "</span>"
            start, end = match.span()
            prefix, suffix = fragment[:start], fragment[end:]
            before_is_break = bool(_HTML_BREAK_END.search(prefix))
            after_is_break = bool(re.match(r"^\s*<br\s*/?>", suffix, re.IGNORECASE))
            at_block_start = (start == 0 or prefix.endswith(">")
                              and bool(_HTML_BLOCK_OPEN.search(prefix)))
            at_block_end = end == len(fragment) or bool(_HTML_BLOCK_CLOSE.match(suffix))
            before = "" if before_is_break or at_block_start else _VISUAL_BREAK + "<br>"
            after = "" if after_is_break or at_block_end else "<br>" + _VISUAL_BREAK
            return before + match[0] + after

        return _READING_PARENTHESES.sub(replace, fragment)

    parts: list[str] = []
    cursor = 0
    for code in _HTML_CODE_BLOCK.finditer(html):
        parts.append(isolate_fragment(html[cursor:code.start()]))
        parts.append(protect_code(code))
        cursor = code.end()
    parts.append(isolate_fragment(html[cursor:]))
    return "".join(parts)


def render_answer_blocks(
    text: str, *, readable_only: bool = False, wrap_code: bool = True,
    math_renderer: Callable[[Formula], str] | None = None, streaming: bool = False,
    reading_mode: str | None = None, display_breaks: Collection[str] = (),
) -> list[str]:
    """Render safe blocks. A trusted math renderer must escape any literal fallback."""
    if not text:
        return []
    text, equations = _protect_math(text, streaming)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    output: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            output.append('<p style="margin:0">' + "<br>".join(paragraph) + "</p>")
            paragraph.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        fence = _FENCE.fullmatch(line)
        if fence and index < len(lines) - 1:
            flush_paragraph()
            marker = fence[1]
            closing = fence_closer(marker)
            end = index + 1
            while end < len(lines) and not closing.fullmatch(lines[end]):
                end += 1
            body = "\n".join(lines[index + 1:end])
            if end < len(lines) and end > index + 1:
                body += "\n"
            whitespace = "pre-wrap" if wrap_code else "pre"
            output.append(f'<pre style="margin:0;white-space:{whitespace};text-indent:0"><code>'
                          + escape(body) + "</code></pre>")
            index = end + 1 if end < len(lines) else end
            continue
        if _RULE.fullmatch(line):
            flush_paragraph()
            output.append("<hr>")
            index += 1
            continue
        quote = _QUOTE.fullmatch(line)
        if quote:
            flush_paragraph()
            quoted = []
            while index < len(lines) and (quote := _QUOTE.fullmatch(lines[index])):
                quoted.append(_inline(quote[1]))
                index += 1
            output.append("<blockquote><p>" + "<br>".join(quoted) + "</p></blockquote>")
            continue
        item = _list_item(line)
        if item and _list_indent(item) <= 3:
            flush_paragraph()
            block, index = _render_list(lines, index, item)
            output.append(block)
            continue
        if not line.strip():
            flush_paragraph()
            if not readable_only:
                output.append('<p style="margin:0" data-reading-spacer="true">&nbsp;</p>')
            index += 1
            continue
        heading = _HEADING.fullmatch(line)
        if heading:
            flush_paragraph()
            level = len(heading[1])
            title = _HEADING_CLOSER.sub("", heading[2]).rstrip()
            output.append(f"<h{level}>" + _inline(title) + f"</h{level}>")
            index += 1
            continue
        table = _table(lines, index)
        if table:
            flush_paragraph()
            block, index = table
            output.append(block)
            continue
        paragraph.append(_inline(line))
        index += 1
    flush_paragraph()
    if equations:
        return [_render_math(block, equations, math_renderer, reading_mode, display_breaks) for block in output]
    return output


def render_answer(
    text: str, complete: bool = False, *, wrap_code: bool = True,
    math_renderer: Callable[[Formula], str] | None = None, streaming: bool = False,
    reading_mode: str | None = None, display_breaks: Collection[str] = (),
) -> str:
    """Render streaming or final text without activating raw HTML, links or images."""
    return "".join(render_answer_blocks(
        text, wrap_code=wrap_code, math_renderer=math_renderer, streaming=streaming,
        reading_mode=reading_mode, display_breaks=display_breaks,
    ))
