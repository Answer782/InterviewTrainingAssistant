"""Small, shared answer renderer; input is text, never trusted HTML.

Paragraphs, headings, quotes, tables, nested lists, task markers, emphasis and code are
interpreted. Unfinished markers stay visible, and an open code fence displays its body
while streaming.
The caller retains the original answer and owns all business state.
"""

from __future__ import annotations

import re
from html import escape

# A shorter opener cannot rescue an invalid suffix. Keep the maximal run.
_FENCE = re.compile(r"^ {0,3}(`{3,}+|~{3,}+)([^`]*)$")
_LIST = re.compile(r"^(?P<indent>[ \t]*)(?:[-+*]|(?P<number>[0-9]{1,9})[.)])[ \t]+(?P<body>\S.*)$")
_TASK = re.compile(r"^\[([ xX])\][ \t]+(\S.*)$")
_MAX_LIST_DEPTH = 6
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*)$")
_HEADING_CLOSER = re.compile(r"(?<![ \t])[ \t]+#+[ \t]*$")
_BACKTICKS = re.compile(r"`+")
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


def _code_spans(text: str) -> dict[int, tuple[int, int, int]]:
    """Map each backtick opener to its body and end using the next run of equal width."""
    next_run: dict[int, tuple[int, int]] = {}
    spans: dict[int, tuple[int, int, int]] = {}
    for run in reversed(list(_BACKTICKS.finditer(text))):
        width = run.end() - run.start()
        if width in next_run:
            close, after = next_run[width]
            spans[run.start()] = (run.end(), close, after)
        next_run[width] = run.span()
    return spans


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
    if not divider or not all(_DIVIDER.fullmatch(cell) for cell in divider):
        return None
    header = _table_cells(lines[index])
    if len(header) != len(divider):
        return None
    alignment = ["center" if cell.startswith(":") and cell.endswith(":")
                 else "right" if cell.endswith(":") else "left" for cell in divider]

    def row(tag: str, cells: list[str]) -> str:
        return "<tr>" + "".join(f'<{tag} align="{align}">{_inline(value)}</{tag}>'
                                for align, value in zip(alignment, cells, strict=True)) + "</tr>"

    index += 2
    body = []
    while index < len(lines):
        line = lines[index]
        cells = _table_cells(line)
        if (not cells or len(cells) > len(header) or _FENCE.fullmatch(line)
                or _HEADING.fullmatch(line) or _LIST.fullmatch(line) or _QUOTE.fullmatch(line)):
            break
        body.append(row("td", cells + [""] * (len(header) - len(cells))))
        index += 1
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


def _render_list(lines: list[str], index: int, item: re.Match[str], depth: int = 1) -> tuple[str, int]:
    indent = _list_indent(item)
    ordered = item["number"] is not None
    tag = "ol" if ordered else "ul"
    expected_number = int(item["number"]) if ordered else None
    output = [_open_list(tag, expected_number)]
    multiple_runs = False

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


def render_answer_blocks(text: str, *, readable_only: bool = False, wrap_code: bool = True) -> list[str]:
    """Render safe top-level blocks, optionally omitting layout-only blank lines."""
    if not text:
        return []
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
            closing = re.compile(r"^ {0,3}" + marker[0] + "{" + str(len(marker)) + r",}\s*$")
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
    return output


def render_answer(text: str, complete: bool = False, *, wrap_code: bool = True) -> str:
    """Render streaming or final text without activating raw HTML, links or images."""
    return "".join(render_answer_blocks(text, wrap_code=wrap_code))
