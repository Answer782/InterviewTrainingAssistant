"""An equation occupies one text object, even when the window is very narrow."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSizeF, Qt, Slot
from PySide6.QtGui import (
    QFontMetricsF,
    QPalette,
    QPyTextObject,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
    QTextLength,
)
from PySide6.QtSvg import QSvgRenderer

from ..answer.formulas import MAX_FORMULAS, Formula
from .math_typesetting import TypesettingQueue

if TYPE_CHECKING:
    from PySide6.QtWidgets import QTextBrowser

_OBJECT = int(QTextFormat.ObjectTypes.UserObject) + 1
_ID = int(QTextFormat.Property.UserProperty) + 1
_TABLE = re.compile(r"<table [^>]*>.*?</table>", re.DOTALL)
_VISUAL_BREAK = "\u2060"


def _strip_visual_breaks(text: str) -> str:
    """Remove Markdown presentation breaks while retaining real user newlines."""
    for separator in ("\n", "\u2028", "\u2029"):
        text = text.replace(_VISUAL_BREAK + separator, "")
        text = text.replace(separator + _VISUAL_BREAK, "")
    return text.replace(_VISUAL_BREAK, "")


def _text_center(doc, pos, rect, offset):
    """Locate the ink relative to the current line's real baseline.

    Qt middle alignment uses the font's x-height. Its object box can sit
    well below CJK ink, especially when a fraction raises the line height.
    """
    block = doc.findBlock(pos)
    line = block.layout().lineForTextPosition(pos - block.position())
    if not line.isValid() or line.textLength() <= 1:
        return rect.center().y()
    top = doc.documentLayout().blockBoundingRect(block).top()
    return top + line.y() + line.ascent() + offset


def _display_line_has_neighboring_text(doc, pos) -> bool:
    """Tell inline display formulas from a genuinely standalone formula row.

    A display delimiter is an authoring preference.  After the inline-fit
    pass, a formula may share the visual line with prose.  Qt still gives both
    cases the same custom-object callback, so inspect the current line after
    removing the object and our invisible visual-break markers.  Punctuation
    that was absorbed into the atomic formula object is already absent from
    this text and therefore does not turn a standalone row into an inline one.
    """
    block = doc.findBlock(pos)
    line = block.layout().lineForTextPosition(pos - block.position())
    if not line.isValid():
        return False
    start = line.textStart()
    end = start + line.textLength()
    text = block.text()[start:end]
    text = text.replace("\ufffc", "").replace(_VISUAL_BREAK, "")
    text = re.sub(r"[\s\u2028\u2029]+", "", text)
    return bool(text)


def _formula_em(font) -> float:
    """Return the formula em in pixels for both pixel and point-sized fonts."""
    pixel_size = font.pixelSize()
    if pixel_size > 0:
        return float(pixel_size + 2)
    return max(1.0, QFontMetricsF(font).height() + 2.0)


def responsive_tables(body: str, width: float, em: float) -> str:
    """Only reflow our own generated tables. Preserve all labels and values on narrow screens."""
    placeholder = '<img src="ia-formula:'
    spare_objects = MAX_FORMULAS - body.count(placeholder)

    def compact(match: re.Match[str]) -> str:
        nonlocal spare_objects
        table = match[0]
        labels = re.findall(r"<th [^>]*>(.*?)</th>", table, re.DOTALL)
        if "ia-formula:" not in table or len(labels) < 2 or width >= 6.5 * em * len(labels):
            return table
        rows = re.findall(r"<tr>(.*?)</tr>", table, re.DOTALL)[1:]
        if not rows:
            return table
        # A long header is otherwise duplicated once per row before Qt parses it.
        copies = len(rows) - 1
        duplicates = copies * sum(label.count(placeholder) for label in labels)
        if duplicates > spare_objects or copies * sum(map(len, labels)) > len(table):
            return table
        parts = [table[:table.index("<thead>")]]
        for row in rows:
            values = re.findall(r"<td [^>]*>(.*?)</td>", row, re.DOTALL)
            if len(values) != len(labels):
                return table
            pairs = [f"<strong>{label}</strong>　{value}" for label, value in zip(labels, values, strict=True)]
            parts.append("<tr><td>" + "<br>".join(pairs) + "</td></tr>")
        spare_objects -= duplicates
        return "".join(parts) + "</table>"

    return _TABLE.sub(compact, body)


class EquationSlots:
    """Map safe image placeholders to the original source without embedding it as HTML."""

    def __init__(self) -> None:
        self.items: list[Formula] = []

    def __call__(self, item: Formula) -> str:
        index = len(self.items)
        self.items.append(item)
        return f'<img src="ia-formula:{index}" width="1" height="1">'


@dataclass
class _Position:
    formula: Formula
    start: int
    margin: float
    columns: int
    leading: str
    trailing: str
    left_width: float
    right_width: float

    @property
    def source(self) -> str:
        return self.leading + self.formula.source + self.trailing


class EquationLayout(QPyTextObject):
    """Local state for one browser. A late result may only populate an identical, visible expression."""

    def __init__(self, view: QTextBrowser) -> None:
        super().__init__(view)
        self.positions: dict[int, _Position] = {}
        self.renderers: dict[Formula, QSvgRenderer | None] = {}
        self._ink_center = self._vertical_padding = 0.0
        self._queue = TypesettingQueue()
        self._queue.sink.ready.connect(self._ready, Qt.ConnectionType.QueuedConnection)
        view.destroyed.connect(self._queue.stop)
        view.document().documentLayout().registerHandler(_OBJECT, self)

    def clear(self) -> None:
        if self.positions:
            self.positions.clear()
            self.renderers.clear()
            self._queue.stop()

    def bind(self, slots: EquationSlots) -> None:
        doc = self.parent().document()
        metrics = QFontMetricsF(self.parent().font())
        # A full-height ideograph is stable even when the adjacent character
        # is punctuation or a horizontal stroke. Re-sample on font changes.
        self._ink_center = metrics.tightBoundingRect("国").center().y()
        self._vertical_padding = 2 * abs(self._ink_center + metrics.xHeight() / 4)
        self.positions.clear()
        cursor = QTextCursor(doc)
        cursor.beginEditBlock()
        while True:
            found = doc.find("\ufffc", cursor)
            if found.isNull():
                break
            cursor.setPosition(found.selectionEnd())
            fmt = found.charFormat()
            if not fmt.isImageFormat():
                continue
            name = fmt.toImageFormat().name()
            if not name.startswith("ia-formula:"):
                continue
            key = int(name.split(":")[1])
            block = found.blockFormat()
            indent = found.currentList().format().indent() if found.currentList() else block.indent()
            margin = block.leftMargin() + block.rightMargin() + indent * doc.indentWidth()
            table = found.currentTable()
            formula = slots.items[key]
            # Qt permits a line break after an object even with a word joiner. Treat adjacent
            # punctuation as part of the same atom, including when restoring clipboard text.
            start, end = found.selectionStart(), found.selectionEnd()
            leading = trailing = ""
            if start > 0 and doc.characterAt(start - 1) in "（【《「『“‘(":
                start -= 1
                leading = doc.characterAt(start)
            while end < doc.characterCount() - 1 and len(trailing) < 3:
                mark = doc.characterAt(end)
                if mark not in "，。！？；：、）】》」』”’.,!?;:…)":
                    break
                trailing += mark
                end += 1
            record = _Position(formula, start, margin, table.columns() if table else 0, leading, trailing,
                               metrics.horizontalAdvance(leading), metrics.horizontalAdvance(trailing))
            self.positions[start] = record
            obj = QTextCharFormat()
            obj.setObjectType(_OBJECT)
            obj.setProperty(_ID, start)
            obj.setProperty(QTextFormat.Property.ImageAltText, record.source)
            # Center inline and display formulas against the surrounding text
            # line. A baseline-only object uses the SVG's internal baseline,
            # which varies with fractions, scripts and large operators and can
            # visibly drift above or below Chinese glyphs.
            obj.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignMiddle)
            found.setPosition(start)
            found.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            found.insertText("\ufffc", obj)
            cursor.setPosition(start + 1)
        cursor.endEditBlock()
        wanted = dict.fromkeys(p.formula for p in self.positions.values())
        self.renderers = {f: self.renderers[f] for f in wanted if f in self.renderers}
        self._queue.replace([f for f in wanted if f not in self.renderers])
        self._fit_table_objects(doc)

    def restore(self, text: str, offset: int = 0) -> str:
        if not self.positions or "\ufffc" not in text:
            return _strip_visual_breaks(text)
        sources = {p.start: p.source for p in self.positions.values()}
        # Qt positions are UTF-16 units, including a surrogate pair for each non-BMP glyph.
        pieces = text.split("\ufffc")
        result = [pieces[0]]
        for previous, part in zip(pieces, pieces[1:], strict=False):
            offset += len(previous.encode("utf-16-le", errors="surrogatepass")) // 2
            result.extend((sources.get(offset, "\ufffc"), part))
            offset += 1
        return _strip_visual_breaks("".join(result))

    def selection_text(self, cursor: QTextCursor) -> str:
        # A document fragment injects a new paragraph before a selected list item.
        # Use the source document's positions instead, including real cell offsets.
        if cursor.hasComplexSelection() and (table := cursor.currentTable()):
            first, rows, left, columns = cursor.selectedTableCells()
            lines = []
            for row in range(first, first + rows):
                cells = []
                for col in range(left, left + columns):
                    cell = table.cellAt(row, col)
                    part = cell.firstCursorPosition()
                    part.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
                    cells.append(self.restore(part.selectedText(), part.selectionStart()))
                lines.append("\t".join(cells))
            text = "\n".join(lines)
        else:
            text = self.restore(cursor.selectedText(), cursor.selectionStart())
        text = re.sub("[\u2028\u2029\ufdd0\ufdd1]", "\n", text).replace("\xa0", " ")
        return _strip_visual_breaks(text)

    def _fit_table_objects(self, doc) -> None:
        """Qt can clip wide custom text objects inside percent-width tables."""
        widths = {}
        cursor = QTextCursor(doc)
        available = self.parent().viewport().width() - 2 * doc.documentMargin() - 8
        for record in self.positions.values():
            if not record.columns or record.formula not in self.renderers:
                continue
            cursor.setPosition(record.start)
            table = cursor.currentTable()
            if table is None:
                continue
            values = widths.setdefault(table, [0.0] * table.columns())
            column = table.cellAt(cursor).column()
            cursor.setPosition(record.start + 1, QTextCursor.MoveMode.KeepAnchor)
            width = self.intrinsicSize(doc, record.start, cursor.charFormat()).width() + 16
            values[column] = max(values[column], width)
        for table, values in widths.items():
            constraints = [QTextLength(QTextLength.Type.FixedLength, value) if value else QTextLength()
                           for value in values] if max(values) * len(values) > available else []
            fmt = table.format()
            if fmt.columnWidthConstraints() != constraints:
                fmt.setColumnWidthConstraints(constraints)
                table.setFormat(fmt)

    def refresh(self) -> None:
        if self.positions:
            view = self.parent()
            doc = view.document()
            self._fit_table_objects(doc)
            doc.markContentsDirty(0, doc.characterCount())
            # A typesetting result changes both the object width and the line
            # metrics.  Marking contents dirty alone can leave the old
            # one-pixel placeholder geometry until another resize, which made
            # the first rendered frame visibly jump or disappear.
            doc.adjustSize()
            # ``adjustSize()`` chooses the document's natural content width.
            # That is useful for a standalone document, but wrong for a
            # QTextBrowser: after an SVG finishes asynchronously it would
            # shrink the answer back to the width of the current paragraph and
            # leave a large blank area on the right of a wide window. Keep the
            # document aligned with the current viewport after recalculating
            # its height. The viewport already excludes the vertical scrollbar.
            viewport_width = view.viewport().width()
            if viewport_width > 0:
                doc.setTextWidth(float(viewport_width))
            view.updateGeometry()
            view.viewport().update()
            self._reconcile_oversize_display_breaks(doc)

    def _reconcile_oversize_display_breaks(self, doc) -> None:
        """Ask the owning view to isolate only display atoms wider than its viewport."""
        view = self.parent()
        setter = getattr(view, "_set_display_breaks", None)
        if setter is None or not self.positions:
            return
        if any(position.formula not in self.renderers for position in self.positions.values()):
            return
        available = max(1.0, float(view.viewport().width() - 2 * doc.documentMargin()))
        em = _formula_em(view.font())
        sources = set()
        for position in self.positions.values():
            formula = position.formula
            if not formula.display or position.columns:
                continue
            renderer = self.renderers.get(formula)
            if renderer is None:
                continue
            bounds = renderer.viewBoxF()
            if bounds.isValid() and bounds.width() * em / 1000 + position.left_width + position.right_width > available + 1:
                sources.add(formula.source)
        setter(sources)

    @Slot(object, str)
    def _ready(self, formula: Formula, svg: str) -> None:
        if formula in self.renderers or not any(pos.formula == formula for pos in self.positions.values()):
            return
        view = self.parent()
        renderer = None
        if svg:
            color = view.palette().color(QPalette.ColorRole.Text).name()
            candidate = QSvgRenderer(QByteArray(svg.replace("currentColor", color).encode("utf-8")))
            bounds = candidate.viewBoxF()
            if candidate.isValid() and bounds.isValid() and bounds.width() <= 500000 and bounds.height() <= 100000:
                frame = bounds.adjusted(-55, -60, 55, 60)
                if not formula.display:
                    # MathJax reserves uneven vertical space for some operators.
                    # Center the actual SVG ink without moving adjacent text or changing line metrics.
                    ink = candidate.boundsOnElement("")
                    if ink.isValid() and frame.contains(ink):
                        frame.translate(0, ink.center().y() - frame.center().y())
                candidate.setViewBox(frame)
                renderer = candidate
        self.renderers[formula] = renderer
        self.refresh()

    def intrinsicSize(self, doc, pos, fmt):  # noqa: N802 - Qt API
        record = self.positions.get(fmt.property(_ID))
        if record is None:
            return QSizeF(1, 1)
        view = self.parent()
        formula = record.formula
        renderer = self.renderers.get(formula)
        if renderer is not None:
            bounds = renderer.viewBoxF()
            em = _formula_em(view.font())
            marks = record.left_width + record.right_width
            natural_width = bounds.width() * em / 1000 + marks
            # A formula is one object. Do not compress long fractions to
            # illegible thumbnails. Ordinary paragraphs still wrap at the viewport.
            height = max(bounds.height() * em / 1000, em if marks else 0)
            return QSizeF(natural_width,
                          height if formula.display else height + self._vertical_padding)
        metrics = QFontMetricsF(view.font())
        label = record.source if formula in self.renderers else "…"
        return QSizeF(max(1, metrics.horizontalAdvance(label) + 2), metrics.height())

    def drawObject(self, painter, rect, doc, pos, fmt):  # noqa: N802 - Qt API
        record = self.positions.get(fmt.property(_ID))
        if not record:
            return
        formula = record.formula
        renderer = self.renderers.get(formula)
        painter.save()
        view = self.parent()
        painter.setFont(view.font())
        painter.setPen(view.palette().color(QPalette.ColorRole.Text))
        if renderer is not None:
            em = _formula_em(view.font())
            size = renderer.viewBoxF().size() * (em / 1000)
            full = size.width() + record.left_width + record.right_width
            scale = 1 if formula.display else rect.width() / full
            if formula.display and not _display_line_has_neighboring_text(doc, pos):
                center = rect.center().y()
            else:
                # A display formula that fits beside prose is an inline atom.
                # Use the surrounding CJK line's ink center just like ordinary
                # inline math, otherwise fractions and large operators sit
                # visibly below the adjacent Chinese glyphs.
                center = _text_center(doc, pos, rect, self._ink_center)
            painter.translate(rect.left(), center)
            painter.scale(scale, scale)
            renderer.render(painter, QRectF(record.left_width, -size.height() / 2,
                                            size.width(), size.height()))
            if record.leading or record.trailing:
                # Keep closing marks inside the atom even at narrow widths.
                painter.drawText(QPointF(0, -self._ink_center), record.leading)
                painter.drawText(QPointF(full - record.right_width, -self._ink_center), record.trailing)
        else:
            label = record.source if formula in self.renderers else "…"
            width = max(1, QFontMetricsF(painter.font()).horizontalAdvance(label))
            painter.translate(rect.topLeft())
            painter.scale(min(1, rect.width() / width), 1)
            painter.drawText(QRectF(0, 0, width + 1, rect.height()),
                             Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine, label)
        painter.restore()
