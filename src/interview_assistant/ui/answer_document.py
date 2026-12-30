"""Desktop presentation of the same finite Markdown used by the phone."""

from __future__ import annotations

import math
import re

from PySide6.QtCore import QMimeData, QPoint, QTimer, Qt
from PySide6.QtGui import (
    QFont,
    QGuiApplication,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
    QTextOption,
    QWheelEvent,
)
from PySide6.QtWidgets import QTextBrowser, QToolTip, QWidget
from shiboken6 import isValid

from interview_assistant.answer.markdown import render_answer, render_answer_blocks

from ..desktop_palettes import DEFAULT_CHINESE_FONT, DEFAULT_FONT_SIZE, desktop_font_families
from .answer_equations import EquationLayout, EquationSlots, responsive_tables

_STARTING_BLANK_LINES = re.compile(r"^(?:[ \t]*(?:\r\n|\r|\n))+")
_MATH_OPEN = re.compile(r"\$|\\(?:\(|\[|begin\{)")


class AnswerDocumentView(QTextBrowser):
    """Read-only answer view, with local selection and one-line wheel steps."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._equations = EquationLayout(self)
        self._formula_table: tuple[str, EquationSlots, str] | None = None
        self._wheel_remainder = 0
        self._raw_answer = ""
        self._answer_complete = False
        self._answer_streaming = False
        self._answer_identity = None
        self._answer_presentation = object()
        self._display_breaks: frozenset[str] = frozenset()
        self._pending_display_breaks: frozenset[str] | None = None
        self._rendering_answer = False
        self._setting_display_breaks = False
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setUndoRedoEnabled(False)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.document().setDocumentMargin(10)
        self.set_appearance(DEFAULT_FONT_SIZE, 120, "system")

    def set_appearance(self, size: int, line_height: int, theme: str,
                       chinese: str = DEFAULT_CHINESE_FONT, english: str = "") -> None:
        self._appearance_changed = True
        families = desktop_font_families(chinese, english)
        font = QFont()
        font.setFamilies(families)
        font.setPixelSize(size)
        font.setWeight(QFont.Weight.Normal)
        self.setFont(font)
        self.document().setDefaultStyleSheet(
            'p, li, th, td { '
            f'font-family: {", ".join(f"{family!r}" for family in families)}; '
            f'font-size: {size}px; line-height: {line_height}%; font-weight: 400; }} '
            'h1, h2, h3, h4, h5, h6 { margin-top: 7px; margin-bottom: 4px; font-weight: 600; } '
            f'h1, h2 {{ font-size: {size + 2}px; }} '
            f'h3, h4, h5, h6 {{ font-size: {size}px; }} '
            f'p[data-reading-spacer="true"] {{ font-size: {max(5, size // 3)}px; line-height: 100%; }} '
            'strong { font-weight: 700; } '
            'pre, code { font-family: "Consolas", "Courier New", monospace; '
            'font-weight: 400; text-indent: 0; } '
            'pre { background-color: #182824; color: #eff5ef; } '
            'pre code { color: #eff5ef; }'
        )
        colors = {"dark": "#1f2428; color: #edeff1", "light": "#ffffff; color: #1e2428"}
        style = f"font-size: {size}px;"
        if theme in colors:
            style += " background: " + colors[theme] + ";"
        self.setStyleSheet("QTextBrowser {" + style + "}")
        self._line_height = line_height
        if self._equations.positions:
            self._display_breaks = frozenset()
            self._equations.renderers.clear()
            self.set_answer(self._raw_answer, self._answer_complete, identity=self._answer_identity,
                            streaming=self._answer_streaming)
        elif self._answer_streaming:
            cursor = QTextCursor(self.document())
            cursor.select(QTextCursor.SelectionType.Document)
            self._set_stream_line_height(cursor)

    def _set_stream_line_height(self, cursor: QTextCursor) -> None:
        block_format = cursor.blockFormat()
        block_format.setLineHeight(
            self._line_height, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cursor.setBlockFormat(block_format)

    def set_answer(self, text: str, complete: bool = False, *, identity: object = None,
                   streaming: bool = False) -> None:
        """Append live text and format terminal content, retaining the local viewport."""
        same_answer = identity == self._answer_identity
        old_text = self._raw_answer
        same_presentation = (same_answer and text == old_text
                             and complete == self._answer_complete and streaming == self._answer_streaming)
        if identity is not None and same_presentation and not self._appearance_changed:
            return
        append = (streaming and self._answer_streaming and same_answer
                  and bool(old_text.strip()) and text.startswith(old_text))
        math_text = bool(_MATH_OPEN.search(text))
        if not same_answer or text != old_text:
            self._display_breaks = frozenset()
        if math_text or self._equations.positions:
            append = False
        # A background completion may redraw the same identified history
        # answer. Equal text alone does not identify another publication.
        if identity is None or not same_presentation:
            self._answer_presentation = object()
        self._raw_answer = text
        self._answer_complete = complete
        self._answer_streaming = streaming
        cursor = self.textCursor()
        position, anchor = cursor.position(), cursor.anchor()
        end = max(position, anchor)
        # Qt cursor offsets are UTF-16. Compare the rendered document through
        # the selection so Markdown changes cannot move it to another span.
        prefix = (self.document().toRawText().encode("utf-16-le", errors="surrogatepass")[:end * 2]
                  if not append and same_answer and end else None)
        old_objects = [(p.start, p.source) for p in self._equations.positions.values() if p.start < end]
        self._answer_identity = identity
        self._formula_table = None
        horizontal = self.horizontalScrollBar().value() if same_answer else 0
        vertical = self.verticalScrollBar().value() if same_answer else 0
        if math_text:
            slots = EquationSlots()
            body = render_answer(_STARTING_BLANK_LINES.sub("", text), complete=complete,
                                 streaming=streaming, math_renderer=slots,
                                 reading_mode="desktop", display_breaks=self._display_breaks)
            self.set_rendered(body, slots)
        elif streaming:
            self._equations.clear()
            suffix = text[len(old_text):] if append else text
            # Drop empty leading paragraphs only in the display. Keep raw deltas and Markdown intact.
            if not append:
                suffix = _STARTING_BLANK_LINES.sub("", suffix)
            # Qt stores one paragraph break even when CRLF straddles two deltas.
            if append and old_text.endswith("\r") and suffix.startswith("\n"):
                suffix = suffix[1:]
            if not append:
                self.setPlainText("")
            tail = QTextCursor(self.document())
            tail.movePosition(QTextCursor.MoveOperation.End)
            if not append:
                self._set_stream_line_height(tail)
            if suffix:
                tail.insertText(suffix.replace("\r\n", "\n").replace("\r", "\n"))
        else:
            self._equations.clear()
            self.setHtml(render_answer(_STARTING_BLANK_LINES.sub("", text), complete=complete))
        if append or (prefix is not None and end < self.document().characterCount()
                      and old_objects == [(p.start, p.source) for p in self._equations.positions.values() if p.start < end]
                      and prefix == self.document().toRawText().encode(
                          "utf-16-le", errors="surrogatepass")[:end * 2]):
            cursor = self.textCursor()
            cursor.setPosition(anchor)
            cursor.setPosition(position, QTextCursor.MoveMode.KeepAnchor)
            self.setTextCursor(cursor)
        self.horizontalScrollBar().setValue(horizontal)
        self.verticalScrollBar().setValue(vertical)
        self._appearance_changed = False

    def _set_display_breaks(self, sources) -> None:
        """Reflow only display equations that exceed the current viewport.

        The initial Markdown is kept inline so a short display equation can
        share a row with surrounding prose.  Once the local SVG reports its
        intrinsic width, the equation layout asks for a second render only
        when the atom is wider than the viewport.  The presentation markers
        are removed by EquationLayout.restore and never alter the raw answer.
        """
        desired = frozenset(str(source) for source in sources)
        if self._rendering_answer or self._setting_display_breaks:
            self._pending_display_breaks = desired
            return
        if desired == self._display_breaks or not self._raw_answer or not _MATH_OPEN.search(self._raw_answer):
            return
        self._display_breaks = desired
        horizontal = self.horizontalScrollBar().value()
        vertical = self.verticalScrollBar().value()
        self._setting_display_breaks = True
        try:
            self._equations.clear()
            slots = EquationSlots()
            body = render_answer(_STARTING_BLANK_LINES.sub("", self._raw_answer),
                                 complete=self._answer_complete, streaming=self._answer_streaming,
                                 math_renderer=slots, reading_mode="desktop",
                                 display_breaks=self._display_breaks)
            self.set_rendered(body, slots)
            self.horizontalScrollBar().setValue(horizontal)
            self.verticalScrollBar().setValue(vertical)
        finally:
            self._setting_display_breaks = False
            pending = self._pending_display_breaks
            self._pending_display_breaks = None
            if pending is not None and pending != self._display_breaks:
                QTimer.singleShot(0, lambda pending=pending: self._set_display_breaks(pending))

    def set_rendered(self, body: str, slots: EquationSlots) -> None:
        self._formula_table = None
        display = body
        if slots.items and "<table " in body:
            display = self._table_html(body)
        self._rendering_answer = True
        try:
            self.setHtml(display)
            viewport_width = self.viewport().width()
            if viewport_width > 0:
                # setHtml() may choose the document's natural width. Keep the
                # re-rendered answer tied to the current viewport so a display
                # equation that just became narrow can release its visual breaks
                # immediately after a resize.
                self.document().setTextWidth(float(viewport_width))
            self._equations.bind(slots)
        finally:
            self._rendering_answer = False
            pending = self._pending_display_breaks
            self._pending_display_breaks = None
            if pending is not None and pending != self._display_breaks:
                QTimer.singleShot(0, lambda pending=pending: self._set_display_breaks(pending))
        if slots.items and "<table " in body:
            self._formula_table = body, slots, display

    def _table_html(self, body: str) -> str:
        width = self.maximumViewportSize().width() - self.document().documentMargin() * 2 - 16
        return responsive_tables(body, width, self.font().pixelSize())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if hasattr(self, "_equations") and event.size().width() != event.oldSize().width():
            if self._formula_table:
                body, slots, display = self._formula_table
                if self._table_html(body) != display:
                    value = self.verticalScrollBar().value()
                    self.set_rendered(body, slots)
                    self.verticalScrollBar().setValue(value)
            self._equations.refresh()

    def toPlainText(self) -> str:  # noqa: N802 - Qt API
        return self._equations.restore(super().toPlainText())

    def block_text(self, block) -> str:
        return self._equations.restore(block.text(), block.position())

    def createMimeDataFromSelection(self):  # noqa: N802 - Qt API
        cursor = self.textCursor()
        if self._equations.positions and "\ufffc" in cursor.selectedText():
            text = self._equations.selection_text(cursor)
            data = QMimeData()
            data.setText(text)
            return data
        return super().createMimeDataFromSelection()

    extend_context_menu = None

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API
        menu = self.createStandardContextMenu()
        try:
            self._exec_copy_menu(menu, event)
        finally:
            # The menu is parented to the long-lived answer view and holds
            # snapshots of the answer. Release it even if the scene changed.
            if isValid(menu):
                menu.deleteLater()

    def _exec_copy_menu(self, menu, event):
        plain, raw = self.toPlainText(), self._raw_answer
        presentation = self._answer_presentation
        position = event.globalPos()

        def presentation_current() -> bool:
            # The native menu runs a nested loop. END or a new answer can replace the view.
            if self._answer_presentation is not presentation:
                self._copy_feedback(position, "答案已更新，请重新复制", "#725013", "#fff1cf")
                return False
            return True

        def copy_current(value: str) -> None:
            if presentation_current():
                self._copy_text(value, position)

        def copy_selection() -> None:
            if presentation_current():
                self.copy()

        for action in menu.actions():
            if action.objectName() == "edit-copy":
                # Keep the native QAction and Qt's formatted clipboard payload.
                action.triggered.disconnect()
                action.triggered.connect(copy_selection)
                break

        if plain.strip():
            cursor = self.cursorForPosition(event.pos())
            cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
            paragraph = self._equations.restore(cursor.selectedText(), cursor.selectionStart()).lstrip("\u2029")
            menu.addSeparator()
            if paragraph.strip():
                menu.addAction("复制本段纯文本", lambda: copy_current(paragraph))
            menu.addAction("复制答案纯文本", lambda: copy_current(plain))
            menu.addAction("复制答案原始 Markdown", lambda: copy_current(raw))
            code = [block for block in render_answer_blocks(raw) if block.startswith("<pre ")]
            if code:
                submenu = menu.addMenu("复制代码块")
                for index, block in enumerate(code, 1):
                    document = QTextDocument()
                    document.setHtml(block)
                    snippet = document.toPlainText()
                    submenu.addAction(
                        f"第 {index} 个代码块",
                        lambda value=snippet: copy_current(value),
                    )
        if self.extend_context_menu is not None:
            self.extend_context_menu(menu)
        menu.exec(position)

    def _copy_text(self, value: str, position: QPoint) -> None:
        clipboard = QGuiApplication.clipboard()
        try:
            clipboard.setText(value)
            copied = clipboard.text() == value
        except RuntimeError:
            copied = False
        if copied:
            self._copy_feedback(position, "已复制", "#14533e", "#e5f2e9")
        else:
            self._copy_feedback(position, "复制未完成", "#842e28", "#fbeae5")

    def _copy_feedback(self, position: QPoint, text: str, ink: str, surface: str) -> None:
        QToolTip.showText(position, f'<span style="color:{ink};background-color:{surface}">{text}</span>', self)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt API
        if (not event.pixelDelta().isNull()
                or event.modifiers() != Qt.KeyboardModifier.NoModifier
                or event.angleDelta().y() == 0):
            self._wheel_remainder = 0
            super().wheelEvent(event)
            return
        self._wheel_remainder += event.angleDelta().y()
        steps = math.trunc(self._wheel_remainder / 120)
        self._wheel_remainder -= steps * 120
        # QTextBrowser scroll values are pixels, unlike QPlainTextEdit's lines.
        bar = self.verticalScrollBar()
        bar.setValue(bar.value() - steps * self.fontMetrics().lineSpacing())
        event.accept()
