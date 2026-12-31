"""Thin desktop for the disposable session worker; no controller or services."""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from pathlib import Path
from threading import Event
from time import monotonic_ns, perf_counter
from uuid import uuid4
from weakref import ref

from PySide6.QtCore import (
    QBuffer,
    QEvent,
    QIODevice,
    QObject,
    QRect,
    QRegularExpression,
    QSettings,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QIcon,
    QImageReader,
    QInputMethodEvent,
    QKeyEvent,
    QPainter,
    QPixmap,
    QRegularExpressionValidator,
    QShortcut,
    QTextCursor,
    QTextDocumentFragment,
    QTextOption,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QSystemTrayIcon,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from .. import APP_DISPLAY_NAME, DISPLAY_VERSION
from ..audio.buffer_limits import MAX_BUFFER_SECONDS, MAX_PROBE_SECONDS
from ..answer.deepseek_api import deepseek_failure_message, safe_deepseek_failure_code
from ..answer.markdown import render_answer_blocks
from ..answer.service_presets import ULTRAFAST_ACCESS_NOTE, find_answer_preset
from ..answer_preferences import (
    ANSWER_CODE_LANGUAGE_GROUPS,
    CUSTOM_CODE_LANGUAGE_PREFIX,
    MAX_CUSTOM_CODE_LANGUAGE_LENGTH,
    is_answer_code_language,
)
from ..application.session_diagnostics import diagnostic_location, unconfirmed_stop_resources
from ..asr.cloud_protocol import MESSAGE_MODEL
from ..config import (
    LIVE_ANSWER_SETTINGS,
    LIVE_DISPLAY_SETTINGS,
    PHONE_READER_FONT_SIZES,
    PHONE_READER_LINE_HEIGHTS,
    AppSettings,
)
from ..desktop_palettes import (
    DESKTOP_ANSWER_FONT_SIZES,
    DESKTOP_CHINESE_FONTS,
    DESKTOP_ENGLISH_FONTS,
    DESKTOP_PALETTE_LABELS,
    DESKTOP_UI_FONT_SIZES,
    desktop_font_families,
)
from ..knowledge.material_versions import MaterialVersionCleanupError
from ..knowledge.pack_provenance import format_answer_basis, format_fixed_card_status
from ..session.speaker_transcripts import (
    TRANSCRIPT_DISPLAY_SOURCE_LIMIT,
    TranscriptSpeaker,
    confirmed_display_rows,
)
from .answer_document import AnswerDocumentView
from .answer_equations import EquationSlots
from .answer_service_options import AnswerServiceOption
from .capture_protection import (
    add_capture_protection_controls,
    choose_sensitive_path,
    install_capture_protection,
)
from .diagnostic_report_dialog import DiagnosticReportDialog
from .dialog_geometry import (
    ActionRows,
    _screen_area,
    ReadableColumn,
    WorkAreaDialog,
    connect_qt,
    fit_window_to_work_area,
    keep_window_in_work_area,
    owner_available_geometry,
    scroll_dialog_body,
    parked_transient,
    show_with_short_feedback,
    visible_transient,
    work_area_client_limit,
)
from .personal_materials_dialog import AnswerSourcesDialog
from .settings_controls import (
    CaptureSourceComboBox,
    FittedSettingsComboBox,
    RecommendedCheckBox,
    SettingsComboBox,
    SettingsExplanations,
    settings_note,
)
from .settings_dialog import _CompactSettingsPair, _SettingsDialog, _SettingsFeedback
from .settings_drafts import SettingsDrafts
from .settings_overview import PreflightChecks, PreflightOverview, audio_selection_label
from .theme import DESKTOP_PALETTES, desktop_stylesheet, refresh_widget_property
from .window_shortcuts import WindowShortcutEditor, WindowShortcuts

_SETTINGS_COMMIT_MESSAGES = {
    "APP-CONFIG-CURRENT-CHANGED": "设置文件已变更，请重新打开设置核对当前值。",
    "APP-CONFIG-READBACK-UNAVAILABLE": "无法读回确认设置是否已保存，请重新打开设置核对当前值。",
    "APP-CONFIG-PREIMAGE-READ": "无法读取当前设置，请检查文件的读取权限。",
    "APP-CONFIG-WRITE-LOCK": "无法取得设置写入权限，请稍后再试。",
    "APP-CONFIG-OVERSIZED": "设置文件超过 1 MiB。请打开设置，保留原文件副本并重新保存。",
    "APP-CONFIG-REPAIR-SIZE-LIMIT": "设置文件超过 8 MiB 的归档上限。请先在文件管理器中备份并核对原文件。",
    "APP-CONFIG-REPAIR-ARCHIVE-CHANGED": "设置备份已变更，请重新打开设置后修复。",
    "START-TRANSCRIPT-UNUSED": "本场未开始，转写未保存。一次性授权已使用，如需保存下一场，请在「隐私与保存」中重新选择。",
    "START-TRANSCRIPT-ONCE": "无法确认一次性转写设置已重置，本场未开始。请核对「隐私与保存」后重试。",
    "SETTINGS-SAVE-ROLLED-BACK": "设置未保存，已确认原设置仍有效。",
    "SETTINGS-SAVE-UNCONFIRMED": "设置保存未确认，请重新打开设置核对当前值。",
}
_LEGACY_USAGE_PREFERENCES = (
    "cloud_usage_deepseek_request_limit", "cloud_usage_asr_seconds_limit",
)

_SCREENSHOT_FAILURE_MESSAGES = {
    "SCREEN-CAPTURE-DISPLAY-UNAVAILABLE": "指定显示器已不可用，请在会前重新选择。",
    "SCREEN-CAPTURE-WINDOW-UNAVAILABLE": "指定窗口已不可用，请在会前重新选择。",
    "SCREEN-CAPTURE-WINDOW-MINIMIZED": "指定窗口已最小化，请恢复窗口再试。",
    "SCREEN-CAPTURE-WINDOW-PROTECTED": "Windows 阻止了指定窗口的截图。",
    "SCREEN-CAPTURE-WINDOW-UNSUPPORTED": "当前 Windows 环境无法使用指定窗口截图。",
    "SCREEN-CAPTURE-WINDOW-NO-FRAME": "未取得指定窗口的画面，请检查窗口后再试。",
    "SCREEN-CAPTURE-WINDOW-RESIZED": "指定窗口正在改变大小，请重新截图。",
    "TRANSCRIPT-EXPORT": "转写未能保存，请在设置的「本机转写文件」中重试。",
    "TRANSCRIPT-INCOMPLETE": "部分发言未能确认收齐，已收到的内容已保存到本机。",
    "SCREEN-CAPTURE-RELEASE": "截图资源释放未确认，请退出后重开。",
}


@dataclass(frozen=True, slots=True)
class _ProjectAnswerDraft:
    overrides: dict[str, str]
    code_choice: str = "auto"
    custom_code: str = ""
    search_text: str | None = None

    @classmethod
    def from_settings(cls, settings: AppSettings, project_id: str | None) -> _ProjectAnswerDraft:
        code = settings.answer_project_code_languages.get(project_id, "auto")
        overrides = settings.answer_project_overrides.get(project_id, {})
        if code.startswith(CUSTOM_CODE_LANGUAGE_PREFIX):
            return cls(overrides, "custom", code.removeprefix(CUSTOM_CODE_LANGUAGE_PREFIX))
        return cls(overrides, code)

    @property
    def code_language(self) -> str | None:
        if self.search_text is not None:
            return None
        if self.code_choice == "custom":
            return CUSTOM_CODE_LANGUAGE_PREFIX + self.custom_code.strip()
        return self.code_choice


class _SubmissionEdit(QLineEdit):
    _composing = False
    _committed = False

    def inputMethodEvent(self, event: QInputMethodEvent) -> None:  # noqa: N802
        if self._composing and event.commitString() and not self._committed:
            # Some IMEs deliver composition confirmation just before the same Enter.
            self._committed = True
            QTimer.singleShot(0, self, self._finish_commit)
        self._composing = bool(event.preeditString())
        super().inputMethodEvent(event)

    def _finish_commit(self) -> None:
        self._committed = False

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        submit_key = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if not submit_key or not (self._composing or self._committed):
            super().keyPressEvent(event)
        if submit_key:
            # The field handles Return even when its validator rejects the input.
            event.accept()


class _CategoryList(QListWidget):
    @Slot(int)
    def select_category(self, row: int) -> None:
        self.setCurrentRow(row)


@dataclass(frozen=True, slots=True)
class _ProjectAsrDraft:
    words: tuple[str, ...]
    disabled: bool
    entry: str
    language: str

    @classmethod
    def from_settings(cls, settings: AppSettings, project_id: str | None) -> _ProjectAsrDraft:
        words = settings.cloud_asr_project_vocabulary.get(project_id)
        return cls(words or (), words == (), "", settings.cloud_asr_project_languages.get(project_id, "zh_en"))

    @property
    def vocabulary(self) -> tuple[str, ...] | None:
        # Preserve the list in memory while disabled, but send no hints on save.
        return () if self.disabled else self.words or None


class _ProjectHotwords(QWidget):
    """Edit individual words while preserving terms already stored by older builds."""

    words_changed = Signal()

    def __init__(self, words: tuple[str, ...] | None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.entry = _SubmissionEdit(self)
        self.entry.setPlaceholderText("输入一个热词（2–32 个汉字）")
        self.entry.setValidator(QRegularExpressionValidator(QRegularExpression(r"\p{Han}{2,32}"), self))
        add = QPushButton("添加", self)
        add.setAutoDefault(False)
        row.addWidget(self.entry, 1)
        row.addWidget(add)
        self.words = QListWidget(self)
        self.words.setAccessibleName("已添加的项目热词")
        layout.addWidget(self.words)
        for signature in ("rowsInserted(QModelIndex,int,int)", "rowsRemoved(QModelIndex,int,int)", "modelReset()"):
            connect_qt(self.words.model(), signature, self._words_changed)
        actions = ActionRows()
        layout.addLayout(actions)
        self.disabled = QCheckBox("停用项目热词", self)
        remove = QPushButton("移除选中词", self)
        remove.setAutoDefault(False)
        remove.setEnabled(False)
        actions.addWidget(self.disabled)
        actions.addWidget(remove)
        self.notice = QLabel(self)
        self.notice.setWordWrap(True)
        self.notice.hide()
        layout.addWidget(self.notice)
        add.clicked.connect(self.add_word)
        self.entry.returnPressed.connect(self.add_word)
        remove.clicked.connect(lambda: self.words.takeItem(self.words.currentRow()))
        self.words.currentRowChanged.connect(lambda index: remove.setEnabled(index >= 0 and not self.disabled.isChecked()))
        def apply_enabled(checked: bool) -> None:
            for control in (self.entry, self.words, add):
                control.setDisabled(checked)
            remove.setEnabled(not checked and self.words.currentRow() >= 0)

        self.disabled.toggled.connect(apply_enabled)
        self.reset(words)

    def _words_changed(self, *_args):
        self._fit_word_list()
        self.words_changed.emit()

    def _fit_word_list(self) -> None:
        count = self.words.count()
        self.words.setVisible(count > 0)
        if count:
            row = max(self.words.sizeHintForRow(0), self.words.fontMetrics().lineSpacing() + 4)
            self.words.setFixedHeight(row * min(count, 4) + 2 * self.words.frameWidth())

    def reset(self, words: tuple[str, ...] | None) -> None:
        self.entry.clear()
        self.words.clear()
        self.words.addItems(words or ())
        self.disabled.setChecked(words == ())
        self.notice.hide()
        self._fit_word_list()

    def add_word(self) -> bool:
        term = self.entry.text()
        if not term or self.disabled.isChecked():
            return True
        if not self.entry.hasAcceptableInput():
            self.notice.setText("每个新热词需要 2–32 个汉字。")
        elif self.words.findItems(term, Qt.MatchFlag.MatchExactly):
            self.notice.setText("这个热词已经添加。")
            self.notice.show()
            self.entry.clear()
            return True
        elif self.words.count() >= 64:
            self.notice.setText("每个项目最多保存 64 个热词。")
        else:
            self.words.addItem(term)
            self.words.setCurrentRow(self.words.count() - 1)
            self.entry.clear()
            self.notice.hide()
            return True
        self.notice.show()
        return False

    def _listed_words(self) -> tuple[str, ...]:
        return tuple(self.words.item(index).text() for index in range(self.words.count()))

    def value(self) -> tuple[str, ...] | None:
        return () if self.disabled.isChecked() else self._listed_words() or None

    def draft(self, language: str) -> _ProjectAsrDraft:
        return _ProjectAsrDraft(self._listed_words(), self.disabled.isChecked(), self.entry.text(), language)

    def restore_draft(self, draft: _ProjectAsrDraft) -> None:
        self.reset(draft.words or None)
        self.disabled.setChecked(draft.disabled)
        self.entry.setText(draft.entry)


class _CurrentQuestion(QPlainTextEdit):
    """Size the preview by wrapped lines without shortening the selected question."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByKeyboard |
                                     Qt.TextInteractionFlag.TextSelectableByMouse)
        self.preview_rows, self.expanded_rows = 2, 7
        self.expand = QPushButton("全文")
        self.expand.setCheckable(True)
        self.expand.setAccessibleName("展开问题全文")
        self.expand.setToolTip("展开后可滚动阅读。按 Ctrl+Home 或 Ctrl+End 跳到开头或结尾。")
        self.expand.hide()
        self.expand.toggled.connect(self._expand)
        self._reflow = QTimer(self)
        self._reflow.setSingleShot(True)
        self._reflow.timeout.connect(self.fit_preview)
        self.setObjectName("currentQuestion")
        self.setAccessibleName("当前问题")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.document().setDocumentMargin(0)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setText("等待问题")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._reflow.start()

    def fit_preview(self) -> None:
        self.ensurePolished()
        document = self.document()
        # QPlainTextEdit lays out offscreen blocks lazily. Include explicit
        # line breaks as well as soft wraps in the actual viewport width.
        block = document.firstBlock()
        while block.isValid():
            document.documentLayout().ensureBlockLayout(block)
            block = block.next()
        lines = document.lineCount()
        overflow = lines > self.preview_rows
        if not overflow and self.expand.isChecked():
            self.expand.setChecked(False)
        self.expand.setVisible(overflow)
        expanded = self.expand.isChecked()
        rows = min(lines, self.expanded_rows if expanded else self.preview_rows)
        line = document.firstBlock().layout().lineAt(0)
        spacing = math.ceil(line.height()) if line.isValid() else self.fontMetrics().lineSpacing()
        # Qt reserves a pixel at the lower cursor edge.
        self.setFixedHeight(rows * spacing + 1)
        if not expanded:
            self.verticalScrollBar().setValue(max(0, lines - rows))

    def _expand(self, expanded: bool) -> None:
        self.expand.setText("收起" if expanded else "全文")
        self.expand.setAccessibleName("收起问题" if expanded else "展开问题全文")
        if expanded:
            self.moveCursor(QTextCursor.MoveOperation.Start)
            self.setFocus()
        self.fit_preview()

    def text(self) -> str:
        return self.toPlainText()

    def setText(self, text: str) -> None:  # noqa: N802
        self.expand.setChecked(False)
        self.setPlainText(text)
        self.moveCursor(QTextCursor.MoveOperation.End)
        self._reflow.start()


class _ReadingSplitter(QSplitter):
    height_changed = Signal()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        super().resizeEvent(event)
        if event.size().height() != event.oldSize().height():
            self.height_changed.emit()


class _TranscriptView(QPlainTextEdit):
    reflowed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        # Reserve the gutter so the first transcript wraps at the final width.
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setMaximumBlockCount(1000)
        self._normal_margin = self.document().documentMargin()
        self._wheel_remainder = 0
        self.reflowing = False

    def fit_lines(self, rows: int) -> None:
        self.ensurePolished()
        self.document().setDocumentMargin(0 if rows == 1 else self._normal_margin)
        self.setMinimumHeight(self.height_for_lines(rows))

    def height_for_lines(self, rows: int) -> int:
        chrome = self.contentsMargins().top() + self.contentsMargins().bottom()
        margin = math.ceil(self.document().documentMargin())
        return rows * self.fontMetrics().lineSpacing() + chrome + 2 * margin

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        self._reflow(super().resizeEvent, event)

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.FontChange:
            self._reflow(super().changeEvent, event)
        else:
            super().changeEvent(event)

    def _reflow(self, handler, event) -> None:
        if self.document().isEmpty():
            handler(event)
            return
        with self.preserve_scroll():
            handler(event)
            self.reflowed.emit()

    @contextmanager
    def preserve_scroll(self):
        # Qt also sends valueChanged while reflowing and replacing text.
        # Only a user scroll should change whether we follow the latest line.
        previous, self.reflowing = self.reflowing, True
        try:
            yield
        finally:
            self.reflowing = previous

    def restore_anchor(self, position: int) -> None:
        # The top UTF-16 offset survives soft wrapping. Visual line numbers
        # can change even when Qt lazily lays out unrelated blocks.
        doc = self.document()
        position = min(position, doc.characterCount() - 1)
        block = doc.findBlock(position)
        doc.documentLayout().ensureBlockLayout(block)
        line = block.layout().lineForTextPosition(position - block.position())
        self.verticalScrollBar().setValue(block.firstLineNumber() + max(0, line.lineNumber()))
        # Complete lazy layout at the viewport bottom before Qt can report
        # its resulting scroll offset as a user action.
        tail = QTextCursor(doc)
        tail.movePosition(QTextCursor.MoveOperation.End)
        self.cursorRect(tail)


    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if (not event.pixelDelta().isNull() or event.angleDelta().y() == 0
                or event.modifiers() != Qt.KeyboardModifier.NoModifier):
            self._wheel_remainder = 0
            super().wheelEvent(event)
            return
        self._wheel_remainder += event.angleDelta().y()
        steps = math.trunc(self._wheel_remainder / 120)
        self._wheel_remainder -= steps * 120
        bar = self.verticalScrollBar()
        bar.setValue(bar.value() - steps)
        event.accept()


@dataclass(frozen=True)
class _TranscriptFragment:
    speaker: str
    text: str = ""
    source_key: tuple | None = None
    revision: int = 0
    display_turn: int = 0
    capture_start_ns: int | None = None


def _retire_capture_preview(dialog) -> None:
    # Revoke work still in the pool. The worker alone completes its resource
    # receipt, even after the owner disappears or a capture is already running.
    cancel = getattr(dialog, "capture_preview_cancel", None)
    if cancel is not None:
        cancel.set()
    previous = visible_transient(dialog, WorkAreaDialog, "captureImagePreview")
    if previous is not None:
        previous.reject()


def _scaled_capture_pixmap(png, maximum_size: QSize) -> QPixmap:
    buffer = QBuffer()
    buffer.setData(png)
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer, b"PNG")
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(size.scaled(size.boundedTo(maximum_size), Qt.AspectRatioMode.KeepAspectRatio))
    return QPixmap.fromImage(reader.read())


class _CaptureImageView(QWidget):
    """Fit the complete preview image inside the viewport."""

    def __init__(self, pixmap, parent):
        super().__init__(parent)
        self._pixmap = pixmap
        self.setObjectName("capturePreviewImage")
        self.setAccessibleName("截图预览")

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        available = self.contentsRect()
        original = self._pixmap.deviceIndependentSize().toSize()
        fitted = original.scaled(available.size().boundedTo(original), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(available)
        target.setSize(fitted)
        target.moveCenter(available.center())
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(target, self._pixmap, self._pixmap.rect())


class _InstallModelButton(QPushButton):
    """Keep the full model name on one line, including in compact settings."""

    def __init__(self, parent):
        super().__init__("安装 Qwen3-Embedding-4B", parent)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def heightForWidth(self, width):  # noqa: N802 - Qt API
        # ActionRows can then fit this one-line caption to the available row.
        return self.sizeHint().height()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        hint = super().sizeHint()
        hint.setWidth(self.parentWidget().fontMetrics().horizontalAdvance(self.text()) + 24)
        return hint

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        hint = self.sizeHint()
        hint.setWidth(min(170, hint.width()))
        return hint

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        font = self.parentWidget().font()
        natural = QFontMetrics(font).horizontalAdvance(self.text())
        available = max(1, event.size().width() - 24)
        size = font.pixelSize()
        sheet = ""
        if natural > available and size > 0:
            fitted = max(9, size * available // natural)
            font.setPixelSize(fitted)
            # Glyph widths round independently at fractional DPI.
            while fitted > 9 and QFontMetrics(font).horizontalAdvance(self.text()) > available:
                fitted -= 1
                font.setPixelSize(fitted)
            sheet = f"font-size: {fitted}px;"
        if sheet != self.styleSheet():
            self.setStyleSheet(sheet)
        super().resizeEvent(event)


class _ReadingOptions(QWidget):
    """Use columns only while the current fonts leave room for both blocks."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.columns = QBoxLayout(QBoxLayout.Direction.TopToBottom, self)
        self.columns.setContentsMargins(0, 0, 0, 0)

    def event(self, event) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            items = tuple(self.columns.itemAt(index) for index in range(self.columns.count()))
            required = sum(item.widget().minimumSizeHint().width() for item in items)
            required += self.columns.spacing() * max(0, len(items) - 1)
            self.columns.setDirection(QBoxLayout.Direction.LeftToRight if self.width() >= required
                                      else QBoxLayout.Direction.TopToBottom)
        return super().event(event)


def _audio_combo_value(combo: QComboBox) -> str:
    return combo.currentData() or combo.pending_device_id


def _follow_combo_text(combo: QComboBox) -> None:
    # PySide 6.8 retains a small allocation on each direct connection to
    # a built-in Qt method. Keep the handler scoped to this combo.
    combo.currentTextChanged.connect(lambda text: combo.setToolTip(text))


class _FontSizeSpinBox(QSpinBox):
    """Pixel size supporting the older free-form desktop answer sizes."""

    def __init__(self, sizes, value, parent, *, keep_saved_size=False):
        super().__init__(parent)
        self._keep_saved_size = keep_saved_size
        self.setProperty("fontSizeStepper", True)
        self.setRange(sizes[0], sizes[-1])
        self.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.lineEdit().setReadOnly(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSuffix(" px")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.setValue(value)

    def setValue(self, value) -> None:  # noqa: N802 - Qt API
        if self._keep_saved_size and not self.minimum() <= value <= self.maximum():
            self.setRange(min(self.minimum(), value), max(self.maximum(), value))
        super().setValue(value)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Let a wheel motion scroll the settings page instead of editing a size.
        event.ignore()

    def stepBy(self, steps) -> None:  # noqa: N802 - Qt API
        super().stepBy(steps)
        self.lineEdit().deselect()



class _DiagnosticPreviewDialog(WorkAreaDialog):
    """Reusable diagnostic preview that clears its native surface before close."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        # CaptureProtection may have installed a first-frame ticket before
        # Qt dispatches this event. When DWM cloak is unavailable that ticket
        # keeps the surface at opacity 0 until the first Paint. Restoring
        # opacity here would expose an unpainted diagnostic surface.
        frame = getattr(self, "_initial_frame", None)
        if frame is None or getattr(frame, "_opacity", None) is None:
            # A cloak hold is compositor-hidden, and a disabled or offscreen
            # policy has no frame ticket. Both paths may reuse a parked dialog
            # whose close path left opacity at zero.
            self.setWindowOpacity(1.0)
        else:
            # Opacity fallback owns the visible hold until _FirstFrame._finish.
            self.setWindowOpacity(0.0)
        self.setUpdatesEnabled(True)
        super().showEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        # Clear the top-level surface before Qt/DWM can retain one compositor
        # frame. The object is parked and reused, so the next show restores it.
        self.setUpdatesEnabled(False)
        self.setWindowOpacity(0.0)
        self.hide()
        owner = self.parentWidget()
        if owner is not None and owner.isVisible():
            owner.raise_()
            owner.update()
            owner.repaint()
        event.accept()
        self.reject()


class _CourseSettings:
    """Display course values without editing shared or per-project preference drafts."""

    def __init__(self, window, dialog, selection, privacy, project_form):
        dialog.course = self
        self.window = window
        self.dialog = dialog
        self.active = False
        self.route_note = settings_note("", dialog)
        self.route_note.setObjectName("courseRoutePreview")
        self.project_form = project_form
        project_form.insertRow(project_form.getWidgetPosition(dialog.project)[0] + 1, self.route_note)
        self.preference_note = dialog.findChild(QLabel, "projectAnswerPreferenceNote")
        self.original_note = self.preference_note.text()
        self.rows = []
        self.targets = {}
        defaults, project = dialog.course_forms
        self.inapplicable = [
            (selection, dialog.findChild(QWidget, "materialStrategyHelp")),
            (defaults, defaults.itemAt(0, QFormLayout.ItemRole.SpanningRole).widget()),
            (defaults, dialog.findChild(QWidget, "answerExpressionHelp")),
            (defaults, dialog.strict_unverified_personal_facts),
            (project, project.itemAt(project.rowCount() - 1, QFormLayout.ItemRole.SpanningRole).widget()),
        ]
        # The substitute fields are never read by draft detection, validation or save.
        # This also preserves edits made before temporarily switching to the course.
        for form, field, original in (
            (selection, "answer_material_strategy", dialog.answer_material_strategy),
            (privacy, "web_research_enabled", dialog.web_research_enabled),
            (defaults, "answer_detail_level", dialog.answer_detail_level),
            (defaults, "answer_tone", dialog.answer_tone),
            (defaults, "answer_structure", dialog.answer_structure),
            (defaults, "answer_oral_duration", dialog.answer_oral_duration),
            (project, "project_detail_level", dialog.project_answer_overrides["detail_level"]),
            (project, "project_structure", dialog.project_answer_overrides["structure"]),
            (project, "answer_project_code_language", dialog.answer_project_code_language),
        ):
            position = form.getWidgetPosition(original)[0]
            if field == "web_research_enabled":
                display = RecommendedCheckBox("允许按需搜索公开资料（课程已关闭）")
                form.insertRow(position + 1, display)
            else:
                display = SettingsComboBox(dialog)
                display.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                display.setMinimumContentsLength(6)
                label = form.labelForField(original).text()
                if field == "answer_material_strategy":
                    display.addItem("教材方法", "broad")
                    display.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("教材方法") + 48)
                display.setAccessibleName(label)
                form.insertRow(position + 1, label, display)
                form.labelForField(display).setContentsMargins(0, 0, 6, 0)
                form.labelForField(display).setEnabled(False)
            display.setObjectName("course_" + field)
            display.setToolTip("课程口试采用教材方法，按题型组织回答。切回其他项目后恢复原设置。")
            display.setEnabled(False)
            form.setRowVisible(display, False)
            self.rows.append((form, original, display))
            self.targets[field] = display
        self.targets["strict_unverified_personal_facts"] = None
        self.locked = frozenset((dialog.strict_unverified_personal_facts, dialog.answer_custom_code_language,
                                 *(item for _, item, _ in self.rows)))
        self.note = settings_note(
            "课程口试最多选 12 条教材方法，关闭公开搜索。切回其他项目后恢复原设置。",
            dialog,
        )
        self.note.setObjectName("courseModeHelp")
        self.selection = selection
        selection.insertRow(selection.getWidgetPosition(self.targets["answer_material_strategy"])[0] + 1, self.note)
        selection.setRowVisible(self.note, False)
        dialog.project.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        dialog = self.dialog
        enabled = dialog.project.currentData() in self.window.course_projects
        if enabled != self.active:
            self.active = enabled
            for form, saved, display in self.rows:
                form.setRowVisible(saved, not enabled)
                form.setRowVisible(display, enabled)
            for form, widget in self.inapplicable:
                form.setRowVisible(widget, not enabled)
            self.preference_note.setText(
                "定义先给结论，计算先讲方法，证明先说条件。灰色选项不适用于课程口试。"
                if enabled else self.original_note)
            self.selection.setRowVisible(self.note, enabled)
            self.window._update_controls()
            if dialog.search.text():
                dialog.search.clear()
        self.refresh_routes()
        dialog.preflight_overview.refresh()
        dialog.answer_custom_code_language.setVisible(
            not enabled and dialog.answer_project_code_language.currentData() == "custom")

    def pending_order(self):
        current = self.window.settings
        pending = self.window.project_answer_order(current, self.dialog.project.currentData())
        return pending if pending is not current else None

    draft_warning = "请先保存或清空云服务中的模型或密钥草稿，再切换项目。"

    def route_draft_blocks_switch(self):
        routes = getattr(self, "routes", None)
        if (self.dialog.project.currentData() != self.window.settings.active_project_id
                and routes and routes.has_route_draft()):
            self.dialog.navigation.setCurrentRow(self.dialog.cloud_index)
            self.dialog.message.setText(self.draft_warning)
            return True
        return False

    @staticmethod
    def route_changes(before, after):
        if not after:
            return []
        from ..answer.service_profile import is_official_flash, _official_sol

        pairs = (("首选", before.answer_provider_profile, after.answer_provider_profile),
                 ("待命", before.backup_answer_provider_profile, after.backup_answer_provider_profile))
        if all(old == new for _, old, new in pairs):
            return []
        if not all(item and (_official_sol(item) or is_official_flash(item))
                   for _, old, new in pairs for item in (old, new)):
            return []

        def describe(item):
            model = "Flash" if is_official_flash(item) else "6.2 Sol"
            effort = item.get("reasoning_effort")
            label = {"low": "低", "medium": "中", "high": "高", "xhigh": "极高", "max": "最高",
                     "none": "关闭"}.get(effort, effort or ("关闭" if model == "Flash" else "默认"))
            tier = item.get("service_tier")
            speed = "、Fast" if tier == "priority" else ("、" + tier if tier else "")
            return f"{model}（思考{label}{speed}）"

        return [(role, describe(old), describe(new)) for role, old, new in pairs]

    @classmethod
    def route_text(cls, before, after):
        return "\n".join(f"保存后{role} {old}→{new}" for role, old, new in cls.route_changes(before, after))

    def refresh_routes(self):
        routes = getattr(self, "routes", None)
        pending = self.pending_order()
        text = self.route_text(self.window.settings, pending)
        if text and routes and routes.has_route_draft():
            text = self.draft_warning
        if text != self.route_note.text():
            self.route_note.setText(text)
        if self.project_form.isRowVisible(self.route_note) != bool(text):
            self.project_form.setRowVisible(self.route_note, bool(text))
        if routes:
            routes.preview_project(pending)
            if (self.dialog.message.toolTip() == self.draft_warning
                    and (not routes.has_route_draft()
                         or self.dialog.project.currentData() == self.window.settings.active_project_id)):
                self.dialog.message.setText(self.dialog.drafts._last_summary)
                self.dialog.drafts.refresh()

    @staticmethod
    def project_ids(registry, options):
        result = set()
        for key, _ in options:
            try:
                descriptor = registry.descriptor(key)
            except (OSError, ValueError, RecursionError):
                continue
            if descriptor and getattr(descriptor, "role", "") == "课程面试":
                result.add(key)
        return frozenset(result)


class SessionDesktop(QMainWindow):
    start_requested = Signal()
    automatic_start_requested = Signal()
    start_preparation_retry_requested = Signal()
    cloud_page_requested = Signal(object)
    end_requested = Signal()
    exit_requested = Signal()
    command_requested = Signal(dict)
    settings_opening = Signal()
    audio_devices_refresh_requested = Signal()
    settings_changed = Signal(AppSettings)
    capacity_profile_save_requested = Signal(AppSettings, object, object)
    settings_repair_requested = Signal(AppSettings, str)
    settings_write_cancelled = Signal()
    local_error = Signal(str)
    qwen_assets_changed = Signal()
    _pack_rechecked = Signal(object, str)
    _qwen_install_finished = Signal(object, str)
    _capture_sources_finished = Signal(object, str)

    def __init__(self, settings: AppSettings, project_options: tuple[tuple[str, str], ...] = ()):
        super().__init__()
        self.settings = deepcopy(settings)
        self.project_options = project_options
        self.course_projects = frozenset()
        self.unavailable_projects: tuple[str, ...] = ()
        self.settings_repair_hash = ""
        self._pending_project_save = None
        self._settings_write_wait: str | None = None
        self._settings_write_active = False
        self._settings_save_dialog: _SettingsDialog | None = None
        self._project_read: Future[tuple[object, Exception | None]] | None = None
        self._pack_rechecked.connect(self._finish_project_save, Qt.ConnectionType.QueuedConnection)
        self._qwen_install = None
        self.release_qwen_before_delete = None
        self._qwen_install_finished.connect(self._finish_qwen_install, Qt.ConnectionType.QueuedConnection)
        self._devices = {"microphone": None, "loopback": None}
        self._audio_inventory = None
        self.preflight_checks = PreflightChecks(self)
        self._phase, self._session_id = "stopped", ""
        # Current diagnostic scene. Runtime rotates this across END -> START.
        self._diagnostic_scene_token: str | None = None
        # Keep a bounded fence for scene tokens retired during END -> START.
        # Late empty-session previews carrying one of these tokens must never
        # reopen a parked diagnostic window from the previous scene.
        self._retired_diagnostic_scene_tokens: deque[str] = deque(maxlen=8)
        self._diagnostic_session_id = ""
        self._transcript_exit_deferred = False
        self._start_preparation = "idle"
        self._start_preparation_detail = ""
        self._audio_probe_locked = False
        self._exit_pending = False
        self._end_confirming = ""
        self._exit_confirming = False
        self._batch_answer_display = False
        self._answer_display_pending = False
        self._sections: dict[str, str] = {}
        self._last_complete: dict | None = None
        self._live = {"question": "", "raw_text": "", "complete": False}
        self._reading_layout_before_answer: str | None = None
        self._pending_manual: tuple[str, set[QLineEdit]] | None = None
        self._confirmed_topic_id = ""
        self._pending_topic: tuple[str, str] | None = None
        self._transcripts: deque[_TranscriptFragment] = deque(maxlen=TRANSCRIPT_DISPLAY_SOURCE_LIMIT)
        self._transcript_preview: dict[str, tuple[str, str]] = {}
        self._transcript_preview_start: int | None = 0
        self._pending_interviewer_text = False
        self._interviewer_paused = False
        self._candidate_muted = False
        self._interviewer_pause_pending: bool | None = None
        self._interviewer_pause_request_id = ""
        self._candidate_gap_suspended = False
        self._candidate_capture_quality_warning = False
        self._candidate_capture_open = False
        self._candidate_mute_pending: bool | None = None
        self._pending_screenshots = ()
        self._pending_screenshot_capture = None
        self._screenshot_dialog: QDialog | None = None
        self._capture_preview = None
        self._capture_sources_request = None
        self._capture_sources_finished.connect(self._finish_capture_source_read, Qt.ConnectionType.QueuedConnection)
        self._capacity_dialog = None
        self._sources_dialog: AnswerSourcesDialog | None = None
        self._source_read: Future[tuple[object, Exception | None]] | None = None
        self.material_paths = None
        self.build_identity = None
        self._replace_on_delta, self._allow_close = True, False
        self._dialog: QDialog | None = None
        # Park a hidden settings dialog separately from the live handle.  This
        # preserves the closed-state contract while allowing native surface
        # reuse on the next open.
        self._settings_reusable_dialog: QDialog | None = None
        # A settings surface can remain in the Windows compositor for one
        # frame after QDialog emits ``finished``.  Keep a monotonically
        # increasing close generation so queued owner repaints from an older
        # dialog cannot affect a newly opened settings page.
        self._settings_close_generation = 0
        self._opening_settings = False
        self._data_dialog = None
        self._data_dialog_refused = False
        self._materials_dialog = None
        self._local_data_stop_requested = Event()
        self._audio_buffer_job = None
        self._gte_operation: Future | None = None
        self._qwen_operation: Future | None = None
        self.gte_preparation = None
        self._initial_geometry_pending = True
        self._geometry_connection = None
        self._work_area = None
        self._compact_window = False
        self._short_transcript = False
        self._inputs_pinned = False
        self.setWindowTitle(f"{APP_DISPLAY_NAME} {DISPLAY_VERSION}")
        # Windows Qt caches per-script font fallbacks for an English family.
        # Start with one pair to keep native controls and the answer consistent.
        self._desktop_fonts = (settings.desktop_chinese_font, settings.desktop_english_font)
        self.setStyleSheet(desktop_stylesheet(settings.desktop_color_scheme, *self._desktop_fonts,
                                             settings.desktop_ui_font_size))
        app = QApplication.instance()
        app.setQuitOnLastWindowClosed(False)
        app.screenAdded.connect(self._capture_displays_changed)
        app.screenRemoved.connect(self._capture_displays_changed)
        app.primaryScreenChanged.connect(self._capture_displays_changed)
        self._capture = install_capture_protection(app, enabled=settings.exclude_from_capture)

        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        self._window_layout = outer
        session_body = scroll_dialog_body(outer)
        self._session_scroll = outer.itemAt(0).widget()
        session_body.setObjectName("desktopSessionBody")
        layout = ReadableColumn(session_body)
        layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout = layout
        self._normal_reading_spacing = 4
        outer.setSpacing(4)
        self._style_session_body()
        # Keep the previous caption widths out of QMainWindow's resize limit.
        # resizeEvent then has a chance to shorten labels and relocate balance.
        header_bar = QWidget()
        header_bar.setMinimumWidth(276)  # Compact actions plus a two-character status.
        header_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header = QHBoxLayout(header_bar)
        header.setContentsMargins(0, 0, 0, 0)
        self._session_header = header
        self.phase_label = QLabel("待开始")
        self._phase_text = self.phase_label.text()
        self._material_strategy_downgraded = False
        self.phase_label.setObjectName("sessionStatus")
        self.phase_label.setTextFormat(Qt.TextFormat.PlainText)
        self.phase_label.setWordWrap(True)
        self.phase_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.phase_label, 1)
        self._settings_saved_notice = QLabel("设置已保存")
        self._settings_saved_notice.setObjectName("settingsSavedNotice")
        self._settings_saved_notice.setProperty("state", "success")
        self._settings_saved_notice.setAccessibleName("设置已保存")
        self._settings_saved_notice.setToolTip("设置已保存")
        self._settings_saved_notice.hide()
        header.addWidget(self._settings_saved_notice)
        self._settings_saved_timer = QTimer(self)
        self._settings_saved_timer.setSingleShot(True)
        self._settings_saved_timer.timeout.connect(self._hide_settings_saved_notice)
        self._compact_controls = QPushButton("更多")
        self._compact_controls.setCheckable(True)
        self._compact_controls.setAccessibleName("展开或收起本场操作")
        self._compact_controls.toggled.connect(self._toggle_compact_controls)
        self._compact_controls.hide()
        header.addWidget(self._compact_controls)
        audio_controls = ActionRows(fill_width=True, balance=True)
        self._audio_controls = audio_controls
        layout.addLayout(audio_controls)
        self.candidate_checkbox = QCheckBox("桌面显示本人转写")
        self.candidate_checkbox.setToolTip("只改变桌面显示。手机 A 的转写显示在「阅读与外观」中单独设置。")
        self.candidate_checkbox.setChecked(settings.show_candidate_transcript)
        self.candidate_checkbox.toggled.connect(self._candidate_changed)
        audio_controls.addWidget(self.candidate_checkbox)
        self.pause_interviewer = QPushButton("暂停面试官收音")
        self.pause_interviewer.clicked.connect(
            lambda: self._command("set_interviewer_paused", paused=not self._interviewer_paused))
        audio_controls.addWidget(self.pause_interviewer)
        self.candidate_mute = QPushButton("暂停本人识别")
        self.candidate_mute.setToolTip("暂停时保留已打开的设备，停止上传本人语音。若要关闭设备，请在会前选「关闭本人收音」。")
        self.candidate_mute.clicked.connect(
            lambda: self._command("set_candidate_muted", muted=not self._candidate_muted))
        audio_controls.addWidget(self.candidate_mute)
        self.leave_answer_mode = QPushButton("退出只看答案")
        self.leave_answer_mode.clicked.connect(self._leave_answer_mode)
        self.deepseek_balance = QPushButton("DeepSeek 余额")
        self.deepseek_balance.setAccessibleName("查询 DeepSeek 余额")
        self.deepseek_balance.setToolTip("直接查询 DeepSeek 账户余额，无需发送答题请求。")
        self.deepseek_balance.clicked.connect(lambda: self._command("deepseek_balance"))
        self.deepseek_balance.hide()
        header.addWidget(self.deepseek_balance)
        phone_button = QPushButton("手机连接")
        phone_button.setObjectName("sessionPhoneConnection")
        phone_button.setAccessibleName(phone_button.text())
        phone_button.clicked.connect(lambda: self._command("phone_connection"))
        header.addWidget(phone_button)
        settings_button = QPushButton("设置")
        settings_button.clicked.connect(self.open_settings)
        diagnostics_button = QPushButton("诊断")
        diagnostics_button.clicked.connect(lambda: self._command("diagnostic"))
        header.addWidget(diagnostics_button)
        header.addWidget(settings_button)
        outer.insertWidget(0, header_bar)
        self.qwen_opening_progress = QProgressBar()
        self.qwen_opening_progress.setAccessibleName("开场索引进度")
        self.qwen_opening_progress.setProperty("qwenPreparation", True)
        self.qwen_opening_progress.setTextVisible(False)
        self.qwen_opening_progress.hide()
        outer.insertWidget(1, self.qwen_opening_progress)
        usage = QHBoxLayout()
        self.cloud_usage = QLabel()
        self.cloud_usage.setWordWrap(True)
        self.cloud_usage.hide()
        self.cloud_account = QPushButton("本场用量")
        self.cloud_account.clicked.connect(lambda: self._command("cloud_credentials"))
        self.cloud_account.hide()
        self.allow_research = QPushButton("允许下一次研究")
        self.allow_research.clicked.connect(lambda: self._command("cloud_usage_allow_research"))
        self.allow_research.hide()
        usage.addWidget(self.cloud_usage, 1)
        usage.addWidget(self.cloud_account)
        self.audio_activity = QLabel()
        self.audio_activity.setTextFormat(Qt.TextFormat.PlainText)
        self.audio_activity.setWordWrap(True)
        self.audio_activity.hide()
        self._audio_lanes: dict[str, str] = {}
        self._audio_gap_notices: dict[str, str] = {}
        # Retain only timings, never audio or transcripts, across scenes in this window.
        self._recent_audio_recovery_ms: deque[int] = deque(maxlen=20)
        self._temporary_loopback_name = ""
        self._candidate_suspension_reason = ""
        audio_feedback = QHBoxLayout()
        audio_feedback.addWidget(self.audio_activity, 1)
        self.candidate_audio_status = QLabel()
        self.candidate_audio_status.setWordWrap(True)
        self.candidate_audio_status.setToolTip(
            "隐藏本人转写只影响桌面。暂停本人识别会保留已打开的设备，并将本人发言移出答题上下文。")
        self.candidate_audio_status.hide()
        audio_feedback.addWidget(self.candidate_audio_status, 1)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.error_label.setProperty("state", "danger")
        self.error_label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.error_label.customContextMenuRequested.connect(self._show_error_actions)
        self.error_label.hide()
        layout.addWidget(self.error_label)
        self.audio_device_offer = QLabel()
        self.audio_device_offer.setTextFormat(Qt.TextFormat.PlainText)
        self.audio_device_offer.setWordWrap(True)
        self.audio_device_offer.hide()
        layout.addWidget(self.audio_device_offer)
        self.audio_recovery_warning = QLabel()
        self.audio_recovery_warning.setProperty("state", "warning")
        self.audio_recovery_warning.setWordWrap(True)
        self.audio_recovery_warning.hide()
        self._audio_warning_deadlines: dict[str, int] = {}
        self._audio_warning_timer = QTimer(self.audio_recovery_warning)
        self._audio_warning_timer.setSingleShot(True)
        self._audio_warning_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._audio_warning_timer.timeout.connect(self._refresh_audio_warning)
        layout.addWidget(self.audio_recovery_warning)
        self.summary_warning = QLabel()
        self.summary_warning.setProperty("state", "warning")
        self.summary_warning.setWordWrap(True)
        self.summary_warning.hide()
        self._summary_timer = QTimer(self.summary_warning)
        self._summary_timer.setSingleShot(True)
        self._summary_timer.timeout.connect(self._dismiss_summary_warning)
        layout.addWidget(self.summary_warning)
        self.answer_latency = QLabel()
        self.answer_latency.setWordWrap(True)
        self.answer_latency.hide()
        self._show_latency = False
        self._transcript_export_path = ""
        self._transcript_export_pending = False
        self._transcript_once_active = False
        self._last_latency: dict[str, int] | None = None
        audio_feedback.addWidget(self.answer_latency)

        self.capture_button, self.capture_status = add_capture_protection_controls(self, compact=True)
        self.capture_button.toggled.connect(self._capture_changed)
        self.session_details = QPushButton("状态详情")
        self.session_details.setCheckable(True)
        self.session_details.setToolTip("查看收音状态、本人语音用途和本场云用量")
        self.fold_transcript = QPushButton("收起转写")
        self.fold_transcript.setCheckable(True)
        self.fold_transcript.toggled.connect(self._fold_transcript)
        self.capture_status.hide()  # The compact button carries the readback and its details.
        for widget in (self.session_details, self.fold_transcript, self.leave_answer_mode, self.capture_button):
            audio_controls.addWidget(widget)
        details = QWidget()
        details_layout = ReadableColumn(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addLayout(audio_feedback)
        details_layout.addLayout(usage)
        details.hide()
        self.session_details.toggled.connect(details.setVisible)
        layout.addWidget(details)
        layout.addWidget(self.allow_research, alignment=Qt.AlignmentFlag.AlignLeft)
        self.question_edit, self.hint_edit = _SubmissionEdit(), _SubmissionEdit()
        self._transferred_question = ""
        self.manual_question_source = QLabel()
        self.manual_question_source.setProperty("muted", True)
        self.manual_question_source.hide()
        self.question_edit.textChanged.connect(self._show_manual_question_source)
        self.copy_last_question = QPushButton("填入面试官最后一段")
        self.copy_last_question.setAccessibleName(self.copy_last_question.text())
        self.copy_last_question.setToolTip("只填入面试官最近一段已确认的原文，不自动提交。")
        self.copy_last_question.clicked.connect(self._fill_last_question)
        inputs = self._question_inputs = _ReadingOptions(session_body)
        for caption, edit, placeholder, share in (
                ("手动问题", self.question_edit, "", 2),
                ("提示", self.hint_edit, "可选，仅辅助本题", 2)):
            field = QWidget(inputs)
            row = QHBoxLayout(field)
            row.setContentsMargins(0, 0, 0, 0)
            label = QLabel(caption)
            label.setBuddy(edit)
            row.addWidget(label)
            edit.setPlaceholderText(placeholder)
            edit.setMinimumWidth(64)
            edit.setMaxLength(8192 if edit is self.question_edit else 2048)
            edit.textChanged.connect(lambda _text, field=edit: self._manual_field_changed(field))
            row.addWidget(edit, 1)
            if edit is self.hint_edit:
                row.addWidget(self.copy_last_question)
            inputs.columns.addWidget(field, share)
        layout.addWidget(inputs)
        self.question_edit.returnPressed.connect(self._submit_question_on_return)
        self.hint_edit.returnPressed.connect(self._submit_question_on_return)
        layout.addWidget(self.manual_question_source)
        self.topic_layout = QGridLayout()
        self.topic_strip = QHBoxLayout()
        self.topic_strip.addLayout(self.topic_layout, 1)
        self.topic_group = QButtonGroup(self)
        layout.addLayout(self.topic_strip)
        self.topic_status = QLabel()
        self.topic_status.setTextFormat(Qt.TextFormat.PlainText)
        self.topic_status.setWordWrap(True)
        self.topic_status.hide()
        layout.addWidget(self.topic_status)
        self.automatic_topic = QLabel()
        self.automatic_topic.setTextFormat(Qt.TextFormat.PlainText)
        self.automatic_topic.setWordWrap(True)
        self.automatic_topic.hide()
        layout.addWidget(self.automatic_topic)
        self._question_panel = QWidget()
        self._question_panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        question_row = QHBoxLayout(self._question_panel)
        self._question_row = question_row
        question_row.setContentsMargins(0, 0, 0, 0)
        self.question_label = _CurrentQuestion()
        self.question_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        question_row.addWidget(self.question_label, 1)
        self.expand_question = self.question_label.expand
        question_row.addWidget(self.expand_question)
        self._answer_navigation = QWidget()
        answer_navigation = QVBoxLayout(self._answer_navigation)
        answer_navigation.setContentsMargins(0, 0, 0, 0)
        self._history_row = QHBoxLayout()
        self._history_row.setSpacing(6)
        answer_navigation.addLayout(self._history_row)
        self._reference_status = ""
        self.answer_outline = QPushButton("答案目录")
        self.answer_outline.setMenu(QMenu(self.answer_outline))
        self._outline_raw = None
        self.answer_outline.hide()
        self.image_voice_notice = QLabel()
        self.image_voice_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.image_voice_notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.image_voice_notice.setWordWrap(True)
        self.image_voice_notice.hide()
        layout.addWidget(self.image_voice_notice)
        self.history_label = QLabel("只读回看")
        self.history_combo = QComboBox()
        self.history_combo.addItem("最新", None)
        self.history_combo.setMinimumContentsLength(2)
        self.history_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.history_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.history_combo.setAccessibleName("只读回看，选择历史问题")
        self.latest_answer = QPushButton("回到最新")
        self.latest_answer.clicked.connect(self._return_to_latest_answer)
        self.latest_answer.hide()
        self._history_row.addWidget(self.history_label)
        self._history_row.addWidget(self.history_combo, 1)
        self._history_row.addWidget(self.latest_answer)
        self._history_row.addWidget(self.answer_outline)
        layout.addWidget(self._question_panel)
        layout.addWidget(self._answer_navigation)
        self.answer_view, self.transcript_view = AnswerDocumentView(), _TranscriptView()
        self.answer_view.setObjectName("sessionAnswer")
        self.answer_view.extend_context_menu = self._add_answer_reference_actions
        self.transcript_view.setObjectName("sessionTranscript")
        self.answer_view.setPlaceholderText("等待答案")
        self.history_combo.currentIndexChanged.connect(lambda index: self._show_answer(reset_scroll=True))
        self.transcript_view.setPlaceholderText("这里按发言顺序显示转写")
        self.answer_view.setMinimumHeight(120)
        self.answer_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self._reading_splitter = _ReadingSplitter(Qt.Orientation.Vertical)
        self._reading_splitter.setObjectName("readingSplitter")
        self._reading_splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self._reading_splitter.setChildrenCollapsible(False)
        self._divider_width = self._reading_splitter.handleWidth()
        self._reading_splitter.addWidget(self.transcript_view)
        self._reading_splitter.addWidget(self.answer_view)
        self._reading_splitter.handle(1).setToolTip("拖动调整转写与答案的高度，自动记住比例")
        self._reading_splitter.splitterMoved.connect(self._remember_reading_ratio)
        self._answer_percent: int | None = None
        self._reading_splitter.height_changed.connect(self._apply_reading_ratio)
        self._transcript_anchor: int | None = None
        self.return_to_latest_transcript = QPushButton("返回最新转写")
        self.return_to_latest_transcript.setAccessibleName(self.return_to_latest_transcript.text())
        self.return_to_latest_transcript.hide()
        self.return_to_latest_transcript.clicked.connect(self._return_to_latest_transcript)
        self.transcript_view.verticalScrollBar().valueChanged.connect(self._remember_transcript_scroll)
        self.transcript_view.reflowed.connect(self._follow_after_reflow)
        question_row.addWidget(self.return_to_latest_transcript)
        layout.addWidget(self._reading_splitter, 1)
        self.expand_question.toggled.connect(lambda: self._update_transcript_visibility())
        # The six-button grid must not impose its one-row width on the window
        # before resizeEvent has a chance to wrap it.
        footer = QWidget()
        footer.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._action_layout = QGridLayout(footer)
        self._action_layout.setContentsMargins(0, 0, 0, 0)
        self.buttons: dict[str, QPushButton] = {
            "手机连接": phone_button, "诊断": diagnostics_button, "设置": settings_button,
        }
        actions = (("开始本场", self.request_start),
                   ("取消回答（Esc）", lambda: self._command("cancel_answer")),
                   ("截屏", self._take_screenshot), ("待发截图", self._open_screenshot_queue),
                   ("结束本场", self._confirm_end), ("完全退出", self._confirm_exit))
        self._action_columns = len(actions)
        for column, (label, action) in enumerate(actions):
            button = QPushButton(label)
            button.setAccessibleName(label)
            if column == 0:
                button.setProperty("primary", True)
            elif label == "结束本场":
                button.setObjectName("endSession")
                button.setToolTip("结束本场，保留助手窗口")
            elif label == "完全退出":
                button.setToolTip("关闭全部窗口并退出助手")
            button.clicked.connect(action)
            self._action_layout.addWidget(button, 0, column)
            self.buttons[label] = button
        self._footer_actions = tuple(self.buttons[label] for label, _ in actions)
        # Keep the destructive confirmation in the already visible, protected
        # client area. No extra HWND, nested event loop or disabled parent.
        self._end_bar = QWidget(central)
        self._end_bar.setObjectName("confirmEndSession")
        confirmation = QVBoxLayout(self._end_bar)
        confirmation.setContentsMargins(0, 0, 0, 0)
        confirmation.setSpacing(4)
        self._end_detail = QLabel()
        self._end_detail.setProperty("state", "warning")
        self._end_detail.setWordWrap(True)
        self._end_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        confirmation.addWidget(self._end_detail)
        self._end_actions = QHBoxLayout()
        self._end_actions.addStretch(1)
        self._end_yes = self._end_no = None
        confirmation.addLayout(self._end_actions)
        self._end_bar.hide()
        # Full exit uses the already protected client area.  A second native
        # QMessageBox can be rejected by the capture-protection admission
        # check, which previously made the button appear to do nothing.
        self._exit_bar = QWidget(central)
        self._exit_bar.setObjectName("confirmFullExitBar")
        exit_confirmation = QVBoxLayout(self._exit_bar)
        exit_confirmation.setContentsMargins(0, 0, 0, 0)
        exit_confirmation.setSpacing(4)
        self._exit_detail = QLabel("确认完全退出面试助手吗？")
        self._exit_detail.setProperty("state", "warning")
        self._exit_detail.setWordWrap(True)
        self._exit_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        exit_confirmation.addWidget(self._exit_detail)
        self._exit_actions = QHBoxLayout()
        self._exit_actions.addStretch(1)
        self._exit_yes = QPushButton("完全退出", self._exit_bar)
        self._exit_yes.setObjectName("confirmExitAction")
        self._exit_yes.clicked.connect(self._accept_exit)
        self._exit_no = QPushButton("取消", self._exit_bar)
        self._exit_no.setAccessibleName("取消完全退出")
        self._exit_no.clicked.connect(self._dismiss_exit)
        self._exit_actions.addWidget(self._exit_yes)
        self._exit_actions.addWidget(self._exit_no)
        exit_confirmation.addLayout(self._exit_actions)
        self._exit_bar.hide()
        outer.addWidget(self._end_bar)
        outer.addWidget(self._exit_bar)
        outer.addWidget(footer)
        self.cancel_shortcut = QShortcut(Qt.Key.Key_Escape, self)
        self.cancel_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.cancel_shortcut.setAutoRepeat(False)
        self.cancel_shortcut.activated.connect(self._escape_session_action)
        # F11 uses a borderless maximized work area. The native title bar is
        # hidden, while Windows still reserves the taskbar area. It
        # deliberately does not use Qt's showFullScreen(), which covers the
        # taskbar.
        self.fullscreen_shortcut = QShortcut(Qt.Key.Key_F11, self)
        self.fullscreen_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.fullscreen_shortcut.setAutoRepeat(False)
        self.fullscreen_shortcut.activated.connect(self._toggle_fullscreen)
        self._fullscreen_restore_maximized = False
        self._fullscreen_restore_geometry = QRect()
        self._f11_work_area_maximized = False
        self._window_shortcuts = WindowShortcuts(
            self, transfer=self.copy_last_question.click, submit=self._submit_question,
            latest=self._return_to_latest_answer)
        self._apply_window_shortcuts()
        self.tray = QSystemTrayIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon), self)
        menu = QMenu(self)
        menu.addAction("显示窗口", self._show_window)
        # The tray menu is an explicit exit gesture.  It must remain usable
        # while the main window or a protected confirmation surface is stuck,
        # so it bypasses the confirmation popup and enters the normal guarded
        # shutdown path directly.
        menu.addAction("完全退出", self._tray_exit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        self._capture_retry = QTimer(self)
        self._capture_retry.setSingleShot(True)
        self._capture_retry.timeout.connect(self._retry_blocked_window)
        self._capture.statusChanged.connect(self._schedule_capture_retry)
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()
        self._apply_reading()
        self._update_controls()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        if self._initial_geometry_pending:
            self._initial_geometry_pending = False
            self._fit_transcript()
            storage = self._geometry_storage()
            if storage:
                # Older proportions were chosen for a folded transcript. Retire only that
                # preference once, leaving the window bounds and later manual drags intact.
                if storage.value("readingLayoutVersion", 0, type=int) < 2:
                    storage.remove("answerPercent")
                    storage.setValue("readingLayoutVersion", 2)
                saved = storage.value("answerPercent", 0, type=int)
                self._answer_percent = saved if 1 <= saved <= 99 else None
            self._apply_reading_ratio()
            self._requested_window_bounds = storage.value("mainWindow", QRect(), type=QRect) if storage else QRect()
            screen = QApplication.screenAt(self._requested_window_bounds.center()) if self._requested_window_bounds.isValid() else None
            initial_screen = screen or self.screen() or QApplication.primaryScreen()
            available = _screen_area(initial_screen) or owner_available_geometry(self)
            if available is not None:
                self._fit_initial_geometry(available)
            if initial_screen is not None and isValid(initial_screen):
                self._geometry_connection = connect_qt(
                    initial_screen, "availableGeometryChanged(QRect)", self._fit_changed_screen)
            connect_qt(self.windowHandle(), "screenChanged(QScreen*)", self._follow_geometry_screen)
        super().showEvent(event)

    def _geometry_storage(self) -> QSettings | None:
        directory = getattr(self.material_paths, "config", None)
        return QSettings(str(directory / "desktop-window.ini"), QSettings.Format.IniFormat) if directory else None

    def _apply_window_shortcuts(self) -> None:
        from ..window_shortcut_preferences import normalize_window_shortcuts

        keys = normalize_window_shortcuts(self.settings.window_shortcuts)
        self._window_shortcuts.apply(keys)
        binding = keys["submit"]
        self._submit_on_return = binding in {"Return", "Off"}
        key = "Enter" if self._submit_on_return else binding.replace("Return", "Enter")
        self.question_edit.setPlaceholderText(f"输入问题，按 {key} 发送")
        self.hint_edit.setToolTip(f"提示可留空。按 {key} 发送问题和提示。")

    def _submit_question_on_return(self) -> None:
        if self._submit_on_return:
            self._submit_question()

    def _follow_geometry_screen(self, screen) -> None:
        # The old QScreen may already have been destroyed during hot unplug.
        # Disconnect by handle and keep the last geometry until an output returns.
        if self._geometry_connection:
            QObject.disconnect(self._geometry_connection)
            self._geometry_connection = None
        if screen is None or not isValid(screen):
            return
        self._geometry_connection = connect_qt(
            screen, "availableGeometryChanged(QRect)", self._fit_changed_screen)
        self._fit_changed_screen(_screen_area(screen))

    def _fit_changed_screen(self, available) -> None:
        if not isinstance(available, QRect) or not available.isValid():
            return
        self._work_area = QRect(available)
        # Screen and DPI notifications can share a native state change.
        QTimer.singleShot(0, self, self._refit_current_screen)

    def _refit_current_screen(self) -> None:
        if self.isMaximized() or self.isFullScreen() or self.isMinimized():
            self._layout_session_window(self.size())
            return
        self._requested_window_bounds = self._normal_window_bounds()
        self._fit_initial_geometry(self._work_area)

    def _normal_window_bounds(self) -> QRect:
        margins = self.windowHandle().frameMargins()
        return self.normalGeometry().translated(-margins.left(), -margins.top())

    def _clamp_window_to_work_area(self) -> None:
        """Shrink only when a relaid-out status row exceeds the work area."""
        if (self._work_area is None or self.isMaximized() or self.isFullScreen()
                or self.isMinimized() or self.windowHandle() is None):
            return
        limit = work_area_client_limit(self, self._work_area, percent=100)
        current = self.size()
        fitted = current.boundedTo(limit)
        if fitted != current:
            self.resize(fitted)
        keep_window_in_work_area(self, self._work_area)

    def _fit_initial_geometry(self, available) -> None:
        self._work_area = available
        if self.isMaximized() or self.isFullScreen() or self.isMinimized():
            self._layout_session_window(self.size())
            return
        stored = getattr(self, "_requested_window_bounds", QRect())
        limit = work_area_client_limit(self, available, percent=100)
        preferred = ((min(max(480, stored.width()), limit.width()), min(max(300, stored.height()), limit.height()))
                     if stored.isValid() else (min(1080, limit.width()), min(760, limit.height())))
        self._layout_session_window(QSize(*preferred))
        # Moved rows can lower the minimum width, e.g. when switching to a
        # portrait monitor. Apply it before Qt clamps the requested resize.
        self._question_row.activate()
        self._window_layout.activate()
        fit_window_to_work_area(self, available, preferred, constrain_size=False, percent=100)
        if stored.isValid():
            frame = self.frameGeometry()
            x = max(available.left(), min(stored.x(), available.right() - frame.width() + 1))
            y = max(available.top(), min(stored.y(), available.bottom() - frame.height() + 1))
            self.move(x, y)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        super().resizeEvent(event)
        if self._work_area is not None:
            # Windows can deliver the maximized size while both QWidget and
            # QWindow still report Normal. Reflow now, constrain only after
            # the native state and restore position have reached Qt.
            self._layout_session_window(event.size())
        self._layout_topic_buttons()

    def _layout_session_window(self, size: QSize) -> None:
        compact = size.height() < 600 or size.width() < 620
        compact_changed = compact != self._compact_window
        if compact_changed:
            self._compact_window = compact
            self._set_compact_window(compact)
        pin_inputs = compact and size.width() >= 620 and size.height() >= 380
        pin_changed = pin_inputs != self._inputs_pinned
        if pin_changed:
            self._inputs_pinned = pin_inputs
            outer, body = self._window_layout, self._content_layout
            # Moving widgets implicitly leaves PySide wrappers for old
            # layout items alive after their underlying objects are gone.
            source = body if pin_inputs else outer
            source.removeWidget(self._question_inputs)
            if pin_inputs:
                outer.insertWidget(outer.indexOf(self._question_panel), self._question_inputs)
            else:
                body.insertWidget(body.indexOf(self.manual_question_source), self._question_inputs)
            self._question_inputs.show()
            self._place_transcript_toggle()
        if compact_changed or pin_changed:
            # A short, wide window can keep frequently used reading controls visible.
            history_in_controls = compact and not pin_inputs
            self._update_start_button()
            captions = {"取消回答（Esc）": "Esc", "待发截图": "待发", "完全退出": "退出"}
            for label, caption in captions.items():
                button = self.buttons[label]
                button.setText(caption if history_in_controls else label)
                if not button.toolTip():
                    button.setToolTip(label)
            self._update_end_caption()
        short_transcript = size.height() < 330
        if short_transcript != self._short_transcript:
            self._short_transcript = short_transcript
            self._fit_transcript()
            self._update_transcript_visibility()
        if compact:
            self._session_scroll.setMaximumHeight(size.height() // 4)
        margins = self._window_layout.contentsMargins()
        width = size.width()
        width -= margins.left() + margins.right()
        transfer = self.copy_last_question
        # Keep typing space for both inputs before falling back to stacked fields.
        abbreviated = compact or width < transfer.fontMetrics().horizontalAdvance("问" * 32) + 92
        transfer.setText("填入末段" if abbreviated else transfer.accessibleName())
        actions = self._footer_actions
        spacing = self._action_layout.horizontalSpacing()
        row_width = sum(button.minimumSizeHint().width() for button in actions) + spacing * (len(actions) - 1)
        columns = len(actions) if row_width <= width else (len(actions) + 1) // 2
        if self._action_columns != columns:
            self._action_columns = columns
            for index, button in enumerate(actions):
                self._action_layout.removeWidget(button)
                self._action_layout.addWidget(button, index // columns, index % columns)
        self._fit_question_preview(size.height())
        self._update_answer_navigation_visibility(width)
        self._show_phase_text(self._phase_text, available_width=width)

    def _set_compact_window(self, compact: bool) -> None:
        outer, body = self._window_layout, self._content_layout
        # Keep the reading surfaces outside the scroller when controls fill a small window.
        widgets = (self._question_panel, self._answer_navigation, self._reading_splitter)
        states = [not widget.isHidden() for widget in (*widgets, self.history_label, self.history_combo,
                                                       self.return_to_latest_transcript)]
        if compact:
            # Release the old reading minima before reparenting. Qt can activate
            # the intermediate layout synchronously and grow a short window.
            self.answer_view.setMinimumHeight(0)
            self._fit_reading_minimum()
            self._session_scroll.setVisible(self._compact_controls.isChecked())
            for index, widget in enumerate(widgets):
                body.removeWidget(widget)
                outer.insertWidget(outer.indexOf(self._session_scroll) + 1 + index, widget,
                                   1 if widget is self._reading_splitter else 0)
        else:
            position = body.indexOf(self.image_voice_notice) + 1
            for index, widget in enumerate(widgets):
                outer.removeWidget(widget)
                body.insertWidget(body.count() if widget is self._reading_splitter else position + index, widget,
                                  1 if widget is self._reading_splitter else 0)
        for widget, visible in zip((*widgets, self.history_label, self.history_combo,
                                    self.return_to_latest_transcript), states, strict=True):
            widget.setVisible(visible)
        self._compact_controls.setVisible(compact)
        self._session_scroll.setVisible(not compact or self._compact_controls.isChecked())
        if not compact:
            self._session_scroll.setMaximumHeight(16777215)
        margin = 3 if compact else 9
        self._window_layout.setContentsMargins(margin, margin, margin, margin)
        self._window_layout.setSpacing(2 if compact else 4)
        self._session_header.setSpacing(2 if compact else -1)
        self._action_layout.setSpacing(2 if compact else -1)
        self.phase_label.setWordWrap(not compact)
        self.phase_label.setStyleSheet("padding: 3px 0;" if compact else "")
        self.answer_view.setMinimumHeight(0 if compact else 120)
        self._style_session_body()
        self._fit_transcript()
        phone = self.buttons["手机连接"]
        self._show_phone_caption(phone.accessibleName(), ready=phone.property("state") == "success")
        for button in (*self.buttons.values(), self._compact_controls, self.deepseek_balance,
                       self.copy_last_question):
            button.setStyleSheet("min-height: 26px; padding: 2px;" if compact else "")
        self.return_to_latest_transcript.setStyleSheet("min-height: 0px; padding: 0 2px;" if compact else "")
        self.return_to_latest_transcript.setText("最新转写" if compact else self.return_to_latest_transcript.accessibleName())
        self._settings_saved_notice.setStyleSheet(
            "font-size: 13px; font-weight: bold;" if compact else "")
        if compact:
            for button in (phone, self._compact_controls, self.buttons["设置"], self.buttons["诊断"]):
                button.setStyleSheet("min-height: 26px; padding: 2px 0;")
        self._session_header.removeWidget(self._settings_saved_notice)
        self._session_header.insertWidget(self._session_header.count() if compact else 1, self._settings_saved_notice)
        self._refresh_compact_controls_caption()
        self._update_transcript_visibility()
        self._update_answer_navigation_visibility()

    def _style_session_body(self) -> None:
        style = "QPushButton { min-height: 26px; padding: 2px 8px; }"
        if self._compact_window:
            style += "QTextBrowser#sessionAnswer, QPlainTextEdit#sessionTranscript { padding: 1px 5px; }"
        self.centralWidget().setStyleSheet(style)

    def _dismiss_summary_warning(self) -> None:
        self._summary_timer.stop()
        self.summary_warning.hide()
        self.summary_warning.clear()
        self._refresh_compact_controls_caption()

    def _dismiss_audio_warning(self, speaker: str | None = None) -> None:
        if speaker is None:
            self._audio_warning_deadlines.clear()
        elif self._audio_warning_deadlines.pop(speaker, None) is None:
            return
        self._refresh_audio_warning()

    def _refresh_audio_warning(self) -> None:
        # Expire the affected lane only. A delayed timeout from an earlier
        # warning cannot erase a newer recovery or extend the peer deadline.
        now = monotonic_ns()
        self._audio_warning_timer.stop()
        for speaker, deadline in tuple(self._audio_warning_deadlines.items()):
            if deadline <= now:
                del self._audio_warning_deadlines[speaker]
        if self._audio_warning_deadlines:
            roles = "、".join(role for key, role in (("interviewer", "面试官"), ("candidate", "本人"))
                             if key in self._audio_warning_deadlines)
            self.audio_recovery_warning.setText(f"{roles}收音已恢复，断续期间可能漏字。请核对转写。")
            self.audio_recovery_warning.show()
            remaining = min(self._audio_warning_deadlines.values()) - now
            self._audio_warning_timer.start((remaining + 999_999) // 1_000_000)
        else:
            self.audio_recovery_warning.hide()
            self.audio_recovery_warning.clear()
        self._refresh_compact_controls_caption()

    def _compact_notice(self):
        # isVisible() also depends on whether the compact controls are expanded.
        for label in (self.error_label, self.audio_recovery_warning, self.summary_warning):
            if not label.isHidden():
                return label
        return None

    def _refresh_compact_controls_caption(self) -> None:
        if not self._compact_window:
            return
        notice = self._compact_notice()
        self._compact_controls.setText("提示" if notice is not None else "更多")
        self._compact_controls.setToolTip(notice.text() if notice is not None else "显示场内操作和状态")
        if notice is not None and self._compact_controls.isChecked():
            # Wait for word wrapping and scroll ranges to reflect the new text.
            QTimer.singleShot(0, self, self._reveal_compact_notice)

    def _reveal_compact_notice(self) -> None:
        if self._compact_window and self._compact_controls.isChecked() and self.isVisible():
            notice = self._compact_notice()
            if notice is not None:
                self._session_scroll.ensureWidgetVisible(notice, 0, 0)

    def _toggle_compact_controls(self, shown: bool) -> None:
        self._session_scroll.setVisible(shown)
        self._place_transcript_toggle()
        self._update_answer_navigation_visibility()
        self._update_transcript_visibility()
        if shown and (notice := self._compact_notice()) is not None:
            self._session_scroll.ensureWidgetVisible(notice, 0, 0)

    def _place_transcript_toggle(self) -> None:
        # A short, wide window hides the toolbar behind More but keeps its reading controls pinned.
        pinned = self._inputs_pinned and not self._compact_controls.isChecked()
        button = self.fold_transcript
        if pinned == (self._question_row.indexOf(button) >= 0):
            return
        if pinned:
            self._audio_controls.removeWidget(button)
            self._question_row.addWidget(button)
        else:
            self._question_row.removeWidget(button)
            self._audio_controls.insert_after(self.session_details, button)
        button.setVisible(self.settings.reading_layout != "answer")

    def _show_phone_caption(self, text: str, *, ready: bool = False) -> None:
        button = self.buttons["手机连接"]
        button.setAccessibleName(text)
        button.setToolTip(text)
        state = "success" if ready else ""
        if button.property("state") != state:
            button.setProperty("state", state)
            button.style().unpolish(button)
            button.style().polish(button)
            button.updateGeometry()
            button.update()
        self._show_phase_text(self._phase_text)

    def _fit_session_header(self, available_width: int | None) -> int:
        # Measure current fonts and padding, never the previous phase caption.
        header = self._session_header
        if available_width is None:
            outer = self._window_layout.contentsMargins()
            available_width = self.centralWidget().width() - outer.left() - outer.right()
        phone = self.buttons["手机连接"]
        notice = self._settings_saved_notice
        phase = self.phase_label
        # At large font sizes the platform name can occupy almost half the row.
        # Reserve space for a readable status, the shortest useful phone and
        # save labels, and the two fixed buttons. Never abbreviate the provider.
        balance = self.deepseek_balance
        fixed = self.buttons["设置"].sizeHint().width() + self.buttons["诊断"].sizeHint().width()
        minimum = (phase.fontMetrics().horizontalAdvance("正在监听") + 2
                   + phone.fontMetrics().horizontalAdvance("服务就绪") + 24
                   + notice.fontMetrics().horizontalAdvance("已存")
                   + balance.sizeHint().width() + fixed + header.spacing() * 5)
        in_header = not self._compact_window and available_width >= minimum
        if in_header != (header.indexOf(balance) >= 0):
            visible = not balance.isHidden()
            if in_header:
                self._audio_controls.removeWidget(balance)
                header.insertWidget(header.indexOf(phone), balance)
            else:
                header.removeWidget(balance)
                self._audio_controls.insert_after(self.candidate_mute, balance)
            balance.setVisible(visible)
        margins = phase.contentsMargins()
        space = available_width - margins.left() - margins.right()
        for index in range(1, header.count()):
            widget = header.itemAt(index).widget()
            if not widget.isHidden():
                space -= header.spacing()
                if widget not in (phone, notice):
                    space -= widget.sizeHint().width()
        caption = phone.accessibleName()
        saved = notice.accessibleName()
        if self._compact_window:
            caption, saved = "手机", "已存"
        else:
            reserve = phase.fontMetrics().horizontalAdvance("正在监听") + 2
            metrics = phone.fontMetrics()
            padding = phone.sizeHint().width() - metrics.horizontalAdvance(phone.text())
            budget = space - reserve - padding
            if not notice.isHidden():
                if metrics.horizontalAdvance(caption) + notice.fontMetrics().horizontalAdvance(saved) > budget:
                    saved = "已存"
                budget -= notice.fontMetrics().horizontalAdvance(saved)
            if metrics.horizontalAdvance(caption) > budget:
                caption = "手机" if not phone.property("state") else "服务就绪"
        if phone.text() != caption:
            phone.setText(caption)
        if notice.text() != saved:
            notice.setText(saved)
        if not notice.isHidden():
            space -= notice.sizeHint().width()
        return max(0, space - phone.sizeHint().width())

    def _update_end_caption(self) -> None:
        button = self.buttons["结束本场"]
        label, short = ("复查清场", "复查") if button.property("cleanupRetry") else ("结束本场", "结束")
        button.setAccessibleName(label)
        button.setText(short if self._compact_window and not self._inputs_pinned else label)

    def set_start_preparation(self, state: str, detail: str | tuple = "") -> None:
        """Show local preparation without entering a session or locking settings."""
        labels = {"idle": "", "loading": "正在准备本地环境", "ready": "本地准备就绪，可以开始本场",
                  "failed": "本地准备失败，请重试"}
        if state not in labels:
            raise ValueError("unknown start preparation state")
        if isinstance(detail, tuple):
            from .index_setup_controls import preparation_label

            phase, done, total, remaining = detail
            self.qwen_opening_progress.setRange(0, total)
            self.qwen_opening_progress.setValue(done)
            self.qwen_opening_progress.setVisible(self._phase == "stopped")
            detail = preparation_label(phase, remaining, done, total)
        else:
            self.qwen_opening_progress.hide()
        self._start_preparation = state
        self._start_preparation_detail = detail.strip() or labels[state]
        if self._phase == "stopped" and not self._exit_pending:
            self._update_start_button()
            self._show_phase_text(self._phase_text)

    @property
    def transcript_exit_deferred(self) -> bool:
        return self._transcript_exit_deferred

    @transcript_exit_deferred.setter
    def transcript_exit_deferred(self, deferred: bool) -> None:
        self._transcript_exit_deferred = deferred
        self._update_start_button()

    def _update_start_button(self) -> None:
        idle = (self._phase == "stopped" and not self._exit_pending
                and not self.transcript_exit_deferred and not self._audio_probe_locked)
        preparation = self._start_preparation if idle else "idle"
        label, short = {"failed": ("重试准备", "重试"), "loading": ("准备中", "准备")}.get(
            preparation, ("开始本场", "开始"))
        button = self.buttons["开始本场"]
        button.setText(short if self._compact_window and not self._inputs_pinned else label)
        button.setAccessibleName(label)
        button.setToolTip(self._start_preparation_detail if preparation == "loading" else label)
        button.setEnabled(idle and not self._settings_write_active and preparation != "loading")

    def _show_phase_text(self, text: str, *, available_width: int | None = None) -> None:
        # Preserve the lifecycle message for resizing, leaving preparation and
        # returning from an audio probe. An explicit stop reason takes priority.
        self._phase_text = text
        state = None
        if (self._phase == "stopped" and text == "待开始" and self._start_preparation != "idle"
                and not self._audio_probe_locked and not self._exit_pending):
            text = self._start_preparation_detail
            state = {"ready": "success", "failed": "danger"}.get(self._start_preparation)
        elif self._phase == "listening":
            state = "warning" if self._interviewer_paused else "success"
        elif self._phase in {"recovering", "answer_truncated"}:
            state = "warning"
        elif self._phase in {"failed", "answer_failed"}:
            state = "danger"
        refresh_widget_property(self.phase_label, "state", state)
        if self._material_strategy_downgraded:
            text += " · 本场使用宽泛选材"
        self.phase_label.setToolTip(text)
        self.phase_label.setAccessibleName(text)
        space = self._fit_session_header(available_width)
        if self._compact_window:
            metrics = self.phase_label.fontMetrics()
            if metrics.horizontalAdvance(text) > space:
                short_labels = {
                    "待开始": "待机", "本地准备就绪，可以开始本场": "就绪", "正在准备本地环境": "准备",
                    "本地准备失败，请重试": "失败", "正在监听": "监听", "面试官收音已暂停": "暂停", "正在回答": "回答",
                    "正在准备": "准备", "正在准备答案": "准备", "正在回答图片": "看图",
                    "正在恢复": "恢复", "正在退出": "退出", "正在停止后台": "停止",
                    "正在会前试音": "试音", "回答已截断": "截断", "回答失败": "失败",
                    "本场运行中断": "中断", "本场启动失败": "失败", "本场清场未完成": "未清场",
                }
                text = short_labels.get(text.partition(" · ")[0], text)
                text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, space)
        self.phase_label.setText(text)
        self._window_layout.activate()
        # Also called inside resizeEvent, before WindowStateChange.
        QTimer.singleShot(0, self, self._clamp_window_to_work_area)

    def _fit_transcript(self) -> None:
        view = self.transcript_view
        folded = self.fold_transcript.isChecked()
        view.setMaximumHeight(16777215)
        view.fit_lines(1 if self._short_transcript else self.settings.transcript_lines)
        if folded:
            view.setMaximumHeight(view.minimumHeight())
        self._reading_splitter.setHandleWidth(1 if folded or self._short_transcript else self._divider_width)
        self._reading_splitter.handle(1).setEnabled(not folded)
        self._fit_reading_minimum()
        self._apply_reading_ratio()

    def _fit_reading_minimum(self) -> None:
        minimum = self.answer_view.minimumHeight()
        if not self.transcript_view.isHidden():
            # Avoid growing the whole window when the preferred four-line
            # minimum cannot coexist with the question, answer and controls.
            minimum += self.transcript_view.height_for_lines(1 if self._short_transcript else 2)
            minimum += self._reading_splitter.handleWidth()
        self._reading_splitter.setMinimumHeight(minimum)

    def _apply_reading_ratio(self) -> None:
        if self.transcript_view.isHidden():
            return
        splitter = self._reading_splitter
        percent = self._answer_percent
        available = splitter.height() - splitter.handleWidth()
        if available <= 0:
            return
        # A changing question or status row can resize the splitter without
        # resizing the window. Only an explicit drag replaces the line target.
        view = self.transcript_view
        answer = self.answer_view
        margins = answer.contentsMargins()
        reserve = max(answer.minimumHeight(), 2 * answer.fontMetrics().lineSpacing() + margins.top() + margins.bottom())
        limit = available - reserve
        rows = 1 if self._short_transcript else self.settings.transcript_lines
        while rows > 1 and view.height_for_lines(rows) > limit:
            rows -= 1
        minimum = view.height_for_lines(rows)
        view.setMinimumHeight(minimum)
        if self.fold_transcript.isChecked():
            view.setMaximumHeight(minimum)
            return
        if percent is None:
            height = view.height_for_lines(4)
            if self._compact_window:
                height = min(height, round(available * 0.35))
        else:
            height = round(available * (100 - percent) / 100)
        height = max(minimum, min(height, limit))
        splitter.setSizes([height, max(1, available - height)])

    def _remember_reading_ratio(self) -> None:
        transcript, answer = self._reading_splitter.sizes()
        if transcript and answer and self.transcript_view.isVisible() and not self.fold_transcript.isChecked():
            self._answer_percent = max(1, min(99, round(100 * answer / (transcript + answer))))
            if storage := self._geometry_storage():
                storage.setValue("readingLayoutVersion", 2)
                storage.setValue("answerPercent", self._answer_percent)

    def _fold_transcript(self, folded: bool) -> None:
        self.fold_transcript.setText("展开转写" if folded else "收起转写")
        self._fit_transcript()
        self._update_transcript_visibility()

    def _reset_transcripts(self) -> None:
        self._transcripts.clear()
        self._transcript_preview.clear()
        self._transcript_preview_start = 0
        self._pending_interviewer_text = False
        self._transcript_anchor = None
        self.transcript_view.clear()
        self.fold_transcript.setChecked(False)
        self._update_transcript_visibility()

    def _command(self, command: str, **payload) -> None:
        self.command_requested.emit({"command": command, **payload})

    def request_start(self) -> None:
        if not self.buttons["开始本场"].isEnabled():
            return
        if self._start_preparation == "failed":
            self.start_preparation_retry_requested.emit()
            return
        self._request_start(self.start_requested)

    def request_automatic_start(self) -> None:
        if self.transcript_exit_deferred:
            return
        # Runtime owns the deferred request. Keep the setup UI available until
        # it rechecks automatic-start consent and publishes an opening phase.
        if self._start_preparation in {"loading", "failed"}:
            if self._phase == "stopped" and not self._exit_pending and not self._audio_probe_locked:
                self.automatic_start_requested.emit()
            return
        self._request_start(self.automatic_start_requested)

    def _request_start(self, signal) -> None:
        if self._phase == "stopped" and not self._exit_pending:
            self._resolve_error(self.error_label.property("errorCode"))
            self._keep_recovery_answers(None)
            self._live = self._recovery_answer()
            self._show_answer()
            self._set_phase("preparing")
            signal.emit()

    def _prepare_end_actions(self) -> None:
        # A queued click or an animateClick timer belongs to one prompt only.
        # Retiring the actual senders also handles a cancelled and reopened prompt
        # within the same session, where checking the session ID would not help.
        for previous in (self._end_yes, self._end_no):
            if previous is not None:
                previous.setEnabled(False)
                previous.hide()
                self._end_actions.removeWidget(previous)
                previous.deleteLater()
        self._end_yes = QPushButton("确认结束", self._end_bar)
        self._end_yes.setObjectName("confirmEndAction")
        self._end_no = QPushButton("取消", self._end_bar)
        self._end_no.setAccessibleName("取消结束本场")
        self._end_yes.clicked.connect(self._accept_end)
        self._end_no.clicked.connect(self._dismiss_end)
        self._end_actions.addWidget(self._end_yes)
        self._end_actions.addWidget(self._end_no)

    def _confirm_end(self) -> None:
        if not self.buttons["结束本场"].isEnabled():
            return
        session_id = self._session_id
        if (not session_id or self._phase in {"audio_probe", "recovering"}
                or self.buttons["结束本场"].property("cleanupRetry")):
            self._end()  # Stop preparation/recovery or retry cleanup without a current scene.
            return
        self._prepare_end_actions()
        self._end_confirming = session_id
        self._end_detail.setText(
            "结束本场？已确认的转写将保存为本机 TXT。本场题答、屏幕转写和待发截图将清空。"
            if self.settings.save_session_transcript or self._transcript_once_active
            else "结束本场？本场题答、转写和待发截图将清空，转写不保存。")
        self._end_bar.show()
        self._update_controls()
        self._end_no.setFocus(Qt.FocusReason.OtherFocusReason)

    def _escape_session_action(self) -> None:
        if self._exit_confirming:
            self._dismiss_exit()
        elif self._end_confirming:
            self._dismiss_end()
        else:
            self.buttons["取消回答（Esc）"].click()

    def _dismiss_end(self) -> None:
        if self._end_confirming:
            self._end_confirming = ""
            self._end_bar.hide()
            self._update_controls()
            self.buttons["结束本场"].setFocus(Qt.FocusReason.OtherFocusReason)

    def _accept_end(self) -> None:
        # An audio lane may recover while we wait. Only the original scene
        # may consume this confirmation, never a replacement ready event.
        session_id, self._end_confirming = self._end_confirming, ""
        self._end_bar.hide()
        if (session_id and self._session_id == session_id and not self._exit_pending
                and self._phase not in {"stopped", "stopping", "exiting"}):
            self._end()
        else:
            self._update_controls()

    def _end(self) -> None:
        if self._phase in {"stopping", "exiting"}:
            return
        previous_phase = self._phase
        # The runtime must fence the original worker before clearing its views.
        self.end_requested.emit()
        if self._phase == previous_phase:
            self._set_phase("stopping")

    def _clear_session_views(self) -> None:
        self._retire_diagnostic_windows()
        if self._exit_confirming:
            self._exit_confirming = False
            self._exit_bar.hide()
        # A stop/start boundary creates a new diagnostic scene token in the
        # runtime.  Drop the UI-side fence before the scope-change event for
        # that new scene arrives, otherwise the first preview of the next
        # session is mistaken for a stale event and the parked child remains
        # blank/hidden.
        if self._diagnostic_scene_token:
            self._retired_diagnostic_scene_tokens.append(self._diagnostic_scene_token)
        self._diagnostic_scene_token = None
        if (table := visible_transient(self, WorkAreaDialog, "answerTable")) is not None:
            table.reject()
        self._clear_answer_outline()
        self._session_id = ""
        self._sections.clear()
        self._reset_transcripts()
        self._interviewer_paused = False
        self._interviewer_pause_pending = None
        self._interviewer_pause_request_id = ""
        self._candidate_muted = False
        self._candidate_gap_suspended = False
        self._candidate_capture_quality_warning = False
        self._candidate_capture_open = False
        self._candidate_mute_pending = None
        self._clear_screenshot_queue()
        self.cloud_usage.clear()
        self.session_details.setText("状态详情")
        self.cloud_usage.hide()
        self.cloud_account.hide()
        self.allow_research.hide()
        self._audio_lanes.clear()
        self._audio_gap_notices.clear()
        self._dismiss_audio_warning()
        self._refresh_audio_gap_notice()
        self._refresh_audio_activity()
        self._set_latency_visible(False)
        self._last_latency = None
        self.audio_device_offer.hide()
        self.automatic_topic.clear()
        self.automatic_topic.hide()
        self._last_complete = None
        self._live = {"question": "", "raw_text": "", "complete": False}
        self._update_history(())
        self._clear_manual_topic()
        self._pending_manual = None
        self._replace_on_delta = True
        self.question_edit.clear()
        self.hint_edit.clear()
        self.question_label.setText("等待问题")
        self.question_label.setToolTip("")
        self._show_reference_status({})
        self._update_answer_navigation_visibility()
        self.answer_view.set_answer("")

    def _retire_diagnostic_windows(self, keep: QDialog | None = None) -> None:
        """Park diagnostic children before a new scene is shown.

        Keep the objects alive so a late stop/start diagnostic event cannot
        race a ``deleteLater`` callback and reopen a blank dialog.
        """
        for name in ("diagnosticPreview", "diagnosticReport"):
            for dialog in tuple(self.findChildren(
                QDialog, name, Qt.FindChildOption.FindDirectChildrenOnly
            )):
                if dialog is keep:
                    continue
                if name == "diagnosticPreview":
                    dialog.setProperty("previewId", None)
                    if hasattr(dialog, "recent"):
                        dialog.recent.menu().hide()
                # Hide retired diagnostic surfaces after disabling updates and
                # clearing opacity. A plain hide leaves one DWM frame alive
                # during rapid END -> START and can show a stale/blank report.
                dialog.setUpdatesEnabled(False)
                dialog.setWindowOpacity(0.0)
                dialog.hide()
        if keep is None and self.isVisible():
            self.update()
            self.repaint()

    def _recovery_answer(self) -> dict:
        if self._last_complete is None:
            return {"question": "", "raw_text": "", "complete": False}
        return {**self._last_complete, "question": "上一完整答案（只读参考）"}

    def _keep_recovery_answers(self, proof) -> None:
        # A table owns a separate document. Reopen only from a revalidated answer.
        if (table := visible_transient(self, WorkAreaDialog, "answerTable")) is not None:
            table.reject()
        if (not isinstance(proof, tuple) or len(proof) != 4 or proof[2] != self._session_id
                or not isinstance(proof[3], tuple)):
            self._last_complete = None
            self._update_history(())
            return
        project, epoch, session, answer_ids = proof

        def eligible(answer):
            return (answer and answer.get("complete") and answer.get("answer_id") in answer_ids
                    and (answer.get("project_id"), answer.get("pack_epoch"),
                         answer.get("session_id")) == (project, epoch, session))

        answers = [self.history_combo.itemData(index) for index in range(1, self.history_combo.count())]
        answers = [answer for answer in answers if eligible(answer)]
        if not eligible(self._last_complete):
            self._last_complete = answers[0] if answers else None
        self._update_history(reversed(answers), project_id=project, pack_epoch=epoch)

    def _confirm_exit(self) -> None:
        if self._exit_pending:
            return
        self._dismiss_end()
        if self._exit_confirming:
            # A retry after a transiently denied protected prompt needs a
            # fresh admission attempt. The inline fallback is dismissed as
            # the retry begins.
            self._dismiss_exit()
        existing = visible_transient(self, QMessageBox, "confirmFullExit")
        if existing is not None:
            existing.raise_()
            return
        prompt = QMessageBox(
            QMessageBox.Icon.Question, "完全退出", "确认完全退出面试助手吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, self,
        )
        prompt.setObjectName("confirmFullExit")
        prompt.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        prompt.setDefaultButton(QMessageBox.StandardButton.Cancel)
        prompt.button(QMessageBox.StandardButton.Yes).setText("完全退出")
        prompt.button(QMessageBox.StandardButton.Cancel).setText("取消")
        prompt.finished.connect(lambda result: self._exit() if (
            result == QMessageBox.StandardButton.Yes and prompt.objectName() == "confirmFullExit") else None)
        if self.admit_sensitive_popup(prompt):
            prompt.open()
        else:
            # The protected popup admission can be transiently busy during a
            # native-window refresh.  Keep a deterministic in-client fallback
            # instead of leaving the click with no visible result.
            prompt.deleteLater()
            self._show_inline_exit_confirmation()

    def _tray_exit(self) -> None:
        """Exit directly from the explicit tray-menu command."""
        if self._exit_pending or self._phase == "exiting":
            return
        self._dismiss_end()
        self._dismiss_exit()
        self._exit()

    def _show_inline_exit_confirmation(self) -> None:
        self._exit_confirming = True
        self._exit_detail.setText(
            "确认完全退出面试助手吗？当前本场会立即停止，已确认的本机转写仍按设置处理。")
        self._exit_bar.show()
        self._update_controls()
        self._exit_yes.setFocus(Qt.FocusReason.OtherFocusReason)

    def _dismiss_exit(self) -> None:
        if not self._exit_confirming:
            return
        self._exit_confirming = False
        self._exit_bar.hide()
        self._update_controls()

    def _accept_exit(self) -> None:
        if not self._exit_confirming or self._exit_pending:
            return
        self._exit_confirming = False
        self._exit_bar.hide()
        self._exit()

    def _exit(self) -> None:
        if self._phase == "exiting":
            return
        # The runtime must latch intentional exit before preview or view cleanup.
        self.exit_requested.emit()
        if self._phase not in {"stopping", "exiting"} and not getattr(self, "transcript_exit_deferred", False):
            self._set_phase("exiting")

    def _submit_question(self) -> None:
        question, hint = self.question_edit.text(), self.hint_edit.text()
        if (self._session_id and self._pending_manual is None and (question.strip() or hint.strip())
                and self.question_edit.isEnabled() and not self._exit_pending):
            request_id = uuid4().hex
            self._pending_manual = request_id, {self.question_edit, self.hint_edit}
            self._update_controls()
            self._command("manual_question", request_id=request_id, question=question, hint=hint)

    def _manual_field_changed(self, field: QLineEdit) -> None:
        # An edit stays newer even when its text returns to the submitted value.
        if self._pending_manual is not None:
            self._pending_manual[1].discard(field)

    def _fill_last_question(self) -> None:
        for fragment in reversed(self._transcripts):
            if fragment.speaker == "interviewer" and fragment.text.strip():
                text = " ".join(fragment.text.splitlines())
                draft = self.question_edit.text()
                if draft and draft != self._transferred_question:
                    scene = self._session_id
                    previous = visible_transient(self, QMessageBox, "manualQuestionOverwrite")
                    if previous is not None:
                        previous.raise_()
                        return
                    confirm = QMessageBox(QMessageBox.Icon.NoIcon, "覆盖手动问题草稿",
                                          "用面试官最新确认稿覆盖草稿？", parent=self)
                    confirm.setObjectName("manualQuestionOverwrite")
                    confirm.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
                    confirm.button(QMessageBox.StandardButton.Yes).setText("覆盖")
                    confirm.button(QMessageBox.StandardButton.Cancel).setText("取消")
                    confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
                    confirm.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

                    def finished(result, *, scene=scene, draft=draft, text=text, confirm=confirm):
                        if (result == QMessageBox.StandardButton.Yes and confirm.objectName() == "manualQuestionOverwrite"
                                and self._session_id == scene and self.question_edit.text() == draft and not self._exit_pending):
                            self._transfer_question(text)

                    confirm.finished.connect(finished)
                    if self.admit_sensitive_popup(confirm):
                        confirm.open()
                    else:
                        confirm.deleteLater()
                else:
                    self._transfer_question(text)
                return

    def _transfer_question(self, text: str) -> None:
        self._transferred_question = text
        self.question_edit.setText(text)
        self._show_manual_question_source(text)
        if self._compact_window and not self._inputs_pinned:
            self._compact_controls.setChecked(True)
            self._session_scroll.ensureWidgetVisible(self.question_edit, 0, 0)
        self.question_edit.setFocus()
        self.question_edit.selectAll()

    def _show_manual_question_source(self, text: str) -> None:
        self.manual_question_source.setText("来自面试官确认稿" if text == self._transferred_question else "手动问题草稿")
        self.manual_question_source.setVisible(bool(text))
        if text != self._transferred_question:
            self._transferred_question = ""

    def _set_phase(self, phase: str, *, recovery_proof=None) -> None:
        previous_phase = self._phase
        self._phase = phase
        if previous_phase == "stopped" and phase != "stopped" and self._dialog is not None:
            # The same dialog can outlive an entire scene. A queued timing
            # result must never apply a recommendation to the next idle page.
            if (setup := getattr(self._dialog, "qwen_setup", None)) is not None:
                setup.cancel_timing()
            if (setup := getattr(self._dialog, "gte_setup", None)) is not None:
                setup.stop.set()
            # A pending sample must not trigger a comparison capture after
            # a later session returns to the very same idle page.
            if hasattr(self._dialog, "capture_source_revision"):
                self._dialog.capture_source_revision += 1
                _retire_capture_preview(self._dialog)
        if phase in {"preparing", "stopping", "stopped", "exiting", "recovering", "audio_probe"}:
            if self._audio_buffer_job is not None:
                self._audio_buffer_job.stop.set()
        if phase in {"preparing", "stopping", "stopped", "exiting", "recovering"}:
            self._show_phone_caption("手机连接")
        if phase in {"preparing", "stopping", "stopped", "exiting", "failed", "recovering"}:
            self._audio_lanes.clear()
            self._dismiss_summary_warning()
            self._candidate_capture_open = False
            self._temporary_loopback_name = ""
            self.audio_device_offer.hide()
            self._dismiss_audio_warning()
            self._audio_gap_notices.clear()
            self._refresh_audio_gap_notice()
        error_code = self.error_label.property("errorCode")
        if (phase in {"stopping", "stopped", "exiting", "failed", "recovering"}
                and error_code in {
                    "ASR-INTERVIEWER-NOT-READY", "ASR-CANDIDATE-NOT-READY",
                    "MANUAL-QUESTION-REQUIRED", "MANUAL-ANSWER-DISABLED"}):
            self._resolve_error(error_code)
        if phase != "stopped" and not self._temporary_loopback_name:
            self.audio_device_offer.hide()
        if phase in {"recovering", "failed", "stopped"}:
            self._last_latency = None
            self._refresh_latency()
        if phase in {"stopped", "preparing", "stopping", "exiting"}:
            self._material_strategy_downgraded = False
        if phase == "stopped":
            self._set_transcript_once_active(False)
            self._set_latency_visible(False)
        if phase == "exiting" and not self._exit_pending:
            self._exit_pending = True
            self._clear_session_views()
        if phase == "stopping" and previous_phase != "stopping":
            self._clear_session_views()
        if phase in {"recovering", "failed", "stopping", "stopped", "exiting"}:
            # Retain the original session ID for recovery proof and END.
            self._diagnostic_session_id = ""
        if phase in {"recovering", "failed"}:
            self._replace_on_delta = True
            self._keep_recovery_answers(recovery_proof)
            self._live = self._recovery_answer()
            self.history_combo.blockSignals(True)
            self.history_combo.setCurrentIndex(0)
            self.history_combo.blockSignals(False)
            self._show_answer()
        if phase in {"recovering", "failed", "stopped"}:
            self._pending_manual = None  # The old worker can no longer acknowledge this transport request.
            self._clear_manual_topic()
            self.automatic_topic.clear()
            self.automatic_topic.hide()
            self._clear_screenshot_queue()
            self.cloud_usage.clear()
            self.session_details.setText("状态详情")
            self.cloud_usage.hide()
            self.cloud_account.hide()
            self.allow_research.hide()
            if self._transcript_preview:
                self._transcript_preview.clear()
                self._show_transcripts()
        if phase == "stopped":
            self._session_id = ""
        labels = {"stopped": "待开始", "preparing": "正在准备", "stopping": "正在停止后台", "exiting": "正在退出",
                  "audio_probe": "正在会前试音",
                  "recovering": "正在恢复",
                  "listening": "面试官收音已暂停" if self._interviewer_paused else "正在监听", "answering": "正在回答",
                  "preparing_answer": "正在准备答案", "answering_image": "正在回答图片",
                  "answer_truncated": "回答已截断", "answer_failed": "回答失败", "failed": "本场运行中断"}
        if phase == "failed":
            if previous_phase in {"preparing", "stopped"}:
                labels[phase] = "本场启动失败"
            elif previous_phase in {"stopping", "exiting"}:
                labels[phase] = "本场清场未完成"
            elif previous_phase == "audio_probe":
                labels[phase] = "会前试音已中断"
        self._show_phase_text(labels.get(phase, phase))
        if phase != "preparing":
            self.qwen_opening_progress.hide()
        self._refresh_audio_activity()
        self._update_controls()
        self._refresh_preflight_overview()
        if self._dialog is not None:
            self._mount_cloud_page(self._dialog.navigation.currentRow())

    def _update_controls(self) -> None:
        idle = self._phase == "stopped" and not self._exit_pending
        exiting = self._exit_pending
        active = bool(self._session_id) and self._phase not in {
            "stopped", "stopping", "exiting", "recovering", "failed", "audio_probe"}
        if self._exit_confirming and (exiting or self._phase in {"stopping", "exiting"}):
            self._exit_confirming = False
            self._exit_bar.hide()
        if self._end_confirming and (
                self._end_confirming != self._session_id or exiting
                or self._phase in {"stopping", "stopped", "exiting", "audio_probe"}
                or self.buttons["结束本场"].property("cleanupRetry")):
            self._end_confirming = ""
            self._end_bar.hide()
        # Keep the primary command retryable while the inline fallback is
        # visible. A transient protection denial must not strand the exit
        # action behind a disabled button.
        self.buttons["完全退出"].setEnabled(not exiting)
        self._update_start_button()
        self.buttons["结束本场"].setEnabled(
            not exiting and not idle and not self._end_confirming and self._phase not in {"stopping", "exiting"})
        self.buttons["设置"].setEnabled(
            not exiting and (self._dialog is not None or self._settings_write_wait is None))
        for name in ("手机连接", "诊断"):
            self.buttons[name].setEnabled(not exiting)
        settings_writable = not exiting and not self._audio_probe_locked and self._settings_write_wait is None
        self.capture_button.setEnabled(settings_writable)
        self.candidate_checkbox.setEnabled(settings_writable)
        self.pause_interviewer.setEnabled(active and self._interviewer_pause_pending is None)
        self.session_details.setEnabled(active)
        if not active:
            self.session_details.setChecked(False)
        self.candidate_mute.setEnabled(active and self._candidate_mute_pending is None
                                       and self.settings.effective_candidate_context_mode != "off")
        if self._candidate_mute_pending is None:
            self.candidate_mute.setText("恢复本人识别" if self._candidate_muted else "暂停本人识别")
        else:
            self.candidate_mute.setText("正在暂停本人识别…" if self._candidate_mute_pending
                                        else "正在恢复本人识别…")
        self.leave_answer_mode.setEnabled(settings_writable)
        if self._interviewer_pause_pending is None:
            self.pause_interviewer.setText("恢复面试官收音" if self._interviewer_paused else "暂停面试官收音")
        else:
            self.pause_interviewer.setText(
                "正在恢复面试官收音…" if not self._interviewer_pause_pending
                else "正在暂停面试官收音…")
        can_cancel = active and self._phase in {"preparing_answer", "answering"}
        self.buttons["取消回答（Esc）"].setEnabled(can_cancel)
        self.cancel_shortcut.setEnabled(can_cancel or bool(self._end_confirming) or self._exit_confirming)
        self.buttons["截屏"].setEnabled(active and self._pending_screenshot_capture is None)
        self.buttons["待发截图"].setEnabled(active)
        from ..application.balance_routes import balance_button_text

        caption = balance_button_text(self.settings) if active and self.settings.deepseek_external_enabled else ""
        show_balance = bool(caption)
        if caption and caption != self.deepseek_balance.text():
            self.deepseek_balance.setText(caption)
            self.deepseek_balance.setAccessibleName(caption)
            self.deepseek_balance.setToolTip("仅查询已选择的官方账户余额，不发送题目。")
        if self.deepseek_balance.isHidden() == show_balance:
            self.deepseek_balance.setVisible(show_balance)
            self._show_phase_text(self._phase_text)
        self.copy_last_question.setEnabled(active and any(
            fragment.speaker == "interviewer" and fragment.text.strip() for fragment in self._transcripts))
        self.question_edit.setEnabled(active)
        self.hint_edit.setEnabled(active)
        self.history_combo.setEnabled(self.history_combo.count() > 1)
        for button in self._topic_buttons():
            button.setEnabled(active and self._pending_topic is None)
        if self._dialog is not None:
            editing = settings_writable and not self._dialog.undo_applied
            self._dialog.navigation.setDisabled(self._audio_probe_locked)
            self._dialog.category_picker.setDisabled(self._audio_probe_locked)
            self._dialog.audio_system_settings.setDisabled(self._audio_probe_locked)
            self._dialog.pages.widget(self._dialog.reading_index).setEnabled(editing)
            self._dialog.pages.widget(self._dialog.shortcut_index).setEnabled(editing)
            self._dialog.reading_controls["close_window_exits"].setEnabled(editing)
            self._dialog.final_delay_controls.setEnabled(editing and (idle or active))
            self._dialog.audio_recovery_buffer_controls.setEnabled(editing and (idle or active))
            if check := getattr(self._dialog, "audio_buffer_check", None):
                check.sync(idle=idle, editable=editing and (idle or active))
            self._dialog.search.setEnabled(not self._audio_probe_locked)
            self._dialog.guide_button.setEnabled(not self._audio_probe_locked)
            self._dialog.guide.setEnabled(not self._audio_probe_locked)
            course = getattr(self._dialog, "course", None)
            locked = course.locked if course and course.active else ()
            for widget in self._dialog.core_controls:
                widget.setEnabled(idle and editing and widget not in locked)
            if hasattr(self._dialog, "qwen_delete"):
                model_editable = idle and editing and self._qwen_install is None
                self._dialog.qwen_delete.setEnabled(model_editable and self._dialog.qwen_present)
                self._dialog.qwen_install.setEnabled(model_editable and self._dialog.qwen_has_model_root
                                                     and not self._dialog.qwen_present)
            answer_live = (active and not self._dialog.settings_repair_hash
                           and self._dialog.project.currentData() == self.settings.active_project_id)
            for widget in self._dialog.answer_controls:
                widget.setEnabled((idle or answer_live) and editing and widget not in locked)
            self._dialog.save_button.setEnabled(editing and (idle or not self._dialog.settings_repair_hash))
            self._dialog.settings_undo_button.setEnabled(editing)
            self._dialog.settings_buttons.button(QDialogButtonBox.StandardButton.Cancel).setEnabled(
                not self._dialog.write_active)
            self._dialog.reading_latency.setVisible(active)
            self._dialog.reading_latency_note.setVisible(active)
            self._dialog.reading_latency.setChecked(self._show_latency)

    @contextmanager
    def batch_answer_display(self):
        """Only merge layout work inside the current pipe drain. Never defer to the next tick."""
        outer = self._batch_answer_display
        self._batch_answer_display = True
        try:
            yield
        finally:
            self._batch_answer_display = outer
            if self._answer_display_pending:
                self._show_answer()

    def apply_event(self, event: dict) -> None:
        kind = event.get("kind")
        if kind != "answer_delta" and self._answer_display_pending:
            # Flush before any session, answer or dialog transition.
            self._show_answer()
        if kind == "transcript_export":
            if event["path"]:
                self._transcript_export_path = event["path"]
            self._transcript_export_pending = event["pending"]
            self._refresh_transcript_export()
            if event["pending"]:
                self._show_local_error("TRANSCRIPT-EXPORT")
            elif self._transcript_export_path:
                self._resolve_error("TRANSCRIPT-EXPORT")
                if event.get("incomplete"):
                    self._show_local_error("TRANSCRIPT-INCOMPLETE")
                else:
                    self._resolve_error("TRANSCRIPT-INCOMPLETE")
            return
        if kind == "cleanup_progress":
            if self._phase in {"stopping", "exiting"}:
                self._show_phase_text(event["detail"])
            return
        if kind == "stop_result":
            result = event["result"]
            # Reuse the original END button only when the lifecycle still
            # owns a process/port/handle that it can recheck.
            pending = (result["process_tree"] != "released" or result["handles"] != "closed"
                       or result["listening_ports"] not in {"released", "not_tracked"})
            button = self.buttons["结束本场"]
            button.setProperty("cleanupRetry", pending)
            self._update_end_caption()
            if pending:
                button.setToolTip("待核对：" + "、".join(unconfirmed_stop_resources(result)))
            else:
                button.setToolTip("")
            return
        if kind == "settings_write":
            self._show_settings_write(event["operation"], event["status"])
            return
        if kind in {"diagnostic_preview", "diagnostic_update", "diagnostic"}:
            session_id = event.get("session_id")
            # A missing or empty owner is unsafe here.  During END -> START a
            # late worker event must not claim the parked diagnostic surface.
            if session_id is not None and not isinstance(session_id, str):
                return
            token = event.get("diagnostic_scene")
            if session_id is None and token is None:
                return
            if not session_id:
                # The runtime intentionally clears the session id while END or
                # START preparation is in flight.  A scene token still binds a
                # legitimate stopped/preparing preview to that lifecycle.
                if token is None or self._phase not in {"stopped", "preparing", "failed", "recovering"}:
                    return
            elif session_id != self._diagnostic_session_id:
                return
            if token is not None and (not isinstance(token, str) or not token
                    or token in self._retired_diagnostic_scene_tokens
                    or (self._diagnostic_scene_token is not None
                        and token != self._diagnostic_scene_token)):
                return
            if kind == "diagnostic_preview":
                categories = event.get("categories")
                if (not isinstance(event.get("preview_id"), str) or not event["preview_id"]
                        or type(event.get("detailed")) is not bool
                        or type(event.get("detail_available")) is not bool
                        or type(event.get("detail_minutes")) is not int
                        or event["detail_minutes"] < 0
                        or type(event.get("detail_seconds_remaining")) is not int
                        or event["detail_seconds_remaining"] < 0
                        or not isinstance(categories, (list, tuple))
                        or not all(isinstance(item, str) for item in categories)):
                    return
                if not self._exit_pending:
                    if token is not None:
                        if token in self._retired_diagnostic_scene_tokens:
                            self._retired_diagnostic_scene_tokens.remove(token)
                        self._diagnostic_scene_token = token
                    self._show_diagnostic_preview(event)
                return
            if kind == "diagnostic_update":
                preview = parked_transient(self, QDialog, "diagnosticPreview")
                if (preview is not None and preview.isVisible() and not self._exit_pending
                        and token and session_id is not None and event.get("preview_id")
                        and preview.property("previewId") == event["preview_id"]):
                    self._update_diagnostic_preview(preview, event)
                return
            # A worker diagnostic notice has no exported path. It must not
            # dereference the parked child or cross into the next scene.
            if not isinstance(event.get("path"), str) or not event["path"]:
                return
            preview_id = event.get("preview_id")
            if preview_id is not None:
                if not isinstance(preview_id, str) or not preview_id:
                    return
                preview = parked_transient(self, QDialog, "diagnosticPreview")
                if preview is None or not preview.isVisible() or preview.property("previewId") != preview_id:
                    return
            if token is not None:
                if token in self._retired_diagnostic_scene_tokens:
                    self._retired_diagnostic_scene_tokens.remove(token)
                self._diagnostic_scene_token = token
        if kind == "diagnostic_scope_changed":
            token = event.get("diagnostic_scene")
            if token is not None:
                if not isinstance(token, str) or not token:
                    return
                if (self._diagnostic_scene_token is not None
                        and token != self._diagnostic_scene_token
                        and self._phase not in {"stopping", "exiting", "stopped"}):
                    return
                if token in self._retired_diagnostic_scene_tokens:
                    self._retired_diagnostic_scene_tokens.remove(token)
                self._diagnostic_scene_token = token
            preview = parked_transient(self, QDialog, "diagnosticPreview")
            if preview is not None:
                preview.setProperty("previewId", None)
                preview.scope.setText("本场详细记录已结束。重新打开诊断可查看默认范围。")
                preview.detail.setEnabled(False)
                preview.export.setEnabled(False)
            return
        if kind == "diagnostic":
            if not self._exit_pending:
                preview = parked_transient(self, QDialog, "diagnosticPreview")
                if preview is not None:
                    preview.hide()
                    preview.setProperty("previewId", None)
                self._show_diagnostic_path(event["path"], event.get("timeline", ""))
            return
        if kind == "settings_undo" and self._dialog is not None and not self._exit_pending:
            messages = {
                "wait_for_idle": "这次设置适用于下一场。请在待开始时撤销。",
                "invalid": "请先修复当前设置文件。",
                "stale": "相关设置已有更新。请重新打开设置查看当前值。",
                "save_failed": "撤销未保存，请重试。",
                "rolled_back": "撤销未保存，已确认原设置仍有效。",
                "readback_unavailable": "无法确认撤销结果。请重新打开设置核对当前值。",
            }
            self._dialog.message.setText("已撤销上次可恢复修改。重新打开设置可查看。" if event["accepted"]
                                         else messages.get(event.get("reason"), "没有可撤销的修改。"))
            if event["accepted"]:
                self._dialog.undo_applied = True
                self._update_controls()
            return
        if ((self._exit_pending or self._phase in {"stopping", "exiting"}) and kind != "error"
                and not (kind == "phase" and event.get("phase") in {"stopped", "failed", "exiting"})):
            return  # END retires the displayed body immediately; late text cannot restore it.
        if kind == "audio_gap":
            if (not self._session_id or event.get("session_id") != self._session_id
                    or self._phase in {"failed", "recovering", "stopped", "exiting"}):
                return
            if event.get("status") in {"reconnecting", "suspended"}:
                self._dismiss_audio_warning(str(event.get("speaker", "")).lower())
        if kind in {"ready", "audio_state", "command_result"}:
            if resolved := event.get("resolved_error"):
                self._resolve_error(resolved)
            for code in event.get("resolved_errors", ()):
                self._resolve_error(code)
        if kind == "audio_device_return" and self._phase == "stopped":
            name = event.get("name", "")
            status = "原设备已重新出现" if event.get("reappeared") is True else "已检测到原设备"
            self.audio_device_offer.setText(f"{status} · {name}\n点击「开始本场」可继续使用原设备。"
                                            if name else "")
            self.audio_device_offer.setVisible(bool(name))
        elif kind == "material_strategy_downgraded":
            if self._session_id and event.get("session_id") == self._session_id:
                self._material_strategy_downgraded = True
                self._show_phase_text(self._phase_text)
        elif kind == "ready":
            self._set_transcript_once_active(event.get("transcript_once_active") is True)
            self._material_strategy_downgraded = event.get("material_strategy_downgraded") is True
            if str(event.get("session_id") or "") != self._session_id:
                if check := getattr(self._dialog, "audio_buffer_check", None):
                    check.invalidate()
                self._retire_diagnostic_windows()
                self._show_phone_caption("手机连接")
                self._audio_lanes.clear()
                self._dismiss_summary_warning()
                self._audio_gap_notices.clear()
                self._dismiss_audio_warning()
                self._refresh_audio_gap_notice()
                self._refresh_audio_activity()
                self._clear_manual_topic()
                self.automatic_topic.clear()
                self.automatic_topic.hide()
                proof = event.get("recovery_proof")
                scope = event.get("scope")
                if (not isinstance(proof, tuple) or len(proof) != 4 or not isinstance(scope, dict)
                        or (scope.get("project_id"), scope.get("pack_epoch")) != proof[:2]
                        or scope.get("session_id") != event.get("session_id")):
                    proof = None
                self._keep_recovery_answers(proof)
                self._live = self._recovery_answer()
                # The origin's read-only view can be displayed once by its
                # confirmed successor. It cannot prove another recovery.
                self._last_complete = None
                self._update_history(())
                self._sections.clear()
                self._reset_transcripts()
                self._clear_screenshot_queue()
                self._replace_on_delta = True
                self._show_answer()
            self._session_id = str(event.get("session_id") or "")
            self._diagnostic_session_id = self._session_id
            self._interviewer_paused = event.get("interviewer_paused") is True
            self._interviewer_pause_pending = None
            self._interviewer_pause_request_id = ""
            self._candidate_muted = event.get("candidate_muted") is True
            self._candidate_gap_suspended = False
            self._candidate_capture_quality_warning = False
            devices = event.get("devices", ())
            self._candidate_capture_open = isinstance(devices, (tuple, list)) and len(devices) == 2 and bool(devices[1])
            self._candidate_mute_pending = None
            self._set_topics(event.get("topics", ()))
            self._set_phase(str(event.get("phase") or "listening"))
            self._show_temporary_loopback(event)
            if isinstance(detail := event.get("detail"), str) and detail.strip():
                self._show_phase_text(detail)
        elif kind == "phase":
            phase = str(event.get("phase") or "")
            self._audio_probe_locked = event.get("audio_probe_locked") is True or phase == "audio_probe"
            if phase == "failed":  # A lifecycle failure retires phone status. An answer failure does not.
                self._show_phone_caption("手机连接")
            self._set_phase(phase, recovery_proof=event.get("recovery_proof"))
            detail = str(event.get("detail") or "").strip()
            cleanup = self.buttons["结束本场"]
            if phase == "failed" and cleanup.property("cleanupRetry"):
                self._show_phase_text("本场清场未完成 · " + cleanup.toolTip())
            elif detail:
                self._show_phase_text(detail)
            if phase in {"preparing", "stopped"}:
                cleanup.setProperty("cleanupRetry", False)
                self._update_end_caption()
                cleanup.setToolTip("")
        elif kind == "phone":
            status = event.get("status")
            labels = {"starting": "手机连接 · 正在启动", "address_unavailable": "手机连接 · 地址不可用",
                      "stopping": "手机连接 · 正在关闭", "rotating": "手机连接 · 正在更换令牌",
                      "listening": "手机服务 · 监听中"}
            caption = labels.get(status, "手机连接") if isinstance(status, str) else "手机连接"
            ready = status == "listening" and all(event.get(key) is True for key in ("viewer_ready", "controller_ready"))
            self._show_phone_caption("手机服务 · 已就绪" if ready else caption, ready=ready)
        elif kind == "question":
            if event.get("session_id", self._session_id) != self._session_id:
                return
            self._group_interviewer_sources(event)
            previous = self._live
            question_id, revision = event.get("question_id"), event.get("revision", 0)
            same_question = question_id and question_id == previous.get("question_id")
            revision_update = (same_question and isinstance(revision, int)
                               and revision > (previous.get("revision") or 0)
                               and event.get("stage") in {"voice_exact_transcript_source",
                                                          "voice_onset_at_or_before_body",
                                                          "voice_course_append", "voice_before_first_body"})
            # Change the live identity and body together while preserving any
            # still-valid history selection through the revision.
            self._live = {"question": str(event.get("text") or ""), "raw_text": "", "complete": False,
                          "question_id": question_id, "revision": revision,
                          "manual": event.get("manual") is True}
            if revision_update and self._live["question"].strip():
                draft = previous.get("previous_body") or previous["raw_text"]
                if draft.strip():
                    # Only a visual fallback. Never feed it into history or the next answer.
                    self._live["previous_body"] = draft
            if not self._live["manual"] and self._live["question"]:
                self._pending_interviewer_text = False
                self._update_transcript_visibility()
            self._retire_history_answer(event.get("invalidated_answer_id"), history_event=event)
            self._last_latency = None
            self._refresh_latency()
            if self.settings.reading_layout == "answer" or self.history_combo.currentIndex() == 0:
                self._show_answer()
            else:
                self._update_answer_navigation_visibility()
            self._replace_on_delta = True
            self._set_phase("preparing_answer")
        elif kind == "previous_question_corrected":
            if not self._session_id or event.get("session_id") != self._session_id:
                return
            self._group_interviewer_sources(event)
            answer_id = event.get("invalidated_answer_id")
            selection_retired = self._retire_history_answer(answer_id, history_event=event)
            live_retired = bool((answer_id and self._live.get("answer_id") == answer_id)
                                or (event.get("replaces_visible_answer") and event.get("question_id")
                                    and self._live.get("question_id") == event["question_id"]))
            if live_retired:
                # A queued image can delay its own question event. Withdraw the
                # obsolete body now, including the text held by the copy menu.
                self._live = dict(self._last_complete) if self._last_complete else {
                    "question": "", "raw_text": "", "complete": False}
                self._sections.clear()
                self._replace_on_delta = True
                self._last_latency = None
                self._refresh_latency()
            if selection_retired or (live_retired and self._displayed_answer() is self._live):
                self._show_answer(reset_scroll=True)
        elif kind == "automatic_topic":
            if (self._session_id and event.get("session_id") == self._session_id
                    and self._phase not in {"recovering", "failed", "stopped"}):
                label = str(event.get("label") or "")
                self.automatic_topic.setText(f"自动主题：{label}" if label else "")
                self.automatic_topic.setVisible(bool(label))
        elif kind == "transcript":
            if self._candidate_muted and str(event.get("speaker")).lower() == "candidate":
                return
            self._clear_transcript_preview(event)
            self._receive_transcript(event)
            self._update_controls()
        elif kind == "transcript_partial":
            speaker = str(event.get("speaker") or "interviewer").lower()
            if speaker == "candidate" and self._candidate_muted:
                return
            self._transcript_preview[speaker] = (event["utterance_id"], event["text"])
            self._show_transcripts(previews_only=True)
        elif kind == "transcript_empty":
            if self._clear_transcript_preview(event):
                self._show_transcripts(previews_only=True)
        elif (kind == "audio_gap" and self._session_id and event.get("status") in {"reconnecting", "resumed"}
              and event.get("session_id") == self._session_id):
            speaker = str(event.get("speaker", "")).lower()
            if speaker not in {"interviewer", "candidate"}:
                return
            if ((speaker == "candidate" and self._candidate_muted)
                    or (speaker == "interviewer" and self._interviewer_paused)):
                return
            if event.get("status") == "reconnecting":
                self._transcript_preview.pop(speaker, None)
                self._show_transcripts()
                self._audio_gap_notices[speaker] = event.get("code") or "ASR-CONNECTION-LOST"
                if speaker == "interviewer":
                    self.audio_device_offer.hide()
            else:
                self._audio_gap_notices.pop(speaker, None)
                gap = event.get("audio_capture_gap")
                buffer = gap.get("recovery_buffer") if isinstance(gap, dict) else None
                demand = buffer.get("required_ms") if isinstance(buffer, dict) else None
                if demand is None:
                    demand = event.get("recovery_ms")
                if type(demand) is int and 0 < demand <= 2**31 - 1:
                    self._recent_audio_recovery_ms.append(demand)
                if isinstance(buffer, dict) and buffer.get("quality_warning") is True:
                    self._audio_warning_deadlines[speaker] = monotonic_ns() + 6_500_000_000
                    self._refresh_audio_warning()
                if speaker == "interviewer":
                    self._show_temporary_loopback(event)
            self._refresh_audio_gap_notice()
            self._refresh_audio_activity()
        elif (kind == "audio_gap" and event.get("status") == "suspended"
              and event.get("speaker") == "INTERVIEWER"
              and event.get("session_id") == self._session_id):
            self._transcript_preview.pop("interviewer", None)
            self._show_transcripts()
            self._audio_gap_notices["interviewer"] = event.get("code") or "ASR-LANE-RECONNECTING"
            self.audio_device_offer.hide()
            self._refresh_audio_gap_notice()
            self._refresh_audio_activity()
        elif (kind in {"candidate_audio_pending", "candidate_audio_state"}
              or kind == "command_result" and event.get("command") == "set_candidate_muted"
              or kind == "audio_gap" and event.get("status") == "suspended" and event.get("speaker") == "CANDIDATE"):
            if event.get("session_id") != self._session_id:
                return
            if kind == "audio_gap":
                self._candidate_muted = self._candidate_gap_suspended = True
                self._candidate_suspension_reason = event.get("code")
            elif kind == "candidate_audio_pending":
                self._candidate_mute_pending = event["muted"]
                self._candidate_muted |= self._candidate_mute_pending
            else:
                self._candidate_muted = event.get("muted", self._candidate_muted)
                if kind == "command_result":
                    self._candidate_mute_pending = None
                    if not self._candidate_muted:
                        self._candidate_gap_suspended = False
            if self._candidate_muted:
                self._transcript_preview.pop("candidate", None)
                self._audio_lanes.pop("CANDIDATE", None)
                self._dismiss_audio_warning("candidate")
                self._audio_gap_notices.pop("candidate", None)
                self._refresh_audio_gap_notice()
            self._refresh_audio_activity()
            self._show_transcripts()
            self._update_controls()
        elif kind == "interviewer_audio_pending":
            if (event.get("session_id") != self._session_id
                    or type(event.get("paused")) is not bool
                    or not isinstance(event.get("request_id"), str)):
                return
            self._interviewer_pause_pending = event["paused"]
            self._interviewer_pause_request_id = event["request_id"]
            self._show_phase_text("正在暂停面试官收音…" if event["paused"] else "正在恢复面试官收音…")
            self._refresh_audio_activity()
            self._update_controls()
        elif (kind == "command_result" and event.get("command") == "set_interviewer_paused"):
            if (event.get("session_id") != self._session_id
                    or event.get("request_id") != self._interviewer_pause_request_id):
                return
            if event.get("accepted") is False:
                self._interviewer_pause_pending = None
                self._interviewer_pause_request_id = ""
                QToolTip.showText(
                    self.pause_interviewer.mapToGlobal(self.pause_interviewer.rect().topLeft()),
                    "面试官收音操作未完成，请重试。", self.pause_interviewer)
                self._update_controls()
        elif kind == "audio_state":
            if event.get("session_id") != self._session_id:
                return
            request_id = event.get("request_id")
            if self._interviewer_pause_request_id:
                if request_id != self._interviewer_pause_request_id:
                    return
            elif isinstance(request_id, str) and request_id:
                # A late acknowledgement from an earlier pause/resume must not
                # rewrite an otherwise idle UI in the same session.
                return
            self._interviewer_paused = bool(event.get("interviewer_paused"))
            self._interviewer_pause_pending = None
            self._interviewer_pause_request_id = ""
            if self._phase == "listening":
                self._show_phase_text("面试官收音已暂停" if self._interviewer_paused else "正在监听")
            if self._interviewer_paused:
                self.audio_device_offer.hide()
                self._transcript_preview.pop("interviewer", None)
                self._audio_lanes.pop("INTERVIEWER", None)
                self._dismiss_audio_warning("interviewer")
                self._audio_gap_notices.pop("interviewer", None)
                self._refresh_audio_gap_notice()
            else:
                self._show_temporary_loopback(event)
            self._refresh_audio_activity()
            self._show_transcripts()
            self._update_controls()
        elif kind == "audio_activity" and self._session_id and event.get("session_id") == self._session_id:
            self._audio_lanes = dict(event["lanes"])
            self._refresh_audio_activity()
        elif kind == "candidate_capture_quality_warning" and self._session_id and event.get("session_id") == self._session_id:
            self._candidate_capture_quality_warning = True
            self._refresh_audio_activity()
        elif kind == "screenshot_pending":
            if event.get("session_id", self._session_id) != self._session_id:
                return
            submitted = event.get("submitted_image_ids")
            if submitted and (event.get("session_id") != self._session_id or event["screenshot_pending"]
                              or submitted != tuple(item["image_id"] for item in self._pending_screenshots)):
                return  # A late submission must not clear or dismiss a newer batch.
            self._pending_screenshots = event["screenshot_pending"]
            self._refresh_screenshot_queue()
            if submitted and self._screenshot_dialog is not None:
                self._screenshot_dialog.accept()
        elif kind == "cloud_usage":
            from .cloud_usage import usage_text
            self.cloud_usage.setText(usage_text(event))
            if event.get("requests_limit_reached") or event.get("asr_limit_reached"):
                self.session_details.setText("用量提醒")
            else:
                self.session_details.setText("状态详情")
            self.cloud_usage.show()
            self.cloud_account.show()
            self.allow_research.setVisible(event["research_confirmation"] == "required"
                                           and self.settings.active_project_id not in self.course_projects)
        elif kind == "screenshot_voice":
            texts = event.get("texts", ())
            note = "图题期间识别到以下内容，可在原文中查看或手动提交。"
            if texts:
                self.image_voice_notice.setText(note + "\n" + "\n".join(texts))
                self.image_voice_notice.show()
        elif kind == "command_result" and event.get("command") == "screenshot_preview":
            dialog = self._screenshot_dialog
            pending = getattr(dialog, "preview_request", None)
            if (pending is not None and pending[0] == event.get("request_id")
                    and event.get("session_id") == self._session_id):
                del dialog.preview_request
                dialog.preview_button.setEnabled(dialog.items.currentItem() is not None)
                image_id = pending[1]
                if (event.get("accepted") and event.get("image_id") == image_id
                        and any(image["image_id"] == image_id for image in self._pending_screenshots)):
                    self._show_capture_image(dialog, event["preview_png"], "待发截图原图")
                else:
                    dialog.status.setText("这张截图已离开当前待发批次，请重新选择。")
        elif kind == "command_result" and event.get("command") in {
                "screenshot_capture", "screenshot_remove", "screenshot_clear", "screenshot_submit_batch"}:
            command = event["command"]
            if command in {"screenshot_remove", "screenshot_clear"}:
                dialog = self._screenshot_dialog
                pending_name = "remove_request" if command == "screenshot_remove" else "clear_request"
                pending = getattr(dialog, pending_name, None) if dialog is not None else None
                if (dialog is None or pending != event.get("request_id")
                        or event.get("session_id") != self._session_id):
                    return
                delattr(dialog, pending_name)
            desktop_capture = (event.get("request_id") == self._pending_screenshot_capture
                               and self._pending_screenshot_capture is not None
                               and event.get("session_id") == self._session_id)
            if (command == "screenshot_capture" and self._screenshot_dialog is not None
                    and not desktop_capture):
                return  # A phone or retired capture cannot rewrite this queue's status.
            if desktop_capture:
                self._pending_screenshot_capture = None
                self._update_controls()
                button = self.buttons["截屏"]
                code = event.get("error")
                notes = {"image_capture_busy": "已有截图正在处理。",
                         "image_capacity": "待发截图张数已达上限。",
                         "SCREEN-CAPTURE-CAPACITY": "本批截图已达到容量上限。"}
                message = ("已加入待发截图。" if event.get("accepted") else
                           notes.get(code, _SCREENSHOT_FAILURE_MESSAGES.get(code, "截屏未完成，请重试。")))
                QToolTip.showText(button.mapToGlobal(button.rect().topLeft()), message, button)
            if self._screenshot_dialog is not None:
                message = "操作已接纳" if event.get("accepted") else "操作未接纳，请查看最新批次状态。"
                if event.get("error") == "screenshot_batch_changed":
                    message = "待发批次已变化，请重新核对后再操作。"
                elif event.get("error") == "SCREEN-QUESTION-CAPACITY":
                    message = "本场题答容量已满，待发截图仍保留。"
                elif event.get("error") == "WORKER-COMMAND-TIMEOUT":
                    message = "截图超时，正在等待后台恢复。"
                elif command == "screenshot_capture":
                    message = ("截图已加入待发批次，可以查看原图。" if event.get("accepted")
                               else _SCREENSHOT_FAILURE_MESSAGES.get(event.get("error"), message))
                dialog = self._screenshot_dialog
                if command == "screenshot_submit_batch":
                    if (getattr(dialog, "submit_request", "") != event.get("request_id")
                            or event.get("session_id") != self._session_id):
                        return
                    del dialog.submit_request
                    self._refresh_screenshot_queue()
                    if event.get("accepted"):
                        if not self._pending_screenshots or dialog.submit_ids == tuple(
                                item["image_id"] for item in self._pending_screenshots):
                            dialog.accept()
                        return
                dialog.status.setText(message)
        elif kind == "answer_delta":
            text = str(event.get("text") or "")
            if not text:
                return
            if text.strip():
                self._resolve_error("ANSWER-PREPARE")
            first_body = (self._replace_on_delta or self._live.get("previous_body")
                          or not self._live["raw_text"] or self._live["raw_text"].isspace())
            if self._replace_on_delta:
                self._sections.clear()
                self._replace_on_delta = False
            section = str(event.get("section") or "detail")
            self._sections[section] = self._sections.get(section, "") + text
            if isinstance(answer_id := event.get("answer_id"), str) and answer_id:
                self._live.update(session_id=self._session_id, answer_id=answer_id)
            if self._live.get("previous_body"):
                if not text.strip() or section == "follow_up":
                    return
                del self._live["previous_body"]
            self._live.update(raw_text="\n\n".join(value for value in self._sections.values() if value), complete=False)
            if self.settings.reading_layout == "answer" or self.history_combo.currentIndex() == 0:
                if first_body or not self._batch_answer_display:
                    self._show_answer()
                else:
                    self._answer_display_pending = True
            elif first_body:
                self._update_answer_navigation_visibility()
            if self._phase != "answering":
                self._set_phase("answering")
            elif self._phase_text != "正在回答":
                self._show_phase_text("正在回答")
        elif kind == "answer_result":
            snapshot = event.get("snapshot") or {}
            if snapshot.get("session_id", self._session_id) != self._session_id:
                return
            text, complete = str(snapshot.get("raw_text") or ""), bool(snapshot.get("complete"))
            if self._phase == "recovering" and not text:
                return
            question = snapshot.get("question", self._live["question"])
            if text.strip():
                self._live.pop("previous_body", None)
            elif snapshot.get("previous_answer_text"):
                self._live["previous_body"] = str(snapshot["previous_answer_text"])
                self._live["update_failed"] = not snapshot.get("answer_updating")
            elif self._live.get("previous_body"):
                self._live["update_failed"] = True
            for key in ("question_id", "revision"):
                if key in snapshot:
                    self._live[key] = snapshot[key]
            self._live.update(session_id=self._session_id, question=str(question or ""),
                              raw_text=text, complete=complete, incomplete=not complete)
            self._live.update({key: snapshot.get(key) for key in (
                "answer_id", "project_id", "pack_epoch", "fixed_card_status", "fixed_card_id",
                "local_references", "manual", "answer_basis")})
            if complete and text:
                self._resolve_error("ANSWER-PREPARE")
                self._last_complete = dict(self._live)
            self._replace_on_delta = True
            self._update_history(snapshot.get("recent_answers", ()),
                                 project_id=snapshot.get("project_id"), pack_epoch=snapshot.get("pack_epoch"))
            self._show_answer()
            phase = str(snapshot.get("phase") or ("listening" if complete else self._phase))
            self._set_phase("answer_failed" if phase == "failed" else phase)
            if self._phase == "answer_failed" and event.get("status") == "failed" and event.get("code"):
                code = safe_deepseek_failure_code(event["code"])
                self._show_phase_text(f"回答失败 · {deepseek_failure_message(code)}（{code}）")
            timing = event.get("latency_ms")
            if complete and self._session_id and isinstance(timing, dict):
                self._last_latency = timing
                self._refresh_latency()
        elif kind == "answer_retry":
            answer_id = event.get("answer_id")
            if answer_id and self._live.get("answer_id") == answer_id and not self._live["complete"]:
                # The preceding attempt has closed. Its draft is no longer the
                # live body while the replacement waits for its first delta.
                self._sections.clear()
                self._replace_on_delta = True
                self._live["raw_text"] = ""
                self._live.pop("incomplete", None)
                if self._displayed_answer() is self._live:
                    self._show_answer()
                else:
                    self._update_answer_navigation_visibility()
        elif kind == "command_result" and event.get("command") == "manual_question":
            pending = self._pending_manual
            if (pending is not None and event.get("session_id") == self._session_id
                    and event.get("request_id") == pending[0]):
                self._pending_manual = None
                if event.get("accepted") is True:
                    for unchanged in pending[1]:
                        unchanged.clear()
                    self._resolve_error("MANUAL-QUESTION-REQUIRED")
                elif event.get("error") in ("MANUAL-QUESTION-REQUIRED", "MANUAL-ANSWER-DISABLED"):
                    self.apply_event({"kind": "error", "code": event["error"]})
                self._update_controls()
        elif kind == "command_result" and event.get("command") == "select_topic":
            self._complete_topic_selection(event)
        elif kind == "error":
            code = str(event.get("code") or "UNKNOWN")
            if code == "START-TRANSCRIPT-UNUSED":
                self._set_transcript_once_active(False, consumed=True)
            if code == "ANSWER-PREPARE" and self._phase == "preparing_answer":
                self._live["incomplete"] = True
                self._update_answer_navigation_visibility()
                if self._live.get("previous_body"):
                    self._live["update_failed"] = True
                    self._show_answer()
                self._set_phase("listening")
            families = ((('ANSWER-DISABLED',), "当前设置已关闭云端答题，语音识别仍可使用。"),
                        (('PHONE-DISABLED',), "当前设置已关闭手机连接。"),
                        (('CAPTURE-PROTECTION-',), "窗口隐身状态未确认。请检查窗口隐身开关后重试。"),
                        (('ASR-AUTHORIZATION', 'ASR-CREDENTIAL', 'ASR-PARAMETER'), "语音识别授权不可用，请检查密钥、余额或服务配置。"),
                        (('ASR-AUDIO-SOURCE',), "音频设备连接已中断。请重新连接原设备，或选择其他设备后开始新场。"),
                        (('ASR-AUDIO-ORIGINAL-UNAVAILABLE',), "原音频设备尚不可用。请重新连接，或在设置中选择设备后再开场。"),
                        (('ASR-INTERVIEWER-NOT-READY',), "本次面试官收音切换未执行，音频连接就绪后可重试。"),
                        (('ASR-CANDIDATE-NOT-READY',), "本人识别切换未执行，语音连接就绪后可重试。"),
                        (('SETTINGS-ANSWER-PREFERENCES-UNAPPLIED',), "偏好已保存，本场未能应用，将在下次开场生效。"),
                        (('SETTINGS-PHONE-READER-UNAPPLIED',), "手机 A 的偏好已保存，本场未能更新。"),
                        (('MANUAL-QUESTION-REQUIRED',), "请先输入问题，再提交提示。"),
                        (('MANUAL-ANSWER-DISABLED',), "本次未提交。当前场次已关闭云端答题，结束后可在设置中开启。"),
                        (('ASR-QUESTION-CAPACITY',), "题目或本场题答已达容量上限。识别原文仍可查看，这条内容未用于自动答题。"),
                        (('ASR-TRANSCRIPT-CAPACITY',), "本场转写容量已满，这条识别未保留。"),
                        (('SPOKEN-SUMMARY-UNAVAILABLE',), "较早的口述摘要暂未更新，转写和答题仍可继续。"),
                        (('SPOKEN-SUMMARY-SOURCE-LIMIT',), "有一段原文超过摘要输入上限，仍可在原文中查看。"),
                        (('ASR-NETWORK-PROBE-STALE', 'ASR-NETWORK-UNSTABLE'), "未能确认云识别连接稳定，请检查网络后手动开场。"),
                        (('ASR-CONNECT', 'ASR-RECEIVE', 'ASR-SEND', 'ASR-START'), "语音识别连接失败，请检查网络或稍后重试。"),
                        (('SCREEN-QUESTION-CAPACITY',), "本场题答容量已满，截图题未发送。"),
                        (('DIAGNOSTIC-WRITE',), "诊断报告保存失败，请检查日志目录的写入权限或剩余空间后重试。"),
                        (('PROCESS-',), "后台清理未完成，请点「复查清场」。仍失败请完全退出。"),
                         (('LOCAL-DATA-CLEANUP-UNCONFIRMED',), "后台任务未确认全部结束，请查看完全退出记录。"),
                        (('WORKER-NO-PROGRESS',), "本场后台连接中断，可导出诊断查看最后进展。"),
                        (('WORKER-COMMAND-TIMEOUT',), "本场后台操作超时，请等待清场和恢复。"),
                        (('PHONE-',), "手机连接尚未就绪，桌面可继续使用；请检查局域网连接。"),
                        (('START-PROJECT-UNAVAILABLE',), "当前项目资料不可用。请在设置中修复资料包，或明确选择其他项目。"),
                        (('START-FULL-PACK-CAPACITY',), "当前资料包太大，无法使用全包选材。请打开「设置 → 项目与选材」，"
                         "改用「普通选材」或「宽泛选材」并保存，再开始本场。"),
                         (('START-CONSENT-REQUIRED',), "请在「设置 → 云服务与模型 → 使用授权」确认用途后再试。"),
                         (('START-CONFIG-CHANGED',), "等待确认时设置已变更，请核对设置后重新开始。"),
                         (('START-DEEPSEEK-KEY-MISSING',), "请在「云服务与模型」中保存当前模型的密钥后再开始。"),
                         (('START-DEEPSEEK-KEY-READ',), "无法读取当前模型的密钥，请在「云服务与模型」中重新保存。"),
                        (('START-PORTABLE-PROJECT-REQUIRED',), "请打开「设置」中的「管理本地资料包」，导入并启用资料包。"),
                        (('START-PORTABLE-SETUP',), "首次使用请在设置里选择项目并保存。"),
                        (('START-PORTABLE-DATA-WRITE',), "资料目录不可写，请检查目录权限。"),
                        (('START-ASR-DISABLED',), "云语音识别已关闭。请在「设置 → 云服务与模型」启用并保存。"),
                        (('START-PORTABLE-ASR-REQUIRED',), "请在设置里填写自己的云 ASR 地址。"),
                        (('START-CONFIG-INVALID', 'SETTINGS-REPAIR-REQUIRED'),
                         "应用无法信任当前设置。请在设置中核对新选项，并用「保留损坏设置副本并保存」修复。"
                         "如果没有这个按钮，请重新打开应用并检查设置文件是否可读。"),
                        (('SETTINGS-REPAIR-CHANGED',), "设置文件在核对期间已变更。请重新打开助手后修复。"),
                        (('START-', 'SESSION-START'), "启动检查未通过，请检查设置或导出诊断。"))
            message = _SETTINGS_COMMIT_MESSAGES.get(code) or _SCREENSHOT_FAILURE_MESSAGES.get(code) or next(
                (text for prefixes, text in families if code.startswith(prefixes)), "操作未完成，请重试或导出诊断。")
            if code == "SESSION-CLOSE-UNCONFIRMED":
                message = ("本场已强制清空，可以开始下一场。部分服务未返回正常关闭确认。"
                           if event.get("local_session_force_cleared") is True
                           else "部分服务的关闭未得到确认。请查看诊断报告。")
            cleanup_code = event.get("cleanup_code")
            if code == "ANSWER-OWNER-FAILED" and event.get("answer_request_code"):
                request_code = safe_deepseek_failure_code(event["answer_request_code"])
                message = f"本场回答中止。{deepseek_failure_message(request_code)}（{request_code}）"
                if cleanup_code:
                    message += f"\n清理结果代码：{cleanup_code}"
            elif (code in {"ASR-AUDIO-SOURCE", "ASR-AUDIO-ORIGINAL-UNAVAILABLE"}
                  and cleanup_code == "SESSION-CLOSE-UNCONFIRMED"):
                message += f"\n部分服务的关闭未得到确认。清理结果代码：{cleanup_code}"
            if location := diagnostic_location(event.get("audio_capture_speaker"), event.get("stage")):
                message = location + "\n" + message
            if code in {"SPOKEN-SUMMARY-UNAVAILABLE", "SPOKEN-SUMMARY-SOURCE-LIMIT"}:
                # A background summary failure cannot replace a live audio or service alert.
                if (self._session_id and event.get("session_id", self._session_id) == self._session_id
                        and self._phase not in {"recovering", "failed", "stopped", "stopping", "exiting"}):
                    self.summary_warning.setText(message + "\n提示代码：" + code)
                    self.summary_warning.show()
                    self._summary_timer.start(6500)
                    self._refresh_compact_controls_caption()
                return
            self.error_label.setProperty("errorCode", code)
            self.error_label.setText(message + "\n错误代码：" + code)
            self.error_label.setToolTip("右键复制错误代码或查看最近报告")
            self.error_label.show()
            self._refresh_compact_controls_caption()

    def _show_temporary_loopback(self, event) -> None:
        name = event.get("temporary_loopback_name")
        self._temporary_loopback_name = name if isinstance(name, str) else ""
        if self._temporary_loopback_name and not self._interviewer_paused:
            self.audio_device_offer.setText(f"面试官收音已临时切换到「{name}」，原设备设置已保留。")
            self.audio_device_offer.show()
        else:
            self.audio_device_offer.hide()

    def _refresh_audio_gap_notice(self) -> None:
        notice = "ASR-LANE-RECONNECTING"
        if not self._audio_gap_notices:
            self._resolve_error(notice)
            return
        if not self.error_label.isHidden() and self.error_label.property("errorCode") != notice:
            return
        messages = []
        for speaker, code in self._audio_gap_notices.items():
            role = "本人" if speaker == "candidate" else "面试官"
            cause = {"ASR-CONNECTION-LOST": "语音识别连接中断，正在重连",
                     "ASR-AUDIO-SOURCE": "收音设备失去连接，正在恢复"}.get(code, "收音出现断续，正在恢复")
            messages.append(f"{role}{cause}")
        self.error_label.setProperty("errorCode", notice)
        self.error_label.setText(
            "。".join(messages)
            + "。本场进度保留，重连后将按顺序补识别已缓存的声音。"
        )
        self.error_label.show()
        self._refresh_compact_controls_caption()

    def _show_local_error(self, code: str) -> None:
        self.local_error.emit(code)
        self.apply_event({"kind": "error", "code": code})

    def _resolve_error(self, code: str | None) -> None:
        if self.error_label.property("errorCode") == code:
            self.error_label.setProperty("errorCode", None)
            self.error_label.clear()
            self.error_label.hide()
            self._refresh_compact_controls_caption()
            if self._audio_gap_notices:
                self._refresh_audio_gap_notice()

    def _show_error_actions(self, position) -> None:
        code = self.error_label.property("errorCode")
        if not code:
            return
        menu = QMenu(self.error_label)
        copy = menu.addAction("复制错误代码")
        reports = menu.addAction("查看最近报告")
        selected = menu.exec(self.error_label.mapToGlobal(position))
        # The nested event loop can outlive the error or its entire window.
        if not isValid(menu):
            return
        menu.deleteLater()
        if not isValid(self) or not isValid(self.error_label) or self.error_label.property("errorCode") != code:
            return
        if selected is copy:
            QApplication.clipboard().setText(code)
        elif selected is reports:
            self._command("diagnostic")

    def _bind_diagnostic_actions(self, dialog, key):
        # Reuse the native dialog, but a queued click belongs only to the preview it came from.
        for row in (dialog.preview_actions, dialog.history_actions):
            while row.count():
                old = row.itemAt(0).widget()
                old.setEnabled(False)
                if old.menu() is not None:
                    old.menu().hide()
                old.hide()
                old.setObjectName("")
                row.removeWidget(old)
                old.deleteLater()

        def current():
            return dialog.isVisible() and dialog.property("previewId") == key and not self._exit_pending

        dialog.detail = QPushButton(dialog.action_panel)
        dialog.detail.setObjectName("diagnosticToggleDetail")
        dialog.detail.clicked.connect(
            lambda: current() and self._command("diagnostic_detail", enabled=not dialog.property("detailed")))
        copy = QPushButton("复制脱敏报告", dialog.action_panel)
        copy.setObjectName("diagnosticCopyReport")
        copy.clicked.connect(lambda: current() and QApplication.clipboard().setText(dialog.report.toPlainText()))
        dialog.export = QPushButton("导出诊断", dialog.action_panel)
        dialog.export.setObjectName("diagnosticExport")
        dialog.export.clicked.connect(lambda: current() and self._command("diagnostic_export", preview_id=key))
        for button in (dialog.detail, copy, dialog.export):
            dialog.preview_actions.addWidget(button)
        dialog.recent = QPushButton("最近自动报告", dialog.action_panel)
        dialog.recent.setObjectName("diagnosticRecentReports")
        dialog.recent.setMenu(QMenu(dialog.recent))
        dialog.directory = QPushButton("打开报告目录", dialog.action_panel)
        dialog.directory.setObjectName("diagnosticReportDirectory")
        dialog.directory.clicked.connect(
            lambda: current() and QDesktopServices.openUrl(QUrl.fromLocalFile(dialog.property("reportDirectory"))))
        for button in (dialog.recent, dialog.directory):
            dialog.history_actions.addWidget(button)

    def _show_diagnostic_preview(self, event: dict) -> None:
        dialog = parked_transient(self, QDialog, "diagnosticPreview")
        if dialog is None:
            dialog = _DiagnosticPreviewDialog(self)
            dialog.preferred_size = (570, 420)
            dialog.setObjectName("diagnosticPreview")
            dialog.setWindowTitle("诊断与复现报告")
            layout = QVBoxLayout(dialog)
            body = QVBoxLayout(scroll_dialog_body(layout))
            body.setContentsMargins(0, 0, 0, 0)
            dialog.scope = QLabel(dialog)
            dialog.scope.setTextFormat(Qt.TextFormat.PlainText)
            dialog.scope.setWordWrap(True)
            dialog.report = QPlainTextEdit(dialog)
            dialog.report.setReadOnly(True)
            body.addWidget(dialog.scope)
            body.addWidget(settings_note("自动生成的报告只保存在本机。导出包含故障与运行信息，"
                                         "不写入音频、截图、题答、密钥或配对链接。", dialog))
            body.addWidget(dialog.report, 1)
            # Keep one stable child for capture protection to conceal and restore.
            dialog.action_panel = QWidget(dialog)
            controls = QVBoxLayout(dialog.action_panel)
            controls.setContentsMargins(0, 0, 0, 0)
            dialog.preview_actions = ActionRows()
            controls.addLayout(dialog.preview_actions)
            dialog.history_actions = ActionRows()
            controls.addLayout(dialog.history_actions)
            layout.addWidget(dialog.action_panel)

            def closed(_):
                dialog.recent.menu().hide()
                key = dialog.property("previewId")
                dialog.setProperty("previewId", None)
                if key:
                    self._command("diagnostic_closed", preview_id=key)

            dialog.finished.connect(closed)
        # A retired preview is deliberately parked with updates disabled and
        # opacity zero.  Hide it before normalizing those values so a rapid
        # END -> START never relies on Qt emitting another Show event for an
        # already-visible child.
        if dialog.isVisible():
            dialog.hide()
        dialog.setUpdatesEnabled(True)
        dialog.setWindowOpacity(1.0)
        self._bind_diagnostic_actions(dialog, event["preview_id"])
        if not self.admit_sensitive_popup(dialog):
            dialog.hide()
            return
        detailed = event["detailed"]
        minutes = event["detail_minutes"]
        remaining = event["detail_seconds_remaining"]
        status = (f"本场详细记录已开启，预览时约剩余 {remaining} 秒。"
                  if detailed else "当前使用默认诊断范围。")
        scope = ["导出将包含", *(f"• {category}" for category in event["categories"]), status]
        dialog.scope.setText("\n".join(scope))
        dialog.setProperty("previewId", event["preview_id"])
        dialog.setProperty("detailed", detailed)
        dialog.detail.setText("停止本场详细记录" if detailed else f"开启详细记录（{minutes} 分钟）")
        dialog.detail.setEnabled(detailed or event["detail_available"])
        self._update_diagnostic_preview(dialog, {"writing": False, **event})
        self._retire_diagnostic_windows(keep=dialog)
        if dialog.isMinimized():
            dialog.showNormal()
        else:
            dialog.show()
        dialog.raise_()

    @staticmethod
    def _update_diagnostic_preview(dialog, event):
        if not isinstance(event, dict):
            return
        if "writing" in event:
            dialog.export.setText("正在导出…" if event["writing"] else "导出诊断")
            dialog.export.setEnabled(not event["writing"])
        if "reproduction" not in event:
            return
        text = "\n\n".join(
            value for value in (event.get("overview"), event.get("reproduction"))
            if isinstance(value, str) and value
        )
        if dialog.report.toPlainText() != text:
            dialog.report.setPlainText(text)
        dialog.recent.setText("正在读取…" if event.get("reading") else "最近自动报告")
        recent = dialog.recent.menu()
        recent.clear()
        recent_reports = event.get("recent_reports", ())
        if not isinstance(recent_reports, (list, tuple)):
            recent_reports = ()
        for path in recent_reports:
            if not isinstance(path, str):
                continue
            name = Path(path).stem.removeprefix("session-diagnostic-")
            pieces = name.split("-", maxsplit=2)
            if len(pieces) != 3:
                continue
            date, clock, identifier = pieces
            title = f"{date[:4]}-{date[4:6]}-{date[6:]} {clock[:2]}:{clock[2:4]}:{clock[4:]} · {identifier[:6]}"
            recent.addAction(title, lambda _checked=False, path=path, key=dialog.property("previewId"):
                             dialog.isVisible() and dialog.property("previewId") == key
                             and QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        dialog.recent.setEnabled(bool(recent.actions()))
        directory = event.get("report_directory", "")
        if not isinstance(directory, str):
            directory = ""
        dialog.setProperty("reportDirectory", directory)
        dialog.directory.setEnabled(bool(directory))

    def _show_diagnostic_path(self, path: str, timeline: str = "") -> None:
        self._resolve_error("DIAGNOSTIC-WRITE")
        dialog = parked_transient(self, DiagnosticReportDialog, "diagnosticReport")
        if dialog is None:
            dialog = DiagnosticReportDialog(self)
        if dialog.isVisible():
            dialog.hide()
        dialog.setUpdatesEnabled(True)
        dialog.setWindowOpacity(1.0)
        if not self.admit_sensitive_popup(dialog):
            dialog.hide()
            return
        dialog.set_report(path, timeline if isinstance(timeline, str) else "")
        self._retire_diagnostic_windows(keep=dialog)
        if dialog.isMinimized():
            dialog.showNormal()
        else:
            dialog.show()
        dialog.raise_()

    def _take_screenshot(self) -> None:
        if not self.buttons["截屏"].isEnabled():
            return
        request_id = self._pending_screenshot_capture = uuid4().hex
        self._update_controls()
        self._command("screenshot_capture", request_id=request_id)

    def _clear_screenshot_queue(self) -> None:
        self._pending_screenshots = ()
        self._pending_screenshot_capture = None
        self.image_voice_notice.clear()
        self.image_voice_notice.hide()
        if self._screenshot_dialog is not None:
            self._screenshot_dialog.reject()
        self._refresh_screenshot_queue()

    def _open_screenshot_queue(self) -> None:
        if self._screenshot_dialog is not None:
            if self.admit_sensitive_popup(self._screenshot_dialog):
                self._screenshot_dialog.show()
                self._screenshot_dialog.raise_()
            return
        dialog = WorkAreaDialog(self)
        dialog.preferred_size = (490, 420)
        self._screenshot_dialog = dialog
        # Keep the native shell hidden while the complete queue form is built.
        # Capture admission must happen after the last child and close handler
        # are attached.  Calling it on the empty dialog can create a short
        # lived blank shell on Windows when ``winId()`` is materialized.
        dialog.setUpdatesEnabled(False)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setWindowTitle("待发截图")
        layout = QVBoxLayout(dialog)
        dialog.status = QLabel()
        dialog.status.setTextFormat(Qt.TextFormat.PlainText)
        dialog.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        dialog.status.setWordWrap(True)
        layout.addWidget(dialog.status)
        dialog.items = QListWidget()
        dialog.items.setWordWrap(True)
        dialog.items.setResizeMode(QListWidget.ResizeMode.Adjust)
        dialog.items.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        dialog.items.setIconSize(dialog.items.iconSize().expandedTo(QPixmap(120, 70).size()))
        layout.addWidget(dialog.items, 1)
        actions = ActionRows(fill_width=True, balance=True)
        preview = dialog.preview_button = QPushButton("查看原图")
        preview.setEnabled(False)

        def request_preview():
            item = dialog.items.currentItem()
            if item is not None and not hasattr(dialog, "preview_request"):
                request_id, image_id = uuid4().hex, item.data(Qt.ItemDataRole.UserRole)
                dialog.preview_request = request_id, image_id
                preview.setEnabled(False)
                self._command("screenshot_preview", request_id=request_id, image_id=image_id)

        preview.clicked.connect(request_preview)
        dialog.items.itemDoubleClicked.connect(request_preview)
        dialog.items.currentItemChanged.connect(
            lambda item: preview.setEnabled(item is not None and not hasattr(dialog, "preview_request")))
        actions.addWidget(preview)
        remove = QPushButton("移除选中")
        remove.setEnabled(False)
        dialog.items.currentItemChanged.connect(lambda item, previous: remove.setEnabled(item is not None))

        def remove_selected():
            item = dialog.items.currentItem()
            if item is None or hasattr(dialog, "remove_request"):
                return
            request_id = uuid4().hex
            dialog.remove_request = request_id
            remove.setEnabled(False)
            self._command("screenshot_remove", request_id=request_id,
                          image_id=item.data(Qt.ItemDataRole.UserRole))

        remove.clicked.connect(remove_selected)
        actions.addWidget(remove)
        clear = QPushButton("清空待发")
        clear.clicked.connect(self._confirm_clear_screenshots)
        actions.addWidget(clear)
        submit = dialog.submit_button = QPushButton("发送这批")

        def submit_batch():
            request_id = uuid4().hex
            dialog.submit_request = request_id
            dialog.submit_ids = tuple(item["image_id"] for item in self._pending_screenshots)
            submit.setEnabled(False)
            self._command("screenshot_submit_batch", request_id=request_id, confirmed_image_ids=dialog.submit_ids)

        submit.clicked.connect(submit_batch)
        actions.addWidget(submit)
        layout.addLayout(actions)

        def closed(_result: int) -> None:
            self._screenshot_dialog = None
            confirmation = visible_transient(dialog, QMessageBox, "clearScreenshots")
            if confirmation is not None:
                confirmation.reject()
            image_preview = visible_transient(dialog, WorkAreaDialog, "captureImagePreview")
            if image_preview is not None:
                image_preview.reject()

        dialog.finished.connect(closed)
        self._refresh_screenshot_queue()
        if not self.admit_sensitive_popup(dialog):
            self._screenshot_dialog = None
            dialog.deleteLater()
            return
        dialog.setUpdatesEnabled(True)
        dialog.show()

    def _confirm_clear_screenshots(self) -> None:
        dialog, session_id = self._screenshot_dialog, self._session_id
        image_ids = tuple(image["image_id"] for image in self._pending_screenshots)
        if dialog is None or not session_id or not image_ids:
            return
        existing = visible_transient(dialog, QMessageBox, "clearScreenshots")
        if existing is not None:
            existing.raise_()
            return
        confirm = QMessageBox(
            QMessageBox.Icon.Question, "清空待发截图", f"清空这 {len(image_ids)} 张截图？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, dialog,
        )
        confirm.setObjectName("clearScreenshots")
        confirm.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        confirm.setModal(False)
        confirm.button(QMessageBox.StandardButton.Yes).setText("清空")
        confirm.button(QMessageBox.StandardButton.Cancel).setText("取消")
        if not self.admit_sensitive_popup(confirm):
            confirm.deleteLater()
            return

        def finished(selected: int) -> None:
            if (selected == QMessageBox.StandardButton.Yes and confirm.objectName() == "clearScreenshots"
                    and self._session_id == session_id and self._screenshot_dialog is dialog):
                request_id = uuid4().hex
                dialog.clear_request = request_id
                self._command("screenshot_clear", request_id=request_id,
                              confirmed_image_ids=image_ids)

        confirm.finished.connect(finished)
        confirm.show()

    def _refresh_screenshot_queue(self) -> None:
        sources = {"primary": "主显示器全屏", "display": "指定显示器", "window": "指定窗口"}

        def details(image):
            size = f"{image['width']} × {image['height']}"
            source = sources.get(image.get("source_kind"))
            return f"{size} · {source}" if source else size

        button = self.buttons["待发截图"]
        thumbnail = QPixmap()
        if self._pending_screenshots:
            latest = self._pending_screenshots[-1]
            thumbnail.loadFromData(latest["thumbnail_png"], "PNG")
            button.setToolTip(f"{len(self._pending_screenshots)} 张待发 · 末张 {details(latest)}")
        else:
            button.setToolTip("没有待发截图")
        button.setIconSize(QSize(42, 26))
        button.setIcon(QIcon(thumbnail))
        if self._work_area is not None:
            self._layout_session_window(self.size())
        dialog = self._screenshot_dialog
        if dialog is None:
            return
        selected = dialog.items.currentItem()
        selected_id = selected.data(Qt.ItemDataRole.UserRole) if selected else None
        dialog.items.clear()
        dialog.submit_button.setEnabled(bool(self._pending_screenshots) and not hasattr(dialog, "submit_request"))
        warnings = {"empty": "可能为空图", "low_resolution": "分辨率较低", "duplicate": "可能重复"}
        for index, image in enumerate(self._pending_screenshots, 1):
            title = f"{index} · {details(image)}"
            notes = [warnings[code] for code in image["warnings"] if code in warnings]
            item = QListWidgetItem(title + ("\n" + "、".join(notes) if notes else ""))
            item.setData(Qt.ItemDataRole.UserRole, image["image_id"])
            pixmap = QPixmap()
            if pixmap.loadFromData(image["thumbnail_png"], "PNG"):
                item.setIcon(QIcon(pixmap))
            dialog.items.addItem(item)
            if image["image_id"] == selected_id:
                dialog.items.setCurrentItem(item)
        from ..application.screenshot_destination import screenshot_model_label

        count = len(self._pending_screenshots)
        model = screenshot_model_label(self.settings)
        dialog.status.setText(f"{count} 张待发 · {model}\n桌面点「发送这批」，手机 B 长按或快双击发送整批。"
                              if count else "没有待发截图")

    def _displayed_answer(self) -> dict:
        if self.settings.reading_layout == "answer":
            return self._live
        return self.history_combo.currentData() or self._live

    def _show_answer(self, *, reset_scroll: bool = False) -> None:
        self._answer_display_pending = False
        data = self._displayed_answer()
        question = data["question"] or "等待问题"
        title = f"手动请求 · {question}" if data.get("manual") is True else question
        if data.get("previous_body"):
            status = "更新未完成，以下为旧稿" if data.get("update_failed") else "正在更新，以下为旧稿"
            title = f"{status} · {title}"
        if self.question_label.text() != title:
            self.question_label.setText(title)
            self.question_label.setToolTip(title)
        identity = (data.get("session_id", self._session_id), data.get("answer_id"))
        # The same flag that retires the delta buffer switches the live body to its terminal presentation.
        streaming = data is self._live and not self._replace_on_delta and bool(data["raw_text"])
        self.answer_view.set_answer(data.get("previous_body") or data["raw_text"],
                                    complete=data["complete"], identity=identity,
                                    streaming=streaming)
        if data["complete"]:
            self._refresh_answer_outline(data["raw_text"])
        else:
            self._clear_answer_outline()
        self._show_reference_status(data)
        self._update_answer_navigation_visibility()
        if reset_scroll:
            self.answer_view.horizontalScrollBar().setValue(0)
            self.answer_view.verticalScrollBar().setValue(0)

    def _update_answer_navigation_visibility(self, width: int | None = None) -> None:
        # Reading history must never obscure an incoming live question. Keep this row
        # with the reading surfaces even when compact mode hides the settings scroller.
        review = self.history_combo.currentIndex() > 0 and self.settings.reading_layout != "answer"
        selected = self.history_combo.currentData() if review else None
        newer = (selected is not None and self._live.get("question")
                 and selected.get("answer_id") != self._live.get("answer_id"))
        caption = "只读回看"
        if newer:
            caption = ("新题已答" if self._live["complete"] else "新题未完成" if self._live.get("incomplete")
                       else "新题作答中" if self._live["raw_text"].strip() else "新题待答")
        self.history_label.setText(caption)
        refresh_widget_property(self.history_label, "state", "danger" if newer else "")
        self.latest_answer.setVisible(review)
        self._answer_navigation.setVisible(not self.history_label.isHidden() or not self.answer_outline.isHidden())

    def _return_to_latest_answer(self) -> None:
        self.history_combo.setCurrentIndex(0)
        self.answer_view.verticalScrollBar().setValue(0)

    def _clear_answer_outline(self) -> None:
        # A popup is a separate window. Hiding its button leaves the old table actions live.
        if self._outline_raw is None:
            return
        self._outline_raw = None
        menu = self.answer_outline.menu()
        menu.hide()
        menu.clear()
        self.answer_outline.hide()

    def _answer_headings(self):
        document = self.answer_view.document()
        headings = []
        block = document.begin()
        while block.isValid() and len(headings) < 24:
            if block.blockFormat().headingLevel() and block.text().strip():
                headings.append((self.answer_view.block_text(block), block.position()))
            block = block.next()
        return headings

    def _refresh_answer_outline(self, raw_text: str) -> None:
        menu = self.answer_outline.menu()
        if self._outline_raw == raw_text:
            self.answer_outline.setVisible(bool(menu.actions()))
            return
        self._outline_raw = raw_text
        headings = self._answer_headings()
        menu.hide()
        menu.clear()
        if len(headings) >= 2 and self.answer_view.document().blockCount() >= 8:
            for index, (title, _) in enumerate(headings):
                menu.addAction(title[:96], lambda _checked=False, index=index: self._jump_to_answer_heading(index))
        if "|" in raw_text:
            slots = EquationSlots()
            tables = [part for part in render_answer_blocks(
                raw_text, math_renderer=slots, reading_mode="desktop") if part.startswith("<table")]
            for index, table in enumerate(tables[:12], 1):
                menu.addAction(f"单独查看表格 {index}",
                               lambda _checked=False, html=table: self._show_answer_table(html, slots))
        self.answer_outline.setText("答案目录" if len(headings) >= 2 else "查看表格")
        self.answer_outline.setVisible(bool(menu.actions()))

    def _jump_to_answer_heading(self, index: int) -> None:
        # Responsive formula tables can change all subsequent text offsets on resize.
        headings = self._answer_headings()
        if not 0 <= index < len(headings):
            return
        position = headings[index][1]
        view = self.answer_view
        cursor = QTextCursor(view.document())
        cursor.setPosition(position)
        view.setTextCursor(cursor)
        bar = view.verticalScrollBar()
        bar.setValue(bar.value() + view.cursorRect(cursor).top() - round(view.document().documentMargin()))

    def _show_answer_table(self, html: str, slots: EquationSlots | None = None) -> None:
        data = self._displayed_answer()
        origin = (self._session_id, data.get("answer_id"), data.get("question_id"))
        previous = visible_transient(self, WorkAreaDialog, "answerTable")
        if previous is not None:
            if previous.table_origin == origin and previous.table_html == html:
                previous.raise_()
                return
            previous.reject()
        dialog = WorkAreaDialog(self)
        dialog.table_origin = origin
        dialog.table_html = html
        dialog.setObjectName("answerTable")
        dialog.preferred_size = (720, 420)
        dialog.setWindowTitle("答案表格")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        table_view = AnswerDocumentView(dialog)
        table_view.set_appearance(self.settings.reading_font_size, self.settings.reading_line_height,
                                  self.settings.reading_theme, *self._desktop_fonts)
        table_view.set_rendered(html, slots or EquationSlots())
        layout.addWidget(table_view)
        close = QPushButton("关闭", dialog)
        connect_qt(close, "clicked()", dialog, "accept()")
        layout.addWidget(close)
        if self.admit_sensitive_popup(dialog):
            dialog.open()
        else:
            dialog.deleteLater()

    def _show_reference_status(self, data):
        complete = data.get("complete", False)
        fixed = format_fixed_card_status(data.get("fixed_card_status"), data.get("fixed_card_id")) if complete else ""
        basis = format_answer_basis(complete=complete, references=data.get("local_references"),
                                    basis=data.get("answer_basis", ""))
        self._reference_status = " · ".join(filter(None, (fixed, basis)))
        if (self._sources_dialog is not None
                and self._sources_dialog.display_identity != self._answer_sources_identity(data)):
            self._sources_dialog.close()

    def _add_answer_reference_actions(self, menu):
        data = self._displayed_answer()
        can_open = bool(self.material_paths and self._answer_sources_identity(data))
        if self._reference_status or can_open:
            menu.addSeparator()
        if self._reference_status:
            menu.addAction(self._reference_status).setEnabled(False)
        if can_open:
            identity = self._answer_sources_identity(data)
            def open_current():
                if self._answer_sources_identity(self._displayed_answer()) == identity:
                    self._open_answer_sources()
            menu.addAction("本题资料来源", open_current)

    def _answer_sources_identity(self, data):
        references = data.get("local_references")
        if not data.get("complete") or not references:
            return None
        answer = data.get("answer_id") or (data.get("question"), data.get("raw_text"))
        return (data.get("session_id", self._session_id), data.get("project_id"), data.get("pack_epoch"),
                answer, tuple(tuple(item) for item in references))

    def _open_answer_sources(self):
        if self._local_data_stop_requested.is_set() or self._exit_pending:
            return
        data = self._displayed_answer()
        if self.material_paths is None or not data.get("complete") or not data.get("local_references"):
            return
        if self._sources_dialog is not None:
            if self.admit_sensitive_popup(self._sources_dialog):
                self._sources_dialog.show()
                self._sources_dialog.raise_()
            return
        dialog = AnswerSourcesDialog(self.material_paths, dict(data), self,
                                     begin_read=self._begin_answer_source_read,
                                     stop_requested=self._local_data_stop_requested)
        if not self.admit_sensitive_popup(dialog):
            dialog.deleteLater()
            return
        dialog.display_identity = self._answer_sources_identity(data)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _status: setattr(self, "_sources_dialog", None))
        self._sources_dialog = dialog
        dialog.open()

    def _begin_answer_source_read(self) -> Future[tuple[object, Exception | None]] | None:
        if self._local_data_stop_requested.is_set() or self._exit_pending:
            return None
        previous = self._source_read
        if previous is not None and (not previous.done() or isinstance(previous.result()[1], MaterialVersionCleanupError)):
            return None
        # The original read belongs to the desktop even if its answer or dialog is retired.
        completion = self._source_read = Future()
        return completion

    def _update_history(self, answers, *, project_id=None, pack_epoch=None) -> None:
        selected = self.history_combo.currentData()
        selected_id = selected.get("answer_id") if selected else None
        self.history_combo.blockSignals(True)
        self.history_combo.clear()
        self.history_combo.addItem("最新", None)
        for answer in reversed(tuple(answers)[-8:]):
            if not answer.get("complete") or not answer.get("answer_id"):
                continue
            data = {"answer_id": str(answer["answer_id"]), "question": str(answer.get("question") or ""),
                    "raw_text": str(answer.get("raw_text") or ""), "complete": True,
                    "session_id": self._session_id}
            data.update(project_id=project_id, pack_epoch=pack_epoch, **{
                key: answer.get(key) for key in ("fixed_card_status", "fixed_card_id", "local_references",
                                                 "manual", "answer_basis")})
            self.history_combo.addItem(data["question"].replace("\n", " ")[:160] or "完整答案", data)
            self.history_combo.setItemData(self.history_combo.count() - 1, data["question"], Qt.ItemDataRole.ToolTipRole)
            if data["answer_id"] == selected_id:
                self.history_combo.setCurrentIndex(self.history_combo.count() - 1)
        self.history_combo.blockSignals(False)
        self.history_combo.setEnabled(self.history_combo.count() > 1)

    def _retire_history_answer(self, answer_id: str | None, *, history_event: dict | None = None) -> bool:
        if table := visible_transient(self, WorkAreaDialog, "answerTable"):
            scene, answer, question = table.table_origin
            if scene == self._session_id and (
                    (answer_id and answer == answer_id)
                    or (not answer_id and question and history_event
                        and history_event.get("replaces_visible_answer")
                        and question == history_event.get("question_id"))):
                table.reject()
        if not answer_id:
            return False
        history = self.history_combo
        selected = history.currentData()
        selection_retired = bool(selected and selected["answer_id"] == answer_id)
        if history_event is not None and "recent_answers" in history_event:
            self._update_history(history_event["recent_answers"], project_id=history_event.get("project_id"),
                                 pack_epoch=history_event.get("pack_epoch"))
        else:
            for index in range(1, history.count()):
                if history.itemData(index)["answer_id"] == answer_id:
                    prior_signal_state = history.blockSignals(True)
                    history.removeItem(index)
                    if selection_retired:
                        history.setCurrentIndex(0)
                    history.blockSignals(prior_signal_state)
                    history.setEnabled(history.count() > 1)
                    break
        if self._last_complete and self._last_complete.get("answer_id") == answer_id:
            latest = history.itemData(1) if history.count() > 1 else None
            self._last_complete = {**latest, "session_id": self._session_id} if latest else None
        return selection_retired

    def _set_topics(self, topics) -> None:
        for button in self._topic_buttons():
            button.setEnabled(False)
            self.topic_layout.removeWidget(button)
            self.topic_strip.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.topic_group.deleteLater()
        self.topic_group = QButtonGroup(self)
        choices = [(topic.get("id"), topic.get("label")) if isinstance(topic, dict) else topic for topic in topics]
        if not choices:
            return
        clear = "清除主题"
        if (self.settings.active_project_id in self.course_projects and len(choices) == 1
                and str(choices[0][1]).startswith("启用")):
            clear = "停用" + str(choices[0][1])[2:]
        for topic_id, label in (*choices, ("", clear)):
            button = QPushButton(str(label))
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.setCheckable(True)
            button.setToolTip(str(label))
            button.setAccessibleName(str(label))
            button.setProperty("topic_id", str(topic_id))
            self.topic_group.addButton(button)
            button.setChecked(str(topic_id) == self._confirmed_topic_id)
            button.setProperty("topicButton", True)
            button.clicked.connect(lambda checked=False, item=button: self._request_topic_selection(item))
            if topic_id:
                self.topic_layout.addWidget(button)
            else:
                button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                self.topic_strip.addWidget(button, alignment=Qt.AlignmentFlag.AlignTop)
        self._layout_topic_buttons()

    def _layout_topic_buttons(self) -> None:
        buttons = self._topic_buttons()
        if len(buttons) < 2:
            return
        topics, clear = buttons[:-1], buttons[-1]
        width = max(1, self._session_scroll.viewport().width() - clear.sizeHint().width() - self.topic_strip.spacing())
        spacing = self.topic_layout.horizontalSpacing()
        columns = min(len(topics), max(1, (width + spacing) // (135 + spacing)))
        cell = (width - spacing * (columns - 1)) // columns
        for index, button in enumerate(topics):
            button.ensurePolished()
            label = button.accessibleName()
            button.setText(button.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, max(1, cell - 24)))
            self.topic_layout.removeWidget(button)
            self.topic_layout.addWidget(button, index // columns, index % columns)

    def _show_confirmed_topic(self) -> None:
        for button in self._topic_buttons():
            if button.property("topic_id") == self._confirmed_topic_id:
                button.setChecked(True)
                break

    def _clear_manual_topic(self) -> None:
        self._confirmed_topic_id = ""
        self._pending_topic = None
        if self.topic_layout.count():
            self._set_topics(())
        self.topic_status.clear()
        self.topic_status.hide()

    def _request_topic_selection(self, button: QPushButton) -> None:
        # Old Qt senders may still have queued clicks while a successor reuses the same topic IDs.
        if button not in self._topic_buttons() or not button.isEnabled():
            return
        self._show_confirmed_topic()  # Undo Qt's automatic check until the worker replies.
        if self._pending_topic is not None or not self._session_id:
            return
        topic_id, request_id = button.property("topic_id"), uuid4().hex
        self._pending_topic = request_id, topic_id
        self.topic_status.setText(f"等待后台确认 · {button.text()}")
        self.topic_status.show()
        self._update_controls()
        self._command("select_topic", request_id=request_id, topic_id=topic_id)

    def _complete_topic_selection(self, event: dict) -> None:
        if (self._pending_topic is None or event.get("session_id") != self._session_id
                or event.get("request_id") != self._pending_topic[0]):
            return
        accepted = event.get("accepted")
        topic_id = self._pending_topic[1]
        if accepted is True and event.get("topic_id") == topic_id:
            self._confirmed_topic_id = topic_id
            self._show_confirmed_topic()
            self.topic_status.clear()
            self.topic_status.hide()
        elif accepted is False:
            self.topic_status.setText("未能更改主题，请重试。")
        else:
            return
        self._pending_topic = None
        self._update_controls()

    def _topic_buttons(self):
        return self.topic_group.buttons()

    def _group_interviewer_sources(self, event: dict) -> None:
        turn, sources = event.get("interviewer_turn"), event.get("interviewer_sources")
        if type(turn) is not int or turn >= 0 or not isinstance(sources, (tuple, list)):
            return
        keys = {tuple(key) for key in sources if isinstance(key, (tuple, list)) and len(key) == 4
                and all(isinstance(part, (str, int)) for part in key)}
        changed = False
        for idx, item in enumerate(self._transcripts):
            if (item.speaker == "interviewer" and item.source_key is not None
                    and tuple(item.source_key) in keys and item.display_turn != turn):
                self._transcripts[idx] = replace(item, display_turn=turn)
                changed = True
        if changed:
            self._show_transcripts()

    def _receive_transcript(self, event: dict) -> None:
        fragment = _TranscriptFragment(str(event.get("speaker") or "interviewer").lower(),
                                       str(event.get("raw_text") or ""), event.get("source_key"),
                                       event.get("revision", 0), event.get("display_turn", 0),
                                       event.get("capture_start_ns"))
        if fragment.source_key is not None:
            for index, previous in enumerate(self._transcripts):
                if previous.source_key == fragment.source_key:
                    if fragment.revision > previous.revision:
                        if previous.display_turn < 0 and fragment.display_turn >= 0:
                            fragment = replace(fragment, display_turn=previous.display_turn)
                        self._transcripts[index] = fragment
                        self._show_transcripts()
                    return
        self._transcripts.append(fragment)
        if fragment.speaker == "interviewer":
            self._pending_interviewer_text = True
        self._show_transcripts()

    def _clear_transcript_preview(self, event: dict) -> bool:
        speaker = str(event.get("speaker") or "interviewer").lower()
        preview = self._transcript_preview.get(speaker)
        if preview and preview[0] == event.get("utterance_id"):
            del self._transcript_preview[speaker]
            return True
        return False

    def _transcript_rows(self, show_candidate: bool):
        fragments = [item for item in self._transcripts if show_candidate or item.speaker != "candidate"]
        if not all(type(item.capture_start_ns) is int for item in fragments):
            return confirmed_display_rows((item.speaker.upper(), item.text, item.display_turn) for item in fragments)
        # The two ASR lanes may finalize out of order. Group only adjacent speech
        # within a turn so a later reply cannot jump ahead of an interruption.
        fragments.sort(key=lambda item: item.capture_start_ns)
        return confirmed_display_rows(
            (item.speaker.upper(), item.text, item.display_turn if item.display_turn < 0 else group)
            for group, (_, run) in enumerate(groupby(fragments, key=lambda item: (item.speaker, item.display_turn)))
            for item in run
        )

    def _show_transcripts(self, *, previews_only: bool = False) -> None:
        self._update_transcript_visibility()
        with self.transcript_view.preserve_scroll():
            self._render_transcripts(previews_only)
        self._update_transcript_follow_button()

    def _render_transcripts(self, previews_only: bool) -> None:
        view = self.transcript_view
        document = view.document()
        bar = view.verticalScrollBar()
        bookmark = self._transcript_anchor
        holding = bookmark is not None
        show_candidate = self.settings.show_candidate_transcript and not self._candidate_muted
        previews = []
        for speaker, (_, text) in self._transcript_preview.items():
            if show_candidate or speaker != "candidate":
                previews.append(("本人听写中：" if speaker == "candidate" else "面试官听写中：") + text)
        preview = "\n".join(previews)
        cursor = view.textCursor()
        start = self._transcript_preview_start
        replacement = None
        # Rebuild when Qt may drop old blocks or a selection reaches the preview.
        if (previews_only and start is not None and "\r" not in preview
                and document.blockCount() + len(preview.splitlines()) < view.maximumBlockCount()
                and (not cursor.hasSelection() or cursor.selectionEnd() <= start)):
            replacement = QTextCursor(document)
            replacement.setPosition(start)
            replacement.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
            text = ("\n" + preview) if start and preview else preview
            previous = QTextDocumentFragment(replacement).toPlainText()
            if not holding and not text.startswith(previous):
                # A changed rather than extended tail may repaginate the last
                # wrapped lines. A full Qt layout preserves the followed viewport.
                replacement = None
        if replacement is None:
            rows = self._transcript_rows(show_candidate)
            lines = [("本人原文：" if speaker == TranscriptSpeaker.CANDIDATE else "面试官原文：") + text
                     for speaker, text in rows]
            suffix = ("\n" + preview) if lines and preview else preview
            text = "\n".join(lines) + suffix
            previous = view.toPlainText()
        if text == previous:
            if replacement is None:
                self._transcript_preview_start = None
            return
        hold = holding and bool(text or (replacement is not None and start))
        # A live preview can change even before the current reading point
        # (e.g. “听写中” becomes “原文”). Keep its block-relative line.
        preview_line = None
        if hold and start is not None and bookmark >= start:
            first = view.cursorForPosition(view.viewport().rect().topLeft())
            first_line = first.block().layout().lineForTextPosition(first.positionInBlock())
            if first_line.isValid():
                preview_line = first.blockNumber(), first_line.lineNumber()
        # QTextCursor counts UTF-16 units. Restore selection only when its
        # preceding text, including the selected range, is still identical.
        selection_end = cursor.selectionEnd() * 2
        prefix = (previous.encode("utf-16-le", errors="surrogatepass")[:selection_end]
                  if cursor.hasSelection() and replacement is None else None)
        anchor, caret = cursor.anchor(), cursor.position()
        if replacement is not None:
            if text.startswith(previous):
                replacement.clearSelection()
                replacement.insertText(text[len(previous):])
            elif text:
                replacement.insertText(text)
            else:
                replacement.removeSelectedText()
        else:
            view.setPlainText(text)
            self._transcript_preview_start = None
            if ("\r" not in suffix and not (lines and lines[-1].endswith("\r"))
                    and document.blockCount() < view.maximumBlockCount()):
                # The stable prefix ends just before the preview separator.
                preview_units = len(suffix.encode("utf-16-le", errors="surrogatepass")) // 2
                self._transcript_preview_start = document.characterCount() - 1 - preview_units
        # For a long wrapped paragraph, the scrollbar maximum places the last
        # line at the top. Keep the last line in view with its preceding line.
        view.moveCursor(QTextCursor.MoveOperation.End)
        view.ensureCursorVisible()
        latest_position = bar.value()
        # The widget may trim its oldest blocks while replacing the text.
        if ((replacement is not None and anchor != caret)
                or (prefix is not None and prefix ==
                    view.toPlainText().encode("utf-16-le", errors="surrogatepass")[:selection_end])):
            cursor = view.textCursor()
            cursor.setPosition(anchor)
            cursor.setPosition(caret, QTextCursor.MoveMode.KeepAnchor)
            view.setTextCursor(cursor)
            bar.setValue(latest_position)
        if not hold:
            self._transcript_anchor = None
            return
        if preview_line is not None:
            block = document.findBlockByNumber(preview_line[0])
            if block.isValid():
                document.documentLayout().ensureBlockLayout(block)
                if count := block.layout().lineCount():
                    line = block.layout().lineAt(min(preview_line[1], count - 1))
                    bookmark = block.position() + line.textStart()
        self._transcript_anchor = min(bookmark, document.characterCount() - 1)
        view.restore_anchor(self._transcript_anchor)

    def _return_to_latest_transcript(self) -> None:
        self._transcript_anchor = None
        with self.transcript_view.preserve_scroll():
            self._follow_after_reflow()
        self._update_transcript_follow_button()

    def _follow_after_reflow(self) -> None:
        view = self.transcript_view
        if self._transcript_anchor is not None:
            view.restore_anchor(self._transcript_anchor)
            return
        bar = view.verticalScrollBar()
        selection = view.textCursor()
        # Qt may refine the scrollbar range after a tail or viewport change.
        view.moveCursor(QTextCursor.MoveOperation.Start)
        view.moveCursor(QTextCursor.MoveOperation.End)
        view.ensureCursorVisible()
        latest = bar.value()
        if selection.hasSelection():
            view.setTextCursor(selection)
            bar.setValue(latest)

    def _remember_transcript_scroll(self) -> None:
        view = self.transcript_view
        if view.reflowing:
            return
        cursor = QTextCursor(view.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        bottom = view.cursorRect(cursor).bottom() + math.ceil(view.document().documentMargin())
        bar = view.verticalScrollBar()
        if (self.settings.transcript_hold_when_scrolled and bar.value() < bar.maximum()
                and bottom >= view.viewport().height()):
            self._transcript_anchor = view.cursorForPosition(view.viewport().rect().topLeft()).position()
        else:
            self._transcript_anchor = None
        self._update_transcript_follow_button()

    def _update_transcript_follow_button(self) -> None:
        visible = not self.transcript_view.isHidden() and self._transcript_anchor is not None
        if self.return_to_latest_transcript.isHidden() == visible:
            self.return_to_latest_transcript.setVisible(visible)
            self._update_answer_navigation_visibility()

    def _update_transcript_visibility(self) -> None:
        controls_open = self._short_transcript and (
            self._compact_controls.isChecked() or self.expand_question.isChecked())
        # Collapse the surface, not the document. Keep pending speech and
        # opted-in candidate text readable before the next answer arrives.
        candidate = ("candidate" in self._transcript_preview
                     or bool(self._transcripts and self._transcripts[-1].speaker == "candidate"))
        preview = (self._pending_interviewer_text or "interviewer" in self._transcript_preview
                   or (candidate and self.settings.show_candidate_transcript and not self._candidate_muted))
        visible = (self.settings.reading_layout != "answer" and not controls_open
                   and (not self.fold_transcript.isChecked() or preview))
        if visible == self.transcript_view.isHidden():
            self.transcript_view.setVisible(visible)
            self._fit_reading_minimum()
            self._apply_reading_ratio()
            self._update_transcript_follow_button()

    def _candidate_changed(self, enabled: bool) -> None:
        # Qt accessibility changes the check state without emitting clicked.
        # Applying or restoring the authoritative state must not request a save.
        if enabled == self.settings.show_candidate_transcript:
            return
        self.settings_changed.emit(replace(self.settings, show_candidate_transcript=enabled))
        self.candidate_checkbox.setChecked(self.settings.show_candidate_transcript)

    def _capture_changed(self, enabled: bool) -> None:
        if enabled == self.settings.exclude_from_capture:
            return
        self.settings_changed.emit(replace(self.settings, exclude_from_capture=enabled))
        self.capture_button.setChecked(self.settings.exclude_from_capture)

    def recheck_capture_protection(self) -> str:
        """Confirm the current policy on every live native window before admission."""
        check = self._capture.check_current(self.settings.exclude_from_capture)
        return "" if check.confirmed else check.error_code

    def admit_sensitive_popup(self, dialog: QDialog) -> bool:
        if self._exit_pending:
            return False
        # ``prepare_sensitive_window`` reads the native handle.  On Windows a
        # hidden QDialog can briefly acquire a visible shell while that handle
        # is materialized.  Keep the shell off-screen for the admission call
        # itself.  Completed builders still reveal the dialog only after this
        # method returns successfully.
        hidden_shell = not dialog.isVisible()
        was_dont_show = dialog.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        if hidden_shell:
            dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        try:
            admitted = self._capture.prepare_sensitive_window(dialog)
        finally:
            if hidden_shell and isValid(dialog):
                dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, was_dont_show)
        if not admitted:
            self._show_local_error("CAPTURE-PROTECTION-POPUP-UNCONFIRMED")
            return False
        self._resolve_error("CAPTURE-PROTECTION-POPUP-UNCONFIRMED")
        return True

    def reveal_sensitive_popup(self, dialog: QDialog) -> bool:
        """Revalidate a parked dialog without rebuilding its fields or restarting its work."""
        if not self.admit_sensitive_popup(dialog):
            return False
        if not dialog.isVisible():
            dialog.show()
        if not dialog.isVisible() or self._capture.visibility_blocked(dialog):
            return False
        dialog.raise_()
        return True

    def apply_settings(self, settings: AppSettings, *, persisted: bool = True) -> None:
        """Project settings onto the window; first-run display changes can be temporary."""
        previous = self.settings
        if previous != settings and (check := getattr(self._dialog, "audio_buffer_check", None)):
            check.invalidate()
        if previous.reading_layout != settings.reading_layout:
            self._reading_layout_before_answer = (
                previous.reading_layout if settings.reading_layout == "answer" else None
            )
        self.settings = deepcopy(settings)
        if previous.active_project_id != settings.active_project_id and getattr(self._dialog, "course", None):
            self._dialog.course.refresh_routes()
        fonts = settings.desktop_chinese_font, settings.desktop_english_font
        fonts_changed = self._desktop_fonts != fonts
        self._desktop_fonts = fonts
        if previous.window_shortcuts != settings.window_shortcuts:
            self._apply_window_shortcuts()
        self.candidate_checkbox.setChecked(settings.show_candidate_transcript)
        self.capture_button.setChecked(settings.exclude_from_capture)
        if previous.show_candidate_transcript != settings.show_candidate_transcript:
            self._show_transcripts()
            self._refresh_audio_activity()
        previous_style = previous.desktop_color_scheme, previous.desktop_ui_font_size
        style = settings.desktop_color_scheme, settings.desktop_ui_font_size
        if fonts_changed or previous_style != style:
            self.setStyleSheet(desktop_stylesheet(settings.desktop_color_scheme, *fonts, settings.desktop_ui_font_size))
        if fonts_changed or any(getattr(previous, key) != getattr(settings, key) for key in (
                "reading_font_size", "reading_line_height", "reading_theme", "reading_layout", "transcript_lines",
                "transcript_hold_when_scrolled")):
            self._apply_reading()
            self._show_answer()
        if fonts_changed or previous_style != style:
            self._fit_transcript()
            self._fit_question_preview()
            if self._work_area is not None and previous.desktop_ui_font_size != settings.desktop_ui_font_size:
                self._requested_window_bounds = self._normal_window_bounds()
                self._fit_initial_geometry(self._work_area)
            self._layout_topic_buttons()
        if previous.exclude_from_capture != settings.exclude_from_capture:
            # Do not alter capture affinity for a preference that failed to save.
            self._capture.set_enabled(settings.exclude_from_capture)
        code = self.error_label.property("errorCode")
        setup_completed = (
            code in {"START-PORTABLE-PROJECT-REQUIRED", "START-PORTABLE-SETUP", "START-PROJECT-UNAVAILABLE"}
            and any(project_id == settings.active_project_id for project_id, _ in self.project_options)
        ) or (code == "START-PORTABLE-ASR-REQUIRED" and bool(settings.cloud_asr_endpoint)
              ) or (code == "START-ASR-DISABLED" and settings.asr_enabled)
        repaired = code in {"START-CONFIG-INVALID", "SETTINGS-REPAIR-CHANGED"} and not self.settings_repair_hash
        if persisted and (setup_completed or repaired or code in _SETTINGS_COMMIT_MESSAGES
                          or code in {"SETTINGS-REPAIR-REQUIRED", "SETTINGS-SAVE"}):
            self._resolve_error(code)
        if (self._dialog is not None and hasattr(self._dialog, "refresh_screenshot_reasoning")
                and (previous.answer_provider_profile != settings.answer_provider_profile
                     or previous.screenshot_answer_provider_profile != settings.screenshot_answer_provider_profile)):
            self._dialog.refresh_screenshot_reasoning()
        self._refresh_preflight_overview()

    def set_settings_repair(self, source_hash: str, settings: AppSettings) -> None:
        if self.settings_repair_hash == source_hash:
            return
        if self._dialog is not None:
            self._dialog.reject()
        self.settings_repair_hash = source_hash
        self.apply_settings(settings, persisted=not source_hash)

    @staticmethod
    def _fill_combo(combo, options, selected, *, automatic=False) -> None:
        combo.clear()
        if automatic:
            combo.addItem("自动选择", "")
        for value, label in options:
            if combo.findData(value) < 0:
                combo.addItem(label, value)
        if selected and combo.findData(selected) < 0:
            if automatic:
                combo.addItem("等待确认设备", selected)
            else:
                combo.addItem(f"当前：{selected}", selected)
        for index in range(combo.count()):
            combo.setItemData(index, combo.itemText(index), Qt.ItemDataRole.ToolTipRole)
        combo.setCurrentIndex(max(0, combo.findData(selected)))

    def read_course_projects(self, registry) -> None:
        self.course_projects = _CourseSettings.project_ids(registry, self.project_options)

    def project_answer_order(self, current, target):
        from ..answer.service_profile import is_official_flash, _official_sol

        if target == current.active_project_id or target not in dict(self.project_options):
            return current
        primary, backup = current.answer_provider_profile, current.backup_answer_provider_profile
        if not (primary and backup):
            return current
        if _official_sol(primary) and is_official_flash(backup):
            sol, flash = primary, backup
        elif _official_sol(backup) and is_official_flash(primary):
            sol, flash = backup, primary
        else:
            return current
        course = target in self.course_projects
        flash = {**flash, "reasoning_effort": "high" if course else "low"}
        first, second = (sol, flash) if course else (flash, sol)
        if (first, second) == (primary, backup):
            return current
        return replace(current, answer_provider_profile=first, backup_answer_provider_profile=second)

    def _fill_project_combo(self, combo, selected) -> None:
        unavailable = self.unavailable_projects
        if selected and selected not in dict(self.project_options) and selected not in unavailable:
            unavailable = (*unavailable, selected)
        options = (("", "请选择项目"), *self.project_options,
                   *((item, f"{item}（资料不可用）") for item in unavailable))
        self._fill_combo(combo, options, selected)
        for item in unavailable:
            combo.set_item_enabled(combo.findData(item), False)

    def _fill_audio_combo(self, combo, kind, selected, *, preserve_draft=False):
        options = self._devices[kind]
        names = dict(options or ())
        preferred = getattr(self._audio_inventory, "recommended_" + kind, None)
        fallback = preferred if preferred in names else next(iter(names), "")
        # A momentarily empty scan cannot revoke the saved choice. Keep its ID
        # outside the visible menu until an endpoint returns or Auto is chosen.
        if not hasattr(combo, "device_baseline"):
            combo.activated.connect(lambda *_: setattr(combo, "pending_device_id", ""))
        previous = getattr(combo, "device_baseline", selected)
        if options and not preserve_draft:
            if selected and selected not in names:
                selected = fallback
            if previous and previous not in names:
                previous = fallback
        combo.pending_device_id = selected if selected and selected not in names else ""
        combo.device_baseline = previous or ""
        with QSignalBlocker(combo):
            self._fill_combo(combo, options or (), selected if selected in names else "", automatic=True)
        combo.setToolTip(combo.currentText())

    def update_devices(self, *, microphones=None, loopbacks=None, inventory=None) -> None:
        # A failed or unrequested scan says nothing about that endpoint.
        for kind, options in (("microphone", microphones), ("loopback", loopbacks)):
            if options is None:
                continue
            self._devices[kind] = tuple(options)
            if self._dialog is not None:
                combo = getattr(self._dialog, kind)
                # Worker snapshots can be partial. Only a full settings scan
                # can invalidate an explicit, unsaved device edit.
                selected = _audio_combo_value(combo)
                draft = selected != combo.device_baseline
                self._fill_audio_combo(combo, kind, selected,
                                       preserve_draft=inventory is None and draft)
        if self._dialog is not None and hasattr(self._dialog, "drafts"):
            self._dialog.drafts.refresh()

    def update_audio_inventory(self, inventory) -> None:
        self._audio_inventory = inventory
        self.preflight_checks.update_audio_inventory(self.settings, inventory)
        self.update_devices(microphones=inventory.microphones, loopbacks=inventory.loopbacks, inventory=inventory)
        self._show_audio_inventory()

    def _show_audio_inventory(self) -> None:
        dialog = self._dialog
        inventory = self._audio_inventory
        if dialog is None or inventory is None or not hasattr(dialog, "audio_inventory_label"):
            return

        _, mic = audio_selection_label(dialog.microphone.currentData(), inventory.microphones,
                                       inventory.recommended_microphone)
        _, out = audio_selection_label(dialog.loopback.currentData(), inventory.loopbacks,
                                       inventory.recommended_loopback)
        default = inventory.default_playback or "未取得"
        dialog.audio_inventory_label.setText(f"本人：{mic}\n面试官：{out}\nWindows 默认输出：{default}")
        self._refresh_preflight_overview()

    def _refresh_preflight_overview(self) -> None:
        overview = getattr(self._dialog, "preflight_overview", None)
        if overview is not None:
            overview.refresh()

    def _apply_reading(self) -> None:
        self._fit_transcript()
        self.answer_view.set_appearance(self.settings.reading_font_size, self.settings.reading_line_height,
                                        self.settings.reading_theme, *self._desktop_fonts)
        answer_only = self.settings.reading_layout == "answer"
        self._update_transcript_visibility()
        if not self.settings.transcript_hold_when_scrolled:
            self._return_to_latest_transcript()
        self._update_transcript_follow_button()
        self.history_combo.setVisible(not answer_only)
        self.history_label.setVisible(not answer_only)
        self.fold_transcript.setVisible(not answer_only)
        self._update_answer_navigation_visibility()
        self._fit_question_preview()
        self.leave_answer_mode.setVisible(answer_only)
        self._content_layout.setSpacing(
            3 if self.settings.reading_layout == "compact" else self._normal_reading_spacing)
        on_top = self.settings.reading_layout == "top"
        if bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint) != on_top:
            visible = self.isVisible()
            state = self.windowState()
            restore = self.normalGeometry() if self.isMaximized() or self.isFullScreen() else QRect()
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on_top)
            if restore.isValid() and QApplication.platformName() == "windows":
                # Changing topmost recreates the native frame. Seed its
                # restore rectangle while the replacement is still hidden.
                self.setWindowState(Qt.WindowState.WindowNoState)
                self.setGeometry(restore)
                self.setWindowState(state)
            if visible:
                self.show()

    def _leave_answer_mode(self) -> None:
        if self.settings.reading_layout == "answer" and not self._exit_pending:
            self.settings_changed.emit(replace(
                self.settings, reading_layout=self._reading_layout_before_answer or "normal"))

    def _fit_question_preview(self, height: int | None = None) -> None:
        view = self.question_label
        if self._compact_window:
            rows = 1, 2 if self._short_transcript else 3
        else:
            rows = 2, 5 if (height or self.height()) < 680 else 7
        if height is None or rows != (view.preview_rows, view.expanded_rows):
            view.preview_rows, view.expanded_rows = rows
            view.fit_preview()

    def _add_reading_settings(self, dialog: _SettingsDialog, page: QWidget) -> None:
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        body = ReadableColumn(scroll_dialog_body(layout))
        body.setContentsMargins(0, 0, 0, 0)
        options = _ReadingOptions(dialog)
        options.setObjectName("readingSettingsColumns")
        body.addWidget(options)
        forms = []
        for title in ("电脑", "手机 A"):
            panel = QGroupBox(title, options)
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(8, 5, 8, 6)
            panel_layout.setSpacing(4)
            form = QFormLayout()
            panel_layout.addLayout(form)
            # Let the form use its height at the actual width. AlignTop on
            # the form can allocate its unwrapped hint after rows have wrapped.
            panel_layout.addStretch()
            form.setContentsMargins(0, 0, 0, 0)
            form.setVerticalSpacing(4)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            options.columns.addWidget(panel, 1)
            forms.append(form)
        desktop, phone = forms
        controls = {}

        def add_combo(form, field, label, choices) -> None:
            # Keep the recovery row’s compact height. The two reading forms can own their controls immediately.
            owner = dialog if form is dialog.recovery_form else form.parentWidget()
            combo = (FittedSettingsComboBox(owner, {
                "滚动回看时停住": ("回看时停住",), "始终跟随最新": ("跟随最新",),
            })
                     if field == "transcript_hold_when_scrolled" else SettingsComboBox(owner))
            combo.setObjectName(field)
            combo.setStyleSheet("min-height: 25px;")
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(9)
            if field in ("desktop_chinese_font", "desktop_english_font"):
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("与中文相同") + 42)
            if field != "phone_reader_show_transcripts":
                _follow_combo_text(combo)
            self._fill_combo(combo, choices, getattr(self.settings, field))
            controls[field] = combo
            form.addRow(label, combo)

        def add_size(form, field, label, choices) -> None:
            row = QWidget(dialog)
            stepper = QHBoxLayout(row)
            stepper.setContentsMargins(0, 0, 0, 0)
            size = _FontSizeSpinBox(choices, getattr(self.settings, field), row,
                                    keep_saved_size=field == "reading_font_size")
            size.setObjectName(field)
            size.setAccessibleName(label)
            decrease = QPushButton("－", row)
            increase = QPushButton("＋", row)
            for button, action, name, description in (
                (decrease, size.stepDown, "Decrease", f"减小{label}"),
                (increase, size.stepUp, "Increase", f"增大{label}"),
            ):
                button.setObjectName(field + name)
                button.setAccessibleName(description)
                button.setToolTip(description)
                button.setMinimumSize(36, 36)
                button.setStyleSheet("padding: 4px 5px;")
                button.setAutoDefault(False)
                button.clicked.connect(lambda checked=False, step=action: step())
            stepper.addWidget(decrease)
            stepper.addWidget(size)
            stepper.addWidget(increase)
            stepper.addStretch()

            def sync_steps(numeric):
                decrease.setEnabled(numeric > size.minimum())
                increase.setEnabled(numeric < size.maximum())

            size.valueChanged.connect(sync_steps)
            sync_steps(size.value())
            caption = QLabel(label, dialog)
            caption.setBuddy(size)
            # Keep the step buttons in place when the caption becomes bold.
            caption.ensurePolished()
            bold = QFont(caption.font())
            bold.setBold(True)
            caption.setMinimumWidth(QFontMetrics(bold).horizontalAdvance(label) + 2)
            size.ensurePolished()
            bold = QFont(size.font())
            bold.setBold(True)
            sample = f"{size.maximum()} px"
            growth = QFontMetrics(bold).horizontalAdvance(sample) - size.fontMetrics().horizontalAdvance(sample)
            size.setFixedWidth(size.sizeHint().width() + max(0, growth) + 4)
            form.addRow(caption, row)
            controls[field] = size

        for field, label, choices in (
            ("desktop_color_scheme", "界面配色", tuple(DESKTOP_PALETTE_LABELS.items())),
            ("desktop_chinese_font", "界面中文字体", tuple(DESKTOP_CHINESE_FONTS.items())),
            ("desktop_english_font", "界面英文字体", tuple(DESKTOP_ENGLISH_FONTS.items())),
        ):
            add_combo(desktop, field, label, choices)
        add_size(desktop, "desktop_ui_font_size", "界面字号", DESKTOP_UI_FONT_SIZES)
        add_size(desktop, "reading_font_size", "答案字号", DESKTOP_ANSWER_FONT_SIZES)
        for field, label, choices in (
            ("reading_line_height", "行距", ((120, "标准"), (150, "宽松"), (180, "更宽松"))),
            ("transcript_lines", "转写区优先保留", ((2, "两行"), (4, "四行"))),
            ("transcript_hold_when_scrolled", "回看转写", ((False, "始终跟随最新"), (True, "滚动回看时停住"))),
            ("reading_theme", "正文主题", (("system", "沿用系统"), ("light", "明亮"), ("dark", "深色"))),
            ("reading_layout", "布局", (("normal", "普通"), ("compact", "紧凑阅读"),
                                      ("top", "置顶"), ("answer", "只看答案"))),
        ):
            add_combo(desktop, field, label, choices)
        controls["transcript_lines"].setToolTip("面试官和本人合计，空间不足时缩减。")
        layout_choice = controls["reading_layout"]
        layout_descriptions = {
            "normal": "显示完整工作区。",
            "compact": "缩小区域间距，给内容留出空间。",
            "top": "完整窗口保持在其他窗口上方。",
            "answer": "收起原文和操作区。",
        }
        layout_help = settings_note("", dialog)
        layout_help.setObjectName("readingLayoutHelp")
        for index in range(layout_choice.count()):
            description = layout_descriptions.get(layout_choice.itemData(index))
            if description:
                layout_choice.setItemData(index, description, Qt.ItemDataRole.ToolTipRole)

        def show_layout_help():
            description = layout_descriptions.get(layout_choice.currentData(), "")
            layout_help.setText(description)
            layout_choice.setToolTip(description)

        layout_choice.currentIndexChanged.connect(show_layout_help)
        show_layout_help()
        desktop.addRow(layout_help)
        scheme = controls["desktop_color_scheme"]
        scheme.setObjectName("desktop_color_scheme")
        for index in range(scheme.count()):
            colors = DESKTOP_PALETTES[scheme.itemData(index)]
            swatch = QPixmap(32, 16)
            swatch.fill(QColor(colors["canvas"]))
            painter = QPainter(swatch)
            painter.fillRect(16, 0, 16, 16, QColor(colors["control"]))
            painter.setPen(QColor(colors["border_strong"]))
            painter.drawRect(0, 0, 31, 15)
            painter.end()
            scheme.setItemIcon(index, QIcon(swatch))
        scheme.setIconSize(QSize(32, 16))
        scheme.setMaxVisibleItems(12)

        preview_phone = QCheckBox("预览手机 A 窄屏", dialog)
        phone.addRow(preview_phone)
        preview = AnswerDocumentView(dialog)
        preview.setObjectName("readingAppearancePreview")
        preview.setAccessibleName("阅读版式预览")
        preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        preview.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        preview.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        preview.document().setDocumentMargin(4)
        preview_markdown = "**答案预览**\n正文示例 Aa"

        def fit_preview(document_size):
            frame_height = preview.height() - preview.viewport().height()
            height = math.ceil(document_size.height()) + frame_height
            if height != preview.height():
                preview.setFixedHeight(height)

        connect_qt(preview.document().documentLayout(), "documentSizeChanged(QSizeF)", fit_preview)

        font_samples = _ReadingOptions(dialog)
        font_samples.setObjectName("fontPreviewSamples")
        chinese_sample = QLabel("中文示例", font_samples)
        english_sample = QLabel("English Aa", font_samples)
        for sample in (chinese_sample, english_sample):
            font_samples.columns.addWidget(sample, 1)
        desktop.addRow(font_samples)
        fonts_note = settings_note("保存后立即生效。", dialog)
        fonts_note.setToolTip("配色和行距可直接预览。所选字体未安装时，会使用本机可用字体。")
        desktop.addRow(fonts_note)
        add_combo(dialog.recovery_form, "close_window_exits", "主窗口 × 的操作", (
            (False, "收至托盘"), ("confirm", "确认后完全退出"), (True, "直接完全退出"),
        ))
        controls["close_window_exits"].setItemData(
            0, "托盘不可用时，最小化到任务栏。", Qt.ItemDataRole.ToolTipRole)

        def update_preview() -> None:
            mobile = preview_phone.isChecked()
            preview.setMaximumWidth(320 if mobile else 16777215)
            fields = (("phone_reader_font_size", "phone_reader_line_height", "phone_reader_theme") if mobile else
                      ("reading_font_size", "reading_line_height", "reading_theme"))
            chinese = controls["desktop_chinese_font"].currentData()
            english = controls["desktop_english_font"].currentData()
            stylesheet = desktop_stylesheet(scheme.currentData(), *self._desktop_fonts,
                                             self.settings.desktop_ui_font_size)
            # Inherit the main window's theme until previewing another palette.
            # Applying identical rules here would restyle the entire settings tree.
            if stylesheet == self.styleSheet():
                stylesheet = ""
            if dialog.styleSheet() != stylesheet:
                dialog.setStyleSheet(stylesheet)
            for sample, family in ((chinese_sample, ""), (english_sample, english)):
                families = ", ".join(f'"{name}"' for name in desktop_font_families(chinese, family))
                stylesheet = f"font-family: {families};"
                if sample.styleSheet() != stylesheet:
                    sample.setStyleSheet(stylesheet)
            size = getattr(self.settings, fields[0])
            leading, theme = (controls[field].currentData() for field in fields[1:])
            preview.set_appearance(size, leading, theme, *((chinese, english) if not mobile else ()))
            preview.set_answer(preview_markdown, complete=True)
            fit_preview(preview.document().size())

        add_size(phone, "phone_reader_font_size", "字号", PHONE_READER_FONT_SIZES)
        phone_fields = {
            "phone_reader_line_height": ("行距", tuple(zip(PHONE_READER_LINE_HEIGHTS, ("紧凑", "舒展", "宽松"),
                                                           strict=True))),
            "phone_reader_theme": ("主题", (("system", "跟随系统"), ("light", "亮色"), ("dark", "暗色"))),
            "phone_reader_show_transcripts": ("最近 12 条转写", ((False, "隐藏"), (True, "显示双方"))),
            "phone_reader_update_mode": ("新答案", (("follow", "跟随最新"), ("hold", "回看时停住"))),
        }
        for field, (label, choices) in phone_fields.items():
            add_combo(phone, field, label, choices)
        transcripts = controls["phone_reader_show_transcripts"]
        transcripts.setAccessibleName("手机 A 显示最近 12 条转写")
        transcripts.setToolTip("包括已开启的双方转写，独立于桌面显示。")
        phone.addRow(preview)
        dialog.reading_controls = controls
        preview_phone.toggled.connect(update_preview)
        for field in ("reading_line_height", "reading_theme", "phone_reader_line_height", "phone_reader_theme",
                      "desktop_color_scheme", "desktop_chinese_font", "desktop_english_font"):
            controls[field].currentIndexChanged.connect(update_preview)
        update_preview()
        shortcuts = QGroupBox("窗口内快捷键", dialog)
        shortcut_layout = ReadableColumn(shortcuts)
        editor = dialog.window_shortcut_editor = WindowShortcutEditor(self.settings.window_shortcuts, shortcuts)
        shortcut_layout.addWidget(editor)
        dialog.shortcut_form.addRow(shortcuts)
        dialog.shortcut_form.addRow(settings_note(
            "未设置提交快捷键时，在手动问题或提示框按 Enter 仍可提交。", dialog))
        dialog.shortcut_form.parentWidget().layout().addStretch(1)

    def _set_latency_visible(self, enabled: bool) -> None:
        self._show_latency = enabled and bool(self._session_id)
        self._refresh_latency()

    def _refresh_audio_activity(self) -> None:
        labels = {"waiting_pcm": "设备已打开，等待首帧，云识别已连接",
                  "quiet": "设备已打开，采集中，当前安静，云识别已连接",
                  "sound_sent": "设备已打开，已采到声音，已送入云识别",
                  "waiting_final": "设备已打开，已采到声音，等待云识别确认"}
        roles = (("INTERVIEWER", "面试官"), ("CANDIDATE", "本人"))
        hidden = {"INTERVIEWER": self._interviewer_paused, "CANDIDATE": self._candidate_muted}
        states = [f"{label}：{labels[self._audio_lanes[role]]}" for role, label in roles
                  if not hidden[role] and role.lower() not in self._audio_gap_notices
                  and self._audio_lanes.get(role) in labels]
        self.audio_activity.setText("\n".join(states))
        self.audio_activity.setVisible(bool(states))
        candidate = self._candidate_audio_description()
        self.candidate_audio_status.setText(f"本人 · {candidate}" if candidate else "")
        self.candidate_audio_status.setVisible(bool(candidate))

    def _candidate_audio_description(self) -> str:
        if not self._session_id or self._phase in {
                "preparing", "stopped", "stopping", "exiting", "recovering", "failed", "audio_probe"}:
            return ""
        mode = self.settings.effective_candidate_context_mode
        if mode == "off":
            return "未开启麦克风 · 未转写 · 不参与答题"
        if self._candidate_mute_pending is True:
            return "正在暂停语音识别 · 不参与答题"
        if self._candidate_mute_pending is False:
            return "正在恢复语音识别 · 等待接入"
        if self._candidate_gap_suspended:
            reason = {"ASR-AUDIO-SOURCE": "麦克风不可用",
                      "ASR-CONNECTION-LOST": "云识别连接中断",
                      "ASR-LANE-RECOVERY-FAILED": "恢复失败"}.get(self._candidate_suspension_reason, "收音反复断续")
            return f"{reason}，已暂停本人识别 · 可点击「恢复本人识别」重试"
        if self._candidate_muted:
            microphone = "设备保持打开" if self._candidate_capture_open else "设备状态未确认"
            return f"{microphone} · 转写已暂停 · 不参与答题"
        if "candidate" in self._audio_gap_notices:
            return "收音正在恢复 · 暂无新转写"
        if not self._candidate_capture_open and "CANDIDATE" not in self._audio_lanes:
            return "等待收音确认"
        transcript = "桌面转写可见" if self.settings.show_candidate_transcript else "正在转写（桌面隐藏）"
        context = "参与答题" if mode == "participate" and self.settings.deepseek_external_enabled else "不参与答题"
        if self._candidate_capture_quality_warning:
            return f"收音曾不稳定，可能漏字 · {transcript} · {context}"
        return f"麦克风已开启 · {transcript} · {context}"

    def _refresh_latency(self) -> None:
        timing = self._last_latency
        if not self._show_latency or timing is None:
            self.answer_latency.clear()
            self.answer_latency.hide()
            return
        stages = (
            ("采音结束→识别确认", "capture_end_to_final_ms"),
            ("确认→请求发出", "final_to_dispatch_ms"),
            ("请求发出→首字", "dispatch_to_first_body_ms"),
            ("首字→完成", "first_body_to_result_ms"),
        )
        values = []
        for label, field in stages:
            value = timing.get(field)
            values.append(f"{label} {value} ms" if type(value) is int and value >= 0 else f"{label} 未取得")
        self.answer_latency.setText(" · ".join(values))
        self.answer_latency.show()

    def open_settings(self) -> None:
        if self._exit_pending or self._opening_settings:
            return
        if self._dialog is not None:
            if not self._dialog.isVisible():
                # A failed live readback can park the settings window with
                # unsaved edits. Revalidate the handle before revealing it.
                if not self.admit_sensitive_popup(self._dialog):
                    return
                if hasattr(self._dialog, "prepare_for_reopen"):
                    self._dialog.prepare_for_reopen()
                self._dialog.show()
            self._dialog.raise_()
            return
        reusable = self._settings_reusable_dialog
        if reusable is not None and isValid(reusable):
            if not self.admit_sensitive_popup(reusable):
                return
            self._settings_reusable_dialog = None
            self._dialog = reusable
            if hasattr(reusable, "prepare_for_reopen"):
                reusable.prepare_for_reopen()
            reusable.show()
            reusable.raise_()
            return
        self._settings_reusable_dialog = None
        if self._settings_write_wait is not None:
            # The settings authority cannot be refreshed until pending I/O settles.
            return
        self._opening_settings = True
        try:
            self.settings_opening.emit()
            if not self._exit_pending:
                self._build_settings()
        except Exception as error:
            # Never re-show a partial form after construction failed. A
            # subsequent click must create fresh controls and close handlers.
            failed, self._dialog = self._dialog, None
            if failed is not None:
                failed.hide()
                failed.deleteLater()
            import logging
            logging.getLogger(__name__).error("settings build failed: %s", type(error).__name__)
            self._show_local_error("UI-RENDER-001")
        finally:
            self._opening_settings = False

    def _build_settings(self) -> None:
        from .settings_navigation import FirstUseGuide, SettingsNavigation

        dialog = _SettingsDialog(self)
        # Measure the themed font before sizing form fields for wrapping.
        dialog.ensurePolished()
        # Do not ask Windows for a protected native handle while the dialog is
        # still an empty shell.  Building the complete form while updates are
        # disabled prevents the first frame from exposing a partial page.
        dialog.setUpdatesEnabled(False)
        # Keep the native settings surface alive across normal close/reopen.
        # Destroying a translucent top-level dialog here can leave one stale
        # DWM frame after the owner has already received ``finished``.
        # ``_SettingsDialog.closeEvent`` hides and rejects it, and the next
        # open restores updates and opacity through ``prepare_for_reopen``.
        self._dialog = dialog
        dialog.setWindowTitle("设置")
        outer = QVBoxLayout(dialog)
        content = dialog.category_layout = QHBoxLayout()
        outer.addLayout(content, 1)
        navigation = dialog.navigation = _CategoryList(dialog)
        navigation.setObjectName("settingsNavigation")
        navigation.setAccessibleName("设置分类")
        navigation.setUniformItemSizes(True)
        navigation.setMinimumWidth(140)
        navigation.setMaximumWidth(168)
        navigation.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        short_categories = {
            "项目与选材": ("选材",), "音频与识别": ("音频",), "回答与上下文": ("回答设置", "回答"),
            "阅读与外观": ("外观",), "手机与截图": ("截图",), "云服务与模型": ("云服务", "云端"),
            "启动、恢复与诊断": ("启动与诊断", "启动"), "快捷操作": ("快捷",), "隐私与保存": ("隐私",),
        }
        category_picker = dialog.category_picker = FittedSettingsComboBox(dialog, {
            name + suffix: tuple(label + suffix for label in labels)
            for name, labels in short_categories.items() for suffix in ("", " *")
        })
        category_picker.setObjectName("settingsCompactCategory")
        category_picker.setAccessibleName("设置分类")
        category_picker.setMaxVisibleItems(6)
        category_picker.hide()
        category_picker.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        rail = dialog.category_rail = QVBoxLayout()
        content.addLayout(rail)
        dialog.search = QLineEdit(dialog)
        dialog.search.setAccessibleName("搜索设置")
        dialog.search.setPlaceholderText("搜索设置")
        dialog.search.setClearButtonEnabled(True)
        dialog.search.setMinimumWidth(72)
        dialog.search.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        rail.addWidget(dialog.search)
        rail.addWidget(category_picker, 1)
        rail.addWidget(navigation, 1)
        dialog.guide_button = QPushButton("使用引导", dialog)
        dialog.guide_button.setAutoDefault(False)
        rail.addWidget(dialog.guide_button)
        pages = dialog.pages = QStackedWidget(dialog)
        pages.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        workspace = QWidget(dialog)
        workspace.setObjectName("settingsWorkspace")
        dialog.workspace_layout = QVBoxLayout(workspace)
        dialog.workspace_layout.setContentsMargins(14, 12, 14, 10)
        dialog.page_heading = QLabel(workspace)
        dialog.page_heading.setObjectName("settingsPageHeading")
        dialog.workspace_layout.addWidget(dialog.page_heading)
        dialog.guide = FirstUseGuide(dialog)
        dialog.workspace_layout.addWidget(dialog.guide)
        dialog.workspace_layout.addWidget(pages, 1)
        content.addWidget(workspace, 1)
        dialog.page_names = ("项目与选材", "音频与识别", "回答与上下文", "阅读与外观", "手机与截图",
                             "云服务与模型", "启动、恢复与诊断", "快捷操作", "隐私与保存")
        for label in dialog.page_names:
            navigation.addItem(label)
            pages.addWidget(QWidget())
        category_picker.setModel(navigation.model())
        connect_qt(category_picker, "currentIndexChanged(int)", navigation, "select_category(int)")
        connect_qt(navigation, "currentRowChanged(int)", category_picker, "setCurrentIndex(int)")
        audio_form, answer, recovery_form, shortcuts_form, privacy_form = (
            self._settings_form(pages.widget(index)) for index in (1, 2, 6, dialog.shortcut_index, dialog.privacy_index))
        dialog.shortcut_form = shortcuts_form
        dialog.privacy_form = privacy_form
        dialog.recovery_form = recovery_form
        answer_column = answer.parentWidget().layout()
        answer_column.removeItem(answer)
        phone_layout = QVBoxLayout(pages.widget(4))
        phone_layout.setContentsMargins(0, 0, 0, 0)
        phone_body = ReadableColumn(scroll_dialog_body(phone_layout))
        phone_body.setContentsMargins(0, 0, 0, 0)
        phone, capacity_fields = QFormLayout(), QFormLayout()
        for form in (phone, capacity_fields):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        phone_body.addLayout(phone)
        project_page = QVBoxLayout(pages.widget(0))
        project_page.setContentsMargins(0, 0, 0, 0)
        project_body = ReadableColumn(scroll_dialog_body(project_page))
        project_body.setContentsMargins(0, 0, 0, 0)
        project, project_hotwords = QFormLayout(), QFormLayout()
        for form in (project, project_hotwords):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        project_body.addLayout(project)
        dialog.project = SettingsComboBox()
        dialog.project.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        dialog.project.setMinimumContentsLength(8)
        _follow_combo_text(dialog.project)
        self._fill_project_combo(dialog.project, self.settings.active_project_id)
        project.addRow("项目", dialog.project)
        cloud_page = QVBoxLayout(pages.widget(dialog.cloud_index))
        cloud_page.setContentsMargins(0, 0, 0, 0)
        cloud_body = QVBoxLayout(scroll_dialog_body(cloud_page))
        cloud_body.setContentsMargins(0, 0, 0, 0)
        cloud_body.setSpacing(10)
        dialog.cloud_panel = QWidget(dialog)
        dialog.cloud_placeholder = QLabel(
            "云服务与模型设置会在本场结束后加载。当前会话进行中时，此页暂不可编辑。", dialog
        )
        dialog.cloud_placeholder.setObjectName("cloudPageUnavailable")
        dialog.cloud_placeholder.setWordWrap(True)
        dialog.cloud_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dialog.cloud_placeholder.setMinimumHeight(96)
        dialog.cloud_placeholder.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        dialog.cloud_placeholder.show()

        navigation.currentRowChanged.connect(self._mount_cloud_page)
        dialog.core_controls = [dialog.cloud_panel, dialog.project]
        dialog.answer_controls = []
        dialog.undo_applied = False
        dialog.material_review = None
        dialog.reviewed_pack = None
        dialog.settings_repair_hash = self.settings_repair_hash
        dialog.settings_baseline = deepcopy(self.settings)
        self._add_answer_expression_settings(dialog, answer_column)
        history_group = QGroupBox("发言与历史", dialog)
        history_group_body = ReadableColumn(history_group)
        history_group_body.setContentsMargins(10, 6, 10, 8)
        history_form = self._settings_form_rows()
        history_group_body.addLayout(history_form)
        answer_column.addWidget(history_group)
        dialog.answer_material_strategy = SettingsComboBox()
        dialog.answer_material_strategy.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        dialog.answer_material_strategy.setMinimumContentsLength(8)
        _follow_combo_text(dialog.answer_material_strategy)
        self._fill_combo(dialog.answer_material_strategy,
                         (("local", "普通选材"), ("broad", "宽泛选材"),
                          ("full_pack", "全包选材")),
                         self.settings.answer_material_strategy)
        dialog.core_controls.append(dialog.answer_material_strategy)
        answer.addRow("主要选材方法", dialog.answer_material_strategy)
        answer.addRow(self._settings_explanations(dialog, "materialStrategyHelp", (
            ("普通选材", "优先发送最相关的片段。响应更快、费用较低，复杂题可能漏掉部分依据。"),
            ("宽泛选材（默认）", "每题都带约半包资料，复杂题更容易找齐依据。费用会增加，响应有时会略慢。"),
            ("全包选材", "发送完整资料，覆盖最广，耗时和费用可能增加。容量不足时，本场改用宽泛选材。"),
        )))
        answer_column.addStretch()
        timing = dialog.reading_latency = QCheckBox("在状态详情中显示本题耗时", dialog)
        timing.toggled.connect(self._set_latency_visible)
        dialog.reading_latency_note = settings_note(
            "仅对本场有效。显示语音识别、发出请求、收到答案首字和完成回答各用了多久。", dialog)
        choices = (("microphone", "本人麦克风", self._devices["microphone"], self.settings.microphone_device_id),
                   ("loopback", "面试官回环", self._devices["loopback"], self.settings.loopback_device_id),
                   ("candidate_context_mode", "本人发言",
                    (("participate", "参与后续答题"), ("transcript_only", "仅转写，不参与答题"),
                     ("off", "关闭本人收音")), self.settings.effective_candidate_context_mode),
                   ("recovery_mode", "故障恢复",
                    (("standard", "标准恢复"), ("prompt_only", "只提示（收音除外）"),
                     ("try_more", "自动尝试更多")), self.settings.recovery_mode),
                   ("phone_start_mode", "手机服务",
                    (("auto", "应用启动时开启"), ("manual", "每次启动后手动开启"),
                     ("disabled", "始终关闭")), self.settings.effective_phone_start_mode))
        forms = {"microphone": audio_form, "loopback": audio_form, "phone_start_mode": phone}
        for field, label, options, value in choices:
            combo = SettingsComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            _follow_combo_text(combo)
            if field in self._devices:
                self._fill_audio_combo(combo, field, value)
            else:
                self._fill_combo(combo, options, value)
            if field in {"microphone", "loopback"}:
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("字" * 8) + 42)
            elif field == "phone_start_mode":
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("每次启动后手动开启") + 42)
            elif field == "candidate_context_mode":
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("仅转写，不参与答题") + 42)
            setattr(dialog, field, combo)
            dialog.core_controls.append(combo)
            if field in forms:
                forms[field].addRow(label, combo)
        self._add_project_asr_settings(dialog, project_hotwords)
        dialog.audio_inventory_label = QLabel("正在读取 Windows 音频设备…", dialog)
        dialog.audio_inventory_label.setTextFormat(Qt.TextFormat.PlainText)
        dialog.audio_inventory_label.setWordWrap(True)
        audio_form.addRow(dialog.audio_inventory_label)
        audio_form.addRow(settings_note(
            "建议手动选择麦克风和面试官回环设备，避免 Windows 切换默认设备后收错声音。"
            "可用会前试音确认。", dialog))
        dialog.microphone.currentIndexChanged.connect(self._show_audio_inventory)
        dialog.loopback.currentIndexChanged.connect(self._show_audio_inventory)
        self._show_audio_inventory()
        refresh_audio = QPushButton("重新读取设备")
        refresh_audio.clicked.connect(lambda: self.audio_devices_refresh_requested.emit())
        sound_settings = dialog.audio_system_settings = QPushButton("打开系统声音设置")
        sound_settings.setToolTip("在 Windows 里选择播放声音和录音的设备")
        sound_settings.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("ms-settings:sound")))
        audio_form.addRow(_CompactSettingsPair(refresh_audio, sound_settings, dialog))
        dialog.core_controls.append(refresh_audio)
        dialog.probe_draft_notice = settings_note(
            "有未保存的语音或项目设置。试音仍使用已保存的设置。", dialog)
        dialog.probe_draft_notice.hide()
        audio_form.addRow(dialog.probe_draft_notice)
        audio = dialog.probe_audio = QPushButton("用已保存设备试音")
        audio.clicked.connect(lambda: self._command("audio_probe"))
        dialog.core_controls.append(audio)
        audio_form.addRow(audio)
        dialog.audio_probe_area = QVBoxLayout()
        audio_form.addRow(dialog.audio_probe_area)
        audio_form.addRow("本人发言", dialog.candidate_context_mode)
        audio_form.addRow(self._settings_explanations(dialog, "audioParticipationHelp", (
            ("参与后续答题", "转写本人发言，需要时用来帮助回答。"),
            ("仅转写，不参与答题", "语音仍送云端转写。桌面和手机 A 可分别选择是否显示。"),
            ("关闭本人收音", "不采集本人这一路。"),
        )))
        from .index_setup_controls import SecondsSpinBox, time_fields

        delay = dialog.interviewer_final_delay = SecondsSpinBox(
            "自动提交等待", self.settings.interviewer_final_delay_ms / 1000)
        delay.setObjectName("interviewerFinalDelay")
        delay.setMaximum(10.0)
        reset_delay = QPushButton("恢复默认")
        reset_delay.setObjectName("resetInterviewerFinalDelay")
        reset_delay.setAutoDefault(False)
        reset_delay.clicked.connect(lambda: delay.setValue(0.5))
        dialog.final_delay_controls = QWidget(dialog)
        dialog.final_delay_controls.setLayout(time_fields(delay, reset=reset_delay))
        audio_form.addRow(dialog.final_delay_controls)
        audio_form.addRow(settings_note(
            "面试官语音定稿后自动计时，可设 0.1 至 10.0 秒。收到有效补句后重新计时。"
            "保存后从下一轮计时生效。", dialog))
        recovery_buffer = dialog.audio_recovery_buffer_seconds = SecondsSpinBox(
            "音频断续恢复缓冲时长", self.settings.audio_recovery_buffer_seconds)
        recovery_buffer.setObjectName("audioRecoveryBufferSeconds")
        recovery_buffer.setDecimals(0)
        recovery_buffer.setRange(1, MAX_BUFFER_SECONDS)
        recovery_buffer.setSingleStep(1)
        reset_recovery_buffer = QPushButton("恢复默认")
        reset_recovery_buffer.setObjectName("resetAudioRecoveryBuffer")
        reset_recovery_buffer.setAutoDefault(False)
        from .audio_buffer_check import AudioBufferCheck

        recommend_recovery_buffer = dialog.measure_audio_buffer = QPushButton("检测本机")
        recommend_recovery_buffer.setObjectName("recommendAudioRecoveryBuffer")
        recommend_recovery_buffer.setToolTip("测量本机双路缓存和补处理能力。联合检测后才填入建议值。")
        recommend_recovery_buffer.setAutoDefault(False)
        dialog.measure_cloud_buffer = RecommendedCheckBox("同时检测云端补识别（可能计费）")
        dialog.measure_cloud_buffer.setObjectName("measureCloudRecoveryBuffer")
        dialog.audio_recovery_buffer_recommendation = settings_note("", dialog)
        dialog.audio_recovery_buffer_recommendation.hide()
        check = dialog.audio_buffer_check = AudioBufferCheck(self, dialog)
        reset_recovery_buffer.clicked.connect(check.invalidate)
        reset_recovery_buffer.clicked.connect(lambda: recovery_buffer.setValue(10.0))
        recovery_buffer_actions = _CompactSettingsPair(
            reset_recovery_buffer, recommend_recovery_buffer, dialog)
        dialog.audio_recovery_buffer_controls = QWidget(dialog)
        dialog.audio_recovery_buffer_controls.setLayout(
            time_fields(recovery_buffer, reset=recovery_buffer_actions))
        audio_form.addRow(dialog.audio_recovery_buffer_controls)
        audio_form.addRow(dialog.measure_cloud_buffer)
        cloud_note = settings_note(
            f"待开始时可联测。每路最多测试 {MAX_PROBE_SECONDS:g} 秒积压，取本机与云端均通过的时长的 80%，向下取整，最高 {MAX_BUFFER_SECONDS} 秒。"
            "仅向已保存的识别服务发送合成测试语音，分档核对开头、中段、末尾和新增语音。"
            "双路合计最多 295 秒，可能产生识别费用。不采音、不播放。", dialog)
        cloud_note.hide()
        dialog.measure_cloud_buffer.toggled.connect(cloud_note.setVisible)
        audio_form.addRow(cloud_note)
        audio_form.addRow(dialog.audio_recovery_buffer_recommendation)
        audio_form.addRow(settings_note(
            f"可设 1–{MAX_BUFFER_SECONDS} 秒，每次调整 1 秒，保存后从下次断续生效。两路分别按音频时长缓存，正常收音无需等待。"
            "重连后按顺序补识别。超过时长或内存上限会优先保留最近的声音，设备未采到的声音无法补回。", dialog))
        audio_form.parentWidget().layout().addLayout(project_hotwords)
        dialog.cloud_asr_endpoint = QLineEdit(self.settings.cloud_asr_endpoint)
        dialog.cloud_asr_endpoint.setMaxLength(256)
        dialog.cloud_asr_endpoint.textEdited.connect(check.invalidate)
        dialog.cloud_asr_endpoint.setPlaceholderText("阿里云百炼北京工作空间 WebSocket 地址")
        dialog.core_controls.append(dialog.cloud_asr_endpoint)
        endpoint_form = QFormLayout()
        endpoint_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        endpoint_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        # An explicitly disabled legacy ASR permission has no normal toggle.
        # Saving an unrelated edit must never silently grant it again.
        if not self.settings.asr_enabled:
            dialog.asr_enabled = QCheckBox("启用云语音识别（开场必需）", dialog)
            dialog.asr_enabled.toggled.connect(check.invalidate)
            dialog.core_controls.append(dialog.asr_enabled)
            endpoint_form.addRow(dialog.asr_enabled)
        endpoint_form.addRow("云 ASR 地址", dialog.cloud_asr_endpoint)
        cloud_body.addLayout(endpoint_form)
        cloud_body.addWidget(dialog.cloud_placeholder)
        cloud_body.addWidget(dialog.cloud_panel)
        dialog.capture_display_revision = 0
        dialog.capture_source_revision = 0
        dialog.capture_source_page = pages.widget(4)
        dialog.screen_capture_display_id = CaptureSourceComboBox()
        dialog.screen_capture_display_id.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        dialog.screen_capture_display_id.setMinimumContentsLength(8)
        _follow_combo_text(dialog.screen_capture_display_id)
        current_target = (f"window:{self.settings.screen_capture_window_id}" if self.settings.screen_capture_window_id
                          else self.settings.screen_capture_display_id)
        initial_sources = [("", "主显示器全屏")]
        if current_target:
            source_type = "指定窗口" if current_target.startswith("window:") else "指定显示器"
            initial_sources.append((current_target, f"当前：{source_type} · 等待读取"))
        self._fill_combo(dialog.screen_capture_display_id, initial_sources, current_target)

        def capture_selection_changed():
            # A read started before an explicit choice cannot invalidate that choice.
            dialog.capture_source_revision += 1
            _retire_capture_preview(dialog)
            dialog.check_entry_window = False
            dialog.capture_fallback_note.hide()

        dialog.screen_capture_display_id.currentIndexChanged.connect(capture_selection_changed)
        dialog.core_controls.append(dialog.screen_capture_display_id)
        dialog.phone_current = settings_note(self.preflight_checks.phone_caption(), dialog)
        connect_qt(self.preflight_checks, "phone_caption_changed(QString)", dialog.phone_current, "setText(QString)")
        phone.addRow(dialog.phone_current)
        phone.addRow(self._settings_explanations(dialog, "phoneServiceHelp", (
            ("应用启动时开启", "打开软件就可以连接，结束本场后仍能连接。"),
            ("每次启动后手动开启", "在「手机连接」里开启。改为手动不会关闭当前服务。"),
            ("始终关闭", "应用不提供手机连接。"),
        )))
        phone.addRow("截图来源", dialog.screen_capture_display_id)
        dialog.capture_fallback_note = settings_note("", dialog)
        dialog.capture_fallback_note.hide()
        phone.addRow(dialog.capture_fallback_note)
        dialog.capture_source_status = settings_note("", dialog)
        dialog.capture_source_status.hide()
        phone.addRow(dialog.capture_source_status)
        phone_body.addWidget(self._settings_explanations(dialog, "screenshotSourceHelp", (
            ("截图来源", "可选主显示器全屏、其他显示器或单个窗口。进入本页时若原窗口已关闭，改选主显示器全屏，保存后生效。"),
            ("尝试截图", "只在本机预览清晰度、大小和耗时。"),
            ("发送整批", "桌面点「发送这批」，或在手机 B 长按、快双击截图键。先核对张数和接收模型。"),
        )))
        test_capture = QPushButton("尝试截图")
        test_capture.clicked.connect(lambda: self._test_capture_source(dialog))
        capacity = dialog.capacity_button = QPushButton("检测本机容量")
        capacity.clicked.connect(lambda: self._open_capacity_dialog(dialog))
        phone_body.addWidget(_CompactSettingsPair(test_capture, capacity, dialog))
        dialog.core_controls.extend((test_capture, capacity))
        dialog.capture_source_timer = QTimer(dialog)
        dialog.capture_source_timer.setInterval(5000)
        dialog.capture_source_timer.timeout.connect(lambda: self._refresh_displays(dialog))
        def cancel_on_navigation():
            # Selection precedes the queued page switch. Only touch the
            # cancellation flag during Qt's accessibility transaction.
            cancel = getattr(dialog, "capture_preview_cancel", None)
            if cancel is not None and any(pages.widget(i.row()) is not dialog.capture_source_page
                                          for i in navigation.selectedIndexes()):
                cancel.set()

        navigation.itemSelectionChanged.connect(cancel_on_navigation)
        dialog.capture_visibility_changed.connect(lambda: self._sync_capture_source_timer(dialog))
        pages.currentChanged.connect(lambda: self._sync_capture_source_timer(dialog))
        connect_qt(dialog, "finished(int)", dialog.capture_source_timer, "stop()")
        from ..application.local_capacity import CAPACITY_LABELS, CAPACITY_PROFILES, MIB

        capacity_options = tuple(
            (name, f"{CAPACITY_LABELS[name]} · {profile.image_count} 张 / {profile.image_bytes // MIB} MiB")
            for name, profile in CAPACITY_PROFILES.items()
        )
        dialog.capacity_profile = FittedSettingsComboBox(dialog, {
            text: (text.replace(" · ", " ").replace(" 张 / ", "张/"),
                   f"{CAPACITY_LABELS[name]} {CAPACITY_PROFILES[name].image_count}张")
            for name, text in capacity_options
        })
        self._fill_combo(dialog.capacity_profile, capacity_options, self.settings.capacity_profile)
        dialog.capacity_profile.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        dialog.capacity_profile.setMinimumContentsLength(8)
        metrics = dialog.fontMetrics()
        longest = max(metrics.horizontalAdvance(text) for _, text in capacity_options)
        dialog.capacity_profile.setMinimumWidth(min(longest, metrics.horizontalAdvance("字" * 10)) + 36)
        _follow_combo_text(dialog.capacity_profile)
        dialog.capacity_profile.setToolTip(dialog.capacity_profile.currentText())
        capacity_fields.addRow("下场容量", dialog.capacity_profile)
        phone_body.addLayout(capacity_fields)
        phone_body.addWidget(settings_note(
            "每档限制待发截图的张数和合计大小，也会限制本场转写。单张可用空间取决于本批剩余容量。"
            "日常可用标准档，也可点「检测本机容量」查看推荐。", dialog))
        phone_body.addStretch(1)
        dialog.core_controls.append(dialog.capacity_profile)
        def prepare_project() -> None:
            if not self.project_options and self.material_paths is not None:
                self._open_materials(dialog)
            else:
                dialog.project.setFocus()
                dialog.project.showPopup()

        def open_guide():
            from .project_pack_guide import open_project_pack_guide

            return open_project_pack_guide(dialog, self.admit_sensitive_popup, dialog.message.setText)

        dialog.open_pack_guide = open_guide

        dialog.preflight_overview = PreflightOverview(
            self.preflight_checks, lambda: self.settings, lambda: self._audio_inventory,
            lambda: self.project_options, lambda: self._phase, dialog.navigation.setCurrentRow,
            lambda: dialog.navigation.setCurrentRow(dialog.cloud_index), audio.click, dialog,
            prepare_project=prepare_project, open_guide=open_guide,
            test_audio=lambda speaker: self._command("audio_probe", speaker=speaker),
        )
        auto_start = dialog.auto_start_training = QCheckBox("启动时自动开场", dialog)
        auto_start.setObjectName("auto_start_training")
        auto_start.setChecked(self.settings.auto_start_training)
        dialog.core_controls.append(auto_start)
        recovery_form.addRow(auto_start)
        recovery_form.addRow(settings_note("默认关闭。开启后，下次打开软件时会尝试开场，检查通过后开始收音。", dialog))
        project_body.addWidget(dialog.preflight_overview, alignment=Qt.AlignmentFlag.AlignTop)
        archive = QGroupBox("本机转写文件", dialog)
        archive_layout = ReadableColumn(archive)
        save_transcript = dialog.save_session_transcript = SettingsComboBox(archive)
        save_transcript.setObjectName("save_session_transcript")
        save_transcript.setAccessibleName("本机转写保存")
        self._fill_combo(save_transcript, (
            (False, "仅保存本场" if self._transcript_once_active else "不保存"),
            ("once", "仅保存下一场"), (True, "每场自动保存"),
        ), self.settings.save_session_transcript)
        dialog.core_controls.append(save_transcript)
        archive_layout.addWidget(save_transcript)
        archive_layout.addWidget(settings_note(
            "会前设置。选择保存时，结束后将双方已确认的转写和发言时间保存为本机 TXT。", archive))
        dialog.transcript_export_status = settings_note("", archive)
        archive_layout.addWidget(dialog.transcript_export_status)
        file_actions = ActionRows()
        dialog.transcript_export_open = QPushButton("打开保存位置", archive)
        dialog.transcript_export_open.clicked.connect(self._open_transcript_folder)
        file_actions.addWidget(dialog.transcript_export_open)
        dialog.transcript_export_retry = QPushButton("重试保存", archive)
        dialog.transcript_export_retry.clicked.connect(lambda: self._command("retry_transcript_export"))
        file_actions.addWidget(dialog.transcript_export_retry)
        archive_layout.addLayout(file_actions)
        privacy_form.addRow(archive)
        # Send surplus viewport height below the form, where it cannot stretch action rows.
        audio_form.parentWidget().layout().addStretch(1)
        self._refresh_transcript_export()
        if self.material_paths is not None:
            materials = dialog.materials = QPushButton("管理本地资料包")
            materials.clicked.connect(lambda: self._open_materials(dialog))
            dialog.browse_materials = lambda: self._open_materials(dialog, preview_current=False)
            dialog.core_controls.append(materials)
            data = QPushButton("查看资料占用和备份")
            data.clicked.connect(self._open_data_management)
            dialog.core_controls.append(data)
            project_body.addWidget(_CompactSettingsPair(materials, data, dialog))
            from ..paths import RuntimePaths
            from .data_management_dialog import add_data_locations

            if isinstance(self.material_paths, RuntimePaths):
                locations = QWidget(dialog)
                controls = QVBoxLayout(locations)
                controls.setContentsMargins(0, 0, 0, 0)
                add_data_locations(controls, dialog, self.material_paths, build=self.build_identity)
                privacy_form.addRow(locations)
        project_body.addLayout(answer)
        self._add_semantic_model_settings(dialog, answer, project_body)
        project_body.addStretch(1)
        for field, title in (("deepseek_external_enabled", "允许云端答题（推荐开启）"),
                             ("web_research_enabled", "允许按需搜索公开资料（推荐开启）")):
            option = RecommendedCheckBox(title)
            option.setChecked(getattr(self.settings, field))
            setattr(dialog, field, option)
            dialog.core_controls.append(option)
            privacy_form.addRow(option)
        self._add_screenshot_reasoning_settings(dialog, cloud_body)
        flow = dialog.data_flow = QPushButton("查看云请求会发送什么")
        flow.clicked.connect(lambda: self._preview_cloud_data(dialog))
        privacy_form.addRow(flow)
        cloud_body.addStretch(1)
        recovery_text = {
            "standard": "尝试恢复后台故障，可重试的题会再答一次。",
            "prompt_only": "回答或本场后台出错时提示你手动重试。短时收音断续仍自动恢复。",
            "try_more": "在标准恢复基础上，语音服务提示请求过多时，会等至少 5 秒再试。",
        }
        recovery_entries = [
            (dialog.recovery_mode.itemText(index), recovery_text[dialog.recovery_mode.itemData(index)])
            for index in range(dialog.recovery_mode.count())
        ]
        recovery_entries.extend((
            ("收音断续", "所有模式下，两路都会独立反复尝试恢复，保留本场进度。主动暂停的声道不会自动开启。"),
            ("面试官设备", "自动恢复时先尝试原设备。仍不可用时尝试系统默认输出，并提示临时设备名。"),
            ("本人麦克风", "仅尝试恢复原麦克风，不会自动切换到其他麦克风。"),
            ("需要你处理", "密钥无效或设置有误时，请修正后再试。"),
        ))
        dialog.recovery_help = self._settings_explanations(dialog, "settingsRecoveryHelp", recovery_entries)
        recovery_form.addRow("故障恢复", dialog.recovery_mode)
        recovery_form.addRow(dialog.recovery_help)
        dialog.guardian_max_reopens = SettingsComboBox(dialog)
        self._fill_combo(dialog.guardian_max_reopens, tuple(
            (count, f"最多 {count} 次" if count else "关闭自动重开") for count in range(6)),
            self.settings.guardian_max_reopens)
        dialog.core_controls.append(dialog.guardian_max_reopens)
        recovery_form.addRow("界面自动重开", dialog.guardian_max_reopens)
        recovery_form.addRow(settings_note(
            "界面卡住或意外退出时，软件会在清理旧进程后尝试重开。次数从下次启动软件起生效。", dialog))
        dialog.diagnostic_report_retention = SettingsComboBox(dialog)
        dialog.diagnostic_report_retention.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("保留最近 10 份") + 42)
        self._fill_combo(dialog.diagnostic_report_retention, (("latest_10", "保留最近 10 份"),
                                                             ("days_30", "保留最近 30 天")),
                         self.settings.diagnostic_report_retention)
        dialog.core_controls.append(dialog.diagnostic_report_retention)
        recovery_form.addRow("自动诊断报告", dialog.diagnostic_report_retention)
        recovery_form.addRow(settings_note(
            "遇到运行错误时，软件会自动留下报告。报告只保存在本机，在主窗口点「诊断」查看。", dialog))
        recovery_form.addRow(timing)
        recovery_form.addRow(dialog.reading_latency_note)
        privacy_form.addRow(settings_note(
            "仅用于个人学习与练习，禁止商用。用于真实面试前，请取得组织方对 AI 辅助的明确许可，"
            "并就使用的收音、转写、截图或云服务取得相关许可与同意。", dialog))
        privacy_form.parentWidget().layout().addStretch(1)
        dialog.deepseek_context_history_turns = SettingsComboBox(dialog)
        dialog.deepseek_context_history_turns.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("最近 4 道") + 42)
        history_choices = tuple((number, f"最近 {number} 道" if number else "不携带")
                                for number in range(5))
        self._fill_combo(dialog.deepseek_context_history_turns, history_choices,
                         self.settings.deepseek_context_history_turns)
        history_form.addRow("普通题参考已完成题答", dialog.deepseek_context_history_turns)
        dialog.deepseek_spoken_summary_enabled = SettingsComboBox(dialog)
        dialog.deepseek_spoken_summary_enabled.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("较早发言整理为摘要") + 42)
        self._fill_combo(dialog.deepseek_spoken_summary_enabled,
                         ((True, "较早发言整理为摘要"), (False, "只参考近期发言")),
                         self.settings.deepseek_spoken_summary_enabled)
        history_form.addRow("发言上下文", dialog.deepseek_spoken_summary_enabled)
        dialog.core_controls.extend((dialog.deepseek_context_history_turns, dialog.deepseek_spoken_summary_enabled))
        history_form.addRow(settings_note(
            "下场生效。「不携带」会省去过去的题答及其摘要。"
            "发言上下文优先保留最近十条面试官原文。允许使用本人发言时，同时携带期间的本人转写，"
            "未定稿内容会单独标明。超过容量时优先保留面试官原文。启用摘要后，较早发言由模型在后台整理。", dialog))
        dialog.message = _SettingsFeedback("")
        dialog.message.setVisible(False)
        footer = QWidget(dialog)
        footer.setObjectName("settingsFooter")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(8, 5, 8, 5)
        footer_layout.setSpacing(3)
        dialog.message.setObjectName("settingsSaveMessage")
        footer_layout.addWidget(dialog.message)
        buttons = dialog.settings_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        dialog.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        dialog.save_button.setText("保存")
        dialog.save_button.setProperty("primary", True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        if dialog.settings_repair_hash:
            dialog.save_button.setText("保留损坏设置副本并保存")
            dialog.message.setText("请选择项目并核对新的权限。保存前会在配置目录保留原设置副本。")
        auxiliary = QWidget(dialog)
        secondary_actions = QHBoxLayout(auxiliary)
        secondary_actions.setContentsMargins(0, 0, 0, 0)
        preview = dialog.settings_preview_button = QPushButton("查看变更", auxiliary)
        preview.setAutoDefault(False)
        preview.clicked.connect(lambda: self._preview_settings(dialog))
        dialog.settings_undo_button = QPushButton("撤销上次可恢复修改", auxiliary)
        dialog.settings_undo_button.setAutoDefault(False)
        dialog.settings_undo_button.setToolTip("先核对将恢复的字段。只改过权限或密钥时，可能指向更早的一次保存。")
        dialog.settings_undo_button.clicked.connect(lambda: self._command("settings_undo"))
        secondary_actions.addWidget(preview)
        secondary_actions.addWidget(dialog.settings_undo_button)
        secondary_actions.addStretch(1)
        for button in (preview, dialog.settings_undo_button, dialog.save_button,
                       buttons.button(QDialogButtonBox.StandardButton.Cancel)):
            button.setAccessibleName(button.text())
            if not button.toolTip():
                button.setToolTip(button.text())
        dialog.core_controls.append(preview)
        buttons.accepted.connect(self._save_settings)
        buttons.rejected.connect(dialog.request_close)
        self._add_reading_settings(dialog, pages.widget(dialog.reading_index))
        for form in (audio_form, project_hotwords, phone, capacity_fields, recovery_form, history_form):
            self._fit_settings_label_gutters(form)
        recovery_form.parentWidget().layout().addStretch(1)
        dialog.footer_actions = QHBoxLayout()
        dialog.footer_actions.addWidget(auxiliary, 1)
        dialog.footer_actions.addWidget(buttons)
        footer_layout.addLayout(dialog.footer_actions)
        outer.addWidget(footer)
        dialog.navigator = SettingsNavigation(dialog)
        self._track_settings_drafts(dialog)
        _CourseSettings(self, dialog, answer, privacy_form, project)
        # Let Qt finish the native accessibility selection transaction before updating focus and page widgets.
        navigation.itemSelectionChanged.connect(dialog.show_selected_category, Qt.ConnectionType.QueuedConnection)
        navigation.setCurrentRow(1 if self._audio_probe_locked else 0)
        dialog.finished.connect(lambda: self._settings_dialog_finished(dialog))
        if self._settings_write_wait is not None:
            dialog.message.setText("正在保存设置…" if self._settings_write_active else "正在等待设置文件可写…")
        self._update_controls()
        if not self.admit_sensitive_popup(dialog):
            self._dialog = None
            dialog.deleteLater()
            return
        dialog.setUpdatesEnabled(True)
        dialog.show()
        self._resolve_error("UI-RENDER-001")
        self._sync_capture_source_timer(dialog)

    def show_first_use_guide(self) -> None:
        storage = self._geometry_storage()
        if storage is None or storage.value("guideShown", False, type=bool) or self.settings_repair_hash:
            return
        self.open_settings()
        if self._dialog is not None and self._dialog.guide_button.isEnabled():
            self._dialog.guide.show_step()
            storage.setValue("guideShown", True)

    def _add_screenshot_reasoning_settings(self, dialog, cloud_body) -> None:
        options = dialog.screenshot_options = QWidget()
        form = QFormLayout(options)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        follow = dialog.screenshot_follow_answer_options = RecommendedCheckBox("沿用所选截图模型的思考和速度", break_before="思考")
        follow.setChecked(self.settings.screenshot_follow_answer_options)
        follow.setToolTip("沿用所选模型的推理强度和速度。取消勾选后，只覆盖明确指定的档位。")
        ordinary = dialog.deepseek_answer_thinking_mode = SettingsComboBox()
        self._fill_combo(ordinary, (("none", "关闭思考"), ("low", "低")), self.settings.deepseek_answer_thinking_mode)
        native = dialog.screenshot_native_effort = SettingsComboBox()
        native_choices = (("", "沿用模型设置"), ("none", "关闭思考"), ("low", "低"), ("high", "高"), ("max", "最高"))
        saved = self.settings.screenshot_reasoning_effort
        self._fill_combo(native, native_choices, saved if saved in ("none", "low", "high", "max") else "")
        compatible_effort = dialog.screenshot_custom_effort = AnswerServiceOption(
            saved, "留空沿用模型设置", default_label="沿用模型设置",
        )
        tier = dialog.screenshot_service_tier = AnswerServiceOption(
            self.settings.screenshot_service_tier, "留空沿用模型设置", default_label="沿用模型设置",
        )
        for box in (ordinary, native):
            box.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("关闭思考") + 42)
        form.addRow("普通题思考档位", ordinary)
        form.addRow(follow)
        form.addRow("截图题推理强度", native)
        form.addRow("截图题推理强度", compatible_effort)
        form.addRow("截图题速度档位", tier)
        self._fit_settings_label_gutters(form)
        speed_note = settings_note("", dialog)
        form.addRow(speed_note)
        cloud_body.insertWidget(0, options)
        dialog.core_controls.extend((ordinary, follow, native, compatible_effort, tier))

        def screenshot_profile():
            routes = getattr(dialog, "screenshot_routes", None)
            if routes is not None:
                return routes.image_model()
            return self.settings.screenshot_answer_provider_profile or self.settings.answer_provider_profile

        def refresh_speed_note():
            profile = screenshot_profile()
            preset = find_answer_preset(profile)
            if not profile:
                text = "当前截图模型没有独立速度档位。"
            elif preset:
                text = preset.note
            elif tier.value().lower() == "ultrafast":
                text = ULTRAFAST_ACCESS_NOTE
            else:
                text = ""
            speed_note.setText(text)
            form.setRowVisible(speed_note, not follow.isChecked() and bool(text))
            # The nested route form can still have the previous width when
            # the optional rows appear. Refit at the settled viewport width.
            if dialog.isVisible() and dialog.pages.currentIndex() == dialog.cloud_index:
                dialog.schedule_page_reflow()

        def refresh():
            profile = screenshot_profile()
            preset = find_answer_preset(profile)
            # Reuse wire normalization for aliases without baking inherited model
            # defaults into the user's separate, possibly hidden preferences.
            from ..answer.service_profile import screenshot_reasoning_profile
            identity = {key: profile.get(key, "") for key in ("endpoint", "model")}
            projected = screenshot_reasoning_profile(
                identity, {}, answer_thinking_mode="", screenshot_reasoning_effort=compatible_effort.value(),
                screenshot_service_tier=tier.value(),
            )
            compatible_effort.project_options(preset.effort_options if preset else None, projected["reasoning_effort"])
            tier.project_options(preset.service_tiers if preset else None, projected.get("service_tier", ""))
            separate = not follow.isChecked()
            # A single editable effort belongs to the selected model. Preserve
            # the older field for reading saved settings without a second editor.
            form.setRowVisible(ordinary, False)
            form.setRowVisible(native, separate and not profile)
            form.setRowVisible(compatible_effort, separate and bool(profile) and (not preset or bool(preset.reasoning_efforts)))
            form.setRowVisible(tier, separate and bool(profile) and (not preset or bool(preset.service_tiers)))
            refresh_speed_note()

        def effort():
            if screenshot_profile() or (saved and native.findData(saved) < 0 and not native.currentData()):
                return compatible_effort.value()
            return native.currentData()

        def draft():
            return dict(screenshot_follow_answer_options=follow.isChecked(),
                        screenshot_reasoning_effort=effort(), screenshot_service_tier=tier.value())

        dialog.screenshot_draft = draft
        dialog.screenshot_effort_value = effort
        dialog.refresh_screenshot_reasoning = refresh
        follow.toggled.connect(refresh)
        tier.currentTextChanged.connect(refresh_speed_note)
        refresh()

    def _mount_cloud_page(self, index) -> None:
        dialog = self._dialog
        if dialog is None or index != dialog.cloud_index:
            return
        placeholder = getattr(dialog, "cloud_placeholder", None)
        panel = getattr(dialog, "cloud_panel", None)
        if self._phase != "stopped":
            if panel is not None:
                panel.hide()
            if placeholder is not None:
                placeholder.setText("本场进行中，云服务与模型设置将在结束本场后恢复。")
                placeholder.show()
            return
        if getattr(dialog, "cloud_page_mounted", False):
            if panel is not None:
                panel.show()
            if placeholder is not None:
                placeholder.hide()
            return
        if panel is not None:
            panel.hide()
        if placeholder is not None:
            placeholder.setText("正在加载云服务与模型设置…")
            placeholder.show()
        self.cloud_page_requested.emit(dialog)

    def audio_probe_section(self):
        self.open_settings()
        dialog = self._dialog
        if dialog is not None:
            dialog.navigation.setCurrentRow(1)
        return dialog

    def _add_semantic_model_settings(self, dialog, form, column) -> None:
        from ..knowledge.qwen_model_files import qwen_component, qwen_runtime
        from .gte_preparation import GteSetup
        from .qwen_preparation import QwenSetup

        models = getattr(self.material_paths, "models", None)
        dialog.qwen_has_model_root = models is not None
        dialog.qwen_present = bool(models and qwen_component(models).exists())
        try:
            installed = bool(models and qwen_runtime(models))
        except (OSError, ValueError):
            installed = False
        choice = dialog.semantic_retrieval_model = FittedSettingsComboBox(dialog, {
            "Qwen3-Embedding-4B + GTE Multilingual Base": ("Qwen3-Embedding-4B + GTE", "Qwen3 4B + GTE"),
            "GTE Multilingual Base": ("GTE Base",),
        })
        choice.setAccessibleName("语义模型")
        choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        choice.setMinimumContentsLength(6)
        choice.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("字" * 10) + 42)
        _follow_combo_text(choice)
        self._fill_combo(choice, (("gte", "GTE Multilingual Base"), ("qwen4b", "Qwen3-Embedding-4B + GTE Multilingual Base")),
                         self.settings.semantic_retrieval_model if installed else "gte")
        choice.set_item_enabled(choice.findData("qwen4b"), installed)
        dialog.core_controls.append(choice)
        form.addRow("语义模型", choice)
        form.setHorizontalSpacing(0)
        for field in (choice, dialog.answer_material_strategy):
            form.labelForField(field).setContentsMargins(0, 0, 6, 0)
        status = dialog.qwen_status = QLabel()
        status.setWordWrap(True)
        status.setProperty("muted", True)
        status.setText("增强模型已安装。" if installed else "增强模型需要先安装。")
        status.setProperty("state", "success" if installed else None)
        # A parentless visible button becomes a real top-level HWND, even
        # if the form reparents it immediately afterwards.
        remove = dialog.qwen_delete = QPushButton("删除模型", dialog)
        remove.setAccessibleName("删除 Qwen3-Embedding-4B")
        remove.setToolTip("删除 Qwen3-Embedding-4B")
        remove.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        remove.setEnabled(dialog.qwen_present)
        remove.clicked.connect(lambda: self._confirm_delete_qwen(dialog, models))
        install = dialog.qwen_install = _InstallModelButton(dialog)
        install.setToolTip(install.text())
        install.setEnabled(models is not None and not dialog.qwen_present)
        install.clicked.connect(lambda: self._choose_qwen_install(dialog, models))
        install.setVisible(not dialog.qwen_present)
        remove.setVisible(dialog.qwen_present)
        row = ActionRows()
        row.addWidget(status)
        row.addWidget(remove)
        row.addWidget(install)
        form.addRow(row)
        setup = dialog.qwen_setup = QwenSetup(dialog, self, SettingsComboBox)
        dialog.qwen_use_gpu = setup.use_gpu
        dialog.qwen_query_character_limit = setup.limit
        dialog.qwen_recommendation_seconds = setup.recommendation_seconds
        dialog.qwen_wait_seconds = setup.wait_seconds
        dialog.qwen_keep_project_indexes = setup.keep_indexes
        dialog.core_controls.extend((setup.use_gpu, setup.limit, setup.recommendation_seconds.parentWidget(),
                                     setup.wait_seconds.parentWidget(), setup.reset_timing, setup.keep_indexes))
        form.addRow(settings_note(
            "默认只建立当前所选项目的索引。选「全部项目」可依次准备其他项目。索引就绪后可测速，耗时不含云端答题。", dialog,
        ))
        column.addWidget(setup)
        gte_setup = dialog.gte_setup = GteSetup(dialog, self, SettingsComboBox)
        dialog.gte_query_character_limit = gte_setup.limit
        dialog.gte_recommendation_seconds = gte_setup.target
        dialog.core_controls.extend((gte_setup.limit, gte_setup.target.parentWidget(), gte_setup.reset_timing))
        column.addWidget(gte_setup)
        column.addWidget(self._settings_explanations(dialog, "semanticModelHelp", (
            ("GTE Multilingual Base", "启动和检索较快，占用内存较少。开场会优先准备当前项目的索引。"),
            ("Qwen3-Embedding-4B + GTE", "更擅长复杂提问，占用内存更多。启动时仅准备当前项目。"),
        )))

    def _choose_qwen_install(self, dialog, models) -> None:
        from ..knowledge.qwen_model_files import install_qwen_component
        from .personal_materials_dialog import _LocalOperation

        if models is None or self._phase != "stopped" or self._qwen_install is not None:
            return
        selected = choose_sensitive_path(
            dialog, "选择 Qwen3-Embedding-4B 安装包", QFileDialog.FileMode.ExistingFile,
            admit_popup=self.admit_sensitive_popup, stop_requested=self._local_data_stop_requested.is_set,
            name_filter="4B 安装包 (*.zip *.zip.part1)",
        )
        if (not selected or self._dialog is not dialog or self._phase != "stopped" or self._exit_pending
                or self._local_data_stop_requested.is_set()):
            return
        self._qwen_install = Future()
        refresh_widget_property(dialog.qwen_status, "state", None)
        dialog.qwen_status.setText("正在安装并校验 Qwen 4B…")
        self._update_controls()
        _LocalOperation(
            lambda: install_qwen_component(Path(selected), models, cancelled=self._local_data_stop_requested.is_set),
            self._qwen_install_finished, completion=self._qwen_install,
        ).start()

    def _finish_qwen_install(self, _value, error: str) -> None:
        from errno import ENOSPC
        from zipfile import BadZipFile
        from zlib import error as CompressionError

        from ..knowledge.qwen_model_files import QwenInstallError

        # The queued signal carries only text. Exceptions may have empty messages
        # or disclose private paths, so use the worker's typed result instead.
        failure = self._qwen_install.result()[1] if self._qwen_install is not None else None
        self._qwen_install = None
        failed = failure is not None or bool(error)
        if not failed and not self._exit_pending:
            self.qwen_assets_changed.emit()
        dialog = self._dialog
        if dialog is None or self._exit_pending:
            return
        if failed:
            message = "安装未完成，请检查安装包和剩余空间。"
            if isinstance(failure, QwenInstallError) and str(failure):
                message = str(failure)
            elif isinstance(failure, (BadZipFile, EOFError, CompressionError)):
                message = "4B 安装包损坏或分片不匹配，请重新下载同一版本的安装包。"
            elif isinstance(failure, OSError) and failure.errno == ENOSPC:
                message = "磁盘剩余空间不足，请清理后重试。"
            refresh_widget_property(dialog.qwen_status, "state", "danger")
            dialog.qwen_status.setText(message)
        else:
            refresh_widget_property(dialog.qwen_status, "state", "success")
            dialog.qwen_status.setText("增强模型已安装。")
            dialog.qwen_status.setToolTip("选择 Qwen3-Embedding-4B + GTE Multilingual Base 并保存后开始预热。")
            choice = dialog.semantic_retrieval_model
            choice.set_item_enabled(choice.findData("qwen4b"), True)
            dialog.qwen_present = True
            dialog.qwen_install.hide()
            dialog.qwen_delete.show()
        self._update_controls()

    def _confirm_delete_qwen(self, dialog, models) -> None:
        from ..knowledge.qwen_model_files import delete_qwen_component

        if models is None or self._phase != "stopped" or self._exit_pending or not dialog.qwen_delete.isEnabled():
            return
        prompt = QMessageBox(
            QMessageBox.Icon.Warning, "删除 4B",
            "将永久删除面试助手本机的 4B 模型、运行组件和检索索引。此操作不可撤销。"
            "删除后，面试助手将使用 GTE。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, dialog,
        )
        prompt.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        prompt.button(QMessageBox.StandardButton.Yes).setText("永久删除")
        prompt.button(QMessageBox.StandardButton.Cancel).setText("取消")
        prompt.setDefaultButton(QMessageBox.StandardButton.Cancel)

        def finish(result):
            if (result != QMessageBox.StandardButton.Yes or self._dialog is not dialog
                    or self._phase != "stopped" or self._exit_pending
                    or self._local_data_stop_requested.is_set()):
                return
            if self.release_qwen_before_delete is not None and not self.release_qwen_before_delete():
                dialog.message.setText("正在释放 4B 模型，请稍候再删除。")
                return
            try:
                delete_qwen_component(models)
            except (OSError, ValueError):
                dialog.message.setText("4B 删除未完成。请完全退出后重试。")
                return
            choice = dialog.semantic_retrieval_model
            choice.setCurrentIndex(choice.findData("gte"))
            choice.set_item_enabled(choice.findData("qwen4b"), False)
            dialog.qwen_present = False
            dialog.qwen_delete.setEnabled(False)
            dialog.qwen_delete.hide()
            dialog.qwen_install.show()
            refresh_widget_property(dialog.qwen_status, "state", None)
            dialog.qwen_status.setToolTip("")
            dialog.qwen_status.setText("Qwen 4B 已删除，当前使用 GTE。")
            self._update_controls()
            if self.settings.semantic_retrieval_model == "qwen4b":
                self.settings_changed.emit(replace(self.settings, semantic_retrieval_model="gte"))

        prompt.finished.connect(finish)
        if self.admit_sensitive_popup(prompt):
            prompt.open()
        else:
            prompt.deleteLater()

    def _track_settings_drafts(self, dialog) -> None:
        drafts = dialog.drafts = SettingsDrafts(dialog, self.admit_sensitive_popup)
        fields = (
            ("project", "answer_material_strategy", "semantic_retrieval_model", "qwen_use_gpu",
             "qwen_query_character_limit", "qwen_keep_project_indexes", "qwen_recommendation_seconds",
             "qwen_wait_seconds", "gte_query_character_limit", "gte_recommendation_seconds"),
            ("candidate_context_mode",),
            ("answer_detail_level", "answer_tone", "answer_structure", "answer_language_preference",
             "answer_oral_duration", "strict_unverified_personal_facts",
             "deepseek_context_history_turns", "deepseek_spoken_summary_enabled"),
            (),
            ("phone_start_mode", "screen_capture_display_id"),
            ("cloud_asr_endpoint", "deepseek_answer_thinking_mode"),
            ("recovery_mode", "diagnostic_report_retention", "guardian_max_reopens", "auto_start_training"),
            (),
            ("deepseek_external_enabled", "web_research_enabled"),
        )
        for row, names in enumerate(fields):
            drafts.watch_widgets(row, *((name, getattr(dialog, name)) for name in names))
        if hasattr(dialog, "asr_enabled"):
            drafts.watch_widgets(dialog.cloud_index, ("asr_enabled", dialog.asr_enabled))
        transcript = dialog.save_session_transcript
        drafts.watch(8, transcript.currentData, transcript.currentIndexChanged,
                     field="save_session_transcript", widgets=(transcript,),
                     saved=lambda: dialog.settings_baseline.save_session_transcript)
        for name in self._devices:
            combo = getattr(dialog, name)
            drafts.watch(1, partial(_audio_combo_value, combo), combo.currentIndexChanged, combo.activated, field=name,
                         saved=lambda combo=combo: combo.device_baseline, widgets=(combo,))
        drafts.watch_widgets(1, ("interviewer_final_delay_ms", dialog.interviewer_final_delay))
        drafts.watch_widgets(1, ("audio_recovery_buffer_seconds", dialog.audio_recovery_buffer_seconds))
        for name, widget in dialog.reading_controls.items():
            drafts.watch_widgets(6 if name == "close_window_exits" else dialog.reading_index, (name, widget))
        follow = dialog.screenshot_follow_answer_options
        drafts.watch(dialog.cloud_index, follow.isChecked, follow.toggled,
                     saved=lambda: dialog.settings_baseline.screenshot_follow_answer_options,
                     field="screenshot_follow_answer_options", widgets=(follow,))
        drafts.watch(dialog.cloud_index, dialog.screenshot_effort_value,
                     dialog.screenshot_native_effort.currentIndexChanged, dialog.screenshot_custom_effort.currentTextChanged,
                     saved=lambda: dialog.settings_baseline.screenshot_reasoning_effort,
                     field="screenshot_reasoning_effort",
                     widgets=(dialog.screenshot_native_effort, dialog.screenshot_custom_effort))
        tier = dialog.screenshot_service_tier
        drafts.watch(dialog.cloud_index, tier.value, tier.currentTextChanged,
                     saved=lambda: dialog.settings_baseline.screenshot_service_tier,
                     field="screenshot_service_tier", widgets=(tier,))
        baseline = dialog.settings_baseline
        capacity = dialog.capacity_profile
        drafts.watch(4, capacity.currentData, capacity.currentIndexChanged,
                     saved=lambda: dialog.settings_baseline.capacity_profile,
                     field="capacity_profile", widgets=(capacity,))

        def project():
            return dialog.project.currentData()

        hotwords = dialog.hotwords
        drafts.watch(1, hotwords.value, hotwords.words_changed,
                     hotwords.disabled.toggled, saved=lambda: baseline.cloud_asr_project_vocabulary.get(project()),
                     widgets=(hotwords.words, hotwords.disabled), field="cloud_asr_project_vocabulary")
        drafts.watch(1, hotwords.entry.text, hotwords.entry.textChanged, widgets=(hotwords.entry,),
                     field="cloud_asr_project_vocabulary")
        def other_project_asr_changed():
            return any(draft.entry or draft.vocabulary != baseline.cloud_asr_project_vocabulary.get(key)
                       or draft.language != baseline.cloud_asr_project_languages.get(key, "zh_en")
                       for key, draft in dialog.other_project_asr_drafts.items())

        drafts.watch(1, other_project_asr_changed, dialog.project.currentIndexChanged,
                     saved=lambda: False, field="other_project_asr_drafts")
        if self.settings.asr_model == MESSAGE_MODEL:
            choice = dialog.asr_project_language
            drafts.watch(1, choice.currentData, choice.currentIndexChanged,
                         saved=lambda: baseline.cloud_asr_project_languages.get(project(), "zh_en"), widgets=(choice,),
                         field="cloud_asr_project_languages")
        for name, combo in dialog.project_answer_overrides.items():
            drafts.watch(2, combo.currentData, combo.currentIndexChanged,
                         saved=lambda name=name: baseline.answer_project_overrides.get(project(), {}).get(name, ""),
                         field="answer_project_overrides", widgets=(combo,))
        code = dialog.answer_project_code_language
        custom = dialog.answer_custom_code_language

        drafts.watch(2, lambda: self._project_answer_draft(dialog).code_language,
                     code.currentIndexChanged, code.editTextChanged, custom.textChanged,
                     saved=lambda: baseline.answer_project_code_languages.get(project(), "auto"),
                     field="answer_project_code_languages", widgets=(code, custom))
        drafts.watch(2, lambda: bool(dialog.other_project_answer_drafts), dialog.project.currentIndexChanged,
                     saved=lambda: False, field="other_project_answer_drafts")
        for name, field in dialog.window_shortcut_editor.fields.items():
            drafts.watch(dialog.shortcut_index, partial(dialog.window_shortcut_editor.key_text, field),
                         field.keySequenceChanged, saved=lambda name=name: (
                             "" if baseline.window_shortcuts[name] == "Off" else baseline.window_shortcuts[name]),
                         field="window_shortcuts", widgets=(field,))
        for field in ("show_candidate_transcript", "phone_reader_wrap_code", "window_shortcuts"):
            drafts.watch(dialog.shortcut_index if field == "window_shortcuts" else dialog.reading_index,
                         lambda field=field: getattr(dialog, "imported_preferences", {}).get(
                field, getattr(baseline, field)), field=field)
        for field in _LEGACY_USAGE_PREFERENCES:
            drafts.watch(dialog.privacy_index, lambda field=field: getattr(dialog, "imported_preferences", {}).get(
                field, getattr(baseline, field)), field=field)
        drafts.refresh()

    def _add_answer_expression_settings(self, dialog, column) -> None:
        global_defaults, project_overrides = (
            QGroupBox(title, dialog) for title in ("全局回答默认值", "当前项目的回答设置"))
        forms = []
        for group in (global_defaults, project_overrides):
            body = ReadableColumn(group)
            body.setContentsMargins(10, 6, 10, 8)
            form = self._settings_form_rows()
            body.addLayout(form)
            column.addWidget(group)
            forms.append(form)
        defaults, project = dialog.course_forms = forms
        defaults.addRow(settings_note(
            "各项目默认使用这些选项。题目有明确要求时优先按题意作答，已审核的固定稿保留原文。", dialog))
        choices = (
            ("answer_detail_level", "详略", (("concise", "简答"), ("standard", "标准"), ("deep", "详细"))),
            ("answer_tone", "表达方式", (("natural", "自然口语"), ("technical", "正式"))),
            ("answer_structure", "答题结构",
             (("outline_then_explain", "先提纲后解释"), ("point_by_point", "逐点解释"),
              ("conclusion_first", "先说结论"))),
            ("answer_language_preference", "回答语言",
             (("auto", "随题目"), ("zh", "中文"), ("en", "英文"),
              ("zh_with_english_terms", "中文保留英文术语"))),
            ("answer_oral_duration", "普通题口述时长",
             (("auto", "自动"), ("30s", "约 30 秒"), ("60s", "约 60 秒"), ("detailed", "详细展开"))),
        )
        for field, label, options in choices:
            combo = SettingsComboBox(global_defaults)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setMinimumWidth(max(dialog.fontMetrics().horizontalAdvance(text) for _, text in options) + 42)
            _follow_combo_text(combo)
            self._fill_combo(combo, options, getattr(self.settings, field))
            setattr(dialog, field, combo)
            dialog.answer_controls.append(combo)
            defaults.addRow(label, combo)
        defaults.addRow(self._settings_explanations(dialog, "answerExpressionHelp", (
            ("详略", "简答只讲结论和关键理由。标准补上步骤和条件。详细再讲取舍和边界。"),
            ("表达方式", "自然口语用能直接说出口的句子。正式表达更强调术语、因果和条件。"),
            ("答题结构", "提纲会先列要点。逐点解释在每个结论后紧接理由。先说结论用一句话作答，再简述依据。"),
            ("回答语言", "随题目由题目语言决定。也可选中文、英文，或用中文并保留英文专业术语。"),
            ("普通题口述时长", "自动按题目和详略决定篇幅。可参考约 30 秒、约 60 秒组织，或详细展开。"),
        )))
        dialog.strict_unverified_personal_facts = QCheckBox("标记待核实的个人事实", dialog)
        dialog.strict_unverified_personal_facts.setToolTip("资料里找不到依据的个人事实，显示为待核实。")
        dialog.strict_unverified_personal_facts.setChecked(self.settings.strict_unverified_personal_facts)
        dialog.core_controls.append(dialog.strict_unverified_personal_facts)
        defaults.addRow(dialog.strict_unverified_personal_facts)

        project_note = settings_note(
            "在「项目与选材」切换项目。继承项沿用全局值，各项目的草稿可一起保存。", dialog)
        project_note.setObjectName("projectAnswerPreferenceNote")
        project.addRow(project_note)
        self._add_project_answer_preferences(dialog, project)
        project.addRow(settings_note("代码题未指定语言时优先使用所选语言。「由题目决定」会按题意判断。", dialog))

    def _add_project_asr_settings(self, dialog, project_hotwords) -> None:
        dialog.hotwords = _ProjectHotwords(None, dialog)
        dialog.hotwords.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("停用项目热词") + 48)
        dialog.core_controls.append(dialog.hotwords)
        dialog.asr_project_language = SettingsComboBox(dialog)
        dialog.asr_project_language.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("中文和英文") + 42)
        language_options = (("zh_en", "中文和英文"), ("zh", "中文优先"), ("en", "英语优先"))
        self._fill_combo(dialog.asr_project_language, language_options, "zh_en")
        dialog.asr_project_id = None
        dialog.other_project_asr_drafts = {}

        def show_project_asr() -> None:
            saved = dialog.settings_baseline
            available = dict(self.project_options)
            pending = dialog.other_project_asr_drafts
            previous = dialog.asr_project_id
            if previous in available:
                draft = dialog.hotwords.draft(dialog.asr_project_language.currentData())
                if draft != _ProjectAsrDraft.from_settings(saved, previous):
                    pending[previous] = draft
            # The project picker can also be rebuilt after replacing a local pack.
            for key in pending.keys() - available.keys():
                del pending[key]
            project = dialog.project.currentData()
            draft = pending.pop(project, None) or _ProjectAsrDraft.from_settings(saved, project)
            dialog.hotwords.restore_draft(draft)
            dialog.asr_project_language.setCurrentIndex(dialog.asr_project_language.findData(draft.language))
            dialog.asr_project_id = project
            dialog.reviewed_pack = None

        show_project_asr()
        dialog.project.currentIndexChanged.connect(show_project_asr)
        if self.settings.asr_model == MESSAGE_MODEL:
            project_hotwords.addRow("项目识别语言", dialog.asr_project_language)
            dialog.core_controls.append(dialog.asr_project_language)
        else:
            dialog.asr_project_language.hide()
        project_hotwords.addRow("项目热词", dialog.hotwords)

    def _add_project_answer_preferences(self, dialog, form) -> None:
        dialog.project_answer_overrides = {}
        dialog.other_project_answer_drafts = {}
        for name, description, global_combo in (
            ("detail_level", "项目详略", dialog.answer_detail_level),
            ("structure", "项目结构", dialog.answer_structure),
            ("language_preference", "项目语言", dialog.answer_language_preference),
        ):
            combo = FittedSettingsComboBox(form.parentWidget(), {
                "继承全局 · 中文保留英文术语": ("继承 · 中文保留英文术语", "继承：中文含英文术语", "继承·保留英文术语"),
                "继承全局 · 先提纲后解释": ("继承：先提纲后解释",),
                "继承全局 · 先说结论": ("继承：先说结论",),
                "继承全局 · 逐点解释": ("继承：逐点解释",),
            })
            combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("字" * 9) + 42)
            combo.addItem(f"继承全局 · {global_combo.currentText()}", "")
            global_combo.currentTextChanged.connect(
                lambda text, combo=combo: combo.setItemText(0, f"继承全局 · {text}"))
            for index in range(global_combo.count()):
                combo.addItem(global_combo.itemText(index), global_combo.itemData(index))
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setToolTip(combo.currentText())
            _follow_combo_text(combo)
            dialog.project_answer_overrides[name] = combo
            dialog.answer_controls.append(combo)
            form.addRow(description, combo)

        choice = dialog.answer_project_code_language = SettingsComboBox(form.parentWidget())
        choice.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("自定义语言或版本") + 42)
        choice.setEditable(True)
        choice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        choice.setMinimumContentsLength(8)
        choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        _follow_combo_text(choice)
        choice.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        for group, languages in ANSWER_CODE_LANGUAGE_GROUPS:
            for code, label in languages:
                choice.addItem(label if code == "auto" else f"{label} · {group}", code)
        choice.addItem("自定义语言或版本", "custom")
        custom = dialog.answer_custom_code_language = QLineEdit(dialog)
        custom.setMaxLength(MAX_CUSTOM_CODE_LANGUAGE_LENGTH)
        custom.setPlaceholderText("例如 C++23、SystemVerilog 2017")
        choice.currentIndexChanged.connect(lambda: custom.setVisible(choice.currentData() == "custom"))
        form.addRow("项目优先代码语言", choice)
        form.addRow(custom)
        dialog.answer_controls.extend((choice, custom))

        previous_project = None

        def show_project_preferences():
            nonlocal previous_project
            saved = dialog.settings_baseline
            available = dict(self.project_options)
            pending = dialog.other_project_answer_drafts
            if previous_project in available:
                draft = self._project_answer_draft(dialog)
                original = _ProjectAnswerDraft.from_settings(saved, previous_project)
                if draft.overrides != original.overrides or draft.code_language != original.code_language:
                    pending[previous_project] = draft
            for project_id in pending.keys() - available.keys():
                del pending[project_id]
            project = dialog.project.currentData()
            draft = pending.pop(project, None)
            if draft is None:
                draft = _ProjectAnswerDraft.from_settings(saved, project)
            for name, combo in dialog.project_answer_overrides.items():
                combo.setCurrentIndex(max(0, combo.findData(draft.overrides.get(name, ""))))
            index = max(0, choice.findData(draft.code_choice))
            choice.setCurrentIndex(index)
            choice.setEditText(choice.itemText(index) if draft.search_text is None else draft.search_text)
            custom.setText(draft.custom_code)
            custom.setVisible(draft.code_choice == "custom")
            previous_project = project

        dialog.project.currentIndexChanged.connect(show_project_preferences)
        show_project_preferences()

    @staticmethod
    def _project_answer_draft(dialog) -> _ProjectAnswerDraft:
        overrides = {name: control.currentData() for name, control in dialog.project_answer_overrides.items()
                     if control.currentData()}
        code = dialog.answer_project_code_language
        search_text = code.currentText()
        if search_text == code.itemText(code.currentIndex()):
            search_text = None
        return _ProjectAnswerDraft(overrides, code.currentData() or "auto",
                                   dialog.answer_custom_code_language.text(), search_text)

    @staticmethod
    def _settings_explanations(parent, name, entries) -> QFrame:
        return SettingsExplanations(parent, name, entries)

    @staticmethod
    def _fit_settings_label_gutters(form: QFormLayout) -> None:
        # WrapLongRows omits horizontalSpacing when deciding to wrap.
        # Count the gap in the label width so fields stay inside the viewport.
        form.setHorizontalSpacing(0)
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if item and isinstance(label := item.widget(), QLabel):
                label.setContentsMargins(0, 0, 6, 0)

    @staticmethod
    def _settings_form(page: QWidget) -> QFormLayout:
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        column = ReadableColumn(scroll_dialog_body(layout))
        column.setContentsMargins(0, 0, 0, 0)
        form = SessionDesktop._settings_form_rows()
        column.addLayout(form)
        return form

    @staticmethod
    def _settings_form_rows() -> QFormLayout:
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form

    def _open_transcript_folder(self):
        root = getattr(self.material_paths, "root", None)
        if root is not None:
            folder = Path(self._transcript_export_path).parent if self._transcript_export_path else Path(root) / "transcripts"
            if folder.is_dir():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _set_transcript_once_active(self, active, *, consumed=False):
        if self._transcript_once_active == active and not consumed:
            return
        self._transcript_once_active = active
        dialog = self._dialog
        if dialog is None or not hasattr(dialog, "save_session_transcript"):
            return
        combo = dialog.save_session_transcript
        if (active or consumed) and dialog.settings_baseline.save_session_transcript == "once":
            # A settings window may have remained open while the scene
            # started. Mark only the consumed value clean, never other drafts.
            dialog.settings_baseline.save_session_transcript = False
            if combo.currentData() == "once":
                combo.setCurrentIndex(0)
        label = "仅保存本场" if active else "不保存"
        combo.setItemText(0, label)
        combo.setItemData(0, label, Qt.ItemDataRole.ToolTipRole)

    def _refresh_transcript_export(self):
        dialog = self._dialog
        if dialog is None or not hasattr(dialog, "transcript_export_status"):
            return
        if self._transcript_export_pending:
            status = "转写写入失败，请检查磁盘后点「重试保存」。"
        elif self._transcript_export_path:
            status = f"最近保存：{Path(self._transcript_export_path).name}"
        else:
            status = ""
        dialog.transcript_export_status.setText(status)
        dialog.transcript_export_status.setVisible(bool(status))
        dialog.transcript_export_retry.setVisible(self._transcript_export_pending)
        root = getattr(self.material_paths, "root", None)
        folder = (Path(self._transcript_export_path).parent if self._transcript_export_path
                  else Path(root) / "transcripts" if root is not None else None)
        dialog.transcript_export_open.setEnabled(folder is not None and folder.is_dir())

    def _settings_dialog_finished(self, dialog) -> None:
        if self._dialog is not dialog:
            return
        own_save = self._settings_save_dialog is dialog
        # Keep the dialog object and its native surface for the next open, but
        # clear the live handle so lifecycle observers still see the ordinary
        # closed state. ``open_settings`` promotes this parked dialog back to a
        # live handle on the next open.
        if isValid(dialog):
            # A pending or active screenshot operation must retire its dialog
            # completely.  The worker callback keeps a reference to the
            # controls until its receipt is drained, and parking that native
            # surface would allow a late capture result to target a reused
            # settings page.  Ordinary settings closes still park the native
            # surface to avoid the one-frame DWM residue.
            capture_receiver = getattr(dialog, "capture_preview_receiver", None)
            capture_cancel = getattr(dialog, "capture_preview_cancel", None)
            pages = getattr(dialog, "pages", None)
            capture_page = getattr(dialog, "capture_source_page", None)
            capture_active = (
                capture_receiver is not None
                or capture_cancel is not None
                or (pages is not None and capture_page is not None and pages.currentWidget() is capture_page)
            )
            if capture_active:
                self._settings_reusable_dialog = None
                dialog.deleteLater()
            else:
                self._settings_reusable_dialog = dialog
                # The runtime releases its cloud-page owner on ``finished``.
                # Clear the dialog-side mount flag as well so a reused window
                # requests a fresh page owner instead of showing a detached
                # panel whose runtime reference was already retired.
                if hasattr(dialog, "cloud_page_mounted"):
                    dialog.cloud_page_mounted = False
        self._dialog = None
        self._settings_save_dialog = None
        self._settings_close_generation += 1
        generation = self._settings_close_generation
        # Repaint once after the native child has left the event queue and a
        # second time after the compositor's usual frame boundary.  The
        # generation fence prevents a rapid close/reopen from letting a late
        # callback repaint or raise the wrong settings scene.
        owner_ref = ref(self)

        def repaint_owner(g=generation, owner_ref=owner_ref) -> None:
            owner = owner_ref()
            if owner is None or not isValid(owner):
                return
            owner._repaint_after_settings_close(g)

        QTimer.singleShot(0, repaint_owner)
        QTimer.singleShot(32, repaint_owner)
        if qwen := getattr(self, "qwen_preparation", None):
            qwen.sync(self.settings)
        if self._capacity_dialog is not None and self._capacity_dialog.isVisible():
            self._capacity_dialog.request_stop()
        if self._settings_write_wait:
            if own_save or self._settings_write_wait in {"undo", "profile"}:
                self.settings_write_cancelled.emit()
            self._update_controls()

    def _repaint_after_settings_close(self, generation: int) -> None:
        if generation != self._settings_close_generation or self._exit_pending:
            return
        if not self.isVisible():
            return
        self.raise_()
        self.update()

    def settings_write_guard(self, operation: str):
        dialog = self._dialog if operation == "undo" else self._settings_save_dialog
        if dialog is None:
            return None
        approval = dialog.reviewed_pack
        project = dialog.project.currentData()
        return lambda: (self._dialog is dialog and not self._local_data_stop_requested.is_set()
                        and dialog.reviewed_pack is approval and dialog.project.currentData() == project)

    def _show_settings_write(self, operation: str, status: str) -> None:
        waiting = self._settings_write_wait is not None
        self._settings_write_wait = operation if status in {"pending", "writing"} else None
        self._settings_write_active = status == "writing"
        if operation == "transcript_once":
            # The session consumed its single-use grant. A model or device
            # draft in the open dialog is still unsaved; leave its feedback intact.
            self._update_controls()
            return
        dialog = self._dialog
        if dialog is not None:
            dialog.write_active = self._settings_write_active and (
                self._settings_save_dialog is dialog or operation in {"undo", "profile"})
            if status == "preview":
                dialog.message.setText("只撤销预览列出的修改，不会保存当前草稿。")
            elif status == "writing":
                dialog.message.setText("正在保存设置…")
            elif status == "pending":
                dialog.message.setText("正在等待设置文件可写…")
            elif status == "settled":
                if self._settings_save_dialog is dialog:
                    self._settings_save_dialog = None
                dialog.message.setText("设置已写入。请重新打开设置查看当前值。")
            elif self._settings_save_dialog is dialog:
                self._settings_save_dialog = None
                if status == "saved":
                    self._confirm_settings_saved(dialog)
                elif status == "failed":
                    self._show_settings_save_error(dialog)
                else:
                    dialog.message.setText("已取消等待，设置未保存。")
            elif waiting and operation != "undo":
                if status == "failed":
                    self._show_settings_save_error(dialog)
                else:
                    dialog.message.setText("设置已保存。" if status == "saved" else "已取消等待，设置未保存。")
            elif waiting and status == "retired":
                dialog.message.setText("已取消等待，设置未撤销。")
        self._update_controls()

    def _settings_candidate(self, dialog):
        if dialog.course.route_draft_blocks_switch():
            return None
        baseline = dialog.settings_baseline
        display = {name: getattr(self.settings, name) for name in LIVE_DISPLAY_SETTINGS}
        # Core controls retain their original values even when a new session
        # reloads settings. They cannot overwrite the reloaded permissions.
        if replace(baseline, **display) != self.settings:
            dialog.message.setText("当前设置已更新，请重新打开设置后再修改。")
            return None
        available = dict(self.project_options)
        if dialog.project.currentData() not in available:
            needs_import = getattr(self.material_paths, "portable", False) and not self.project_options
            dialog.navigation.setCurrentRow(0)
            dialog.message.setText("请在「管理本地资料包」中导入并启用一个项目，再保存设置。"
                                   if needs_import else "请先选择有效项目。")
            return None
        project_id = dialog.project.currentData()
        if dialog.asr_project_id != project_id:
            dialog.navigation.setCurrentRow(0)
            dialog.message.setText("识别设置与项目不一致，请重新选择项目后再保存。")
            return None
        drafts = {key: draft for key, draft in dialog.other_project_asr_drafts.items() if key in available}
        for key, draft in drafts.items():
            if draft.entry:
                dialog.navigation.setCurrentRow(0)
                enable = "先取消停用，" if draft.disabled else ""
                dialog.message.setText(f"请切回「{available[key]}」，{enable}添加或清空未完成的项目热词后再保存。")
                return None
        if dialog.hotwords.disabled.isChecked() and dialog.hotwords.entry.text():
            dialog.navigation.setCurrentRow(1)
            dialog.message.setText("请先取消停用，添加或清空未完成的项目热词后再保存。")
            return None
        if not dialog.hotwords.add_word():
            dialog.navigation.setCurrentRow(1)
            dialog.message.setText("请核对尚未添加的项目热词。")
            return None
        drafts[project_id] = dialog.hotwords.draft(dialog.asr_project_language.currentData())
        vocabulary = dict(self.settings.cloud_asr_project_vocabulary)
        languages = dict(self.settings.cloud_asr_project_languages)
        for key, draft in drafts.items():
            if draft.vocabulary is None:
                vocabulary.pop(key, None)
            else:
                vocabulary[key] = draft.vocabulary
            if self.settings.asr_model == MESSAGE_MODEL and draft.language != languages.get(key, "zh_en"):
                if draft.language == "zh_en":
                    languages.pop(key, None)
                else:
                    languages[key] = draft.language
        phone_mode = dialog.phone_start_mode.currentData()
        capture_id = dialog.screen_capture_display_id.currentData() or ""
        window_mode = capture_id.startswith("window:")
        services = self.project_answer_order(self._cloud_settings_candidate(dialog), project_id)
        settings = replace(services, active_project_id=project_id,
                           microphone_device_id=_audio_combo_value(dialog.microphone),
                           loopback_device_id=_audio_combo_value(dialog.loopback),
                           auto_start_training=dialog.auto_start_training.isChecked(),
                           save_session_transcript=dialog.save_session_transcript.currentData(),
                           recovery_mode=dialog.recovery_mode.currentData(),
                           guardian_max_reopens=dialog.guardian_max_reopens.currentData(),
                           deepseek_context_history_turns=dialog.deepseek_context_history_turns.currentData(),
                           deepseek_spoken_summary_enabled=dialog.deepseek_spoken_summary_enabled.currentData(),
                           mobile_web_enabled=phone_mode == "auto",
                           phone_start_mode=self.settings.phone_start_mode
                           if phone_mode == self.settings.effective_phone_start_mode else phone_mode,
                           cloud_asr_endpoint=dialog.cloud_asr_endpoint.text().strip(),
                           strict_unverified_personal_facts=dialog.strict_unverified_personal_facts.isChecked(),
                           screen_capture_display_id="" if window_mode else capture_id,
                           screen_capture_window_id=capture_id.removeprefix("window:") if window_mode else "",
                           capacity_profile=dialog.capacity_profile.currentData(),
                           diagnostic_report_retention=dialog.diagnostic_report_retention.currentData(),
                           cloud_asr_project_languages=languages,
                           cloud_asr_project_vocabulary=vocabulary)
        if imported := getattr(dialog, "imported_preferences", None):
            prior_usage = {key: imported[key] for key in _LEGACY_USAGE_PREFERENCES if key in imported}
            settings = replace(settings, **prior_usage)
        settings = self._reading_settings_candidate(dialog, settings)
        return self._answer_settings_candidate(dialog, settings) if settings is not None else None

    def _reading_settings_candidate(self, dialog, settings: AppSettings) -> AppSettings | None:
        from .data_management_dialog import imported_display_preferences

        baseline = dialog.settings_baseline
        changes = imported_display_preferences(dialog, settings)
        delay = round(dialog.interviewer_final_delay.value() * 1000)
        if delay != baseline.interviewer_final_delay_ms:
            changes["interviewer_final_delay_ms"] = delay
        recovery_buffer = dialog.audio_recovery_buffer_seconds.value()
        if recovery_buffer != baseline.audio_recovery_buffer_seconds:
            changes["audio_recovery_buffer_seconds"] = recovery_buffer
        for field, control in dialog.reading_controls.items():
            if isinstance(control, QCheckBox):
                value = control.isChecked()
            else:
                value = control.value() if isinstance(control, QSpinBox) else control.currentData()
            if value != getattr(baseline, field):
                changes[field] = value
        try:
            shortcuts = dialog.window_shortcut_editor.value()
        except ValueError as error:
            dialog.navigation.setCurrentRow(dialog.shortcut_index)
            dialog.message.setText(str(error))
            return None
        if shortcuts != baseline.window_shortcuts:
            changes["window_shortcuts"] = shortcuts
        return replace(settings, **changes)

    def _answer_settings_candidate(self, dialog, settings: AppSettings, *,
                                   include_other_projects: bool = True) -> AppSettings | None:
        languages = dict(settings.answer_project_code_languages)
        overrides = dict(settings.answer_project_overrides)
        available = dict(self.project_options)
        project_drafts = ({project: draft for project, draft in dialog.other_project_answer_drafts.items()
                           if project in available} if include_other_projects else {})
        project_drafts[settings.active_project_id] = self._project_answer_draft(dialog)
        for project, draft in project_drafts.items():
            code_language = draft.code_language
            if not is_answer_code_language(code_language):
                dialog.navigation.setCurrentRow(2)
                scope = f"「{available[project]}」" if project != settings.active_project_id else ""
                dialog.message.setText(f"{scope}请选择列表中的代码语言，或填写有效的自定义语言。")
                return None
            if code_language == "auto":
                languages.pop(project, None)
            else:
                languages[project] = code_language
            if draft.overrides:
                overrides[project] = draft.overrides
            else:
                overrides.pop(project, None)
        return replace(settings, answer_detail_level=dialog.answer_detail_level.currentData(),
                       answer_tone=dialog.answer_tone.currentData(),
                       answer_structure=dialog.answer_structure.currentData(),
                       answer_language_preference=dialog.answer_language_preference.currentData(),
                       answer_oral_duration=dialog.answer_oral_duration.currentData(),
                       answer_project_overrides=overrides,
                       answer_project_code_languages=languages)

    def _confirm_settings_undo(self, current, restored, changes, approved) -> bool:
        from .settings_undo import undo_entries, undo_review

        dialog = self._dialog
        if dialog is None or not dialog.isVisible() or dialog.undo_applied:
            return False
        previous = visible_transient(dialog, WorkAreaDialog, "settingsUndoPreview")
        if previous is not None:
            return self.reveal_sensitive_popup(previous)
        entries = undo_entries(dialog, current, restored, changes)
        entries.extend(dialog.course.route_changes(current, restored))
        if not entries:
            dialog.message.setText("没有可撤销的修改。")
            return False
        preview = undo_review(dialog, entries, approved)
        if not self.admit_sensitive_popup(preview):
            preview.deleteLater()
            dialog.message.setText("无法保护撤销预览，设置未改变。")
            return False
        preview.open()
        return True

    def _preview_settings(self, dialog) -> None:
        from .settings_changes import settings_changes, show_changes

        changes = settings_changes(dialog, self._project_answer_draft(dialog))
        if pending := dialog.course.pending_order():
            changes.append(("随项目保存", dialog.course.route_changes(self.settings, pending)))
        if not changes:
            dialog.drafts.show_empty_preview()
            return

        preview = WorkAreaDialog(dialog)
        count = sum(len(entries) for _, entries in changes)
        preview.preferred_size = (610, min(480, 116 + 75 * count))
        preview.setObjectName("settingsChangePreview")
        preview.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        preview.setWindowTitle("待保存的变更")
        layout = QVBoxLayout(preview)
        text = QPlainTextEdit(preview)
        text.setAccessibleName("待保存的变更")
        text.setReadOnly(True)
        text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        text.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        show_changes(text, changes)
        layout.addWidget(text)
        close = QPushButton("返回设置", preview)
        connect_qt(close, "clicked()", preview, "accept()")
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        if self.admit_sensitive_popup(preview):
            preview.open()
        else:
            preview.deleteLater()

    @Slot()
    def _capture_displays_changed(self) -> None:
        dialog = self._dialog
        if dialog is None or not hasattr(dialog, "capture_display_revision"):
            return
        dialog.capture_display_revision += 1
        dialog.capture_source_revision += 1
        _retire_capture_preview(dialog)
        if self._capture_source_page_visible(dialog):
            dialog.message.setText("显示器配置已变化。来源会自动刷新，可再尝试截图。")
            self._refresh_displays(dialog)

    def _capture_source_page_visible(self, dialog) -> bool:
        return (self._dialog is dialog and dialog.isVisible() and not dialog.isMinimized()
                and dialog.pages.currentWidget() is dialog.capture_source_page
                and not self._exit_pending and not self._local_data_stop_requested.is_set())

    def _sync_capture_source_timer(self, dialog) -> None:
        timer = dialog.capture_source_timer
        if self._capture_source_page_visible(dialog):
            if not timer.isActive():
                dialog.capture_source_revision += 1
                combo = dialog.screen_capture_display_id
                dialog.check_entry_window = combo.isEnabled() and combo.currentData().startswith("window:")
                timer.start()
                self._refresh_displays(dialog)
        elif timer.isActive():
            dialog.capture_source_revision += 1
            timer.stop()
            _retire_capture_preview(dialog)

    def _refresh_displays(self, dialog) -> None:
        from .personal_materials_dialog import _LocalOperation

        if not self._capture_source_page_visible(dialog):
            return
        if self._capture_sources_request is not None or dialog.screen_capture_display_id.view().isVisible():
            return
        completion = Future()
        self._capture_sources_request = dialog, dialog.capture_source_revision, completion
        _LocalOperation(
            self._read_capture_sources, self._capture_sources_finished, completion=completion, retain_value=False,
        ).start()

    @staticmethod
    def _read_capture_sources():
        from ..screen_capture.backends import list_gdi_displays
        from ..screen_capture.contracts import ScreenCaptureError
        from ..screen_capture.windows import list_capture_windows

        try:
            displays = list_gdi_displays()
            display_options = [(item.display_id, f"{item.name} · {item.width} × {item.height}"
                                + (" · 主屏" if item.primary else ""))
                               for item in displays]
            display_error = ""
        except (ScreenCaptureError, OSError) as error:
            display_options = None
            display_error = (f"显示器读取失败（{error}）" if isinstance(error, ScreenCaptureError)
                             else "显示器读取失败")
        try:
            windows = list_capture_windows()
            window_options = [(f"window:{item.window_id}", f"窗口 · {item.title}") for item in windows]
            window_error = ""
        except (ScreenCaptureError, OSError) as error:
            window_options = None
            window_error = (f"窗口读取失败（{error}）" if isinstance(error, ScreenCaptureError)
                            else "窗口读取失败")
        return display_options, window_options, " · ".join(filter(None, (display_error, window_error)))

    @Slot(object, str)
    def _finish_capture_source_read(self, result, error: str) -> None:
        from ..screen_capture.windows import MAX_CAPTURE_WINDOWS

        owner, revision, _ = self._capture_sources_request
        self._capture_sources_request = None
        dialog = self._dialog
        if dialog is None or not self._capture_source_page_visible(dialog):
            return
        if dialog is not owner or revision != dialog.capture_source_revision:
            self._refresh_displays(dialog)
            return
        combo = dialog.screen_capture_display_id
        if combo.view().isVisible():
            return
        display_options, window_options, warning = (
            (None, None, "暂时无法读取截图来源，将自动重试。") if error or result is None else result
        )
        # A capped list can prove a window exists, but not that it disappeared.
        # Once checked, later polls must not widen a trial capture to the desktop.
        limited = window_options is not None and len(window_options) >= MAX_CAPTURE_WINDOWS
        found = combo.currentData() in dict(window_options or ())
        if dialog.check_entry_window and window_options is not None and (found or not limited):
            dialog.check_entry_window = False
            if not found and combo.isEnabled() and self._phase == "stopped":
                combo.setCurrentIndex(combo.findData(""))
                primary = next((label for _, label in display_options or () if label.endswith(" · 主屏")), "")
                target = f"主显示器全屏（{primary.removesuffix(' · 主屏')}）" if primary else "主显示器全屏"
                dialog.capture_fallback_note.setText(f"原窗口已不可用，已改选{target}。保存前请核对范围。")
                dialog.capture_fallback_note.show()
                dialog.schedule_page_reflow()
        if dialog.capture_source_status.text() != warning:
            dialog.capture_source_status.setText(warning)
            dialog.capture_source_status.setVisible(bool(warning))
            dialog.schedule_page_reflow()
        previous = [(combo.itemData(index), combo.itemText(index)) for index in range(combo.count())]
        selected = combo.currentData()
        old_caption = combo.currentText()

        def ordered(group, is_window):
            old = [(key, label) for key, label in previous if key and key.startswith("window:") == is_window]
            if group is None:
                return old
            fresh = dict(group)
            # Windows enumeration follows z-order, which changes as people switch apps.
            return [(key, fresh.pop(key)) for key, _ in old if key in fresh] + list(fresh.items())

        options = [("", "主显示器全屏"), *ordered(display_options, False), *ordered(window_options, True)]
        if selected and selected not in dict(options):
            if selected.startswith("window:") and limited:
                options.append((selected, old_caption))
            else:
                options.append((selected, f"{old_caption.removesuffix(' · 等待读取').removesuffix(' · 已不可用')} · 已不可用"))
        if options != previous:
            # Keep selection and draft state tied to the source ID, not the list's row number.
            with QSignalBlocker(combo):
                self._fill_combo(combo, options, selected)
            combo.setToolTip(combo.currentText())

    @staticmethod
    def _selected_capture(dialog):
        from ..application.local_capacity import capture_display_sample
        from ..screen_capture.windows import capture_window

        source = dialog.screen_capture_display_id.currentData() or ""
        if source.startswith("window:"):
            return partial(capture_window, source.removeprefix("window:"))
        return partial(capture_display_sample, source)

    def _test_capture_source(self, dialog) -> None:
        from .personal_materials_dialog import _LocalOperation

        if self._phase != "stopped" or self._local_data_stop_requested.is_set():
            return
        if (getattr(dialog, "capture_preview_receiver", None) is not None
                or not self._allow_local_capture(dialog)):
            return
        source = dialog.screen_capture_display_id.currentData()
        display_revision = dialog.capture_display_revision
        source_revision = dialog.capture_source_revision
        cancel = Event()

        def still_current():
            return (not cancel.is_set() and self._dialog is dialog and self._phase == "stopped"
                    and self._capture_source_page_visible(dialog)
                    and dialog.capture_display_revision == display_revision
                    and dialog.capture_source_revision == source_revision
                    and dialog.screen_capture_display_id.currentData() == source
                    and not self._local_data_stop_requested.is_set())

        if not still_current():
            return
        capture = self._selected_capture(dialog)
        previous = visible_transient(dialog, WorkAreaDialog, "captureImagePreview")
        if previous is not None:
            previous.reject()
        self._capture_preview = Future()
        dialog.message.setText("正在截取选定来源…")

        def received(result, error):
            if dialog.capture_preview_receiver is not received:
                return
            try:
                if still_current():
                    deliver(result, error)
            finally:
                dialog.capture_preview_receiver = dialog.capture_preview_cancel = None
                if (not still_current() and self._dialog is dialog
                        and dialog.message.toolTip() == "正在截取选定来源…"):
                    dialog.message.setText("已取消本次试截图。")

        def deliver(result, error):
            if error:
                message = _SCREENSHOT_FAILURE_MESSAGES.get(str(error), "未取得可用的截图。")
                dialog.message.setText(f"试截图失败。{message}")
            elif result is not None:
                frame, elapsed = result
                display_id = source or ""
                window = display_id.startswith("window:")
                method = "WGC" if window else "GDI"
                samples = [(method, frame, elapsed)]
                comparison = ("WGC 截取指定窗口。GDI 与 Qt 取显示器画面，作用范围不同。"
                              if window else "耗时含截取与 PNG 编码，受本次画面影响。")
                if not window:
                    from ..screen_capture.backends import QtPrimaryScreenBackend

                    started = perf_counter()
                    try:
                        alternate = QtPrimaryScreenBackend().capture_display(display_id)
                    except (RuntimeError, OSError):
                        comparison = "Qt 未取得同一显示器的截图。"
                    else:
                        if (alternate.width, alternate.height) == (frame.width, frame.height):
                            samples.append(("Qt", alternate, perf_counter() - started))
                        else:
                            comparison = (f"Qt 取得 {alternate.width} × {alternate.height}，"
                                          "与 GDI 的原始像素尺寸不同，不能直接比较耗时。")
                if not still_current():
                    return
                details = "\n".join(f"{name} · {sample.width} × {sample.height} · "
                                    f"{len(sample.png_bytes) / 1_000_000:.2f} MB · {ms * 1000:.0f} ms"
                                    for name, sample, ms in samples)
                shown = self._show_capture_image(
                    dialog, frame.png_bytes, "本次试截图", current=still_current,
                    details=f"{details}\n{comparison}",
                    alternate=samples[1][1].png_bytes if len(samples) > 1 else None,
                )
                if still_current():
                    dialog.message.setText(f"试截图完成 · {frame.width} × {frame.height}，仅在本机预览。"
                                           if shown else "未能打开试截图预览。")

        # Keep this request exclusive through the GUI comparison and popup admission.
        dialog.capture_preview_cancel = cancel
        dialog.capture_preview_receiver = received
        if not getattr(dialog, "capture_preview_connected", False):
            dialog.capture_preview_finished.connect(
                lambda frame, error: dialog.capture_preview_receiver and dialog.capture_preview_receiver(frame, error))
            dialog.capture_preview_connected = True
        stop = self._local_data_stop_requested
        def capture_sample():
            from ..screen_capture.contracts import ScreenCaptureError

            if stop.is_set() or cancel.is_set():
                return None
            started = perf_counter()
            try:
                frame = capture()
            except Exception as exc:
                # Keep native failure text and its object graph out of the Future.
                code = str(exc) if isinstance(exc, ScreenCaptureError) else ""
            else:
                return frame, perf_counter() - started
            raise ScreenCaptureError(code if code in _SCREENSHOT_FAILURE_MESSAGES else "SCREEN-CAPTURE-FAILED")

        _LocalOperation(
            capture_sample, dialog.capture_preview_finished, completion=self._capture_preview, retain_value=False,
        ).start()

    def _capture_preview_status(self) -> str:
        from ..screen_capture.contracts import ScreenCaptureError

        if self._capture_preview is None:
            return "not_requested"
        if not self._capture_preview.done():
            return "pending"
        _, error = self._capture_preview.result()
        return ("unconfirmed" if isinstance(error, ScreenCaptureError) and str(error) == "SCREEN-CAPTURE-RELEASE"
                else "closed")

    def _allow_local_capture(self, dialog) -> bool:
        if getattr(dialog, "capture_preview_receiver", None) is not None:
            return False
        statuses = [self._capture_preview_status()]
        if self._capacity_dialog is not None:
            statuses.append(self._capacity_dialog.stop_status())
        if "unconfirmed" in statuses:
            dialog.message.setText("上一次截图资源释放未确认。请退出后重开。")
            return False
        if "pending" in statuses:
            dialog.message.setText("正在完成上一次截图检测。")
            return False
        return True

    def _show_capture_image(self, parent, png, title, *, details="", alternate=None, current=None) -> bool:
        preferred_size = (840, 650)
        work_area = owner_available_geometry(parent, self)
        if work_area is None:
            return False
        pixel_ratio = parent.devicePixelRatioF()
        maximum_size = QSize(math.ceil(min(preferred_size[0], work_area.width() * 0.9) * pixel_ratio),
                             math.ceil(min(preferred_size[1], work_area.height() * 0.9) * pixel_ratio))
        pixmap = _scaled_capture_pixmap(png, maximum_size)
        if pixmap.isNull():
            return False
        previous = visible_transient(parent, WorkAreaDialog, "captureImagePreview")
        if previous is not None:
            previous.reject()
        preview = WorkAreaDialog(parent)
        preview.preferred_size = preferred_size
        preview.setObjectName("captureImagePreview")
        preview.setWindowTitle(title)
        preview.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        body = QVBoxLayout(preview)
        if details:
            summary = QLabel(details)
            summary.setTextFormat(Qt.TextFormat.PlainText)
            summary.setWordWrap(True)
            body.addWidget(summary)
        primary = _CaptureImageView(pixmap, preview)
        other = _scaled_capture_pixmap(alternate, maximum_size) if alternate is not None else QPixmap()
        if other.isNull():
            body.addWidget(primary, 1)
        else:
            views = QStackedWidget(preview)
            views.addWidget(primary)
            views.addWidget(_CaptureImageView(other, views))
            method = SettingsComboBox(preview)
            method.addItems(("预览 GDI", "预览 Qt"))
            connect_qt(method, "currentIndexChanged(int)", views, "setCurrentIndex(int)")
            body.addWidget(method, alignment=Qt.AlignmentFlag.AlignLeft)
            body.addWidget(views, 1)
        if self.admit_sensitive_popup(preview) and (current is None or current()):
            preview.show()
            return True
        preview.deleteLater()
        return False

    def _open_capacity_dialog(self, dialog) -> None:
        from .capacity_dialog import CapacityDialog

        if (self._phase != "stopped" or self._local_data_stop_requested.is_set()
                or not self._allow_local_capture(dialog)):
            return
        previous = self._capacity_dialog
        if previous is not None:
            if previous.isVisible():
                previous.raise_()
                return
            previous.deleteLater()
        source = dialog.screen_capture_display_id.currentData()
        display_revision = dialog.capture_display_revision
        # The capture receipt and a pending save may outlive the settings form.
        owner = ref(dialog)

        def current() -> bool:
            dialog = owner()
            return (dialog is not None and self._dialog is dialog and self._phase == "stopped"
                    and dialog.screen_capture_display_id.currentData() == source
                    and dialog.capture_display_revision == display_revision and not self._exit_pending)

        def apply(profile):
            if not current() or not self._dialog.save_button.isEnabled():
                return False

            def completed(saved):
                dialog = owner()
                if dialog is None or self._dialog is not dialog:
                    return
                if saved:
                    dialog.settings_baseline.capacity_profile = profile
                    dialog.capacity_profile.setCurrentIndex(dialog.capacity_profile.findData(profile))
                    dialog.drafts.refresh()
                    dialog.message.setText("容量档位已保存，下场生效。")
                else:
                    self._show_settings_save_error(dialog)

            if self.settings.capacity_profile == profile:
                completed(True)
            else:
                self.capacity_profile_save_requested.emit(replace(self.settings, capacity_profile=profile),
                                                          completed, current)
            return True

        capacity = self._capacity_dialog = CapacityDialog(
            self, capture=self._selected_capture(dialog), active_profile=self.settings.capacity_profile,
            source_name=dialog.screen_capture_display_id.currentText(), apply_profile=apply,
            is_current=current, stop_requested=self._local_data_stop_requested.is_set)
        if self.admit_sensitive_popup(capacity):
            capacity.open()
        else:
            self._capacity_dialog = None
            capacity.deleteLater()

    def _cloud_settings_candidate(self, dialog) -> AppSettings:
        settings = self.settings
        mode = dialog.candidate_context_mode.currentData()
        # The older microphone flag still gates the effective mode, so the
        # draft projects both fields together for disclosure and save.
        return replace(settings, candidate_microphone_enabled=mode != "off",
                       candidate_context_mode=settings.candidate_context_mode
                       if mode == settings.effective_candidate_context_mode else mode,
                       asr_enabled=(dialog.asr_enabled.isChecked() if hasattr(dialog, "asr_enabled")
                                    else settings.asr_enabled),
                       deepseek_external_enabled=dialog.deepseek_external_enabled.isChecked(),
                       web_research_enabled=dialog.web_research_enabled.isChecked(),
                       deepseek_answer_thinking_mode=dialog.deepseek_answer_thinking_mode.currentData(),
                       screenshot_follow_answer_options=dialog.screenshot_follow_answer_options.isChecked(),
                       screenshot_reasoning_effort=dialog.screenshot_effort_value(),
                       screenshot_service_tier=dialog.screenshot_service_tier.value(),
                       answer_material_strategy=dialog.answer_material_strategy.currentData(),
                       semantic_retrieval_model=dialog.semantic_retrieval_model.currentData(),
                       gte_query_character_limit=dialog.gte_query_character_limit.currentData(),
                       gte_recommendation_seconds=dialog.gte_recommendation_seconds.value(),
                       qwen_use_gpu=dialog.qwen_use_gpu.isChecked(),
                       qwen_query_character_limit=dialog.qwen_query_character_limit.currentData(),
                       qwen_recommendation_seconds=dialog.qwen_recommendation_seconds.value(),
                       qwen_wait_seconds=dialog.qwen_wait_seconds.value(),
                       qwen_keep_project_indexes=dialog.qwen_keep_project_indexes.isChecked())

    def _cloud_flow_text(self, settings):
        from ..application.cloud_data_flow import cloud_flow_text

        if settings.active_project_id in self.course_projects:
            settings = replace(settings, web_research_enabled=False, answer_material_strategy="broad")
            return cloud_flow_text(settings).replace(
                "当前项目约半份资料正文及固定卡，有效发送量受模型窗口限制",
                "本题使用的教材定理和方法（最多 12 条），以及手动启用的章节资料")
        return cloud_flow_text(settings)

    def _cloud_flow_views(self, parent):
        from ..application.cloud_data_flow import editor_probe_text, service_preview

        # The two save actions have different owners. Preview each in isolation and never call
        # _settings_candidate here: it can commit pending hotwords or navigate away on error.
        views = {"当前生效": self._cloud_flow_text(self.settings)}
        settings = self._cloud_settings_candidate(parent) if self._phase == "stopped" else self.settings
        if self._phase == "stopped":
            settings = self.project_answer_order(settings, parent.project.currentData())
            settings = replace(
                settings, active_project_id=parent.project.currentData() or self.settings.active_project_id,
                cloud_asr_endpoint=parent.cloud_asr_endpoint.text().strip(),
                deepseek_context_history_turns=parent.deepseek_context_history_turns.currentData(),
                deepseek_spoken_summary_enabled=parent.deepseek_spoken_summary_enabled.currentData(),
            )
            pending = self._cloud_flow_text(settings)
            if pending != views["当前生效"]:
                views["设置保存后预览"] = "仅预览设置页保存的变化。答题服务列表需单独保存。\n\n" + pending
            routes = getattr(parent, "screenshot_routes", None)
            if routes is not None and routes.dirty():
                try:
                    projected = service_preview(self.settings, routes.draft_values(), parent.screenshot_draft())
                    text = self._cloud_flow_text(projected)
                except ValueError:
                    text = "模型草稿不完整或冲突，请先核对接口、模型和档位。"
                views["答题服务保存后预览"] = "仅预览单独保存答题服务后的变化。\n\n" + text
            if routes is not None and routes.editor is not None:
                try:
                    profile = routes.editor.profile()
                    image, _ = routes.test_profile(profile, True)
                    views["编辑器单项自测"] = editor_probe_text(profile, image)
                except ValueError:
                    views["编辑器单项自测"] = "当前模型填写不完整，请先核对模型和接口。"
        return views

    def _preview_cloud_data(self, parent) -> None:
        views = self._cloud_flow_views(parent)
        dialog = WorkAreaDialog(parent)
        dialog.preferred_size = (570, 540)
        dialog.setUpdatesEnabled(False)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setWindowTitle("云请求数据预览")
        layout = QVBoxLayout(dialog)
        scope = SettingsComboBox(dialog)
        scope.setObjectName("cloudFlowScope")
        scope.setAccessibleName("查看哪一份云请求配置")
        scope.addItems(list(views))
        scope.setEnabled(len(views) > 1)
        layout.addWidget(scope)
        note = QPlainTextEdit(dialog)
        note.setReadOnly(True)
        note.setAccessibleName("接收方、发送内容及条件")
        layout.addWidget(note)
        scope.setCurrentIndex(1 if len(views) > 1 and "保存后预览" in scope.itemText(1) else 0)
        note.setPlainText(views[scope.currentText()])
        scope.currentTextChanged.connect(lambda name: note.setPlainText(views[name]))
        if not self.admit_sensitive_popup(dialog):
            dialog.deleteLater()
            return
        dialog.setUpdatesEnabled(True)
        dialog.open()

    def _open_materials(self, parent, *, preview_current=True):
        if (self._dialog is not parent or self.material_paths is None
                or self._local_data_stop_requested.is_set() or self._exit_pending):
            return
        from ..knowledge.project_registry import ProjectPackRegistry
        from .personal_materials_dialog import PersonalMaterialsDialog

        if parent.material_review is not None:
            if not self.reveal_sensitive_popup(parent.material_review):
                return None
            if isinstance(parent.material_review, PersonalMaterialsDialog):
                return parent.material_review
            return None
        previous = self._materials_dialog
        if (previous is not None and previous.stop_status() != "closed"
                and not previous.can_reopen_after_retirement()):
            parent.message.setText("上次资料操作尚未结束，请稍后再打开。"
                                   if previous.stop_status() == "pending" else "上次资料操作未确认清理，请查看诊断。")
            return
        hotwords_for_project = self.settings.cloud_asr_project_vocabulary.get

        def refresh_project(project_id: str) -> None:
            if dialog.preview is None or dialog.preview[0] or dialog.preview[1].project_id != project_id:
                return
            try:
                registry = ProjectPackRegistry(self.material_paths)
                options, unavailable = registry.selection_options()
            except (OSError, ValueError):
                parent.message.setText("资料包目录无法读取，请检查后重试。")
                return
            saved = self.settings.active_project_id
            if saved and saved not in dict(options) and saved not in unavailable:
                unavailable = (*unavailable, saved)
            self.project_options, self.unavailable_projects = options, unavailable
            self.read_course_projects(registry)
            if self.gte_preparation is not None:
                self.gte_preparation.invalidate(project_id)
            if project_id == saved:
                self.preflight_checks.invalidate("project", "asr_candidate", "asr_interviewer")
            else:
                self._refresh_preflight_overview()
            if project_id not in dict(options):
                self._fill_project_combo(parent.project, parent.project.currentData())
                parent.reviewed_pack = None
                parent.message.setText("选中的项目资料不可用，请修复或重新选择。")
                return
            self._fill_project_combo(parent.project, project_id)
            parent.reviewed_pack = (project_id, hotwords_for_project(project_id)), dialog.preview[1]
            if project_id == saved:
                self.qwen_assets_changed.emit()
            code = self.error_label.property("errorCode")
            if code in {"START-PORTABLE-PROJECT-REQUIRED", "START-PROJECT-UNAVAILABLE"}:
                if not self.settings.active_project_id:
                    self._show_local_error("START-PORTABLE-SETUP")
                elif self.settings.active_project_id in dict(options):
                    self._resolve_error(code)

        def finished():
            if parent.material_review is dialog:
                parent.material_review = None
            # Keep pending reads and unconfirmed cleanup visible to shutdown.
            if self._materials_dialog is dialog and dialog.stop_status() == "closed":
                self._materials_dialog = None

        dialog = self._materials_dialog = PersonalMaterialsDialog(
            self.material_paths, parent.project.currentData(), hotwords_for_project, parent,
            admit_popup=self.admit_sensitive_popup, retirement_projects=previous.retirement_projects if previous else (),
            retirement_handles_unconfirmed=previous.retirement_handles_unconfirmed if previous else False,
            preview_current=preview_current)
        if not self.admit_sensitive_popup(dialog) or self._local_data_stop_requested.is_set():
            dialog.request_stop()
            finished()
            dialog.deleteLater()
            return
        parent.material_review = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(finished)
        dialog.project_activated.connect(refresh_project)
        dialog.open()
        return dialog

    def _confirm_project_switch(self, parent, settings, review_key) -> None:
        from .personal_materials_dialog import ProjectSelectionPreview

        if self.material_paths is None:
            parent.message.setText("当前无法预览项目资料。请先检查资料目录。")
            return
        dialog = ProjectSelectionPreview(parent, stop_requested=self._local_data_stop_requested)
        dialog.compare_from = self.settings
        dialog.compare_to = settings
        if summary := parent.course.route_text(self.settings, settings):
            notice = settings_note(summary, dialog)
            notice.setObjectName("reviewCourseRoutes")
            dialog.status.parentWidget().layout().insertWidget(1, notice)
        if not self.admit_sensitive_popup(dialog):
            dialog.deleteLater()
            return
        parent.material_review = dialog
        current_project = self.settings.active_project_id

        def reviewed(result):
            parent.material_review = None
            if (self._dialog is not parent or self._phase != "stopped"
                    or self._local_data_stop_requested.is_set()):
                return
            preview = dialog.reviewed_pack
            if (result != QDialog.DialogCode.Accepted or preview is None
                    or preview.project_id != review_key[0]):
                parent.project.setCurrentIndex(parent.project.findData(self.settings.active_project_id))
                parent.message.setText("已取消项目切换。")
                return
            candidate = self._settings_candidate(parent)
            if candidate is None:
                return
            settings_with_display = replace(settings, **{name: getattr(candidate, name) for name in LIVE_DISPLAY_SETTINGS})
            if self.settings.active_project_id != current_project or candidate != settings_with_display:
                parent.message.setText("设置已有变更，请重新保存以预览并核对。")
                return
            parent.reviewed_pack = review_key, preview
            self._save_settings()

        dialog.finished.connect(reviewed)
        completion = self._project_read = Future()
        dialog.open()
        dialog.load(self.material_paths, *review_key, completion=completion)

    def _recheck_project_switch(self, dialog, settings) -> None:
        from ..knowledge.personal_materials import PersonalMaterials
        from .personal_materials_dialog import _LocalOperation

        if self._pending_project_save is not None:
            dialog.message.setText("正在复核资料包，请稍后再保存。")
            return
        approval = dialog.reviewed_pack
        (project_id, hotwords), preview = approval
        materials = PersonalMaterials(self.material_paths)
        self._pending_project_save = dialog, settings, self.settings.active_project_id, approval
        completion = self._project_read = Future()
        stop = self._local_data_stop_requested
        dialog.message.setText("正在复核已预览的资料包…")

        def verify():
            if stop.is_set():
                return False
            current = materials.preview(project_id, hotwords=hotwords)
            return (current.project_id, current.epoch, current.fingerprint) == (
                preview.project_id, preview.epoch, preview.fingerprint)

        _LocalOperation(verify, self._pack_rechecked, completion=completion).start()

    def _finish_project_save(self, matches, error) -> None:
        pending, self._pending_project_save = self._pending_project_save, None
        if pending is None:
            return
        dialog, settings, current_project, approval = pending
        if self._dialog is not dialog or self._exit_pending or self._phase != "stopped" or dialog.undo_applied:
            return
        if error or matches is not True:
            if dialog.reviewed_pack is approval:
                dialog.reviewed_pack = None
                dialog.project.setCurrentIndex(dialog.project.findData(self.settings.active_project_id))
            dialog.message.setText("资料包已变更或无法复核。请重新选择项目并预览。")
            return
        candidate = self._settings_candidate(dialog)
        if candidate is None:
            return
        settings_with_display = replace(settings, **{name: getattr(candidate, name) for name in LIVE_DISPLAY_SETTINGS})
        if (self.settings.active_project_id != current_project or dialog.material_review is not None
                or dialog.reviewed_pack is not approval or candidate != settings_with_display):
            dialog.message.setText("设置已有变更，请重新保存。")
            return
        # Bind the reviewed runtime generation only after the asynchronous
        # byte-for-byte check and the last draft/permission comparison.
        self._commit_settings(dialog, replace(candidate, project_pack_epoch=approval[1].epoch))

    def _open_data_management(self) -> None:
        if self.material_paths is None or self._local_data_stop_requested.is_set() or self._exit_pending:
            return
        from .data_management_dialog import (
            DataManagementDialog,
            portable_preferences_draft,
            stage_portable_preferences,
        )

        dialog = self._data_dialog
        if dialog is not None and not dialog.isVisible():
            if (data_status := dialog.stop_status()) == "closed":
                # Reload the project selection when reopening a finished dialog.
                dialog.deleteLater()
                dialog = self._data_dialog = None
            elif self._data_dialog_refused:
                return  # A denied popup can still own its first file operation.
            elif data_status == "pending":
                # Keep the original completion visible to shutdown, but never
                # reopen its cancelled read with permanently disabled controls.
                if self._dialog is not None:
                    self._dialog.message.setText("正在结束上次文件读取，请稍后再打开。")
                return
        new = dialog is None
        if new:
            owner_ref = ref(self._dialog) if self._dialog is not None else None

            def current_preferences():
                owner = owner_ref()
                return (portable_preferences_draft(owner, self.settings)
                        if owner is not None and owner is self._dialog else self.settings)

            def apply_preferences(before, changes):
                owner = owner_ref()
                if (owner is None or owner is not self._dialog or self._phase != "stopped"
                        or self._settings_write_wait is not None
                        or current_preferences() != before):
                    return False
                stage_portable_preferences(owner, changes)
                owner.drafts.refresh()
                owner.message.setText("已填入普通偏好。点击「保存」应用。")
                return True

            dialog = self._data_dialog = DataManagementDialog(
                self.material_paths, self, admit_popup=self.admit_sensitive_popup,
                current_preferences=current_preferences if owner_ref is not None else None,
                apply_preferences=apply_preferences if owner_ref is not None else None)
            self._data_dialog_refused = False
        if not self.admit_sensitive_popup(dialog):
            if new:
                self._data_dialog_refused = True
                dialog.request_stop()
            return
        if self._local_data_stop_requested.is_set():
            dialog.request_stop()
        elif dialog.isVisible():
            dialog.raise_()
        else:
            dialog.open()

    def request_local_data_stop(self) -> None:
        self._local_data_stop_requested.set()
        if job := getattr(self, "_audio_buffer_job", None):
            job.stop.set()
        if timer := getattr(self._dialog, "capture_source_timer", None):
            timer.stop()
            _retire_capture_preview(self._dialog)
        # Retire the write intent, while keeping the original read receipt even
        # if its dialog disappears or its queued Qt callback has not run.
        self._pending_project_save = None
        if self._data_dialog is not None:
            self._data_dialog.request_stop()
        if self._materials_dialog is not None:
            self._materials_dialog.request_stop()
        if self._capacity_dialog is not None:
            self._capacity_dialog.request_stop()

    def local_data_stop_status(self) -> str:
        statuses = []
        if self._data_dialog is not None:
            statuses.append(self._data_dialog.stop_status())
        if self._local_data_stop_requested.is_set():
            if job := getattr(self, "_audio_buffer_job", None):
                statuses.append("pending" if not job.finished.done() else
                                "unconfirmed" if job.cleanup_unknown else "closed")
            if self._materials_dialog is not None:
                statuses.append(self._materials_dialog.stop_status())
            if self._capacity_dialog is not None:
                statuses.append(self._capacity_dialog.stop_status())
            statuses.append(self._capture_preview_status())
            if self._capture_sources_request is not None:
                statuses.append("closed" if self._capture_sources_request[2].done() else "pending")
            if self._project_read is not None:
                statuses.append("closed" if self._project_read.done() else "pending")
            if self._gte_operation is not None:
                statuses.append("closed" if self._gte_operation.done() else "pending")
            if (timing := getattr(self, "_qwen_operation", None)) is not None:
                statuses.append("closed" if timing.done() else "pending")
            if self._qwen_install is not None:
                statuses.append("closed" if self._qwen_install.done() else "pending")
            if self._source_read is not None:
                if not self._source_read.done():
                    statuses.append("pending")
                else:
                    _, failure = self._source_read.result()
                    statuses.append("unconfirmed" if isinstance(failure, MaterialVersionCleanupError) else "closed")
        return next((status for status in ("pending", "unconfirmed", "closed") if status in statuses),
                    "not_requested")

    def _save_settings(self, *, discard_other: bool = False) -> None:
        dialog = self._dialog
        if (dialog is None or not dialog.save_button.isEnabled() or self._settings_write_wait is not None
                or self._local_data_stop_requested.is_set() or self._exit_pending):
            return
        if self._pending_project_save is not None and self._pending_project_save[0] is dialog:
            return
        if dialog.material_review is not None:
            self.reveal_sensitive_popup(dialog.material_review)
            return
        if dialog.course.route_draft_blocks_switch():
            return
        if not discard_other:
            idle = self._phase == "stopped"
            live_answer = not idle and dialog.answer_language_preference.isEnabled()
            if idle:
                rows = (dialog.cloud_index,)
                ignored = (*getattr(dialog, "imported_preferences", {}),
                           "asr_enabled", "cloud_asr_endpoint", "deepseek_external_enabled", "web_research_enabled",
                           "deepseek_answer_thinking_mode", "screenshot_follow_answer_options",
                           "screenshot_reasoning_effort", "screenshot_service_tier",
                           *_LEGACY_USAGE_PREFERENCES)
            else:
                rows = tuple(range(dialog.pages.count()))
                ignored = (*LIVE_DISPLAY_SETTINGS, *(LIVE_ANSWER_SETTINGS if live_answer else (
                    "interviewer_final_delay_ms", "audio_recovery_buffer_seconds")))

            def save_confirmed_scope():
                now_idle = self._phase == "stopped"
                now_live_answer = not now_idle and dialog.answer_language_preference.isEnabled()
                # Starting or ending a session changes which drafts this confirmation covers.
                if (now_idle, now_live_answer) != (idle, live_answer):
                    dialog.message.setText("本场状态已变化，草稿已保留。请重新点击保存。")
                    return
                self._save_settings(discard_other=True)

            if dialog.drafts.confirm_discard(save_confirmed_scope,
                                           rows=rows, ignore=ignored, saving=True):
                return
        if self._phase == "stopped":
            if not self.project_options and dialog.drafts.dirty_rows() and not dialog.drafts.dirty_rows(
                    ignore=(*LIVE_DISPLAY_SETTINGS, "interviewer_final_delay_ms", "audio_recovery_buffer_seconds")):
                settings = self._reading_settings_candidate(dialog, self.settings)
                if settings is not None:
                    self._commit_settings(dialog, settings)
                return
            settings = self._settings_candidate(dialog)
            if settings is None:
                return
            reviewed = dialog.reviewed_pack
            new_generation = (reviewed is not None and reviewed[1].project_id == settings.active_project_id
                              and reviewed[1].epoch != settings.project_pack_epoch)
            if settings.active_project_id != self.settings.active_project_id or new_generation:
                if self._project_read is not None and not self._project_read.done():
                    dialog.message.setText("正在核对资料包，请稍后再保存。")
                    return
                project_id = settings.active_project_id
                review_key = project_id, settings.cloud_asr_project_vocabulary.get(project_id)
                if dialog.reviewed_pack is None or dialog.reviewed_pack[0] != review_key:
                    self._confirm_project_switch(dialog, settings, review_key)
                else:
                    self._recheck_project_switch(dialog, settings)
                return
            self._commit_settings(dialog, settings)
            return
        candidate = self._reading_settings_candidate(dialog, self.settings)
        if candidate is None:
            return
        if dialog.answer_language_preference.isEnabled() and dialog.drafts.dirty_rows((2,), ignore=("strict_unverified_personal_facts",)):
            if any(getattr(dialog.settings_baseline, name) != getattr(self.settings, name)
                   for name in LIVE_ANSWER_SETTINGS):
                dialog.message.setText("当前答题偏好已更新，请重新打开设置后再修改。")
                return
            candidate = self._answer_settings_candidate(dialog, candidate, include_other_projects=False)
        if candidate is not None:
            self._commit_settings(dialog, candidate)

    def _commit_settings(self, dialog, settings) -> None:
        if self._settings_write_wait is not None:
            return
        if settings != self.settings or dialog.settings_repair_hash:
            self._settings_save_dialog = dialog
            if dialog.settings_repair_hash:
                self.settings_repair_requested.emit(settings, dialog.settings_repair_hash)
            else:
                self.settings_changed.emit(settings)
            if self._settings_write_wait is not None or self._dialog is not dialog:
                return
            self._settings_save_dialog = None
            if self.settings != settings or self.settings_repair_hash:
                self._show_settings_save_error(dialog)
                return
            self._confirm_settings_saved(dialog)
            return
        dialog.accept()

    def _confirm_settings_saved(self, dialog) -> None:
        dialog.accept()
        show_with_short_feedback(self._settings_saved_notice)
        self._show_phase_text(self._phase_text)
        self._settings_saved_timer.start(2200)

    def _hide_settings_saved_notice(self) -> None:
        self._settings_saved_notice.hide()
        self._show_phase_text(self._phase_text)

    def _show_settings_save_error(self, dialog) -> None:
        dirty = dialog.drafts.dirty_rows()
        if len(dirty) == 1:
            dialog.navigation.setCurrentRow(dirty[0])
        message = _SETTINGS_COMMIT_MESSAGES.get(self.error_label.property("errorCode"))
        dialog.message.setText(message or "设置未保存，请重试或查看主窗口的错误代码。")

    def _schedule_capture_retry(self, _status: str) -> None:
        # Native readback precedes the queued withdrawal. Recheck only if
        # this window was actually blocked, never reopen a normal tray hide.
        if self._capture.enabled and self._capture.needs_retry and not self._capture_retry.isActive():
            self._capture_retry.start(1500)

    def _retry_blocked_window(self) -> None:
        if self._exit_pending or self._allow_close or not self._capture.visibility_blocked(self):
            return
        self._capture.check_current(True)
        if not self._capture.visibility_blocked(self):
            self._show_window()
        elif not self.tray.isVisible() and self._phase == "stopped":
            self._exit()  # No way to operate an invisible application without a tray.

    def _show_window(self) -> None:
        if self.isFullScreen():
            self.showFullScreen()
        elif self.isMaximized():
            self.showMaximized()
        else:
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _toggle_fullscreen(self) -> None:
        if self._exit_pending or not self.isVisible():
            return
        if self._f11_work_area_maximized:
            restore_maximized = self._fullscreen_restore_maximized
            # Reapply the complete flag set. Qt's incremental setWindowFlag
            # can leave the native maximized state latched after recreating
            # the Windows frame.
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.FramelessWindowHint)
            if restore_maximized:
                self.setWindowState(Qt.WindowState.WindowNoState)
                self.showMaximized()
            else:
                self.setWindowState(Qt.WindowState.WindowNoState)
                if self._fullscreen_restore_geometry.isValid():
                    self.setGeometry(self._fullscreen_restore_geometry)
                self.show()
            self._f11_work_area_maximized = False
        else:
            self._fullscreen_restore_maximized = self.isMaximized()
            if not self._fullscreen_restore_maximized:
                saved = self.normalGeometry()
                self._fullscreen_restore_geometry = saved if saved.isValid() else self.geometry()
            self._f11_work_area_maximized = True
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
            self.showMaximized()
        self.raise_()
        self.activateWindow()
        self._layout_session_window(self.size())

    def _tray_activated(self, reason) -> None:
        if reason in {QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick}:
            self._show_window()
        elif (reason == QSystemTrayIcon.ActivationReason.MiddleClick
              and self._capture.visibility_blocked(self) and self._phase == "stopped"):
            # Only the blocked, idle shell lacks access to the confirmation dialog.
            self._exit()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._allow_close:
            event.accept()
            return
        event.ignore()
        if self.settings.close_window_exits == "confirm":
            self._confirm_exit()
        elif self.settings.close_window_exits is True:
            if not self._exit_pending:
                self._exit()
        elif QSystemTrayIcon.isSystemTrayAvailable() and self.tray.isVisible():
            # A modeless diagnostic is a top-level window, independent of its hidden owner.
            preview = parked_transient(self, QDialog, "diagnosticPreview")
            if preview is not None and preview.isVisible():
                preview.reject()
            self._retire_diagnostic_windows()
            self.hide()
        else:
            # Keep a taskbar entry for restoring the window if the tray cannot.
            # Diagnostic children are still top-level modeless windows when
            # the main window is minimized. Retire them first so the no-tray
            # path cannot leave an orphaned report or preview visible above
            # the minimized owner.
            self._retire_diagnostic_windows()
            self.showMinimized()

    def finish_close(self) -> None:
        """Called by Root after its worker resources have actually closed."""
        storage = self._geometry_storage()
        if storage and not self._initial_geometry_pending and self._normal_window_bounds().isValid():
            storage.setValue("mainWindow", self._normal_window_bounds())
        self._allow_close = True
        self.tray.hide()
        self.close()

