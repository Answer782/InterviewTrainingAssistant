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
from time import perf_counter
from uuid import uuid4

from PySide6.QtCore import (
    QBuffer,
    QEvent,
    QIODevice,
    QRect,
    QRegularExpression,
    QSettings,
    QSignalBlocker,
    QSize,
    Qt,
    QThreadPool,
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

from .. import APP_DISPLAY_NAME, DISPLAY_VERSION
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
from .answer_service_options import AnswerServiceOption
from .capture_protection import (
    add_capture_protection_controls,
    choose_sensitive_path,
    install_capture_protection,
)
from .diagnostic_report_dialog import DiagnosticReportDialog
from .dialog_geometry import (
    ActionRows,
    ReadableColumn,
    WorkAreaDialog,
    fit_window_to_work_area,
    keep_window_in_work_area,
    scroll_dialog_body,
    show_with_short_feedback,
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


class _ProjectHotwords(QWidget):
    """Edit individual words while preserving terms already stored by older builds."""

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
        self.words.model().rowsInserted.connect(self._fit_word_list)
        self.words.model().rowsRemoved.connect(self._fit_word_list)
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

    def value(self) -> tuple[str, ...] | None:
        if self.disabled.isChecked():
            return ()
        return tuple(self.words.item(index).text() for index in range(self.words.count())) or None


class _CurrentQuestion(QPlainTextEdit):
    """Size the preview by wrapped lines without shortening the selected question."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByKeyboard |
                                     Qt.TextInteractionFlag.TextSelectableByMouse)
        self.preview_rows, self.expanded_rows = 3, 7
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
        self._devices = {"microphone": (), "loopback": ()}
        self._audio_inventory = None
        self.preflight_checks = PreflightChecks(self)
        self._phase, self._session_id = "stopped", ""
        self._start_preparation = "idle"
        self._start_preparation_detail = ""
        self._audio_probe_locked = False
        self._exit_pending = False
        self._end_confirming = False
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
        self._data_dialog = None
        self._data_dialog_refused = False
        self._materials_dialog = None
        self._local_data_stop_requested = Event()
        self._gte_operation: Future | None = None
        self.gte_preparation = None
        self._initial_geometry_pending = True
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
        header = QHBoxLayout()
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
        self.candidate_checkbox = QCheckBox("显示本人转写")
        self.candidate_checkbox.setChecked(settings.show_candidate_transcript)
        self.candidate_checkbox.toggled.connect(self._candidate_changed)
        audio_controls.addWidget(self.candidate_checkbox)
        self.pause_interviewer = QPushButton("暂停面试官收音")
        self.pause_interviewer.clicked.connect(
            lambda: self._command("set_interviewer_paused", paused=not self._interviewer_paused))
        audio_controls.addWidget(self.pause_interviewer)
        self.candidate_mute = QPushButton("关闭本人麦克风")
        self.candidate_mute.clicked.connect(
            lambda: self._command("set_candidate_muted", muted=not self._candidate_muted))
        audio_controls.addWidget(self.candidate_mute)
        self.leave_answer_mode = QPushButton("退出只看答案")
        self.leave_answer_mode.clicked.connect(self._leave_answer_mode)
        self.deepseek_balance = QPushButton("余额")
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
        outer.insertLayout(0, header)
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
        self.cloud_account = QPushButton("用量与余额")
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
        self._temporary_loopback_name = ""
        self._candidate_suspension_reason = ""
        audio_feedback = QHBoxLayout()
        audio_feedback.addWidget(self.audio_activity, 1)
        self.candidate_audio_status = QLabel()
        self.candidate_audio_status.setWordWrap(True)
        self.candidate_audio_status.setToolTip(
            "隐藏本人转写只影响桌面显示。会中关闭本人麦克风会暂停本人识别，并将本人发言移出答题上下文。")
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
        self.answer_latency = QLabel()
        self.answer_latency.setWordWrap(True)
        self.answer_latency.hide()
        self._show_latency = False
        self._transcript_export_path = ""
        self._transcript_export_pending = False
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
        self.copy_last_question = QPushButton("将最后转写填入手动问题")
        self.copy_last_question.setAccessibleName(self.copy_last_question.text())
        self.copy_last_question.setToolTip(self.copy_last_question.text())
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
        # At the next resize, history actions can move onto their own row.
        # The old inline width must not constrain that resize.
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
        self._history_row = ActionRows(align_right=True)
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
        self.history_combo.setMinimumContentsLength(8)
        self.history_combo.setMaximumWidth(270)
        self.history_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        question_row.addWidget(self.history_label)
        question_row.addWidget(self.history_combo)
        question_row.addWidget(self.answer_outline)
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
                   ("结束并清空", self._confirm_end), ("完全退出", self._confirm_exit))
        self._action_columns = len(actions)
        for column, (label, action) in enumerate(actions):
            button = QPushButton(label)
            button.setAccessibleName(label)
            if column == 0:
                button.setProperty("primary", True)
            elif label == "结束并清空":
                button.setObjectName("endSession")
                button.setToolTip("结束并清空本场，保留助手窗口")
            elif label == "完全退出":
                button.setToolTip("关闭全部窗口并退出助手")
            button.clicked.connect(action)
            self._action_layout.addWidget(button, 0, column)
            self.buttons[label] = button
        self._footer_actions = tuple(self.buttons[label] for label, _ in actions)
        outer.addWidget(footer)
        self.cancel_shortcut = QShortcut(Qt.Key.Key_Escape, self)
        self.cancel_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.cancel_shortcut.setAutoRepeat(False)
        self.cancel_shortcut.activated.connect(self.buttons["取消回答（Esc）"].click)
        self._window_shortcuts = WindowShortcuts(
            self, transfer=self.copy_last_question.click, submit=self._submit_question,
            latest=self._return_to_latest_answer)
        self._apply_window_shortcuts()
        self.tray = QSystemTrayIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon), self)
        menu = QMenu(self)
        menu.addAction("显示窗口", self._show_window)
        menu.addAction("完全退出", self._confirm_exit)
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
            initial_screen = screen or self.screen()
            self._fit_initial_geometry(initial_screen.availableGeometry())
            self._geometry_screen = initial_screen
            initial_screen.availableGeometryChanged.connect(self._fit_changed_screen)
            self.windowHandle().screenChanged.connect(self._follow_geometry_screen)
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
        if screen is self._geometry_screen:
            return
        self._geometry_screen.availableGeometryChanged.disconnect(self._fit_changed_screen)
        self._geometry_screen = screen
        screen.availableGeometryChanged.connect(self._fit_changed_screen)
        self._fit_changed_screen(screen.availableGeometry())

    def _fit_changed_screen(self, available) -> None:
        if self.isMaximized() or self.isFullScreen():
            self._work_area = available
            self._layout_session_window(self.size())
            return
        self._requested_window_bounds = self._normal_window_bounds()
        self._fit_initial_geometry(available)

    def _normal_window_bounds(self) -> QRect:
        margins = self.windowHandle().frameMargins()
        return self.normalGeometry().translated(-margins.left(), -margins.top())

    def _fit_initial_geometry(self, available) -> None:
        self._work_area = available
        limit = work_area_client_limit(self, available)
        stored = getattr(self, "_requested_window_bounds", QRect())
        preferred = ((min(max(480, stored.width()), limit.width()), min(max(300, stored.height()), limit.height()))
                     if stored.isValid() else (min(1080, limit.width()), min(760, limit.height())))
        self._layout_session_window(QSize(*preferred))
        # Moved rows can lower the minimum width, e.g. when switching to a
        # portrait monitor. Apply it before Qt clamps the requested resize.
        self._question_row.activate()
        self._window_layout.activate()
        fit_window_to_work_area(self, available, preferred, constrain_size=False)
        if stored.isValid():
            frame = self.frameGeometry()
            x = max(available.left(), min(stored.x(), available.right() - frame.width() + 1))
            y = max(available.top(), min(stored.y(), available.bottom() - frame.height() + 1))
            self.move(x, y)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        super().resizeEvent(event)
        if self._work_area is not None:
            if not (self.isMaximized() or self.isFullScreen()):
                fitted = event.size().boundedTo(work_area_client_limit(self, self._work_area))
                if fitted != event.size():
                    self.resize(fitted)
                    return
            self._layout_session_window(event.size())
            # On restore, Windows reports the new size before applying the saved position.
            QTimer.singleShot(0, self, lambda: keep_window_in_work_area(self, self._work_area))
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
            if pin_inputs:
                outer.insertWidget(outer.indexOf(self._question_panel), self._question_inputs)
                outer.insertWidget(outer.indexOf(self._reading_splitter), self._answer_navigation)
            else:
                body.insertWidget(body.indexOf(self.manual_question_source), self._question_inputs)
                anchor = self.image_voice_notice if compact else self._question_panel
                body.insertWidget(body.indexOf(anchor) + 1, self._answer_navigation)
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
        transfer.setText("填入转写" if abbreviated else transfer.accessibleName())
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
        widgets = (self._question_panel, self._reading_splitter)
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
            self._session_header.removeWidget(self.deepseek_balance)
            self._audio_controls.insert_after(self.candidate_mute, self.deepseek_balance)
        else:
            position = body.indexOf(self.image_voice_notice) + 1
            for index, widget in enumerate(widgets):
                outer.removeWidget(widget)
                body.insertWidget(position if index == 0 else body.count(), widget,
                                  1 if widget is self._reading_splitter else 0)
            self._audio_controls.removeWidget(self.deepseek_balance)
            self._session_header.insertWidget(self._session_header.indexOf(self.buttons["手机连接"]),
                                              self.deepseek_balance)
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

    def _refresh_compact_controls_caption(self) -> None:
        if not self._compact_window:
            return
        notice = not self.error_label.isHidden()
        self._compact_controls.setText("提示" if notice else "更多")
        self._compact_controls.setToolTip(self.error_label.text() if notice else "显示场内操作和状态")

    def _toggle_compact_controls(self, shown: bool) -> None:
        self._session_scroll.setVisible(shown)
        self._place_transcript_toggle()
        self._update_answer_navigation_visibility()
        self._update_transcript_visibility()
        if shown and not self.error_label.isHidden():
            self._session_scroll.ensureWidgetVisible(self.error_label, 0, 0)

    def _place_transcript_toggle(self) -> None:
        # A short, wide window hides the toolbar behind More but keeps its reading controls pinned.
        pinned = self._inputs_pinned and not self._compact_controls.isChecked()
        button = self.fold_transcript
        if pinned == (self._question_row.indexOf(button) >= 0):
            return
        if pinned:
            self._question_row.addWidget(button)
        else:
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
                caption = "手机" if not phone.property("state") else "手机就绪"
        if phone.text() != caption:
            phone.setText(caption)
        if notice.text() != saved:
            notice.setText(saved)
        if not notice.isHidden():
            space -= notice.sizeHint().width()
        return max(0, space - phone.sizeHint().width())

    def _update_end_caption(self) -> None:
        button = self.buttons["结束并清空"]
        label, short = ("复查清场", "复查") if button.property("cleanupRetry") else ("结束并清空", "结束")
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

    def _update_start_button(self) -> None:
        idle = self._phase == "stopped" and not self._exit_pending and not self._audio_probe_locked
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

    def _confirm_end(self) -> None:
        if not self.buttons["结束并清空"].isEnabled():
            return
        session_id = self._session_id
        if (not session_id or self._phase in {"audio_probe", "recovering"}
                or self.buttons["结束并清空"].property("cleanupRetry")):
            self._end()  # Stop preparation/recovery or retry cleanup without a current scene.
            return
        self._end_confirming = True
        self._update_controls()
        try:
            selected = QMessageBox.question(
                self, "结束本场",
                ("结束并清空本场？确认转写将保存为本机 TXT。"
                 if self.settings.save_session_transcript
                 else "结束并清空题答、转写和待发截图？转写无法恢复。"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            # The dialog dispatches recovery events. The original confirmation
            # can stop that recovery until a successor publishes its own ready ID.
            if (selected == QMessageBox.StandardButton.Yes and self._session_id == session_id
                    and self._phase not in {"stopped", "stopping", "exiting"}):
                self._end()
        finally:
            self._end_confirming = False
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
        if (table := self.findChild(WorkAreaDialog, "answerTable")) is not None:
            table.reject()
        self._outline_raw = None
        self.answer_outline.menu().clear()
        self.answer_outline.hide()
        self._session_id = ""
        self._sections.clear()
        self._reset_transcripts()
        self._interviewer_paused = False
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

    def _recovery_answer(self) -> dict:
        if self._last_complete is None:
            return {"question": "", "raw_text": "", "complete": False}
        return {**self._last_complete, "question": "上一完整答案（只读参考）"}

    def _keep_recovery_answers(self, proof) -> None:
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
        existing = self.findChild(QMessageBox, "confirmFullExit")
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
        prompt.finished.connect(lambda result: self._exit() if result == QMessageBox.StandardButton.Yes else None)
        if self.admit_sensitive_popup(prompt):
            prompt.open()
        else:
            prompt.deleteLater()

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
                    previous = self.findChild(QMessageBox, "manualQuestionOverwrite")
                    if previous is not None and previous.isVisible():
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

                    def finished(result, *, scene=scene, draft=draft, text=text):
                        if (result == QMessageBox.StandardButton.Yes and self._session_id == scene
                                and self.question_edit.text() == draft and not self._exit_pending):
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
        if phase in {"preparing", "stopping", "stopped", "exiting", "recovering"}:
            self._show_phone_caption("手机连接")
        if phase in {"preparing", "stopping", "stopped", "exiting", "failed", "recovering"}:
            self._audio_lanes.clear()
            self._candidate_capture_open = False
            self._temporary_loopback_name = ""
            self.audio_device_offer.hide()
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
            self._set_latency_visible(False)
        if phase == "exiting" and not self._exit_pending:
            self._exit_pending = True
            self._clear_session_views()
        if phase == "stopping" and previous_phase != "stopping":
            self._clear_session_views()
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
        if phase == "stopped" and self._dialog is not None:
            self._mount_cloud_page(self._dialog.navigation.currentRow())

    def _update_controls(self) -> None:
        idle = self._phase == "stopped" and not self._exit_pending
        exiting = self._exit_pending
        active = bool(self._session_id) and self._phase not in {
            "stopped", "stopping", "exiting", "recovering", "failed", "audio_probe"}
        self.buttons["完全退出"].setEnabled(not exiting)
        self._update_start_button()
        self.buttons["结束并清空"].setEnabled(
            not exiting and not idle and not self._end_confirming and self._phase not in {"stopping", "exiting"})
        self.buttons["设置"].setEnabled(
            not exiting and (self._dialog is not None or self._settings_write_wait is None))
        for name in ("手机连接", "诊断"):
            self.buttons[name].setEnabled(not exiting)
        settings_writable = not exiting and not self._audio_probe_locked and self._settings_write_wait is None
        self.capture_button.setEnabled(settings_writable)
        self.candidate_checkbox.setEnabled(settings_writable)
        self.pause_interviewer.setEnabled(active)
        self.session_details.setEnabled(active)
        if not active:
            self.session_details.setChecked(False)
        self.candidate_mute.setEnabled(active and self._candidate_mute_pending is None
                                       and self.settings.effective_candidate_context_mode != "off")
        if self._candidate_mute_pending is None:
            self.candidate_mute.setText("开启本人麦克风" if self._candidate_muted else "关闭本人麦克风")
        else:
            self.candidate_mute.setText("正在关闭本人麦克风…" if self._candidate_mute_pending
                                        else "正在开启本人麦克风…")
        self.leave_answer_mode.setEnabled(settings_writable)
        self.pause_interviewer.setText("恢复面试官收音" if self._interviewer_paused else "暂停面试官收音")
        can_cancel = active and self._phase in {"preparing_answer", "answering"}
        self.buttons["取消回答（Esc）"].setEnabled(can_cancel)
        self.cancel_shortcut.setEnabled(can_cancel)
        self.buttons["截屏"].setEnabled(active and self._pending_screenshot_capture is None)
        self.buttons["待发截图"].setEnabled(active)
        show_balance = active and self.settings.deepseek_external_enabled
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
            self._dialog.search.setEnabled(not self._audio_probe_locked)
            self._dialog.guide_button.setEnabled(not self._audio_probe_locked)
            self._dialog.guide.setEnabled(not self._audio_probe_locked)
            for widget in self._dialog.core_controls:
                widget.setEnabled(idle and editing)
            if hasattr(self._dialog, "qwen_delete"):
                model_editable = idle and editing and self._qwen_install is None
                self._dialog.qwen_delete.setEnabled(model_editable and self._dialog.qwen_present)
                self._dialog.qwen_install.setEnabled(model_editable and self._dialog.qwen_has_model_root
                                                     and not self._dialog.qwen_present)
            answer_live = (active and not self._dialog.settings_repair_hash
                           and self._dialog.project.currentData() == self.settings.active_project_id)
            for widget in self._dialog.answer_controls:
                widget.setEnabled((idle or answer_live) and editing)
            self._dialog.save_button.setEnabled(editing and (idle or not self._dialog.settings_repair_hash))
            self._dialog.settings_undo_button.setEnabled(editing)
            self._dialog.settings_buttons.button(QDialogButtonBox.StandardButton.Cancel).setEnabled(
                not self._dialog.write_active)
            self._dialog.reading_latency.setVisible(active)
            self._dialog.reading_latency_note.setVisible(active)
            self._dialog.reading_latency.setChecked(self._show_latency)

    def apply_event(self, event: dict) -> None:
        kind = event.get("kind")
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
            button = self.buttons["结束并清空"]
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
        if kind == "diagnostic_preview":
            if not self._exit_pending:
                self._show_diagnostic_preview(event)
            return
        if kind == "diagnostic_scope_changed":
            preview = self.findChild(QDialog, "diagnosticPreview")
            if preview is not None:
                preview.setProperty("previewId", None)
                preview.scope.setText("本场详细记录已结束。重新打开诊断可查看默认范围。")
                preview.detail.setEnabled(False)
                preview.export.setEnabled(False)
            return
        if kind == "diagnostic":
            if not self._exit_pending:
                preview = self.findChild(QDialog, "diagnosticPreview")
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
            self._dialog.message.setText("已撤销最近一次普通设置。重新打开可查看。" if event["accepted"]
                                         else messages.get(event.get("reason"), "没有可撤销的普通设置。"))
            if event["accepted"]:
                self._dialog.undo_applied = True
                self._update_controls()
            return
        if ((self._exit_pending or self._phase in {"stopping", "exiting"}) and kind != "error"
                and not (kind == "phase" and event.get("phase") in {"stopped", "failed", "exiting"})):
            return  # END retires the displayed body immediately; late text cannot restore it.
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
            self._material_strategy_downgraded = event.get("material_strategy_downgraded") is True
            if str(event.get("session_id") or "") != self._session_id:
                self._show_phone_caption("手机连接")
                self._audio_lanes.clear()
                self._audio_gap_notices.clear()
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
            self._interviewer_paused = event.get("interviewer_paused") is True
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
            cleanup = self.buttons["结束并清空"]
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
                      "listening": "手机连接 · 已就绪"}
            caption = labels.get(status, "手机连接") if isinstance(status, str) else "手机连接"
            ready = status == "listening" and all(event.get(key) is True for key in ("viewer_ready", "controller_ready"))
            self._show_phone_caption(caption, ready=ready)
        elif kind == "question":
            if event.get("session_id", self._session_id) != self._session_id:
                return
            previous = self._live
            question_id, revision = event.get("question_id"), event.get("revision", 0)
            same_question = question_id and question_id == previous.get("question_id")
            revision_update = (same_question and isinstance(revision, int)
                               and revision > (previous.get("revision") or 0)
                               and event.get("stage") in {"voice_exact_transcript_source",
                                                          "voice_onset_at_or_before_body",
                                                          "voice_before_first_body"})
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
            self._replace_on_delta = True
            self._set_phase("preparing_answer")
        elif kind == "previous_question_corrected":
            if not self._session_id or event.get("session_id") != self._session_id:
                return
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
        elif (kind == "audio_gap" and event.get("status") != "suspended"
              and event.get("session_id") == self._session_id):
            speaker = str(event.get("speaker", "")).lower()
            if speaker not in {"interviewer", "candidate"}:
                return
            if event.get("status") == "reconnecting":
                if ((speaker == "candidate" and self._candidate_muted)
                        or (speaker == "interviewer" and self._interviewer_paused)):
                    return
                self._transcript_preview.pop(speaker, None)
                self._show_transcripts()
                self._audio_gap_notices[speaker] = event.get("code") or "ASR-CONNECTION-LOST"
                if speaker == "interviewer":
                    self.audio_device_offer.hide()
            else:
                self._audio_gap_notices.pop(speaker, None)
                if speaker == "interviewer":
                    self._show_temporary_loopback(event)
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
                self._audio_gap_notices.pop("candidate", None)
                self._refresh_audio_gap_notice()
            self._refresh_audio_activity()
            self._show_transcripts()
            self._update_controls()
        elif kind == "audio_state":
            self._interviewer_paused = bool(event.get("interviewer_paused"))
            if self._phase == "listening":
                self._show_phase_text("面试官收音已暂停" if self._interviewer_paused else "正在监听")
            if self._interviewer_paused:
                self.audio_device_offer.hide()
                self._transcript_preview.pop("interviewer", None)
                self._audio_lanes.pop("INTERVIEWER", None)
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
            self.allow_research.setVisible(event["research_confirmation"] == "required")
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
            desktop_capture = (event.get("request_id") == self._pending_screenshot_capture
                               and self._pending_screenshot_capture is not None
                               and event.get("session_id") == self._session_id)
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
                elif event["command"] == "screenshot_capture":
                    message = ("截图已加入待发批次，可以查看原图。" if event.get("accepted")
                               else _SCREENSHOT_FAILURE_MESSAGES.get(event.get("error"), message))
                dialog = self._screenshot_dialog
                if event["command"] == "screenshot_submit_batch":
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
                self._show_answer()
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
                              raw_text=text, complete=complete)
            self._live.update({key: snapshot.get(key) for key in (
                "answer_id", "project_id", "pack_epoch", "fixed_card_status", "fixed_card_id",
                "local_references", "manual", "answer_basis")})
            if complete and text:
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
                if self._displayed_answer() is self._live:
                    self._show_answer()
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
            if code == "ANSWER-PREPARE" and self._phase == "preparing_answer":
                if self._live.get("previous_body"):
                    self._live["update_failed"] = True
                    self._show_answer()
                self._set_phase("listening")
            families = ((('ANSWER-DISABLED',), "当前设置已关闭 DeepSeek 回答，语音识别仍可使用。"),
                        (('PHONE-DISABLED',), "当前设置已关闭手机连接。"),
                        (('CAPTURE-PROTECTION-',), "窗口隐身状态未确认。请检查窗口隐身开关后重试。"),
                        (('ASR-AUTHORIZATION', 'ASR-CREDENTIAL', 'ASR-PARAMETER'), "语音识别授权不可用，请检查密钥、余额或服务配置。"),
                        (('ASR-AUDIO-SOURCE',), "音频设备连接已中断。请重新连接原设备，或选择其他设备后开始新场。"),
                        (('ASR-AUDIO-ORIGINAL-UNAVAILABLE',), "原音频设备尚不可用。请重新连接，或在设置中选择设备后再开场。"),
                        (('ASR-INTERVIEWER-NOT-READY',), "本次面试官收音切换未执行，音频连接就绪后可重试。"),
                        (('ASR-CANDIDATE-NOT-READY',), "本人麦克风切换未执行，语音连接就绪后可重试。"),
                        (('SETTINGS-ANSWER-PREFERENCES-UNAPPLIED',), "偏好已保存，本场未能应用，将在下次开场生效。"),
                        (('SETTINGS-PHONE-READER-UNAPPLIED',), "手机 A 的偏好已保存，本场未能更新。"),
                        (('MANUAL-QUESTION-REQUIRED',), "请先输入问题，再提交提示。"),
                        (('MANUAL-ANSWER-DISABLED',), "本次未提交。当前场次已关闭 DeepSeek 答题，结束后可在设置中开启。"),
                        (('ASR-QUESTION-CAPACITY',), "题目或本场题答已达容量上限。识别原文仍可查看，这条内容未用于自动答题。"),
                        (('ASR-TRANSCRIPT-CAPACITY',), "本场转写容量已满，这条识别未保留。"),
                        (('SPOKEN-SUMMARY-UNAVAILABLE',), "较早的口述摘要暂未更新，转写和答题仍可继续。"),
                        (('SPOKEN-SUMMARY-SOURCE-LIMIT',), "有一段原文超过摘要输入上限，仍可在原文中查看。"),
                        (('ASR-NETWORK-PROBE-STALE', 'ASR-NETWORK-UNSTABLE'), "未能确认云识别连接稳定，请检查网络后手动开场。"),
                        (('ASR-CONNECT', 'ASR-RECEIVE', 'ASR-SEND', 'ASR-START'), "语音识别连接失败，请检查网络或稍后重试。"),
                        (('SCREEN-QUESTION-CAPACITY',), "本场题答容量已满，截图题未发送。"),
                        (('DIAGNOSTIC-WRITE',), "诊断报告保存失败，请检查日志目录的写入权限或剩余空间后重试。"),
                        (('PROCESS-',), "后台清理未完成，请结束清空重试；仍失败请完全退出。"),
                         (('LOCAL-DATA-CLEANUP-UNCONFIRMED',), "本地备份或恢复的暂存清理未确认，请查看完全退出记录。"),
                        (('WORKER-NO-PROGRESS',), "本场后台连接中断，可导出诊断查看最后进展。"),
                        (('WORKER-COMMAND-TIMEOUT',), "本场后台操作超时，请等待清场和恢复。"),
                        (('PHONE-',), "手机连接尚未就绪，桌面可继续使用；请检查局域网连接。"),
                        (('START-PROJECT-UNAVAILABLE',), "当前项目资料不可用。请在设置中修复资料包，或明确选择其他项目。"),
                        (('START-FULL-PACK-CAPACITY',), "当前资料包太大，无法使用全包选材。请打开「设置 → 项目与选材」，"
                         "改用「普通选材」或「宽泛选材」并保存，再开始本场。"),
                         (('START-CONSENT-REQUIRED',), "请在「设置 → 云服务与模型 → 使用授权」确认用途后再试。"),
                         (('START-CONFIG-CHANGED',), "等待确认时设置已变更，请核对设置后重新开始。"),
                         (('START-DEEPSEEK-KEY-MISSING',), "请在会前检查中保存 DeepSeek 密钥后再开始。"),
                         (('START-DEEPSEEK-KEY-READ',), "无法读取 DeepSeek 密钥，请在会前检查中重新保存。"),
                        (('START-PORTABLE-PROJECT-REQUIRED',), "请打开「设置」中的「管理本地资料包」，导入并启用资料包。"),
                        (('START-PORTABLE-SETUP',), "首次使用请在设置里选择项目并保存。"),
                        (('START-PORTABLE-DATA-WRITE',), "资料目录不可写，请检查目录权限。"),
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
            self.error_label.setProperty("errorCode", code)
            self.error_label.setText(message + "\n错误代码：" + code)
            self.error_label.setToolTip("右键复制错误代码或查看最近报告")
            self.error_label.show()
            self._refresh_compact_controls_caption()

    def _show_temporary_loopback(self, event) -> None:
        name = event.get("temporary_loopback_name")
        self._temporary_loopback_name = name if isinstance(name, str) else ""
        if self._temporary_loopback_name and not self._interviewer_paused:
            self.audio_device_offer.setText(f"面试官收音已临时切换到系统默认输出「{name}」，原设备设置已保留。")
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
        self.error_label.setText("。".join(messages) + "。中断期间的语音不会补传。")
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
        menu.deleteLater()
        if selected is copy:
            QApplication.clipboard().setText(code)
        elif selected is reports:
            self._command("diagnostic")

    def _visible_diagnostic(self, kind, name):
        # A closed or rejected dialog may still be waiting for deferred
        # deletion when another export arrives in the same event turn.
        for dialog in self.findChildren(kind, name):
            if dialog.isVisible():
                return dialog
            dialog.deleteLater()
        return None

    def _show_diagnostic_preview(self, event: dict) -> None:
        dialog = self._visible_diagnostic(QDialog, "diagnosticPreview")
        if dialog is None:
            dialog = WorkAreaDialog(self)
            dialog.preferred_size = (570, 420)
            dialog.setObjectName("diagnosticPreview")
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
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
            actions = ActionRows()
            dialog.detail = QPushButton(dialog)
            dialog.detail.setObjectName("diagnosticToggleDetail")
            dialog.detail.clicked.connect(
                lambda: self._command("diagnostic_detail", enabled=not dialog.property("detailed")))
            copy = QPushButton("复制脱敏报告", dialog)
            copy.setObjectName("diagnosticCopyReport")
            copy.clicked.connect(lambda: QApplication.clipboard().setText(dialog.report.toPlainText()))
            dialog.export = QPushButton("导出诊断", dialog)
            dialog.export.setObjectName("diagnosticExport")
            dialog.export.clicked.connect(
                lambda: self._command("diagnostic_export", preview_id=dialog.property("previewId")))
            for button in (dialog.detail, copy, dialog.export):
                actions.addWidget(button)
            layout.addLayout(actions)
            recent = ActionRows()
            dialog.recent = QPushButton("最近自动报告", dialog)
            dialog.recent.setObjectName("diagnosticRecentReports")
            dialog.recent.setMenu(QMenu(dialog.recent))
            dialog.directory = QPushButton("打开报告目录", dialog)
            dialog.directory.setObjectName("diagnosticReportDirectory")
            dialog.directory.clicked.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(dialog.property("reportDirectory"))))
            for button in (dialog.recent, dialog.directory):
                recent.addWidget(button)
            layout.addLayout(recent)
        if not self.admit_sensitive_popup(dialog):
            dialog.hide()
            dialog.deleteLater()
            return
        detailed = event["detailed"]
        minutes = event["detail_minutes"]
        remaining = event["detail_seconds_remaining"]
        status = (f"本场详细记录已开启，预览时约剩余 {remaining} 秒。"
                  if detailed else "当前使用默认诊断范围。")
        scope = ["导出将包含", *(f"• {category}" for category in event["categories"]), status]
        dialog.scope.setText("\n".join(scope))
        dialog.report.setPlainText("\n\n".join(filter(None, (event.get("overview"), event["reproduction"]))))
        recent = dialog.recent.menu()
        recent.clear()
        for path in event.get("recent_reports", ()):
            name = Path(path).stem.removeprefix("session-diagnostic-")
            date, clock, identifier = name.split("-", maxsplit=2)
            title = f"{date[:4]}-{date[4:6]}-{date[6:]} {clock[:2]}:{clock[2:4]}:{clock[4:]} · {identifier[:6]}"
            recent.addAction(title, lambda _checked=False, path=path: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))
        dialog.recent.setEnabled(bool(recent.actions()))
        directory = event.get("report_directory", "")
        dialog.setProperty("reportDirectory", directory)
        dialog.directory.setEnabled(bool(directory))
        dialog.setProperty("previewId", event["preview_id"])
        dialog.setProperty("detailed", detailed)
        dialog.detail.setText("停止本场详细记录" if detailed else f"开启详细记录（{minutes} 分钟）")
        dialog.detail.setEnabled(detailed or event["detail_available"])
        dialog.export.setEnabled(True)
        dialog.show()
        dialog.raise_()

    def _show_diagnostic_path(self, path: str, timeline: str = "") -> None:
        self._resolve_error("DIAGNOSTIC-WRITE")
        dialog = self._visible_diagnostic(DiagnosticReportDialog, "diagnosticReport")
        if dialog is None:
            dialog = DiagnosticReportDialog(self)
        if not self.admit_sensitive_popup(dialog):
            dialog.hide()
            dialog.deleteLater()
            return
        dialog.set_report(path, timeline)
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
        if not self.admit_sensitive_popup(dialog):
            dialog.deleteLater()
            return
        self._screenshot_dialog = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setWindowTitle("待发截图")
        layout = QVBoxLayout(dialog)
        dialog.status = QLabel()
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
        remove.clicked.connect(lambda: self._command(
            "screenshot_remove", image_id=dialog.items.currentItem().data(Qt.ItemDataRole.UserRole)))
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
            confirmation = dialog.findChild(QMessageBox)
            if confirmation is not None:
                confirmation.reject()
            image_preview = dialog.findChild(WorkAreaDialog, "captureImagePreview")
            if image_preview is not None:
                image_preview.reject()

        dialog.finished.connect(closed)
        self._refresh_screenshot_queue()
        dialog.show()

    def _confirm_clear_screenshots(self) -> None:
        dialog, session_id = self._screenshot_dialog, self._session_id
        image_ids = tuple(image["image_id"] for image in self._pending_screenshots)
        if dialog is None or not session_id or not image_ids:
            return
        existing = dialog.findChild(QMessageBox)
        if existing is not None:
            existing.raise_()
            return
        confirm = QMessageBox(
            QMessageBox.Icon.Question, "清空待发截图", f"清空这 {len(image_ids)} 张截图？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, dialog,
        )
        confirm.button(QMessageBox.StandardButton.Yes).setText("清空")
        confirm.button(QMessageBox.StandardButton.Cancel).setText("取消")
        if not self.admit_sensitive_popup(confirm):
            confirm.deleteLater()
            return
        confirm.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        confirm.setModal(False)

        def finished(selected: int) -> None:
            if (selected == QMessageBox.StandardButton.Yes and self._session_id == session_id
                    and self._screenshot_dialog is dialog):
                self._command("screenshot_clear", confirmed_image_ids=image_ids)

        confirm.finished.connect(finished)
        confirm.show()

    def _refresh_screenshot_queue(self) -> None:
        sources = {"primary": "全屏", "display": "指定显示器", "window": "指定窗口"}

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
        dialog.status.setText(f"{len(self._pending_screenshots)} 张待发 · 核对后点「发送这批」")

    def _displayed_answer(self) -> dict:
        if self.settings.reading_layout == "answer":
            return self._live
        return self.history_combo.currentData() or self._live

    def _show_answer(self, *, reset_scroll: bool = False) -> None:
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
            self.answer_outline.hide()
        self._show_reference_status(data)
        self._update_answer_navigation_visibility()
        if reset_scroll:
            self.answer_view.verticalScrollBar().setValue(0)

    def _update_answer_navigation_visibility(self, width: int | None = None) -> None:
        # Allow the history controls to wrap before they squeeze the question
        # down to zero, including when a scroll-back action appears mid-answer.
        controls = self.history_label, self.history_combo, self.answer_outline
        if width is None:
            margins = self._window_layout.contentsMargins()
            width = self.width() - margins.left() - margins.right()
        # Qt's minimumContentsLength uses Latin glyphs. Reserve room for a short Chinese title.
        combo = self.history_combo
        combo.setMinimumWidth(min(270, combo.fontMetrics().horizontalAdvance("问" * 8) + 38,
                                  max(80, width - self.history_label.sizeHint().width() - 26)))
        required = 9 * self.question_label.fontMetrics().horizontalAdvance("问")
        if self._question_row.indexOf(self.fold_transcript) >= 0 and not self.fold_transcript.isHidden():
            required += self.fold_transcript.minimumSizeHint().width() + self._question_row.spacing()
        for widget in (*controls, self.expand_question, self.return_to_latest_transcript):
            if widget is self.expand_question or not widget.isHidden():
                required += widget.minimumSizeHint().width() + self._question_row.spacing()
        separate = (self._compact_window and not self._inputs_pinned) or width < required + 18
        target = self._history_row if separate else self._question_row
        if target.indexOf(self.history_combo) < 0:
            for widget in controls:
                visible = not widget.isHidden()
                target.addWidget(widget)
                widget.setVisible(visible)
        self._answer_navigation.setVisible(separate and any(not w.isHidden() for w in controls))

    def _return_to_latest_answer(self) -> None:
        self.history_combo.setCurrentIndex(0)
        self.answer_view.verticalScrollBar().setValue(0)

    def _refresh_answer_outline(self, raw_text: str) -> None:
        menu = self.answer_outline.menu()
        if self._outline_raw == raw_text:
            self.answer_outline.setVisible(bool(menu.actions()))
            return
        self._outline_raw = raw_text
        document = self.answer_view.document()
        headings = []
        block = document.begin()
        while block.isValid() and len(headings) < 24:
            if block.blockFormat().headingLevel() and block.text().strip():
                headings.append((block.text(), block.position()))
            block = block.next()
        menu.clear()
        if len(headings) >= 2 and document.blockCount() >= 8:
            for title, position in headings:
                menu.addAction(title[:96], lambda _checked=False, position=position: self._jump_to_answer_heading(position))
        if "|" in raw_text:
            tables = [part for part in render_answer_blocks(raw_text) if part.startswith("<table")]
            for index, table in enumerate(tables[:12], 1):
                menu.addAction(f"单独查看表格 {index}",
                               lambda _checked=False, html=table: self._show_answer_table(html))
        self.answer_outline.setText("答案目录" if len(headings) >= 2 else "查看表格")
        self.answer_outline.setVisible(bool(menu.actions()))

    def _jump_to_answer_heading(self, position: int) -> None:
        view = self.answer_view
        cursor = QTextCursor(view.document())
        cursor.setPosition(position)
        view.setTextCursor(cursor)
        bar = view.verticalScrollBar()
        bar.setValue(bar.value() + view.cursorRect(cursor).top() - round(view.document().documentMargin()))

    def _show_answer_table(self, html: str) -> None:
        previous = self.findChild(WorkAreaDialog, "answerTable")
        if previous is not None and previous.isVisible():
            previous.raise_()
            return
        dialog = WorkAreaDialog(self)
        dialog.setObjectName("answerTable")
        dialog.preferred_size = (720, 420)
        dialog.setWindowTitle("答案表格")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        table_view = AnswerDocumentView(dialog)
        table_view.set_appearance(self.settings.reading_font_size, self.settings.reading_line_height,
                                  self.settings.reading_theme, *self._desktop_fonts)
        table_view.setHtml(html)
        layout.addWidget(table_view)
        close = QPushButton("关闭", dialog)
        close.clicked.connect(dialog.accept)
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
            self.history_combo.addItem(data["question"].replace("\n", " ")[:40] or "完整答案", data)
            self.history_combo.setItemData(self.history_combo.count() - 1, data["question"], Qt.ItemDataRole.ToolTipRole)
            if data["answer_id"] == selected_id:
                self.history_combo.setCurrentIndex(self.history_combo.count() - 1)
        self.history_combo.blockSignals(False)
        self.history_combo.setEnabled(self.history_combo.count() > 1)

    def _retire_history_answer(self, answer_id: str | None, *, history_event: dict | None = None) -> bool:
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
            self.topic_layout.removeWidget(button)
            self.topic_strip.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.topic_group.deleteLater()
        self.topic_group = QButtonGroup(self)
        choices = [(topic.get("id"), topic.get("label")) if isinstance(topic, dict) else topic for topic in topics]
        if not choices:
            return
        for topic_id, label in (*choices, ("", "清除主题")):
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

    def _receive_transcript(self, event: dict) -> None:
        fragment = _TranscriptFragment(str(event.get("speaker") or "interviewer").lower(),
                                       str(event.get("raw_text") or ""), event.get("source_key"),
                                       event.get("revision", 0), event.get("display_turn", 0),
                                       event.get("capture_start_ns"))
        if fragment.source_key is not None:
            for index, previous in enumerate(self._transcripts):
                if previous.source_key == fragment.source_key:
                    if fragment.revision > previous.revision:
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
            (item.speaker.upper(), item.text, group)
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
        if not self._capture.prepare_sensitive_window(dialog):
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
        if previous.reading_layout != settings.reading_layout:
            self._reading_layout_before_answer = (
                previous.reading_layout if settings.reading_layout == "answer" else None
            )
        self.settings = deepcopy(settings)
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
        ) or (code == "START-PORTABLE-ASR-REQUIRED" and bool(settings.cloud_asr_endpoint))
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
            combo.addItem(f"当前：{selected}", selected)
        for index in range(combo.count()):
            combo.setItemData(index, combo.itemText(index), Qt.ItemDataRole.ToolTipRole)
        combo.setCurrentIndex(max(0, combo.findData(selected)))

    def _fill_project_combo(self, combo, selected) -> None:
        unavailable = self.unavailable_projects
        if selected and selected not in dict(self.project_options) and selected not in unavailable:
            unavailable = (*unavailable, selected)
        options = (("", "请选择项目"), *self.project_options,
                   *((item, f"{item}（资料不可用）") for item in unavailable))
        self._fill_combo(combo, options, selected)
        for item in unavailable:
            combo.set_item_enabled(combo.findData(item), False)

    def update_devices(self, *, microphones=(), loopbacks=()) -> None:
        self._devices = {"microphone": tuple(microphones), "loopback": tuple(loopbacks)}
        if self._dialog is not None:
            for kind, options in self._devices.items():
                combo = getattr(self._dialog, kind)
                self._fill_combo(combo, options, combo.currentData(), automatic=True)

    def update_audio_inventory(self, inventory) -> None:
        microphones = self._devices["microphone"] if inventory.microphones is None else inventory.microphones
        loopbacks = self._devices["loopback"] if inventory.loopbacks is None else inventory.loopbacks
        self._audio_inventory = inventory
        self.update_devices(microphones=microphones, loopbacks=loopbacks)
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
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on_top)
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
            rows = 3, 5 if (height or self.height()) < 680 else 7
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
            combo = (FittedSettingsComboBox(dialog, {
                "滚动回看时停住": ("回看时停住",), "始终跟随最新": ("跟随最新",),
            })
                     if field == "transcript_hold_when_scrolled" else SettingsComboBox(dialog))
            combo.setObjectName(field)
            combo.setStyleSheet("min-height: 25px;")
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(9)
            if field in ("desktop_chinese_font", "desktop_english_font"):
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("与中文相同") + 42)
            combo.currentTextChanged.connect(combo.setToolTip)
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
                button.clicked.connect(action)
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
        close_window = QCheckBox("关闭窗口时完全退出", dialog)
        close_window.setObjectName("close_window_exits")
        close_window.setChecked(self.settings.close_window_exits)
        close_window.setToolTip("关闭此选项时，点主窗口的 × 会收起到系统托盘。")
        controls["close_window_exits"] = close_window
        add_size(desktop, "reading_font_size", "答案字号", DESKTOP_ANSWER_FONT_SIZES)
        for field, label, choices in (
            ("reading_line_height", "行距", ((120, "标准"), (150, "宽松"), (180, "更宽松"))),
            ("transcript_lines", "原文最少显示", ((2, "两行"), (4, "四行"))),
            ("transcript_hold_when_scrolled", "回看转写", ((False, "始终跟随最新"), (True, "滚动回看时停住"))),
            ("reading_theme", "正文主题", (("system", "沿用系统"), ("light", "明亮"), ("dark", "深色"))),
            ("reading_layout", "布局", (("normal", "普通"), ("compact", "紧凑阅读"),
                                      ("top", "置顶"), ("answer", "只看答案"))),
        ):
            add_combo(desktop, field, label, choices)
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

        preview.document().documentLayout().documentSizeChanged.connect(fit_preview)

        font_samples = _ReadingOptions(dialog)
        font_samples.setObjectName("fontPreviewSamples")
        chinese_sample = QLabel("中文示例", font_samples)
        english_sample = QLabel("English Aa", font_samples)
        for sample in (chinese_sample, english_sample):
            font_samples.columns.addWidget(sample, 1)
        desktop.addRow(font_samples)
        fonts_note = settings_note("字号和字体保存后立即生效。", dialog)
        fonts_note.setToolTip("配色和行距可直接预览。所选字体未安装时，会使用本机可用字体。")
        desktop.addRow(fonts_note)
        dialog.recovery_form.addRow(close_window)
        dialog.recovery_form.addRow(settings_note("关闭此选项时，点击主窗口的 × 仅收起到系统托盘。", dialog))

        def update_preview() -> None:
            mobile = preview_phone.isChecked()
            preview.setMaximumWidth(320 if mobile else 16777215)
            fields = (("phone_reader_font_size", "phone_reader_line_height", "phone_reader_theme") if mobile else
                      ("reading_font_size", "reading_line_height", "reading_theme"))
            chinese = controls["desktop_chinese_font"].currentData()
            english = controls["desktop_english_font"].currentData()
            stylesheet = desktop_stylesheet(scheme.currentData(), *self._desktop_fonts,
                                             self.settings.desktop_ui_font_size)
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
            "phone_reader_show_transcripts": ("最近确认转写", ((False, "隐藏"), (True, "显示"))),
            "phone_reader_update_mode": ("新答案", (("follow", "跟随最新"), ("hold", "回看时停住"))),
        }
        for field, (label, choices) in phone_fields.items():
            add_combo(phone, field, label, choices)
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
            return f"{reason}，已暂停本人识别 · 可点击「开启本人麦克风」重试"
        if self._candidate_muted:
            microphone = "设备保持打开" if self._candidate_capture_open else "已静音"
            return f"{microphone} · 转写已暂停 · 不参与答题"
        if "candidate" in self._audio_gap_notices:
            return "收音正在恢复 · 暂无新转写"
        if not self._candidate_capture_open and "CANDIDATE" not in self._audio_lanes:
            return "等待收音确认"
        transcript = "转写可见" if self.settings.show_candidate_transcript else "正在转写（桌面隐藏）"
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
        if self._exit_pending:
            return
        if self._dialog is not None:
            if not self._dialog.isVisible():
                # A failed live readback can park the settings window with
                # unsaved edits. Revalidate the handle before revealing it.
                if not self.admit_sensitive_popup(self._dialog):
                    return
                self._dialog.show()
            self._dialog.raise_()
            return
        if self._settings_write_wait is not None:
            # The settings authority cannot be refreshed until pending I/O settles.
            return
        self.settings_opening.emit()
        from .settings_navigation import FirstUseGuide, SettingsNavigation

        dialog = _SettingsDialog(self)
        # Measure the themed font before sizing form fields for wrapping.
        dialog.ensurePolished()
        if not self.admit_sensitive_popup(dialog):
            dialog.deleteLater()
            return
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._dialog = dialog
        dialog.setWindowTitle("设置")
        outer = QVBoxLayout(dialog)
        content = dialog.category_layout = QHBoxLayout()
        outer.addLayout(content, 1)
        navigation = dialog.navigation = QListWidget(dialog)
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
        category_picker.currentIndexChanged.connect(navigation.setCurrentRow)
        navigation.currentRowChanged.connect(category_picker.setCurrentIndex)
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
        dialog.project.currentTextChanged.connect(dialog.project.setToolTip)
        self._fill_project_combo(dialog.project, self.settings.active_project_id)
        project.addRow("项目", dialog.project)
        cloud_page = QVBoxLayout(pages.widget(dialog.cloud_index))
        cloud_page.setContentsMargins(0, 0, 0, 0)
        cloud_body = QVBoxLayout(scroll_dialog_body(cloud_page))
        cloud_body.setContentsMargins(0, 0, 0, 0)
        cloud_body.setSpacing(10)
        dialog.cloud_panel = QWidget(dialog)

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
        dialog.answer_material_strategy.currentTextChanged.connect(dialog.answer_material_strategy.setToolTip)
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
                    (("participate", "参与后续答题"), ("transcript_only", "只转写显示"),
                     ("off", "关闭本人收音")), self.settings.effective_candidate_context_mode),
                   ("recovery_mode", "故障恢复",
                    (("standard", "标准恢复"), ("prompt_only", "只提示"),
                     ("try_more", "自动尝试更多")), self.settings.recovery_mode),
                   ("phone_start_mode", "手机服务",
                    (("auto", "应用启动时开启"), ("manual", "本次手动开启"),
                     ("disabled", "始终关闭")), self.settings.effective_phone_start_mode))
        forms = {"microphone": audio_form, "loopback": audio_form, "phone_start_mode": phone}
        for field, label, options, value in choices:
            combo = SettingsComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.currentTextChanged.connect(combo.setToolTip)
            self._fill_combo(combo, options, value, automatic=field in {"microphone", "loopback"})
            if field in {"microphone", "loopback"}:
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("字" * 8) + 42)
            elif field == "phone_start_mode":
                combo.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("应用启动时开启") + 42)
            setattr(dialog, field, combo)
            dialog.core_controls.append(combo)
            if field in forms:
                forms[field].addRow(label, combo)
        dialog.hotwords = _ProjectHotwords(
            self.settings.cloud_asr_project_vocabulary.get(self.settings.active_project_id), dialog)
        dialog.hotwords.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("停用项目热词") + 48)
        dialog.project.currentIndexChanged.connect(lambda: dialog.hotwords.reset(
            self.settings.cloud_asr_project_vocabulary.get(dialog.project.currentData())))
        dialog.project.currentIndexChanged.connect(lambda _: setattr(dialog, "reviewed_pack", None))
        dialog.core_controls.append(dialog.hotwords)
        dialog.asr_project_language = SettingsComboBox(dialog)
        dialog.asr_project_language.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("中文和英文") + 42)
        language_options = (("zh_en", "中文和英文"), ("zh", "中文优先"), ("en", "英语优先"))

        def show_project_language() -> None:
            self._fill_combo(dialog.asr_project_language, language_options,
                             self.settings.cloud_asr_project_languages.get(dialog.project.currentData(), "zh_en"))

        show_project_language()
        dialog.project.currentIndexChanged.connect(show_project_language)
        if self.settings.asr_model == MESSAGE_MODEL:
            project_hotwords.addRow("项目识别语言", dialog.asr_project_language)
            dialog.core_controls.append(dialog.asr_project_language)
        else:
            dialog.asr_project_language.hide()
        project_hotwords.addRow("项目热词", dialog.hotwords)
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
        refresh_audio.clicked.connect(self.audio_devices_refresh_requested.emit)
        sound_settings = dialog.audio_system_settings = QPushButton("打开系统声音设置")
        sound_settings.setToolTip("在 Windows 里选择播放声音和录音的设备")
        sound_settings.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("ms-settings:sound")))
        audio_form.addRow(_CompactSettingsPair(refresh_audio, sound_settings, dialog))
        dialog.core_controls.append(refresh_audio)
        audio = dialog.probe_audio = QPushButton("会前试音和语音自测")
        audio.clicked.connect(lambda: self._command("audio_probe"))
        dialog.core_controls.append(audio)
        audio_form.addRow(audio)
        dialog.audio_probe_area = QVBoxLayout()
        audio_form.addRow(dialog.audio_probe_area)
        audio_form.addRow("本人发言", dialog.candidate_context_mode)
        audio_form.addRow(self._settings_explanations(dialog, "audioParticipationHelp", (
            ("参与后续答题", "转写本人发言，需要时用来帮助回答。"),
            ("只转写显示", "仍由语音服务转写，答题时不附本人发言。"),
            ("关闭本人收音", "不采集本人这一路。"),
        )))
        from .index_setup_controls import SecondsSpinBox, time_fields

        delay = dialog.interviewer_final_delay = SecondsSpinBox(
            "自动提交等待", self.settings.interviewer_final_delay_ms / 1000)
        delay.setObjectName("interviewerFinalDelay")
        delay.setMaximum(2.0)
        reset_delay = QPushButton("恢复默认")
        reset_delay.setObjectName("resetInterviewerFinalDelay")
        reset_delay.setAutoDefault(False)
        reset_delay.clicked.connect(lambda: delay.setValue(0.5))
        dialog.final_delay_controls = QWidget(dialog)
        dialog.final_delay_controls.setLayout(time_fields(delay, reset=reset_delay))
        audio_form.addRow(dialog.final_delay_controls)
        audio_form.addRow(settings_note(
            "面试官语音定稿后自动计时。新发言定稿会重新计时，单独的语气词不影响提交。"
            "保存后从下一轮计时生效。", dialog))
        audio_form.parentWidget().layout().addLayout(project_hotwords)
        dialog.cloud_asr_endpoint = QLineEdit(self.settings.cloud_asr_endpoint)
        dialog.cloud_asr_endpoint.setMaxLength(256)
        dialog.cloud_asr_endpoint.setPlaceholderText("阿里云百炼北京工作空间 WebSocket 地址")
        dialog.core_controls.append(dialog.cloud_asr_endpoint)
        endpoint_form = QFormLayout()
        endpoint_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        endpoint_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        endpoint_form.addRow("云 ASR 地址", dialog.cloud_asr_endpoint)
        cloud_body.addLayout(endpoint_form)
        cloud_body.addWidget(dialog.cloud_panel)
        dialog.capture_display_revision = 0
        dialog.capture_source_revision = 0
        dialog.capture_source_page = pages.widget(4)
        dialog.screen_capture_display_id = CaptureSourceComboBox()
        dialog.screen_capture_display_id.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        dialog.screen_capture_display_id.setMinimumContentsLength(8)
        dialog.screen_capture_display_id.currentTextChanged.connect(dialog.screen_capture_display_id.setToolTip)
        current_target = (f"window:{self.settings.screen_capture_window_id}" if self.settings.screen_capture_window_id
                          else self.settings.screen_capture_display_id)
        initial_sources = [("", "默认全屏")]
        if current_target:
            source_type = "指定窗口" if current_target.startswith("window:") else "指定显示器"
            initial_sources.append((current_target, f"当前：{source_type} · 等待读取"))
        self._fill_combo(dialog.screen_capture_display_id, initial_sources, current_target)

        def capture_selection_changed():
            # A read started before an explicit choice cannot invalidate that choice.
            dialog.capture_source_revision += 1
            dialog.check_entry_window = False
            dialog.capture_fallback_note.hide()

        dialog.screen_capture_display_id.currentIndexChanged.connect(capture_selection_changed)
        dialog.core_controls.append(dialog.screen_capture_display_id)
        phone.addRow(self._settings_explanations(dialog, "phoneServiceHelp", (
            ("应用启动时开启", "打开软件就可以连接，结束本场后仍能连接。"),
            ("本次手动开启", "需要时在「手机连接」里开启。"),
            ("始终关闭", "应用不提供手机连接。"),
        )))
        phone.addRow("截图来源", dialog.screen_capture_display_id)
        dialog.capture_fallback_note = settings_note("原窗口已不可用，已改选默认全屏。", dialog)
        dialog.capture_fallback_note.hide()
        phone.addRow(dialog.capture_fallback_note)
        dialog.capture_source_status = settings_note("", dialog)
        dialog.capture_source_status.hide()
        phone.addRow(dialog.capture_source_status)
        phone_body.addWidget(self._settings_explanations(dialog, "screenshotSourceHelp", (
            ("截图来源", "默认截主屏，也可选显示器或单个窗口。打开本页时若原窗口已关闭，会改选默认全屏，保存后生效。"),
            ("尝试截图", "只在本机预览清晰度、大小和耗时。"),
            ("发送时机", "待发图片先留在本机，点击「发送这批」后才交给截图题服务。"),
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
        pages.currentChanged.connect(lambda: self._sync_capture_source_timer(dialog))
        dialog.finished.connect(dialog.capture_source_timer.stop)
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
        dialog.capacity_profile.currentTextChanged.connect(dialog.capacity_profile.setToolTip)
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
        save_transcript = dialog.save_session_transcript = QCheckBox("保存本场面试转写", archive)
        save_transcript.setChecked(self.settings.save_session_transcript)
        dialog.core_controls.append(save_transcript)
        archive_layout.addWidget(save_transcript)
        archive_layout.addWidget(settings_note(
            "默认关闭，仅可在开场前设置。开启后，结束时将面试官和本人的确认转写及发言时间保存为 TXT，仅保存在本机。"
            "关闭时，结束后本场转写无法恢复。", archive))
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
            "standard": "适合大多数面试。尝试恢复收音、识别和后台故障，可重试的题会再答一次。",
            "prompt_only": "收音、识别、回答或本场后台出错时，你会看到提示。由你决定何时重试。",
            "try_more": "和标准恢复一样。语音服务提示请求太多时，也会先等至少 5 秒，再尝试连接一次。",
        }
        recovery_entries = [
            (dialog.recovery_mode.itemText(index), recovery_text[dialog.recovery_mode.itemData(index)])
            for index in range(dialog.recovery_mode.count())
        ]
        recovery_entries.append(("需要你处理", "密钥无效、设置有误或设备被拔掉时，请修正后再试。"))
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
            "只参考近期发言时发送最近五条面试官发言原文。启用摘要时，发送最近三条原文，"
            "更早的发言由当前答题模型在后台整理（默认 DeepSeek）。", dialog))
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
        dialog.settings_undo_button = QPushButton("撤销保存", auxiliary)
        dialog.settings_undo_button.setAutoDefault(False)
        dialog.settings_undo_button.setToolTip("撤销上次保存的普通设置")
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
        # Let Qt finish the native accessibility selection transaction before updating focus and page widgets.
        navigation.itemSelectionChanged.connect(dialog.show_selected_category, Qt.ConnectionType.QueuedConnection)
        navigation.setCurrentRow(1 if self._audio_probe_locked else 0)
        dialog.finished.connect(lambda: self._settings_dialog_finished(dialog))
        if self._settings_write_wait is not None:
            dialog.message.setText("正在保存设置…" if self._settings_write_active else "正在等待设置文件可写…")
        self._update_controls()
        dialog.show()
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
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        follow = dialog.screenshot_follow_answer_options = RecommendedCheckBox("截图题推理强度与普通题一致", break_before="与")
        follow.setChecked(self.settings.screenshot_follow_answer_options)
        follow.setToolTip("同时沿用普通题的速度。使用模型预设时，仅沿用截图接口支持的档位。")
        ordinary = dialog.deepseek_answer_thinking_mode = SettingsComboBox()
        self._fill_combo(ordinary, (("none", "关闭思考"), ("low", "低")), self.settings.deepseek_answer_thinking_mode)
        native = dialog.screenshot_native_effort = SettingsComboBox()
        native_choices = (("", "关闭思考"), ("low", "低"), ("high", "高"), ("max", "最高"))
        saved = self.settings.screenshot_reasoning_effort
        self._fill_combo(native, native_choices, saved if saved in ("low", "high", "max") else "")
        compatible_effort = dialog.screenshot_custom_effort = AnswerServiceOption(
            saved, "填写接口档位原名，留空由服务决定",
        )
        tier = dialog.screenshot_service_tier = AnswerServiceOption(
            self.settings.screenshot_service_tier, "填写接口支持的速度档位，或留空",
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
        cloud_body.addLayout(form)
        dialog.core_controls.extend((ordinary, follow, native, compatible_effort, tier))

        def screenshot_profile():
            return self.settings.screenshot_answer_provider_profile or self.settings.answer_provider_profile

        def refresh_speed_note():
            profile = screenshot_profile()
            preset = find_answer_preset(profile)
            if not profile:
                text = "内置 DeepSeek 的速度随模型决定。"
            elif preset:
                text = preset.note
            elif tier.value().lower() == "ultrafast":
                text = ULTRAFAST_ACCESS_NOTE
            else:
                text = ""
            speed_note.setText(text)
            form.setRowVisible(speed_note, not follow.isChecked() and bool(text))

        def refresh():
            profile = screenshot_profile()
            preset = find_answer_preset(profile)
            compatible_effort.set_options(preset.effort_options if preset else None)
            tier.set_options(preset.service_tiers if preset else None)
            separate = not follow.isChecked()
            form.setRowVisible(ordinary, not self.settings.answer_provider_profile)
            form.setRowVisible(native, separate and not profile)
            form.setRowVisible(compatible_effort, separate and bool(profile) and (not preset or bool(preset.reasoning_efforts)))
            form.setRowVisible(tier, separate and bool(profile) and (not preset or bool(preset.service_tiers)))
            refresh_speed_note()

        def effort():
            return compatible_effort.value() if screenshot_profile() else native.currentData()

        dialog.screenshot_effort_value = effort
        dialog.refresh_screenshot_reasoning = refresh
        follow.toggled.connect(refresh)
        tier.currentTextChanged.connect(refresh_speed_note)
        refresh()

    def _mount_cloud_page(self, index) -> None:
        dialog = self._dialog
        if dialog is not None and index == dialog.cloud_index and self._phase == "stopped":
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
        choice.currentTextChanged.connect(choice.setToolTip)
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
        remove = dialog.qwen_delete = QPushButton("删除模型")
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
            "建立索引是必要的准备步骤，请在索引就绪后再测速或检测推荐值。"
            "未建立索引时需要现场处理资料，项目较大时可能很慢。复用索引能大幅缩短准备时间。每道题仍需分析题面，耗时也受设备、模型和题长影响。", dialog,
        ))
        column.addWidget(setup)
        gte_setup = dialog.gte_setup = GteSetup(dialog, self, SettingsComboBox)
        dialog.gte_query_character_limit = gte_setup.limit
        dialog.gte_recommendation_seconds = gte_setup.target
        dialog.core_controls.extend((gte_setup.limit, gte_setup.target.parentWidget(), gte_setup.reset_timing))
        column.addWidget(gte_setup)
        column.addWidget(self._settings_explanations(dialog, "semanticModelHelp", (
            ("GTE Multilingual Base", "启动和检索较快，占用内存较少。开场会优先准备当前项目的索引。"),
            ("Qwen3-Embedding-4B + GTE", "更擅长复杂提问，占用内存更多。启动时准备当前项目，开场后在后台建立其余项目的索引。"),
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
        QThreadPool.globalInstance().start(_LocalOperation(
            lambda: install_qwen_component(Path(selected), models, cancelled=self._local_data_stop_requested.is_set),
            self._qwen_install_finished, completion=self._qwen_install,
        ))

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
            ("microphone", "loopback", "candidate_context_mode"),
            ("answer_detail_level", "answer_tone", "answer_structure", "answer_language_preference",
             "answer_oral_duration", "strict_unverified_personal_facts",
             "deepseek_context_history_turns", "deepseek_spoken_summary_enabled"),
            (),
            ("phone_start_mode", "screen_capture_display_id"),
            ("cloud_asr_endpoint", "deepseek_answer_thinking_mode", "screenshot_follow_answer_options"),
            ("recovery_mode", "diagnostic_report_retention", "guardian_max_reopens", "auto_start_training"),
            (),
            ("save_session_transcript", "deepseek_external_enabled", "web_research_enabled"),
        )
        for row, names in enumerate(fields):
            drafts.watch_widgets(row, *((name, getattr(dialog, name)) for name in names))
        drafts.watch_widgets(1, ("interviewer_final_delay_ms", dialog.interviewer_final_delay))
        for name, widget in dialog.reading_controls.items():
            drafts.watch_widgets(6 if name == "close_window_exits" else dialog.reading_index, (name, widget))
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
        words = hotwords.words.model()
        drafts.watch(1, hotwords.value, words.rowsInserted, words.rowsRemoved, words.modelReset,
                     hotwords.disabled.toggled, saved=lambda: baseline.cloud_asr_project_vocabulary.get(project()),
                     widgets=(hotwords.words, hotwords.disabled), field="cloud_asr_project_vocabulary")
        drafts.watch(1, hotwords.entry.text, hotwords.entry.textChanged, widgets=(hotwords.entry,),
                     field="cloud_asr_project_vocabulary")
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
        defaults, project = forms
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
            combo = SettingsComboBox(dialog)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.setMinimumWidth(max(dialog.fontMetrics().horizontalAdvance(text) for _, text in options) + 42)
            combo.currentTextChanged.connect(combo.setToolTip)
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

    def _add_project_answer_preferences(self, dialog, form) -> None:
        dialog.project_answer_overrides = {}
        dialog.other_project_answer_drafts = {}
        for name, description, global_combo in (
            ("detail_level", "项目详略", dialog.answer_detail_level),
            ("structure", "项目结构", dialog.answer_structure),
            ("language_preference", "项目语言", dialog.answer_language_preference),
        ):
            combo = FittedSettingsComboBox(dialog, {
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
            combo.currentTextChanged.connect(combo.setToolTip)
            dialog.project_answer_overrides[name] = combo
            dialog.answer_controls.append(combo)
            form.addRow(description, combo)

        choice = dialog.answer_project_code_language = SettingsComboBox(dialog)
        choice.setMinimumWidth(dialog.fontMetrics().horizontalAdvance("自定义语言或版本") + 42)
        choice.setEditable(True)
        choice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        choice.setMinimumContentsLength(8)
        choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        choice.currentTextChanged.connect(choice.setToolTip)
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
        self._dialog = None
        self._settings_save_dialog = None
        if qwen := getattr(self, "qwen_preparation", None):
            qwen.sync(self.settings)
        if self._capacity_dialog is not None and self._capacity_dialog.isVisible():
            self._capacity_dialog.request_stop()
        if self._settings_write_wait:
            if own_save or self._settings_write_wait in {"undo", "profile"}:
                self.settings_write_cancelled.emit()
            self._update_controls()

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
        dialog = self._dialog
        if dialog is not None:
            dialog.write_active = self._settings_write_active and (
                self._settings_save_dialog is dialog or operation in {"undo", "profile"})
            if status == "writing":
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
        baseline = dialog.settings_baseline
        display = {name: getattr(self.settings, name) for name in LIVE_DISPLAY_SETTINGS}
        # Core controls retain their original values even when a new session
        # reloads settings. They cannot overwrite the reloaded permissions.
        if replace(baseline, **display) != self.settings:
            dialog.message.setText("当前设置已更新，请重新打开设置后再修改。")
            return None
        if dialog.project.currentData() not in dict(self.project_options):
            needs_import = getattr(self.material_paths, "portable", False) and not self.project_options
            dialog.navigation.setCurrentRow(0)
            dialog.message.setText("请在「管理本地资料包」中导入并启用一个项目，再保存设置。"
                                   if needs_import else "请先选择有效项目。")
            return None
        if not dialog.hotwords.add_word():
            dialog.navigation.setCurrentRow(1)
            dialog.message.setText("请核对尚未添加的项目热词。")
            return None
        vocabulary = dict(self.settings.cloud_asr_project_vocabulary)
        project_id = dialog.project.currentData()
        words = dialog.hotwords.value()
        if words is None:
            vocabulary.pop(project_id, None)
        else:
            # A missing entry inherits defaults. An explicit empty entry
            # tells the session's ASR owner to send no project hints/context.
            vocabulary[project_id] = words
        languages = dict(self.settings.cloud_asr_project_languages)
        if self.settings.asr_model == MESSAGE_MODEL:
            language = dialog.asr_project_language.currentData()
            if language == "zh_en":
                languages.pop(project_id, None)
            else:
                languages[project_id] = language
        phone_mode = dialog.phone_start_mode.currentData()
        capture_id = dialog.screen_capture_display_id.currentData() or ""
        window_mode = capture_id.startswith("window:")
        settings = replace(self._cloud_settings_candidate(dialog), active_project_id=project_id,
                           microphone_device_id=dialog.microphone.currentData(), loopback_device_id=dialog.loopback.currentData(),
                           auto_start_training=dialog.auto_start_training.isChecked(),
                           save_session_transcript=dialog.save_session_transcript.isChecked(),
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

    def _preview_settings(self, dialog) -> None:
        from .settings_changes import settings_changes, show_changes

        changes = settings_changes(dialog, self._project_answer_draft(dialog))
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
        close.clicked.connect(preview.accept)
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
        previous = dialog.findChild(WorkAreaDialog, "captureImagePreview")
        if previous is not None:
            previous.reject()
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

    def _refresh_displays(self, dialog) -> None:
        from .personal_materials_dialog import _LocalOperation

        if not self._capture_source_page_visible(dialog):
            return
        if self._capture_sources_request is not None or dialog.screen_capture_display_id.view().isVisible():
            return
        completion = Future()
        self._capture_sources_request = dialog, dialog.capture_source_revision, completion
        QThreadPool.globalInstance().start(_LocalOperation(
            self._read_capture_sources, self._capture_sources_finished, completion=completion, retain_value=False))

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

        options = [("", "默认全屏"), *ordered(display_options, False), *ordered(window_options, True)]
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
        capture = self._selected_capture(dialog)
        previous = dialog.findChild(WorkAreaDialog, "captureImagePreview")
        if previous is not None:
            previous.reject()
        self._capture_preview = Future()
        dialog.message.setText("正在截取选定来源…")

        def received(result, error):
            dialog.capture_preview_receiver = None
            if (self._dialog is not dialog or self._phase != "stopped"
                    or dialog.screen_capture_display_id.currentData() != source
                    or dialog.capture_display_revision != display_revision
                    or self._local_data_stop_requested.is_set()):
                return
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
                    from ..screen_capture.contracts import ScreenCaptureError

                    started = perf_counter()
                    try:
                        alternate = QtPrimaryScreenBackend().capture_display(display_id)
                    except ScreenCaptureError as failure:
                        comparison = f"Qt 未取得同一显示器的截图（{failure}）。"
                    else:
                        if (alternate.width, alternate.height) == (frame.width, frame.height):
                            samples.append(("Qt", alternate, perf_counter() - started))
                        else:
                            comparison = (f"Qt 取得 {alternate.width} × {alternate.height}，"
                                          "与 GDI 的原始像素尺寸不同，不能直接比较耗时。")
                dialog.message.setText(f"试截图完成 · {frame.width} × {frame.height}，仅在本机预览。")
                details = "\n".join(f"{name} · {sample.width} × {sample.height} · "
                                    f"{len(sample.png_bytes) / 1_000_000:.2f} MB · {ms * 1000:.0f} ms"
                                    for name, sample, ms in samples)
                self._show_capture_image(
                    dialog, frame.png_bytes, "本次试截图",
                    details=f"{details}\n{comparison}",
                    alternate=samples[1][1].png_bytes if len(samples) > 1 else None,
                )

        # One receiver per dialog, with the current request's selected source.
        dialog.capture_preview_receiver = received
        if not getattr(dialog, "capture_preview_connected", False):
            dialog.capture_preview_finished.connect(
                lambda frame, error: dialog.capture_preview_receiver(frame, error))
            dialog.capture_preview_connected = True
        stop = self._local_data_stop_requested
        def capture_sample():
            if stop.is_set():
                return None
            started = perf_counter()
            frame = capture()
            return frame, perf_counter() - started

        QThreadPool.globalInstance().start(_LocalOperation(
            capture_sample, dialog.capture_preview_finished, completion=self._capture_preview, retain_value=False))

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

    def _show_capture_image(self, parent, png, title, *, details="", alternate=None) -> None:
        preferred_size = (840, 650)
        screen = parent.screen()
        work_area = screen.availableGeometry()
        pixel_ratio = screen.devicePixelRatio()
        maximum_size = QSize(math.ceil(min(preferred_size[0], work_area.width() * 0.9) * pixel_ratio),
                             math.ceil(min(preferred_size[1], work_area.height() * 0.9) * pixel_ratio))
        pixmap = _scaled_capture_pixmap(png, maximum_size)
        if pixmap.isNull():
            return
        previous = parent.findChild(WorkAreaDialog, "captureImagePreview")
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
            method.currentIndexChanged.connect(views.setCurrentIndex)
            body.addWidget(method, alignment=Qt.AlignmentFlag.AlignLeft)
            body.addWidget(views, 1)
        if self.admit_sensitive_popup(preview):
            preview.show()
        else:
            preview.deleteLater()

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

        def current() -> bool:
            return (self._dialog is dialog and self._phase == "stopped"
                    and dialog.screen_capture_display_id.currentData() == source
                    and dialog.capture_display_revision == display_revision and not self._exit_pending)

        def apply(profile):
            if not current() or not dialog.save_button.isEnabled():
                return False

            def completed(saved):
                if self._dialog is not dialog:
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

    def _preview_cloud_data(self, parent) -> None:
        from ..application.cloud_data_flow import cloud_data_flow

        settings = self._cloud_settings_candidate(parent) if self._phase == "stopped" else self.settings
        dialog = WorkAreaDialog(parent)
        dialog.preferred_size = (500, 440)
        if not self.admit_sensitive_popup(dialog):
            dialog.deleteLater()
            return
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.setWindowTitle("云请求数据预览")
        layout = QVBoxLayout(dialog)
        note = QPlainTextEdit()
        note.setReadOnly(True)
        note.setPlainText("\n\n".join(
            f"{item.label} · {item.recipient}\n" + ("、".join(item.categories) + "\n" + item.condition
                                                        if item.enabled else "当前设置已关闭。")
            for item in cloud_data_flow(settings)))
        layout.addWidget(note)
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
            return
        hotwords_for_project = self.settings.cloud_asr_project_vocabulary.get

        def refresh_project(project_id: str) -> None:
            if dialog.preview is None or dialog.preview[0] or dialog.preview[1].project_id != project_id:
                return
            try:
                options, unavailable = ProjectPackRegistry(self.material_paths).selection_options()
            except (OSError, ValueError):
                parent.message.setText("资料包目录无法读取，请检查后重试。")
                return
            saved = self.settings.active_project_id
            if saved and saved not in dict(options) and saved not in unavailable:
                unavailable = (*unavailable, saved)
            self.project_options, self.unavailable_projects = options, unavailable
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

        dialog = self._materials_dialog = PersonalMaterialsDialog(
            self.material_paths, parent.project.currentData(), hotwords_for_project, parent,
            admit_popup=self.admit_sensitive_popup, retirement_projects=previous.retirement_projects if previous else (),
            retirement_handles_unconfirmed=previous.retirement_handles_unconfirmed if previous else False,
            preview_current=preview_current)
        if not self.admit_sensitive_popup(dialog) or self._local_data_stop_requested.is_set():
            dialog.request_stop()
            dialog.deleteLater()
            return
        parent.material_review = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda: setattr(parent, "material_review", None))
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

        try:
            QThreadPool.globalInstance().start(_LocalOperation(verify, self._pack_rechecked, completion=completion))
        except RuntimeError as error:
            completion.set_result((None, error))
            self._finish_project_save(False, "project_recheck_unavailable")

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
        self._commit_settings(dialog, candidate)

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
            if dialog.stop_status() == "closed":
                # Reload the project selection when reopening a finished dialog.
                dialog.deleteLater()
                dialog = self._data_dialog = None
            elif self._data_dialog_refused:
                return  # A denied popup can still own its first file operation.
        new = dialog is None
        if new:
            owner = self._dialog

            def current_preferences():
                return (portable_preferences_draft(owner, self.settings)
                        if owner is self._dialog else self.settings)

            def apply_preferences(before, changes):
                if (owner is not self._dialog or self._phase != "stopped" or self._settings_write_wait is not None
                        or current_preferences() != before):
                    return False
                stage_portable_preferences(owner, changes)
                owner.drafts.refresh()
                owner.message.setText("已填入普通偏好。点击「保存」应用。")
                return True

            dialog = self._data_dialog = DataManagementDialog(
                self.material_paths, self, admit_popup=self.admit_sensitive_popup,
                current_preferences=current_preferences if owner is not None else None,
                apply_preferences=apply_preferences if owner is not None else None)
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
        if timer := getattr(self._dialog, "capture_source_timer", None):
            timer.stop()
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
        if not discard_other:
            idle = self._phase == "stopped"
            live_answer = not idle and dialog.answer_tone.isEnabled()
            if idle:
                rows = (dialog.cloud_index,)
                ignored = (*getattr(dialog, "imported_preferences", {}),
                           "cloud_asr_endpoint", "deepseek_external_enabled", "web_research_enabled",
                           "deepseek_answer_thinking_mode", "screenshot_follow_answer_options",
                           "screenshot_reasoning_effort", "screenshot_service_tier",
                           *_LEGACY_USAGE_PREFERENCES)
            else:
                rows = tuple(range(dialog.pages.count()))
                ignored = (*LIVE_DISPLAY_SETTINGS, *(LIVE_ANSWER_SETTINGS if live_answer else ("interviewer_final_delay_ms",)))

            def save_confirmed_scope():
                now_idle = self._phase == "stopped"
                now_live_answer = not now_idle and dialog.answer_tone.isEnabled()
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
                    ignore=(*LIVE_DISPLAY_SETTINGS, "interviewer_final_delay_ms")):
                settings = self._reading_settings_candidate(dialog, self.settings)
                if settings is not None:
                    self._commit_settings(dialog, settings)
                return
            settings = self._settings_candidate(dialog)
            if settings is None:
                return
            if settings.active_project_id != self.settings.active_project_id:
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
        if dialog.answer_tone.isEnabled() and dialog.drafts.dirty_rows((2,), ignore=("strict_unverified_personal_facts",)):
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
        self.showNormal()
        self.raise_()
        self.activateWindow()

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
        if self.settings.close_window_exits:
            if not self._exit_pending:
                self._exit()
        elif QSystemTrayIcon.isSystemTrayAvailable() and self.tray.isVisible():
            self.hide()
        else:
            # Keep a taskbar entry for restoring the window if the tray cannot.
            self.showMinimized()

    def finish_close(self) -> None:
        """Called by Root after its worker resources have actually closed."""
        storage = self._geometry_storage()
        if storage and not self._initial_geometry_pending and self._normal_window_bounds().isValid():
            storage.setValue("mainWindow", self._normal_window_bounds())
        self._allow_close = True
        self.tray.hide()
        self.close()
