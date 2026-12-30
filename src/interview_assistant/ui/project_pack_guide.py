"""Show the shipped project-pack guide and export its plain-text AI prompt."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Qt
from PySide6.QtGui import (
    QFont,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextOption,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QPushButton,
    QStyleFactory,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
)
from shiboken6 import isValid

from ..paths import PORTABLE_MARKER_NAME
from .capture_protection import choose_sensitive_path, read_sensitive_selection
from .dialog_geometry import ActionRows, FittedTextView, WorkAreaDialog, connect_qt, scroll_dialog_body
from .theme import refresh_widget_property

_PROMPT_MARKER = "\n<!-- project-pack-ai-prompt -->\n"
_DETAILED_GUIDE_MARKER = "\n<!-- project-pack-detailed-guide -->\n"
_EXAMPLE = "PROJECT_PACK_FICTIONAL_EXAMPLE.zip"


def _guide_asset(filename: str) -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "docs" / filename
    module = Path(__file__).resolve()
    bundled = module.parents[1] / "_bundled"
    return (bundled if bundled.is_dir() else module.parents[3] / "docs") / filename


@dataclass(frozen=True)
class _PackLocation:
    root: Path
    guide: Path
    example: Path | None
    mode: str
    tools: str

    @classmethod
    def detect(cls) -> _PackLocation:
        """Check only the known files for this running copy, never the user's data tree."""
        guide = _guide_asset("LOCAL_PROJECT_PACK.md")
        root = guide.parent.parent
        if not root.is_dir() or not guide.is_file():
            raise FileNotFoundError("project_pack_guide_missing")
        if getattr(sys, "frozen", False):
            if not Path(sys.executable).is_file():
                raise FileNotFoundError("project_pack_executable_missing")
            assets = Path(getattr(sys, "_MEIPASS", root))
            if any((folder / PORTABLE_MARKER_NAME).is_file() for folder in (root, assets)):
                mode = "便携版"
                tools = "可导入已编译包。"
            else:
                mode = "EXE 版"
                tools = "未检测到便携标记，请检查安装文件和导入功能。"
            tools += "EXE 不含制包命令，请另备同版本源码。"
        elif guide.parent.name == "_bundled":
            mode = "Python 安装包"
            tools = "安装包目录不是源码根。编译新索引需另备同版本源码。"
        else:
            mode = "源码版"
            required = {
                "requirements.lock": "依赖锁文件",
                "scripts/rebuild_candidate_pack_semantic_index.py": "索引编译脚本",
                "src/interview_assistant/knowledge/personal_materials_cli.py": "校验工具",
            }
            missing = [label for name, label in required.items() if not (root / name).is_file()]
            if missing:
                tools = "此处缺少" + "、".join(missing) + "。请按第 0.1 节核对同版本源码。"
            else:
                tools = "此处有锁文件、编译脚本和校验工具，可用作源码根。请另行核对 Python 环境和模型。"
        example = guide.with_name(_EXAMPLE)
        return cls(root, guide, example if example.is_file() else None, mode, tools)

    def prompt_header(self) -> str:
        # A fenced literal keeps Windows separators and Markdown punctuation intact.
        return (
            f"## 本机位置（{self.mode}）\n\n"
            f"```text\n安装目录  {self.root}\n制作说明  {self.guide}\n"
            f"虚构示例  {self.example or '未找到随附 ZIP，请另行提供同版本示例'}\n```\n\n"
            f"{self.tools}\n\n"
        )


def read_project_pack_guide() -> tuple[str, str]:
    return _read_guide(_PackLocation.detect())


def _read_guide(location: _PackLocation) -> tuple[str, str]:
    guide, marker, prompt = location.guide.read_text(encoding="utf-8-sig").partition(_PROMPT_MARKER)
    if not marker or not prompt.strip():
        raise ValueError("project_pack_prompt_missing")
    title, _, body = prompt.strip().partition("\n")
    prompt = f"{title}\n\n{location.prompt_header()}{body.lstrip()}"
    return guide.partition(_DETAILED_GUIDE_MARKER)[0].strip(), prompt


def _set_readable_markdown(view: QTextBrowser, content: str) -> None:
    view.ensurePolished()
    document = view.document()
    document.setDocumentMargin(12)
    document.setMarkdown(content, QTextDocument.MarkdownFeature.MarkdownDialectGitHub
                         | QTextDocument.MarkdownFeature.MarkdownNoHTML)
    reading_font = document.defaultFont()
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    block = document.begin()
    while block.isValid():
        cursor.setPosition(block.position())
        layout = block.blockFormat()
        # Qt's Markdown import treats fenced examples as unbreakable by default.
        layout.setNonBreakableLines(False)
        layout.setLineHeight(117, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cursor.setBlockFormat(layout)
        heading = layout.headingLevel() > 0
        if heading:
            # Qt also scales the paragraph mark, which can inflate the first line.
            mark = block.charFormat()
            mark.clearProperty(QTextFormat.Property.FontSizeAdjustment)
            cursor.setBlockCharFormat(mark)
        spans = []
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            formatting = fragment.charFormat()
            if heading:
                # Preserve heading semantics without Qt's 2x Markdown display scale.
                formatting.clearProperty(QTextFormat.Property.FontSizeAdjustment)
                formatting.setFontWeight(QFont.Weight.Bold)
            if formatting.fontFixedPitch():
                # Keep monospace, but inherit the reader's font size in place of Qt's fixed 9 pt.
                formatting.clearProperty(QTextFormat.Property.FontPointSize)
                if reading_font.pixelSize() > 0:
                    formatting.setProperty(QTextFormat.Property.FontPixelSize, reading_font.pixelSize())
                else:
                    formatting.setFontPointSize(reading_font.pointSizeF())
            if heading or formatting.fontFixedPitch():
                spans.append((fragment.position(), fragment.length(), formatting))
            iterator += 1
        for start, length, formatting in spans:
            cursor.setPosition(start)
            cursor.setPosition(start + length, QTextCursor.MoveMode.KeepAnchor)
            cursor.setCharFormat(formatting)
        block = block.next()
    cursor.endEditBlock()
    view.moveCursor(QTextCursor.MoveOperation.Start)


def open_project_pack_guide(parent, admit_popup, show_error):
    if admit_popup is None:
        manager = getattr(QApplication.instance(), "_capture_protection", None)
        if manager is not None:
            admit_popup = manager.prepare_sensitive_window
    for existing in parent.findChildren(ProjectPackGuide, options=Qt.FindChildOption.FindDirectChildrenOnly):
        if existing.isVisible():
            existing.raise_()
            return existing
        # A protection failure hides the window. A user close emits finished
        # before Qt deletes the object, so never revive a dismissed guide.
        if existing._open_for_review:
            if admit_popup is not None and not admit_popup(existing):
                return
            existing.open()
            return existing
    try:
        guide = ProjectPackGuide(parent, admit_popup=admit_popup)
    except (OSError, ValueError):
        show_error("制作说明无法读取。请检查安装目录及随附文件，移动后请从新位置重开应用。")
        return
    if admit_popup is None or admit_popup(guide):
        guide._open_for_review = True
        guide.finished.connect(lambda: setattr(guide, "_open_for_review", False))
        guide.open()
        return guide
    guide.deleteLater()
    return None


class _ConfirmPromptExport(WorkAreaDialog):
    preferred_size = (570, 365)

    def __init__(self, parent, location):
        super().__init__(parent)
        self.setWindowTitle("确认安装位置")
        layout = QVBoxLayout(self)
        body = QVBoxLayout(scroll_dialog_body(layout, fit_dialog=self))
        body.setContentsMargins(10, 8, 10, 8)
        heading = QLabel(f"请确认这是最终安装位置（{location.mode}）")
        heading.setWordWrap(True)
        body.addWidget(heading)
        path = FittedTextView()
        path.setAccessibleName("当前安装目录")
        path.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)
        path.setPlainText(str(location.root))
        body.addWidget(path)
        notice = QLabel(
            "TXT 含本机路径，可能包含用户名，分享前请脱敏。"
            "移动应用后，请从新位置重开并重新导出。\n\n"
            + location.tools + ("" if location.example else "\n未找到随附的虚构示例 ZIP，请检查安装文件。")
        )
        notice.setWordWrap(True)
        body.addWidget(notice)
        footer = ActionRows(align_right=True)
        cancel = QPushButton("取消")
        connect_qt(cancel, "clicked()", self, "reject()")
        cancel.setDefault(True)
        confirm = QPushButton("确认并导出")
        confirm.setAutoDefault(False)
        connect_qt(confirm, "clicked()", self, "accept()")
        footer.addWidget(cancel)
        footer.addWidget(confirm)
        layout.addLayout(footer)
        cancel.setFocus()


class ProjectPackGuide(WorkAreaDialog):
    preferred_size = (830, 710)
    _open_for_review = False

    def __init__(self, parent, *, admit_popup=None):
        self._location = _PackLocation.detect()
        guide, self._prompt = _read_guide(self._location)
        super().__init__(parent)
        self._admit_popup = admit_popup
        self.setWindowTitle("项目包制作说明")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        tabs = self.tabs = QTabWidget(self)
        tabs.setObjectName("projectPackGuideTabs")
        # The document scrolls internally. A style's preferred browser minimum
        # must not push the guided footer outside a short work area.
        tabs.setMinimumHeight(60)
        bar = tabs.tabBar()
        bar.setObjectName("projectPackGuideTabBar")
        # Windows 11's native tab painter can override the theme's idle fill.
        tab_style = QStyleFactory.create("Fusion")
        tab_style.setParent(bar)
        bar.setStyle(tab_style)
        for name, content in (("操作说明", guide), ("AI 提示词与样例", self._prompt)):
            view = QTextBrowser()
            view.setObjectName("projectPackGuidePage")
            view.setOpenLinks(False)
            view.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            tabs.addTab(view, name)
            _set_readable_markdown(view, content)
        layout.addWidget(tabs, 1)
        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._status.setWordWrap(True)
        self._status.hide()
        layout.addWidget(self._status)
        footer = ActionRows(align_right=True)
        export = self.export_button = QPushButton("导出提示词文档")
        export.clicked.connect(self._export_prompt)
        example = self.example_button = QPushButton("导出虚构示例 ZIP")
        example.clicked.connect(self._export_example)
        close = self.close_button = QPushButton("关闭")
        connect_qt(close, "clicked()", self, "reject()")
        footer.addWidget(example)
        footer.addWidget(export)
        footer.addWidget(close)
        layout.addLayout(footer)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        short = event.size().width() < 480
        self.tabs.setTabText(1, "AI 提示词" if short else "AI 提示词与样例")
        self.example_button.setText("示例 ZIP" if short else "导出虚构示例 ZIP")
        self.layout().setContentsMargins(*(5, 3, 5, 3) if short else (-1, -1, -1, -1))
        self.export_button.setText("导出提示词" if short else "导出提示词文档")

    def _location_is_current(self):
        try:
            if self._location == _PackLocation.detect():
                return True
        except OSError:
            pass
        self._status.setText("安装位置或随附文件已更改。请检查文件，从最终位置重开应用并重新导出。")
        refresh_widget_property(self._status, "state", "danger")
        self._status.show()
        return False

    def _closed(self):
        return not isValid(self) or not self.isVisible()

    def _export_prompt(self):
        if not self._location_is_current():
            return
        confirmed = read_sensitive_selection(
            _ConfirmPromptExport(self, self._location), lambda: True,
            admit_popup=self._admit_popup, stop_requested=self._closed,
        )
        if not confirmed or not self._location_is_current():
            return
        self._export("提示词已导出", "导出提示词文档", "面试助手-项目包制作提示词.txt",
                     "文本文件 (*.txt)", (self._prompt + "\n").encode("utf-8"))

    def _export_example(self):
        try:
            data = self._location.guide.with_name(_EXAMPLE).read_bytes()
        except OSError:
            self._status.setText("虚构示例无法读取，请核对安装目录。")
            refresh_widget_property(self._status, "state", "danger")
            self._status.show()
            return
        self._export("虚构示例已导出", "导出虚构示例 ZIP", "面试助手-虚构项目包示例.zip",
                     "ZIP 文件 (*.zip)", data)

    def _export(self, success, caption, filename, name_filter, data):
        suffix = Path(filename).suffix
        chosen = choose_sensitive_path(
            self, caption, QFileDialog.FileMode.AnyFile,
            admit_popup=self._admit_popup, stop_requested=self._closed,
            name_filter=name_filter, save_name=filename, default_suffix=suffix[1:], confirm_overwrite=True,
        )
        if not chosen or self._closed() or not self._location_is_current():
            return
        self._status.show()
        if Path(chosen).suffix.lower() != suffix:
            self._status.setText(f"请使用 {suffix} 文件名。")
            refresh_widget_property(self._status, "state", "danger")
            return
        output = QSaveFile(chosen)
        if output.open(QIODevice.OpenModeFlag.WriteOnly) and output.write(data) == len(data) and output.commit():
            self._status.setText(f"{success}到 {chosen}")
            refresh_widget_property(self._status, "state", "success")
        else:
            self._status.setText("文件未保存。请重试或选择另一个位置。")
            refresh_widget_property(self._status, "state", "danger")
