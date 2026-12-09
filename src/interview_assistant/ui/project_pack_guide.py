"""Show the shipped project-pack guide and export its plain-text AI prompt."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Qt
from PySide6.QtGui import QTextBlockFormat, QTextCursor, QTextDocument, QTextFormat, QTextOption
from PySide6.QtWidgets import QFileDialog, QLabel, QPushButton, QStyleFactory, QTabWidget, QTextBrowser, QVBoxLayout

from .capture_protection import choose_sensitive_path
from .dialog_geometry import ActionRows, WorkAreaDialog
from .theme import refresh_widget_property

_PROMPT_MARKER = "\n<!-- project-pack-ai-prompt -->\n"
_DETAILED_GUIDE_MARKER = "\n<!-- project-pack-detailed-guide -->\n"


def _guide_asset(filename: str) -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "docs" / filename
    module = Path(__file__).resolve()
    bundled = module.parents[1] / "_bundled" / filename
    return bundled if bundled.is_file() else module.parents[3] / "docs" / filename


def read_project_pack_guide() -> tuple[str, str]:
    guide, marker, prompt = _guide_asset("LOCAL_PROJECT_PACK.md").read_text(encoding="utf-8-sig").partition(_PROMPT_MARKER)
    if not marker or not prompt.strip():
        raise ValueError("project_pack_prompt_missing")
    return guide.partition(_DETAILED_GUIDE_MARKER)[0].strip(), prompt.strip()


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
        spans = []
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            formatting = fragment.charFormat()
            if formatting.fontFixedPitch():
                # Keep monospace, but inherit the reader's font size in place of Qt's fixed 9 pt.
                formatting.clearProperty(QTextFormat.Property.FontPointSize)
                if reading_font.pixelSize() > 0:
                    formatting.setProperty(QTextFormat.Property.FontPixelSize, reading_font.pixelSize())
                else:
                    formatting.setFontPointSize(reading_font.pointSizeF())
                spans.append((fragment.position(), fragment.length(), formatting))
            iterator += 1
        for start, length, formatting in spans:
            cursor.setPosition(start)
            cursor.setPosition(start + length, QTextCursor.MoveMode.KeepAnchor)
            cursor.setCharFormat(formatting)
        block = block.next()
    cursor.endEditBlock()
    view.moveCursor(QTextCursor.MoveOperation.Start)


def open_project_pack_guide(parent, admit_popup, show_error) -> None:
    existing = parent.findChild(ProjectPackGuide)
    if existing is not None and existing.isVisible():
        existing.raise_()
        return
    try:
        guide = ProjectPackGuide(parent, admit_popup=admit_popup)
    except (OSError, ValueError):
        show_error("制作说明无法读取，请核对安装目录中的资料包说明。")
        return
    if admit_popup is None or admit_popup(guide):
        guide.open()
    else:
        guide.deleteLater()


class ProjectPackGuide(WorkAreaDialog):
    preferred_size = (830, 710)

    def __init__(self, parent, *, admit_popup=None):
        guide, self._prompt = read_project_pack_guide()
        super().__init__(parent)
        self._admit_popup = admit_popup
        self.setWindowTitle("项目包制作说明")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        tabs = QTabWidget(self)
        tabs.setObjectName("projectPackGuideTabs")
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
        self._status.setWordWrap(True)
        self._status.hide()
        layout.addWidget(self._status)
        footer = ActionRows(align_right=True)
        export = QPushButton("导出提示词文档")
        export.clicked.connect(self._export_prompt)
        example = QPushButton("导出虚构示例 ZIP")
        example.clicked.connect(self._export_example)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        footer.addWidget(example)
        footer.addWidget(export)
        footer.addWidget(close)
        layout.addLayout(footer)

    def _export_prompt(self):
        self._export("提示词已导出", "导出提示词文档", "面试助手-项目包制作提示词.txt",
                     "文本文件 (*.txt)", (self._prompt + "\n").encode("utf-8"))

    def _export_example(self):
        try:
            data = _guide_asset("PROJECT_PACK_FICTIONAL_EXAMPLE.zip").read_bytes()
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
            admit_popup=self._admit_popup, stop_requested=lambda: not self.isVisible(),
            name_filter=name_filter, save_name=filename, default_suffix=suffix[1:], confirm_overwrite=True,
        )
        if not chosen:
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
