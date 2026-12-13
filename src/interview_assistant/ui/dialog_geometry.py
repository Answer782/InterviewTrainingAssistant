"""Fit desktop dialogs to their parent's logical work area."""

from math import ceil

from PySide6.QtCore import QDir, QPropertyAnimation, QRect, QSize, QStandardPaths, Qt, QUrl
from PySide6.QtGui import QFontDatabase, QTextOption
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QListView,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTextEdit,
    QTreeView,
    QVBoxLayout,
    QWidget,
)


def show_with_short_feedback(widget: QWidget) -> None:
    """Fade in only content explicitly revealed or confirmed by the user."""
    effect = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(effect)
    animation = QPropertyAnimation(effect, b"opacity", effect)
    animation.setDuration(140)
    animation.setStartValue(0.35)
    animation.setEndValue(1.0)
    animation.finished.connect(lambda: effect.setEnabled(False))
    widget.show()
    animation.start()


def work_area_client_limit(window, available, *, percent=90) -> QSize:
    frame = window.windowHandle().frameMargins()
    return QSize(
        max(1, available.width() * percent // 100 - frame.left() - frame.right()),
        max(1, available.height() * percent // 100 - frame.top() - frame.bottom()),
    )


def fit_window_to_work_area(window, available, preferred_size, *, constrain_size=True, percent=90) -> None:
    """Size a Qt window in logical pixels, including room for its native frame."""
    limit = work_area_client_limit(window, available, percent=percent)
    if constrain_size:
        window.setMaximumSize(limit)
    window.layout().activate()
    window.resize(QSize(*preferred_size).boundedTo(limit))
    frame = window.frameGeometry()
    frame.moveCenter(available.center())
    window.move(frame.topLeft())


def keep_window_in_work_area(window, available) -> None:
    frame = window.frameGeometry()
    if available.contains(frame) or window.isMaximized() or window.isFullScreen():
        return
    x = max(available.left(), min(frame.x(), available.right() - frame.width() + 1))
    y = max(available.top(), min(frame.y(), available.bottom() - frame.height() + 1))
    window.move(x, y)


class ActionRows(QLayout):
    """Keep action captions intact and wrap the buttons when width runs out."""

    def __init__(self, *, align_right=False, fill_width=False, balance=False):
        super().__init__()
        self._items = []
        self._align_right = align_right
        self._balance = balance
        self._fill_width = fill_width
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(6)

    def addItem(self, item) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def insert_after(self, anchor, widget) -> None:
        self.addWidget(widget)
        self._items.insert(self.indexOf(anchor) + 1, self._items.pop())
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt API
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 - Qt API
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        rows = self._rows(width)
        return sum(height for _, _, height in rows) + max(0, len(rows) - 1) * self.spacing()

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        size = QSize(0, 0)
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        return size

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        rows = self._rows(16777215)
        return QSize(rows[0][1], rows[0][2]) if rows else QSize(0, 0)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        y = rect.y()
        rows = self._rows(rect.width())
        for items, width, height in rows:
            x = rect.x() + (max(0, rect.width() - width) if self._align_right else 0)
            widths = [size.width() for _, size in items]
            if self._fill_width:
                available = rect.width() - (len(items) - 1) * self.spacing()
                equal, remainder = divmod(available, len(items))
                if equal >= max(widths):
                    widths = [equal + (index < remainder) for index in range(len(items))]
                elif rect.width() > width:
                    extra, remainder = divmod(rect.width() - width, len(items))
                    widths = [value + extra + (index < remainder) for index, value in enumerate(widths)]
            for (item, _), button_width in zip(items, widths, strict=True):
                item.setGeometry(QRect(x, y, button_width, height))
                x += button_width + self.spacing()
            y += height + self.spacing()

    def _rows(self, width: int) -> list:
        rows = []
        items, used, height = [], 0, 0
        for item in self._items:
            if item.isEmpty():
                continue
            size = item.sizeHint()
            widget = item.widget()
            if isinstance(widget, QLabel) and widget.wordWrap():
                label_width = min(width, widget.fontMetrics().horizontalAdvance(widget.text()) + 4)
                size = QSize(label_width, widget.heightForWidth(label_width))
            elif widget is not None and item.hasHeightForWidth():
                fitted_width = max(item.minimumSize().width(), min(width, size.width()))
                size = QSize(fitted_width, item.heightForWidth(fitted_width))
            needed = size.width() + (self.spacing() if items else 0)
            if items and used + needed > width:
                rows.append((items, used, height))
                items, used, height = [], 0, 0
                needed = size.width()
            items.append((item, size))
            used += needed
            height = max(height, size.height())
        if items:
            rows.append((items, used, height))
        if self._balance and len(rows) > 1:
            # Keep the minimum number of rows, but avoid a single oversized trailing button.
            gap = self.spacing()
            for n in range(len(rows) - 1, 0, -1):
                left, used, _ = rows[n - 1]
                right, taken, height = rows[n]
                while len(left) > len(right) + 1:
                    size = left[-1][1]
                    extra = size.width() + gap
                    if taken + extra > width:
                        break
                    right.insert(0, left.pop())
                    taken += extra
                    used -= extra
                    height = max(height, size.height())
                rows[n - 1] = left, used, max(s.height() for _, s in left)
                rows[n] = right, taken, height
        return rows


class ReadableColumn(QVBoxLayout):
    """Tell the scrolling viewport the space its visible rows actually need."""

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        margins = self.contentsMargins()
        content_width = max(0, width - margins.left() - margins.right())
        items = [self.itemAt(index) for index in range(self.count())]
        rows = [item for item in items if not item.isEmpty()]
        # Use the measured minimum for wrapping rows. Their width-independent
        # minimum size may include lines wrapped to a much narrower size hint.
        minimum = 0
        for item in rows:
            height = item.minimumHeightForWidth(content_width)
            minimum += height if height >= 0 else item.minimumSize().height()
        minimum += max(0, len(rows) - 1) * self.spacing() + margins.top() + margins.bottom()
        return max(super().heightForWidth(width), minimum)


class WorkAreaDialog(QDialog):
    preferred_size = (500, 500)
    work_area_percent = 90
    fitted_scroll: QScrollArea | None = None
    _work_area = None

    def showEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        owner = self.parentWidget() or self
        if self._work_area is None:
            self.windowHandle().screenChanged.connect(
                lambda screen: self._fit_initial_geometry(screen.availableGeometry()))
        self._fit_initial_geometry(owner.screen().availableGeometry())
        super().showEvent(event)

    def _fit_initial_geometry(self, available) -> None:
        self._work_area = available
        fit_window_to_work_area(self, available, self.preferred_size, percent=self.work_area_percent)
        self.fit_content_height()

    def fit_content_height(self) -> None:
        """Fit the selected scroll body at the actual width, with a capped fallback."""
        scroll = self.fitted_scroll
        if scroll is None or not scroll.isVisible():
            return
        self.layout().activate()
        body = scroll.widget()
        body.layout().activate()
        width = scroll.maximumViewportSize().width()
        height = body.heightForWidth(width) if body.hasHeightForWidth() else body.sizeHint().height()
        chrome = self.height() - scroll.viewport().height()
        self.resize(self.width(), min(self.maximumHeight(), height + chrome))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        super().resizeEvent(event)
        if self._work_area is not None:
            keep_window_in_work_area(self, self._work_area)


class _FileSidebarDelegate(QStyledItemDelegate):
    """Keep place labels and icons stable when Qt refreshes its filesystem model."""

    def __init__(self, dialog, places, parent):
        super().__init__(parent)
        self.dialog = dialog
        self.places = places

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt API
        super().initStyleOption(option, index)
        urls = self.dialog.sidebarUrls()
        if 0 <= index.row() < len(urls):
            label, icon = self.places.get(urls[index.row()].toLocalFile(), (None, None))
            if label:
                option.text = label
            if icon is not None and not icon.isNull():
                option.icon = icon


class WorkAreaFileDialog(QFileDialog):
    def set_standard_sidebar(self) -> None:
        """Expose common folders and drive roots using this account's actual paths."""
        locations = QStandardPaths.StandardLocation
        desktop = self.style().standardIcon(QStyle.StandardPixmap.SP_DesktopIcon)
        download = self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowDown)
        paths = {}
        for location, label, icon in (
            (locations.DesktopLocation, "桌面", desktop),
            (locations.DownloadLocation, "下载", download),
            (locations.DocumentsLocation, "文档", None),
            (locations.PicturesLocation, "图片", None),
            (locations.MusicLocation, "音乐", None),
            (locations.MoviesLocation, "视频", None),
        ):
            path = QStandardPaths.writableLocation(location)
            if path:
                paths.setdefault(path, (label, icon))
        for drive in QDir.drives():
            paths.setdefault(drive.filePath(), (None, None))
        self.setSidebarUrls([QUrl.fromLocalFile(path) for path in paths])
        sidebar = self.findChild(QListView, "sidebar")
        sidebar.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        sidebar.setItemDelegate(_FileSidebarDelegate(self, paths, sidebar))
        model = sidebar.model()
        for row, (label, icon) in enumerate(paths.values()):
            index = model.index(row, 0)
            if label:
                model.setData(index, label, Qt.ItemDataRole.DisplayRole)
            if icon is not None and not icon.isNull():
                model.setData(index, icon, Qt.ItemDataRole.DecorationRole)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
        self.setFont(font)
        self.setStyleSheet(f"""
        QFileDialog, QFileDialog QWidget {{
            color: #1e2935; background-color: #ffffff;
            font-family: "{font.family()}"; font-size: {font.pointSizeF()}pt;
        }}
        QFileDialog QAbstractItemView, QFileDialog QLineEdit, QFileDialog QComboBox {{
            color: #1e2935; background-color: #ffffff;
            selection-color: #122438; selection-background-color: #d8e9fa;
        }}
        QFileDialog QAbstractItemView::item:hover {{ background-color: #edf4fc; color: #122438; }}
        QFileDialog QAbstractItemView::item:selected {{ background-color: #d8e9fa; color: #122438; }}
        QFileDialog QHeaderView::section, QFileDialog QPushButton, QFileDialog QToolButton {{
            color: #1e2935; background-color: #edf1f5;
        }}
        QFileDialog QWidget:disabled {{ color: #677483; }}
        """)
        header = self.findChild(QTreeView, "treeView").header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setResizeContentsPrecision(80)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        owner = self.parentWidget() or self
        fit_window_to_work_area(self, owner.screen().availableGeometry(), (820, 520))
        splitter = self.findChild(QSplitter, "splitter")
        if splitter is not None:
            sidebar_width = min(self.width() // 3, max(150, self.fontMetrics().horizontalAdvance("桌面") + 56))
            splitter.setSizes([sidebar_width, self.width() - sidebar_width])
        super().showEvent(event)


class WorkAreaInputDialog(QInputDialog):
    def showEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        width = 0
        combo = self.findChild(QComboBox)
        if combo is not None:
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, combo.sizePolicy().verticalPolicy())
            combo.view().setTextElideMode(Qt.TextElideMode.ElideMiddle)
            metrics = combo.fontMetrics()
            for index in range(combo.count()):
                label = combo.itemText(index)
                combo.setItemData(index, label, Qt.ItemDataRole.ToolTipRole)
                width = max(width, metrics.horizontalAdvance(label))
            width = min(620, width + 72)
        owner = self.parentWidget() or self
        self.layout().setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.layout().activate()
        preferred = self.sizeHint()
        fit_window_to_work_area(self, owner.screen().availableGeometry(),
                                (max(width, preferred.width()), preferred.height()))
        super().showEvent(event)


def fit_text_document(view) -> None:
    """Let an enclosing scroll area handle overflow for a short document."""
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    policy.setHeightForWidth(True)
    view.setSizePolicy(policy)
    view.document().documentLayout().documentSizeChanged.connect(view.updateGeometry)


def text_document_height(view, width: int) -> int:
    chrome = view.size() - view.maximumViewportSize()
    document = view.document().clone()
    document.setTextWidth(max(1, width - chrome.width()))
    return ceil(document.size().height()) + chrome.height()


class FittedTextView(QTextEdit):
    """Selectable plain text measured by an enclosing scroll body."""

    def __init__(self, parent=None, *, collapse_empty=False):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setAcceptRichText(False)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        fit_text_document(self)
        if collapse_empty:
            self.textChanged.connect(self._show_text)
            self.hide()

    def _show_text(self):
        self.setVisible(not self.document().isEmpty())

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self.setPlainText(text)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        width = 240
        return QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(0, 0)

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return text_document_height(self, width)


class WrappedLink(FittedTextView):
    def __init__(self):
        super().__init__()
        self.setWordWrapMode(QTextOption.WrapMode.WrapAnywhere)

    def text(self) -> str:
        return self.toPlainText()


def scroll_dialog_body(layout, *, fit_dialog: WorkAreaDialog | None = None) -> QWidget:
    """Let the dialog body shrink independently of the action buttons."""
    scroll = QScrollArea()
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    body = QWidget()
    body.setProperty("scrollBody", True)
    scroll.setWidget(body)
    layout.addWidget(scroll, 1)
    if fit_dialog is not None:
        fit_dialog.fitted_scroll = scroll
    return body
