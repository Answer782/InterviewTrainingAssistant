"""Shared settings dialog shell, responsive footer and grouped actions."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QItemSelectionModel, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QBoxLayout,
    QDialogButtonBox,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from .dialog_geometry import ActionRows, WorkAreaDialog, work_area_client_limit
from .settings_drafts import SettingsDrafts


class _SettingsFeedback(QLabel):
    """Keep the latest message available while a short window shows one line."""

    def __init__(self, text: str):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setWordWrap(True)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self.setToolTip(text)
        self._show_message()
        if self.parentWidget() is not None:
            self.setVisible(bool(text))

    def set_compact(self, compact: bool) -> None:
        self.setWordWrap(not compact)
        self._show_message()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        super().resizeEvent(event)
        if not self.wordWrap():
            self._show_message()

    def _show_message(self) -> None:
        text = self.toolTip()
        if not self.wordWrap():
            text = self.fontMetrics().elidedText(" ".join(text.splitlines()), Qt.TextElideMode.ElideRight,
                                                 self.contentsRect().width())
        super().setText(text)


class _SettingsDialog(WorkAreaDialog):
    preferred_size = (1100, 760)
    work_area_percent = 95
    reading_index = 3
    cloud_index = 5
    shortcut_index = 7
    privacy_index = 8
    project_index = 0
    capture_preview_finished = Signal(object, str)
    capture_visibility_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._compact_footer = False
        self.write_active = False
        self._fit_reading_page = False
        self._page_widths: dict[int, int] = {}
        self._page_reflow = QTimer(self)
        self._page_reflow.setSingleShot(True)
        self._page_reflow.timeout.connect(self._reflow_visible_page)

    def prepare_for_reopen(self) -> None:
        """Restore a previously hidden dialog without recreating its native surface.

        The settings window is intentionally reused after a normal close.  Reusing
        the native surface avoids the one-frame DWM composition residue observed
        when ``WA_DeleteOnClose`` destroys a top-level translucent dialog while
        the owner is being repainted.
        """
        self.setWindowOpacity(1.0)
        self.setUpdatesEnabled(True)

    def _fit_initial_geometry(self, available) -> None:
        # Use the work-area target before Qt applies the old row's minimum width.
        limit = work_area_client_limit(self, available, percent=self.work_area_percent)
        preferred = QSize(*self.preferred_size).boundedTo(limit)
        self._layout_footer(preferred)
        self._layout_categories(preferred)
        super()._fit_initial_geometry(available)
        overview = self.pages.widget(0).findChild(QScrollArea)
        body = overview.widget()
        layout = body.layout()
        width = max(1, self.pages.width() - 2 * overview.frameWidth())
        content_height = (layout.totalHeightForWidth(width) if layout.hasHeightForWidth()
                          else layout.totalSizeHint().height())
        chrome = self.height() - self.pages.height() + 2 * overview.frameWidth()
        # Qt rounds the wrapped content and the viewport frame separately.
        target = min(self.maximumHeight(), max(self.height(), content_height + chrome + 1))
        if target > self.height():
            self.resize(self.width(), target)
        if self.pages.currentIndex() == self.reading_index:
            self._fit_reading_page = True
            self.schedule_page_reflow()
    drafts: SettingsDrafts | None = None

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.capture_visibility_changed.emit()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self.capture_visibility_changed.emit()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        # Qt can deliver Show while isMinimized() is still true on restore.
        if event.type() == QEvent.Type.WindowStateChange:
            self.capture_visibility_changed.emit()

    def request_close(self) -> None:
        if self.write_active:
            self.message.setText("正在核对保存结果，请稍候再关闭。")
            return
        if self.drafts is None or not self.drafts.confirm_discard(self._reject_with_surface_clear):
            self._reject_with_surface_clear()

    def _reject_with_surface_clear(self) -> None:
        """Clear the native surface before action/Esc rejection as well as X.

        ``request_close`` bypasses ``closeEvent``.  Calling ``reject`` directly
        hides the dialog but leaves one compositor frame at full opacity on
        Windows, which can become a blank or stale surface during rapid
        close-and-reopen.  Use the same surface teardown as the title-bar path
        before emitting ``finished``.
        """
        self._clear_surface_before_close()
        self.reject()

    def _clear_surface_before_close(self) -> None:
        self.setUpdatesEnabled(False)
        self.setWindowOpacity(0.0)
        self.hide()
        owner = self.parentWidget()
        if owner is not None and owner.isVisible():
            owner.raise_()
            owner.update()
            owner.repaint()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.write_active:
            self.message.setText("正在核对保存结果，请稍候再关闭。")
            event.ignore()
            return
        if self.drafts is not None and self.drafts.confirm_discard(self.reject):
            event.ignore()
            return
        # A native title-bar close can leave the dialog's translucent surface
        # in the DWM compositor for one more frame.  Hide and invalidate that
        # surface before QDialog schedules WA_DeleteOnClose, then repaint the
        # owner synchronously so the old dialog cannot appear as a white/empty
        # child window during rapid close-and-reopen actions.
        self._clear_surface_before_close()
        # Route the native title-bar close through QDialog's normal reject
        # path.  Calling QDialog.closeEvent() directly can accept the native
        # event without emitting ``finished`` on Qt 6.8, while
        # WA_DeleteOnClose still schedules the C++ object for deletion.  The
        # owner would then retain a stale wrapper and the next Settings click
        # could raise ``Internal C++ object already deleted``.  ``reject``
        # emits finished synchronously, allowing SessionDesktop to clear its
        # handle before deferred deletion runs.
        event.accept()
        self.reject()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.request_close()
            event.accept()
            return
        super().keyPressEvent(event)

    @Slot()
    def show_selected_category(self) -> None:
        indexes = self.navigation.selectedIndexes()
        if indexes:
            index = indexes[0]
            row = index.row()
            if self.navigation.currentIndex() != index:
                self.navigation.selectionModel().setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)
            # Search applies the selection immediately. The queued accessibility
            # notification must not cancel a pending reading-page fit.
            if self.pages.currentIndex() == row and self.page_heading.text() == self.page_names[row]:
                return
            self._fit_reading_page = row == self.reading_index
            self.pages.setCurrentIndex(row)
            self.page_heading.setText(self.page_names[row])
            if self._page_widths.get(row) != self.pages.width() or self._fit_reading_page:
                self.schedule_page_reflow(force=False)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        super().resizeEvent(event)
        size = event.size()
        if self._work_area is not None:
            size = size.boundedTo(self.maximumSize())
        self._layout_footer(size)
        self.guide.fit_height(size.height())
        if event.oldSize().width() != size.width() or (event.oldSize().height() < 350) != (size.height() < 350):
            self._layout_categories(size)
            self.schedule_page_reflow()

    def _layout_categories(self, size: QSize) -> None:
        width = size.width()
        # The sidebar grows with the UI font. Switch to the picker before
        # the remaining column forces a horizontal scrollbar on large text.
        compact = width < max(620, self.navigation.width() + 68 + self.fontMetrics().horizontalAdvance("字" * 20))
        # Fit a complete control between the pinned guide and a dirty
        # footer even on a short display with a horizontal scrollbar.
        short = size.height() < 350
        for layout in (self.layout(), self.category_layout, self.workspace_layout):
            layout.setSpacing(2 if short else -1)
        self.footer_actions.parent().setContentsMargins(8, 1 if short else 5, 8, 1 if short else 5)
        # Leave enough room for the widest project action at 24 px when
        # the compact page also needs a vertical scrollbar.
        inset = 5 if width < 420 else 11
        self.layout().setContentsMargins(inset, 1 if short else inset, inset, 1 if short else inset)
        padding = 6 if width < 740 else 14
        if short:
            padding = 0 if compact else padding
            margins = (padding, 0, padding, 0)
        else:
            margins = (0, 2, 0, 2) if compact else (padding, 12, padding, 10)
        self.workspace_layout.setContentsMargins(*margins)
        self.search.setFixedWidth(min(122, max(72, width // 4)) if compact else self.navigation.width())
        self.search.setPlaceholderText("搜索" if width < 480 else "搜索设置")
        if self.category_picker.isHidden() == compact:
            self.category_layout.setDirection(QBoxLayout.Direction.TopToBottom if compact
                                              else QBoxLayout.Direction.LeftToRight)
            self.category_rail.setDirection(QBoxLayout.Direction.LeftToRight if compact
                                            else QBoxLayout.Direction.TopToBottom)
            self.category_picker.setVisible(compact)
            self.navigation.setVisible(not compact)
            self.guide.update_header()
            if self.drafts is not None:
                self.drafts.refresh()

    def _layout_footer(self, size: QSize) -> None:
        # Keep compact captions until the full footer, including margins,
        # fits during the first resize after switching out of compact mode.
        compact_footer = size.height() < 350 or size.width() < 444
        if compact_footer != self._compact_footer:
            self._compact_footer = compact_footer
            self.message.set_compact(compact_footer)
            for button, caption in ((self.settings_preview_button, "变更"), (self.settings_undo_button, "撤销"),
                                    (self.save_button, "保存副本" if self.settings_repair_hash else "保存"),
                                    (self.settings_buttons.button(QDialogButtonBox.StandardButton.Cancel), "取消")):
                button.setText(caption if compact_footer else button.accessibleName())
                button.setStyleSheet("min-height: 26px; padding: 3px 5px;" if compact_footer else "")
            # Qt caches each button group's minimum width until its next
            # layout request. Refresh both before choosing rows or fitting
            # the window so neither transition uses the previous captions.
            for index in range(self.footer_actions.count()):
                self.footer_actions.itemAt(index).widget().updateGeometry()
        actions = self.footer_actions
        margins = (self.layout().contentsMargins(), actions.parent().contentsMargins(),
                   actions.parentWidget().contentsMargins())
        footer_width = size.width() - sum(margin.left() + margin.right() for margin in margins)
        required = sum(actions.itemAt(index).minimumSize().width() for index in range(actions.count()))
        actions.setDirection(QBoxLayout.Direction.LeftToRight if footer_width >= required + actions.spacing()
                             else QBoxLayout.Direction.TopToBottom)

    def schedule_page_reflow(self, *, force=True) -> None:
        # Content changes invalidate the requesting page, even if navigation
        # switches to another page before Qt delivers the queued measurement.
        if force:
            self._page_widths.pop(self.pages.currentIndex(), None)
        self._page_reflow.start(0)

    def _reflow_visible_page(self) -> None:
        if not self.isVisible():
            return
        scroll = self.pages.currentWidget().findChild(QScrollArea)
        body = scroll.widget()
        row, width = self.pages.currentIndex(), self.pages.width()
        if self._page_widths.get(row) != width:
            # A hidden form starts at its size hint. Rebuild wrapped rows only
            # at a new width. Reading height still follows the current viewport.
            self._page_widths[row] = width
            layouts = [layout for widget in (body, *body.findChildren(QWidget))
                       if widget.isVisible() and (layout := widget.layout()) is not None]
            for layout in reversed(layouts):
                layout.invalidate()
            for layout in layouts:
                layout.activate()
        if self._fit_reading_page:
            self._fit_reading_page = False
            if self.height() < min(self.preferred_size[1], self.maximumHeight()):
                return  # Honor a window the user has made shorter.
            viewport = scroll.maximumViewportSize()
            height = body.heightForWidth(viewport.width()) if body.hasHeightForWidth() else body.sizeHint().height()
            chrome = self.height() - viewport.height()
            fitted = min(self.maximumHeight(), height + chrome + 1)
            if fitted > self.height():
                self.resize(self.width(), fitted)


class _CompactSettingsPair(QWidget):
    """Allow related actions to wrap at the width of their captions."""

    def __init__(self, first, second, parent):
        super().__init__(parent)
        actions = ActionRows()
        self.setLayout(actions)
        actions.addWidget(first)
        actions.addWidget(second)
