"""Configure compatible answer endpoints and verify draft settings explicitly."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from ..answer.compatible_service import (
    CompatibleAnswerKeyStore,
    CompatibleAnswerProbe,
)
from ..answer.service_presets import (
    ANSWER_SERVICE_PRESETS,
    ULTRAFAST_ACCESS_NOTE,
    find_answer_preset,
)
from ..answer.service_profile import (
    ANSWER_PROFILE_LIMITS,
    MAX_ADDITIONAL_ANSWER_PROFILES,
    active_answer_profiles,
    is_official_flash,
    normalize_answer_endpoint,
    normalize_answer_profile,
    route_identity,
    screenshot_reasoning_profile,
)
from ..security import DeepSeekKeyStoreError
from .answer_service_options import AnswerServiceOption
from .dialog_geometry import ActionRows, FittedTextView
from .index_setup_controls import SecondsSpinBox, time_fields
from .settings_controls import ServiceKeyEdit, SettingsComboBox, SettingsExplanations, settings_note
from .theme import DESKTOP_COLORS, DESKTOP_PALETTES, _blend, color_contrast, refresh_widget_property

_PROFILE_ERRORS = {
    "ANSWER-SERVICE-PROFILE": "当前凭据与模型不匹配，请重新选择模型。",
    "ANSWER-SERVICE-ENDPOINT": "请输入 HTTPS 接口基址，例如 https://服务地址/v1。",
    "ANSWER-SERVICE-MODEL": "请输入接口使用的完整模型名称。",
    "ANSWER-SERVICE-EFFORT": "请使用接口档位原名。多个可选档位用英文逗号隔开。",
    "ANSWER-SERVICE-TIER": "请填写服务支持的速度档位原名，或留空。",
    "ANSWER-SERVICE-LIMIT": "请填写有效的模型窗口或资料字符数。留空时使用默认额度。",
}

_PROBE_ERRORS = {
    "key_missing": "请先输入或保存此服务的密钥。",
    "key_invalid": "密钥格式无效，请重新核对。",
    "key_read_failed": "无法读取此服务的密钥。",
    "authentication": "服务拒绝当前密钥。",
    "http_401": "服务拒绝当前密钥。",
    "http_403": "当前账户没有权限。",
    "http_404": "找不到接口或模型，请核对地址和模型名称。",
    "http_415": "服务不支持这种输入格式，请核对看图能力。",
    "http_429": "服务暂时限制请求，请稍后重试。",
    "first_content_timeout": "等候首字超时，请核对网络或调整推理档位。",
    "stream_eof": "回答流提前断开，未收到完整结束标记。",
    "invalid_sse_finish_reason": "服务返回的回答未正常结束。",
    "invalid_sse_choices": "流式响应的正文格式不符合要求。",
    "answer_event_after_terminal": "服务在结束后仍返回正文或第二个结束标记。",
    "request_timeout": "服务未在自测时限内返回。",
    "resource_close_unconfirmed": "自测连接尚未确认关闭，请完全退出后重新打开。",
    "probe_bad_ack": "服务未返回符合要求的完整测试结果。",
    "probe_model_mismatch": "接口通，返回模型不同，请核对模型名及服务路由。",
    "": "上次自测未通过，请重新检查。",
}


def probe_speed_status(result: CompatibleAnswerProbe) -> str:
    speed = result.speed_requested
    if not speed:
        return ""
    return f"已确认 {speed}" if result.speed_verified else f"已请求 {speed}，未确认"


def latest_answer_service_check(
    profile: dict[str, str], paths, results, *, slot="answer", image=False,
) -> tuple[str, CompatibleAnswerProbe] | None:
    """Return a check only for the saved profile and the current protected credential."""
    if not profile:
        return None
    store = CompatibleAnswerKeyStore(paths, profile["endpoint"], slot=slot,
                                     credential_source=profile.get("credential_source", ""))
    return results.lookup(profile, store.credential_version(), slot=slot, image=image)


_PRESET_HIGHLIGHT_ROLE = Qt.ItemDataRole.UserRole + 1


class _PresetStatusDelegate(QStyledItemDelegate):
    """Draw semantic text without the generic QSS selection foreground overriding it."""

    def paint(self, painter, option, index):
        ink = index.data(Qt.ItemDataRole.ForegroundRole)
        if not isinstance(ink, QBrush) or not option.state & QStyle.StateFlag.State_Enabled:
            super().paint(painter, option, index)
            return
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        style = item.widget.style()
        text = item.text
        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, item, item.widget)
        inset = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, item, item.widget) + 1
        text_rect.adjust(inset, 0, -inset, 0)
        if item.state & (QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver):
            item.state &= ~(QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver)
            item.backgroundBrush = index.data(_PRESET_HIGHLIGHT_ROLE)
        item.text = ""
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, item, painter, item.widget)
        painter.save()
        painter.setPen(ink.color())
        painter.setFont(item.font)
        # Preserve the result at the end if the screen clips a large-font menu.
        if item.fontMetrics.horizontalAdvance(text) > text_rect.width():
            text = text.replace(" · ", " ")
        clipped = item.fontMetrics.elidedText(text, Qt.TextElideMode.ElideMiddle, text_rect.width())
        painter.drawText(text_rect, int(item.displayAlignment), clipped)
        painter.restore()


class _ModelComboBox(SettingsComboBox):
    """Shorten the closed field on narrow pages without losing the full popup and tooltip."""

    def __init__(self):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(7)
        self.setMinimumWidth(226)

    def showPopup(self):  # noqa: N802 - Qt API
        self.view().setTextElideMode(Qt.TextElideMode.ElideMiddle)
        super().showPopup()

    def initStyleOption(self, option):  # noqa: N802 - Qt API
        super().initStyleOption(option)
        rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxEditField, self,
        )
        width = max(0, rect.width() - 6)
        label = option.currentText
        if option.fontMetrics.horizontalAdvance(label) > width:
            compact = label.replace("deepseek-flash", "Flash").replace("gpt-", "GPT ")
            compact = compact.replace(" · ", " ")
            if option.fontMetrics.horizontalAdvance(compact) > width:
                compact = compact.replace("GPT ", "").replace("-sol", "Sol").replace("Fast", "快")
            option.currentText = option.fontMetrics.elidedText(compact, Qt.TextElideMode.ElideMiddle, width)


class _PresetComboBox(_ModelComboBox):
    opening = Signal()

    def showPopup(self):  # noqa: N802 - Qt API
        self.opening.emit()
        super().showPopup()


class _ProfileEditor(QGroupBox):
    effort_discovered = Signal()
    credential_saved = Signal()

    def __init__(self, routes):
        super().__init__("模型详情", routes)
        self.routes = routes
        self.paths = routes.paths
        self._editable, self._run_probe = routes.editable, routes.run_probe
        self._results = routes.results
        self._shown_results = {}
        self._generation = 0
        self._visible_key_version = None
        self._draft_endpoint = None
        self._image_draft_endpoint = None
        self.enabled = routes.expand
        self.hide()
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.endpoint = QLineEdit()
        self.endpoint.setMinimumWidth(190)
        self.endpoint.setObjectName("answerServiceEndpoint")
        self.endpoint.setPlaceholderText("https://服务地址/v1")
        self.endpoint.setMaxLength(320)
        self.model = QLineEdit()
        self.model.setMinimumWidth(190)
        self.model.setObjectName("answerServiceModel")
        self.model.setMaxLength(160)
        self.effort = AnswerServiceOption("", "服务默认", parent=self)
        self.effort.setObjectName("answerServiceEffort")
        self.effort_options = QLineEdit("", self)
        self.effort_options.setObjectName("answerServiceEffortOptions")
        self.effort_options.setMaxLength(320)
        self.effort_options.setPlaceholderText("low,high")
        self.effort_options.setToolTip("按服务文档从低到高填写实际档位名称，用英文逗号隔开，如 low,medium,high,ultra。")
        self.service_tier = AnswerServiceOption("", "服务默认", parent=self)
        self.service_tier.setObjectName("answerServiceTier")
        self._manual_speed_note = settings_note(ULTRAFAST_ACCESS_NOTE, self)
        self.window_tokens = QLineEdit("")
        self.window_tokens.setObjectName("answerServiceWindowTokens")
        self.window_tokens.setPlaceholderText("默认 (token)")
        self.window_tokens.setMaxLength(7)
        self.window_tokens.setToolTip("按服务文档填写模型的总上下文上限。全包选材会按此值预留本题、历史和回答空间。")
        self.material_characters = QLineEdit("")
        self.material_characters.setObjectName("answerServiceMaterialCharacters")
        self.material_characters.setPlaceholderText(
            f"默认 {ANSWER_PROFILE_LIMITS['material_max_characters'][1]:,}")
        for field in (self.window_tokens, self.material_characters, self.effort_options):
            field.setMinimumWidth(180)
        self.material_characters.setMaxLength(5)
        self.key = ServiceKeyEdit("answerServiceKey", 1024)
        self.key.setToolTip("普通题与截图题共用同一接口基址的密钥。原有两把不同的密钥仍分别保存。")
        self.key_save = QPushButton("保存密钥")
        self.key_save.setObjectName("answerServiceSaveKey")
        self.key_status = QLabel()
        self.key_status.setWordWrap(True)
        key_row = ActionRows(fill_width=True)
        key_row.addWidget(self.key)
        key_row.addWidget(self.key_save)
        key_row.addWidget(self.key_status)
        self.status = FittedTextView()
        self.status.setObjectName("answerServiceResult")
        self.status.setAccessibleName("模型自测结果")
        self.status.setFrameShape(QFrame.Shape.NoFrame)
        self.status.setStyleSheet("background: transparent;")
        self.status.setTabChangesFocus(True)
        self.status.document().setDocumentMargin(0)
        self.status.setText("尚未测试")
        self.test_text = QPushButton("仅测此模型文字")
        self.test_text.setObjectName("answerServiceTestText")
        self.test_image = QPushButton("仅测此模型看图")
        self.test_image.setObjectName("answerServiceTestImage")
        tests = ActionRows(fill_width=True)
        tests.addWidget(self.test_text)
        tests.addWidget(self.test_image)
        self._add_model_presets(form)
        form.addRow("接口基址", self.endpoint)
        form.addRow("模型名称", self.model)
        form.addRow("常用思考档位", self.effort)
        form.addRow("支持的思考档位", self.effort_options)
        form.addRow("速度档位", self.service_tier)
        form.addRow(self._manual_speed_note)
        form.addRow("模型上下文窗口", self.window_tokens)
        form.addRow("本地资料字符上限", self.material_characters)
        form.addRow("服务密钥", key_row)
        self.image_key = ServiceKeyEdit("screenshotServiceKey", 1024)
        self.image_save = QPushButton("保存截图密钥")
        self.image_save.setObjectName("screenshotServiceSaveKey")
        self.image_status = QLabel()
        self.image_status.setWordWrap(True)
        self.image_row = ActionRows(fill_width=True)
        for field in (self.image_key, self.image_save, self.image_status):
            self.image_row.addWidget(field)
        form.addRow("独立截图密钥", self.image_row)
        self.image_label = form.labelForField(self.image_row)
        self.image_label.setBuddy(self.image_key)
        self.image_save.clicked.connect(lambda: self._save_key(image=True))
        self.image_key.textChanged.connect(self._key_changed)
        form.addRow(SettingsExplanations(self, "answerServiceKeyHelp", (
            ("密钥仅存本机", "普通题与截图题同址共用密钥，标为独立时分别保存。"),
        )))
        self.key_label = form.labelForField(key_row)
        self.key_label.setBuddy(self.key)
        form.addRow(tests)
        form.addRow(self.status)
        self.endpoint.textChanged.connect(self._endpoint_changed)
        self.endpoint.textChanged.connect(self._invalidate_options)
        self.endpoint.textChanged.connect(self._sync_model_preset)
        self.endpoint.editingFinished.connect(self._show_key_status)
        self.model.textChanged.connect(self._check_key_destination)
        self.model.textChanged.connect(self._invalidate_options)
        self.model.textChanged.connect(self._sync_model_preset)
        self.effort.currentTextChanged.connect(self._invalidate)
        self.effort_options.textChanged.connect(self._invalidate_options)
        self.service_tier.currentTextChanged.connect(self._invalidate)
        self.service_tier.currentTextChanged.connect(self._refresh_manual_speed_note)
        self.window_tokens.textChanged.connect(self._invalidate)
        self.material_characters.textChanged.connect(self._invalidate)
        self.key.textChanged.connect(self._key_changed)
        self.key_save.clicked.connect(lambda: self._save_key())
        self.test_text.clicked.connect(lambda: self._probe(image=False))
        self.test_image.clicked.connect(lambda: self._probe(image=True))

    def load(self, profile):
        # Route changes must not leave a previous endpoint's response or key in this form.
        self._invalidate()
        self.key.setText("")
        self.image_key.setText("")
        self.endpoint.setText(profile.get("endpoint", ""))
        self.model.setText(profile.get("model", ""))
        self._sync_model_preset()
        self.effort_options.setText(profile.get("reasoning_efforts", ""))
        self.effort.set_value(profile.get("reasoning_effort", ""))
        self.service_tier.set_value(profile.get("service_tier", ""))
        self.window_tokens.setText(str(profile.get("context_window_tokens", "")))
        self.material_characters.setText(str(profile.get("material_max_characters", "")))
        self._refresh_preset_status()
        self.restore_results()

    def restore_results(self):
        self._show_key_status()
        self._invalidate()
        if self.has_key_draft():
            return
        for image in (False, True):
            try:
                tested, slot = self.routes.test_profile(self.profile(), image)
            except ValueError:
                continue
            check = latest_answer_service_check(tested, self.paths, self._results, slot=slot, image=image)
            if check is not None:
                self._show_result(image, check[1], check[0])

    def _add_model_presets(self, form):
        self.preset = _PresetComboBox()
        self.preset.setObjectName("answerServicePreset")
        self.preset.setItemDelegate(_PresetStatusDelegate(self.preset))
        self.preset.addItem("手动配置")
        for item in ANSWER_SERVICE_PRESETS:
            self.preset.addItem(item.label, item.model)
        self.preset_note = settings_note("", self)
        self.preset_note.setObjectName("answerServicePresetNote")
        form.addRow("模型预设", self.preset)
        form.addRow(self.preset_note)
        self.preset.activated.connect(self._apply_model_preset)
        self.preset.opening.connect(self._refresh_preset_status)

    def _refresh_preset_status(self, *, current_only=False):
        colors = DESKTOP_PALETTES.get(self.routes.current_settings().desktop_color_scheme, DESKTOP_COLORS)
        # A softer selected row preserves contrast for all three status inks.
        highlight = colors["surface_muted"]
        endpoints = {}
        current_endpoint = self._canonical_endpoint() or self.endpoint.text()
        current_model = self.model.text().strip()
        active = {_identity(item): item for item in self.routes.models}
        names = {"success": "文字自测通过", "danger": "文字自测未通过", "warning": "文字尚未自测"}
        font = QFont()
        font.setBold(True)
        current_index = self.preset.currentIndex()
        for row, preset in enumerate(ANSWER_SERVICE_PRESETS, 1):
            if current_only and row != current_index:
                continue
            endpoint = current_endpoint if preset.matches_endpoint(current_endpoint) else preset.endpoint
            # Workspace-specific bases and official aliases have no single default URL.
            if ((endpoint, preset.model) not in active
                    and not (current_endpoint and preset.matches_endpoint(current_endpoint))):
                endpoint = next((url for url, name in active if name == preset.model and url
                                 and preset.matches_endpoint(url)), endpoint)
            selected = active.get((endpoint, preset.model))
            source = selected.get("credential_source", "") if selected else ""
            version = None
            if endpoint:
                try:
                    endpoint = normalize_answer_endpoint(endpoint)
                    key = endpoint, source
                    if key not in endpoints:
                        # Resolve the file once per account, without decrypting a key to open a menu.
                        endpoints[key] = self._key_store(endpoint, source=source).credential_version()
                    version = endpoints[key]
                except ValueError:
                    pass
            configured = version is not None
            report = None
            if configured:
                item_is_current = (current_model == preset.model and preset.matches_endpoint(current_endpoint))
                if not (item_is_current and self.key.text().strip()):
                    try:
                        # A check attests one profile, including effort, speed, and limits.
                        # Editing a different model must not change that identity.
                        profile = self.profile() if item_is_current else normalize_answer_profile(selected or {
                            "endpoint": endpoint, "model": preset.model,
                            "reasoning_efforts": ",".join(preset.reasoning_efforts),
                        })
                        if profile:
                            saved = self._results.lookup(profile, version, slot="answer", image=False)
                            report = saved[1] if saved else None
                    except ValueError:
                        pass
            state = ("success" if report.succeeded else "danger") if report else "warning"
            label = f"{preset.label} · 已存密钥" if configured else preset.label
            if configured:
                description = names[state] + "，看图请单独自测"
                if report and report.echo_differs:
                    state = "warning" if report.succeeded else "danger"
                    label += " · 返回模型不同"
                    description = _PROBE_ERRORS["probe_model_mismatch"]
                elif report:
                    label += " · 文字通过" if report.succeeded else " · 文字失败"
                ink = next((tone for step in range(21)
                            if all(color_contrast((tone := _blend(colors[state], colors["text"], step / 20)),
                                                  background) >= 4.5
                                   for background in (colors["surface"], highlight))), colors["text"])
                brush = QBrush(QColor(ink))
                selection = QBrush(QColor(highlight))
            else:
                description = "尚未配置密钥"
                brush = selection = None
            if self.preset.itemText(row) != label:
                self.preset.setItemText(row, label)
            self.preset.setItemData(row, f"{label}。{description}。{preset.capability_hint}", Qt.ItemDataRole.ToolTipRole)
            self.preset.setItemData(row, f"{label}。{description}", Qt.ItemDataRole.AccessibleTextRole)
            self.preset.setItemData(row, brush, Qt.ItemDataRole.ForegroundRole)
            self.preset.setItemData(row, font if configured else None, Qt.ItemDataRole.FontRole)
            self.preset.setItemData(row, selection, _PRESET_HIGHLIGHT_ROLE)

    def _sync_model_preset(self):
        preset = find_answer_preset({"endpoint": self._canonical_endpoint() or self.endpoint.text(),
                                     "model": self.model.text()})
        self.preset.setCurrentIndex(self.preset.findData(preset.model) if preset else 0)
        self._show_model_preset(preset)

    def _show_model_preset(self, preset, *, manual=False):
        self.endpoint.setPlaceholderText(preset.endpoint_example if preset and preset.endpoint_example
                                         else "https://服务地址/v1")
        self.preset_note.setText(preset.note if preset else "")
        self.preset.setToolTip(preset.capability_hint if preset else "手动配置的可选档位以接口文档为准。")
        self.preset_note.setVisible(bool(preset and preset.note))
        if not preset and not manual and not self.effort.isEditable():
            # Let a manually entered endpoint define its own options.
            self.effort.set_value("")
            self.service_tier.set_value("")
            self.effort_options.clear()
        self.effort.set_options(preset.effort_options if preset else None)
        if not self.effort.isEditable():
            self.effort.setItemText(0, "默认关闭思考" if is_official_flash(self.draft_profile()) else "由服务决定")
        self.service_tier.set_options(preset.service_tiers if preset else None)
        self.layout().setRowVisible(self.effort, not preset or bool(preset.reasoning_efforts))
        self.layout().setRowVisible(self.effort_options, not preset)
        self.layout().setRowVisible(self.service_tier, not preset or bool(preset.service_tiers))
        self._invalidate_options()
        self._refresh_manual_speed_note()

    def _refresh_manual_speed_note(self):
        self._manual_speed_note.setVisible(
            self.service_tier.isEditable()
            and self.service_tier.value().lower() == "ultrafast"
        )

    def _apply_model_preset(self, index):
        if not self._editable():
            self._sync_model_preset()
            return
        if not index:
            self._show_model_preset(None, manual=True)
            return
        preset = ANSWER_SERVICE_PRESETS[index - 1]
        endpoint = self.endpoint.text()
        if not preset.matches_endpoint(self._canonical_endpoint() or endpoint):
            self.endpoint.setText(preset.endpoint)
        changed = self.model.text().strip() != preset.model or endpoint != self.endpoint.text()
        if changed:
            self.window_tokens.clear()
            self.effort.set_value("")
            self.service_tier.set_value("")
        self.model.setText(preset.model)
        if not changed:
            # A return from manual mode to the same endpoint and model emits
            # no textChanged. Rebind the catalog controls explicitly.
            self._sync_model_preset()
        if changed:
            self.effort_options.setText(",".join(preset.reasoning_efforts))
            if is_official_flash(self.draft_profile()):
                self.effort.set_value("none")
        self._show_key_status()

    def profile(self) -> dict[str, str]:
        return normalize_answer_profile(self.draft_profile())

    def draft_profile(self) -> dict[str, str]:
        """Read the incomplete form for preview, excluding the separately saved key."""
        profile = {
            "endpoint": self.endpoint.text(), "model": self.model.text(),
            "reasoning_effort": self.effort.value(),
            "reasoning_efforts": self.effort_options.text().strip(),
            "service_tier": self.service_tier.value(),
            "context_window_tokens": self.window_tokens.text().strip(),
            "material_max_characters": self.material_characters.text().strip(),
        }
        if source := self._source():
            profile["credential_source"] = source
        return profile

    def _source(self):
        original = self.routes._originals[self.routes._editing]
        if _identity(original) == (self._canonical_endpoint(), self.model.text().strip()):
            return original.get("credential_source", "")
        return ""

    def _invalidate(self):
        self._generation += 1
        self._shown_results.clear()
        refresh_widget_property(self.status, "state", "")
        self.status.setText("需要核对当前配置")

    def _invalidate_options(self):
        if self.effort.isEditable():
            value = self.effort.value()
            previous_signal_state = self.effort.blockSignals(True)
            self.effort.clear()
            declared = (name.strip() for name in self.effort_options.text().split(","))
            self.effort.addItems(list(dict.fromkeys(name for name in declared if 0 < len(name) <= 32)))
            self.effort.set_value(value)
            self.effort.blockSignals(previous_signal_state)
        self._invalidate()

    def _key_store(self, endpoint=None, *, slot="answer", source=None):
        if source is None:
            source = self._source() if slot == "answer" else ""
        return CompatibleAnswerKeyStore(
            self.paths, endpoint or normalize_answer_endpoint(self.endpoint.text()), slot=slot,
            credential_source=source,
        )

    def _canonical_endpoint(self):
        try:
            return normalize_answer_endpoint(self.endpoint.text())
        except ValueError:
            return None

    def has_key_draft(self):
        return bool(self.key.text().strip() or self.image_key.text().strip())

    def _key_changed(self):
        endpoint = (self._canonical_endpoint(), self._source())
        had_key_draft = self._draft_endpoint is not None
        self._draft_endpoint = endpoint if self.key.text().strip() else None
        self._image_draft_endpoint = endpoint if self.image_key.text().strip() else None
        self._invalidate()
        if not self.routes._loading and had_key_draft != (self._draft_endpoint is not None):
            self._refresh_preset_status(current_only=True)

    def _endpoint_changed(self):
        self.key_status.clear()
        self.image_status.clear()
        self._check_key_destination()
        self.layout().setRowVisible(self.image_row, False)

    def _check_key_destination(self):
        # Recheck at save and dispatch as well, even after a signal-blocked edit.
        target = (self._canonical_endpoint(), self._source())
        if ((self.key.text().strip() and self._draft_endpoint != target)
                or (self.image_key.text().strip() and self._image_draft_endpoint != target)):
            self.key.setText("")
            self.image_key.setText("")
            self.key_status.setText("地址已变更，请重新输入密钥")
            return False
        return True

    def _show_key_status(self):
        independent = False
        version = None
        try:
            store = self._key_store()
            configured = store.configured()
            independent = store.independent()
            version = store.credential_version() if configured else None
            self.key_status.setText(("已保存 · 独立" if independent else "已保存") if configured else "未保存")
        except ValueError:
            self.key_status.setText("待填写地址")
        except DeepSeekKeyStoreError:
            self.key_status.setText("读取失败")
        self.layout().setRowVisible(self.image_row, independent or bool(self.image_key.text()))
        if independent:
            self.image_status.setText("已保存 · 独立")
        if self._visible_key_version != version:
            self._visible_key_version = version
            self._invalidate()

    def _save_key(self, *, image=False):
        if not self._editable():
            self.status.setText("请在待开始时修改密钥。")
            return
        if not self._check_key_destination():
            return
        edit, status = (self.image_key, self.image_status) if image else (self.key, self.key_status)
        key = edit.text().strip()
        if not key:
            status.setText("请输入密钥")
            return
        try:
            store = self._key_store(slot="screenshot" if image else "answer")
            if image and not store.independent():
                status.setText("独立配置已变化，请重新查看")
                return
            store.write(key)
        except ValueError:
            self.status.setText(_PROFILE_ERRORS["ANSWER-SERVICE-ENDPOINT"])
            return
        except DeepSeekKeyStoreError:
            status.setText("保存失败")
            return
        edit.setText("")
        status.setText("已保存")
        self._show_key_status()
        self._invalidate()
        self._refresh_preset_status()
        self.credential_saved.emit()

    def _probe(self, *, image: bool):
        if not self._editable():
            self.status.setText("请在待开始时运行自测。")
            return
        if not self._check_key_destination():
            return
        try:
            profile, slot = self.routes.test_profile(self.profile(), image)
            store = self._key_store(profile["endpoint"], slot=slot, source=profile.get("credential_source", ""))
            independent = slot == "screenshot" and store.independent()
            draft_key = (self.image_key if independent else self.key).text().strip()
            version = None if draft_key else store.credential_version()
            key = draft_key or store.read()
        except ValueError as error:
            self.status.setText(_PROFILE_ERRORS[str(error)])
            return
        except DeepSeekKeyStoreError:
            self.status.setText("无法读取已保存的密钥。")
            return
        if not key:
            self.status.setText(_PROBE_ERRORS["key_missing"])
            return
        generation = self._generation
        using_draft_key = bool(draft_key)

        def show_result(result):
            if self._generation != generation:
                return
            if not isinstance(result, CompatibleAnswerProbe):
                self.status.setText(str(result))
                return
            if version is not None and version != store.credential_version():
                self._invalidate()
                self._refresh_preset_status()
                return
            checked = datetime.now().strftime("%m-%d %H:%M:%S")
            if version is not None:
                self._results.record(profile, version, checked, result, slot=slot, image=image)
            self._show_result(image, result, checked, key_draft=using_draft_key)
            self._refresh_preset_status()

        self._run_probe(profile, key, image, self.status, show_result)

    def _show_result(self, image: bool, result: CompatibleAnswerProbe, checked: str, *, key_draft=False):
        kind = "看图" if image else "文字"
        if key_draft:
            checked += " · 未保存密钥"
        differs = result.echo_differs
        if result.succeeded:
            state = "warning" if differs else "success"
            outcome = "接口通，返回模型不同" if differs else "自测通过"
            text = f"{checked} · {kind}{outcome} · 配置 {result.configured_model}"
            if result.reported_model:
                text += f" · 返回 {result.reported_model}"
            elif result.elapsed_ms is not None:
                text += " · 服务未回显模型，身份未确认"
            if result.first_content_ms is not None and result.elapsed_ms is not None:
                text += f" · 首字 {result.first_content_ms} ms · 完整接收 {result.elapsed_ms} ms"
            if speed := probe_speed_status(result):
                text += f" · {speed}"
            if result.reasoning_effort:
                text += (f" · 已报告档位 {result.reasoning_effort}" if result.reasoning_reported
                         else f" · 请求档位 {result.reasoning_effort}，服务未报告实际档位或未确认该请求")
                if (not image and result.reasoning_reported and self.effort.isEditable()
                        and self.effort.findText(result.reasoning_effort) < 0):
                    previous_signal_state = self.effort.blockSignals(True)
                    self.effort.addItem(result.reasoning_effort)
                    self.effort.setCurrentIndex(self.effort.count() - 1)
                    self.effort.blockSignals(previous_signal_state)
                    self.effort_discovered.emit()
        else:
            error = _PROBE_ERRORS.get(result.error_code, "请核对地址、密钥与模型权限。")
            text = f"{checked} · {kind}自测未通过 · {result.configured_model} · {error}"
            if differs and result.reported_model:
                text += f" · 返回 {result.reported_model}"
            state = "danger"
        self._shown_results[image] = text, state
        self.status.setText("\n".join(line for line, _ in self._shown_results.values()))
        states = {severity for _, severity in self._shown_results.values()}
        refresh_widget_property(self.status, "state", "danger" if "danger" in states
                                else "warning" if "warning" in states else "success")



def _identity(profile):
    return profile.get("endpoint"), profile.get("model")


def _caption(profile):
    model = profile.get("model", "").strip() or "待填写模型"
    effort = profile.get("reasoning_effort")
    if is_official_flash(profile):
        effort = {"none": "关闭思考", "low": "思考低", "high": "思考高", "max": "思考最高"}.get(effort, "关闭思考")
    tier = profile.get("service_tier")
    return " · ".join(part for part in (model, effort, "Fast" if tier == "priority" else tier) if part)


def _role_suffixes(profiles):
    """Disambiguate repeated model IDs without exposing an invalid endpoint draft."""
    counts = Counter(item.get("model", "").strip() for item in profiles)
    suffixes = []
    for item in profiles:
        if counts[item.get("model", "").strip()] == 1:
            suffixes.append("")
            continue
        try:
            endpoint = normalize_answer_endpoint(item.get("endpoint", ""))
            suffixes.append(urlsplit(endpoint).netloc)
        except ValueError:
            suffixes.append("地址待核对")
    # Separate gateways on the same domain may select different deployments.
    repeats = Counter((item.get("model"), host) for item, host in zip(profiles, suffixes, strict=True))
    return [f"{host} #{i}" if host and repeats[item.get("model"), host] > 1 else host
            for i, (item, host) in enumerate(zip(profiles, suffixes, strict=True), 1)]


def _image_summary(profile, suffix):
    try:
        _, model = route_identity(profile)
    except ValueError:
        return "截图预览 · 请补全模型配置"
    preset = find_answer_preset(profile)
    effort = profile.get("reasoning_effort", "")
    speed = profile.get("service_tier", "")
    if is_official_flash(profile):
        effort = {"low": "低", "high": "高", "max": "最高"}.get(effort, "关闭")
    elif preset:
        effort = {"none": "关闭", "enabled": "开启"}.get(effort, effort)
    if preset:
        speed = {key: label for label, key in preset.service_tiers}.get(speed, speed)
    elif speed == "priority":
        speed = "Fast"
    if suffix:
        model = f"{model} · {suffix}"
    return f"截图预览 · {model} · 思考 {effort or '服务默认'} · 速度 {speed or '服务默认'}"


class _ServiceRoutes(QGroupBox):
    """One list of models. Role selectors reference entries, never copies of credentials."""

    changed = Signal()

    def __init__(self, current_settings, paths, editable, save_profiles, run_probe, results):
        super().__init__("答题模型")
        self._project_preview = None
        self.current_settings = lambda: self._project_preview or current_settings()
        self.paths = paths
        self.editable, self.save_profiles = editable, save_profiles
        self.run_probe, self.results = run_probe, results
        self.editor = None
        self._loading = False
        initial = current_settings()
        self._implicit_primary = initial.deepseek_model, initial.deepseek_answer_thinking_mode
        self.models = active_answer_profiles(initial)
        self._originals = list(self.models)
        self._editing = 0
        self._primary, self._backup, self._image = self._saved_roles(current_settings())
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        def combo(name):
            choice = _ModelComboBox()
            choice.setObjectName("answerService" + name)
            return choice

        self.primary, self.backup, self.image, self.editing = map(combo, ("Primary", "Backup", "Screenshot", "Editing"))
        for label, choice in (("1 首选", self.primary), ("2 待命", self.backup), ("截图使用", self.image)):
            form.addRow(label, choice)
        self.image_dialog = None
        self.image_preview = FittedTextView()
        self.image_preview.setObjectName("answerServiceImagePreview")
        self.image_preview.setAccessibleName("截图模型、思考和速度预览")
        self.image_preview.setFrameShape(QFrame.Shape.NoFrame)
        self.image_preview.setStyleSheet("background: transparent; border: none;")
        self.image_preview.document().setDocumentMargin(0)
        self.image_preview.setTabChangesFocus(True)
        form.addRow(self.image_preview)
        self.wait = SecondsSpinBox("普通题首字超时", current_settings().answer_failover_seconds)
        self.wait.setToolTip("从发出请求到首个可见正文字。思考内容不算正文，与语音自动提交等待无关。")
        self.wait.setObjectName("answerFailoverSeconds")
        self.save = QPushButton("保存答题服务配置")
        self.save.setObjectName("saveAnswerServiceProfiles")
        self.delay_row = QWidget()
        self.delay_row.setLayout(time_fields(self.wait, reset=self.save))
        form.addRow(self.delay_row)
        self.note = settings_note("")
        form.addRow(self.note)
        self.key_warning = QLabel()
        self.key_warning.setObjectName("answerServiceBackupKeyStatus")
        self.key_warning.setWordWrap(True)
        self.key_warning.setTextFormat(Qt.TextFormat.PlainText)
        self.key_warning.setProperty("state", "warning")
        form.addRow(self.key_warning)
        self.expand = QCheckBox("编辑模型")
        self.expand.setObjectName("answerServiceEnabled")
        self.add = QPushButton("新增模型")
        self.add.setObjectName("addAnswerService")
        self.remove = QPushButton("从列表移除")
        self.remove.setObjectName("removeAnswerService")
        actions = ActionRows(fill_width=True)
        for widget in (self.expand, self.add, self.remove):
            actions.addWidget(widget)
        form.addRow(actions)
        self.route = QLabel()
        self.route.setObjectName("answerServiceRoute")
        self.status = QLabel()
        self.status.setObjectName("answerServiceSaveStatus")
        for label in self.route, self.status:
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            form.addRow(label)
            label.hide()
        form.addRow("正在编辑", self.editing)
        form.setRowVisible(self.editing, False)
        self.remove.hide()
        self._update_choices()
        self.primary.currentIndexChanged.connect(self._choose_role)
        self.backup.currentIndexChanged.connect(self._choose_role)
        self.image.currentIndexChanged.connect(self._choose_role)
        self.editing.currentIndexChanged.connect(self._switch)
        self.add.clicked.connect(self._add)
        self.remove.clicked.connect(self._remove)
        self.expand.toggled.connect(self._expand)
        self.save.clicked.connect(self._save)
        self.wait.valueChanged.connect(self._refresh)
        self._refresh()

    def has_route_draft(self):
        return self.dirty() or bool(self.editor and self.editor.has_key_draft())

    def preview_project(self, pending):
        if self._project_preview == pending or self.has_route_draft():
            return
        editing = _identity(self.models[self._editing])
        self._project_preview = pending
        settings = self.current_settings()
        self._implicit_primary = settings.deepseek_model, settings.deepseek_answer_thinking_mode
        self.models = active_answer_profiles(settings)
        self._originals = list(self.models)
        self._editing = next((i for i, item in enumerate(self.models) if _identity(item) == editing), 0)
        self._primary, self._backup, self._image = self._saved_roles(settings)
        self.setEnabled(pending is None)
        if self.editor:
            self.editor.setEnabled(pending is None)
            self._load()
        else:
            self._update_choices()
            self._refresh()
        if pending:
            self._message("模型顺序和思考强度将在保存项目后生效。")

    @staticmethod
    def _saved_roles(settings):
        identities = [_identity(item) for item in active_answer_profiles(settings)]

        def selected(profile):
            return identities.index(_identity(normalize_answer_profile(profile))) if profile else -1

        return 0, selected(settings.backup_answer_provider_profile), selected(settings.screenshot_answer_provider_profile)

    def _message(self, text):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def image_model(self):
        return self.models[self._image if self._image >= 0 else self._primary]

    def mount_image_options(self, dialog, rollback=None):
        if rollback is not None:
            # The settings dialog owns these controls and tracks them across mount attempts.
            options = dialog.screenshot_options
            original = options.parentWidget().layout()
            index = original.indexOf(options)
            visible = not options.isHidden()

            def restore():
                self.image_dialog = None
                dialog.screenshot_routes = None
                if original.indexOf(options) < 0:
                    original.insertWidget(index, options)
                options.setVisible(visible)

            rollback.callback(restore)
        self.image_dialog = dialog
        dialog.screenshot_routes = self
        form = self.layout()
        form.insertRow(form.getWidgetPosition(self.image)[0] + 1, dialog.screenshot_options)
        dialog.screenshot_options.show()
        self._update_choices()
        for signal in (dialog.screenshot_follow_answer_options.toggled,
                       dialog.screenshot_native_effort.currentIndexChanged,
                       dialog.screenshot_custom_effort.currentTextChanged,
                       dialog.screenshot_service_tier.currentTextChanged):
            connection = signal.connect(self._image_options_changed)
            if rollback is not None:
                rollback.callback(QObject.disconnect, connection)

    def _image_options_changed(self):
        if getattr(self, "_syncing_options", False):
            return
        self._update_choices()
        self._refresh()
        if self.editor:
            self.editor.restore_results()

    def _update_choices(self):
        if self.image_dialog:
            self._syncing_options = True
            try:
                self.image_dialog.refresh_screenshot_reasoning()
            finally:
                self._syncing_options = False
        suffixes = _role_suffixes(self.models)
        captions = [_caption(profile) for profile in self.models]
        projected = [self._project_image(profile) for profile in self.models]
        image_captions = [_caption(profile) for profile in projected]
        image_index = self._image if self._image >= 0 else self._primary
        preview = _image_summary(projected[image_index], suffixes[image_index])
        if self._image < 0 and self._backup >= 0:
            preview += "。普通题切至待命时，截图仍用设置中的首选。"
        if self.image_preview.toPlainText() != preview:
            self.image_preview.setText(preview)
        for combo, current, placeholder in (
            (self.primary, self._primary, ""), (self.backup, self._backup, "不启用待命"),
            (self.image, self._image, "跟随设置中的首选"), (self.editing, self._editing, ""),
        ):
            with QSignalBlocker(combo):
                offset = int(bool(placeholder))
                # Preserve keyboard focus and the popup while the draft changes.
                if combo.count() != len(self.models) + offset:
                    combo.clear()
                    if placeholder:
                        combo.addItem(placeholder, -1)
                    for index in range(len(self.models)):
                        combo.addItem("", index)
                for index, profile in enumerate(self.models):
                    row = index + offset
                    caption = (image_captions if combo is self.image else captions)[index]
                    if suffixes[index]:
                        caption += f" · {suffixes[index]}"
                    if combo.itemText(row) != caption:
                        combo.setItemText(row, caption)
                    try:
                        host = urlsplit(normalize_answer_endpoint(profile.get("endpoint", ""))).netloc
                    except ValueError:
                        host = "地址待核对"
                    combo.setItemData(row, host, Qt.ItemDataRole.ToolTipRole)
                combo.setCurrentIndex(combo.findData(current))
                combo.setToolTip(combo.currentText())
        self.backup.setEnabled(len(self.models) > 1)
        self.add.setEnabled(len(self.models) < MAX_ADDITIONAL_ANSWER_PROFILES + 2)
        self.remove.setEnabled(self._editing != self._primary)
        self.remove.setToolTip("请先选择其他首选模型。" if self._editing == self._primary
                               else "从当前列表移除，" + self._removal_effect())
        self._backup_key_status()
        self.delay_row.layout().itemAt(0).widget().setEnabled(self._backup >= 0)
        self.note.setText("发出请求后，首字超时或首选失败即切待命，两路可能计费。思考内容不算首字，正文开始后不再切换。"
                          if self._backup >= 0 else "未启用待命。选择待命模型后可设置普通题首字超时。")

    def _backup_key_status(self):
        message = ""
        if self._backup >= 0:
            try:
                backup = self.models[self._backup]
                store = CompatibleAnswerKeyStore(self.paths, backup.get("endpoint", ""),
                                                 credential_source=backup.get("credential_source", ""))
                if store.credential_version() is None:
                    message = "待命模型尚未保存密钥，不会自动切换。请到「编辑模型」保存密钥。"
            except ValueError:
                message = "请填写待命模型的接口基址。"
        self.key_warning.setText(message)
        self.key_warning.setVisible(bool(message))

    def _choose_role(self):
        primary, backup = self.primary.currentData(), self.backup.currentData()
        if primary == backup:
            if self._primary == primary:
                primary = self._backup
                if primary < 0:
                    self._message("请将另一个模型设为待命。")
                    self._update_choices()
                    return
            else:
                backup = self._primary
        self._primary, self._backup, self._image = primary, backup, self.image.currentData()
        self._update_choices()
        self._refresh()
        if self.editor:
            self.editor.restore_results()

    def _keep_key(self):
        if self.editor and self.editor.has_key_draft():
            self._message("请先保存或清空正在填写的密钥，再切换模型。")
            self._update_choices()
            return True
        return False

    def _switch(self):
        row = self.editing.currentData()
        if row != self._editing and not self._keep_key():
            self._editing = row
            self._load()

    def _edit(self, index):
        self.expand.setChecked(True)
        self.editing.setCurrentIndex(self.editing.findData(index))
        return self._editing == index

    def edit_primary(self):
        return self._edit(self._primary)

    def edit_image(self):
        return self._edit(self._image if self._image >= 0 else self._primary)

    def _expand(self, opened):
        self.layout().setRowVisible(self.editing, opened)
        self.remove.setVisible(opened)
        if opened and not self.editor:
            self.editor = _ProfileEditor(self)
            self.editor.setEnabled(self._project_preview is None)
            self.body.insertWidget(1, self.editor)
            e = self.editor
            for signal in (e.endpoint.textChanged, e.model.textChanged, e.effort.currentTextChanged,
                           e.effort_options.textChanged, e.service_tier.currentTextChanged,
                           e.window_tokens.textChanged, e.material_characters.textChanged, e.effort_discovered):
                signal.connect(self._edited)
            e.credential_saved.connect(self._backup_key_status)
            if self.credentials_changed:
                e.credential_saved.connect(self.credentials_changed)
            for edit, label in ((e.key, e.key_label), (e.image_key, e.image_label)):
                if self.drafts is not None:
                    edit.textChanged.connect(lambda _: self.changed.emit())
                    self.drafts.watch(self.draft_row, lambda edit=edit: bool(edit.text().strip()),
                                      edit.textChanged, field="credential_draft", saved=lambda: False, widgets=(edit,))
                else:
                    def mark_key(value, edit=edit, label=label):
                        for widget in (edit, label):
                            refresh_widget_property(widget, "unsaved", bool(value.strip()))
                    edit.textChanged.connect(mark_key)
            self._load()
        elif opened and not self.editor.has_key_draft():
            self.editor.restore_results()
        if not opened:
            self.editor._invalidate()
        self.editor.setVisible(opened)
        if opened:
            QTimer.singleShot(0, self, lambda: self.scroll.ensureWidgetVisible(self.editing, 0, 8))

    def _load(self):
        self._loading = True
        try:
            self.editor.load(self.models[self._editing])
        finally:
            self._loading = False
        self._update_choices()
        self._refresh()

    def _edited(self):
        if self._loading:
            return
        try:
            profile = self.editor.profile()
        except ValueError:
            profile = self.editor.draft_profile()
        if self.models[self._editing] == profile:
            return
        self.models[self._editing] = profile
        # The closed preset also names the last result. Never show an old pass
        # after changing the effort, service tier or model until the menu opens.
        self.editor._refresh_preset_status(current_only=True)
        self._update_choices()
        self._refresh()

    def _add(self):
        if self._keep_key():
            return
        self.models.append({})
        self._originals.append({})
        self._editing = len(self.models) - 1
        if self.editor:
            self._load()
        self.expand.setChecked(True)
        self.editor.preset.setFocus()

    def _removal_effect(self):
        changes = ["保留本机已保存的密钥"]
        if self._editing == self._backup:
            changes.append("停用待命")
        if self._editing == self._image:
            changes.append("截图改为跟随设置中的首选")
        return "，".join(changes) + "。"

    def _remove(self):
        if self._editing == self._primary or self._keep_key():
            return
        effect = self._removal_effect()
        index = self._editing
        self.models.pop(index)
        self._originals.pop(index)

        def shifted(i):
            return -1 if i == index else i - (i > index)

        self._primary = self._editing = shifted(self._primary)
        self._image, self._backup = shifted(self._image), shifted(self._backup)
        self._load()
        self._message("已从列表移除，" + effect)

    def test_profile(self, profile, image):
        if not image:
            return profile, "answer"
        explicit = self._image == self._editing
        selected = self._image_profile() if explicit else profile
        return self._project_image(selected), "screenshot" if explicit else "answer"

    def _project_image(self, profile):
        settings = self.current_settings()
        source = next((item for item in self.models if _identity(item) == _identity(profile)), profile)
        options = settings.screenshot_wire_options
        if self.image_dialog:
            draft = self.image_dialog.screenshot_draft()
            options = {} if draft["screenshot_follow_answer_options"] else {
                key: draft[key] for key in ("screenshot_reasoning_effort", "screenshot_service_tier")
            }
        return screenshot_reasoning_profile(
            profile, source, answer_thinking_mode=settings.deepseek_answer_thinking_mode, **options,
        )

    def _image_profile(self):
        if self._image < 0:
            return {}
        selected = self.models[self._image]
        saved = self.current_settings().screenshot_answer_provider_profile
        # An earlier image-only profile may have a separate context limit.
        if (_identity(saved) == _identity(selected)
                and (self._originals[self._image] == selected
                     or saved.get("credential_source") != selected.get("credential_source"))):
            return saved
        return selected

    def draft_values(self):
        other = [entry for i, entry in enumerate(self.models) if i not in (self._primary, self._backup)]
        return (self.models[self._primary], self._image_profile(),
                self.models[self._backup] if self._backup >= 0 else {}, self.wait.value(), other)

    def _refresh(self):
        self._message("")
        settings = self.current_settings()
        saved = active_answer_profiles(settings)
        values = self.draft_values()
        marks = (
            values[0] != saved[0], values[2] != settings.backup_answer_provider_profile,
            values[1] != settings.screenshot_answer_provider_profile, values[3] != settings.answer_failover_seconds,
        )
        for widget, changed in zip((self.primary, self.backup, self.image, self.wait), marks, strict=True):
            refresh_widget_property(widget, "unsaved", changed)
        dirty = self.dirty()
        options_changed = self.image_dialog and any(
            getattr(settings, name) != value for name, value in self.image_dialog.screenshot_draft().items())
        self.save.setEnabled(self.editable() and bool(dirty or options_changed))
        self.route.setText("修改待保存" if dirty else "")
        self.route.setVisible(dirty)
        refresh_widget_property(self.route, "unsaved", dirty)
        if self.editor:
            original = self._originals[self._editing]
            draft = self.models[self._editing]
            for field, control in (
                ("endpoint", self.editor.endpoint), ("model", self.editor.model),
                ("reasoning_effort", self.editor.effort), ("reasoning_efforts", self.editor.effort_options),
                ("service_tier", self.editor.service_tier), ("context_window_tokens", self.editor.window_tokens),
                ("material_max_characters", self.editor.material_characters),
            ):
                label = self.editor.layout().labelForField(control)
                changed = original.get(field, "") != draft.get(field, "")
                for widget in (label, control):
                    refresh_widget_property(widget, "unsaved", changed)
        self.changed.emit()

    def dirty(self):
        settings = self.current_settings()
        primary, image, backup, wait, other = self.draft_values()
        saved = active_answer_profiles(settings)
        return (primary != saved[0] or image != settings.screenshot_answer_provider_profile
                or backup != settings.backup_answer_provider_profile or wait != settings.answer_failover_seconds
                or other != saved[1 + bool(settings.backup_answer_provider_profile):]
                or self._backup >= 0 and not backup or self._image >= 0 and not image)

    def _save(self):
        if self.editor and self.editor.has_key_draft():
            self._message("请先保存已填写的服务密钥，再保存答题服务配置。")
            return
        # The dedicated save also persists screenshot preferences and can
        # materialize a legacy implicit primary. Neither is in the route tuple.
        baseline = getattr(self.image_dialog, "settings_baseline", None)
        current = self.current_settings()
        fields = ("screenshot_follow_answer_options", "screenshot_reasoning_effort", "screenshot_service_tier")
        if ((not current.answer_provider_profile and self._implicit_primary != (
                current.deepseek_model, current.deepseek_answer_thinking_mode))
                or (baseline is not None and any(
                    getattr(baseline, name) != getattr(current, name) for name in fields))):
            self._message("答题服务已从其他位置更新，请重新打开此页。")
            return
        values = self.draft_values()
        if len(values[-1]) > MAX_ADDITIONAL_ANSWER_PROFILES:
            self._message("除首选和待命外，最多保留 12 个模型。")
            return
        identities = set()
        for i, profile in enumerate(self.models):
            try:
                valid = normalize_answer_profile(profile)
            except ValueError as error:
                self._message(f"第 {i + 1} 个模型 · " + _PROFILE_ERRORS[str(error)])
                return
            if not valid:
                self._message("请先填写新增模型的接口基址和模型名称。")
                return
            if _identity(valid) in identities:
                self._message("同一接口下的同名模型只需配置一次。请移除重复项。")
                return
            identities.add(_identity(valid))
        if values[2] and route_identity(values[0]) == route_identity(values[2]):
            self._message("首选和待命指向同一个模型，请更换待命模型。")
            return

        def result(message):
            if self.draft_values() == values and not self.dirty():
                self._originals = list(self.models)
            self._refresh()
            self._message(message)
            if self.drafts is not None:
                self.drafts.refresh()

        self.save_profiles(*values, lambda: self.draft_values() == values, result)


def add_answer_service_settings(header, body, scroll, current_settings, *,
                                paths, editable, save_profiles, run_probe, results, drafts=None, draft_row=None,
                                credentials_changed=None, image_dialog=None, rollback=None):
    routes = _ServiceRoutes(current_settings, paths, editable, save_profiles, run_probe, results)
    routes.body, routes.scroll = body, scroll
    routes.drafts, routes.draft_row = drafts, draft_row
    routes.credentials_changed = credentials_changed
    body.insertWidget(0, routes)
    if image_dialog is not None:
        routes.mount_image_options(image_dialog, rollback)
    if drafts is not None:
        drafts.watch(draft_row, routes.dirty, routes.changed, field="provider_draft", saved=lambda: False,
                     rollback=rollback)
        if course := getattr(drafts._dialog, "course", None):
            if rollback is not None:
                rollback.callback(setattr, course, "routes", getattr(course, "routes", None))
            course.routes = routes
            routes.changed.connect(lambda: QTimer.singleShot(0, routes, course.refresh_routes))
            course.refresh_routes()
