"""Configure compatible answer endpoints and verify draft settings explicitly."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from ..answer.compatible_service import CompatibleAnswerKeyStore, CompatibleAnswerProbe, model_echo_matches
from ..answer.service_presets import (
    ANSWER_SERVICE_PRESETS,
    ULTRAFAST_ACCESS_NOTE,
    find_answer_preset,
)
from ..answer.service_profile import (
    ANSWER_PROFILE_LIMITS,
    normalize_answer_endpoint,
    normalize_answer_profile,
    official_deepseek_model,
    screenshot_reasoning_profile,
)
from ..security import DeepSeekKeyStoreError
from .answer_service_options import AnswerServiceOption
from .dialog_geometry import ActionRows, FittedTextView
from .settings_controls import ServiceKeyEdit, SettingsComboBox, SettingsExplanations, settings_note
from .theme import DESKTOP_COLORS, DESKTOP_PALETTES, _blend, color_contrast, refresh_widget_property

_PROFILE_ERRORS = {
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
    "probe_model_mismatch": "服务返回了不同的模型，请核对模型名及服务路由。",
    "": "上次自测未通过，请重新检查。",
}


def latest_answer_service_check(
    profile: dict[str, str], paths, results, *, slot="answer", image=False,
) -> tuple[str, CompatibleAnswerProbe] | None:
    """Return a check only for the saved profile and the current protected credential."""
    if not profile:
        return None
    store = CompatibleAnswerKeyStore(paths, profile["endpoint"], slot=slot)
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
        clipped = item.fontMetrics.elidedText(text, item.textElideMode, text_rect.width())
        painter.drawText(text_rect, int(item.displayAlignment), clipped)
        painter.restore()


class _PresetComboBox(SettingsComboBox):
    opening = Signal()

    def showPopup(self):  # noqa: N802 - Qt API
        self.opening.emit()
        super().showPopup()


class _ProfileEditor(QGroupBox):
    effort_discovered = Signal()
    credential_saved = Signal()

    def __init__(self, title, default_label, profile, *, paths, slot, editable, run_probe, results,
                 image_profile, color_scheme, parent):
        super().__init__(title, parent)
        self.paths, self.slot = paths, slot
        self._editable, self._run_probe = editable, run_probe
        self._results, self._image_profile = results, image_profile
        self._color_scheme = color_scheme
        self._shown_results = {}
        self._generation = 0
        self._visible_key_version = None
        self._draft_endpoint = None
        self.enabled = QCheckBox(default_label)
        self.enabled.setObjectName(f"{slot}ServiceEnabled")
        self.enabled.setChecked(bool(profile))
        self.route = QLabel()
        self.route.setObjectName(f"{slot}ServiceRoute")
        self.route.setTextFormat(Qt.TextFormat.PlainText)
        self.route.setWordWrap(True)
        self.route.setMinimumWidth(200)
        self.route.setContentsMargins(6, 0, 0, 0)
        self.hide()

    def build_fields(self, profile):
        """Create this form once. Keep its draft alive across later toggles."""
        slot = self.slot
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.endpoint = QLineEdit(profile.get("endpoint", ""))
        self.endpoint.setObjectName(f"{slot}ServiceEndpoint")
        self.endpoint.setPlaceholderText("https://服务地址/v1")
        self.endpoint.setMaxLength(320)
        self.model = QLineEdit(profile.get("model", ""))
        self.model.setObjectName(f"{slot}ServiceModel")
        self.model.setMaxLength(160)
        self.effort = AnswerServiceOption(
            profile.get("reasoning_effort", ""), "服务默认", parent=self,
        )
        self.effort.setObjectName(f"{slot}ServiceEffort")
        self.effort_options = QLineEdit(profile.get("reasoning_efforts", ""), self)
        self.effort_options.setObjectName(f"{slot}ServiceEffortOptions")
        self.effort_options.setMaxLength(320)
        self.effort_options.setPlaceholderText("low,high")
        self.effort_options.setToolTip("按服务文档从低到高填写实际档位名称，用英文逗号隔开，如 low,medium,high,ultra。")
        self.service_tier = AnswerServiceOption(
            profile.get("service_tier", ""), "服务默认", parent=self,
        )
        self.service_tier.setObjectName(f"{slot}ServiceTier")
        self._manual_speed_note = settings_note(ULTRAFAST_ACCESS_NOTE, self)
        self.window_tokens = QLineEdit(profile.get("context_window_tokens", ""))
        self.window_tokens.setObjectName(f"{slot}ServiceWindowTokens")
        self.window_tokens.setPlaceholderText("默认 (token)")
        self.window_tokens.setMaxLength(7)
        self.window_tokens.setToolTip("按服务文档填写模型的总上下文上限。全包选材会按此值预留本题、历史和回答空间。")
        self.material_characters = QLineEdit(profile.get("material_max_characters", ""))
        self.material_characters.setObjectName(f"{slot}ServiceMaterialCharacters")
        self.material_characters.setPlaceholderText(
            f"默认 {ANSWER_PROFILE_LIMITS['material_max_characters'][1]:,}")
        for field in (self.window_tokens, self.material_characters, self.effort_options):
            field.setMinimumWidth(180)
        self.material_characters.setMaxLength(5)
        self.key = ServiceKeyEdit(f"{slot}ServiceKey", 1024)
        self.key.setToolTip("普通题与截图题共用同一接口基址的密钥。原有两把不同的密钥仍分别保存。")
        self.key_save = QPushButton("保存密钥")
        self.key_save.setObjectName(f"{slot}ServiceSaveKey")
        self.key_status = QLabel()
        self.key_status.setWordWrap(True)
        key_row = ActionRows(fill_width=True)
        key_row.addWidget(self.key)
        key_row.addWidget(self.key_save)
        key_row.addWidget(self.key_status)
        self.status = FittedTextView()
        self.status.setObjectName(f"{slot}ServiceResult")
        self.status.setAccessibleName("模型自测结果")
        self.status.setFrameShape(QFrame.Shape.NoFrame)
        self.status.setStyleSheet("background: transparent;")
        self.status.setTabChangesFocus(True)
        self.status.document().setDocumentMargin(0)
        self.status.setText("尚未测试")
        self.test_text = QPushButton("自测文字")
        self.test_text.setObjectName(f"{slot}ServiceTestText")
        self.test_image = QPushButton("自测看图")
        self.test_image.setObjectName(f"{slot}ServiceTestImage")
        tests = QHBoxLayout()
        if slot == "answer":
            tests.addWidget(self.test_text)
        else:
            self.test_text.hide()
        tests.addWidget(self.test_image)
        self._add_model_presets(form)
        form.addRow("接口基址", self.endpoint)
        form.addRow("模型名称", self.model)
        if slot == "answer":
            form.addRow("常用思考档位", self.effort)
            form.addRow("支持的思考档位", self.effort_options)
            form.addRow("速度档位", self.service_tier)
            form.addRow(self._manual_speed_note)
        else:
            self._manual_speed_note.hide()
            for field in (self.effort, self.effort_options, self.service_tier):
                field.hide()
        form.addRow("模型上下文窗口", self.window_tokens)
        if slot == "answer":
            form.addRow("本地资料字符上限", self.material_characters)
        form.addRow("服务密钥", key_row)
        form.addRow(SettingsExplanations(self, f"{slot}ServiceKeyHelp", (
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
        self.model.textChanged.connect(self._invalidate_options)
        self.model.textChanged.connect(self._sync_model_preset)
        self.effort.currentTextChanged.connect(self._invalidate)
        self.effort_options.textChanged.connect(self._invalidate_options)
        self.service_tier.currentTextChanged.connect(self._invalidate)
        self.service_tier.currentTextChanged.connect(self._refresh_manual_speed_note)
        self.window_tokens.textChanged.connect(self._invalidate)
        self.material_characters.textChanged.connect(self._invalidate)
        self.key.textChanged.connect(self._key_changed)
        self.key_save.clicked.connect(self._save_key)
        self.test_text.clicked.connect(lambda: self._probe(image=False))
        self.test_image.clicked.connect(lambda: self._probe(image=True))
        self._toggle_profile()
        self._sync_model_preset()
        for image in (False, True):
            tested = self._image_profile(profile, self.slot) if image and profile else profile
            check = latest_answer_service_check(tested, self.paths, self._results, slot=slot, image=image)
            if check is not None:
                checked, report = check
                self._show_result(image, report, checked)

    def _add_model_presets(self, form):
        self.preset = _PresetComboBox()
        self.preset.setObjectName(f"{self.slot}ServicePreset")
        self.preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset.setMinimumContentsLength(12)
        self.preset.setItemDelegate(_PresetStatusDelegate(self.preset))
        self.preset.addItem("手动配置")
        for item in ANSWER_SERVICE_PRESETS:
            self.preset.addItem(item.label, item.model)
        self.preset_note = settings_note("", self)
        self.preset_note.setObjectName(f"{self.slot}ServicePresetNote")
        form.addRow("模型预设", self.preset)
        form.addRow(self.preset_note)
        self.preset.activated.connect(self._apply_model_preset)
        self.preset.opening.connect(self._refresh_preset_status)

    def _refresh_preset_status(self):
        colors = DESKTOP_PALETTES.get(self._color_scheme(), DESKTOP_COLORS)
        # A softer selected row preserves contrast for all three status inks.
        highlight = colors["surface_muted"]
        endpoints = {}
        current_endpoint = self._canonical_endpoint() or self.endpoint.text()
        current_model = self.model.text().strip()
        image = self.slot == "screenshot"
        names = {"success": "自测通过", "danger": "自测未通过", "warning": "尚未自测"}
        font = QFont()
        font.setBold(True)
        for row, preset in enumerate(ANSWER_SERVICE_PRESETS, 1):
            endpoint = current_endpoint if preset.matches_endpoint(current_endpoint) else preset.endpoint
            configured = False
            if endpoint:
                try:
                    endpoint = normalize_answer_endpoint(endpoint)
                    if endpoint not in endpoints:
                        endpoints[endpoint] = self._key_store(endpoint).configured()
                    configured = endpoints[endpoint]
                except (ValueError, DeepSeekKeyStoreError):
                    pass
            report = None
            if configured:
                item_is_current = (current_model == preset.model and preset.matches_endpoint(current_endpoint))
                if not (item_is_current and self.key.text().strip()):
                    try:
                        profile = self.profile() if item_is_current else normalize_answer_profile({
                            "endpoint": endpoint, "model": preset.model,
                            "reasoning_efforts": ",".join(preset.reasoning_efforts),
                            "material_max_characters": self.material_characters.text().strip(),
                        })
                        if profile:
                            tested = self._image_profile(profile, self.slot) if image else profile
                            saved = latest_answer_service_check(
                                tested, self.paths, self._results, slot=self.slot, image=image,
                            )
                            report = saved[1] if saved else None
                    except ValueError:
                        pass
            state = ("success" if report.succeeded else "danger") if report else "warning"
            label = f"{preset.label} · 已配置" if configured else preset.label
            self.preset.setItemText(row, label)
            if configured:
                description = f"密钥已保存，{'看图' if image else '文字'}{names[state]}"
                ink = next((tone for step in range(21)
                            if all(color_contrast((tone := _blend(colors[state], colors["text"], step / 20)),
                                                  background) >= 4.5
                                   for background in (colors["surface"], highlight))), colors["text"])
                brush = QBrush(QColor(ink))
                selection = QBrush(QColor(highlight))
            else:
                description = "尚未配置密钥"
                brush = selection = None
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

    def _show_model_preset(self, preset):
        self.endpoint.setPlaceholderText(preset.endpoint_example if preset and preset.endpoint_example
                                         else "https://服务地址/v1")
        self.preset_note.setText(preset.note if preset else "")
        self.preset.setToolTip(preset.capability_hint if preset else "手动配置的可选档位以接口文档为准。")
        self.preset_note.setVisible(bool(preset and preset.note))
        if self.slot == "answer":
            self.effort.set_options(preset.effort_options if preset else None)
            self.service_tier.set_options(preset.service_tiers if preset else None)
            self.layout().setRowVisible(self.effort, not preset or bool(preset.reasoning_efforts))
            self.layout().setRowVisible(self.effort_options, not preset)
            self.layout().setRowVisible(self.service_tier, not preset or bool(preset.service_tiers))
            self._invalidate_options()
            self._refresh_manual_speed_note()

    def _refresh_manual_speed_note(self):
        self._manual_speed_note.setVisible(
            self.slot == "answer" and self.service_tier.isEditable()
            and self.service_tier.value().lower() == "ultrafast"
        )

    def _apply_model_preset(self, index):
        if not self._editable():
            self._sync_model_preset()
            return
        if not index:
            self._show_model_preset(None)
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
        if changed:
            self.effort_options.setText(",".join(preset.reasoning_efforts))
        self._show_key_status()

    def profile(self) -> dict[str, str]:
        return normalize_answer_profile(self.draft_profile())

    def draft_profile(self) -> dict[str, str]:
        """Read the incomplete form for preview, excluding the separately saved key."""
        if not self.enabled.isChecked():
            return {}
        return {
            "endpoint": self.endpoint.text(), "model": self.model.text(),
            "reasoning_effort": self.effort.value(),
            "reasoning_efforts": self.effort_options.text().strip(),
            "service_tier": self.service_tier.value(),
            "context_window_tokens": self.window_tokens.text().strip(),
            "material_max_characters": self.material_characters.text().strip(),
        }

    def _toggle_profile(self):
        self.setVisible(self.enabled.isChecked())
        self._invalidate_options()
        self._show_key_status()

    def _invalidate(self):
        self._generation += 1
        self._shown_results.clear()
        refresh_widget_property(self.status, "state", "")
        self.status.setText("需要核对当前配置" if self.enabled.isChecked() else "使用默认答题配置")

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

    def _key_store(self, endpoint=None):
        return CompatibleAnswerKeyStore(
            self.paths, endpoint or normalize_answer_endpoint(self.endpoint.text()), slot=self.slot,
        )

    def _canonical_endpoint(self):
        try:
            return normalize_answer_endpoint(self.endpoint.text())
        except ValueError:
            return None

    def _key_changed(self):
        self._draft_endpoint = self._canonical_endpoint() if self.key.text().strip() else None
        self._invalidate_options()

    def _endpoint_changed(self):
        self.key_status.clear()
        if self.key.text().strip() and self._draft_endpoint != self._canonical_endpoint():
            self.key.setText("")  # Drop the edit history as well as the visible draft.
            self.key_status.setText("地址已变更，请重新输入密钥")

    def _check_key_destination(self):
        # Also check at dispatch and save in case the editor was updated with
        # signals blocked. Never attach a draft to a different destination.
        if self.key.text().strip() and self._draft_endpoint != self._canonical_endpoint():
            self._endpoint_changed()
            return False
        return True

    def _show_key_status(self):
        if not self.enabled.isChecked():
            self.key_status.clear()
            return
        try:
            store = self._key_store()
            configured = store.configured()
            version = store.credential_version() if configured else None
            if configured:
                self.key_status.setText("已保存 · 独立" if store.independent() else "已保存")
            else:
                self.key_status.setText("未保存")
        except ValueError:
            self.key_status.setText("待填写地址")
            version = None
        except DeepSeekKeyStoreError:
            self.key_status.setText("读取失败")
            version = None
        if self._visible_key_version != version:
            self._visible_key_version = version
            self._invalidate()

    def _save_key(self):
        if not self.enabled.isChecked() or not self._editable():
            self.status.setText("请在待开始时修改密钥。")
            return
        if not self._check_key_destination():
            return
        key = self.key.text().strip()
        if not key:
            self.key_status.setText("请输入密钥")
            return
        try:
            self._key_store().write(key)
        except ValueError:
            self.status.setText(_PROFILE_ERRORS["ANSWER-SERVICE-ENDPOINT"])
            return
        except DeepSeekKeyStoreError:
            self.key_status.setText("保存失败")
            return
        self.key.setText("")
        self.key_status.setText("已保存")
        self.credential_saved.emit()

    def _probe(self, *, image: bool):
        if not self._editable():
            self.status.setText("请在待开始时运行自测。")
            return
        if not self._check_key_destination():
            return
        try:
            profile = self.profile()
            if not profile:
                return
            if image:
                profile = self._image_profile(profile, self.slot)
            store = self._key_store(profile["endpoint"])
            draft_key = self.key.text().strip()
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
                self._results.record(profile, version, checked, result, slot=self.slot, image=image)
            self._show_result(image, result, checked)
            self._refresh_preset_status()

        self._run_probe(profile, key, image, self.status, show_result)

    def _show_result(self, image: bool, result: CompatibleAnswerProbe, checked: str):
        kind = "看图" if image else "文字"
        if result.succeeded:
            text = f"{checked} · {kind}自测通过 · 配置 {result.configured_model}"
            if result.reported_model:
                text += f" · 返回 {result.reported_model}"
                if not model_echo_matches(result.requested_model or result.configured_model, result.reported_model):
                    text += "（回显不同，模型身份未确认）"
            elif result.elapsed_ms is not None:
                text += " · 服务未回显模型，身份未确认"
            if result.first_content_ms is not None and result.elapsed_ms is not None:
                text += f" · 首字 {result.first_content_ms} ms · 完整接收 {result.elapsed_ms} ms"
            if result.speed_requested:
                text += (f" · 已确认 {result.speed_requested}"
                         if result.speed_verified else f" · 服务未确认 {result.speed_requested}")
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
        self._shown_results[image] = text, result.succeeded
        self.status.setText("\n".join(line for line, _ in self._shown_results.values()))
        refresh_widget_property(self.status, "state",
                                "success" if all(passed for _, passed in self._shown_results.values()) else "danger")


def add_answer_service_settings(header, body, scroll, current_settings, *,
                                paths, editable, save_profiles, run_probe, results, drafts=None, draft_row=None,
                                credentials_changed=None):
    """Keep route selectors outside the scrolling and collapsible details."""
    settings = current_settings()

    def for_image(profile, slot):
        active = current_settings()
        return screenshot_reasoning_profile(
            profile, profile if slot == "answer" else active.answer_provider_profile,
            answer_thinking_mode=active.deepseek_answer_thinking_mode, **active.screenshot_wire_options,
        )

    text = _ProfileEditor(
        "普通题服务详情", "普通题用其他 API", settings.answer_provider_profile,
        paths=paths, slot="answer", editable=editable, run_probe=run_probe,
        results=results, image_profile=for_image, color_scheme=lambda: current_settings().desktop_color_scheme,
        parent=body.parentWidget(),
    )
    vision = _ProfileEditor(
        "截图题服务详情", "截图题用独立 API", settings.screenshot_answer_provider_profile,
        paths=paths, slot="screenshot", editable=editable, run_probe=run_probe,
        results=results, image_profile=for_image, color_scheme=lambda: current_settings().desktop_color_scheme,
        parent=body.parentWidget(),
    )
    text.enabled.setToolTip("勾选后，普通文字题使用你填写的 AI 接口。留空使用内置 DeepSeek。")
    vision.enabled.setToolTip("勾选后，截图题使用单独配置的看图接口。留空与普通题共用模型。")
    note = settings_note(
        "默认用 DeepSeek 回答普通题和截图题。如果换用的普通题模型无法看图，可单独设置截图题接口。\n"
        "需要查询公开资料时，搜索仍由 DeepSeek 提供。")
    save = QPushButton("保存答题服务配置")
    save.setObjectName("saveAnswerServiceProfiles")
    status = QLabel()
    status.setObjectName("answerServiceSaveStatus")
    status.setTextFormat(Qt.TextFormat.PlainText)
    status.setWordWrap(True)
    status.hide()

    def show_status(message):
        status.setText(message)
        status.setVisible(bool(message))

    # Include the gutter in the route itself. QFormLayout can otherwise
    # omit its horizontal spacing when deciding to wrap a long row.
    header.setHorizontalSpacing(0)
    header.addRow(text.enabled, text.route)
    header.addRow(vision.enabled, vision.route)
    for index, widget in enumerate((text, vision, note)):
        body.insertWidget(index, widget)
    body.insertWidget(3, save, alignment=Qt.AlignmentFlag.AlignLeft)
    body.insertWidget(4, status)

    def refresh_credentials():
        for editor in (text, vision):
            if editor.layout() is not None:
                editor._show_key_status()
                editor._refresh_preset_status()
        if credentials_changed is not None:
            credentials_changed()

    text.credential_saved.connect(refresh_credentials)
    vision.credential_saved.connect(refresh_credentials)

    def show_route(editor, label, model, *, enabled, changed):
        suffix = " · 修改待保存" if changed else ""
        state = "当前" if enabled else "已停用 · 配置"
        route = f"{state} {label} · {model}{suffix}"
        editor.route.setToolTip(route)
        editor.route.setAccessibleDescription(route)
        short_model = model if len(model) <= 26 else model[:25] + "…"
        editor.route.setText(f"{state} {label} · {short_model}{suffix}")
        refresh_widget_property(editor.route, "unsaved", changed)

    def refresh_routes():
        active = current_settings()

        def mark_changed(editor, saved):
            if editor.layout() is None:
                return False
            checked = editor.enabled.isChecked()
            refresh_widget_property(editor.enabled, "unsaved", checked != bool(saved))
            endpoint = editor.endpoint.text().strip()
            if endpoint:
                try:
                    endpoint = normalize_answer_endpoint(endpoint)
                except ValueError:
                    pass
            for name, control, value in (
                ("endpoint", editor.endpoint, endpoint),
                ("model", editor.model, editor.model.text()),
                ("reasoning_effort", editor.effort, editor.effort.value()),
                ("service_tier", editor.service_tier, editor.service_tier.value()),
                ("reasoning_efforts", editor.effort_options,
                 ",".join(part.strip() for part in editor.effort_options.text().split(","))),
                ("context_window_tokens", editor.window_tokens, editor.window_tokens.text()),
                ("material_max_characters", editor.material_characters, editor.material_characters.text()),
            ):
                changed = checked and value.strip() != saved.get(name, "")
                label = editor.layout().labelForField(control)
                for widget in (control, label) if label is not None else (control,):
                    refresh_widget_property(widget, "unsaved", changed)
            try:
                return editor.profile() != saved
            except ValueError:
                return True

        primary = active.answer_provider_profile
        secondary = active.screenshot_answer_provider_profile
        display_model = primary.get("model") or official_deepseek_model(active.deepseek_model)
        text_changed = mark_changed(text, primary)
        vision_changed = mark_changed(vision, secondary)
        show_route(text, "其他 API" if primary else "DeepSeek", display_model,
                   enabled=active.deepseek_external_enabled, changed=text_changed)
        vision_route = ("独立模型" if secondary else "共用普通题" if primary
                        else "公开联网"
                        if display_model == "deepseek-flash" else "DeepSeek")
        show_route(vision, vision_route,
                   secondary.get("model", display_model), enabled=active.deepseek_external_enabled,
                   changed=vision_changed)
        save.setEnabled(editable() and (text_changed or vision_changed))

    def scroll_to_details(editor):
        if not editor.isVisible():
            return
        # Expanding a profile can keep the same viewport width. Refresh the
        # nested size hints before scrolling so wrapped status text fits immediately.
        body.parentWidget().updateGeometry()
        header.parentWidget().updateGeometry()
        content = scroll.widget()
        layout = content.layout()
        layout.invalidate()
        width = content.width()
        height = layout.totalHeightForWidth(width)
        if height > content.height():
            content.resize(width, height)
        scroll.ensureWidgetVisible(editor.preset, 0, 8)

    def schedule_details(checked, editor):
        if checked:
            QTimer.singleShot(0, editor, lambda: scroll_to_details(editor))

    def mount(editor, profile):
        editor.build_fields(profile)
        editor._refresh_preset_status()
        editor.endpoint.textChanged.connect(refresh_routes)
        editor.model.textChanged.connect(refresh_routes)
        editor.effort.currentTextChanged.connect(refresh_routes)
        editor.effort_options.textChanged.connect(refresh_routes)
        editor.service_tier.currentTextChanged.connect(refresh_routes)
        editor.effort_discovered.connect(refresh_routes)
        editor.window_tokens.textChanged.connect(refresh_routes)
        editor.material_characters.textChanged.connect(refresh_routes)
        def mark_key(value, editor=editor):
            for widget in (editor.key, editor.key_label):
                refresh_widget_property(widget, "unsaved", bool(value.strip()))

        if drafts is not None:
            def changed(editor=editor):
                saved = getattr(current_settings(), (
                    "answer_provider_profile" if editor is text else "screenshot_answer_provider_profile"))
                try:
                    return editor.profile() != saved
                except ValueError:
                    return True

            drafts.watch(draft_row, changed, editor.endpoint.textChanged,
                         editor.model.textChanged, editor.effort.currentTextChanged, editor.effort_discovered,
                         editor.window_tokens.textChanged, editor.material_characters.textChanged,
                         editor.effort_options.textChanged, editor.service_tier.currentTextChanged,
                         field="provider_draft", saved=lambda: False)
            drafts.watch(draft_row, lambda editor=editor: bool(editor.key.text().strip()),
                         editor.key.textChanged, field="credential_draft", widgets=(editor.key,))
        else:
            editor.key.textChanged.connect(mark_key)

    def toggle(checked, editor):
        show_status("")
        # Disabled services have no fields or credentials to load. Build on
        # first use, before routing, draft tracking and guide positioning.
        if editor.layout() is None:
            mount(editor, {})
        else:
            editor._toggle_profile()
        refresh_routes()
        if drafts is not None:
            drafts.refresh()
        schedule_details(checked, editor)

    for editor, profile in ((text, settings.answer_provider_profile),
                            (vision, settings.screenshot_answer_provider_profile)):
        if profile or drafts is None:
            mount(editor, profile)
        editor.enabled.toggled.connect(lambda checked, editor=editor: toggle(checked, editor))
    refresh_routes()

    def save_selected():
        try:
            profiles = text.profile(), vision.profile()
        except ValueError as error:
            show_status(_PROFILE_ERRORS[str(error)])
            return
        if any(profile and editor.key.text().strip() for profile, editor in zip(profiles, (text, vision), strict=True)):
            show_status("请先保存已填写的服务密钥，再保存答题服务配置。")
            return

        def current():
            try:
                return profiles == (text.profile(), vision.profile())
            except ValueError:
                return False

        def show_save_result(message):
            show_status(message)
            refresh_routes()
            if drafts is not None:
                drafts.refresh()

        save_profiles(*profiles, current, show_save_result)

    save.clicked.connect(save_selected)
