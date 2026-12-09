"""Configure compatible answer endpoints and verify draft settings explicitly."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, Signal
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
)

from ..answer.compatible_service import CompatibleAnswerKeyStore, CompatibleAnswerProbe
from ..answer.service_profile import (
    ANSWER_PROFILE_LIMITS,
    normalize_answer_endpoint,
    normalize_answer_profile,
    official_deepseek_model,
    screenshot_reasoning_profile,
)
from ..security import DeepSeekKeyStoreError
from .dialog_geometry import FittedTextView
from .settings_controls import SettingsComboBox
from .theme import refresh_widget_property

_PROFILE_ERRORS = {
    "ANSWER-SERVICE-ENDPOINT": "请输入 HTTPS 接口基址，例如 https://服务地址/v1。",
    "ANSWER-SERVICE-MODEL": "请输入接口使用的完整模型名称。",
    "ANSWER-SERVICE-EFFORT": "请使用接口档位原名。支持的档位按从低到高填写，各项用英文逗号隔开。",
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
    "http_429": "服务暂时限制请求，请稍后重试。",
    "request_timeout": "服务未在自测时限内返回。",
    "resource_close_unconfirmed": "自测连接尚未确认关闭，请完全退出后重新打开。",
    "probe_bad_ack": "服务未返回符合要求的完整测试结果。",
}


@dataclass(frozen=True)
class _CheckedProfile:
    profile: dict[str, str]
    credential_version: tuple[int, int]
    checked_at: str
    report: CompatibleAnswerProbe


def _credential_version(store: CompatibleAnswerKeyStore) -> tuple[int, int] | None:
    try:
        info = store.path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_ino


def latest_answer_service_check(
    profile: dict[str, str], paths, results, *, slot="answer", image=False,
) -> tuple[str, CompatibleAnswerProbe] | None:
    """Return a check only for the saved profile and the current protected credential."""
    check = results.get((slot, image))
    if check is None or check.profile != profile:
        return None
    store = CompatibleAnswerKeyStore(paths, profile["endpoint"], slot=slot)
    if check.credential_version != _credential_version(store):
        return None
    return check.checked_at, check.report


class _ProfileEditor(QGroupBox):
    effort_discovered = Signal()

    def __init__(self, title, default_label, profile, *, paths, slot, editable, run_probe, results, highest, parent):
        super().__init__(title, parent)
        self.paths, self.slot = paths, slot
        self._editable, self._run_probe = editable, run_probe
        self._results, self._highest = results, highest
        self._shown_results = {}
        self._generation = 0
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.enabled = QCheckBox(default_label)
        self.enabled.setObjectName(f"{slot}ServiceEnabled")
        self.enabled.setChecked(bool(profile))
        self.route = QLabel()
        self.route.setObjectName(f"{slot}ServiceRoute")
        self.route.setTextFormat(Qt.TextFormat.PlainText)
        self.route.setWordWrap(True)
        self.endpoint = QLineEdit(profile.get("endpoint", ""))
        self.endpoint.setObjectName(f"{slot}ServiceEndpoint")
        self.endpoint.setPlaceholderText("https://服务地址/v1")
        self.endpoint.setMaxLength(320)
        self.model = QLineEdit(profile.get("model", ""))
        self.model.setObjectName(f"{slot}ServiceModel")
        self.model.setMaxLength(160)
        self.effort = SettingsComboBox()
        self.effort.setObjectName(f"{slot}ServiceEffort")
        self.effort.setEditable(True)
        self.effort.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.effort.lineEdit().setMaxLength(32)
        self.effort.lineEdit().setPlaceholderText("留空由服务决定，也可输入接口档位原名")
        self.effort.setEditText(profile.get("reasoning_effort", ""))
        self.effort_options = QLineEdit(profile.get("reasoning_efforts", ""))
        self.effort_options.setObjectName(f"{slot}ServiceEffortOptions")
        self.effort_options.setMaxLength(320)
        self.effort_options.setPlaceholderText("按从低到高填写，如 low,medium,high,ultra")
        self.effort_options.setToolTip("按服务文档填写实际档位名称，用英文逗号隔开。截图题开启最高档时使用最后一档。")
        self.window_tokens = QLineEdit(profile.get("context_window_tokens", ""))
        self.window_tokens.setObjectName(f"{slot}ServiceWindowTokens")
        self.window_tokens.setPlaceholderText("留空使用默认值，单位 token")
        self.window_tokens.setMaxLength(7)
        self.window_tokens.setToolTip("按服务文档填写模型的总上下文上限。全包选材会按此值预留本题、历史和回答空间。")
        self.material_characters = QLineEdit(profile.get("material_max_characters", ""))
        self.material_characters.setObjectName(f"{slot}ServiceMaterialCharacters")
        self.material_characters.setPlaceholderText(
            f"留空最多 {ANSWER_PROFILE_LIMITS['material_max_characters'][1]:,} 字符")
        self.material_characters.setMaxLength(5)
        self.key = QLineEdit()
        self.key.setObjectName(f"{slot}ServiceKey")
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setMaxLength(1024)
        self.key.setPlaceholderText("输入新密钥")
        self.key_save = QPushButton("保存密钥")
        self.key_save.setObjectName(f"{slot}ServiceSaveKey")
        self.key_status = QLabel()
        self.key_status.setWordWrap(True)
        key_row = QHBoxLayout()
        key_row.addWidget(self.key, 1)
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
        form.addRow("接口基址", self.endpoint)
        form.addRow("模型名称", self.model)
        form.addRow("常用思考档位", self.effort)
        form.addRow("支持的思考档位", self.effort_options)
        form.addRow("模型上下文窗口", self.window_tokens)
        if slot == "answer":
            form.addRow("本地资料字符上限", self.material_characters)
        form.addRow("服务密钥", key_row)
        form.addRow(QLabel("服务密钥只保存在本机。"))
        self.key_label = form.labelForField(key_row)
        self.key_label.setBuddy(self.key)
        form.addRow(tests)
        form.addRow(self.status)
        self.enabled.toggled.connect(self._toggle_profile)
        self.endpoint.textChanged.connect(self.key_status.clear)
        self.endpoint.textChanged.connect(self._invalidate_options)
        self.endpoint.editingFinished.connect(self._show_key_status)
        self.model.textChanged.connect(self._invalidate_options)
        self.effort.currentTextChanged.connect(self._invalidate)
        self.effort_options.textChanged.connect(self._invalidate_options)
        self.window_tokens.textChanged.connect(self._invalidate)
        self.material_characters.textChanged.connect(self._invalidate)
        self.key.textChanged.connect(self._invalidate_options)
        self.key_save.clicked.connect(self._save_key)
        self.test_text.clicked.connect(lambda: self._probe(image=False))
        self.test_image.clicked.connect(lambda: self._probe(image=True))
        self._toggle_profile()
        for image in (False, True):
            tested = screenshot_reasoning_profile(profile, self._highest()) if image else profile
            check = latest_answer_service_check(tested, paths, results, slot=slot, image=image)
            if check is not None:
                checked, report = check
                self._show_result(image, report, checked)

    def profile(self) -> dict[str, str]:
        if not self.enabled.isChecked():
            return {}
        return normalize_answer_profile({
            "endpoint": self.endpoint.text(), "model": self.model.text(),
            "reasoning_effort": self.effort.currentText().strip(),
            "reasoning_efforts": self.effort_options.text().strip(),
            "context_window_tokens": self.window_tokens.text().strip(),
            "material_max_characters": self.material_characters.text().strip(),
        })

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
        value = self.effort.currentText()
        previous_signal_state = self.effort.blockSignals(True)
        self.effort.clear()
        declared = (name.strip() for name in self.effort_options.text().split(","))
        self.effort.addItems(list(dict.fromkeys(name for name in declared if 0 < len(name) <= 32)))
        self.effort.setEditText(value)
        self.effort.blockSignals(previous_signal_state)
        self._invalidate()

    def _key_store(self, endpoint=None):
        return CompatibleAnswerKeyStore(
            self.paths, endpoint or normalize_answer_endpoint(self.endpoint.text()), slot=self.slot,
        )

    def _show_key_status(self):
        if not self.enabled.isChecked():
            self.key_status.clear()
            return
        try:
            self.key_status.setText("已保存" if self._key_store().configured() else "未保存")
        except ValueError:
            self.key_status.setText("待填写地址")
        except DeepSeekKeyStoreError:
            self.key_status.setText("读取失败")

    def _save_key(self):
        if not self.enabled.isChecked() or not self._editable():
            self.status.setText("请在待开始时修改密钥。")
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
        self.key.clear()
        self.key_status.setText("已保存")

    def _probe(self, *, image: bool):
        if not self._editable():
            self.status.setText("请在待开始时运行自测。")
            return
        try:
            profile = self.profile()
            if not profile:
                return
            if image:
                profile = screenshot_reasoning_profile(profile, self._highest())
            store = self._key_store(profile["endpoint"])
            draft_key = self.key.text().strip()
            version = None if draft_key else _credential_version(store)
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
            if version is not None and version != _credential_version(store):
                self._invalidate()
                return
            checked = datetime.now().strftime("%H:%M:%S")
            if version is not None:
                self._results[(self.slot, image)] = _CheckedProfile(profile, version, checked, result)
            self._show_result(image, result, checked)

        self._run_probe(profile, key, image, self.status, show_result)

    def _show_result(self, image: bool, result: CompatibleAnswerProbe, checked: str):
        model = result.reported_model or "服务未返回模型标识"
        kind = "看图" if image else "文字"
        if result.succeeded:
            text = f"{checked} · {kind}自测通过 · 配置 {result.configured_model} · 返回 {model}"
            if result.reasoning_effort:
                text += (f" · 已报告档位 {result.reasoning_effort}" if result.reasoning_reported
                         else f" · 请求档位 {result.reasoning_effort}，服务未报告实际档位")
                if (result.reasoning_reported and self.effort.findText(result.reasoning_effort) < 0
                        and not (image and self._highest() and self.effort_options.text().strip())):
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
                                paths, editable, save_profiles, run_probe, results, drafts=None, draft_row=None):
    """Keep route selectors outside the scrolling and collapsible details."""
    settings = current_settings()

    def highest():
        return current_settings().screenshot_highest_reasoning

    text = _ProfileEditor(
        "普通题服务详情", "普通题用其他 API", settings.answer_provider_profile,
        paths=paths, slot="answer", editable=editable, run_probe=run_probe,
        results=results, highest=highest, parent=body.parentWidget(),
    )
    vision = _ProfileEditor(
        "截图题服务详情", "截图题用独立 API", settings.screenshot_answer_provider_profile,
        paths=paths, slot="screenshot", editable=editable, run_probe=run_probe,
        results=results, highest=highest, parent=body.parentWidget(),
    )
    text.enabled.setToolTip("勾选后，普通文字题使用你填写的 AI 接口。留空使用内置 DeepSeek。")
    vision.enabled.setToolTip("勾选后，截图题使用单独配置的看图接口。留空与普通题共用模型。")
    note = QLabel("默认用 DeepSeek 回答普通题和截图题。换了普通题模型后，如果它看不了图，再单独设置看图接口。\n"
                  "需要查询公开资料时，搜索仍由 DeepSeek 提供。")
    note.setWordWrap(True)
    note.setProperty("muted", True)
    save = QPushButton("保存答题服务配置")
    save.setObjectName("saveAnswerServiceProfiles")
    status = QLabel()
    status.setObjectName("answerServiceSaveStatus")
    status.setTextFormat(Qt.TextFormat.PlainText)
    status.setWordWrap(True)
    header.addRow(text.enabled, text.route)
    header.addRow(vision.enabled, vision.route)
    for index, widget in enumerate((text, vision, note)):
        body.insertWidget(index, widget)
    body.insertWidget(3, save, alignment=Qt.AlignmentFlag.AlignLeft)
    body.insertWidget(4, status)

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
                ("reasoning_effort", editor.effort, editor.effort.currentText()),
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
                        else ("最高思考 · 公开联网" if active.screenshot_highest_reasoning else "公开联网")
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
        scroll.ensureWidgetVisible(editor.endpoint, 0, 8)

    def schedule_details(checked, editor):
        if checked:
            QTimer.singleShot(0, editor, lambda: scroll_to_details(editor))

    for editor in (text, vision):
        editor.enabled.toggled.connect(refresh_routes)
        editor.enabled.toggled.connect(lambda checked, editor=editor: schedule_details(checked, editor))
        editor.endpoint.textChanged.connect(refresh_routes)
        editor.model.textChanged.connect(refresh_routes)
        editor.effort.currentTextChanged.connect(refresh_routes)
        editor.effort_options.textChanged.connect(refresh_routes)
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

            drafts.watch(draft_row, changed, editor.enabled.toggled, editor.endpoint.textChanged,
                         editor.model.textChanged, editor.effort.currentTextChanged, editor.effort_discovered,
                         editor.window_tokens.textChanged, editor.material_characters.textChanged,
                         editor.effort_options.textChanged,
                         field="provider_draft", saved=lambda: False)
            drafts.watch(draft_row, lambda editor=editor: bool(editor.key.text().strip()),
                         editor.key.textChanged, field="credential_draft", widgets=(editor.key,))
        else:
            editor.key.textChanged.connect(mark_key)
    refresh_routes()

    def save_selected():
        try:
            profiles = text.profile(), vision.profile()
        except ValueError as error:
            status.setText(_PROFILE_ERRORS[str(error)])
            return
        if any(profile and editor.key.text().strip() for profile, editor in zip(profiles, (text, vision), strict=True)):
            status.setText("请先保存已填写的服务密钥，再保存答题服务配置。")
            return

        def current():
            try:
                return profiles == (text.profile(), vision.profile())
            except ValueError:
                return False

        def show_save_result(message):
            status.setText(message)
            refresh_routes()
            if drafts is not None:
                drafts.refresh()

        save_profiles(*profiles, current, show_save_result)

    save.clicked.connect(save_selected)
