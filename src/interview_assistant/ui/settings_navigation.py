"""Navigate the settings already mounted in the desktop, without reading personal field values."""

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from .dialog_geometry import ReadableColumn
from .settings_controls import settings_note
from .theme import DESKTOP_PALETTES, color_contrast, refresh_widget_property

# Each jump targets a setting, never its current (possibly sensitive) value.
# Keep these aliases independent of the draft-marked category labels.
_TARGETS = (
    (0, "会前总览", "preflight_overview", "检查 准备 自测"),
    (0, "导出提示词与示例", "pack_guide", "制作资料包 新手 AI Codex ZIP"),
    (0, "选择项目", "project", "资料包 切换项目 项目与资料"),
    (0, "管理本地资料包", "materials", "导入 本地文件 资料管理"),
    (0, "主要选材方法", "answer_material_strategy", "普通 宽泛 半包 全包 整包"),
    (0, "语义模型", "semantic_retrieval_model", "Qwen 千问 GTE 4B 语义检索"),
    (0, "建立索引与推荐字数", "index_setup", "加速 测速 等待上限 字数上限 选材读取题末字数 选材目标耗时 当前项目 全部项目 测试选材耗时 测速并填入建议值 GPU CPU 长期保留"),
    (1, "自动提交等待", "interviewer_final_delay", "自动发送 等待时间 延迟 补句 分题 定稿 final ASR"),
    (1, "音频断续恢复缓冲时长", "audio_recovery_buffer_seconds", "音频 卡顿 断续 缓冲 缓存 补识别 重连 检测本机建议值 检测并填入建议值"),
    (1, "面试官回环", "loopback", "耳机 输出 扬声器 回声"),
    (1, "本人麦克风", "microphone", "麦克风 输入 录音 mic"),
    (1, "用已保存设备试音", "probe_audio", "测试声音 音频 会前试音 语音自测"),
    (1, "本人发言", "candidate_context_mode", "本人收音 参与后续答题 只转写 仅转写 不参与答题"),
    (1, "项目识别语言", "asr_project_language", "ASR 语音"),
    (1, "项目热词", "hotwords", "词表 专业术语"),
    (2, "回答详略", "answer_detail_level", "简短 详细 回答偏好"),
    (2, "表达方式", "answer_tone", "语气 口语 专业"),
    (2, "答题结构", "answer_structure", "要点 编号"),
    (2, "回答语言", "answer_language_preference", "英文 中文"),
    (2, "回答时长", "answer_oral_duration", "口述"),
    (2, "项目优先代码语言", "answer_project_code_language", "编程"),
    (2, "个人事实核对", "strict_unverified_personal_facts", "经历"),
    (2, "已完成题答", "deepseek_context_history_turns", "历史回答 追问"),
    (2, "发言上下文", "deepseek_spoken_summary_enabled", "近期发言 摘要 原文"),
    (3, "界面字号", "desktop_ui_font_size", "文字大小"),
    (3, "答案字号", "reading_font_size", "正文字号"),
    (3, "界面配色", "desktop_color_scheme", "主题"),
    (3, "中文字体", "desktop_chinese_font", "字体"),
    (3, "英文字体", "desktop_english_font", "字体"),
    (3, "答案行距", "reading_line_height", "间距"),
    (3, "正文主题", "reading_theme", "深色"),
    (3, "阅读布局", "reading_layout", "置顶 只看答案 紧凑"),
    (3, "转写区优先保留", "transcript_lines", "原文最少显示 原文高度 转写行数"),
    (3, "回看转写", "transcript_hold_when_scrolled", "跟随最新"),
    (3, "手机 A 字号", "phone_reader_font_size", "手机阅读"),
    (3, "手机 A 行距", "phone_reader_line_height", "手机阅读"),
    (3, "手机 A 主题", "phone_reader_theme", "手机阅读配色"),
    (3, "手机 A 显示最近 12 条转写", "phone_reader_show_transcripts", "最近确认 本人 面试官"),
    (3, "手机 A 新答案", "phone_reader_update_mode", "跟随最新"),
    (4, "手机服务", "phone_start_mode", "手机 A B 手机连接 二维码 令牌"),
    (4, "截图来源", "screen_capture_display_id", "截屏 显示器 全屏 窗口"),
    (4, "检测本机容量", "capacity_button", "截图批次"),
    (4, "下场容量", "capacity_profile", "截图数量"),
    (5, "答题模型与密钥", "cloud_panel", "云服务与密钥 key API DeepSeek OpenAI Claude 预设"),
    (5, "首选模型", "answer_service_primary", "主用 首选服务 主模型 优先级 第一 顺序"),
    (5, "待命模型", "answer_service_backup", "备用 备选 候补 第二 优先级 主备切换"),
    (5, "普通题首字超时", "answer_failover_seconds", "首字超时时间 待命 备用 首字等待 超时 切换 等待时间 秒"),
    (5, "截图使用的模型", "answer_service_screenshot", "看图 图片 视觉 截图题 答题服务"),
    (5, "编辑模型", "answer_service_editing", "修改模型 模型列表 接口地址"),
    (5, "新增模型", "answer_service_add", "添加 API 新增服务"),
    (5, "从列表移除", "answer_service_remove", "移除模型 删除 API 移除服务"),
    (5, "保存答题服务配置", "answer_service_save", "应用模型 保存模型"),
    (5, "使用授权", "authorization", "确认用途 撤回授权"),
    (5, "答题服务自测", "answer_probe", "自测文字 检查模型 当前模型可用"),
    (5, "自测看图", "answer_image_probe", "自测图片 自测截图 检查看图模型"),
    (5, "云 ASR 地址", "cloud_asr_endpoint", "语音识别 阿里云 WebSocket"),
    (5, "阿里云 ASR 密钥", "asr_key", "语音识别 密钥"),
    (5, "截图题推理强度与速度", "screenshot_follow_answer_options", "截图沿用普通题设置 思考 档位 Fast"),
    (6, "启动时自动开场", "auto_start_training", "启动自动开始"),
    (6, "主窗口 × 的操作", "close_window_exits", "托盘 右下角 关闭窗口 确认 直接 完全退出"),
    (6, "故障恢复", "recovery_mode", "自动重连 标准恢复"),
    (6, "界面自动重开", "guardian_max_reopens", "守护进程 卡住"),
    (6, "自动诊断报告", "diagnostic_report_retention", "故障日志"),
    (6, "显示本题耗时", "reading_latency", "延迟 首字"),
    (7, "窗口内快捷键", "window_shortcut_editor", "快捷操作 热键 Enter 回车 手动问题 提示"),
    (8, "本机转写保存", "save_session_transcript", "文本 TXT 记录 导出 保存位置 下一场 每场 自动保存"),
    (8, "允许云端答题（推荐开启）", "deepseek_external_enabled", "数据发送 授权"),
    (8, "允许按需搜索公开资料（推荐开启）", "web_research_enabled", "联网搜索"),
    (8, "查看云请求会发送什么", "data_flow", "隐私 发送内容"),
)


# The panel is mounted on first entry and the shared editor on first expansion.
_CLOUD_TARGETS = {
    "authorization": "approveUseAuthorization",
    "asr_key": "cloudAsrApiKey",
    "cloud_panel": "answerServicePreset",
    "answer_probe": "probeDeepSeekModel",
    "answer_image_probe": "probeDeepSeekImage",
    "answer_service_primary": "answerServicePrimary",
    "answer_service_backup": "answerServiceBackup",
    "answer_failover_seconds": "answerFailoverSeconds",
    "answer_service_screenshot": "answerServiceScreenshot",
    "answer_service_editing": "answerServiceEditing",
    "answer_service_add": "addAnswerService",
    "answer_service_remove": "removeAnswerService",
    "answer_service_save": "saveAnswerServiceProfiles",
}


class _TargetOutline(QWidget):
    """A mouse-transparent child follows the field through scrolling and reflow."""

    def __init__(self, target, *, scheme=None):
        super().__init__(target)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        # The inner edge must also stand out against filled buttons and
        # draft highlights. Choose the outer edge against the page itself.
        scheme = scheme or self.window().parentWidget().settings.desktop_color_scheme
        surface = DESKTOP_PALETTES[scheme]["surface"]
        inks = sorted(("#20242a", "#ffffff"), key=lambda c: color_contrast(c, surface))
        self._inner, self._outer = map(QColor, inks)
        self._pulse = QVariantAnimation(self)
        self._pulse.setDuration(480)
        self._pulse.setStartValue(1.0)
        self._pulse.setEndValue(0.0)
        self._pulse.valueChanged.connect(lambda _value: self.update())
        target.installEventFilter(self)
        self.setGeometry(target.rect())
        self.show()
        self._pulse.start()

    def retire(self):
        self.hide()
        self.deleteLater()

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(watched.rect())
        return False

    def paintEvent(self, event):  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        amount = self._pulse.currentValue()
        width = 2.0 + amount
        rect = QRectF(self.rect())
        tint = QColor(self._outer)
        tint.setAlphaF(0.12 * amount)
        painter.setBrush(tint)
        painter.setPen(QPen(self._inner, 1))
        pad = width + 0.5
        painter.drawRoundedRect(rect.adjusted(pad, pad, -pad, -pad), 4, 4)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(self._outer, width))
        pad = width / 2
        painter.drawRoundedRect(rect.adjusted(pad, pad, -pad, -pad), 5, 5)
        painter.end()


class SettingsNavigation(QObject):
    """Search in place. The suggestion list lives inside the protected dialog."""

    def __init__(self, dialog):
        super().__init__(dialog)
        self._dialog = dialog
        self._matches = []
        self._results = QListWidget(dialog)
        self._results.setObjectName("settingsMatches")
        self._results.setAccessibleName("设置搜索结果")
        self._results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._results.hide()
        self._results.itemClicked.connect(lambda _: self._select())
        dialog.search.textChanged.connect(self._match)
        dialog.search.installEventFilter(self)
        self._highlighted = None
        self._expiry = QTimer(self)
        self._expiry.setSingleShot(True)
        self._expiry.timeout.connect(self._clear_highlight)
        self._reveal = QTimer(self)
        self._reveal.setSingleShot(True)
        self._reveal.timeout.connect(self._reveal_target)

    def _clear_highlight(self):
        if self._highlighted is not None:
            refresh_widget_property(self._highlighted.parentWidget(), "searchResult", False)
            self._highlighted.retire()
            self._highlighted = None

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move) and self._results.isVisible():
            self._place()
        elif event.type() == QEvent.Type.FocusOut:
            self._results.hide()
        elif event.type() == QEvent.Type.FocusIn and watched.text():
            self._match(watched.text())
        elif event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
                self._select()
                return True
            if key == Qt.Key.Key_Escape and watched.text():
                watched.clear()
                return True
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self._matches:
                delta = 1 if key == Qt.Key.Key_Down else -1
                self._results.setCurrentRow((self._results.currentRow() + delta) % len(self._matches))
                return True
        return super().eventFilter(watched, event)

    def _place(self):
        search, results = self._dialog.search, self._results
        start = search.mapTo(self._dialog, search.rect().bottomLeft())
        chrome = 2 * results.frameWidth()
        required = results.sizeHintForColumn(0) + results.verticalScrollBar().sizeHint().width() + chrome
        width = min(self._dialog.width() - 12, max(300, search.width(), required))
        height = results.sizeHintForRow(0) * min(5, results.count()) + chrome
        results.setGeometry(min(start.x(), self._dialog.width() - width - 6), start.y() + 2, width,
                            min(height, self._dialog.height() - start.y() - 6))

    def _target(self, field):
        course = getattr(self._dialog, "course", None)
        if course and course.active and field in course.targets:
            return course.targets[field]
        if field == "pack_guide":
            return self._dialog.preflight_overview.findChild(QPushButton, "preflightOpenGuide")
        if field in _CLOUD_TARGETS:
            panel = self._dialog.cloud_panel
            return panel.findChild(QWidget, _CLOUD_TARGETS[field]) or panel
        if field == "index_setup":
            qwen = self._dialog.semantic_retrieval_model.currentData() == "qwen4b"
            setup = self._dialog.qwen_setup if qwen else self._dialog.gte_setup
            return setup.index_button
        return getattr(self._dialog, field, self._dialog.reading_controls.get(field))

    def _match(self, text):
        query = text.casefold().strip().split()
        results = self._results
        results.clear()
        self._matches.clear()
        if not query:
            results.hide()
            return
        for page, title, field, aliases in _TARGETS:
            course = getattr(self._dialog, "course", None)
            if course and course.active:
                if field == "answer_material_strategy":
                    title, aliases = "教材方法", "课程口试 主要选材方法"
                elif field == "web_research_enabled":
                    title = "公开搜索（课程已关闭）"
            category = self._dialog.page_names[page]
            terms = f"{title} {aliases} {category}".casefold()
            if all(word in terms for word in query) and self._target(field) is not None:
                self._matches.append((page, title, field))
        self._matches.sort(key=lambda row: not all(word in row[1].casefold() for word in query))
        for page, title, _field in self._matches:
            results.addItem(f"{title} · {self._dialog.page_names[page]}")
            results.item(results.count() - 1).setToolTip(results.item(results.count() - 1).text())
        if not self._matches:
            results.addItem("没有找到相应设置")
        results.setCurrentRow(0)
        self._place()
        results.show()
        results.raise_()

    def _select(self):
        row = self._results.currentRow()
        if 0 <= row < len(self._matches):
            self.go_to(self._matches[row][2])

    def go_to(self, field, *, guided=False):
        dialog = self._dialog
        if not dialog.navigation.isEnabled():
            return
        page = next(page for page, _, key, _ in _TARGETS if key == field)
        self._expiry.stop()
        self._clear_highlight()
        dialog.search.clear()
        dialog.navigation.setCurrentRow(page)
        dialog.show_selected_category()
        if field in ("cloud_panel", "answer_service_editing", "answer_service_remove"):
            field = self._open_editor(field, guided)
        # Coalesce rapid clicks, then use the new page's actual wrapped layout.
        self._pending = page, field, guided
        self._reveal.start(0)

    def _open_editor(self, field, guided):
        # Only an explicit jump can open the editor. Searching must never switch profiles.
        from .answer_service_settings import _ServiceRoutes

        dialog = self._dialog
        routes = dialog.cloud_panel.findChild(_ServiceRoutes)
        if routes is None:
            return field
        if field in ("answer_service_editing", "answer_service_remove"):
            routes.expand.setChecked(True)
            return field
        if routes.edit_primary():
            return field
        # A pending key belongs to another profile. Do not point at its self-test.
        if guided:
            dialog.guide._set_description("请先保存或清空当前密钥，再点「回到本步」查看首选模型。")
        return "answer_service_editing"

    def _reveal_target(self):
        dialog = self._dialog
        page, field, guided = self._pending
        if (not dialog.isVisible() or not dialog.navigation.isEnabled()
                or dialog.pages.currentIndex() != page or (guided and dialog.guide.isHidden())):
            return
        target = self._target(field)
        if target is None or not target.isVisible():
            return
        scroll = dialog.pages.currentWidget().findChild(QScrollArea)
        # QScrollArea.ensureWidgetVisible follows a line edit's caret,
        # which can leave half the field below the viewport.
        origin = target.mapTo(scroll.widget(), target.rect().topLeft())
        margin = max(0, (scroll.viewport().height() - target.height()) // 2)
        scroll.verticalScrollBar().setValue(origin.y() - margin)
        scroll.horizontalScrollBar().setValue(origin.x() + target.width() - scroll.viewport().width())
        if guided:
            if target is dialog.cloud_panel:
                dialog.guide.show_unavailable()
            else:
                dialog.guide.highlight(dialog.save_button if field == "preflight_overview" else target)
            return
        if target.isEnabled() and target.focusPolicy() != Qt.FocusPolicy.NoFocus:
            target.setFocus()
        refresh_widget_property(target, "searchResult", True)
        self._highlighted = _TargetOutline(target)
        self._expiry.start(1600)


# Each title doubles as the instruction when only one line fits above the actions.
_GUIDE = (
    ("取得许可再确认", "先取得面试和云端处理许可，再确认用途。「隐私与保存」可查看发送范围。", "authorization"),
    ("配置模型和密钥", "选择模型预设并保存密钥。可新增模型，并指定首选和待命。", "cloud_panel"),
    ("自测文字和看图", "保存配置后，分别检查首选和待命。看图还会测试指定的截图模型。仅发送合成数据，可能计费。", "answer_probe"),
    ("填写语音地址", "填入阿里云百炼北京工作空间的 WebSocket 地址，用于语音识别。", "cloud_asr_endpoint"),
    ("保存语音密钥", "填入同一工作空间的密钥，点右边的「保存」。密钥只保存在本机。", "asr_key"),
    ("选择回环设备", "选择实际播放会议声音的耳机或扬声器作为回环来源，避免自动选错设备。", "loopback"),
    ("选择本人麦克风", "需要本人转写时选择麦克风，也可以关闭这一路。本机试音不上传音频，云试音可能计费。", "microphone"),
    ("导出提示词", "备好岗位说明、脱敏简历和项目记录。下一步会打开制作说明，不会导出文件。", "pack_guide"),
    ("用 AI 制作资料包", "用 Codex 等能读写本地文件并执行命令的 AI 工具，按提示词和你的材料生成独立项目目录。", "pack_guide"),
    ("核实事实并自检", "确认安装位置后导出提示词与虚构示例。核实职责和数字，请 AI 编译索引、校验结构并运行本地自检。", "pack_guide"),
    ("导入到试用区", "点「导入到试用区」选择校验通过的项目目录。试用不会替换当前版本，没有资料也可继续。", "materials"),
    ("核对后启用本版", "预览待试用版，先「测试资料命中」并核对事实，再点「立即启用这版资料」。无资料可先导入或继续。", "materials"),
    ("选择面试项目", "在这里核对项目。也可预览当前版，点「选为下次项目」，返回后保存设置。", "project"),
    ("选择资料范围", "普通选材更精简，宽泛带约半包，全包发送整包，资料越多费用可能越高。全包超限后本场保持降档。", "answer_material_strategy"),
    ("选择语义模型", "GTE 更省资源。组合模式需安装 Qwen 4B，能补充语义排序，但占用更多内存。", "semantic_retrieval_model"),
    ("建立索引", "默认只准备当前项目。要一起准备其他项目，请选「全部项目」再点「建立索引」。索引就绪后可测速。", "index_setup"),
    ("设置手机服务", "此步可选。设置手机服务后，在主窗口打开手机连接，A 用于阅读，B 用于操作。", "phone_start_mode"),
    ("保存后开始本场", "保存设置后点「开始本场」。在手动问题中输入「请介绍一下你的项目」，按输入框提示提交。", "preflight_overview"),
)


class _GuideBar(QGroupBox):
    """Fixed controls reused above the settings and modal scroll areas."""

    def __init__(self, parent, owner):
        super().__init__("使用引导", parent)
        self.setObjectName("setupGuide")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._owner = owner
        self._outline = None
        if self is not owner:
            self._reveal = QTimer(self)
            self._reveal.setSingleShot(True)
            self._reveal.timeout.connect(self._reveal_child_target)
            parent.installEventFilter(self)
        layout = ReadableColumn(self)
        layout.setContentsMargins(7, 4, 7, 6)
        layout.setSpacing(4)
        self._description = settings_note("", self)
        layout.addWidget(self._description)
        self._previous = QPushButton("上一步")
        self._next = QPushButton("下一步")
        self._next.setProperty("primary", True)
        self._skip = skip = QPushButton("跳过引导")
        skip.setAccessibleName("跳过引导")
        skip.setToolTip("跳过引导")
        actions = QHBoxLayout()
        actions.setSpacing(5)
        for button in (self._previous, self._next, skip):
            button.setAutoDefault(False)
            button.setStyleSheet("min-height: 26px; padding: 3px 5px;")
            actions.addWidget(button)
        layout.addLayout(actions)
        self._previous.clicked.connect(lambda: owner.advance(self, -1))
        self._next.clicked.connect(lambda: owner.advance(self, 1))
        skip.clicked.connect(lambda: owner.dismiss() if owner.active_bar is self else None)
        self.hide()

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        margins = self.layout().contentsMargins()
        # Allow for both gaps and the full caption even when currently shortened.
        width = self.contentsRect().width() - margins.left() - margins.right() - 10
        full = self._skip.fontMetrics().horizontalAdvance("跳过引导") + 12
        available = width - self._previous.sizeHint().width() - self._next.sizeHint().width()
        self._skip.setText("跳过" if available < full else "跳过引导")

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize and watched is self.parentWidget():
            self.fit_height(event.size().height())
            self._reveal.start(0)
        return False

    def _reveal_child_target(self):
        # Wait for the scroll body's row wrapping after a resize or tab change.
        child = self.parentWidget()
        scroll = child.fitted_scroll
        if self._outline is not None and scroll is not None:
            target = self._outline.parentWidget()
            scroll.ensureWidgetVisible(target, 0, 0)

    def render(self, index, title, text):
        self.setTitle(f"{index + 1}/{len(_GUIDE)}  {title}")
        self._set_description(text)
        self._previous.setEnabled(index > 0)
        self._next.setText("完成" if index == len(_GUIDE) - 1 else "下一步")
        self.show()

    def fit_height(self, height):
        short = height < 350
        self._description.setVisible(not short)
        self.layout().setContentsMargins(7, 6 if short else 4, 7, 3 if short else 6)

    def _set_description(self, text):
        self._description.setText(text)
        self.setToolTip(text)
        self.setAccessibleDescription(text)

    def highlight(self, target):
        if self._outline is not None:
            self._outline.retire()
            self._outline = None
        if target is not None:
            scheme = self._owner._dialog.parentWidget().settings.desktop_color_scheme
            self._outline = _TargetOutline(target, scheme=scheme)


class FirstUseGuide(_GuideBar):
    """One step counter for settings and its modal children."""

    def __init__(self, dialog):
        super().__init__(dialog, self)
        self._dialog = dialog
        self._step = 0
        self._child = None
        self.active_bar = self
        dialog.guide_button.clicked.connect(lambda: self.show_step(self._step))

    def advance(self, sender, delta):
        if sender is self.active_bar:
            self.show_step(self._step + delta)

    def update_header(self):
        compact = not self._dialog.category_picker.isHidden()
        self._dialog.page_heading.setVisible(not compact and self.isHidden())
        caption = "使用引导" if self.isHidden() else "回到本步"
        short = "引导" if self.isHidden() else "定位"
        self._dialog.guide_button.setText(short if compact else caption)
        self._dialog.guide_button.setAccessibleName(caption)
        self._dialog.guide_button.setToolTip(caption)

    def show_unavailable(self):
        self.setTitle(f"{self._step + 1}/{len(_GUIDE)}  待开始时配置")
        self._set_description("请在待开始时配置云服务。可以继续查看后面的步骤。")

    def _return_to_settings(self):
        self.active_bar.highlight(None)
        self.active_bar = self
        self._child = None
        self.setEnabled(True)

    def _manual_close(self):
        entry = 7 if self._step < 10 else 10
        self._return_to_settings()
        # Closing the manager must not immediately reopen it.
        self.show_step(entry, enter=False)

    def _close_child(self):
        if self._child is None:
            return True
        child = self._child
        child.finished.disconnect(self._manual_close)
        if not child.close():
            # User-started imports and checks own the dialog until they finish.
            child.finished.connect(self._manual_close)
            self.active_bar._set_description("正在处理本地资料，请完成后再切换步骤。")
            return False
        self._return_to_settings()
        return True

    def _enter_child(self, index, title, text):
        if self._child is None or not self._child.isVisible():
            opener = (self._dialog.open_pack_guide if index < 10
                      else getattr(self._dialog, "browse_materials", None))
            if index >= 10 and opener and not self._dialog.materials.isEnabled():
                opener = None
            child = opener() if opener else None
            if child is None:
                self._set_description("当前无法打开此窗口。可以重试，或继续浏览下一步。")
                return
        if self._child is None:
            self._child = child
            # The window frame and Skip already close a guided window. Avoid nesting another guide.
            child.close_button.hide()
            if index >= 10:
                child.guide_button.hide()
            self.active_bar = _GuideBar(child, self)
            child.layout().insertWidget(0, self.active_bar)
            child.finished.connect(self._manual_close)
            self.setEnabled(False)
        child = self._child
        bar = self.active_bar
        bar.render(index, title, text)
        bar.fit_height(child.height())
        if index < 10:
            child.tabs.setCurrentIndex(index - 8)
            target = child.tabs.tabBar() if index == 8 else child.export_button
        else:
            target = child.import_button if index == 10 else child.staged_button
        child.layout().activate()
        child.fit_content_height()
        bar.highlight(target)
        bar._next.setFocus()
        bar._reveal.start(0)

    def dismiss(self):
        if not self._close_child():
            return
        self.highlight(None)
        self.hide()
        self._step = 0
        self.update_header()

    def show_step(self, index=0, *, enter=True):
        if not self._dialog.navigation.isEnabled() or index < 0:
            return
        if index >= len(_GUIDE):
            self.dismiss()
            return
        # First launch can enter directly without clicking the guide button.
        # A previous page's deferred self-test must not survive either route.
        self._dialog.auto_preflight_waiting_for = None
        title, text, field = _GUIDE[index]
        course = getattr(self._dialog, "course", None)
        if course and course.active:
            if index == 7:
                text = "准备课程教材、范围和个人学习笔记。下一步会打开制作说明。"
            elif index == 9:
                text = "核实定理条件、公式和章节范围，请 AI 编译索引并运行本地自检。"
            elif field == "answer_material_strategy":
                title, text = "核对教材方法", "课程口试根据题目选取教材方法，选材范围已固定。"
            elif field == "index_setup":
                text = "当前项目索引就绪后即可检测推荐字数，不必等其他项目。"
            elif field == "preflight_overview":
                text = "保存设置后点「开始本场」，可在手动问题中输入一道教材题试答。"
        if self._child is not None and (not 8 <= index <= 11 or _GUIDE[self._step][2] != field):
            if not self._close_child():
                return
        self.highlight(None)
        self._step = index
        if not enter and index == 10:
            text = "点「管理本地资料包」可重新打开窗口，也可以继续查看预览和启用步骤。"
        self.render(index, title, text)
        self.update_header()
        if field == "materials" and not hasattr(self._dialog, "materials"):
            field = "project"
        self._dialog.navigator.go_to(field, guided=True)
        if enter and 8 <= index <= 11:
            self._enter_child(index, title, text)
