"""Account queries kept separate from text/image checks and session usage."""

from __future__ import annotations

from datetime import datetime
from threading import Event

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QGroupBox, QLabel, QPushButton, QSizePolicy, QVBoxLayout

from ..answer.service_presets import ANSWER_SERVICE_PRESETS, OPENAI_ENDPOINT
from ..application.balance_routes import saved_balance_routes
from ..application.provider_balance import BalanceResult, BalanceState, balance_accounts
from .dialog_geometry import ActionRows
from .settings_controls import FittedSettingsComboBox, settings_note
from .theme import refresh_widget_property

_OPENAI_BILLING = "https://platform.openai.com/settings/organization/billing/overview"
_ERRORS = {
    BalanceState.NOT_CONFIGURED: "请先保存此账户的密钥",
    BalanceState.KEY_UNREADABLE: "无法读取此账户的密钥",
    BalanceState.CREDENTIAL_REJECTED: "服务拒绝了当前密钥",
    BalanceState.TIMEOUT: "余额查询超时",
    BalanceState.NETWORK_ERROR: "余额查询网络连接失败",
    BalanceState.HTTP_ERROR: "服务暂时无法返回余额",
    BalanceState.INVALID_RESPONSE: "服务返回的余额格式无法读取",
}


def describe_balance(provider, result):
    if not isinstance(result, BalanceResult):
        return "余额查询未完成，请重试", "danger"
    if not result.cleanup_confirmed:
        cause = _ERRORS.get(result.state)
        prefix = f"{cause}。" if cause else ""
        return prefix + "云服务检查尚未确认清理，请完全退出后重新打开", "danger"
    if result.state != BalanceState.SUCCESS:
        return _ERRORS.get(result.state, "请重新选择账户后查询"), "danger"
    if provider == "Kimi" and result.balances:
        amount = result.balances[0]
        state = "可用余额" if result.is_available else "余额不足"
        details = f"现金 {amount.topped_up_balance}，代金券 {amount.granted_balance}"
        text = f"{state} CNY {amount.total_balance}（{details}）"
    else:
        state = "账户可用" if result.is_available else "账户当前不可用"
        amounts = " / ".join(f"{a.currency} {a.total_balance}" for a in result.balances)
        text = f"{state} · {amounts or '服务未返回余额金额'}"
    return text, "success" if result.is_available else "danger"


class AccountBalances(QGroupBox):
    """Listing a platform or selecting a role never dispatches a request."""

    def __init__(self, paths, settings, active):
        super().__init__("账户余额与账单")
        self._paths, self._settings, self._active = paths, settings, active
        self._accounts = ()
        self._revoked = Event()
        layout = QVBoxLayout(self)
        layout.setSpacing(4)
        row = ActionRows(fill_width=True)
        layout.addLayout(row)
        self._captions = {}
        self.selector = FittedSettingsComboBox(self, self._captions)
        self.selector.setSizeAdjustPolicy(self.selector.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.selector.setMinimumContentsLength(8)
        self.selector.setObjectName("balanceAccount")
        self.selector.setAccessibleName("要查询的平台和密钥来源")
        self.selector.currentIndexChanged.connect(self._select)
        row.addWidget(self.selector)
        self.query = QPushButton()
        self.query.setAutoDefault(False)
        self.query.setObjectName("queryDeepSeekBalance")
        row.addWidget(self.query)
        self.console = QPushButton("OpenAI 账单")
        self.console.setAccessibleName("打开 OpenAI API 账单")
        self.console.setAutoDefault(False)
        self.console.setObjectName("openOpenAIBilling")
        self.console.setToolTip("查看浏览器已登录组织的 API 账单，不含 ChatGPT 订阅。")
        self.console.clicked.connect(self._open_console)
        row.addWidget(self.console)
        self.status = QLabel()
        self.status.setObjectName("accountBalanceStatus")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.status)
        self.manual = settings_note("")
        layout.addWidget(self.manual)
        self.refresh()

    def _open_console(self):
        if self._active() and any(route.endpoint == OPENAI_ENDPOINT for route in saved_balance_routes(self._settings())):
            QDesktopServices.openUrl(QUrl(_OPENAI_BILLING))

    def refresh(self):
        settings = self._settings()
        self._accounts = balance_accounts(settings, self._paths)
        self.selector.blockSignals(True)
        self.selector.clear()
        self._captions.clear()
        for account in self._accounts:
            self.selector.addItem(account.title)
            self._captions[account.title] = ("、".join(account.roles),)
        self.selector.blockSignals(False)
        self.selector.setVisible(len(self._accounts) > 1)
        self.query.setVisible(bool(self._accounts))
        self.status.setVisible(bool(self._accounts))
        self._select()

        unsupported = {}
        openai = False
        for route in saved_balance_routes(settings):
            if route.endpoint == OPENAI_ENDPOINT:
                openai = True
            elif not route.provider:
                name = next((item.capabilities.provider for item in ANSWER_SERVICE_PRESETS
                             if item.capabilities and item.matches_endpoint(route.endpoint)), "自定义接口")
                unsupported[name] = None
        self.console.setVisible(openai)
        hints = ["OpenAI 仅查 API 账单。"] if openai else []
        if unsupported:
            hints.append(f"{'、'.join(unsupported)} 请到对应平台查账。")
        self.manual.setText("".join(hints))
        self.manual.setVisible(bool(hints))

    def _select(self):
        self._revoked.set()
        self._revoked = Event()
        if not self._accounts:
            self.setTitle("账户余额与账单")
            self.status.clear()
            return
        account = self._accounts[self.selector.currentIndex()]
        provider = account.route.provider
        self.selector.setToolTip(account.title)
        self.query.setText(f"{provider}余额")
        self.query.setAccessibleName(f"查询{account.title}账户余额")
        self.query.setToolTip(f"只用已保存的{account.title}密钥查询官方账户余额，不发题目。")
        self.setTitle("账户余额与账单" if len(self._accounts) > 1 else f"余额·{'、'.join(account.roles)}")
        self._show("尚未查询", "")

    def _show(self, text, state):
        self.status.setText(text)
        refresh_widget_property(self.status, "state", state)

    def request(self, start, dialog, *, direct=False):
        if not self._active():
            return
        if self._accounts != balance_accounts(self._settings(), self._paths):
            self.refresh()
            self._show("账户已变更，请重新查询。", "warning")
            return
        if not self._accounts:
            return
        if direct and len(self._accounts) > 1:
            self._show("请选择账户后查询余额。", "")
            self.selector.setFocus()
            return
        account = self._accounts[self.selector.currentIndex()].bind(self._paths)
        if account.fingerprint is None:
            self._show(f"{account.title} · 无法读取此账户的密钥", "danger")
            return
        revoked, paths = self._revoked, self._paths

        async def query(*, stop_requested, on_cleanup_failure):
            # The transport can check the selection on its worker thread
            # without touching any QWidget or re-reading a draft.
            return await account.query(paths, stop_requested=lambda: revoked.is_set() or stop_requested(),
                                       on_cleanup_failure=on_cleanup_failure)

        def finish(result):
            if revoked.is_set() or not self._active():
                return
            if (self._accounts != balance_accounts(self._settings(), self._paths)
                    or account.bind(self._paths) != account
                    or isinstance(result, BalanceResult) and result.state == BalanceState.CHANGED):
                self.refresh()
                self._show("账户已变更，请重新查询。", "warning")
                return
            provider = account.route.provider
            message, state = describe_balance(provider, result)
            checked_at = datetime.now().astimezone().strftime("%H:%M:%S")
            self._show(f"{provider} 账户（{'、'.join(account.roles)}） · {message} · 查询于 {checked_at}", state)

        start(dialog, query, self.status, f"正在查询 {account.title} 账户余额…",
              on_result=finish, balance_only=True)
