"""Match saved API routes, never model names, to supported billing services."""

from __future__ import annotations

from dataclasses import dataclass

from ..answer.service_presets import DEEPSEEK_ENDPOINT, DEEPSEEK_ENDPOINTS

KIMI_ENDPOINT = "https://api.moonshot.cn/v1"


@dataclass(frozen=True, slots=True)
class BalanceRoute:
    role: str
    endpoint: str
    slot: str
    source: str
    native: bool = False

    @property
    def provider(self) -> str:
        if self.endpoint in DEEPSEEK_ENDPOINTS:
            return "DeepSeek"
        return "Kimi" if self.endpoint == KIMI_ENDPOINT else ""


def saved_balance_routes(settings):
    """Mirror the role and key owner in session_host, including independent screenshot keys."""
    primary = settings.answer_provider_profile
    if not primary:
        yield BalanceRoute("首选", DEEPSEEK_ENDPOINT, "answer", "", native=True)
    for role, profile in (("首选", primary), ("待命", settings.backup_answer_provider_profile),
                          ("截图", settings.screenshot_answer_provider_profile),
                          *((f"其他{i}", item) for i, item in enumerate(settings.additional_answer_provider_profiles, 1))):
        if profile:
            yield BalanceRoute(role, profile["endpoint"].rstrip("/"),
                               "screenshot" if role == "截图" else "answer", profile.get("credential_source", ""))


def balance_providers(settings) -> tuple[str, ...]:
    """Safe for the main window and data preview. No local key access or HTTP imports."""
    return tuple(dict.fromkeys(route.provider for route in saved_balance_routes(settings) if route.provider))


def balance_button_text(settings) -> str:
    providers = balance_providers(settings)
    if not providers:
        return ""
    return f"{providers[0]} 余额" if len(providers) == 1 else "选择余额账户"
