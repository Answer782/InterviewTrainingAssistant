"""Verified starting points for compatible answer profiles and their controls."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

ULTRAFAST_ACCESS_NOTE = "Ultrafast 需接口支持并开通权限。请向服务商确认。"
_QWEN_WORKSPACE_EXAMPLE = "https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
_OPENAI_ENDPOINT = "https://api.openai.com/v1"
_OPENAI_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_OPENAI_TIERS = (("Fast", "priority"),)
_OPENAI_NOTE = "Fast 出字更快，费用更高。"
_OPENAI_SOL_56_NOTE = "Fast 和 Ultrafast 会增加用量。Ultrafast 需开通 API 权限。"
_CLAUDE_NOTE = "Fast 提升输出速度，费用更高，需账户开通。常用思考档位仍可单独选择。"
_CLAUDE_TIERS = (("Fast", "fast"),)
_GOOGLE_NOTE = "想更快出答案，可以选较低思考档位。"
_MINIMAX_NOTE = "想更快出答案，可以选低思考档位。模型始终会思考。"
_QWEN_NOTE = "请填百炼工作空间地址。关闭思考可快答，复杂题建议开启。"
_QWEN_LEGACY_ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_KIMI_NOTE = "高速版出字更快，按高速版计费。也可单独降低思考档位。"
_KIMI_TIERS = (("标准版", "standard"), ("高速版", "highspeed"))
_KIMI_ENDPOINT = "https://api.moonshot.cn/v1"
_KIMI_EFFORTS = ("low", "high", "max")


@dataclass(frozen=True)
class AnswerServicePreset:
    label: str
    model: str
    endpoint: str = ""
    reasoning_efforts: tuple[str, ...] = ()
    service_tiers: tuple[tuple[str, str], ...] = ()
    endpoint_example: str = ""
    note: str = ""

    @property
    def effort_options(self) -> tuple[tuple[str, str], ...]:
        labels = {"none": "关闭思考（快答）", "enabled": "开启思考"}
        return tuple((labels.get(token, token), token) for token in self.reasoning_efforts)

    def matches_endpoint(self, endpoint: str) -> bool:
        if self.endpoint:
            return endpoint.strip().rstrip("/") == self.endpoint
        if endpoint.strip().rstrip("/") in ("", _QWEN_LEGACY_ENDPOINT):
            return True
        try:
            parts = urlsplit(endpoint)
        except ValueError:
            return False
        return (parts.scheme == "https" and parts.path.rstrip("/") == "/compatible-mode/v1"
                and parts.username is None and parts.password is None and not (parts.query or parts.fragment)
                and bool(parts.hostname and parts.hostname.endswith(".maas.aliyuncs.com")))


ANSWER_SERVICE_PRESETS = (
    AnswerServicePreset("OpenAI · GPT-6.2 Astra", "gpt-6.2-astra",
                        _OPENAI_ENDPOINT, _OPENAI_EFFORTS, _OPENAI_TIERS, note=_OPENAI_NOTE),
    AnswerServicePreset("OpenAI · GPT-6.2 Sol", "gpt-6.2-sol",
                        _OPENAI_ENDPOINT, _OPENAI_EFFORTS, _OPENAI_TIERS, note=_OPENAI_NOTE),
    AnswerServicePreset("OpenAI · GPT-5.6 Sol", "gpt-5.6-sol",
                        _OPENAI_ENDPOINT, _OPENAI_EFFORTS, (*_OPENAI_TIERS, ("Ultrafast", "ultrafast")),
                        note=_OPENAI_SOL_56_NOTE),
    AnswerServicePreset("Claude · Fable 5.2", "claude-fable-5-2",
                        "https://api.anthropic.com/v1", _OPENAI_EFFORTS, _CLAUDE_TIERS, note=_CLAUDE_NOTE),
    AnswerServicePreset("Claude · Opus 5.5", "claude-opus-5-5",
                        "https://api.anthropic.com/v1", _OPENAI_EFFORTS, _CLAUDE_TIERS, note=_CLAUDE_NOTE),
    AnswerServicePreset("Google · Gemini 4 Neon", "gemini-4-neon",
                        "https://generativelanguage.googleapis.com/v1beta/openai", ("low", "medium", "high", "xhigh"),
                        note=_GOOGLE_NOTE),
    AnswerServicePreset("MiniMax · M4", "MiniMax-M4",
                        "https://api.minimax.cn/v1", ("low", "medium", "high", "xhigh", "max"), note=_MINIMAX_NOTE),
    AnswerServicePreset("Kimi · K3.1 Pro", "kimi-k3.1-pro", _KIMI_ENDPOINT, _KIMI_EFFORTS,
                        _KIMI_TIERS, note=_KIMI_NOTE),
    AnswerServicePreset("Kimi · K3.1 Pro（高速）", "kimi-k3.1-pro-highspeed", _KIMI_ENDPOINT, _KIMI_EFFORTS,
                        _KIMI_TIERS, note=_KIMI_NOTE),
    AnswerServicePreset("阿里云 · Qwen4 Max", "qwen4-max", reasoning_efforts=("none", "enabled"),
                        endpoint_example=_QWEN_WORKSPACE_EXAMPLE, note=_QWEN_NOTE),
)


def find_answer_preset(profile: Mapping[str, str]) -> AnswerServicePreset | None:
    """Match a catalog model on its official API route."""
    model = profile.get("model", "").strip()
    endpoint = profile.get("endpoint", "")
    return next((preset for preset in ANSWER_SERVICE_PRESETS
                 if preset.model == model and preset.matches_endpoint(endpoint)), None)
