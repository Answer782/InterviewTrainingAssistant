"""Verified starting points for compatible answer profiles and their controls."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

ULTRAFAST_ACCESS_NOTE = "Ultrafast 需接口支持并开通权限。请向服务商确认。"
_QWEN_WORKSPACE_EXAMPLE = "https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
OPENAI_ENDPOINT = "https://api.openai.com/v1"
DEEPSEEK_ENDPOINT = "https://api.deepseek.com"
DEEPSEEK_ENDPOINTS = (DEEPSEEK_ENDPOINT, DEEPSEEK_ENDPOINT + "/v1")
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_OPENAI_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_OPENAI_TIERS = (("Fast", "priority"),)
_OPENAI_NOTE = "Fast 请求优先处理，可能加价。首字时间也受网络和排队影响。"
_OPENAI_SOL_56_NOTE = "Fast 请求优先处理，可能加价。Ultrafast 需开通 API 权限。"
_CLAUDE_NOTE = "Fast 请求加速输出，可能加价，需账户开通。思考档位可单独选择。"
_CLAUDE_TIERS = (("Fast", "fast"),)
_GOOGLE_NOTE = "想更快出答案，可以选较低思考档位。"
_MINIMAX_NOTE = "想更快出答案，可以选低思考档位。模型始终会思考。"
_QWEN_NOTE = "请填百炼工作空间地址。关闭思考可快答，复杂题建议开启。"
_QWEN_LEGACY_ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_KIMI_NOTE = "选择高速版会切换模型并按高速版计费。思考档位可单独选择。"
_KIMI_TIERS = (("标准版", "standard"), ("高速版", "highspeed"))
KIMI_TIER_MODELS = {"standard": "kimi-k3.1-pro", "highspeed": "kimi-k3.1-pro-highspeed"}
_KIMI_ENDPOINT = "https://api.moonshot.cn/v1"
_KIMI_EFFORTS = ("low", "high", "max")


@dataclass(frozen=True)
class ModelCapabilities:
    """Documentation snapshot, never used to assert account access or raise a local budget."""

    provider: str
    source: str
    context: str = ""
    maximum_output: str = ""
    cache: str = ""
    text: bool = True
    image: bool | None = None
    streaming: bool = True
    reviewed: str = "2026-12-12"

    @property
    def summary(self) -> str:
        def state(flag):
            return "待核实" if flag is None else "支持" if flag else "不支持"

        return (f"{self.provider} · 文档核对 {self.reviewed}\n"
                f"文字{state(self.text)}，看图{state(self.image)}，流式{state(self.streaming)}。\n"
                f"上下文 {self.context or '待核实'}，最大输出 {self.maximum_output or '待核实'}，"
                f"缓存{self.cache or '待核实'}。")


_OPENAI = ModelCapabilities("OpenAI", "https://github.com/openai/openai-python/tree/main/src/openai/types")
_CLAUDE = ModelCapabilities("Anthropic", "https://github.com/anthropics/anthropic-sdk-python/tree/main/src/anthropic/types")
_GEMINI = ModelCapabilities("Google", "https://github.com/google-gemini/cookbook/blob/main/quickstarts/"
                            "Get_started_OpenAI_Compatibility.ipynb")
_MINIMAX = ModelCapabilities("MiniMax", "https://platform.minimaxi.com/docs/api-reference/text-openai-api.md",
                             context="1,000,000", image=True)
_KIMI = ModelCapabilities("月之暗面", "https://platform.kimi.com/docs/guide/kimi-k3-1-pro-quickstart.md",
                          context="1,048,576", maximum_output="1,048,576（含窗口限制）", cache="自动前缀", image=True)
_QWEN = ModelCapabilities("阿里云百炼", "https://help.aliyun.com/zh/model-studio/qwen4-max",
                          context="1,000,000", maximum_output="131,072（思考时 262,144）",
                          cache="支持显式和隐式", image=True)
_DEEPSEEK = ModelCapabilities("DeepSeek", "https://api-docs.deepseek.com/quick_start/pricing",
                              context="1M", maximum_output="384K", cache="支持", image=True)


@dataclass(frozen=True)
class AnswerServicePreset:
    label: str
    model: str
    endpoint: str = ""
    reasoning_efforts: tuple[str, ...] = ()
    service_tiers: tuple[tuple[str, str], ...] = ()
    endpoint_example: str = ""
    note: str = ""
    effort_field: str = "reasoning_effort"
    speed_field: str = "service_tier"
    capabilities: ModelCapabilities | None = None

    @property
    def capability_hint(self) -> str:
        """Declare request options separately from the user's live service checks."""
        efforts = "、".join(label for label, _ in self.effort_options) or "由服务决定"
        speeds = "、".join(label for label, _ in self.service_tiers) or "由服务决定"
        summary = self.capabilities.summary + "\n" if self.capabilities else ""
        return (f"{summary}可请求的思考档位为{efforts}，速度为{speeds}。\n"
                "文字和看图分别自测，实际档位以服务返回为准。")

    @property
    def effort_options(self) -> tuple[tuple[str, str], ...]:
        labels = {"none": "关闭思考（快答）", "enabled": "开启思考"}
        if self.endpoint == DEEPSEEK_ENDPOINT:
            labels.update(low="开启思考（低）", high="开启思考（高）", max="开启思考（最高）")
        return tuple((labels.get(token, token), token) for token in self.reasoning_efforts)

    def matches_endpoint(self, endpoint: str) -> bool:
        if self.endpoint == DEEPSEEK_ENDPOINT:
            return endpoint.strip().rstrip("/") in DEEPSEEK_ENDPOINTS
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


DEEPSEEK_FLASH_PRESET = AnswerServicePreset(
    "DeepSeek Flash", "deepseek-flash", DEEPSEEK_ENDPOINT, ("none", "low", "high", "max"),
    note="关闭思考可更快开始回答。计算题可选择思考档位。", capabilities=_DEEPSEEK,
)

ANSWER_SERVICE_PRESETS = (
    AnswerServicePreset("OpenAI · GPT-6.3 Astra", "gpt-6.3-astra",
                        OPENAI_ENDPOINT, _OPENAI_EFFORTS, _OPENAI_TIERS,
                        note=_OPENAI_NOTE + "具体档位和看图权限请分别自测。",
                        capabilities=ModelCapabilities(
                            "OpenAI", "https://github.com/openai/openai-python/blob/main/src/openai/types/shared/chat_model.py")),
    AnswerServicePreset("OpenAI · GPT-6.2 Astra", "gpt-6.2-astra",
                        OPENAI_ENDPOINT, _OPENAI_EFFORTS, _OPENAI_TIERS, note=_OPENAI_NOTE, capabilities=_OPENAI),
    AnswerServicePreset("OpenAI · GPT-6.2 Sol", "gpt-6.2-sol",
                        OPENAI_ENDPOINT, ("low", "medium", "high", "xhigh"), _OPENAI_TIERS,
                        note=_OPENAI_NOTE, capabilities=_OPENAI),
    AnswerServicePreset("OpenAI · GPT-5.6 Sol", "gpt-5.6-sol",
                        OPENAI_ENDPOINT, _OPENAI_EFFORTS, (*_OPENAI_TIERS, ("Ultrafast", "ultrafast")),
                        note=_OPENAI_SOL_56_NOTE, capabilities=_OPENAI),
    AnswerServicePreset("Claude · Fable 5.2", "claude-fable-5-2",
                        ANTHROPIC_BASE_URL, ANTHROPIC_EFFORTS, _CLAUDE_TIERS, note=_CLAUDE_NOTE, speed_field="speed",
                        capabilities=_CLAUDE),
    AnswerServicePreset("Claude · Opus 5.5", "claude-opus-5-5",
                        ANTHROPIC_BASE_URL, ANTHROPIC_EFFORTS, _CLAUDE_TIERS, note=_CLAUDE_NOTE, speed_field="speed",
                        capabilities=_CLAUDE),
    AnswerServicePreset("Google · Gemini 4 Neon", "gemini-4-neon",
                        "https://generativelanguage.googleapis.com/v1beta/openai", ("low", "medium", "high", "xhigh"),
                        note=_GOOGLE_NOTE, capabilities=_GEMINI),
    AnswerServicePreset("MiniMax · M4", "MiniMax-M4",
                        "https://api.minimax.cn/v1", ("low", "medium", "high", "xhigh", "max"), note=_MINIMAX_NOTE,
                        capabilities=_MINIMAX),
    AnswerServicePreset("Kimi · K3.1 Pro", KIMI_TIER_MODELS["standard"], _KIMI_ENDPOINT, _KIMI_EFFORTS,
                        _KIMI_TIERS, note=_KIMI_NOTE, speed_field="model", capabilities=_KIMI),
    AnswerServicePreset("Kimi · K3.1 Pro（高速）", KIMI_TIER_MODELS["highspeed"], _KIMI_ENDPOINT, _KIMI_EFFORTS,
                        _KIMI_TIERS, note=_KIMI_NOTE, speed_field="model", capabilities=_KIMI),
    DEEPSEEK_FLASH_PRESET,
    AnswerServicePreset("阿里云 · Qwen4 Max", "qwen4-max", reasoning_efforts=("none", "enabled"),
                        endpoint_example=_QWEN_WORKSPACE_EXAMPLE, note=_QWEN_NOTE, effort_field="enable_thinking",
                        capabilities=_QWEN),
)


def find_answer_preset(profile: Mapping[str, str]) -> AnswerServicePreset | None:
    """Match a catalog model on its official API route."""
    model = profile.get("model", "").strip()
    endpoint = profile.get("endpoint", "")
    return next((preset for preset in ANSWER_SERVICE_PRESETS
                 if preset.model == model and preset.matches_endpoint(endpoint)), None)
