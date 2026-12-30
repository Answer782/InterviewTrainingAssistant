"""Settings-only preview of the recipients of permitted cloud requests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from urllib.parse import urlsplit

from ..answer.service_profile import (
    bound_screenshot_profile,
    is_official_flash,
    normalize_additional_profiles,
    normalize_answer_profile,
    primary_answer_profile,
    route_identity,
    screenshot_reasoning_profile,
)
from ..asr.cloud_protocol import CloudAsrConfig
from ..config import AppSettings
from .balance_routes import balance_providers, saved_balance_routes
from .screenshot_destination import effective_screenshot_profile


@dataclass(frozen=True, slots=True)
class CloudDataFlow:
    purpose: str
    label: str
    recipient: str
    enabled: bool
    categories: tuple[str, ...]
    condition: str


def has_deepseek_service(settings: AppSettings) -> bool:
    return "DeepSeek" in balance_providers(settings)


def probe_profiles(settings: AppSettings, image: bool) -> tuple[tuple[str, dict[str, str], str], ...]:
    """Share routing with the saved checks, including the independent screenshot credential."""
    primary = primary_answer_profile(settings)
    selected = bound_screenshot_profile(settings) if image else {}
    targets = []
    for role, profile in (("首选", primary), ("待命", settings.backup_answer_provider_profile)):
        if not profile:
            continue
        slot = "answer"
        if image:
            if selected and route_identity(selected) == route_identity(profile):
                profile, selected, slot = selected, {}, "screenshot"
            profile = screenshot_reasoning_profile(
                profile, primary, answer_thinking_mode=settings.deepseek_answer_thinking_mode,
                **settings.screenshot_wire_options,
            )
        targets.append((role, profile, slot))
    if selected:
        profile = screenshot_reasoning_profile(
            selected, primary, answer_thinking_mode=settings.deepseek_answer_thinking_mode,
            **settings.screenshot_wire_options,
        )
        targets.append(("截图", profile, "screenshot"))
    return tuple(targets)


def service_preview(settings: AppSettings, values, image_options) -> AppSettings:
    """Validate only route fields without triggering credential checks or a save."""
    primary, image, backup, wait, other = values
    primary = normalize_answer_profile(primary)
    backup = normalize_answer_profile(backup)
    image = normalize_answer_profile(image)
    others = normalize_additional_profiles(other)
    if not primary or backup and route_identity(primary) == route_identity(backup):
        raise ValueError("ANSWER-SERVICE-PROFILE")
    models = [item for item in (primary, backup, *others) if item]
    if len({(item["endpoint"], item["model"]) for item in models}) != len(models):
        raise ValueError("ANSWER-SERVICE-PROFILE")
    return replace(settings, answer_provider_profile=primary,
                   screenshot_answer_provider_profile=image, backup_answer_provider_profile=backup,
                   additional_answer_provider_profiles=others,
                   answer_failover_seconds=wait, **image_options)


def _recipient(profile: dict[str, str], *, summary: bool = False) -> str:
    # Summaries use include_effort=False. A speed tier can change the actual foreground model.
    model = profile["model"] if summary else route_identity(profile)[1]
    return f"{urlsplit(profile['endpoint']).netloc} · {model}"


def _asr_recipient(settings: AppSettings) -> str:
    if not settings.cloud_asr_endpoint:
        return "阿里云百炼（待配置工作空间）"
    try:
        config = CloudAsrConfig(settings.cloud_asr_endpoint, model=settings.asr_model)
    except ValueError:
        return "阿里云百炼（工作空间地址或模型无效）"
    return f"阿里云百炼 · {urlsplit(config.endpoint).hostname} · {config.model}"


def _probe_recipients(settings: AppSettings, image: bool) -> str:
    return "\n".join(f"{role} · {_recipient(profile)}" for role, profile, _ in probe_profiles(settings, image))


def _balance_rows(settings: AppSettings):
    for provider in balance_providers(settings):
        roles = dict.fromkeys(route.role for route in saved_balance_routes(settings) if route.provider == provider)
        yield CloudDataFlow(
            "balance" if provider == "DeepSeek" else "kimi_balance", f"{provider} 账户余额",
            "api.deepseek.com" if provider == "DeepSeek" else "api.moonshot.cn", True,
            (f"所选 {provider} 账户的 API Key",),
            f"手动查询已存账户时发送。可选来源为{'、'.join(roles)}，相同密钥只查一次。",
        )


def cloud_data_flow(settings: AppSettings) -> tuple[CloudDataFlow, ...]:
    """Describe possible payloads for the supplied settings without reading credentials or user data."""
    candidate = settings.effective_candidate_context_mode
    enabled = settings.deepseek_external_enabled
    search = enabled and settings.web_research_enabled
    primary = primary_answer_profile(settings)
    backup_profile = settings.backup_answer_provider_profile
    screenshot_profile = effective_screenshot_profile(settings)
    answer_recipient = _recipient(primary)
    screenshot_recipient = _recipient(screenshot_profile)
    summary_recipient = _recipient(primary, summary=True)
    asr_recipient = _asr_recipient(settings)
    answer_key = "首选答题服务密钥"
    screenshot_key = "所选截图答题服务密钥"
    text_research = not settings.answer_provider_profile or is_official_flash(primary)
    image_research = is_official_flash(screenshot_profile)
    asr_audio = ("面试官回环音频",)
    if candidate != "off":
        asr_audio += ("本人麦克风音频",)
    transcript = ("相关面试官转写",)
    if candidate == "participate":
        transcript += ("相关本人转写",)
    summary_enabled = settings.deepseek_spoken_summary_enabled
    spoken_summary = ("已有的口述摘要",) if summary_enabled else ()
    history = settings.deepseek_context_history_turns
    completed_history = (f"最近至多 {history} 轮完整题答", "已有的题答摘要") if history else ()
    answer_material = {
        "full_pack": "当前项目完整资料正文及固定卡（容量不足时改用宽泛选材）",
        "broad": "当前项目约半份资料正文及固定卡，有效发送量受模型窗口限制",
    }.get(settings.answer_material_strategy, "当前项目资料和固定卡相关内容")
    answer_fields = ("本题文字和手动提示", answer_material, *completed_history, *transcript, *spoken_summary)
    course_notice = (
        "课堂口试中，允许使用本人转写且本人已有发言时，可能另发一次上一题、本人发言和老师新原文判断是否补句。"
        "临时转写可能尚未定稿。该次请求会单独计费。"
        if candidate == "participate" else "")
    backup = ()
    if backup_profile:
        backup = (CloudDataFlow(
            "answer_backup", "待命文字答题", _recipient(backup_profile), enabled,
            (*answer_fields, "待命答题服务密钥"),
            f"待命密钥可用时，首选发出后 {settings.answer_failover_seconds:.1f} 秒仍无正文或正文前请求失败才切换。"
            "首次超时后，首选在待命答完前出字，下一题再试首选。未出字或连续两次超时，本场后续普通题直接用待命。"
            "两路都可能计费。截图和摘要不切换。" + (
                "本场已固定使用待命时，补句判断也走待命。" if course_notice else ""),
        ),)
    return (
        CloudDataFlow("asr", "语音识别", asr_recipient, settings.asr_enabled,
                      (*asr_audio, "适用的项目词表和识别上下文", "百炼语音 API Key"),
                      "配置有效且开场接通后发送已开启声道的音频。"),
        CloudDataFlow("asr_probe", "会前云语音测试", asr_recipient, settings.asr_enabled,
                      ("所选声道的测试音频", "百炼语音 API Key"),
                      "本地试音不上传。手动开启云试音后，发送已保存设备所选声道最多 4 秒的测试音频。"),
        CloudDataFlow("answer", "首选文字答题与原稿核对", answer_recipient, enabled,
                      (*answer_fields, answer_key),
                      "生成文字答案或核对固定原稿时使用，具体内容随题目而定。" + course_notice),
        *backup,
        CloudDataFlow("summary", "口述摘要", summary_recipient, enabled and summary_enabled,
                      (*transcript, "上一份口述摘要（如有）", answer_key),
                      "较早的确认转写需要归纳时发送给首选。"),
        CloudDataFlow("history_summary", "题答摘要", summary_recipient, enabled and bool(history),
                      ("较早的完整题答", "已有的题答摘要", answer_key),
                      "较早题答需要归纳时发送给首选。"),
        CloudDataFlow("screenshot", "截图答题", screenshot_recipient, enabled,
                      ("所提交的截图原图", *transcript, *spoken_summary, screenshot_key),
                      "桌面或手机提交整批截图后发送。普通题切换待命不改变截图接收方。"),
        CloudDataFlow("research", "文字题公开搜索", answer_recipient if text_research else "首选接口未接入搜索",
                      search and text_research,
                      ("从当前问题提取的公开技术词", "问题中提到的当前项目公司名称（如适用）", answer_key),
                      "文字题需要查询公开资料时由首选服务处理。"),
        CloudDataFlow("screenshot_research", "截图题公开搜索",
                      screenshot_recipient if image_research else "截图接口未接入搜索", search and image_research,
                      ("截图题相关搜索词", "公开网页地址"),
                      "截图模型可按题目需要搜索公开资料、读取网页。"),
        CloudDataFlow("automatic_probe", "自动文字自测", answer_recipient, enabled,
                      ("固定测试消息", answer_key),
                      "已授权、允许云端答题且密钥已存时，进入云服务页自动检查已保存的首选。引导浏览不触发。"),
        CloudDataFlow("answer_probe", "手动文字自测", _probe_recipients(settings, False), True,
                      ("固定测试消息", "各受测服务密钥"),
                      "会前已授权且手动点击时，分路测试已保存的模型。缺密钥的路不发送。"),
        CloudDataFlow("image_probe", "手动看图自测", _probe_recipients(settings, True), True,
                      ("合成测试图片", "各受测服务密钥"),
                      "会前已授权且手动点击时，测试已保存的模型。相同请求与密钥只测一次，不截取屏幕。"),
        *_balance_rows(settings),
    )


def cloud_flow_text(settings: AppSettings) -> str:
    rows = []
    for item in cloud_data_flow(settings):
        detail = "、".join(item.categories) + "\n" + item.condition if item.enabled else "此配置下不发送。"
        rows.append(f"{item.label} · {item.recipient}\n{detail}")
    return "\n\n".join(rows)


def editor_probe_text(profile, image) -> str:
    return (
        "会前授权后，点「仅测此模型」只请求当前编辑的接口。可使用编辑框内的密钥。"
        "没有填写时使用对应的已保存密钥。\n\n"
        f"文字自测 · {_recipient(profile)}\n发送固定测试消息。\n\n"
        f"看图自测 · {_recipient(image)}\n只发送合成测试图片，不截取当前屏幕。"
    )
