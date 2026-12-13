"""Settings-only preview of which categories can reach each cloud service."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from ..answer.service_profile import DEFAULT_DEEPSEEK_MODEL
from ..config import AppSettings


@dataclass(frozen=True, slots=True)
class CloudDataFlow:
    purpose: str
    label: str
    recipient: str
    enabled: bool
    categories: tuple[str, ...]
    condition: str


def cloud_data_flow(settings: AppSettings) -> tuple[CloudDataFlow, ...]:
    """Describe possible payloads for the supplied settings without inspecting user content."""
    candidate = settings.effective_candidate_context_mode
    deepseek = settings.deepseek_external_enabled
    deepseek_key = "DeepSeek API Key"
    answer_profile = settings.answer_provider_profile
    screenshot_profile = settings.screenshot_answer_provider_profile or answer_profile
    answer_recipient = (f"{urlsplit(answer_profile['endpoint']).hostname} · {answer_profile['model']}"
                        if answer_profile else "DeepSeek")
    screenshot_recipient = (
        f"{urlsplit(screenshot_profile['endpoint']).hostname} · {screenshot_profile['model']}"
        if screenshot_profile else "DeepSeek"
    )
    answer_key = "所选文字答题服务密钥" if answer_profile else deepseek_key
    screenshot_key = "所选截图答题服务密钥" if screenshot_profile else deepseek_key
    asr_audio = ("面试官回环音频",)
    if candidate != "off":
        asr_audio += ("本人麦克风音频",)
    transcript = ("相关面试官转写",)
    if candidate == "participate":
        transcript += ("相关本人转写",)
    summary_enabled = settings.deepseek_spoken_summary_enabled
    spoken_summary = ("已有的口述摘要",) if summary_enabled else ()
    completed_history = ("最近所选数量的完整题答", "已有的题答摘要") if settings.deepseek_context_history_turns else ()
    answer_material = {
        "full_pack": "当前项目完整资料正文及固定卡",
        "broad": "当前项目约半份资料正文及固定卡，有效发送量受模型窗口限制",
    }.get(settings.answer_material_strategy, "当前项目资料和固定卡相关内容")
    return (
        CloudDataFlow("asr", "语音识别", "阿里云百炼", True,
                      (*asr_audio, "适用的项目词表和识别上下文", "百炼语音 API Key"),
                      "开场接通后发送已开启声道的音频。"),
        CloudDataFlow("asr_probe", "会前云语音测试", "阿里云百炼", True,
                      ("所选声道的测试音频", "百炼语音 API Key"),
                      "手动确认云语音测试后，发送所选声道最多 4 秒的测试音频。"),
        CloudDataFlow("answer", "文字答题与原稿核对", answer_recipient, deepseek,
                      ("本题文字和手动提示", answer_material, *completed_history, *transcript, *spoken_summary, answer_key),
                      "生成文字答案或核对固定原稿时使用，具体内容随题目而定。"),
        CloudDataFlow("summary", "口述摘要", answer_recipient, deepseek and summary_enabled,
                      (*transcript, "上一份口述摘要（如有）", answer_key),
                      "较早的确认转写需要归纳时发送。"),
        CloudDataFlow("screenshot", "截图答题", screenshot_recipient, deepseek,
                      ("所提交的截图原图", *transcript, *spoken_summary, screenshot_key),
                      "截图提交后发送本批图像和相关口述。"),
        CloudDataFlow("research", "公开资料研究", "DeepSeek", deepseek and settings.web_research_enabled,
                      ("从当前问题提取的公开技术词", "问题中提到的当前项目公司名称（如适用）", deepseek_key),
                      ("已配置官方 DeepSeek 密钥，并且文字问题符合公开资料研究条件时发送。"
                       if answer_profile else "文字问题符合公开资料研究条件时发送。")),
        CloudDataFlow("screenshot_research", "截图题公开搜索", "DeepSeek",
                      deepseek and settings.web_research_enabled and not screenshot_profile
                      and settings.deepseek_model == DEFAULT_DEEPSEEK_MODEL,
                      ("截图题相关搜索词", "公开网页地址"),
                      "内置 Flash 可按题目需要搜索公开资料、读取网页。关闭公开搜索后不提供这两项工具。"),
        CloudDataFlow("answer_probe", "文字模型自测", answer_recipient, deepseek,
                      ("固定测试消息", answer_key),
                      "手动自测或内置服务自动检查时发送，不包含面试内容。"),
        CloudDataFlow("image_probe", "看图模型自测", screenshot_recipient, deepseek,
                      ("合成测试图片", screenshot_key),
                      "手动测试看图能力时发送，不截取当前屏幕。"),
        CloudDataFlow("balance", "DeepSeek 余额刷新", "DeepSeek", True, (deepseek_key,),
                      "手动刷新且保存了密钥时发送。"),
    )
