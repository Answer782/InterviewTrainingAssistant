"""Deterministic boundary for optional public research around DeepSeek answers."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WebRouteDecision:
    """The local decision made before an optional public web lookup."""

    route: str
    should_search: bool
    reason: str


_PERSONAL_PATTERNS = (
    # A company's public job description is searchable. The bare word 岗位
    # says nothing about the candidate's private experience, so keep only
    # phrases that actually refer to personal materials here.
    r"简历|面试资料|个人经历|实习经历|项目经历|我的项目|我的经历",
    r"我负责|我做过|我参与|我实现|我开发|我设计|我验证|我调试|我使用",
    r"你的项目|你的经历|你做过|你负责|介绍一下你|结合我的|根据我的",
    r"本项目|这个项目|该项目|项目中|项目里的|实际工作|团队协作",
)
_EXPLICIT_SEARCH_PATTERNS = (
    r"联网搜索|网页搜索|搜索一下|搜索相关|查一下|查找一下|上网查|上网搜|检索公开|查公开资料",
)
_TIME_SENSITIVE_PATTERNS = (
    r"最新|近期|最近|截至|今年|本月|本季度|当前版本|现行版本|刚发布|新发布",
    r"目前(?:的)?(?:产品|业务|岗位|招聘|官网|公告|进展|版本|政策|数据|市场)",
    r"(?:目前|当前)(?:的)?[^。？?，,]{0,40}(?:岗位|招聘|职位|任职要求)",
    r"官方(?:网站|官网|公告|新闻|招聘|产品|资料|口径)|202[6-9]年",
)


def decide_web_route(
    question: str,
    *,
    local_evidence_sufficient: bool,
    answer_scope: str = "INTERVIEW",
) -> WebRouteDecision:
    """Choose a bounded public lookup route without sending local context.

    The search adapter still receives only the question.  Local resume/project
    evidence is merged later into the DeepSeek answer request, and the answer
    prompt keeps public facts separate from the candidate's confirmed history.
    ``local_evidence_sufficient`` remains in the signature for compatibility.
    The controller must bypass this adapter entirely for terminal local cards;
    dynamic and general-knowledge questions may use the returned bounded route.
    """

    del local_evidence_sufficient

    normalized = " ".join(str(question or "").strip().split())
    if not normalized:
        return WebRouteDecision("context_only", False, "空问题不检索")
    if _matches(normalized, _PERSONAL_PATTERNS):
        return WebRouteDecision(
            "context_only_personal",
            False,
            "个人经历只使用本地确认资料，禁止通过网页补写",
        )
    if _matches(normalized, _EXPLICIT_SEARCH_PATTERNS):
        return WebRouteDecision(
            "public_search_explicit",
            True,
            "用户明确要求联网搜索；只向搜索端发送问题，不发送简历或项目资料",
        )
    if _matches(normalized, _TIME_SENSITIVE_PATTERNS):
        return WebRouteDecision(
            "public_search_freshness",
            True,
            "题目明确涉及最新、当前版本或官方时效信息；只发送原问题，最多等待三秒",
        )
    return WebRouteDecision(
        "context_only_stable",
        False,
        (
            "GENERAL 题保持面试语境但不默认联网"
            if str(answer_scope or "INTERVIEW").upper() == "GENERAL"
            else "稳定技术题优先使用本地资料和模型知识，不增加网页检索延迟"
        ),
    )


def _matches(value: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in patterns)
