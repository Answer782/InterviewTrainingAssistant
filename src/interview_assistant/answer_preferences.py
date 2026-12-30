"""Finite expression choices, frozen per question and independent of facts."""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from typing import Literal

from .audio.buffer_limits import whole_buffer_seconds
from .discourse import _INLINE_CODE_SPAN

ANSWER_DETAIL_LEVELS = ("concise", "standard", "deep")
ANSWER_TONES = ("natural", "technical")
ANSWER_STRUCTURES = ("outline_then_explain", "point_by_point", "conclusion_first")
ANSWER_LANGUAGE_PREFERENCES = ("auto", "zh", "en", "zh_with_english_terms")
DEFAULT_ANSWER_LANGUAGE_PREFERENCE = "zh_with_english_terms"
ANSWER_ORAL_DURATIONS = ("auto", "30s", "60s", "detailed")
ANSWER_CODE_LANGUAGE_GROUPS = (
    ("通用", (("auto", "由题目决定"),)),
    ("硬件与嵌入式", (
        ("systemverilog", "SystemVerilog"), ("verilog", "Verilog"), ("vhdl", "VHDL"),
        ("c_cpp", "C/C++"), ("c", "C"), ("cpp", "C++"), ("assembly", "汇编"),
        ("tcl", "Tcl"), ("matlab", "MATLAB"),
    )),
    ("应用与系统", (
        ("python", "Python"), ("java", "Java"), ("csharp", "C#"), ("go", "Go"),
        ("rust", "Rust"), ("kotlin", "Kotlin"), ("swift", "Swift"), ("dart", "Dart"),
        ("scala", "Scala"), ("lua", "Lua"), ("ruby", "Ruby"), ("php", "PHP"),
    )),
    ("网页与脚本", (
        ("javascript", "JavaScript"), ("typescript", "TypeScript"),
        ("html_css", "HTML / CSS"), ("shell", "Shell"), ("powershell", "PowerShell"),
    )),
    ("数据与数值", (
        ("sql", "SQL"), ("r", "R"), ("julia", "Julia"), ("fortran", "Fortran"),
    )),
)
_CODE_LANGUAGE_LABELS = {
    key: label for _, choices in ANSWER_CODE_LANGUAGE_GROUPS for key, label in choices
}
ANSWER_CODE_LANGUAGES = tuple(_CODE_LANGUAGE_LABELS)
CUSTOM_CODE_LANGUAGE_PREFIX = "custom:"
MAX_CUSTOM_CODE_LANGUAGE_LENGTH = 48
_CUSTOM_CODE_NAME = re.compile(r"[\w][\w +#./()\-]*")
ANSWER_PROJECT_OVERRIDE_CHOICES = {
    "detail_level": ANSWER_DETAIL_LEVELS,
    "structure": ANSWER_STRUCTURES,
    "language_preference": ANSWER_LANGUAGE_PREFERENCES,
}
_ANSWER_CHOICES = (
    ("detail_level", ANSWER_DETAIL_LEVELS),
    ("tone", ANSWER_TONES),
    ("structure", ANSWER_STRUCTURES),
    ("language_preference", ANSWER_LANGUAGE_PREFERENCES),
    ("code_language", ANSWER_CODE_LANGUAGES),
    ("oral_duration", ANSWER_ORAL_DURATIONS),
)

_OUTPUT_LANGUAGE_LABELS = {
    "auto": "随题目语言",
    "zh": "中文",
    "en": "English",
    "zh_with_english_terms": "中文（保留英文术语）",
}
_QUOTED_WORDS = re.compile(
    r"(?m:^[ \t]*(?P<code_fence>`{3,}|~{3,})[^\r\n]*"
    r"(?:\r?\n[\s\S]*?^[ \t]*(?P=code_fence)[ \t]*(?=\r?$)|[\s\S]*\Z))|"
    + _INLINE_CODE_SPAN
    + r"""|“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"|(?<![A-Za-z0-9])'[^'\n]*'(?![A-Za-z0-9])"""
)
_LANGUAGE_WORDS = frozenset({"英文", "英语", "中文", "汉语", "english", "chinese"})
_ENGLISH_EXCLUSION = r"rather\s+than|instead\s+of"
_ENGLISH_NEGATION = r"(?:do\s+not|don['’]t|not|never|" + _ENGLISH_EXCLUSION + r")\s+"
_ENGLISH_NEGATIVE = r"(?P<negative>" + _ENGLISH_NEGATION + r")?"
_ENGLISH_ANSWER_ACTION = (
    r"answer|respond|explain|describe|discuss|introduce|speak|reply|write|"
    r"(?:give|provide)\s+(?:me\s+)?(?:an?\s+|your\s+|the\s+)?(?:answer|response|reply|explanation)"
)
_ENGLISH_POLITE = r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+|请(?:你)?[ \t]*)?"
_ENGLISH_POLITE_RESTART = r"(?:please\b|(?:can|could|would|will)\s+you\b|请(?:你)?)"
_ENGLISH_MANNER_ADVERB = r"(?:briefly|clearly|concisely|fully|quickly|simply|succinctly)"
_ENGLISH_MODIFIERS = rf"(?:(?:also|just|kindly|{_ENGLISH_MANNER_ADVERB})\s+)*"
_ENGLISH_MANNER_ONLY = re.compile(
    rf"{_ENGLISH_MANNER_ADVERB}(?:[ \t]+{_ENGLISH_MANNER_ADVERB})*", re.IGNORECASE,
)
_ENGLISH_ACTION_MANNER = re.compile(
    rf"(?:[ \t]+{_ENGLISH_MANNER_ADVERB}\b)*[ \t]*", re.IGNORECASE,
)
_ENGLISH_SEQUENCE = r"(?:(?:and|but)\s+)?then\s+"
_ENGLISH_POLITE_COORDINATION = rf"\b(?:and|but|or|so)[ \t]+(?={_ENGLISH_POLITE_RESTART})"
_ENGLISH_COORDINATION = rf"{_ENGLISH_POLITE_COORDINATION}|\b(?:{_ENGLISH_SEQUENCE}|(?:and|but)\s+)"
_ENGLISH_ACTION_LEAD = (
    _ENGLISH_POLITE
    + r"(?:" + _ENGLISH_NEGATION + r")?" + _ENGLISH_MODIFIERS
    + r"(?:" + _ENGLISH_ANSWER_ACTION + r"|give|include|provide|show|list|compare|use)\b"
)
_ENGLISH_NEXT_ACTION = rf"(?:{_ENGLISH_COORDINATION}){_ENGLISH_ACTION_LEAD}"
_ENGLISH_LANGUAGE_PREPOSITION = r"(?:in|using)\s+"
_ENGLISH_LANGUAGE_CORRECTION_START = r"but\s+(?:not\s+)?" + _ENGLISH_LANGUAGE_PREPOSITION
_ENGLISH_ONES = r"one|two|three|four|five|six|seven|eight|nine"
_ENGLISH_LENGTH_DEGREE = r"(?:especially|extremely|fairly|particularly|quite|rather|really|relatively|very)"
_ENGLISH_LENGTH_MODIFIER = (
    r"(?:brief|clear|compact|complete|concise|detailed|full|long|plain|short|simple|succinct|"
    r"well[-\u2010\u2011](?:formed|structured))"
)
# Only length and writing-style modifiers can turn a noun into an answer unit.
# In “two different playable characters”, characters are part of the subject.
_ENGLISH_ANSWER_LENGTH = (
    r"(?:in|within|for(?:\s+the\s+next)?)\s+"
    r"(?:(?:at\s+(?:most|least)|(?:no\s+)?(?:more|less|fewer)\s+than|up\s+to|"
    r"under|over|about|around|approximately|exactly)\s+)?"
    rf"(?:[0-9]+(?:\.[0-9]+)?|a(?:\s+few|\s+couple\s+of)?|{_ENGLISH_ONES}|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    rf"(?:(?:[-\u2010\u2011]|[ \t]+)(?:{_ENGLISH_ONES}))?)\s+"
    rf"(?:(?:{_ENGLISH_LENGTH_DEGREE}\s+)?{_ENGLISH_LENGTH_MODIFIER}\s+)?"
    r"(?:words?|sentences?|paragraphs?|characters?|seconds?|minutes?)\b"
)
_ENGLISH_ANSWER_SCOPE = (
    r"for\s+(?:the\s+rest\s+of\s+)?(?:this|the|our)\s+(?:interview|session|conversation|answer|question)\b"
)
_ENGLISH_COORDINATED_STYLE = (
    r"(?:and|but)\s+(?:be|keep\s+(?:it|the\s+answer))\s+"
    r"(?:brief|clear|concise|plain|short|simple|succinct)\b"
)
_ENGLISH_ANSWER_STYLE = rf"(?:{_ENGLISH_MANNER_ADVERB}\b|{_ENGLISH_COORDINATED_STYLE})"
_ENGLISH_LANGUAGE_ADJUNCTS = (
    r"(?:[ \t]+(?:" + "|".join((_ENGLISH_ANSWER_LENGTH, _ENGLISH_ANSWER_SCOPE, _ENGLISH_ANSWER_STYLE)) + r"))*"
)
# Valid code spans have already been masked. A surviving backtick is literal.
_ENGLISH_SENTENCE_BREAKS = r".!?;:。！？；：\r\n\x60"
_ENGLISH_CLAUSE_BREAKS = _ENGLISH_SENTENCE_BREAKS + r",，"
_ENGLISH_DIRECTIVE_START = (
    rf"(?:^|[{_ENGLISH_CLAUSE_BREAKS}]\s*|{_ENGLISH_COORDINATION})(?:then\s+)?"
    + _ENGLISH_POLITE + _ENGLISH_NEGATIVE + _ENGLISH_MODIFIERS
)
_ENGLISH_ACTION_TEXT = rf"(?:(?!{_ENGLISH_NEXT_ACTION})[^{_ENGLISH_CLAUSE_BREAKS}])*?"
_ENGLISH_TOPIC_CLAUSE = r"(?:how|why|whether|what|where|when|which|who|whose)\b"
_ENGLISH_THAT_IS = r"[ \t]+is(?:[ \t]+to[ \t]+say)?[ \t]*[,，]"
_ENGLISH_CONTENT_CONTINUATION = (
    rf"[,，][ \t]*(?:that\b(?!{_ENGLISH_THAT_IS})|{_ENGLISH_TOPIC_CLAUSE})"
)
_CONTENT_CONTINUATION = re.compile(_ENGLISH_CONTENT_CONTINUATION, re.IGNORECASE)
_COMMA = re.compile(r"[,，]")
_ENGLISH_EMBEDDED_TOPIC = re.compile(
    r"\b(?:" + _ENGLISH_TOPIC_CLAUSE + r"|(?:written|spoken|printed|translated)\b)",
    re.IGNORECASE,
)
_ENGLISH_TOPIC_FOLLOWS_LANGUAGE = re.compile(r"[ \t]+" + _ENGLISH_TOPIC_CLAUSE, re.IGNORECASE)
_ENGLISH_TRAILING_PLEASE = re.compile(r"[ \t]+please\s*[.!?。！？]?\s*$", re.IGNORECASE)
_ENGLISH_RESPONSE_ADJUNCT_START = (
    r"(?:except|(?:(?:and|but)\s+)?(?:with|without|using))\s+|"
    r"(?:if\s+possible|so\s+that|as\s+(?:if|though))\b"
)
_ENGLISH_RESPONSE_CONTINUATION = rf"[,，][ \t]*(?:that{_ENGLISH_THAT_IS}|{_ENGLISH_RESPONSE_ADJUNCT_START})"
_ENGLISH_QUALIFIER_FOLLOW = (
    r"$|(?:" + _ENGLISH_EXCLUSION + r")\b|(?:and\s+)?not\s+(?:in|using)\b|"
    + _ENGLISH_LANGUAGE_CORRECTION_START + r"|" + _ENGLISH_RESPONSE_ADJUNCT_START + r"|"
    + _ENGLISH_NEXT_ACTION + r"|(?:only|please)\b|" + _ENGLISH_TOPIC_CLAUSE
)
_ENGLISH_STYLE_AFTER_COMMA = re.compile(rf"[ \t]*{_ENGLISH_COORDINATED_STYLE}", re.IGNORECASE)
_ENGLISH_LANGUAGE_END = (
    rf"(?=[ \t]*(?:[{_ENGLISH_CLAUSE_BREAKS}]|{_ENGLISH_QUALIFIER_FOLLOW}))"
)
_ENGLISH_LANGUAGE_CORRECTION = (
    r"(?:[ \t]*(?:[,，]\s*)?but\s+(?P<correction_negative>(?:not\s+)?)"
    + _ENGLISH_LANGUAGE_PREPOSITION + r"(?P<correction_language>english|chinese)\b"
    + _ENGLISH_LANGUAGE_ADJUNCTS + _ENGLISH_LANGUAGE_END + r")"
)
_ENGLISH_SCOPE_DELIMITER = (
    rf"[{_ENGLISH_SENTENCE_BREAKS}]|{_ENGLISH_POLITE_COORDINATION}|[,，](?=[ \t]*(?:"
    rf"{_ENGLISH_LANGUAGE_CORRECTION_START}(?:english|chinese)\b|"
    + _ENGLISH_SEQUENCE + _ENGLISH_ACTION_LEAD
    + rf"|(?:(?:and|but)\s+)?{_ENGLISH_POLITE_RESTART}))"
)
_ENGLISH_SCOPE_BREAK = re.compile(rf"({_ENGLISH_SCOPE_DELIMITER})", re.IGNORECASE)
_ENGLISH_STANDALONE_TAIL = re.compile(
    rf"[ \t]*(?:{_ENGLISH_SCOPE_DELIMITER}|{_ENGLISH_CONTENT_CONTINUATION}|"
    rf"{_ENGLISH_RESPONSE_CONTINUATION}|{_ENGLISH_QUALIFIER_FOLLOW})",
    re.IGNORECASE,
)
_ENGLISH_FINITE_SUBJECT = (
    r"(?:(?:i|you|he|she|it|we|they|anyone|everyone|someone)(?=[ \t]+[a-z])|"
    r"(?:a|an|the|this|that|these|those|my|your|his|her|its|our|their)[ \t]+[a-z][\w'-]*(?=[ \t]+[a-z])|"
    r"[a-z][\w'-]*(?:[ \t]+[a-z][\w'-]*){0,3}[ \t]+"
    r"(?:can|could|will|would|may|might|must|should|is|are|was|were|has|have|had|do|does|did))\b"
)
_ENGLISH_SO_PURPOSE = rf"so\s+(?:that\b|(?!{_ENGLISH_ACTION_LEAD})(?={_ENGLISH_FINITE_SUBJECT}))"
_ENGLISH_MANNER_CLAUSE = r"as\s+(?:if|though)\b"
_ENGLISH_QUALIFIER_TAIL = (
    rf"(?:except\b|to[ \t]+(?!(?:english|chinese)\b)[a-z]|{_ENGLISH_SO_PURPOSE}|{_ENGLISH_MANNER_CLAUSE})"
)
_ENGLISH_COMMA_QUALIFIER_TAIL = re.compile(
    rf"[ \t]*(?:[,，]|(?:{_ENGLISH_RESPONSE_ADJUNCT_START}|{_ENGLISH_QUALIFIER_TAIL})[^,，]*[,，])",
    re.IGNORECASE,
)
_ENGLISH_SUBORDINATE_TAIL = re.compile(
    rf"\b(?:{_ENGLISH_SO_PURPOSE}|{_ENGLISH_MANNER_CLAUSE}"
    r"|except\s+(?:if|when|where)\b)|"
    r"\bto\s+(?:help|let|allow|enable|[a-z][\w'-]*(?=\s+that\b))\b|"
    + r"\b" + _ENGLISH_LANGUAGE_PREPOSITION + r"(?:english|chinese)\b"
    + _ENGLISH_LANGUAGE_ADJUNCTS
    + rf"(?:[ \t]+|[ \t]*[,，][ \t]*)(?P<qualifier_tail>{_ENGLISH_QUALIFIER_TAIL})",
    re.IGNORECASE,
)
_ENGLISH_SCOPE_ACTION = re.compile(
    rf"(?:^|[,，])[ \t]*(?:then\s+)?{_ENGLISH_POLITE}(?:{_ENGLISH_NEGATION})?{_ENGLISH_MODIFIERS}"
    rf"(?:use\s+(?:english|chinese)\s+to\s+{_ENGLISH_MODIFIERS})?"
    rf"(?:{_ENGLISH_ANSWER_ACTION})\b",
    re.IGNORECASE,
)
# A verb prefix in a noun compound has no independent directive function.
# Preserve ordinary objects such as 表格 and 组合逻辑 after the verb.
_CHINESE_ANSWER_ACTION = (
    r"回答|作答|(?:做(?:一下|下|一个|个|一段|段)?\s*)?自我介绍(?!的|稿|模板|范文|示例)|"
    r"介绍|解释|说明|描述|讲解|分析(?!法)|评析|"
    r"比较(?![器法]|表(?![格现达征示情单述]))|讨论(?!区|组(?![织成合装]))|"
    r"复述|告诉(?:我(?:们)?)?|讲|说|答"
)
_CHINESE_MANNER = r"(?:简要|简短|简洁|扼要|简单|详细|完整|清楚|清晰|具体|直接|逐条|分点)(?:地)?\s*"
_CHINESE_LANGUAGE_BRIDGE = r"(?:来|进行)\s*"
# Share the finite lead-in between the language match and its governing action.
# A manner word alone cannot complete a directive such as “用英语简要版教材”.
_CHINESE_LANGUAGE_ACTION_PREFIX = (
    rf"(?:{_CHINESE_LANGUAGE_BRIDGE}(?:{_CHINESE_MANNER})?"
    rf"|{_CHINESE_MANNER}(?:{_CHINESE_LANGUAGE_BRIDGE})?)?"
)
_CHINESE_MODAL_REQUEST = r"能否|能不能|可否|可不可以|是否可以|可以"
_CHINESE_SCOPE_ACTION = re.compile(
    rf"(?:^|[,，])[ \t]*(?:请问[ \t]*)?(?:(?:{_CHINESE_MODAL_REQUEST})[ \t]*)?"
    r"(?:(?:请|麻烦)(?:你)?[ \t]*)?"
    rf"(?:{_CHINESE_MANNER})?(?:(?:(?:不要|别|勿)?(?:使用|用|以)|不用)[ \t]*"
    rf"(?:英文|英语|中文|汉语|english|chinese)[ \t]*{_CHINESE_LANGUAGE_ACTION_PREFIX})?"
    rf"(?:{_CHINESE_ANSWER_ACTION})",
    re.IGNORECASE,
)
_CONTENT_CLAUSE = re.compile(
    rf"\b(?:{_ENGLISH_TOPIC_CLAUSE}|that\b(?!{_ENGLISH_THAT_IS}))[ \t]+(?={_ENGLISH_FINITE_SUBJECT})"
    r"|为什么|为何|是否|能否|如何|怎么|怎样|何时|哪里",
    re.IGNORECASE,
)
_REPORTED_ACTION = re.compile(
    r"(?P<english>\b(?:say(?:s|ing)?|said|tell(?:s|ing)?|told|writ(?:e|es|ing|ten)|wrote|"
    r"repl(?:y|ies|ied|ying)|"
    r"(?:answer|ask|claim|describ|explain|mention|quot|repeat|report|respond|stat)(?:e[sd]?|s|ed|ing)?)\b)"
    r"|(?:说(?:道)?|写道|问道|提到|表示|告诉(?:我们|他们|你|我)?|要求)(?:了)?",
    re.IGNORECASE,
)
_REPORTED_ARGUMENTS = re.compile(
    # The reporting action may take a recipient noun phrase. A finite verb,
    # conjunction or preposition begins a different attachment.
    r"(?:[ \t]+(?!(?:and|or|but|as|that|in|to|for|from|of|about|with|without|"
    r"can|could|will|would|may|might|must|should|is|are|was|were|has|have|had|do|does|did)\b)"
    r"[a-z][\w'’-]*)*(?:[ \t]+that)?",
    re.IGNORECASE,
)
_CHINESE_CLAUSE_RESTART = re.compile(
    r"[,，][ \t]*(?:(?:并(?:且)?|然后|随后|接着|最后|再|但(?:是)?|不过|另外|还是|改(?:为|成)?)[ \t]*)?$"
)
_CHINESE_CONDITIONAL_LEAD = re.compile(
    r"[ \t]*(?:请问[ \t]*)?(?:如果|假如|假设|若是?|倘若|要是|即使|哪怕|除非|只有|只要|每当)"
)
_CHINESE_TIME_CLAUSE_END = re.compile(r"(之前|之后|以前|以后|的时候|之时|[前后时])[ \t]*(?=[,，])")
_CHINESE_TIME_CLAUSE_LEAD = re.compile(r"[ \t]*(?:当(?![前下然])|在|等到)")
_CHINESE_REQUEST_LEAD = re.compile(rf"[ \t]*(?:请(?!问)|麻烦|{_CHINESE_MODAL_REQUEST})")
_CHINESE_LANGUAGE_DIRECTIVES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(?:请\s*)?(?:(?P<negative>不用|(?:不要|别|勿|而不是|而非)\s*(?:请\s*)?(?:使用|用|以))|(?:使用|用|以))\s*"
    r"(?P<language>英文|英语|中文|汉语|english|chinese)\s*"
    rf"(?:{_CHINESE_LANGUAGE_ACTION_PREFIX}(?:{_CHINESE_ANSWER_ACTION})"
    rf"|(?:{_CHINESE_LANGUAGE_BRIDGE})?(?:$|[，,：:。！？.!?]))",
    r"(?:^|[，,。;；])\s*(?:请\s*)?(?P<negative>不要|不用|别|勿)?\s*"
    r"(?:请(?:你)?(?:做(?:一个|一段)?)?)?\s*"
    r"(?P<language>英文|英语|中文|汉语)\s*(?:版)?(?:回答|作答|自我介绍)",
))
_ENGLISH_LANGUAGE_QUALIFIER = (
    _ENGLISH_LANGUAGE_PREPOSITION + r"(?P<language>english|chinese)\b" + _ENGLISH_LANGUAGE_ADJUNCTS
)
_ENGLISH_LANGUAGE_DIRECTIVES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    rf"(?P<standalone>^|[{_ENGLISH_CLAUSE_BREAKS}]|(?<=[\u4e00-\u9fff])\s+)\s*"
    + _ENGLISH_POLITE + r"(?P<negative>not\s+)?"
    + rf"(?P<qualifier>{_ENGLISH_LANGUAGE_QUALIFIER})"
    + _ENGLISH_LANGUAGE_CORRECTION + r"*",
    # A separate action starts its own instruction. A bare "but in/using"
    # attached to a valid qualifier corrects the language of this instruction.
    _ENGLISH_DIRECTIVE_START + r"(?:" + _ENGLISH_ANSWER_ACTION + r")\s+"
    + r"(?P<subject>" + _ENGLISH_ACTION_TEXT + r")(?P<qualifier_negative>\bnot\s+)?\b"
    + _ENGLISH_LANGUAGE_QUALIFIER + _ENGLISH_LANGUAGE_END + _ENGLISH_LANGUAGE_CORRECTION + r"*",
    _ENGLISH_DIRECTIVE_START + r"use\s+(?P<language>english|chinese)\s+to\s+"
    + _ENGLISH_MODIFIERS + r"(?:" + _ENGLISH_ANSWER_ACTION + r")\b"
    + rf"(?:{_ENGLISH_ACTION_TEXT}{_ENGLISH_LANGUAGE_CORRECTION}+)?",
))


def _is_reporting_action(before: str) -> bool:
    action = None
    for candidate in _REPORTED_ACTION.finditer(before):
        action = candidate
    if action is None:
        return False
    arguments = before[action.end():]
    return bool(_REPORTED_ARGUMENTS.fullmatch(arguments)) if action["english"] else not arguments


@dataclass(frozen=True, slots=True)
class _DirectiveScope:
    start: int
    source: str
    visible_source: str
    action_start: int
    action_end: int
    content_start: int | None
    chinese_action: bool
    commas: tuple[int, ...]
    time_clause_endings: dict[int, str]

    def governs(self, match: re.Match[str], *, chinese_form: bool) -> bool:
        parts = match.groupdict()
        first = max(0, match.start() - self.start)
        language_start, language_end = (index - self.start for index in match.span("language"))
        comma = first < len(self.source) and self.source[first] in ",，"
        previous_index = bisect_left(self.commas, first) - 1
        previous_comma = self.commas[previous_index] if previous_index >= 0 else -1
        before_start = max(self.action_end, previous_comma + 1)
        in_topic = self.content_start is not None and self.content_start < language_start
        terminal_request = _ENGLISH_TRAILING_PLEASE.fullmatch(self.source, language_end) is not None

        standalone = parts.get("standalone")
        if standalone is not None:
            if standalone.isspace() and in_topic:
                return terminal_request
            qualifier_end = match.end("qualifier") - self.start
            # Discover the attachment before deciding whether the text after a
            # comma is a valid continuation. A governing action can take a
            # noun, recipient or content clause after its language insertion.
            tail = _ENGLISH_COMMA_QUALIFIER_TAIL.match(self.source, qualifier_end)
            if tail is not None:
                close = tail.end() - 1
                follows_action = (self.action_start >= 0 and
                                  first == _ENGLISH_ACTION_MANNER.match(self.source, self.action_end).end())
                if self.action_start == close or follows_action:
                    return True
                if comma:
                    if self.action_start >= 0 and _ENGLISH_STYLE_AFTER_COMMA.match(self.source, close + 1):
                        return True
                    if (_is_reporting_action(self.source[before_start:first].rstrip())
                            or _CONTENT_CONTINUATION.match(self.source, close)):
                        return False
            after_qualifier = self.visible_source[qualifier_end:]
            if (after_qualifier.startswith((" ", "\t"))
                    and (_ENGLISH_SCOPE_ACTION.match(after_qualifier)
                         or _CHINESE_SCOPE_ACTION.match(after_qualifier))
                    and not _is_reporting_action(self.source[before_start:first].rstrip())):
                return True
            return _ENGLISH_STANDALONE_TAIL.match(self.visible_source, qualifier_end) is not None

        restart = comma or (
            previous_comma >= self.action_end
            and _CHINESE_CLAUSE_RESTART.fullmatch(self.source, previous_comma, first) is not None
        )
        if chinese_form and not comma:
            clause_start = previous_comma + 1
            if _CHINESE_CONDITIONAL_LEAD.match(self.source, clause_start, first):
                return False
            # An unqualified lead-in can describe when the next action takes
            # place. A direct request may itself ask about events before it.
            next_comma = bisect_right(self.commas, language_end)
            if next_comma < len(self.commas):
                ending = self.time_clause_endings.get(self.commas[next_comma])
                if (ending and not _CHINESE_REQUEST_LEAD.match(self.source, clause_start, language_start)
                        and (ending not in {"前", "后", "时"}
                             or _CHINESE_TIME_CLAUSE_LEAD.match(self.source, clause_start, first))):
                    return False
        # The object begins immediately after the governing Chinese verb.
        # A second courtesy phrase inside that object is still content.
        in_object = self.chinese_action and chinese_form and first >= self.action_end
        if (in_topic or in_object) and (not chinese_form or not restart) and not terminal_request:
            return False
        if not restart and _is_reporting_action(self.source[before_start:first].rstrip()):
            return False

        subject = (parts.get("subject") or "").strip()
        if not subject or _ENGLISH_MANNER_ONLY.fullmatch(subject):
            return True
        # A language between an existing object and its next topic clause
        # describes that object unless the answer has its own explicit request.
        return not (_ENGLISH_TOPIC_FOLLOWS_LANGUAGE.match(self.source, language_end)
                    or (_ENGLISH_EMBEDDED_TOPIC.search(subject) and not terminal_request))


def _scoped_directive_view(view: str) -> tuple[str, list[int], list[_DirectiveScope]]:
    # Explicit restarts can end dependent content. An ordinary conjunction
    # may still coordinate actions that share the content clause's subject.
    pieces = _ENGLISH_SCOPE_BREAK.split(view)
    starts, contexts = [], []
    offset = 0
    for index in range(0, len(pieces), 2):
        source = pieces[index]
        chinese_action = _CHINESE_SCOPE_ACTION.search(source)
        english_action = _ENGLISH_SCOPE_ACTION.search(source)
        action = min((item for item in (chinese_action, english_action) if item is not None),
                     key=lambda item: item.start(), default=None)
        action_end = action.end() if action else 0
        scope = source
        for tail in _ENGLISH_SUBORDINATE_TAIL.finditer(source):
            if tail["qualifier_tail"]:
                start = tail.start("qualifier_tail")
            elif action is not None and tail.start() >= action_end:
                start = tail.start()
            else:
                # A leading purpose can introduce the main imperative.
                continue
            scope = scope[:start] + " " * (len(scope) - start)
            break
        content = _CONTENT_CLAUSE.search(scope, action_end)
        starts.append(offset)
        contexts.append(_DirectiveScope(
            offset, source, scope, action.start() if action else -1, action_end,
            content.start() if content else None, action is not None and action is chinese_action,
            tuple(mark.start() for mark in _COMMA.finditer(source)),
            {mark.end(): mark[1] for mark in _CHINESE_TIME_CLAUSE_END.finditer(source)},
        ))
        pieces[index] = scope
        offset += len(scope)
        if index + 1 < len(pieces):
            offset += len(pieces[index + 1])
    return "".join(pieces), starts, contexts


def is_answer_code_language(value: object) -> bool:
    if type(value) is not str:
        return False
    if value in _CODE_LANGUAGE_LABELS:
        return True
    if not value.startswith(CUSTOM_CODE_LANGUAGE_PREFIX):
        return False
    name = value.removeprefix(CUSTOM_CODE_LANGUAGE_PREFIX)
    return (0 < len(name) <= MAX_CUSTOM_CODE_LANGUAGE_LENGTH and name == name.strip()
            and _CUSTOM_CODE_NAME.fullmatch(name) is not None)


@dataclass(frozen=True, slots=True)
class AnswerExpressionPreferences:
    """Only presentation choices; none can authorize different facts or scope."""

    detail_level: str = "standard"
    tone: str = "natural"
    structure: str = "conclusion_first"
    language_preference: str = "auto"
    code_language: str = "auto"
    oral_duration: str = "auto"

    def __post_init__(self) -> None:
        for name, allowed in _ANSWER_CHOICES:
            value = getattr(self, name)
            if name == "code_language":
                valid = is_answer_code_language(value)
            else:
                valid = type(value) is str and value in allowed
            if not valid:
                raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")

    def choice_index(self) -> int:
        """Encode the finite choices for an atomic worker snapshot."""
        index = 0
        for name, choices in _ANSWER_CHOICES:
            value = getattr(self, name)
            if name == "code_language" and value.startswith(CUSTOM_CODE_LANGUAGE_PREFIX):
                value = "auto"
            index = index * len(choices) + choices.index(value)
        return index

    @classmethod
    def from_choice_index(cls, index: int) -> AnswerExpressionPreferences:
        values = {}
        for name, choices in reversed(_ANSWER_CHOICES):
            index, selected = divmod(index, len(choices))
            values[name] = choices[selected]
        if index:
            raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")
        return cls(**values)

    @classmethod
    def from_settings(cls, settings: object, *, project_id: str | None = None) -> AnswerExpressionPreferences:
        """Snapshot the original settings owner; no mutable reference escapes."""
        if project_id is None:
            project_id = getattr(settings, "active_project_id", "")
        project_languages = getattr(settings, "answer_project_code_languages", {})
        overrides = getattr(settings, "answer_project_overrides", {})
        if type(project_languages) is not dict or type(overrides) is not dict:
            raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")
        project = overrides.get(project_id, {})
        if type(project) is not dict:
            raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")
        return cls(
            detail_level=project.get("detail_level", getattr(settings, "answer_detail_level", "standard")),
            tone=getattr(settings, "answer_tone", "natural"),
            structure=project.get("structure", getattr(settings, "answer_structure", "conclusion_first")),
            language_preference=project.get("language_preference", getattr(settings, "answer_language_preference", "auto")),
            code_language=project_languages.get(project_id, "auto"),
            oral_duration=getattr(settings, "answer_oral_duration", "auto"),
        )

    def dynamic_answer_language(self, question: str, detected: str) -> str:
        """Apply the session default to prose without changing fixed-card routing."""
        explicit = explicit_answer_language(question)
        if explicit is not None:
            return explicit
        if self.language_preference == "auto":
            return detected
        return "zh" if self.language_preference == "zh_with_english_terms" else self.language_preference


class AnswerPreferenceSlot:
    """Publish the current question preferences without a lock the worker can hold."""

    _INDEX_BITS = 16
    _INDEX_MASK = (1 << _INDEX_BITS) - 1

    def __init__(self, context, initial: AnswerExpressionPreferences, *, final_delay_ms: int = 500,
                 recovery_buffer_seconds: float = 10.0) -> None:
        # Speech timing is sampled per admitted final, independently of the
        # expression preferences frozen for the entire logical question.
        self._final_delay = context.RawValue("I", final_delay_ms)
        self._recovery_seconds = context.RawValue("I", self._whole_seconds(recovery_buffer_seconds))
        width = 4 * (MAX_CUSTOM_CODE_LANGUAGE_LENGTH + len(CUSTOM_CODE_LANGUAGE_PREFIX)) + 1
        self._custom = (context.RawArray("c", width), context.RawArray("c", width))
        self._state = context.RawValue("I", 0)
        self.write(initial)

    def read_final_delay_ms(self) -> int:
        return self._final_delay.value

    @staticmethod
    def _whole_seconds(value):
        return whole_buffer_seconds(value)

    def read_recovery_buffer_seconds(self) -> int:
        return self._recovery_seconds.value

    def write(self, preferences: AnswerExpressionPreferences, *, final_delay_ms: int | None = None,
              recovery_buffer_seconds: float | None = None) -> None:
        if recovery_buffer_seconds is not None:
            self._recovery_seconds.value = self._whole_seconds(recovery_buffer_seconds)
        if final_delay_ms is not None:
            self._final_delay.value = final_delay_ms
        version = ((self._state.value >> self._INDEX_BITS) + 1) & self._INDEX_MASK
        code_language = preferences.code_language
        custom = code_language.encode("utf-8") if code_language.startswith(CUSTOM_CODE_LANGUAGE_PREFIX) else b""
        # The desktop alone writes, and it publishes only after the inactive buffer is ready.
        self._custom[version % 2].value = custom
        self._state.value = (version << self._INDEX_BITS) | preferences.choice_index()

    def read(self) -> AnswerExpressionPreferences:
        while True:
            state = self._state.value
            custom = self._custom[(state >> self._INDEX_BITS) % 2].value
            if state == self._state.value:
                break
        preferences = AnswerExpressionPreferences.from_choice_index(state & self._INDEX_MASK)
        return replace(preferences, code_language=custom.decode("utf-8")) if custom else preferences


def explicit_answer_language(question: str) -> Literal["zh", "en"] | None:
    """Recognize output directions without treating a language noun as one."""
    def classify_quote(match: re.Match[str]) -> str:
        if match["code_fence"] is not None:
            return "引用内容"
        backticks = match["backticks"]
        delimiter_width = len(backticks) if backticks else 1
        quoted = match[0][delimiter_width:-delimiter_width].strip()
        # A quoted language name can still be an argument of an actual command.
        # A quoted command or UI caption is just content being discussed.
        return quoted if quoted.casefold() in _LANGUAGE_WORDS else "引用内容"

    text, starts, contexts = _scoped_directive_view(_QUOTED_WORDS.sub(classify_quote, question).strip())
    directives: list[tuple[int, Literal["zh", "en"]]] = []
    for pattern in (*_CHINESE_LANGUAGE_DIRECTIVES, *_ENGLISH_LANGUAGE_DIRECTIVES):
        chinese_pattern = pattern in _CHINESE_LANGUAGE_DIRECTIVES
        for match in pattern.finditer(text):
            scope = bisect_right(starts, match.start("language")) - 1
            if not contexts[scope].governs(match, chinese_form=chinese_pattern):
                continue
            parts = match.groupdict()
            correction = parts.get("correction_language")
            english = (correction or parts["language"]).lower() in {"英文", "英语", "english"}
            negative = (
                parts.get("correction_negative") if correction
                else parts["negative"] or parts.get("qualifier_negative")
            )
            if negative:
                english = not english
            directives.append((match.end(), "en" if english else "zh"))
    if directives:
        return max(directives, key=lambda item: item[0])[1]
    if question.strip().lower() in {"english", "英文", "英语"}:
        return "en"
    if question.strip().lower() in {"chinese", "中文", "汉语"}:
        return "zh"
    return None


def _code_language_rules(code_language: str) -> str:
    if code_language == "auto":
        return "代码题默认按题面、给定代码与执行环境判断编程语言和版本。"
    if code_language.startswith(CUSTOM_CODE_LANGUAGE_PREFIX):
        priority = f"「{code_language.removeprefix(CUSTOM_CODE_LANGUAGE_PREFIX)}」"
    else:
        priority = _CODE_LANGUAGE_LABELS[code_language]
    return (
        f"仅在代码题未限定编程语言且题意兼容时，优先使用当前项目设置的 {priority}。"
        "题面指定的语言、标准版本或应分析的现有代码优先，不能擅自改写为优先语言；"
        "版本按给定环境判断，缺少必要信息时说明所用假设。"
    )


def expression_rules(preferences: AnswerExpressionPreferences) -> str:
    """Trusted wording policy, never derived from arbitrary prompt text."""
    if type(preferences) is not AnswerExpressionPreferences:
        raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")
    ordinary, complex_target = {
        "concise": ("120–220", "250–420"),
        "standard": ("300–500", "500–800"),
        "deep": ("550–750", "850–1100"),
    }[preferences.detail_level]
    depth = {
        "concise": "简答围绕结论与最必要的理由。每个要点用一两句答完，省略可选背景、例子和延伸。",
        "standard": "标准回答给出结论、关键原因或步骤，以及最影响判断的成立条件。例子只选一个最贴题的。",
        "deep": "详细回答从结论走到机制或步骤。题目允许展开时，补一个具体例子、一个实际取舍和重要失效边界。"
                "用题目相关细节充实答案，避免重复结论和添加无关背景。",
    }[preferences.detail_level]
    duration = {
        "auto": (f"普通动态中文回答通常约{ordinary}字，复杂题通常约{complex_target}字；"
                 "这些范围用于组织口述，简单题答清即可，避免为了达到下限而重复内容。"),
        "30s": "普通动态题按约30秒组织，中文参考90–150字，英语参考50–75词。"
               "若详略档的细节装不下，优先满足这次口述时长，再保留最能支撑结论的理由。",
        "60s": "普通动态题按约60秒组织，中文参考180–290字，英语参考100–145词。"
               "在关键结论和理由之外，多交代一个贴题例子、实施步骤或成立条件。详略档的内容取舍按此时长安排。",
        "detailed": "普通动态题可完整展开。按所选详略决定保留多少步骤、例子和边界。",
    }[preferences.oral_duration]
    structure = (
        "第一句用口语直接回答最重要的问题，再用短段说明原因和依据。简单追问一两句就能答清时直接结束。"
        "只有复杂多问题才编号，按照面试官提问的顺序讲，省去目录和重复总结。"
        if preferences.structure == "conclusion_first" else
        "多要点题先用简短编号完整句交代答案骨架。开头集中列完所有关键结论，提纲阶段先留出解释。"
        "空一行后再按同一顺序解释原因、条件或例子。单一结论直接说，后文避免逐字复述提纲。"
        if preferences.structure == "outline_then_explain" else
        "按有效小问逐点回答，每点先给结论并紧接必要解释。完成这一点再进入下一点。"
        "开头直接讲第一个要点，省去全题提纲和重复总结。"
    )
    tone = (
        "使用自然口语和可直接说出口的完整句子。短句多用具体动词，把先后和因果顺着讲出来，"
        "像当面解释给面试官听，同时保留必要的准确术语。"
        if preferences.tone == "natural" else
        "表述正式。明确点出术语、可核对的前提与技术判断，用完整陈述说明因果，"
        "少用口头语和含糊代词，依然适合现场口述。"
    )
    return (
        "\n【本题动态回答要求】\n"
        "当前题明确的长度、语言和结构要求优先。其余情况下，用以下已选设定组织实际正文。"
        "按长度安排多少内容，按详略取舍细节，按结构决定信息顺序，按表达方式组织句子。"
        "个人事实、来源边界及全部有效子问始终保留。\n"
        + duration + depth + "\n" + structure + "\n" + tone + "\n"
        + "代码、公式、计算过程和必要边界按题意保留。简单确认直接答清，多问先保证每问都有实质回答。"
        + _code_language_rules(preferences.code_language)
        + {
            "zh": "中文正文优先选常见中文术语，代码、标准名和必要缩写保留原样。",
            "zh_with_english_terms": "中文正文保留关键英文专业术语及缩写。首次提及时给对应中文含义，"
                                     "题面明确的术语表达要求优先。",
        }.get(preferences.language_preference, "")
        + "\n选中的固定卡使用当前已审核表达版本，保持其完整内容和已审结构。"
        "自我介绍保留原稿长度和完整内容，不因长期详略偏好缩写。没有适用原稿时，按独立的完整自我介绍组织，按题面要求控制篇幅。\n"
    )


def screenshot_expression_rules(preferences: AnswerExpressionPreferences) -> str:
    """Image tasks keep their type-specific structure and complete solution."""
    if type(preferences) is not AnswerExpressionPreferences:
        raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")
    if replace(preferences, oral_duration="auto") == AnswerExpressionPreferences():
        return ""
    detail = {
        "concise": "解释紧凑，保留解题所需步骤，不重复题面和背景。",
        "standard": "解释关键思路、成立条件和必要步骤。",
        "deep": "解释关键推导、方案理由及必要边界，不添加无关背景。",
    }[preferences.detail_level]
    tone = ("表达自然直接。" if preferences.tone == "natural"
            else "表述正式，术语、单位、因果和条件表达严谨。")
    language = _OUTPUT_LANGUAGE_LABELS[preferences.language_preference]
    return (
        "本次截图表达偏好：" + detail + tone
        + (f"题面未明确要求回答语言时，默认使用{language}。"
           if preferences.language_preference != "auto" else "")
        + ("用中文作答时保留英文专业术语、缩写和标识符；题面明确的术语表达要求优先。"
           if preferences.language_preference == "zh_with_english_terms" else "")
        + _code_language_rules(preferences.code_language)
        + "仍按题型组织，不机械套用普通口语答案的字数或编号模板；"
        "完整代码、公式、有效子问、题目约束和必要结论不能省略。"
    )
