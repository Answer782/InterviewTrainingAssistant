"""Identify explicit additional requests without rewriting the interview question."""

import re

from ..answer_preferences import _QUOTED_WORDS

_SENTENCE = re.compile(r"[。？！!?；;\n]+|\.(?=\s|[\u3400-\u9fff]|$)")
_CLAUSE = re.compile(
    r"[，,]+|\s+\b(?:and then|and also|and separately|also|secondly)\b\s+|"
    r"(?=(?:再|以及|另外|然后)(?:问|讲|说|说明|解释|分析|介绍|比较))|"
    r"\s+\band\s+(?=(?:briefly\s+)?(?:explain|define|describe|compare|discuss|summarize)\b)",
    re.IGNORECASE,
)
_SEPARATE_ENGLISH_ACTION = re.compile(r"\s+\b(?:and then|and also|and separately|secondly)\b\s+", re.I)
_ENGLISH_EMBEDDED_QUESTION = re.compile(
    r"^\s*(?:(?:can|could|would|will) you\s+)?(?:please\s+)?(?:briefly\s+)?"
    r"(?:explain|describe|discuss|summarize|tell me)\b"
    r"(?:(?!\band\s+(?:(?:then|also|separately|briefly|please)\s+)*"
    r"(?:explain|define|describe|compare|discuss|summarize)\b)[^.?!;])*?\b"
    r"(?:how|why|whether|what|where|when|which|who|whose|that)\b", re.I,
)
_CHINESE_TOPIC_LEAD = re.compile(r"^(?:请(?:你|您)?\s*)?(?:说明|解释)(?:一下)?(?P<topic>[\w \-]+)$")
_LANGUAGE_QUALIFIER = re.compile(r"\b(?:in|using)\s+(?:English|Chinese)\b", re.I)
_FACT_CHECK = re.compile(r"^(?:你|您)(?:本人|实际|亲自)(?:做|测|验证|接触)过.+吗$")
_INTRO_ROLE_SCOPE = re.compile(r"^(?:补充说明|多说一点)(?:本人|你(?:的)?)?(?:职责|分工|贡献)$")
_REQUEST = re.compile(
    r"请(?:你|您)?(?:简单|简要|先)?(?:说|讲|介绍|展开|回答|解释|分析|比较|说明|定义)|"
    r"(?:先|再|也|分别)(?:讲讲|说说|介绍|说明|解释|回答|分析|比较|谈谈|定义)|"
    r"想听|讲讲|谈谈|说说|介绍一下|为什么|如何|怎样|怎么|什么|哪些|哪种|何时|能否|是否|吗(?:$|[\s。])|"
    r"\b(?:why|how|what|which|when|whether|can you|could you|tell me|"
    r"introduce|explain|compare|describe|define|discuss|summarize)\b",
    re.IGNORECASE,
)
_REQUEST_NEAR_END = re.compile(
    r"[?？]|如何|怎么|什么|哪些|哪[个种一版]|为什么|\b(?:how|why|what|which|explain)\b",
    re.I,
)
_FOLLOWUP = re.compile(
    r"^(?:并且|并|以及|还(?:想|要|请)|另外|然后|再|接着|最后|其次|第二(?:问|个|项)?|"
    r"\b(?:also|then|second|next|separately|in addition)\b)[，,:：\s]*", re.IGNORECASE,
)
_REQUEST_ACTION = re.compile(
    r"^(?:请(?:你|您)?\s*)?(?:补充|讲|说|介绍|回答|解释|分析|比较|说明|定义|问|"
    r"\b(?:explain|compare|describe|define|discuss|summarize|give|tell|cover)\b)",
    re.IGNORECASE,
)
_DEPENDENT = re.compile(
    r"^(?:这些?|那个|该|上述|它|同一|两者|前者|后者|为什么|怎么|如何|"
    r"\b(?:it|this|that|these|those|the former|the latter|why|how)\b)",
    re.IGNORECASE,
)
_SUBJECT_FOLLOWUP = re.compile(
    r"^(?:你|您)(?:想|会|要|能)?(?:怎么|如何|怎样)|"
    r"^how (?:would|do|did|can) you\b", re.IGNORECASE,
)
_EDUCATION = re.compile(
    r"读书(?:时|期间)|在学校|在校(?:时|期间|的|所学)|大学(?:时|期间|的|所学)|"
    r"所学(?:课程|专业)|课程背景|专业背景|学习背景|教育背景|学历|学业|学的专业|上过的(?:基础课|课程)|上过哪些课|"
    r"\b(?:educational background|academic background|your coursework|what you studied|field of study)\b",
    re.IGNORECASE,
)
_PROJECT = re.compile(
    r"项目|实习|在板上|实物|协作经历|做过的|\b(?:project|internship|hands-on work)\b",
    re.IGNORECASE,
)
_OPENING = re.compile(
    r"开场|自我介绍|认识(?:一下)?(?:你|您)|(?:你|您)是什么背景|"
    r"(?<![a-z])(?:opening|intro(?:duction)?|what(?: is|'s) your background)(?![a-z])", re.IGNORECASE,
)
_COMBINE = re.compile(
    r"一起讲|放在一起|分别介绍|\b(?:together|both)\b",
    re.IGNORECASE,
)
_COORDINATION = re.compile(r"和|与|以及|及其|\s+\band\b\s+", re.IGNORECASE)
_DISTRIBUTED_ROLE = re.compile(
    r"(?:分别|各自)(?:用|拿|以|从)(?P<subjects>[^，,。？！；;]{2,80}?)"
    r"(?:为例)?[，,\s]*(?P<request>(?:说说|讲讲|谈谈|说明|介绍).+)",
)
_PERSON = re.compile(r"你|您|本人|自己|\b(?:you|your|yourself)\b", re.IGNORECASE)
_PARTICIPATION = re.compile(r"参与|负责|承担|贡献|做过|做了|完成")
_NEGATION = re.compile(
    r"^(?:(?:今天|现在|这次|本次|这轮|本轮)\s*)?(?:先\s*)?(?:不用|不必|不需要|不要|不介绍|跳过|省略|"
    r"\b(?:skip|omit|don't|no need)\b)",
    re.IGNORECASE,
)
_SPEECH_CHECK = re.compile(
    r"^(?:嗯|喂|你好|您好|请问|现在|我的声音|声音|这边|可以|能|听|你|您|[，,\s])*"
    r"(?:听得见|听得清楚|听见我|听到我(?:的声音)?|听清楚|听得清|听得到)(?:吗|么|[？?\s])*$",
)
_INTRO_TITLE = re.compile(
    r"(?:(?:请(?:你|您)?|先|简单|简要|做(?:个|一下)?)\s*)*(?:自我介绍(?:一下)?|个人介绍|"
    r"介绍(?:一下|下)?(?:你|您)?自己)|(?:(?:please|briefly)\s+)*(?:introduce yourself|"
    r"tell (?:me|us) (?:a little |a bit |something )?about yourself)", re.I,
)
_REQUEST_TIME_WORDS = r"(?:现在|接下来|今天|这次|本次|这轮|本轮)"
_INTRO_REQUEST_TIME = re.compile(rf"^{_REQUEST_TIME_WORDS}\s*")
_CURRENT_REQUEST_AFTER_REPORT = re.compile(rf"{_REQUEST_TIME_WORDS}\s*(?=请)|\bnow\s+(?=please\b)", re.I)
_PAST_QUESTION_REPORT = re.compile(
    r"^(?:我们?\s*)?(?:刚才|前面|上一轮|上次|上一场(?:面试)?)\s*"
    r"(?:(?:我们?|面试官)\s*)?(?:已经|曾经)?(?:问过|问了|提过|提到过)|"
    r"^(?:(?:earlier|last time|in the previous round)[,\s]+)?"
    r"(?:I|we|the (?:previous )?interviewer)\s+(?:(?:already|previously)\s+)?(?:asked|mentioned)\b",
    re.I,
)
_INTRO_ACTION = re.compile(
    r"(?:做|来|给|开始|简单|简要|先|用).{0,12}(?:自我介绍|开场介绍|个人介绍|介绍(?:一下|下)?(?:你|您)?自己)|"
    r"介绍一下(?:你|您)自己|说说(?:你的)?个人情况|\b(?:introduce yourself|brief introduction|"
    r"short (?:personal )?introduction|short account of yourself|tell (?:me|us) about yourself)\b", re.I,
)
_INTRO_PERSON = re.compile(
    r"自我介绍|个人介绍|介绍(?:一下|下)?(?:你|您)自己|"
    r"\b(?:introduce yourself|about yourself|personal introduction)\b", re.I,
)
_INTRO_BACKGROUND = re.compile(
    r"(?:你|您)(?:的|本人|自己)?.{0,12}(?:学业|学习阶段|读的专业|学校生活|上课学|所学|教育背景|"
    r"学习背景|训练背景|亲自做|曾经做|实际做|本人经历)|学校.{0,15}(?:经历|做过|实践|实习|项目)|"
    r"\b(?:your (?:academic background|educational background|training background|degree focus|studies|"
    r"coursework|hands-on experience|study)|you studied|you (?:personally |actually )?built)\b", re.I,
)
_INTRO_BACKGROUND_ACTION = re.compile(
    r"^(?:请(?:你|您)?\s*)?(?:先|从|可以|能|你先).{0,17}(?:聊|说|介绍|谈|挑).{0,30}"
    r"(?:学业|学习阶段|学的专业|学校课程|教育背景|学习背景|训练背景|在校学过|读的什么|读的专业)|"
    r"\b(?:could|can|would) you (?:briefly )?(?:introduce|describe|summarize) (?:your )?"
    r"(?:degree focus|academic background|training background|coursework)\b", re.I,
)
_INTRO_WITHDRAWN = re.compile(
    r"(?:不用|不必|不需要|不谈|跳过|不做|不要|无需|别提)\s*(?:你\s*)?"
    r"(?:再|先|继续|做|给|讲|谈|说|进行|个|一段|一下){0,4}(?:自我介绍|个人介绍|开场介绍)|"
    r"(?:自我介绍|个人介绍|开场介绍).{0,9}(?:可以跳过|先不做|不用|晚点再)|"
    r"\b(?:skip|omit|don't (?:give|do|need)|no need (?:for|to give|to do|to))\s+"
    r"(?:(?:the|a|an|any|personal|self)\s+){0,3}(?:introduction|introduce yourself)\b|"
    r"\b(?:introduction|introduce yourself).{0,9}(?:can wait|is optional)\b", re.I,
)
_INTRO_MENTION = re.compile(r"(?:标题|叫|写(?:着|了|成)|字符串).{0,8}(?:自我介绍|个人介绍)", re.I)
_INTRO_TURN = re.compile(
    _SENTENCE.pattern + r"|[,，]\s*(?=(?:(?:但(?:是)?|不过)\s*)?(?:现在|还是|改一下|actually\b|instead\b))",
    re.I,
)


def asks_for_education(part: str) -> bool:
    return bool(_EDUCATION.search(part))


def asks_for_personal_intro(question: str, parts: tuple[str, ...]) -> bool:
    if not _OPENING.search(question) or not any(
        asks_for_education(part) or _PERSON.search(part) for part in parts
    ):
        return False
    # A quoted label or a step the interviewer skipped does not request personal evidence.
    visible = _QUOTED_WORDS.sub(lambda match: "\0" * len(match[0]), question)
    return any(_OPENING.search(clause) and not _NEGATION.match(clause.lstrip())
               for sentence in _SENTENCE.split(visible) for clause in _CLAUSE.split(sentence))


def late_unpunctuated_retrieval_view(question: str) -> str:
    """Return a late view for supplementing an existing same-pack selection."""
    if len(question) < 260:
        return ""
    head, tail = question[:-192], question[-192:].strip()
    if "?" in head or "？" in head or _REQUEST.search(question[:92]):
        return ""
    return tail if _REQUEST_NEAR_END.search(tail) or _REQUEST.search(tail) else ""


def is_personal_intro_title(title: str) -> bool:
    return bool(_INTRO_TITLE.fullmatch(title.strip().rstrip("。！？.!?").strip()))


def requests_personal_intro_material(question: str) -> bool:
    """Recognize an explicit opening request for the candidate's own background."""
    visible = _QUOTED_WORDS.sub(lambda match: " " * len(match[0]), question)
    requested = False
    for start, end in _spans(_INTRO_TURN, visible):
        sentence = visible[start:end].strip()
        if _INTRO_WITHDRAWN.search(sentence):
            requested = False
        elif not _INTRO_MENTION.search(sentence) and (
            (_INTRO_PERSON.search(sentence) or _INTRO_BACKGROUND.search(sentence))
            and (_INTRO_ACTION.search(sentence) or _INTRO_BACKGROUND_ACTION.search(sentence)
                 or is_personal_intro_title(sentence))
        ):
            requested = True
    return requested


def _spans(separator: re.Pattern[str], text: str):
    start = 0
    for match in separator.finditer(text):
        yield start, match.start()
        start = match.end()
    yield start, len(text)


def _coordinated_background(question: str, visible: str) -> tuple[str, ...]:
    if (not (_OPENING.search(visible) or _COMBINE.search(visible))
            or not (_REQUEST.search(visible) or _REQUEST_ACTION.match(visible))):
        return ()
    for start, end in _spans(_SENTENCE, visible):
        for join in _COORDINATION.finditer(visible, start, end):
            left, right = visible[start:join.start()].strip(), visible[join.end():end].strip()
            if (_EDUCATION.search(left) and _PROJECT.search(right)
                    or _PROJECT.search(left) and _EDUCATION.search(right)):
                if not _NEGATION.match(left) and not _NEGATION.match(right):
                    return question[start:join.start()].strip(), question[join.end():end].strip()
    return ()


def explicit_question_parts(question: str) -> tuple[str, ...]:
    """Return retrieval views only when distinct requests are explicit."""
    # Keep quoted punctuation and commands out of classification, not out of
    # the actual retrieval text. Offsets let us retain the original question.
    visible = _QUOTED_WORDS.sub(lambda match: "\0" * len(match[0]), question)
    parts = []
    for start, end in _spans(_SENTENCE, visible):
        sentence, syntax = question[start:end], visible[start:end]
        distributed = _DISTRIBUTED_ROLE.search(syntax)
        if distributed:
            subject_start, subject_end = distributed.span("subjects")
            subjects = tuple(sentence[subject_start + left:subject_start + right].strip()
                             for left, right in _spans(_COORDINATION, syntax[subject_start:subject_end])
                             if syntax[subject_start + left:subject_start + right].strip())
            if len(subjects) >= 2 and _PERSON.search(distributed["request"]) and _PARTICIPATION.search(distributed["request"]):
                request = sentence[distributed.start("request"):distributed.end("request")]
                parts.extend(f"{subject}。{request}" for subject in subjects)
                if len(parts) >= 4:
                    return tuple(parts[:4])
                continue
        premise = ""
        embedded = _ENGLISH_EMBEDDED_QUESTION.match(syntax)
        lead = _CHINESE_TOPIC_LEAD.fullmatch(parts[0]) if len(parts) == 1 else None
        if embedded and lead and not _REQUEST.search(lead["topic"]) and _LANGUAGE_QUALIFIER.search(syntax):
            # Follow a bilingual topic lead-in into its qualified explanation.
            premise = parts.pop()
        separator = _SEPARATE_ENGLISH_ACTION if embedded else _CLAUSE
        pending_followup = False
        for left, right in _spans(separator, syntax):
            text = sentence[left:right].strip()
            clause = syntax[left:right].strip()
            if not clause or _NEGATION.match(clause) or _SPEECH_CHECK.fullmatch(clause):
                continue
            followup = _FOLLOWUP.match(clause)
            action = clause[followup.end():] if followup else clause
            if not action:
                pending_followup = True
                continue
            marked_followup = pending_followup or followup is not None
            pending_followup = False
            if parts and not marked_followup and (
                    _FACT_CHECK.fullmatch(action)
                    or (_OPENING.search(parts[-1]) and _INTRO_ROLE_SCOPE.fullmatch(action))):
                continue
            report = _PAST_QUESTION_REPORT.match(action)
            if report and not action.endswith(("吗", "么")):
                # Speech may omit the punctuation before the current request.
                restart = _CURRENT_REQUEST_AFTER_REPORT.search(action, report.end())
                if restart is None:
                    premise = text
                    continue
                offset = (followup.end() if followup else 0) + restart.start()
                premise, text = text[:offset].rstrip(), text[offset:]
                clause = action = action[restart.start():]
            if not (_REQUEST.search(clause) or _REQUEST_ACTION.match(action)
                    or is_personal_intro_title(_INTRO_REQUEST_TIME.sub("", action).removesuffix("吧"))):
                premise = text
                continue
            if premise and (embedded or _SUBJECT_FOLLOWUP.match(action)):
                text = f"{premise}，{text}"
            elif parts and _DEPENDENT.match(action):
                text = f"{parts[-1]}。{text}"
            premise = ""
            if text not in parts:
                parts.append(text)
                if len(parts) == 4:
                    return tuple(parts)
    if len(parts) >= 2:
        return tuple(parts)
    return _coordinated_background(question, visible)
