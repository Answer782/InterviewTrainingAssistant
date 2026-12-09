"""Deterministic, text-only discourse relations shared by assembly and routing.

This is a conservative syntax contract, not a semantic model or an ASR editor.
Clauses are ordered: a final direct stop/closure overrides an earlier invitation;
a later question can reopen the conversation. Quoted/negated commands are not
commands. Context dependence requires an antecedent or an omitted argument,
not a question's length or the mere presence of a technical/WH word.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Relation(str, Enum):
    INCOMPLETE = 'incomplete'
    FEEDBACK = 'feedback'
    END = 'end'
    FOLLOWUP = 'followup'
    NEW_QUESTION = 'new_question'
    TOPIC_CHANGE = 'topic_change'
    REFERENCE = 'reference'


@dataclass(frozen=True, slots=True)
class Discourse:
    relation: Relation
    complete_question: bool = False
    context_dependent: bool = False
    explicit_topic_change: bool = False


_INLINE_CODE_SPAN = r"(?<!`)(?P<backticks>`+)(?!`)[^\n]*?(?<!`)(?P=backticks)(?!`)"
_QUOTED = re.compile(_INLINE_CODE_SPAN + r'|“[^”]*”|「[^」]*」|『[^』]*』|"[^"\n]*"|‘[^’]*’|'
                     r"'[^'\n]*'")
_SPLIT = re.compile(r'[，,。.!！?？;；\n]+')
_SPLIT_WITH_PUNCTUATION = re.compile(f'({_SPLIT.pattern})')
_FEEDBACK = re.compile(r'(?:(?:嗯|啊|呃|哦|喂|会|好|好的|行|对|是|是的|可以|谢谢|明白了|就是|ok)\s*)+', re.I)
_FEEDBACK_PUNCTUATION = re.compile(r'[\s，,。！？!?；;：:]+')
_GREETING = re.compile(r'(?:喂)?(?:(?:老师|各位|面试官)?(?:你好|您好|你们好|大家好)|hello)')
_CALL_AUDIO_CHECK = re.compile(
    r'(?:(?:你|您)(?:现在|那边)?|(?:我|这边)的?)?(?:声音|语音|麦克风)?'
    r'(?:(?:能|可以|能不能|能否)听(?:到|见|清|清楚)(?:我(?:说话|的声音)?|声音)?(?:吗|么)?|'
    r'听(?:得清楚|得见|得到|得清)(?:我(?:说话|的声音)?)?(?:吗|么)|'
    r'(?:声音|语音|麦克风)(?:没有问题|正常|清楚)(?:吗|么))'
)
_OPEN_END = re.compile(r'(?:如何|怎么|为什么|以及|并且|如果|对于|包括|分别|能否|是否|当|在|因为|所以|但是|例如|比如|一个|一种|这个|那个|你们的|你的|它的|请)$')
_ASK = re.compile(r'[？?]|如何|怎么|怎样|怎么样|为什么|为何|请(?:介绍|解释|讲|说|谈)|介绍|解释|谈谈|说说|能否|是否|区别|难点|原理|什么|哪些|多少|几个|几种|几步|啥|[吗呢](?:[？?。！!，,\s]|$)')
_CUT = re.compile(r'(?:换(?:个|一个)?话题|(?:下|另)一个(?:问题|项目)|不谈这个|先不说这个)')
_NON_PROJECT = re.compile(r'(?:为什么|为何)(?:选择|加入|应聘)(?:这家|我们|这个)?(?:公司|岗位)|职业规划|发展方向|(?:对)?(?:这家|我们|这个)?公司(?:业务)?(?:的)?理解|公司业务理解|岗位理解|有什么(?:反问|想问)|有什么问题想问|团队冲突|与同事发生|你的(?:优点|缺点)')
_NEGATED = re.compile(r'不要|不用|不必|别|不想|并非|不是|不谈|不讲|不说|不讨论|不涉及|不使用')
_DEICTIC = re.compile(r'它|这个|那个|这些|那些|这部分|这项|上述|前述|其中|该(?:项目|模块|接口|方法|方案|参数)|刚才|前面|上一(?:个|题)|你(?:们)?(?:的|刚才|之前)|你(?:们)?[^，。？?]{0,8}(?:做|写|定义|实现|测|验|用|设计)|(?:数据流|故障范围|边界条件|参数变化|性能瓶颈|旧状态|时序风险|改进方案).*(?:如何|怎么|怎样|为何|为什么)|具体(?:如何|怎么|怎样)(?:实现|验证|测试|处理|解决|改进)(?:的|呢|吗|的呢)?[？?。!！\s]*$|(?:具体)?(?:如何|怎么|怎样)(?:组织|缩小|测量|避免)[^，,；;。！？!?]{0,20}[？?。!！\s]*$')
# Predicate-first questions omit their subject/object; named-subject questions
# such as "TCP为什么需要握手" do not match this grammar.
_ELLIPTIC = re.compile(r'^(?:(?:嗯|啊|呃|那|那么|然后|所以|等一下|具体|再|分别|是|由|还|请|能否|是否|能不能|可以|继续)\s*)*(?:(?:怎么|如何|怎样)(?:实现|验证|测试|做|处理|定位|解决|选择|改进|设计|实施|组织|缩小|测量|避免|保持|固定|比较)(?:的|呢|吗|的呢|一下)?$|什么来决定|什么决定|做了哪些|写了哪些|定义了|测了|有哪些(?:难点|边界)|难点|代价|取舍|结果)')
_TASK_REQUEST = re.compile(
    r'^(?:(?:那|那么|现在|接下来)\s*)?请\s*(?:你|您)?\s*'
    r'(?:设计|实现|编写|写出|画出|分析|比较|推导|计算|证明|评估|给出)'
    r'(?:一下)?\s*\S+'
)
_EFFECTIVE_FINAL_PUNCTUATION = re.compile(
    r'[\s\u200b\u200c\u200d\u3000，,。．.!！!?？、；;：:…·“”"‘’‘’（）()【】〔〕《》<>]+'
)
_SHORT_FINAL_MAX_CHARS = 5
_SHORT_LOW_INFORMATION_FORMS = frozenset({
    '然后呢',
    '接着呢',
    '那然后呢',
    '这个呢',
    '那个呢',
    '这样呢',
})
_SHORT_QUESTION_FORMS = (
    re.compile(r'^(?:为什么|为何|为啥|什么原因|怎么回事|啥情况|什么情况)$'),
    re.compile(
        r'^(?:怎么|如何|怎样)(?:做|办|写|测|测试|验证|实现|处理|解决|设计|选择|定位|排查|'
        r'改进|判断|保证|避免|优化|理解|区分|回事)$'
    ),
    re.compile(r'^(?:请(?:介绍|说明|解释|讲|说)|介绍一下|说明一下|解释一下|讲一下|说一下|说说|讲讲|谈谈)$'),
    re.compile(r'^(?:多少|几个|几种|谁|哪里|哪儿|何时|对不对|是不是|能不能|行不行)$'),
)


def discourse_text(text: str) -> str:
    """Return a classification view only; callers retain their original text."""
    return _QUOTED.sub('引用内容', str(text)).casefold().strip()


def negated_reference(text: str, start: int) -> bool:
    """Local syntactic negation of a command/anchor, not a sentiment guess."""
    prefix = _SPLIT.split(text[:start])[-1]
    matches = list(_NEGATED.finditer(prefix))
    if not matches:
        return False
    match = matches[-1]
    if re.search(r'而是|但是|不过|但|继续|接着|现在|然后', prefix[match.end():]):
        return False
    # "不是不讲X" is a double negation, not evidence excluding X.
    return not re.search(r'(?:不是|并非)\s*$', prefix[:match.start()])


def is_feedback_only(text: str) -> bool:
    raw = str(text)
    compact = _FEEDBACK_PUNCTUATION.sub('', raw).casefold()
    if not compact or _FEEDBACK.fullmatch(compact) or compact == '呃文':
        return True
    # Audio checks may be emitted as their own sentence or follow a greeting.
    # Require every clause to be conversational so a real question survives.
    for clause in _SPLIT.split(raw.casefold()):
        clause = _FEEDBACK_PUNCTUATION.sub('', clause)
        if (clause and not _FEEDBACK.fullmatch(clause) and not _GREETING.fullmatch(clause)
                and not _CALL_AUDIO_CHECK.fullmatch(clause)):
            return False
    return True


def effective_final_text(text: str) -> str:
    """Return the character view used by the short-final admission gate.

    This is a classification view only.  It removes whitespace and common
    sentence punctuation, but never rewrites or returns the text that is
    persisted/displayed as the raw ASR result.  Technical separators such as
    ``/``, ``+`` and ``-`` are intentionally retained because they carry
    meaning in identifiers like ``A-1`` or ``FPGA/RTL``.
    """

    value = '' if text is None else str(text)
    return _EFFECTIVE_FINAL_PUNCTUATION.sub('', value)


def is_complete_question_semantics(text: str) -> bool:
    """Recognize a short, self-contained question without requiring ``?``.

    The matcher is deliberately narrow.  A question mark is sufficient unless
    the whole utterance is only a feedback filler; otherwise only explicit
    Chinese question/request forms are admitted.  This keeps fragments such
    as ``然后呢`` and bare technical labels out of the paid-request path while
    retaining ``为什么``/``怎么做``/``如何验证``.
    """

    raw = '' if text is None else str(text).strip()
    compact = effective_final_text(raw)
    if not compact or is_feedback_only(raw) or compact in _SHORT_LOW_INFORMATION_FORMS:
        return False
    if '?' in raw or '？' in raw:
        return True
    if re.search(r'(?:吗|呢)$', compact):
        return True
    return any(pattern.fullmatch(compact) for pattern in _SHORT_QUESTION_FORMS)


def should_ignore_short_final(
    text: str,
    *,
    has_merge_context: bool = False,
) -> bool:
    """Return whether a final ASR fragment is too short to start a turn.

    This gate deliberately does *not* discard technical fragments.  A loopback
    final such as ``FPGA`` or ``SPI`` can be a clipped question, a correction,
    or a supplement to the answer currently on screen.  Dropping it makes the
    interview unrecoverable because there is no later source of truth.  Only
    empty input and clear standalone feedback are filtered; endpointing and
    paid-request coalescing remain the assembler's responsibility.
    """

    compact = effective_final_text(text)
    if not compact:
        return True
    if is_feedback_only(text):
        return True
    return False


def is_open_clause(text: str) -> bool:
    return bool(_OPEN_END.search(text.rstrip(' ，,。！？!?；;：:')))


def is_anchored_attribute_question(text: str) -> bool:
    """An already matched catalog anchor supplies an attribute's owner.

    This does not include definitions of the technology itself; it requires
    a possessive design attribute and a choice/validation question.
    """
    return bool(re.search(r'的\s*(?:参数|边界|结果|代价|取舍|难点).*(?:如何|怎么|为什么)', discourse_text(text)))


def is_standalone_definition(text: str) -> bool:
    """Named technology definitions are not evidence of a resume-project turn."""
    view = discourse_text(text)
    if any(_ELLIPTIC.search(c.strip()) for c in _SPLIT.split(view)):
        return False
    if re.search(r'刚才|之前|前面|你们|你的|它|(?:这个|那个|该)项目', view):
        return False
    if not re.search(r'什么是|是什么|定义|基本原理|区别', view):
        return False
    return bool(re.search(r'[a-z][a-z0-9+.#-]*', view) or not _DEICTIC.search(view))


def _direct_end(clause: str) -> bool:
    # Do not interpret a question ABOUT stopping as an instruction to stop.
    if re.search(r'[？?]|如何|怎么|为什么|为何|什么|是否|能否|[吗呢]$|如果|假如|当|意味着|表示|提到|引用内容', clause):
        return False
    head = re.sub(r'^(?:(?:嗯|啊|呃|哦|好|ok|那么|那|今天|现在|先|就|请|你|您|我|我们|咱们|可以)\s*)+', '', clause)
    return bool(re.fullmatch(r'(?:拜拜|再见|到此为止|结束面试|结束本次面试|这样)(?:了|吧)?', head)
                or re.match(r'^(?:停止|暂停)(?:阅读|朗读|回答|解释|说话)(?:了|吧)?$', head)
                or re.match(r'^(?:不要|不用|不必|别|无需)(?:再|这个|那个|继续|往下|往后)*(?:读|念|朗读|回答|解释|说)(?:下去|了|吧)?$', head)
                or re.fullmatch(r'(?:到这里|到这儿|结束)(?:了|吧)?', head))


def analyze_discourse(text: str) -> Discourse:
    view = discourse_text(text)
    if is_feedback_only(view):
        return Discourse(Relation.FEEDBACK)
    parts = _SPLIT_WITH_PUNCTUATION.split(view)
    meaningful = [
        (clause.strip(), punctuation)
        for clause, punctuation in zip(parts[::2], parts[1::2] + [''], strict=True)
        if not is_feedback_only(clause)
    ]
    # A trailing acknowledgement must not change the preceding clause's intent.
    last, punctuation = meaningful[-1] if meaningful else ('', '')
    if last and _direct_end(last) and '?' not in punctuation and '？' not in punctuation:
        return Discourse(Relation.END)
    if is_open_clause(last):
        return Discourse(Relation.INCOMPLETE)
    cut = any(not negated_reference(view, m.start()) for m in _CUT.finditer(view))
    cut = cut or any(not negated_reference(view, m.start()) for m in _NON_PROJECT.finditer(view))
    question = any(
        _ASK.search(clause + ending) or _TASK_REQUEST.search(clause)
        for clause, ending in meaningful
    )
    if cut:
        return Discourse(Relation.TOPIC_CHANGE, question, False, True)
    contextual = not is_standalone_definition(view) and bool(
        _DEICTIC.search(view) or any(_ELLIPTIC.search(clause) for clause, _ in meaningful))
    if question:
        return Discourse(Relation.FOLLOWUP if contextual else Relation.NEW_QUESTION, True, contextual)
    # A nominal acknowledgement can identify the selected project, but routing
    # additionally requires a manifest-label anchor. A random fragment cannot.
    if contextual and re.search(r'^(?:对|是|嗯)?\s*(?:那个|这个|这些|那些|该)', last):
        return Discourse(Relation.REFERENCE, False, True)
    return Discourse(Relation.INCOMPLETE)
