"""Nominate a few bounded candidates from the current pack's existing index."""

import re
from dataclasses import replace

import numpy as np

PRESERVED_NOMINATION_PREFIX = 24
_ADDITIONS = 6
_MINIMUM_SUPPORT = 0.58
# Fitted on the 144 development prompts only. These coefficients use the
# existing body/title/alias scores, not a separately loaded model or corpus.
_WEIGHTS = np.array((
    4.5296935039006385, -0.6594589733662606, 3.160932459387969, 6.786641840990719,
    16.22587300933508, 9.741984719626865, 0.9097644989325149, 2.073239274924639,
))

_OPENING = re.compile(
    r"自我介绍|(?:介绍|讲讲|说说)(?:一下)?(?:你|您)?自己|"
    r"(?:你|您)(?:的)?(?:个人背景|学历|学业|求职方向|岗位方向|毕业院校|教育背景)|"
    r"(?:目前学的|读的|学的|所学的|什么)专业|"
    r"\b(?:introduce yourself|about yourself|your (?:major|background|field of study|intended role|career direction))\b",
    re.I,
)
_OWN_WORK = re.compile(
    r"亲自|本人(?:做|参与|负责)|实际(?:做|参与|负责|用过)|"
    r"你(?:参与|做了|负责)|\b(?:you personally|you actually|your own (?:work|part))\b", re.I,
)
_NEGATED_OPENING = re.compile(
    r"(?:不要|不必|不用|不需要|不想听|别|省略|skip|no need|don't).{0,20}$", re.I,
)
_REQUEST = re.compile(
    r"为什么|如何|怎么|什么|哪些?|哪类|哪种|是否|能否|能不能|吗|咋|请你|请说|请讲|请解释|"
    r"说一说|说明|讲讲|比较|区分|给出|说出|指出|说清|说说|"
    r"\b(?:why|what|how|can you|could you|would you|explain|compare|describe|name|which|distinguish|tell me)\b",
    re.I,
)
_CLAUSE_BOUNDARY = re.compile(
    r"([。？?!；;\n]+|\.(?=\s)|[,，]\s*(?=另(?:外|一个)|再(?:说|谈|解释)|然后|接着|第二)|"
    r"\s+\b(?:and then|then)\b\s+)", re.I,
)
_DEPENDENT = re.compile(
    r"^(?:这(?:个|种|里|时)|该|它|那(?:个|种|里|时)|前(?:者|面)|后者|此时|"
    r"(?:为什么|怎么|如何)(?:它|这个|该|刚才)?(?:[？?])?$|"
    r"\b(?:it|this|that|these|those|the same|what about)\b)", re.I,
)


def _asks_about_candidate(text: str) -> bool:
    opening = _OPENING.search(text)
    if opening and not _NEGATED_OPENING.search(text[:opening.start()]):
        return True
    return bool(_OWN_WORK.search(text) and _REQUEST.search(text))


def nomination_views(question, ordinary_views, topic_anchors):
    """Keep independent clauses and attach context to dependent questions."""
    paragraphs = _CLAUSE_BOUNDARY.split(question, maxsplit=12)
    requests = []
    previous = ""
    for index in range(0, len(paragraphs), 2):
        part = paragraphs[index].strip()
        if not part:
            continue
        ending = paragraphs[index + 1] if index + 1 < len(paragraphs) else ""
        personal = _asks_about_candidate(part)
        named = bool(topic_anchors(part))
        if personal or "?" in ending or "？" in ending or (named and _REQUEST.search(part)):
            if previous and (_DEPENDENT.match(part) or not named and not personal):
                requests.append((f"{previous}。{part}", personal))
            else:
                requests.append((part, personal))
        previous = part
    clauses = tuple(dict.fromkeys(requests))[:6]
    views = tuple(dict.fromkeys((*ordinary_views, *(text for text, _ in clauses))))[:12]
    return views, any(personal for _, personal in clauses)


def nominate(bundle, limit, chunks, fact_keys, confirmed, asks_personal, body, title, heading, relevance, lexical):
    primary = relevance.max(axis=0)
    profile_focus = confirmed if asks_personal else np.zeros_like(confirmed)
    features = np.stack((
        body.max(axis=0), title.max(axis=0), heading.max(axis=0),
        primary, lexical.max(axis=0), relevance[0], profile_focus, confirmed,
    ), axis=-1)
    predicted = features @ _WEIGHTS
    selected = {fact_keys[item.evidence_id]: item for item in bundle.hits[:PRESERVED_NOMINATION_PREFIX]}
    additions = 0
    for ordinal in np.argsort(-predicted, kind="stable"):
        if primary[ordinal] < _MINIMUM_SUPPORT:
            continue
        item = chunks[ordinal]
        fact = fact_keys[item.evidence_id]
        if fact not in selected:
            selected[fact] = replace(item, score=float(primary[ordinal]))
            additions += 1
            if additions == _ADDITIONS:
                break
    for item in bundle.hits[PRESERVED_NOMINATION_PREFIX:]:
        selected.setdefault(fact_keys[item.evidence_id], item)
    return replace(bundle, hits=tuple(selected.values())[:limit])
