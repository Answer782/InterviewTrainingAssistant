"""Conservative turn endpointing and question-trigger policy."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

from ..domain import SpeakerLabel


AUTO_SUBMIT_WAIT_DEFAULT_MS = 500
SUPPLEMENT_MIN_WAIT_DEFAULT_MS = 1_000
SUPPLEMENT_MAX_WAIT_DEFAULT_MS = 10_000
UNFINISHED_PAUSE_DEFAULT_MS = 1_200


def _validate_ms(name: str, value: int, *, low: int, high: int, step: int | None = None) -> int:
    if type(value) is not int or not low <= value <= high or (step is not None and value % step):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


class QuestionCategory(StrEnum):
    PROJECT = "project"
    KNOWLEDGE = "knowledge"
    BEHAVIORAL = "behavioral"
    FOLLOW_UP = "follow_up"
    STATEMENT = "statement"
    CODE = "code"
    CLARIFICATION = "clarification"


@dataclass(frozen=True, slots=True)
class EndpointPolicy:
    # A valid interviewer endpoint is actionable even when ASR returned a
    # fragment.  Keep the endpoint in the user's 0.8--1.2 s operating band.
    normal_pause_ms: int = 800
    unfinished_pause_ms: int = UNFINISHED_PAUSE_DEFAULT_MS
    maximum_wait_ms: int = 2500
    auto_submit_wait_ms: int = AUTO_SUBMIT_WAIT_DEFAULT_MS

    def __post_init__(self) -> None:
        _validate_ms("normal_pause_ms", self.normal_pause_ms, low=0, high=600_000)
        _validate_ms("unfinished_pause_ms", self.unfinished_pause_ms, low=200, high=5_000, step=100)
        _validate_ms("maximum_wait_ms", self.maximum_wait_ms, low=0, high=600_000)
        _validate_ms("auto_submit_wait_ms", self.auto_submit_wait_ms, low=100, high=10_000, step=100)

    @classmethod
    def from_settings(cls, settings) -> "EndpointPolicy":
        return cls(normal_pause_ms=settings.endpoint_pause_ms,
                   unfinished_pause_ms=settings.unfinished_pause_ms,
                   maximum_wait_ms=settings.maximum_turn_wait_ms,
                   auto_submit_wait_ms=settings.interviewer_final_delay_ms)

    @property
    def interviewer_final_delay_ms(self) -> int:
        """Compatibility spelling used by settings/diagnostic consumers."""
        return self.auto_submit_wait_ms


@dataclass(frozen=True, slots=True)
class SupplementPolicy:
    """Immutable per-session supplement window.

    The lower bound keeps a short continuation in the current candidate. The
    upper bound is the last point at which a supplement may still be judged.
    """

    min_wait_ms: int = SUPPLEMENT_MIN_WAIT_DEFAULT_MS
    max_wait_ms: int = SUPPLEMENT_MAX_WAIT_DEFAULT_MS

    def __post_init__(self) -> None:
        _validate_ms("supplement_min_wait_ms", self.min_wait_ms, low=1_000, high=10_000, step=100)
        _validate_ms("supplement_max_wait_ms", self.max_wait_ms, low=1_000, high=10_000, step=100)
        if self.min_wait_ms > self.max_wait_ms:
            raise ValueError("supplement_min_wait_ms must not exceed supplement_max_wait_ms")

    @classmethod
    def from_settings(cls, settings) -> "SupplementPolicy":
        return cls(settings.interviewer_supplement_min_wait_ms,
                   settings.interviewer_supplement_max_wait_ms)

    @property
    def interviewer_supplement_min_wait_ms(self) -> int:
        return self.min_wait_ms

    @property
    def interviewer_supplement_max_wait_ms(self) -> int:
        return self.max_wait_ms


@dataclass(frozen=True, slots=True)
class TranscriptPiece:
    text: str
    speaker: SpeakerLabel
    confidence: float
    is_final: bool
    monotonic_ms: int


@dataclass(frozen=True, slots=True)
class TurnResult:
    text: str
    speaker: SpeakerLabel
    confidence: float
    committed_at_ms: int
    auto_trigger_allowed: bool


class TurnDetector:
    def __init__(self, policy: EndpointPolicy | None = None) -> None:
        self.policy = policy or EndpointPolicy()
        self._pieces: list[TranscriptPiece] = []
        self._started_ms: int | None = None
        self._last_speech_ms: int | None = None
        self._last_piece_ms: int | None = None

    def accept(self, piece: TranscriptPiece, speech_active: bool = True) -> tuple[TurnResult, ...]:
        text = piece.text.strip()
        if not text:
            return ()
        if self._started_ms is None:
            self._started_ms = piece.monotonic_ms
        if self._pieces and not self._pieces[-1].is_final:
            # ASR partials are revisions of the same unstable suffix, not
            # separate turns.  Replace them until a final segment arrives.
            self._pieces[-1] = piece
        else:
            self._pieces.append(piece)
        self._last_piece_ms = piece.monotonic_ms
        if speech_active:
            self._last_speech_ms = piece.monotonic_ms
        # Partial text only updates the display and endpoint state.
        if not piece.is_final:
            return ()
        return ()

    def tick(self, now_ms: int, speech_active: bool = False) -> tuple[TurnResult, ...]:
        if not self._pieces or self._started_ms is None:
            return ()
        last_speech = self._last_speech_ms or self._last_piece_ms or self._started_ms
        silence_ms = max(0, now_ms - last_speech) if not speech_active else 0
        age_ms = max(0, now_ms - self._started_ms)
        # Punctuation/completeness is a classification result, not an
        # endpoint gate.  Interviewers commonly pause after a statement,
        # open clause, or ASR-truncated fragment; all valid text must enter
        # the ordinary commit path at the same silence boundary.
        # A partial ASR suffix is explicitly allowed a longer unfinished
        # pause. Final text still uses the responsive normal endpoint.
        threshold = (self.policy.unfinished_pause_ms
                     if self._pieces and not self._pieces[-1].is_final
                     else self.policy.normal_pause_ms)
        if silence_ms >= threshold or age_ms >= self.policy.maximum_wait_ms:
            return self._commit_if_ready(now_ms, force=True)
        return ()

    def commit_now(self, now_ms: int) -> tuple[TurnResult, ...]:
        return self._commit_if_ready(now_ms, force=True)

    def cancel_current(self) -> None:
        self._pieces.clear()
        self._started_ms = None
        self._last_speech_ms = None
        self._last_piece_ms = None

    def _commit_if_ready(self, now_ms: int, force: bool) -> tuple[TurnResult, ...]:
        if not self._pieces or (not force and not any(piece.is_final for piece in self._pieces)):
            return ()
        final_pieces = [piece for piece in self._pieces if piece.is_final]
        if not final_pieces:
            return ()
        text = "".join(piece.text for piece in final_pieces).strip()
        speaker = self._stable_speaker(final_pieces)
        confidence = min(piece.confidence for piece in final_pieces)
        result = TurnResult(text, speaker, confidence, now_ms, speaker is SpeakerLabel.INTERVIEWER)
        self.cancel_current()
        return (result,)

    @staticmethod
    def _stable_speaker(pieces: list[TranscriptPiece]) -> SpeakerLabel:
        labels = [piece.speaker for piece in pieces]
        if labels and all(label is labels[0] for label in labels):
            return labels[0]
        return SpeakerLabel.UNKNOWN


@dataclass(frozen=True, slots=True)
class QuestionAssessment:
    category: QuestionCategory
    confidence: float
    is_question: bool
    auto_trigger: bool
    reason: str


class QuestionDetector:
    def __init__(self, auto_threshold: float = 0.80, confirmation_threshold: float = 0.55) -> None:
        self.auto_threshold = auto_threshold
        self.confirmation_threshold = confirmation_threshold

    def detect(self, text: str, speaker: SpeakerLabel = SpeakerLabel.INTERVIEWER) -> QuestionAssessment:
        value = text.strip()
        if not value:
            return QuestionAssessment(QuestionCategory.STATEMENT, 0.0, False, False, "空文本")
        if speaker is not SpeakerLabel.INTERVIEWER:
            return QuestionAssessment(QuestionCategory.STATEMENT, 0.0, False, False, "非提问者")
        category, score, reason = self._classify(value)
        is_question = category is not QuestionCategory.STATEMENT and score >= self.confirmation_threshold
        return QuestionAssessment(
            category,
            score,
            is_question,
            is_question and score >= self.auto_threshold,
            reason,
        )

    @staticmethod
    def _classify(value: str) -> tuple[QuestionCategory, float, str]:
        question_form = value.endswith(("？", "?")) or bool(
            re.search(r"(请|如何|怎么|为什么|能否|是否|做过|负责|难点|区别|原理|举例)", value)
        )
        if not question_form:
            return QuestionCategory.STATEMENT, 0.35, "缺少疑问形式"
        if re.search(r"(怎么写|代码|实现|伪代码|bug|报错|编程)", value, re.IGNORECASE):
            return QuestionCategory.CODE, 0.92, "代码关键词"
        if re.search(r"(项目|简历|负责|做过|难点|为什么这么做)", value):
            return QuestionCategory.PROJECT, 0.88, "项目经历关键词"
        if re.search(r"(举例|冲突|团队|沟通|失败|压力|行为)", value):
            return QuestionCategory.BEHAVIORAL, 0.86, "行为题关键词"
        if re.search(r"(刚才|上一题|进一步|具体说|为什么)", value):
            return QuestionCategory.FOLLOW_UP, 0.84, "追问关键词"
        if re.search(r"(什么是|原理|区别|如何|为什么|请解释|能否)", value) or value.endswith(("？", "?")):
            return QuestionCategory.KNOWLEDGE, 0.82, "知识问题形式"
        if re.search(r"(什么意思|没听清|重复|确认一下)", value):
            return QuestionCategory.CLARIFICATION, 0.78, "澄清关键词"
        return QuestionCategory.STATEMENT, 0.35, "未达到问题阈值"


class QuestionDeduplicator:
    def __init__(self, window_ms: int = 30_000) -> None:
        self.window_ms = window_ms
        self._recent: deque[tuple[int, str]] = deque()

    def seen(self, text: str, now_ms: int, regenerate: bool = False) -> bool:
        fingerprint = question_fingerprint(text)
        while self._recent and now_ms - self._recent[0][0] > self.window_ms:
            self._recent.popleft()
        duplicate = any(value == fingerprint for _, value in self._recent)
        if not duplicate or regenerate:
            self._recent.append((now_ms, fingerprint))
        return duplicate


def question_fingerprint(value: str) -> str:
    normalized = value.lower()
    normalized = re.sub(r"[\s，。！？、,!.?：:;；\"'“”‘’（）()【】\[\]{}]+", "", normalized)
    return normalized
