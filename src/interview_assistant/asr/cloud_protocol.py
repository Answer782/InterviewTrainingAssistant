"""Bounded Aliyun ASR wire events, independent of Qt and local Qwen owners."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TypeGuard
from urllib.parse import urlsplit

MESSAGE_MODEL = "qwen-audio-3.1-asr-flash-message"
STREAMING_MODEL = "qwen-audio-3.1-asr-flash-streaming"
SUPPORTED_MODELS = frozenset((MESSAGE_MODEL, STREAMING_MODEL, "fun-asr-realtime"))
PROJECT_LANGUAGE_HINTS = {"zh_en": ("zh", "en"), "zh": ("zh",), "en": ("en",)}
# Ten hours at one distinct final per 1.5 seconds is 24,000 IDs per lane.
# Keep exact task-lifetime deduplication without assuming ordered vendor IDs.
MAX_CLOUD_TASK_FINALS = 32_768
# The session counter stores milliseconds in the exact IPC integer range.
_MAX_USAGE_DURATION_SECONDS = (2**53 - 1) // 1000
# The audio clock converts each millisecond to 16 sample positions.
_MAX_SENTENCE_MS = (2**53 - 1) // 16
DISPLAY_ACRONYMS = ("FPGA", "SPI", "FIFO", "STM32", "UVM", "RTL", "CDC", "SVA",
                    "AXI", "APB", "UART", "I2C", "JTAG", "DDR", "SRAM", "CPU", "DMA")


SAFE_ASR_CODES = tuple((
    "ASR-AUTHORIZATION ASR-CREDENTIAL-MISSING ASR-CREDENTIAL-READ ASR-PARAMETER ASR-RATE-LIMIT ASR-REQUEST-REJECTED "
    "ASR-CONNECT ASR-CONNECTION-LOST ASR-RECEIVE ASR-SEND ASR-START-NOT-CONFIRMED "
    "ASR-TASK-ALREADY-OPENED ASR-TASK-NOT-SENDING ASR-NETWORK-PROBE-STALE ASR-NETWORK-UNSTABLE ASR-FINISH-TIMEOUT "
    "ASR-TERMINAL-MISSING ASR-EVENT-NOT-JSON ASR-EVENT-SHAPE ASR-EVENT-ORDER ASR-TASK-IDENTITY "
    "ASR-REMOTE-TASK-FINISHED ASR-REMOTE-REQUEST-TIMEOUT ASR-REMOTE-CLIENT-ERROR ASR-REMOTE-FAILED "
    "ASR-SENTENCE-SHAPE ASR-SENTENCE-IDENTITY ASR-FINAL-TIMESTAMP-MISSING ASR-TASK-SENTENCE-LIMIT "
    "ASR-CLOSE-UNCONFIRMED ASR-AUDIO-DEVICE-MISSING ASR-AUDIO-ORIGINAL-UNAVAILABLE ASR-LANE-RECOVERY-FAILED "
    "ASR-AUDIO-START-CANCELLED ASR-AUDIO-QUEUE-FULL "
    "ASR-AUDIO-CLOCK ASR-AUDIO-UTTERANCE-LIMIT ASR-AUDIO-SOURCE ASR-AUDIO-GAP ASR-PCM-NONFINITE "
    "ASR-AUDIO-PROBE-EMPTY"
).split())


def project_language_hints(settings, project_id: str) -> tuple[str, ...]:
    preferences = getattr(settings, "cloud_asr_project_languages", {})
    return PROJECT_LANGUAGE_HINTS[preferences.get(project_id, "zh_en")]


def normalize_cloud_display(text: str) -> str:
    """Join only known, whitespace-separated letter/digit abbreviations."""
    for term in DISPLAY_ACRONYMS:
        spaced = r"[ \t]+".join(re.escape(char) for char in term)
        text = re.sub(r"(?<![A-Za-z0-9])" + spaced + r"(?![A-Za-z0-9])", term,
                      text, flags=re.IGNORECASE)
    return text


def current_pack_hints(pack, *, context: str = "", vocabulary=()) -> tuple[str, tuple]:
    """Use only the caller's current immutable pack, never history or answers."""
    if pack is None:
        return "", ()
    declared = tuple(vocabulary) if vocabulary else (
        tuple(term for term, _aliases in getattr(pack, "asr_aliases", ()))
        + tuple(getattr(pack, "topic_anchors", ())))
    terms = []
    for term in declared:
        if (isinstance(term, str) and 1 < len(term.strip()) <= 32
                and not any(char in term for char in ("\n", "\r", "@", "\ufffd"))
                and not re.search(r'[?？]|如何|怎样|为什么|能否|是否|什么', term)
                and "http" not in term.lower() and term.strip() not in terms):
            terms.append(term.strip())
        if len(terms) >= 64:
            break
    if not context and terms:
        # Do not turn a truncated technical term into an unrelated hint.
        # The separate weighted vocabulary still carries every accepted term.
        context = "技术领域词表："
        for index, term in enumerate(terms):
            entry = ("、" if index else "") + term
            if len(context) + len(entry) <= 400:
                context += entry
    return context[:400], tuple((term, 3) for term in terms)


class CloudAsrError(RuntimeError):
    """Only predefined codes escape the transport; no vendor echo or keys."""

    def __init__(self, code: str, *, retryable: bool = False) -> None:
        self.code = code
        self.retryable = retryable
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class CloudAsrConfig:
    endpoint: str
    model: str = MESSAGE_MODEL
    silence_ms: int = 800
    vad_model: str = "near_meeting_16k"
    context: str = ""
    vocabulary: tuple[tuple[str, int], ...] = ()
    language_hints: tuple[str, ...] = PROJECT_LANGUAGE_HINTS["zh_en"]

    def __post_init__(self) -> None:
        parsed = urlsplit(self.endpoint)
        if (parsed.scheme != "wss" or parsed.username or parsed.password
                or parsed.port not in (None, 443) or parsed.query or parsed.fragment
                or parsed.path != "/api-ws/v1/inference"
                or not re.fullmatch(r"ws-[a-z0-9]+\.cn-beijing\.maas\.aliyuncs\.com",
                                    parsed.hostname or "")):
            raise ValueError("ASR endpoint must be the authorized Beijing workspace")
        self.validate_options(model=self.model, silence_ms=self.silence_ms, vad_model=self.vad_model,
                              context=self.context, vocabulary=self.vocabulary)
        if self.language_hints not in PROJECT_LANGUAGE_HINTS.values():
            raise ValueError("Invalid ASR language hint")

    @staticmethod
    def validate_options(*, model: str, silence_ms: int, vad_model: str, context: str,
                         vocabulary: tuple[tuple[str, int], ...]) -> None:
        """Check local preferences before the user has configured a workspace."""
        if model not in SUPPORTED_MODELS:
            raise ValueError("Unsupported ASR model")
        if type(silence_ms) is not int or not 200 <= silence_ms <= 6000:
            raise ValueError("Invalid ASR silence boundary")
        if vad_model not in {"near_meeting_16k", "far_field_meeting_16k"}:
            raise ValueError("Invalid ASR VAD model")
        if len(context) > 400 or len(vocabulary) > 2000:
            raise ValueError("ASR context/vocabulary exceeds explicit bound")
        if any(not isinstance(t, str) or not t.strip() or len(t) > 128
               or type(w) is not int or w not in {1, 2, 3, 4, 5, 50}
               for t, w in vocabulary):
            raise ValueError("Invalid ASR vocabulary")

    def run_task(self, task_id: str) -> dict:
        parameters = {
            "format": "pcm", "sample_rate": 16000,
            "intermediate_result_enabled": True,
            "disfluency_removal_enabled": False, "keep_dialect": False,
            "max_sentence_silence": self.silence_ms,
            "vad_model": self.vad_model, "heartbeat": True,
        }
        if self.model == MESSAGE_MODEL:
            # This model applies language hints only to finalized recognition.
            parameters["language_hints"] = list(self.language_hints)
        if self.vocabulary:
            # Both 3.1 WebSocket APIs take a term -> weight object. The SDK's
            # internal word-list representation is not the wire protocol.
            parameters["vocabulary"] = dict(self.vocabulary)
        speech_input = {}
        if self.context:
            speech_input["context"] = [{
                "role": "user", "content": [{"type": "input_text", "text": self.context}],
            }]
        return {
            "header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
            "payload": {"task_group": "audio", "task": "asr", "function": "recognition",
                        "model": self.model, "parameters": parameters, "input": speech_input},
        }


@dataclass(frozen=True, slots=True)
class CloudSentence:
    task_id: str
    sentence_id: int
    text: str
    is_final: bool
    # -1 with a nonnegative end denotes a missing wire start, not time zero.
    # The existing empty terminal sentinel has both clocks set to -1.
    begin_ms: float
    end_ms: float | None
    received_ns: int
    is_onset: bool = False


def valid_usage_duration(value: object) -> TypeGuard[int | float]:
    """Accept a duration that the session's integer millisecond counter can use."""
    return type(value) in (int, float) and 0 <= value <= _MAX_USAGE_DURATION_SECONDS


@dataclass(slots=True)
class TaskUsage:
    """Vendor usage is cumulative: maxima replace, never sum event snapshots."""

    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0.0
    observed: bool = False
    observed_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Compatibility callers explicitly supply a complete synthetic usage
        # snapshot. Real wire decoding starts unobserved and records each field.
        if self.observed and not self.observed_fields:
            self.observed_fields = ("input_tokens", "output_tokens", "duration")

    def update(self, value: object) -> None:
        if not isinstance(value, dict):
            return
        for name in ("input_tokens", "output_tokens"):
            number = value.get(name)
            if type(number) is int and number >= 0:
                setattr(self, name, max(getattr(self, name), number))
                self.observed = True
                self.observed_fields = tuple(sorted(set((*self.observed_fields, name))))
        duration = value.get("duration")
        # Compare before converting so optional usage cannot abort a valid
        # speech event or occupy the maximum with an unusable value.
        if valid_usage_duration(duration):
            self.duration_seconds = max(self.duration_seconds, float(duration))
            self.observed = True
            self.observed_fields = tuple(sorted(set((*self.observed_fields, "duration"))))

    @property
    def estimated_cny(self) -> float | None:
        if not {"input_tokens", "output_tokens"}.issubset(self.observed_fields):
            return None
        return (self.input_tokens * 6 + self.output_tokens * 4.5) / 1_000_000


@dataclass(slots=True)
class CloudEventDecoder:
    task_id: str
    usage: TaskUsage = field(default_factory=TaskUsage)
    finalized: set[int] = field(default_factory=set)
    task_started: bool = False
    task_finished: bool = False
    last_sentence_shape: dict = field(default_factory=dict)

    def accept(self, event: dict, received_ns: int) -> CloudSentence | None:
        if not isinstance(event, dict):
            raise CloudAsrError("ASR-EVENT-SHAPE")
        if type(received_ns) is not int or received_ns < 0:
            raise CloudAsrError("ASR-EVENT-TIMESTAMP")
        header = event.get("header", {})
        if not isinstance(header, dict) or header.get("task_id") != self.task_id:
            raise CloudAsrError("ASR-TASK-IDENTITY")
        kind = header.get("event")
        payload = event.get("payload", {})
        if not isinstance(payload, dict):
            raise CloudAsrError("ASR-EVENT-SHAPE")
        self.usage.update(payload.get("usage"))
        if kind == "task-failed":
            # Classify only the documented fixed timeout template. Never retain
            # a vendor message/code as arbitrary diagnostic or user-facing text.
            message = header.get('error_message')
            if header.get('error_code') == 'CLIENT_ERROR':
                if (isinstance(message, str) and len(message) <= 96
                        and re.fullmatch(r'request timeout after [0-9]{1,4} seconds\.', message)):
                    raise CloudAsrError('ASR-REMOTE-REQUEST-TIMEOUT', retryable=True)
                raise CloudAsrError('ASR-REMOTE-CLIENT-ERROR')
            raise CloudAsrError("ASR-REMOTE-FAILED")
        if kind == "task-started":
            if self.task_started:
                raise CloudAsrError("ASR-EVENT-ORDER")
            self.task_started = True
            return None
        if kind == "task-finished":
            if not self.task_started or self.task_finished:
                raise CloudAsrError("ASR-EVENT-ORDER")
            self.task_finished = True
            return None
        if kind != "result-generated":
            return None
        if not self.task_started or self.task_finished:
            raise CloudAsrError("ASR-EVENT-ORDER")
        output = payload.get("output", {})
        sentence = output.get("sentence", {}) if isinstance(output, dict) else {}
        if not isinstance(sentence, dict):
            raise CloudAsrError("ASR-SENTENCE-SHAPE")
        sid = sentence.get("sentence_id")
        if type(sid) is not int or sid < 0:
            raise CloudAsrError("ASR-SENTENCE-IDENTITY")
        text = sentence.get("text", "")
        has_begin = "begin_time" in sentence
        begin, end = sentence.get("begin_time"), sentence.get("end_time")
        final = sentence.get("sentence_end", False)
        self.last_sentence_shape = {
            "sentence_id": sid, "text_type": type(text).__name__,
            "text_length": len(text) if isinstance(text, str) else None,
            "begin": begin, "end": end, "final": final,
            "sentence_begin": sentence.get("sentence_begin"),
        }
        # The service emits empty non-final placeholders between sentences.
        # The observed message-stream form uses sentence_id=0 and begin_time=0,
        # while older streams use begin_time=-1. Neither form has capture-time
        # or speech-onset authority. Require an empty word list when the field
        # is present so a malformed zero-ID sentence is not silently discarded.
        words = sentence.get("words")
        empty_words = words is None or (isinstance(words, list) and not words)
        empty_interim = (
            text == "" and end is None and final is False
            and not sentence.get("sentence_begin") and empty_words
            and (begin == -1 or (sid == 0 and begin == 0))
        )
        if empty_interim:
            return None
        # A terminal with no words may have no acoustic interval. Deliver it
        # once so the audio lane can settle that utterance without using a clock.
        untimed_empty_final = (text == "" and begin == end == -1 and final is True
                               and not sentence.get("sentence_begin"))
        if not untimed_empty_final and (
                not isinstance(text, str) or len(text) > 32768 or type(final) is not bool
                or (has_begin and (type(begin) not in (int, float) or not 0 <= begin <= _MAX_SENTENCE_MS))
                or (end is not None and (type(end) not in (int, float)
                    or not (begin if has_begin else 0) <= end <= _MAX_SENTENCE_MS))):
            raise CloudAsrError("ASR-SENTENCE-SHAPE")
        if sid == 0:
            # Zero is reserved for the exact empty interim forms above. Do not
            # silently discard a malformed sentence that uses the same ID.
            raise CloudAsrError("ASR-SENTENCE-IDENTITY")
        if sid in self.finalized:
            return None
        if final and end is None:
            raise CloudAsrError("ASR-FINAL-TIMESTAMP-MISSING")
        if final:
            if len(self.finalized) >= MAX_CLOUD_TASK_FINALS:
                raise CloudAsrError("ASR-TASK-SENTENCE-LIMIT")
            self.finalized.add(sid)
        return CloudSentence(self.task_id, sid, text, final, float(begin) if has_begin else -1.0,
                             None if end is None else float(end), received_ns,
                             bool(sentence.get("sentence_begin")) and not text and not final)
