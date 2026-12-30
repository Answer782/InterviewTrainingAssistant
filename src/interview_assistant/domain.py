"""Small, framework-independent domain model and public integration protocols."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from hashlib import sha256
from typing import AsyncIterator, Protocol, Sequence
from uuid import UUID, uuid4

from .answer_preferences import AnswerExpressionPreferences

# Ordinary assembly stops at the first extra source. Explicit recovery may
# dispatch that complete boundary snapshot, never an unlimited sequence.
MAX_NORMAL_LOGICAL_SOURCE_SEGMENTS = 1024
MAX_DISPATCH_LOGICAL_SOURCE_SEGMENTS = MAX_NORMAL_LOGICAL_SOURCE_SEGMENTS + 1
MAX_SCREENSHOT_BATCH_BYTES = 32 * 1024 * 1024


def _utf8_size(value: str) -> int:
    """Return UTF-8 size while converting lone surrogates to a domain error."""
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ValueError("TEXT-UTF8-INVALID") from exc


class SpeakerLabel(str, Enum):
    CANDIDATE = "CANDIDATE"
    INTERVIEWER = "INTERVIEWER"
    UNKNOWN = "UNKNOWN"


class SessionMode(str, Enum):
    MANUAL = "manual"
    REMOTE_DUAL_CHANNEL = "remote_dual_channel"
    # Kept only so sessions written by pre-v1.4 releases remain readable.
    # New sessions must be normalized to REMOTE_DUAL_CHANNEL; the product no
    # longer exposes a mixed single-microphone/diarization interview path.
    OFFLINE_SINGLE_MIC = "offline_single_mic"


def normalize_session_mode(value: SessionMode | str | None) -> SessionMode:
    """Return the only supported live audio mode for a new session.

    ``OFFLINE_SINGLE_MIC`` is a historical storage value, not a supported
    capture topology. Treating it as an alias here gives old settings and
    restart checkpoints a deterministic migration path: system loopback is the
    only live interviewer channel and no candidate microphone is opened.
    Manual text mode is intentionally preserved for explicit text-only
    training and tests.
    """

    try:
        mode = value if isinstance(value, SessionMode) else SessionMode(str(value or ""))
    except (TypeError, ValueError):
        return SessionMode.REMOTE_DUAL_CHANNEL
    if mode is SessionMode.OFFLINE_SINGLE_MIC:
        return SessionMode.REMOTE_DUAL_CHANNEL
    return mode


class SessionState(str, Enum):
    CONSENT_REQUIRED = "consent_required"
    READY = "ready"
    LISTENING = "listening"
    PAUSED = "paused"
    ENDED = "ended"
    ERROR = "error"


class QuestionStatus(str, Enum):
    CANDIDATE = "candidate"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    COMMITTED = "committed"
    DISMISSED = "dismissed"
    SUPERSEDED = "superseded"


class AnswerSection(str, Enum):
    RAPID = "rapid"
    DETAIL = "detail"
    FOLLOW_UP = "follow_up"


class AnswerStatus(str, Enum):
    QUEUED = "queued"
    STREAMING = "streaming"
    # The provider has ended normally and the complete body remains visible,
    # but its terminal SQLite transaction is not yet acknowledged.  This is a
    # runtime state, never a durable terminal row and never a substitute for
    # COMPLETE.
    PENDING_PERSISTENCE = "pending_persistence"
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    FAILED = "failed"
    TRUNCATED = "truncated"


@dataclass(frozen=True, slots=True)
class InterviewProject:
    project_id: str
    name: str
    description: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    active: bool = True
    company: str = ""
    role: str = ""
    interview_date: str = ""
    notes: str = ""


@dataclass(frozen=True, slots=True)
class ResumeProjectTopic:
    """One resume project that may be selected inside the active interview pack.

    This is intentionally different from :class:`InterviewProject`: selecting
    a topic routes the current question inside the already active interview
    and never switches company, session, or database project.
    """

    project_id: str
    label: str


@dataclass(frozen=True, slots=True)
class ConsentRecord:
    accepted: bool
    statement_version: str
    accepted_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    normalized_text: str
    speaker: SpeakerLabel
    confidence: float | None
    is_final: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    source_name: str
    location: str
    text: str
    score: float
    source_kind: str


@dataclass(frozen=True, slots=True)
class WebSource:
    url: str
    title: str
    snippet: str = ""
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class WebResearchResult:
    query: str
    provider: str
    summary: str
    sources: tuple[WebSource, ...]


@dataclass(frozen=True, slots=True)
class ProviderAudit:
    audit_id: str
    project_id: str
    session_id: str | None
    provider: str
    operation: str
    query: str
    context_preview: str
    personal_data_included: bool
    cost_consent: bool
    outcome: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    document_id: str
    project_id: str
    source_name: str
    source_kind: str
    parse_status: str
    parse_error: str = ""
    imported_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class RecordingRecord:
    recording_id: str
    session_id: str
    stream_id: str
    file_path: str
    sample_rate: int
    channels: int
    state: str
    bytes_written: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class QuestionRecord:
    question_id: str
    session_id: str
    text: str
    category: str
    confidence: float
    status: str
    fingerprint: str
    committed_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class RetrievalBundle:
    query: str
    hits: tuple[Evidence, ...]
    evidence_sufficient: bool
    # Retrieval metadata is deliberately small and non-sensitive.  It lets
    # the prompt distinguish a real topic match from an empty or weak lexical
    # overlap without copying the local index into the remote request.
    confidence: float = 0.0
    topic_anchors: tuple[str, ...] = ()
    retrieval_mode: str = "NONE"


@dataclass(frozen=True, slots=True)
class TopicWindow:
    """A bounded, in-memory candidate for the interview's current topic.

    A topic window is deliberately not a replacement for the current question
    or the active context pack.  It is a short-lived hint that lets the remote
    model decide whether a deictic follow-up (for example, ``那这个怎么验证``)
    continues the previous topic.  The controller validates ``project_id`` and
    ``pack_epoch`` before putting one on an :class:`AnswerRequest`.
    """

    project_id: str
    pack_epoch: str
    window_id: str
    topic_label: str
    source_question: str
    source_question_id: str
    source_revision: int = 0
    anchors: tuple[str, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    fixed_candidate_ids: tuple[str, ...] = ()
    confidence: float = 0.0
    created_at: float = 0.0
    updated_at: float = 0.0
    turn_count: int = 1
    # v1.3.37 structured topic identity.  The legacy fields above remain in
    # the public model so older fixtures and third-party callers can still
    # construct a window.  These fields are routing metadata only; they never
    # authorize a different interview pack.
    topic_id: str = ""
    subtopic: str = ""
    relation_mode: str = "AUTO_CANDIDATE"
    manual_lock: bool = False
    evidence_ids: tuple[str, ...] = ()
    expires_at: float = 0.0


@dataclass(frozen=True, slots=True)
class CompletedConversationTurn:
    """One completed, project-bound remote conversation turn.

    Only a successfully completed final answer may enter this model.  The
    exact outbound user message is intentionally retained in memory so the
    next Chat Completions request can replay the same stable prefix.  Durable
    recovery stores only the identity fields and reconstructs the message from
    the current, hash-validated project pack and answer rows.
    """

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int
    raw_asr: str
    final_outbound_user_message: str
    final_answer: str
    topic_id: str = ""
    answer_id: str = ""
    topic_label: str = ""
    committed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # The same-scene automatic window and its source revision, plus the
    # candidate block in the original outbound text when it can be isolated.
    topic_replay_source: tuple[str, str, int] | None = None
    topic_replay_span: tuple[int, int] | None = None
    # None denotes a compatibility turn whose answer provenance is unknown.
    candidate_context_used: bool | None = None
    candidate_free_user_message: str | None = field(default=None, repr=False)
    # Character offset of the original oral context suffix, for replay only.
    spoken_context_start: int | None = None


# Short alias for integrations that used the less explicit name while the
# context feature was being prototyped.
ConversationTurn = CompletedConversationTurn


@dataclass(frozen=True, slots=True)
class CandidateSpeechContext:
    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int
    stream_id: str
    utterance_id: str
    segment_revision: int
    raw_text: str
    start_ms: int
    end_ms: int
    confidence: float | None
    source: str = 'microphone'
    speaker: str = 'CANDIDATE'
    binding_verified: bool = False


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    """Original PNG bytes, bound to their exact digest and physical dimensions."""

    png_bytes: bytes = field(repr=False)
    sha256: str
    width: int
    height: int

    def __post_init__(self) -> None:
        data = self.png_bytes
        if (type(data) is not bytes or not 33 <= len(data) <= MAX_SCREENSHOT_BATCH_BYTES
                or type(self.width) is not int or type(self.height) is not int
                or min(self.width, self.height) < 1 or self.width * self.height > 64_000_000
                or data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                or struct.unpack(">II", data[16:24]) != (self.width, self.height)
                or sha256(data).hexdigest() != self.sha256):
            raise ValueError("SCREENSHOT-ATTACHMENT-INVALID")


@dataclass(frozen=True, slots=True)
class ScreenshotSpeechContext:
    """Bound raw speech for screen or normal questions; never generated text."""

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int
    source_id: str
    speaker: str
    raw_text: str = field(repr=False)
    is_partial: bool = False

    def __post_init__(self) -> None:
        if (type(self.is_partial) is not bool or (self.is_partial and self.speaker != "CANDIDATE")
                or self.speaker not in ("INTERVIEWER", "CANDIDATE")
                or type(self.revision) is not int or self.revision < 0
                or not isinstance(self.raw_text, str) or not self.raw_text.strip()
                or _utf8_size(self.raw_text) > 32 * 1024):
            raise ValueError("SCREENSHOT-SPEECH-INVALID")
        for value in (self.project_id, self.pack_epoch, self.session_id,
                      self.question_id, self.source_id):
            if not isinstance(value, str) or not value or _utf8_size(value) > 256:
                raise ValueError("SCREENSHOT-SPEECH-IDENTITY")


# The original name remains source-compatible with the screenshot adapter.
# Both question paths use the same immutable raw-source contract.
SpokenTranscriptContext = ScreenshotSpeechContext


@dataclass(frozen=True, slots=True)
class FixedAnswerCard:
    """One authored card and its display metadata before prompt rendering."""

    entry_id: str
    canonical_body: str = field(repr=False)
    catalog_metadata: str = field(repr=False)

    def render_catalog_block(self) -> str:
        return (
            f"固定卡 ID：{self.entry_id}\n"
            f"{self.catalog_metadata}\n"
            f"固定 canonical 答案（口语原卡）：\n{self.canonical_body}"
        )


@dataclass(frozen=True, slots=True)
class FixedAnswerCatalog:
    """Keep authored card boundaries together with their wire presentation."""

    cards: tuple[FixedAnswerCard, ...] = field(repr=False)
    rendered: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.cards) is not tuple or any(type(card) is not FixedAnswerCard for card in self.cards):
            raise ValueError("FIXED-ANSWER-CATALOG-INVALID")
        object.__setattr__(self, "rendered", "\n\n".join(card.render_catalog_block() for card in self.cards))


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    question: str
    evidence: RetrievalBundle
    session_id: UUID
    # Evidence that was already used for the immediately preceding logical
    # question.  It is kept separate from the new retrieval bundle so a
    # manual topic selection can add continuity without pretending that the
    # old evidence was freshly retrieved for the new ASR text.
    previous_evidence: RetrievalBundle | None = None
    candidate_spoken_context: tuple[CandidateSpeechContext, ...] = ()
    answer_id: UUID = field(default_factory=uuid4)
    personal_only: bool = False
    # Deprecated compatibility field.  A provisional opener is display-only
    # and must not be treated as a formal-answer prefix or enter the remote
    # conversation history.
    spoken_prefix: str = ""
    # LocalAnswerDecision metadata.  These fields are bounded, non-secret
    # routing context: they tell DeepSeek what the user may already have
    # started saying and which confirmed evidence may be continued.
    route_mode: str = "FULL"
    local_opener: str = ""
    local_intent_id: str = ""
    local_confidence: float = 0.0
    local_evidence_ids: tuple[str, ...] = ()
    confirmed_facts: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    # ``INTERVIEW`` and ``GENERAL`` both remain inside the active interview.
    # ``GENERAL`` only means that no narrower local intent/card was matched;
    # it must not detach DeepSeek from the current company, role, candidate,
    # or fact-boundary context.
    answer_scope: str = "INTERVIEW"
    # A compact description of the active interview, including for GENERAL
    # questions that do not match a specialist intent.
    interview_context: str = ""
    # v4 routing metadata.  These are display and audit hints only; they do
    # not contain credentials, audio, or the full knowledge pack.
    response_policy: str = "LOCAL_THEN_DEEPSEEK"
    answer_language: str = "zh"
    question_revision: int = 0
    # Exact appended ASR clause from the preceding same-scope revision.
    # Empty for rewritten/manual questions or an unverified predecessor.
    revision_added_text: str = ""
    # A short, user-entered correction aid from the desktop or paired phone.
    # It is deliberately separate from ``question`` so the raw ASR record is
    # never rewritten.  Runtime code keeps the text in memory only and stores
    # only bounded metadata for diagnostics.
    user_hint: str = ""
    hint_source: str = ""
    # Unified human-controlled prompt data.  Typed corrections and resume
    # project buttons both arrive at DeepSeek through this field.  The legacy
    # ``user_hint`` remains populated for callers/tests that still use it.
    human_precise_hint: str = ""
    # When a resume-project button is pressed, this contains the complete
    # material for that project from the active pack.  It is never loaded from
    # shared data or another interview pack.
    forced_topic_material: str = ""
    code_card: dict[str, object] | None = None
    # The fixed-answer catalog is a small, replayable source-of-truth.  It is
    # deliberately separate from the large context pack so a long interview
    # can re-inject it on every formal DeepSeek request without relying on an
    # early conversation message surviving remote/local compaction.
    fixed_answer_catalog: str = ""
    fixed_answer_id: str = ""
    fixed_answer_text: str = ""
    # These are ranked local suggestions, not an authorization whitelist.
    # DeepSeek may select any complete card in the active pack catalog sent
    # with this physical request; an empty tuple does not hide that catalog.
    fixed_candidate_ids: tuple[str, ...] = ()
    # None is reserved for older callers. Production supplies all declaratively
    # eligible IDs, including an authoritative empty tuple for a dynamic-only
    # question. This is separate from the top-three ranking hints.
    fixed_route_eligible_ids: tuple[str, ...] | None = None
    # Fixed-card selection and ASR transcription correction are independent
    # gates. Keeping them separate prevents a valid self-introduction card
    # from accidentally authorizing a project-name correction, or vice versa.
    fixed_candidate_mode: str = "FORBID"
    asr_correction_mode: str = "FORBID"
    # Deprecated compatibility field for older persisted fixtures/callers.
    # New request assembly must set the two gates above explicitly.
    correction_mode: str = "FORBID"
    retrieval_confidence: float = 0.0
    topic_anchors: tuple[str, ...] = ()
    # Reviewed source->canonical aliases detected in the untouched ASR text.
    # They grant DeepSeek permission to *consider* a bounded phonetic
    # correction; they never modify the transcript locally.
    asr_correction_candidates: tuple[str, ...] = ()
    # The active project/pack identity is carried with the request so a stale
    # topic window can fail closed instead of being reused after a project
    # switch or pack reload.
    project_id: str = ""
    pack_epoch: str = ""
    # Optional manual topic routing selected from the active pack's resume
    # project buttons.  It is routing data only; ``question`` remains the
    # untouched ASR text and the selected topic never changes the interview
    # project itself.
    manual_topic_id: str = ""
    manual_topic_label: str = ""
    manual_topic_mode: str = "NONE"
    # Logical question identity is kept separate from the display question
    # text so a re-answer can replace one revision without creating a second
    # conversation turn.
    question_id: str = ""
    # A short-lived candidate from the previous topic.  The model must decide
    # whether the current ASR continues it; it is never an instruction to
    # inherit the previous topic.
    topic_window_mode: str = "NONE"
    topic_window: TopicWindow | None = None
    # Per-request output allowance; zero selects the unchanged provider default.
    max_output_tokens: int = 0
    # v1 bundle transport metadata.  These fields are deliberately appended
    # so legacy positional constructors remain source-compatible.  The
    # complete, numbered prompt is kept separate from ``question`` (the raw
    # logical member text) and diagnostics only retain member identities and
    # hashes, never the bundle prompt.
    bundle_id: str = ""
    bundle_prompt: str = ""
    bundle_members: tuple[object, ...] = ()
    merge_generation: int = 0
    attempt_id: str = ""
    attempt_number: int = 1
    request_id: str = ""
    # Populated only on the copy delivered to the pre-dispatch audit fence.
    # The full wire body stays in provider memory; SQLite receives hashes and
    # lengths so a context-budget card downgrade is distinguishable from the
    # full catalog planned by the controller.
    wire_payload_sha256: str = ""
    wire_payload_bytes: int = 0
    wire_fixed_catalog_sha256: str = ""
    wire_fixed_catalog_degraded: bool = False
    image_attachments: tuple[ImageAttachment, ...] = ()
    screenshot_context: tuple[ScreenshotSpeechContext, ...] = field(default=(), repr=False)
    spoken_context_summary: str = field(default="", repr=False)
    recent_spoken_context: tuple[SpokenTranscriptContext, ...] = field(default=(), repr=False)
    # Appended for positional compatibility; frozen with this physical request.
    answer_preferences: AnswerExpressionPreferences = field(default_factory=AnswerExpressionPreferences)
    strict_unverified_personal_facts: bool = False
    literal_answer_body: bool = False
    # Older direct callers and persisted fixtures supply only the rendered
    # catalog. Current pack owners retain the original immutable card records.
    fixed_answer_catalog_snapshot: FixedAnswerCatalog | None = field(default=None, repr=False)
    candidate_context_allowed: bool = True
    spoken_summary_interviewer_only: bool = False
    interviewer_spoken_context: tuple[SpokenTranscriptContext, ...] | None = field(default=None, repr=False)
    # Bound to the active pack by the request factory. Only the physical
    # text-answer request uses it, and conversation history keeps normal turns.
    full_pack_material: str = field(default="", repr=False)
    broad_pack_evidence: tuple[Evidence, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if type(self.answer_preferences) is not AnswerExpressionPreferences:
            raise ValueError("ANSWER-EXPRESSION-PREFERENCE-INVALID")
        if (type(self.spoken_context_summary) is not str
                or _utf8_size(self.spoken_context_summary) > 8192):
            raise ValueError("SPOKEN-CONTEXT-SUMMARY-BUDGET")
        if (type(self.image_attachments) is not tuple or len(self.image_attachments) > 8
                or any(type(item) is not ImageAttachment for item in self.image_attachments)
                or sum(len(item.png_bytes) for item in self.image_attachments) > MAX_SCREENSHOT_BATCH_BYTES):
            raise ValueError("SCREENSHOT-ATTACHMENT-BUDGET")
        if (type(self.screenshot_context) is not tuple or len(self.screenshot_context) > 128
                or any(type(item) is not ScreenshotSpeechContext for item in self.screenshot_context)
                or sum(_utf8_size(item.raw_text) for item in self.screenshot_context) > 32 * 1024):
            raise ValueError("SCREENSHOT-SPEECH-BUDGET")
        expected = (self.project_id, self.pack_epoch, str(self.session_id))
        if (type(self.recent_spoken_context) is not tuple or len(self.recent_spoken_context) > 128
                or any(type(item) is not ScreenshotSpeechContext for item in self.recent_spoken_context)
                or sum(_utf8_size(item.raw_text) for item in self.recent_spoken_context) > 32 * 1024):
            raise ValueError("RECENT-SPOKEN-CONTEXT-BUDGET")
        if any((item.project_id, item.pack_epoch, item.session_id) != expected
               for item in self.recent_spoken_context):
            raise ValueError("RECENT-SPOKEN-CONTEXT-SCOPE")
        if any((item.project_id, item.pack_epoch, item.session_id) != expected
               for item in self.screenshot_context):
            raise ValueError("SCREENSHOT-SPEECH-SCOPE")
        interviewer = self.interviewer_spoken_context
        if interviewer is not None and (
            type(interviewer) is not tuple or len(interviewer) > 128
            or any(type(item) is not SpokenTranscriptContext or item.speaker != "INTERVIEWER"
                   or (item.project_id, item.pack_epoch, item.session_id) != expected
                   or (item.question_id, item.revision) != (self.question_id, self.question_revision)
                   for item in interviewer)
            or sum(_utf8_size(item.raw_text) for item in interviewer) > 32 * 1024
        ):
            raise ValueError("INTERVIEWER-SPOKEN-CONTEXT-INVALID")
        if self.screenshot_context and not self.image_attachments:
            raise ValueError("SCREENSHOT-SPEECH-WITHOUT-IMAGE")
        if self.image_attachments:
            if (not isinstance(self.session_id, UUID)
                    or type(self.question_revision) is not int or self.question_revision < 0):
                raise ValueError("SCREENSHOT-REQUEST-IDENTITY")
            for value in (self.project_id, self.pack_epoch, self.question_id):
                if not isinstance(value, str) or not value or _utf8_size(value) > 256:
                    raise ValueError("SCREENSHOT-REQUEST-IDENTITY")


@dataclass(frozen=True, slots=True)
class AnswerDelta:
    answer_id: UUID
    section: AnswerSection
    text: str
    sequence: int
    provider: str = "local"
    pending_fixed_card_validation: bool = False


class AnswerBasis(str, Enum):
    UNKNOWN = ""
    MISSING_INPUT = "missing_input"
    PERSONAL_FACTS_UNCONFIRMED = "personal_facts_unconfirmed"
    GENERAL_KNOWLEDGE = "general_knowledge"
    GENERAL_KNOWLEDGE_WITH_CATALOG = "general_knowledge_with_catalog"


@dataclass(frozen=True, slots=True)
class ResponseByteLimit:
    """Counts at a response limit failure, with no response content."""

    received_bytes: int
    limit_bytes: int


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer_id: UUID
    status: AnswerStatus
    rapid: str
    detail: str
    follow_up: tuple[str, ...] = ()
    provider: str = "local"
    uncertainty: str = ""
    answer_language: str = "zh"
    chinese_translation: str = ""
    question_revision: int = 0
    code_card: dict[str, object] | None = None
    failure_code: str = ""
    retryable: bool = False
    # Selected by the remote answer stream, then checked against the exact
    # active-pack catalog included in this physical request. ``NONE`` is an
    # explicit model decision; an empty ID means no selection header arrived.
    fixed_card_id: str = ""
    fixed_catalog_sha256: str = ""
    fixed_catalog_degraded: bool = False
    fixed_canonical_sha256: str = ""
    fixed_verbatim_verified: bool = False
    web_search_unverified: bool = False
    fixed_card_status: str = ""
    local_references: tuple[tuple[str, str, str], ...] = ()
    answer_basis: AnswerBasis = AnswerBasis.UNKNOWN
    response_byte_limit: ResponseByteLimit | None = None


@dataclass(frozen=True, slots=True)
class CodeAnswerCard:
    """Deterministic presentation contract for a C hand-coding question."""

    language: str
    spoken_plan: str
    code: str
    complexity: str
    boundaries: tuple[str, ...] = ()
    test_cases: tuple[str, ...] = ()
    chinese_explanation: str = ""


@dataclass(frozen=True, slots=True)
class Session:
    session_id: UUID
    mode: SessionMode
    state: SessionState
    private_session: bool
    project_id: str = "default"
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    answer_preferences: AnswerExpressionPreferences = field(default_factory=AnswerExpressionPreferences)


@dataclass(frozen=True, slots=True)
class SessionRecord:
    session_id: str
    project_id: str
    mode: SessionMode
    state: SessionState
    private_session: bool
    started_at: datetime
    ended_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class SessionContextRecord:
    """Persisted identity of the Codex pack used by one interview session."""

    session_id: str
    project_id: str
    context_path: str
    context_sha256: str
    context_char_count: int
    deepseek_model: str
    initialization_status: str
    initialized_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    summary_text: str = ""
    summary_version: int = 0
    summarized_turn_count: int = 0
    prompt_token_estimate: int = 0
    context_status: str = ""
    # The pack epoch is normally the context-pack digest.  It is explicit so
    # a future compiler can rotate an otherwise identical file without
    # accidentally restoring an old remote conversation.
    pack_epoch: str = ""


@dataclass(frozen=True, slots=True)
class StoredAnswerRecord:
    """An answer row together with its durable creation time."""

    answer: AnswerResult
    session_id: str
    created_at: datetime


class CancellationToken:
    """Cooperative cancellation shared by generators and UI actions."""

    def __init__(self) -> None:
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True


class AudioSource(Protocol):
    async def list_devices(self) -> Sequence[object]: ...
    async def start(self, sink: object, cancel: CancellationToken) -> None: ...
    async def stop(self) -> None: ...
    async def health(self) -> object: ...


class VadEngine(Protocol):
    def accept(self, frame: object) -> Sequence[object]: ...
    def flush(self) -> Sequence[object]: ...


class AsrProvider(Protocol):
    async def load(self, model: object) -> None: ...
    async def transcribe(self, request: object, cancel: CancellationToken) -> object: ...
    async def benchmark(self, fixture: object) -> object: ...


class SpeakerVerifier(Protocol):
    async def enroll(self, samples: Sequence[object]) -> object: ...
    async def calibrate(self, positive: Sequence[object], negative: Sequence[object] | None) -> object: ...
    async def verify(self, segment: object, profile: object) -> object: ...


class Retriever(Protocol):
    async def retrieve(self, query: str, limit: int = 5) -> RetrievalBundle: ...


class WebResearchProvider(Protocol):
    async def health(self) -> str: ...
    async def search(self, query: str, project_id: str) -> WebResearchResult: ...


class AnswerProvider(Protocol):
    async def health(self) -> str: ...
    async def list_models(self) -> Sequence[str]: ...
    def start_answer(
        self, request: AnswerRequest, cancel: CancellationToken
    ) -> AsyncIterator[AnswerDelta | AnswerResult]: ...
