"""Pure, in-memory contracts for the dual-phone remote-control mode.

This module is deliberately independent from the application's HTTP, IPC,
Qt, ASR, provider, and storage layers.  A transport adapter can authenticate a
role and validate a command here, then hand the resulting metadata-only
command to its owner.  No class in this module accepts answer text, API keys,
or audio.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from types import MappingProxyType
from typing import Any, NamedTuple, NoReturn

# JSON/JavaScript-safe bounds are intentional: a phone transport must not
# silently round a revision or state sequence while parsing a number.
MAX_ID_LENGTH = 128
MAX_TOKEN_LENGTH = 256
MIN_TOKEN_LENGTH = 32
MAX_STATE_SEQUENCE = (2**53) - 1
MAX_BLOCKS = 4096
# Phone A/B retains the latest ten logical answers.  When Phone B is reading
# the oldest retained one as a new answer arrives, that selected record is
# permitted one extra, temporary pin.  ``MAX_PREVIOUS_ANSWERS`` therefore
# includes the normal nine historical records plus that one exceptional pin.
MAX_RECENT_ANSWERS = 10
MAX_PREVIOUS_ANSWERS = MAX_RECENT_ANSWERS


class LogicalQuestionRevisionKey(NamedTuple):
    """Identity of one logical question revision, without a wire answer.

    A short-answer rewrite can keep the logical question and revision while
    receiving a new physical ``answer_id``.  Keeping this key explicit makes
    it impossible for a caller to accidentally use the logical key when it
    needs to retain independent physical answer records.
    """

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int


class PhysicalAnswerKey(NamedTuple):
    """Complete identity of one answer wire/revision shown to the phones."""

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int
    answer_id: str

    @property
    def logical_key(self) -> LogicalQuestionRevisionKey:
        return LogicalQuestionRevisionKey(
            self.project_id,
            self.pack_epoch,
            self.session_id,
            self.question_id,
            self.revision,
        )


# The command vocabulary is intentionally small and closed.  All four
# commands mutate only the local answer selection/cursor; there is no command
# for arbitrary text, provider calls, process control, audio, or credentials.
COMMAND_PREVIOUS_ANSWER = "previous_answer"
COMMAND_LATEST_ANSWER = "latest_answer"
COMMAND_PREVIOUS_BLOCK = "previous_block"
COMMAND_NEXT_BLOCK = "next_block"

REMOTE_COMMAND_PREVIOUS_ANSWER = COMMAND_PREVIOUS_ANSWER
REMOTE_COMMAND_LATEST_ANSWER = COMMAND_LATEST_ANSWER
REMOTE_COMMAND_PREVIOUS_BLOCK = COMMAND_PREVIOUS_BLOCK
REMOTE_COMMAND_NEXT_BLOCK = COMMAND_NEXT_BLOCK

# Descriptive aliases keep the public contract easy to discover without
# creating additional accepted command values.
COMMAND_SELECT_PREVIOUS_ANSWER = COMMAND_PREVIOUS_ANSWER
COMMAND_SELECT_LATEST_ANSWER = COMMAND_LATEST_ANSWER
REMOTE_COMMAND_SELECT_PREVIOUS_ANSWER = COMMAND_PREVIOUS_ANSWER
REMOTE_COMMAND_SELECT_LATEST_ANSWER = COMMAND_LATEST_ANSWER
COMMAND_PREV_BLOCK = COMMAND_PREVIOUS_BLOCK
COMMAND_NEXT = COMMAND_NEXT_BLOCK
CMD_PREVIOUS_ANSWER = COMMAND_PREVIOUS_ANSWER
CMD_LATEST_ANSWER = COMMAND_LATEST_ANSWER
CMD_PREVIOUS_BLOCK = COMMAND_PREVIOUS_BLOCK
CMD_NEXT_BLOCK = COMMAND_NEXT_BLOCK
CMD_SELECT_PREVIOUS = COMMAND_PREVIOUS_ANSWER
CMD_SELECT_LATEST = COMMAND_LATEST_ANSWER
REMOTE_COMMAND_PREV_BLOCK = COMMAND_PREVIOUS_BLOCK
REMOTE_COMMAND_NEXT = COMMAND_NEXT_BLOCK
REMOTE_COMMANDS = frozenset(
    {
        COMMAND_PREVIOUS_ANSWER,
        COMMAND_LATEST_ANSWER,
        COMMAND_PREVIOUS_BLOCK,
        COMMAND_NEXT_BLOCK,
    }
)
ALLOWED_REMOTE_COMMANDS = REMOTE_COMMANDS
ALLOWED_COMMANDS = REMOTE_COMMANDS


_COMMAND_PAYLOAD_FIELDS = frozenset(
    {"request_id", "expected_state_sequence", "runtime_scope"}
)
_SCOPE_FIELDS = frozenset(
    {"project_id", "pack_epoch", "session_id", "question_id", "revision", "answer_id"}
)

def _is_selection_slot(value: object) -> bool:
    """Validate a bounded, dynamically-numbered historical selection slot."""

    if value in {"", "latest", "previous"}:
        return True
    if not isinstance(value, str) or not value.startswith("previous_"):
        return False
    suffix = value[len("previous_") :]
    return suffix.isdecimal() and 2 <= int(suffix) <= MAX_PREVIOUS_ANSWERS


_REASON_MESSAGES = {
    "ok": "操作已完成。",
    "role_required": "必须提供已认证的手机角色。",
    "invalid_role": "手机角色无效。",
    "invalid_token": "令牌无效。",
    "invalid_token_role": "令牌角色无效。",
    "token_pair_required": "viewer 和 controller 令牌必须成对提供。",
    "token_too_short": "令牌长度不足。",
    "token_too_long": "令牌长度超出上限。",
    "tokens_must_differ": "两个角色令牌必须不同。",
    "token_pair_unchanged": "令牌轮换没有产生新令牌。",
    "role_mismatch": "令牌与请求角色不匹配。",
    "controller_role_required": "该遥控命令只允许 controller 角色。",
    "invalid_command": "遥控命令不在允许列表中。",
    "invalid_command_payload": "遥控命令载荷必须是对象。",
    "missing_command_field": "遥控命令缺少必需字段。",
    "unknown_command_field": "遥控命令包含未知字段。",
    "invalid_request_id": "request_id 必须是非空且有界的身份字符串。",
    "invalid_state_sequence": "expected_state_sequence 必须是非负安全整数。",
    "stale_state_sequence": "命令对应的状态序号已过期。",
    "invalid_runtime_scope": "runtime_scope 无效。",
    "unknown_scope_field": "runtime_scope 包含未知字段。",
    "missing_scope_field": "runtime_scope 缺少必需字段。",
    "invalid_scope_field": "runtime_scope 身份字段无效。",
    "invalid_revision": "revision 必须是非负安全整数。",
    "stale_runtime_scope": "命令对应的运行时身份已过期。",
    "stale_answer_scope": "答案 scope 已过期或不在当前双答案窗口内。",
    "stale_answer": "答案身份已过期，不能执行该操作。",
    "invalid_answer": "答案记录无效。",
    "invalid_answer_id": "answer_id 无效。",
    "invalid_block_count": "答案块数量无效或超出上限。",
    "invalid_block_id": "答案块身份无效。",
    "invalid_selection_slot": "答案选择无效。",
    "no_answer": "当前没有可操作的答案。",
    "answer_not_available": "目标答案当前不可用。",
    "at_oldest_question": "已经到达最多可回溯的最早题目。",
    "already_selected": "目标答案已经是当前选择。",
    "answer_incomplete": "答案尚未 complete，暂不可翻页。",
    "no_blocks": "当前答案没有可操作的段落。",
    "at_first_block": "已经在当前答案的第一段。",
    "at_last_block": "已经在当前答案的最后一段。",
    "invalid_command_object": "遥控命令对象无效。",
}


class RemoteValidationError(ValueError):
    """A safe, stable validation failure with no untrusted value echoing."""

    def __init__(self, reason: str):
        if not isinstance(reason, str) or not reason:
            reason = "invalid_command"
        self.reason = reason
        self.code = reason
        super().__init__(_REASON_MESSAGES.get(reason, reason))


class RemoteAuthorizationError(RemoteValidationError):
    """A role or token was not authorized for a remote operation."""


def _raise(reason: str, error_type: type[RemoteValidationError] = RemoteValidationError) -> NoReturn:
    raise error_type(reason)


def _validate_identifier(value: Any, reason: str = "invalid_scope_field") -> str:
    """Validate an opaque identity without reflecting its value in errors."""

    if type(value) is not str:
        _raise(reason)
    if not value or len(value) > MAX_ID_LENGTH:
        _raise(reason)
    if value != value.strip() or any(character.isspace() for character in value):
        _raise(reason)
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in value):
        _raise(reason)
    return value


def _validate_sequence(value: Any, reason: str = "invalid_state_sequence") -> int:
    if type(value) is not int or not 0 <= value <= MAX_STATE_SEQUENCE:
        _raise(reason)
    return value


def _validate_token(value: Any) -> str:
    if type(value) is not str:
        _raise("invalid_token")
    if len(value) < MIN_TOKEN_LENGTH:
        _raise("token_too_short")
    if len(value) > MAX_TOKEN_LENGTH:
        _raise("token_too_long")
    if not value.isascii() or value != value.strip() or any(character.isspace() for character in value):
        _raise("invalid_token")
    if any(ord(character) < 0x21 or ord(character) == 0x7F for character in value):
        _raise("invalid_token")
    return value


class MobileRole(str, Enum):
    """The only two phone roles; controller is the sole mutating role."""

    VIEWER = "viewer"
    CONTROLLER = "controller"

    # Lower-case aliases make the values convenient at adapter boundaries,
    # while iteration and equality still expose only two enum members.
    viewer = VIEWER
    controller = CONTROLLER


@dataclass(frozen=True, slots=True)
class RoleAuthentication:
    """Metadata-only authentication outcome; it never contains the token."""

    role: MobileRole | None
    ok: bool
    reason: str

    def __post_init__(self) -> None:
        if type(self.ok) is not bool:
            raise ValueError("Invalid authentication result")
        if self.role is not None and not isinstance(self.role, MobileRole):
            raise ValueError("Invalid authentication role")
        if type(self.reason) is not str or not self.reason:
            raise ValueError("Invalid authentication reason")
        if self.ok != (self.role is not None):
            raise ValueError("Authentication result role/ok mismatch")

    @property
    def success(self) -> bool:
        return self.ok

    @property
    def message(self) -> str:
        return _REASON_MESSAGES.get(self.reason, self.reason)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "role": None if self.role is None else self.role.value,
            "reason": self.reason,
        }

    def __bool__(self) -> bool:
        return self.ok


class RoleTokenSet:
    """A bounded in-memory pair of long-lived role tokens.

    Rotation validates both prospective values before taking the short lock,
    then assigns both slots in one critical section.  A failed rotation leaves
    the previous pair untouched, so an adapter cannot observe a half-rotated
    pair.  The object representation is redacted deliberately.
    """

    __slots__ = ("_viewer_token", "_controller_token", "_controller_generation", "_lock")

    def __init__(self, viewer_token: str | None = None, controller_token: str | None = None):
        if viewer_token is None and controller_token is None:
            viewer_token, controller_token = self._new_pair()
        elif viewer_token is None or controller_token is None:
            _raise("token_pair_required")
        viewer_token = _validate_token(viewer_token)
        controller_token = _validate_token(controller_token)
        if hmac.compare_digest(viewer_token, controller_token):
            _raise("tokens_must_differ")
        self._viewer_token = viewer_token
        self._controller_token = controller_token
        self._controller_generation = 0
        self._lock = RLock()

    @classmethod
    def generate(cls) -> RoleTokenSet:
        """Generate a fresh pair using the standard-library CSPRNG."""

        return cls()

    create = generate

    @classmethod
    def from_tokens(cls, viewer_token: str, controller_token: str) -> RoleTokenSet:
        return cls(viewer_token, controller_token)

    @staticmethod
    def _new_pair() -> tuple[str, str]:
        viewer = secrets.token_urlsafe(32)
        controller = secrets.token_urlsafe(32)
        while hmac.compare_digest(viewer, controller):
            controller = secrets.token_urlsafe(32)
        return viewer, controller

    @property
    def viewer_token(self) -> str:
        with self._lock:
            return self._viewer_token

    @property
    def controller_token(self) -> str:
        with self._lock:
            return self._controller_token

    @property
    def controller_generation(self) -> int:
        with self._lock:
            return self._controller_generation

    def snapshot(self) -> tuple[str, str]:
        """Atomically read the pair for an explicitly authorized handoff."""

        with self._lock:
            return self._viewer_token, self._controller_token

    @property
    def tokens(self) -> tuple[str, str]:
        return self.snapshot()

    def token_for(self, role: MobileRole) -> str:
        if not isinstance(role, MobileRole):
            _raise("invalid_role")
        with self._lock:
            return self._viewer_token if role is MobileRole.VIEWER else self._controller_token

    def rotate(
        self,
        viewer_token: str | None = None,
        controller_token: str | None = None,
    ) -> RoleTokenSet:
        """Atomically replace both role tokens and return this live model."""

        if viewer_token is None and controller_token is None:
            viewer_token, controller_token = self._new_pair()
        elif viewer_token is None or controller_token is None:
            _raise("token_pair_required")

        # Validate the complete prospective pair before mutating either slot.
        new_viewer = _validate_token(viewer_token)
        new_controller = _validate_token(controller_token)
        if hmac.compare_digest(new_viewer, new_controller):
            _raise("tokens_must_differ")

        with self._lock:
            if hmac.compare_digest(new_viewer, self._viewer_token) and hmac.compare_digest(
                new_controller, self._controller_token
            ):
                _raise("token_pair_unchanged")
            if not hmac.compare_digest(new_controller, self._controller_token):
                self._controller_generation += 1
            self._viewer_token = new_viewer
            self._controller_token = new_controller
        return self

    rotate_pair = rotate

    def authenticate_result(
        self,
        token: Any,
        role: MobileRole | None = None,
    ) -> RoleAuthentication:
        """Authenticate a token and optionally require one exact role."""

        # Accept the explicit ``authenticate(role, token)`` spelling as well
        # as ``authenticate(token, role)``.  In either form the role must be
        # the enum, never an untrusted string that grants access by itself.
        if isinstance(token, MobileRole):
            if type(role) is str:
                token, role = role, token
            else:
                return RoleAuthentication(None, False, "invalid_token")
        if role is not None and not isinstance(role, MobileRole):
            return RoleAuthentication(None, False, "invalid_role")
        if type(token) is not str or len(token) < MIN_TOKEN_LENGTH or len(token) > MAX_TOKEN_LENGTH:
            return RoleAuthentication(None, False, "invalid_token")
        if not token.isascii() or token != token.strip() or any(character.isspace() for character in token):
            return RoleAuthentication(None, False, "invalid_token")
        with self._lock:
            viewer_match = hmac.compare_digest(token, self._viewer_token)
            controller_match = hmac.compare_digest(token, self._controller_token)
        matched = (
            MobileRole.VIEWER
            if viewer_match
            else MobileRole.CONTROLLER
            if controller_match
            else None
        )
        if matched is None:
            return RoleAuthentication(None, False, "invalid_token")
        if role is not None and matched is not role:
            return RoleAuthentication(None, False, "role_mismatch")
        return RoleAuthentication(matched, True, "ok")

    def authenticate(self, token: Any, role: MobileRole | None = None) -> MobileRole | None:
        """Return the authenticated role, or ``None`` without leaking details."""

        result = self.authenticate_result(token, role)
        return result.role if result.ok else None

    def authenticate_for_role(self, role: MobileRole, token: Any) -> MobileRole | None:
        return self.authenticate(token, role)

    def require_role(self, token: Any, role: MobileRole) -> MobileRole:
        result = self.authenticate_result(token, role)
        if not result.ok:
            _raise(result.reason, RemoteAuthorizationError)
        assert result.role is not None
        return result.role

    def authorize(self, token: Any, command: Any) -> MobileRole:
        """Authenticate ``token`` and enforce controller-only command access."""

        role = self.authenticate(token)
        if role is None:
            _raise("invalid_token", RemoteAuthorizationError)
        return authorize_remote_command(role, command)

    def require_controller(self, token: Any) -> MobileRole:
        role = self.authenticate(token)
        if role is None:
            _raise("invalid_token", RemoteAuthorizationError)
        if role is not MobileRole.CONTROLLER:
            _raise("controller_role_required", RemoteAuthorizationError)
        return role

    def __repr__(self) -> str:
        return "RoleTokenSet(viewer_token=<redacted>, controller_token=<redacted>)"


def _validate_command_name(command: Any) -> str:
    if type(command) is not str or command not in REMOTE_COMMANDS:
        _raise("invalid_command")
    return command


def authorize_remote_command(role: Any, command: Any) -> MobileRole:
    """Authorize one of the four commands for an already authenticated role."""

    if not isinstance(role, MobileRole):
        _raise("invalid_role", RemoteAuthorizationError)
    _validate_command_name(command)
    if role is not MobileRole.CONTROLLER:
        _raise("controller_role_required", RemoteAuthorizationError)
    return role


authorize_role = authorize_remote_command


@dataclass(frozen=True, slots=True)
class RemoteScope:
    """Complete six-field identity for one answer revision."""

    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int
    answer_id: str

    def __post_init__(self) -> None:
        for value in (self.project_id, self.pack_epoch, self.session_id, self.question_id, self.answer_id):
            _validate_identifier(value, "invalid_scope_field")
        _validate_sequence(self.revision, "invalid_revision")

    @classmethod
    def from_dict(cls, value: Any) -> RemoteScope:
        if not isinstance(value, Mapping):
            _raise("invalid_runtime_scope")
        keys = set(value.keys())
        if keys != _SCOPE_FIELDS:
            if keys - _SCOPE_FIELDS:
                _raise("unknown_scope_field")
            _raise("missing_scope_field")
        try:
            return cls(
                project_id=value["project_id"],
                pack_epoch=value["pack_epoch"],
                session_id=value["session_id"],
                question_id=value["question_id"],
                revision=value["revision"],
                answer_id=value["answer_id"],
            )
        except RemoteValidationError:
            raise
        except (KeyError, TypeError, ValueError):
            _raise("invalid_runtime_scope")

    from_mapping = from_dict

    def to_dict(self) -> dict[str, object]:
        return {
            "project_id": self.project_id,
            "pack_epoch": self.pack_epoch,
            "session_id": self.session_id,
            "question_id": self.question_id,
            "revision": self.revision,
            "answer_id": self.answer_id,
        }

    as_dict = to_dict

    @property
    def logical_identity(self) -> LogicalQuestionRevisionKey:
        """Return the five-field logical question/revision identity.

        This property intentionally excludes ``answer_id``.  Code that stores
        or deduplicates physical answer records must use
        :attr:`physical_identity` instead.
        """

        return LogicalQuestionRevisionKey(
            self.project_id,
            self.pack_epoch,
            self.session_id,
            self.question_id,
            self.revision,
        )

    @property
    def physical_identity(self) -> PhysicalAnswerKey:
        """Return the six-field identity for this exact physical answer."""

        return PhysicalAnswerKey(
            *self.logical_identity,
            self.answer_id,
        )


@dataclass(frozen=True, slots=True)
class RemoteCommand:
    """Validated metadata-only remote command."""

    command: str
    request_id: str
    expected_state_sequence: int
    runtime_scope: RemoteScope
    role: MobileRole = MobileRole.CONTROLLER

    def __post_init__(self) -> None:
        _validate_command_name(self.command)
        _validate_identifier(self.request_id, "invalid_request_id")
        _validate_sequence(self.expected_state_sequence, "invalid_state_sequence")
        if not isinstance(self.runtime_scope, RemoteScope):
            _raise("invalid_runtime_scope")
        authorize_remote_command(self.role, self.command)

    @property
    def name(self) -> str:
        return self.command

    @property
    def scope(self) -> RemoteScope:
        return self.runtime_scope

    @property
    def expected_sequence(self) -> int:
        return self.expected_state_sequence

    @property
    def payload(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "request_id": self.request_id,
                "expected_state_sequence": self.expected_state_sequence,
                "runtime_scope": self.runtime_scope.to_dict(),
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "command": self.command,
            "request_id": self.request_id,
            "expected_state_sequence": self.expected_state_sequence,
            "runtime_scope": self.runtime_scope.to_dict(),
        }

    as_dict = to_dict


def _scope_value(value: Any) -> RemoteScope:
    if isinstance(value, RemoteScope):
        return value
    if isinstance(value, Mapping):
        try:
            return RemoteScope.from_dict(value)
        except RemoteValidationError as error:
            if error.reason in {
                "unknown_scope_field",
                "missing_scope_field",
                "invalid_revision",
                "invalid_scope_field",
                "invalid_answer_id",
            }:
                raise
            _raise("invalid_runtime_scope")
    _raise("invalid_runtime_scope")


def validate_remote_command(
    command: Any,
    payload: Any,
    role: MobileRole | None = None,
    *,
    current_scope: RemoteScope | Mapping[str, object] | None = None,
    current_state_sequence: int | None = None,
) -> RemoteCommand:
    """Validate and construct a controller-only command.

    ``payload`` is an exact three-field object.  ``current_scope`` and
    ``current_state_sequence`` are optional owner snapshots: when supplied,
    both become stale barriers rather than values that are silently repaired.
    """

    _validate_command_name(command)
    if role is None:
        _raise("role_required", RemoteAuthorizationError)
    authorize_remote_command(role, command)
    if not isinstance(payload, Mapping):
        _raise("invalid_command_payload")
    keys = set(payload.keys())
    if keys != _COMMAND_PAYLOAD_FIELDS:
        if keys - _COMMAND_PAYLOAD_FIELDS:
            _raise("unknown_command_field")
        _raise("missing_command_field")

    request_id = payload["request_id"]
    if type(request_id) is not str:
        _raise("invalid_request_id")
    _validate_identifier(request_id, "invalid_request_id")

    expected_state_sequence = payload["expected_state_sequence"]
    _validate_sequence(expected_state_sequence, "invalid_state_sequence")

    try:
        runtime_scope = _scope_value(payload["runtime_scope"])
    except RemoteValidationError:
        raise

    if current_state_sequence is not None:
        _validate_sequence(current_state_sequence, "invalid_state_sequence")
        if expected_state_sequence != current_state_sequence:
            _raise("stale_state_sequence")
    if current_scope is not None:
        active_scope = _scope_value(current_scope)
        if runtime_scope != active_scope:
            _raise("stale_runtime_scope")

    return RemoteCommand(
        command=command,
        request_id=request_id,
        expected_state_sequence=expected_state_sequence,
        runtime_scope=runtime_scope,
        role=role,
    )


validate_command = validate_remote_command


@dataclass(frozen=True, slots=True, init=False)
class AnswerRecord:
    """Bounded answer metadata; answer正文 is intentionally not representable."""

    scope: RemoteScope
    complete: bool
    block_count: int
    answer_id: str
    block_ids: tuple[str, ...]
    streaming_navigable: bool

    def __init__(
        self,
        scope: RemoteScope,
        complete: bool,
        block_count: int | None = None,
        *,
        answer_id: str | None = None,
        block_ids: Sequence[str] | None = None,
        blocks: int | Sequence[str] | None = None,
        streaming_navigable: bool = False,
    ) -> None:
        if not isinstance(scope, RemoteScope):
            _raise("invalid_answer")
        if type(complete) is not bool:
            _raise("invalid_answer")
        if type(streaming_navigable) is not bool or (complete and streaming_navigable):
            _raise("invalid_answer")
        if (
            blocks is None
            and block_ids is None
            and isinstance(block_count, Sequence)
            and not isinstance(block_count, (str, bytes, bytearray))
        ):
            # Also accept AnswerRecord(scope, complete, (block_id, ...)) as a
            # compact metadata-only spelling.
            blocks = block_count
            block_count = None
        if blocks is not None:
            if block_ids is not None:
                _raise("invalid_block_count")
            if type(blocks) is int:
                if block_count is not None and block_count != blocks:
                    _raise("invalid_block_count")
                block_count = blocks
            elif isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes, bytearray)):
                block_ids = blocks
                if block_count is not None and block_count != len(blocks):
                    _raise("invalid_block_count")
                block_count = len(blocks)
            else:
                _raise("invalid_block_count")
        if block_ids is not None:
            if isinstance(block_ids, (str, bytes, bytearray)) or not isinstance(block_ids, Sequence):
                _raise("invalid_block_id")
            normalized_block_ids = tuple(block_ids)
            if block_count is None:
                block_count = len(normalized_block_ids)
            elif block_count != len(normalized_block_ids):
                _raise("invalid_block_count")
        else:
            normalized_block_ids = ()
        if type(block_count) is not int or not 0 <= block_count <= MAX_BLOCKS:
            _raise("invalid_block_count")
        if normalized_block_ids:
            for block_id in normalized_block_ids:
                _validate_identifier(block_id, "invalid_block_id")
            if len(set(normalized_block_ids)) != len(normalized_block_ids):
                _raise("invalid_block_id")
        normalized_answer_id = scope.answer_id if answer_id is None else answer_id
        _validate_identifier(normalized_answer_id, "invalid_answer_id")
        if normalized_answer_id != scope.answer_id:
            _raise("invalid_answer_id")

        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "complete", complete)
        object.__setattr__(self, "block_count", block_count)
        object.__setattr__(self, "answer_id", normalized_answer_id)
        object.__setattr__(self, "block_ids", normalized_block_ids)
        object.__setattr__(self, "streaming_navigable", streaming_navigable)

    @classmethod
    def build(
        cls,
        scope: RemoteScope,
        *,
        complete: bool,
        block_count: int | None = None,
        block_ids: Sequence[str] | None = None,
        streaming_navigable: bool = False,
    ) -> AnswerRecord:
        return cls(
            scope, complete, block_count, block_ids=block_ids,
            streaming_navigable=streaming_navigable,
        )

    @property
    def runtime_scope(self) -> RemoteScope:
        return self.scope

    @property
    def controls_enabled(self) -> bool:
        # The record's block_count contains only stable navigation targets
        # while a stream is open.  A non-final answer may already have a safe
        # prefix even though its visible tail is still changing.
        return self.block_count > 0 and (self.complete or self.streaming_navigable)

    @property
    def blocks(self) -> tuple[str, ...]:
        """Return only block identities when supplied, never block正文."""

        if self.block_ids:
            return self.block_ids
        return tuple(f"{self.answer_id}:block:{index}" for index in range(self.block_count))

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "answer_id": self.answer_id,
            "scope": self.scope.to_dict(),
            "complete": self.complete,
            "block_count": self.block_count,
        }
        if self.block_ids:
            result["block_ids"] = list(self.block_ids)
        if self.streaming_navigable:
            result["streaming_navigable"] = True
        return result

    as_dict = to_dict


@dataclass(frozen=True, slots=True)
class AnswerSelectionState:
    """Metadata-only selected answer and bounded cursor state."""

    selected_slot: str = ""
    answer_id: str = ""
    scope: RemoteScope | None = None
    block_position: int = 0
    controls_enabled: bool = False
    reason: str = "no_answer"
    state_sequence: int = 0
    previous_count: int = 0
    history_depth: int = 0
    can_select_previous: bool = False

    def __post_init__(self) -> None:
        if not _is_selection_slot(self.selected_slot):
            _raise("invalid_selection_slot")
        if type(self.block_position) is not int or not 0 <= self.block_position <= MAX_BLOCKS:
            _raise("invalid_block_count")
        if type(self.controls_enabled) is not bool:
            _raise("invalid_answer")
        if type(self.previous_count) is not int or not 0 <= self.previous_count <= MAX_PREVIOUS_ANSWERS:
            _raise("invalid_block_count")
        if type(self.history_depth) is not int or not 0 <= self.history_depth <= MAX_PREVIOUS_ANSWERS:
            _raise("invalid_block_count")
        if type(self.can_select_previous) is not bool:
            _raise("invalid_answer")
        if self.history_depth > self.previous_count:
            _raise("invalid_answer")
        _validate_sequence(self.state_sequence, "invalid_state_sequence")
        if self.scope is None:
            if self.selected_slot or self.answer_id or self.block_position or self.controls_enabled:
                _raise("invalid_answer")
        else:
            if not isinstance(self.scope, RemoteScope):
                _raise("invalid_runtime_scope")
            _validate_identifier(self.answer_id, "invalid_answer_id")
            if self.answer_id != self.scope.answer_id or not self.selected_slot:
                _raise("invalid_answer")
        if type(self.reason) is not str or not self.reason:
            _raise("invalid_answer")

    @property
    def selected_answer_id(self) -> str:
        return self.answer_id

    @property
    def current_answer_id(self) -> str:
        return self.answer_id

    @property
    def selected_scope(self) -> RemoteScope | None:
        return self.scope

    @property
    def position(self) -> int:
        return self.block_position

    @property
    def block_index(self) -> int:
        return self.block_position

    @property
    def current_block_position(self) -> int:
        return self.block_position

    @property
    def can_control(self) -> bool:
        return self.controls_enabled

    @property
    def current_selection(self) -> str:
        return self.selected_slot

    @property
    def message(self) -> str:
        return _REASON_MESSAGES.get(self.reason, self.reason)

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_slot": self.selected_slot,
            "answer_id": self.answer_id,
            "runtime_scope": None if self.scope is None else self.scope.to_dict(),
            "block_position": self.block_position,
            "controls_enabled": self.controls_enabled,
            "reason": self.reason,
            "state_sequence": self.state_sequence,
            "previous_count": self.previous_count,
            "history_depth": self.history_depth,
            "can_select_previous": self.can_select_previous,
        }

    as_dict = to_dict


@dataclass(frozen=True, slots=True)
class NavigationResult:
    """Explicit metadata-only success/failure from a navigator operation."""

    ok: bool
    reason: str
    state: AnswerSelectionState

    def __post_init__(self) -> None:
        if type(self.ok) is not bool or not isinstance(self.state, AnswerSelectionState):
            raise ValueError("Invalid navigation result")
        if type(self.reason) is not str or not self.reason:
            raise ValueError("Invalid navigation reason")

    @property
    def success(self) -> bool:
        return self.ok

    @property
    def failure_reason(self) -> str:
        return "" if self.ok else self.reason

    @property
    def error(self) -> str:
        return self.failure_reason

    @property
    def message(self) -> str:
        return _REASON_MESSAGES.get(self.reason, self.reason)

    @property
    def answer_id(self) -> str:
        return self.state.answer_id

    @property
    def position(self) -> int:
        return self.state.block_position

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "reason": self.reason, "state": self.state.to_dict()}

    as_dict = to_dict

    def __bool__(self) -> bool:
        return self.ok


class AnswerNavigator:
    """A latest-ten navigator with one selected-reading pin.

    ``previous`` remains the public compatibility name for the immediately
    preceding answer.  The regular window contains the newest answer and nine
    preceding answers.  When the selected reader is otherwise about to age
    out, one tenth preceding answer is retained until the reader returns to
    latest; it never grows beyond eleven records.  The navigator stores only
    answer identities, completion flags and block identities; it never stores
    answer正文 or credentials.
    """

    __slots__ = (
        "_latest",
        "_previous",
        "_history",
        "_selected_slot",
        "_positions",
        "_state_sequence",
        "_last_reason",
        "_max_blocks",
        "_lock",
    )

    def __init__(
        self,
        latest: AnswerRecord | None = None,
        previous: AnswerRecord | None = None,
        *,
        previous_answers: Sequence[AnswerRecord] | None = None,
        max_blocks: int = MAX_BLOCKS,
    ) -> None:
        if type(max_blocks) is not int or not 1 <= max_blocks <= MAX_BLOCKS:
            _raise("invalid_block_count")
        if latest is not None and not isinstance(latest, AnswerRecord):
            _raise("invalid_answer")
        if previous is not None and not isinstance(previous, AnswerRecord):
            _raise("invalid_answer")
        if latest is not None and latest.block_count > max_blocks:
            _raise("invalid_block_count")
        if previous is not None and previous.block_count > max_blocks:
            _raise("invalid_block_count")
        if previous_answers is not None:
            history = list(previous_answers)
            if len(history) > MAX_PREVIOUS_ANSWERS:
                _raise("invalid_answer")
            for item in history:
                if not isinstance(item, AnswerRecord) or item.block_count > max_blocks:
                    _raise("invalid_answer")
            if len({item.scope for item in history}) != len(history):
                _raise("invalid_answer")
            if previous is not None:
                if history and history[0].scope != previous.scope:
                    _raise("invalid_answer")
                if not history:
                    history = [previous]
        else:
            history = [previous] if previous is not None else []
        if latest is not None and any(latest.scope == item.scope for item in history):
            _raise("invalid_answer")
        self._latest = latest
        self._history = history[:MAX_PREVIOUS_ANSWERS]
        self._previous = self._history[0] if self._history else None
        self._selected_slot = "latest" if latest is not None else "previous" if self._history else ""
        self._positions: dict[RemoteScope, int] = {}
        if latest is not None:
            self._positions[latest.scope] = 0
        for item in self._history:
            self._positions[item.scope] = 0
        self._state_sequence = 0
        self._last_reason = "no_answer" if self._selected_slot == "" else "ok"
        self._max_blocks = max_blocks
        self._lock = RLock()

    @property
    def latest(self) -> AnswerRecord | None:
        with self._lock:
            return self._latest

    @property
    def previous(self) -> AnswerRecord | None:
        with self._lock:
            return self._previous

    @property
    def previous_answers(self) -> tuple[AnswerRecord, ...]:
        """Return immediate-previous-first records in the bounded window."""

        with self._lock:
            return tuple(self._history)

    @property
    def previous_count(self) -> int:
        with self._lock:
            return len(self._history)

    @property
    def latest_answer(self) -> AnswerRecord | None:
        return self.latest

    @property
    def previous_answer(self) -> AnswerRecord | None:
        return self.previous

    @property
    def current(self) -> AnswerRecord | None:
        with self._lock:
            return self._record_for_slot_locked(self._selected_slot)

    @property
    def selected(self) -> AnswerRecord | None:
        return self.current

    @property
    def state_sequence(self) -> int:
        with self._lock:
            return self._state_sequence

    @property
    def state(self) -> AnswerSelectionState:
        with self._lock:
            return self._state_locked(self._last_reason)

    def snapshot_components(
        self,
    ) -> tuple[
        AnswerSelectionState,
        AnswerRecord | None,
        AnswerRecord | None,
        AnswerRecord | None,
        tuple[AnswerRecord, ...],
    ]:
        """Return one lock-consistent public selection snapshot.

        The web gateway needs the cursor, selected record, latest record and
        bounded history together.  Reading those properties one by one leaves
        a small race in which a newly completed answer can be combined with
        the previous cursor or history.  Keep this method metadata-only and
        return immutable references from one navigator lock acquisition.
        """

        with self._lock:
            state = self._state_locked(self._last_reason)
            selected = self._record_for_slot_locked(self._selected_slot)
            return (
                state,
                selected,
                self._latest,
                self._previous,
                tuple(self._history),
            )

    @property
    def selection(self) -> AnswerSelectionState:
        return self.state

    @property
    def block_positions(self) -> Mapping[RemoteScope, int]:
        with self._lock:
            return MappingProxyType(dict(self._positions))

    def position_for(self, scope: RemoteScope) -> int:
        if not isinstance(scope, RemoteScope):
            _raise("invalid_runtime_scope")
        with self._lock:
            if scope not in self._positions:
                _raise("stale_answer_scope")
            return self._positions[scope]

    def restore_revision_position(
        self,
        scope: RemoteScope,
        position: int,
    ) -> NavigationResult:
        """Move the selected latest version to a validated semantic match."""

        if not isinstance(scope, RemoteScope):
            _raise("invalid_runtime_scope")
        with self._lock:
            record = self._record_for_slot_locked(self._selected_slot)
            if record is None or record.scope != scope or self._selected_slot != "latest":
                return self._result_locked(False, "stale_answer_scope")
            if type(position) is not int or not 0 <= position < record.block_count:
                return self._result_locked(False, "invalid_block_position")
            if self._positions.get(scope, 0) != position:
                self._positions[scope] = position
                self._bump_locked("revision_position_restored")
            return self._result_locked(True, "revision_position_restored")

    def _record_for_slot_locked(self, slot: str) -> AnswerRecord | None:
        if slot == "latest":
            return self._latest
        if slot == "previous":
            index = 0
        else:
            if not _is_selection_slot(slot) or not slot.startswith("previous_"):
                return None
            index = int(slot[len("previous_") :]) - 1
        return self._history[index] if index < len(self._history) else None

    @staticmethod
    def _slot_for_history_index(index: int) -> str:
        return "previous" if index == 0 else f"previous_{index + 1}"

    def _slot_for_scope_locked(self, scope: RemoteScope | None) -> str:
        if scope is None:
            return ""
        if self._latest is not None and self._latest.scope == scope:
            return "latest"
        for index, item in enumerate(self._history):
            if item.scope == scope:
                return self._slot_for_history_index(index)
        return ""

    def _history_depth_locked(self) -> int:
        if self._selected_slot == "latest":
            return 0
        if self._selected_slot == "previous":
            return 1
        if self._selected_slot.startswith("previous_"):
            return int(self._selected_slot[len("previous_") :])
        return 0

    def _state_locked(self, reason: str) -> AnswerSelectionState:
        record = self._record_for_slot_locked(self._selected_slot)
        if record is None:
            return AnswerSelectionState(state_sequence=self._state_sequence, reason=reason)
        position = min(self._positions.get(record.scope, 0), max(0, record.block_count - 1))
        self._positions[record.scope] = position
        depth = self._history_depth_locked()
        return AnswerSelectionState(
            selected_slot=self._selected_slot,
            answer_id=record.answer_id,
            scope=record.scope,
            block_position=position,
            controls_enabled=record.controls_enabled,
            reason=reason,
            state_sequence=self._state_sequence,
            previous_count=len(self._history),
            history_depth=depth,
            can_select_previous=depth < len(self._history),
        )

    def _result_locked(self, ok: bool, reason: str) -> NavigationResult:
        return NavigationResult(ok, reason, self._state_locked(reason))

    def _bump_locked(self, reason: str) -> None:
        self._state_sequence += 1
        self._last_reason = reason

    def _check_expected_sequence_locked(self, expected: int | None) -> str | None:
        if expected is None:
            return None
        if type(expected) is not int or not 0 <= expected <= MAX_STATE_SEQUENCE:
            return "invalid_state_sequence"
        if expected != self._state_sequence:
            return "stale_state_sequence"
        return None

    def _check_scope_locked(self, scope: RemoteScope | None) -> str | None:
        if scope is None:
            return None
        if not isinstance(scope, RemoteScope):
            return "invalid_runtime_scope"
        if scope not in self._positions:
            return "stale_answer_scope"
        return None

    def _check_answer_id_locked(self, answer_id: str | None, record: AnswerRecord) -> str | None:
        if answer_id is None:
            return None
        try:
            _validate_identifier(answer_id, "invalid_answer_id")
        except RemoteValidationError as error:
            return error.reason
        if answer_id != record.answer_id:
            return "stale_answer"
        return None

    def _replace_window_locked(
        self,
        latest: AnswerRecord | None,
        previous: Sequence[AnswerRecord],
        *,
        reason: str = "window_updated",
    ) -> AnswerSelectionState:
        """Replace the latest slot and newest-first history atomically.

        A historical answer can remain selected while a new latest arrives.
        The latest slot stays empty if the caller only publishes history.
        """

        normalized = ([latest] if latest is not None else []) + list(previous)
        for item in normalized:
            if not isinstance(item, AnswerRecord) or item.block_count > self._max_blocks:
                _raise("invalid_answer")
        scopes = [item.scope for item in normalized]
        if len(set(scopes)) != len(scopes):
            _raise("invalid_answer")
        old_latest = self._latest
        old_history = tuple(self._history)
        old_selected = self._record_for_slot_locked(self._selected_slot)
        old_selected_scope = old_selected.scope if old_selected is not None else None
        old_selected_slot = self._selected_slot
        old_signature = (old_latest, old_history)
        normal_history_size = MAX_PREVIOUS_ANSWERS if latest is None else MAX_RECENT_ANSWERS - 1
        history = list(previous[:normal_history_size])
        # Do not evict what Phone B is actively reading merely because the
        # next answer completed.  This is identity-based (not an index pin),
        # so revision/scope replacement cannot attach an old cursor to a
        # different logical answer.  One pin is the strict maximum.
        if old_selected_slot not in {"", "latest"} and old_selected_scope is not None:
            selected_record = next(
                (item for item in previous if item.scope == old_selected_scope),
                None,
            )
            if selected_record is not None and all(item.scope != selected_record.scope for item in history):
                history[MAX_PREVIOUS_ANSWERS - 1:] = [selected_record]
        new_signature = (latest, tuple(history))
        self._latest = latest
        self._history = history
        self._previous = history[0] if history else None
        valid_records = ([latest] if latest is not None else []) + history
        valid_scopes = {item.scope for item in valid_records}
        self._positions = {
            scope: position
            for scope, position in self._positions.items()
            if scope in valid_scopes
        }
        for item in valid_records:
            self._positions.setdefault(item.scope, 0)

        if old_selected_slot == "latest" and latest is not None:
            self._selected_slot = "latest"
        else:
            preserved_slot = self._slot_for_scope_locked(old_selected_scope)
            fallback = "latest" if latest is not None else "previous" if history else ""
            self._selected_slot = preserved_slot or fallback
        changed = old_signature != new_signature or old_selected_slot != self._selected_slot
        if not changed:
            return self._state_locked("unchanged")
        self._bump_locked(reason)
        return self._state_locked(self._last_reason)

    def replace_window(self, records: Sequence[AnswerRecord]) -> AnswerSelectionState:
        """Publish a chronological window with its newest answer as latest."""

        if not isinstance(records, Sequence):
            _raise("invalid_answer")
        with self._lock:
            previous = list(records)
            if previous and not isinstance(previous[-1], AnswerRecord):
                _raise("invalid_answer")
            latest = previous.pop() if previous else None
            previous.reverse()
            return self._replace_window_locked(latest, previous)

    def set_latest(self, record: AnswerRecord) -> AnswerSelectionState:
        """Publish a latest answer, retaining a bounded history window."""

        if not isinstance(record, AnswerRecord):
            _raise("invalid_answer")
        if record.block_count > self._max_blocks:
            _raise("invalid_block_count")
        with self._lock:
            history = [item for item in (self._latest, *self._history)
                       if item is not None and item.scope != record.scope]
            return self._replace_window_locked(record, history, reason="latest_updated")

    publish = set_latest
    accept = set_latest
    update_latest = set_latest

    def set_previous(self, record: AnswerRecord) -> AnswerSelectionState:
        if not isinstance(record, AnswerRecord):
            _raise("invalid_answer")
        if record.block_count > self._max_blocks:
            _raise("invalid_block_count")
        with self._lock:
            if self._latest is not None and self._latest.scope == record.scope:
                _raise("invalid_answer")
            history = [record] + [item for item in self._history if item.scope != record.scope]
            return self._replace_window_locked(self._latest, history, reason="previous_updated")

    update_previous = set_previous

    def _select_locked(
        self,
        slot: str,
        *,
        scope: RemoteScope | None,
        answer_id: str | None,
        expected_state_sequence: int | None,
    ) -> NavigationResult:
        sequence_reason = self._check_expected_sequence_locked(expected_state_sequence)
        if sequence_reason is not None:
            return self._result_locked(False, sequence_reason)
        scope_reason = self._check_scope_locked(scope)
        if scope_reason is not None:
            return self._result_locked(False, scope_reason)
        target = self._record_for_slot_locked(slot)
        if target is None:
            return self._result_locked(False, "answer_not_available")
        if answer_id is not None:
            try:
                _validate_identifier(answer_id, "invalid_answer_id")
            except RemoteValidationError as error:
                return self._result_locked(False, error.reason)
            # For a switch, scope/answer identify the current request context;
            # the destination is the other retained slot.  Without a scope,
            # an explicit answer_id must identify the destination itself.
            expected_id = scope.answer_id if scope is not None else target.answer_id
            if answer_id != expected_id:
                return self._result_locked(False, "stale_answer")
        if self._selected_slot == slot:
            return self._result_locked(True, "already_selected")
        self._selected_slot = slot
        self._bump_locked("selected_latest" if slot == "latest" else "selected_previous")
        return self._result_locked(True, self._last_reason)

    def select_latest(
        self,
        scope: RemoteScope | None = None,
        answer_id: str | None = None,
        *,
        expected_state_sequence: int | None = None,
    ) -> NavigationResult:
        with self._lock:
            return self._select_locked(
                "latest",
                scope=scope,
                answer_id=answer_id,
                expected_state_sequence=expected_state_sequence,
            )

    def select_previous(
        self,
        scope: RemoteScope | None = None,
        answer_id: str | None = None,
        *,
        expected_state_sequence: int | None = None,
    ) -> NavigationResult:
        with self._lock:
            sequence_reason = self._check_expected_sequence_locked(expected_state_sequence)
            if sequence_reason is not None:
                return self._result_locked(False, sequence_reason)
            scope_reason = self._check_scope_locked(scope)
            if scope_reason is not None:
                return self._result_locked(False, scope_reason)
            current = self._record_for_slot_locked(self._selected_slot)
            if current is None:
                return self._result_locked(False, "no_answer")
            if answer_id is not None:
                answer_reason = self._check_answer_id_locked(answer_id, current)
                if answer_reason is not None:
                    return self._result_locked(False, answer_reason)
            current_depth = self._history_depth_locked()
            target_index = 0 if self._selected_slot == "latest" else current_depth
            if target_index >= len(self._history):
                return self._result_locked(False, "at_oldest_question")
            target_slot = self._slot_for_history_index(target_index)
            self._selected_slot = target_slot
            self._bump_locked("selected_previous")
            return self._result_locked(True, self._last_reason)

    select_latest_answer = select_latest
    select_previous_answer = select_previous
    select_latest_question = select_latest
    select_previous_question = select_previous

    def _move_locked(
        self,
        delta: int,
        *,
        scope: RemoteScope | None,
        answer_id: str | None,
        expected_state_sequence: int | None,
    ) -> NavigationResult:
        sequence_reason = self._check_expected_sequence_locked(expected_state_sequence)
        if sequence_reason is not None:
            return self._result_locked(False, sequence_reason)
        record = self._record_for_slot_locked(self._selected_slot)
        if record is None:
            return self._result_locked(False, "no_answer")
        if scope is not None and scope != record.scope:
            return self._result_locked(False, "stale_answer_scope")
        if scope is not None and scope not in self._positions:
            return self._result_locked(False, "stale_answer_scope")
        answer_reason = self._check_answer_id_locked(answer_id, record)
        if answer_reason is not None:
            return self._result_locked(False, answer_reason)
        if not record.complete and not record.streaming_navigable:
            return self._result_locked(False, "answer_incomplete")
        if record.block_count <= 0:
            return self._result_locked(False, "no_blocks")
        current_position = self._positions.get(record.scope, 0)
        last_position = record.block_count - 1
        next_position = current_position + delta
        if next_position < 0:
            return self._result_locked(False, "at_first_block")
        if next_position > last_position:
            return self._result_locked(False, "at_last_block")
        self._positions[record.scope] = next_position
        self._bump_locked("moved_previous_block" if delta < 0 else "moved_next_block")
        return self._result_locked(True, self._last_reason)

    def previous_block(
        self,
        scope: RemoteScope | None = None,
        answer_id: str | None = None,
        *,
        expected_state_sequence: int | None = None,
    ) -> NavigationResult:
        with self._lock:
            return self._move_locked(
                -1,
                scope=scope,
                answer_id=answer_id,
                expected_state_sequence=expected_state_sequence,
            )

    def next_block(
        self,
        scope: RemoteScope | None = None,
        answer_id: str | None = None,
        *,
        expected_state_sequence: int | None = None,
    ) -> NavigationResult:
        with self._lock:
            return self._move_locked(
                1,
                scope=scope,
                answer_id=answer_id,
                expected_state_sequence=expected_state_sequence,
            )

    prev_block = previous_block
    previous_segment = previous_block
    next_segment = next_block

    def rollback_unconfirmed_block_move(
        self,
        scope: RemoteScope,
        *,
        expected_state_sequence: int,
        expected_position: int,
        prior_position: int,
    ) -> bool:
        """Undo only the exact block move still owned by a failed display ACK.

        A new answer, revision, or intervening command must never be moved by
        an older Phone B timeout.  This is deliberately separate from a user
        navigation command: a failed display receipt may need to restore the
        cursor after the answer's completion flag has changed.
        """

        with self._lock:
            record = self._record_for_slot_locked(self._selected_slot)
            if (
                record is None
                or record.scope != scope
                or self._state_sequence != expected_state_sequence
                or self._positions.get(scope) != expected_position
                or not 0 <= prior_position < record.block_count
            ):
                return False
            self._positions[scope] = prior_position
            self._bump_locked("viewer_ack_failed")
            return True

    def apply(self, command: RemoteCommand) -> NavigationResult:
        """Apply a validated command with a second local scope/sequence fence."""

        if not isinstance(command, RemoteCommand):
            with self._lock:
                return self._result_locked(False, "invalid_command_object")
        try:
            authorize_remote_command(command.role, command.command)
        except RemoteValidationError as error:
            with self._lock:
                return self._result_locked(False, error.reason)
        if command.command == COMMAND_PREVIOUS_ANSWER:
            return self.select_previous(
                command.runtime_scope,
                command.runtime_scope.answer_id,
                expected_state_sequence=command.expected_state_sequence,
            )
        if command.command == COMMAND_LATEST_ANSWER:
            return self.select_latest(
                command.runtime_scope,
                command.runtime_scope.answer_id,
                expected_state_sequence=command.expected_state_sequence,
            )
        if command.command == COMMAND_PREVIOUS_BLOCK:
            return self.previous_block(
                command.runtime_scope,
                command.runtime_scope.answer_id,
                expected_state_sequence=command.expected_state_sequence,
            )
        if command.command == COMMAND_NEXT_BLOCK:
            return self.next_block(
                command.runtime_scope,
                command.runtime_scope.answer_id,
                expected_state_sequence=command.expected_state_sequence,
            )
        # RemoteCommand's constructor makes this unreachable, but keeping a
        # closed failure path makes the adapter safe against forged objects.
        with self._lock:
            return self._result_locked(False, "invalid_command")

    execute = apply
    handle_command = apply

    def clear(self) -> AnswerSelectionState:
        """Drop both retained answers and all positions as one local update."""

        with self._lock:
            self._latest = None
            self._previous = None
            self._history = []
            self._selected_slot = ""
            self._positions.clear()
            self._bump_locked("no_answer")
            return self._state_locked(self._last_reason)


__all__ = [
    "ALLOWED_COMMANDS",
    "ALLOWED_REMOTE_COMMANDS",
    "AnswerNavigator",
    "AnswerRecord",
    "AnswerSelectionState",
    "CMD_LATEST_ANSWER",
    "CMD_NEXT_BLOCK",
    "CMD_PREVIOUS_ANSWER",
    "CMD_PREVIOUS_BLOCK",
    "CMD_SELECT_LATEST",
    "CMD_SELECT_PREVIOUS",
    "COMMAND_LATEST_ANSWER",
    "COMMAND_NEXT",
    "COMMAND_NEXT_BLOCK",
    "COMMAND_PREVIOUS_ANSWER",
    "COMMAND_PREVIOUS_BLOCK",
    "COMMAND_PREV_BLOCK",
    "COMMAND_SELECT_LATEST_ANSWER",
    "COMMAND_SELECT_PREVIOUS_ANSWER",
    "MAX_BLOCKS",
    "MAX_ID_LENGTH",
    "MAX_PREVIOUS_ANSWERS",
    "MAX_STATE_SEQUENCE",
    "MAX_TOKEN_LENGTH",
    "MIN_TOKEN_LENGTH",
    "MobileRole",
    "NavigationResult",
    "REMOTE_COMMAND_LATEST_ANSWER",
    "REMOTE_COMMAND_NEXT",
    "REMOTE_COMMAND_NEXT_BLOCK",
    "REMOTE_COMMAND_PREV_BLOCK",
    "REMOTE_COMMAND_PREVIOUS_ANSWER",
    "REMOTE_COMMAND_PREVIOUS_BLOCK",
    "REMOTE_COMMAND_SELECT_LATEST_ANSWER",
    "REMOTE_COMMAND_SELECT_PREVIOUS_ANSWER",
    "REMOTE_COMMANDS",
    "RemoteAuthorizationError",
    "RemoteCommand",
    "RemoteScope",
    "RemoteValidationError",
    "RoleAuthentication",
    "RoleTokenSet",
    "authorize_remote_command",
    "authorize_role",
    "validate_command",
    "validate_remote_command",
]
