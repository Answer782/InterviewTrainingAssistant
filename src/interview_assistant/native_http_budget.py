"""Durable attempt ledger at HTTPX's actual native dispatch boundary.

No credentials, headers, or full request bodies are persisted. A dispatch hook
is an attempted native request, not proof of server receipt or billing.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    import httpx


HTTP_SCOPE = ContextVar('ita_real_acceptance_http_scope', default=MappingProxyType({}))
LEDGER_ENV = 'INTERVIEW_HTTP_BUDGET_LEDGER'
RUN_ID_ENV = 'INTERVIEW_HTTP_BUDGET_RUN_ID'
FINAL_GATE_ENV = 'INTERVIEW_HTTP_BUDGET_FINAL_GATE'
STATISTICS_ENV = 'INTERVIEW_HTTP_STATISTICS_ONLY'
STATISTICS_OPERATION_ENV = 'INTERVIEW_HTTP_STATISTICS_OPERATION_ID'
STATISTICS_OBSERVATION_ENV = 'INTERVIEW_HTTP_STATISTICS_OBSERVATION_ID'
STATISTICS_PATH_ENV = 'INTERVIEW_HTTP_STATISTICS_PATH'
_STATISTICS_PURPOSES = ('answer', 'summary', 'probe', 'initialize', 'other')
MAX_LEDGER_BYTES = 4 * 1024 * 1024
# The authorized ceiling belongs to the durable ledger. Keep parsing bounded
# while allowing an explicitly recorded budget extension without a new ledger.
MAX_REQUEST_BUDGET = 10_000
_SCOPE_FIELDS = frozenset({
    'owner_id', 'purpose', 'case_id', 'project_id', 'pack_epoch', 'session_id',
    'question_id', 'revision', 'answer_id', 'attempt_number', 'request_id',
})


_USAGE_BINDING = 'ita_actual_usage_binding'
_USAGE_OBSERVATION = 'ita_actual_usage_observation'
_USAGE_DIAGNOSTIC = 'ita_actual_usage_diagnostic'
_RESPONSE_HEADERS_DIAGNOSTIC = 'ita_response_headers_diagnostic'
_USAGE_CORE = ('prompt_tokens', 'completion_tokens', 'total_tokens')
_USAGE_OPTIONAL = ('prompt_cache_hit_tokens', 'prompt_cache_miss_tokens', 'reasoning_tokens')
_MAX_USAGE_TOKENS = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class NativeHttpDispatchReceipt:
    """Only identity produced by one original durable dispatch reservation."""
    sequence: int
    request_receipt_id: str
    run_id: str


@dataclass(frozen=True, slots=True)
class _HttpUsageBinding:
    # Borrow the original request and writer; this is no new lifecycle owner.
    request: httpx.Request
    budget: HttpRequestBudget
    receipt: NativeHttpDispatchReceipt


@dataclass(slots=True)
class _HttpUsageObservation:
    binding: _HttpUsageBinding
    values: dict[str, int] | None = None
    error: str | None = None


def _actual_usage_values(value: object) -> dict[str, int] | None:
    """Copy finite actual response counters, never body/headers/free metadata."""
    if not isinstance(value, dict):
        return None
    copied: dict[str, int] = {}
    for key in _USAGE_CORE:
        item = value.get(key)
        if type(item) is not int or not 0 <= item <= _MAX_USAGE_TOKENS:
            return None
        copied[key] = item
    for key in _USAGE_OPTIONAL:
        if key in value:
            item = value[key]
            if type(item) is not int or not 0 <= item <= _MAX_USAGE_TOKENS:
                return None
            copied[key] = item
    # DeepSeek-compatible reasoning counts may occur in this exact subobject.
    details = value.get('completion_tokens_details')
    if isinstance(details, dict) and 'reasoning_tokens' in details:
        item = details['reasoning_tokens']
        if type(item) is not int or not 0 <= item <= _MAX_USAGE_TOKENS:
            return None
        if 'reasoning_tokens' in copied and copied['reasoning_tokens'] != item:
            return None
        copied['reasoning_tokens'] = item
    return copied


def response_usage_projection(row: dict[str, object]) -> dict[str, object]:
    """Optional old/new ledger projection; malformed usage cannot fail close."""
    status = row.get('response_usage_status', 'missing')
    if status in ('invalid', 'conflict'):
        return {'response_usage': None, 'response_usage_status': status}
    if status == 'missing' and row.get('response_usage') is None:
        return {'response_usage': None, 'response_usage_status': 'missing'}
    values = _actual_usage_values(row.get('response_usage'))
    if status != 'recorded' or values is None:
        return {'response_usage': None, 'response_usage_status': 'invalid'}
    return {'response_usage': values, 'response_usage_status': 'recorded'}


def observe_response_usage(response: httpx.Response, payload: dict[str, object]) -> None:
    """Collect at an existing decode point; no file I/O, tasks or new awaits."""
    audit = HttpDispatchAudit._active
    if audit is None or audit.budget is None:
        return
    try:
        binding = response.request.extensions.get(_USAGE_BINDING)
        if not isinstance(binding, _HttpUsageBinding):
            return
        if binding.request is not response.request or binding.budget is not audit.budget:
            response.extensions[_USAGE_DIAGNOSTIC] = 'physical_receipt_request_mismatch'
            return
        raw = payload.get('usage')
        if raw is None:
            return  # Normal intermediate SSE events have no final usage.
        observation = response.extensions.get(_USAGE_OBSERVATION)
        if observation is None:
            observation = _HttpUsageObservation(binding)
            response.extensions[_USAGE_OBSERVATION] = observation
        if not isinstance(observation, _HttpUsageObservation) or observation.binding is not binding:
            response.extensions[_USAGE_DIAGNOSTIC] = 'physical_receipt_observation_mismatch'
            return
        if observation.error is not None:
            return
        values = _actual_usage_values(raw)
        if values is None:
            observation.values, observation.error = None, 'invalid'
        elif observation.values is not None and observation.values != values:
            observation.values, observation.error = None, 'conflict'
        else:
            observation.values = values
    except Exception:
        # Accounting owns no business terminal. No exception/body is logged.
        response.extensions[_USAGE_DIAGNOSTIC] = 'usage_observation_failed'


async def flush_response_usage(response: httpx.Response | None) -> asyncio.CancelledError | None:
    """After original response cleanup, await the same original writer.

    Return a real caller cancellation for the original API's primary-error
    handling. Accounting exceptions never replace its existing primary cause.
    File cancellation joins its same worker via the original transaction API.
    """
    audit = HttpDispatchAudit._active
    if response is None or audit is None or audit.budget is None:
        return None
    try:
        binding = response.request.extensions.get(_USAGE_BINDING)
        observation = response.extensions.get(_USAGE_OBSERVATION)
        if not isinstance(binding, _HttpUsageBinding) or observation is None:
            return None  # Old/no-usage requests stay missing, never become 0.
        if (binding.request is not response.request or binding.budget is not audit.budget
                or not isinstance(observation, _HttpUsageObservation)
                or observation.binding is not binding):
            response.extensions[_USAGE_DIAGNOSTIC] = 'physical_receipt_request_mismatch'
            return None
        if not response.is_closed:
            response.extensions[_USAGE_DIAGNOSTIC] = 'usage_response_close_unconfirmed'
            return None
        await audit._file_transaction(binding.budget.record_response_usage, binding.receipt,
                                      observation.values, observation.error)
    except asyncio.CancelledError as error:
        return error
    except Exception:
        # If storage itself is unavailable, original absent/null usage is the
        # durable missing marker. Do not retry, fabricate 0 or fail shutdown.
        response.extensions[_USAGE_DIAGNOSTIC] = 'usage_write_failed'
    return None


def _safe_scope(scope):
    # Only transport identities enter the ledger. Arbitrary caller metadata
    # (question text, prompt, credentials) must never become audit content.
    result = {}
    for key, value in scope.items():
        if key not in _SCOPE_FIELDS:
            continue
        if type(value) is int and 0 <= value <= 1_000_000:
            result[key] = value
        elif isinstance(value, str) and len(value) <= 1024:
            result[key] = value
        else:
            raise LedgerInvalid('request_scope_field_invalid')
    return result


class RequestBudgetExceeded(RuntimeError):
    pass


class LedgerInvalid(RuntimeError):
    pass


def atomic_json(path: Path, value, *, create_only=False, max_bytes=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            if max_bytes is not None and os.fstat(handle.fileno()).st_size > max_bytes:
                raise LedgerInvalid('request_ledger_over_limit')
            os.fsync(handle.fileno())
        if create_only:
            # An atomic hard link refuses an existing immutable freeze ticket,
            # including a creator racing between the preliminary check/write.
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ProcessLock:
    """Keep the first cleanup faults and the original handle until it closes."""

    def __init__(self, path, *, timeout=0.0):
        self.path = Path(path)
        self.handle = None
        self._unlock_pending = False
        self.unlock_error: BaseException | None = None
        self.close_error: BaseException | None = None
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 <= timeout <= 2:
            raise LedgerInvalid('request_ledger_lock_timeout_invalid')
        self.timeout = float(timeout)

    def __enter__(self):
        if self.handle is not None:
            raise LedgerInvalid('request_ledger_lock_already_entered')
        self.unlock_error = self.close_error = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('a+b')
        try:
            self.handle.seek(0, os.SEEK_END)
            if self.handle.tell() == 0:
                self.handle.write(b'0')
                self.handle.flush()
            self.handle.seek(0)
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._unlock_pending = True
                    break
                except OSError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise LedgerInvalid('request_ledger_already_locked') from None
                    time.sleep(min(0.01, remaining))
        except BaseException as failure:
            self.__exit__(type(failure), failure, failure.__traceback__)
            raise
        return self

    def __exit__(self, _exc_type=None, exc=None, _tb=None):
        handle = self.handle
        if handle is None:
            return
        unlock_error = close_error = None
        if self._unlock_pending:
            # Cleanup retry keeps the same file object. Repeating explicit
            # unlock after an uncertain attempt is unnecessary.
            self._unlock_pending = False
            try:
                if os.name == 'nt':
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except BaseException as error:
                self.unlock_error = unlock_error = error
        if self.close_error is not None and getattr(handle, 'closed', False):
            # The wrapper lost its original descriptor during a failed close.
            # Its later no-op cannot prove that the native lock was released.
            close_error = self.close_error
        else:
            try:
                handle.close()
            except BaseException as error:
                self.close_error = self.close_error or error
                close_error = error
            else:
                self.handle = None
        if exc is not None:
            if unlock_error is not None:
                exc.add_note('request_ledger_unlock_failed')
            if close_error is not None:
                exc.add_note('request_ledger_handle_close_unconfirmed')
        elif unlock_error is not None:
            if close_error is not None:
                raise unlock_error from close_error
            raise unlock_error
        elif close_error is not None:
            raise close_error


@dataclass(slots=True)
class _RegisteredOwnerScope:
    fields: dict[str, str | int]
    active: int = 0
    retained: bool = False


class HttpRequestBudget:
    """Exclusive text run or shared GUI transactions on the same ledger.

    Thread lock always precedes the OS lock. A shared instance holds the OS
    lock only while reading/writing one transaction, never for a network flow.
    """
    def __init__(self, path, *, run_id: str, final_gate=False, shared=False):
        self.path = Path(path)
        self.run_id = str(run_id)
        if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', self.run_id) is None:
            raise LedgerInvalid('request_budget_run_id_invalid')
        if type(final_gate) is not bool or type(shared) is not bool:
            raise LedgerInvalid('request_budget_mode_invalid')
        self.final_gate = final_gate is True
        self.shared = shared
        self.exhausted = threading.Event()
        self._thread_lock = threading.RLock()
        self._process_lock = ProcessLock(
            self.path.with_suffix(self.path.suffix + '.lock'), timeout=2.0 if shared else 0.0,
        )
        self._locked = False
        self._entered = False
        # The event loop reads owner metadata while background transactions
        # can hold the ledger lock across OS lock waits, fsync and replace.
        self._scope_lock = threading.RLock()
        self._scope_by_owner: dict[str, _RegisteredOwnerScope] = {}

    def __enter__(self):
        with self._thread_lock:
            if self._entered:
                raise LedgerInvalid('request_ledger_already_entered')
            if not self.shared:
                self._process_lock.__enter__()
                self._locked = True
            self._entered = True
            try:
                with self._transaction():
                    self._read()
            except BaseException as failure:
                self.__exit__(type(failure), failure, failure.__traceback__)
                raise
        return self

    def __exit__(self, *failure):
        with self._thread_lock:
            self._entered = False
            self._locked = False
            self._process_lock.__exit__(*failure)

    @contextmanager
    def _transaction(self):
        with self._thread_lock:
            if not self._entered:
                raise LedgerInvalid('request_ledger_lock_required')
            if not self.shared:
                yield
                return
            # The next transaction cannot substitute a fresh lock owner
            # when the original file handle still needs cleanup.
            with self._process_lock:
                self._locked = True
                try:
                    yield
                finally:
                    self._locked = False

    def _read(self):
        if not self._locked:
            raise LedgerInvalid('request_ledger_lock_required')
        try:
            with self.path.open('rb') as handle:
                raw = handle.read(MAX_LEDGER_BYTES + 1)
            if len(raw) > MAX_LEDGER_BYTES:
                raise LedgerInvalid('request_ledger_over_limit')
            value = json.loads(raw.decode('utf-8'))
        except (OSError, ValueError, UnicodeError):
            raise LedgerInvalid('request_ledger_missing_or_invalid') from None
        if (not isinstance(value, dict) or type(value.get('schema_version')) is not int
                or value['schema_version'] != 1
                or type(value.get('limit')) is not int
                or not 20 < value['limit'] <= MAX_REQUEST_BUDGET
                or type(value.get('reserved_for_final_real_session_gate')) is not int
                or not 20 <= value['reserved_for_final_real_session_gate'] < value['limit']
                or value.get('historical_requests_included') is not False
                or not isinstance(value.get('requests'), list)
                or type(value.get('issued')) is not int
                or value['issued'] != len(value['requests'])
                or not 0 <= value['issued'] <= value['limit']):
            raise LedgerInvalid('request_ledger_contract_invalid')
        receipts = set()
        for sequence, row in enumerate(value['requests'], 1):
            if (not isinstance(row, dict) or type(row.get('sequence')) is not int
                    or row['sequence'] != sequence or not isinstance(row.get('request_receipt_id'), str)
                    or not row['request_receipt_id'] or row['request_receipt_id'] in receipts
                    or not isinstance(row.get('scope'), dict)
                    or not isinstance(row.get('run_id'), str) or not row['run_id']
                    or row.get('host') != 'api.deepseek.com'
                    or type(row.get('final_gate')) is not bool
                    or (sequence > value['limit'] - value['reserved_for_final_real_session_gate']
                        and row['final_gate'] is not True)):
                raise LedgerInvalid('request_ledger_dispatch_receipt_invalid')
            receipts.add(row['request_receipt_id'])
        return value

    @property
    def issued(self):
        with self._transaction():
            return self._read()['issued']

    def _register_owner(self, owner_id: str, scope) -> _RegisteredOwnerScope:
        # Called with the scope lock. Only content-free identities
        # become part of the scope and a live one is never evicted.
        if len(owner_id) > 1024:
            raise LedgerInvalid('request_owner_over_limit')
        incoming = _safe_scope(scope)
        entry = self._scope_by_owner.get(owner_id)
        if entry is None:
            if len(self._scope_by_owner) >= 2048:
                raise LedgerInvalid('request_owner_registry_over_limit')
            entry = self._scope_by_owner[owner_id] = _RegisteredOwnerScope(incoming)
        else:
            if any(entry.fields[key] != value for key, value in incoming.items() if key in entry.fields):
                raise LedgerInvalid('request_owner_scope_conflict')
            entry.fields.update(incoming)
        return entry

    def register_owner(self, owner_id, scope):
        with self._scope_lock:
            self._register_owner(str(owner_id), scope).retained = True

    @contextmanager
    def bound_owner(self, owner_id, scope):
        owner_id = str(owner_id)
        with self._scope_lock:
            entry = self._register_owner(owner_id, scope)
            entry.active += 1
        try:
            yield
        finally:
            with self._scope_lock:
                entry.active -= 1
                if not entry.active and not entry.retained:
                    del self._scope_by_owner[owner_id]

    def scope(self, owner_id):
        with self._scope_lock:
            entry = self._scope_by_owner.get(str(owner_id))
            return dict(entry.fields) if entry is not None else {}

    def reserve_dispatch(self, *, method, host, path, body_hash, scope):
        # Preserve the existing integer API; one same reservation writer below.
        return self.reserve_dispatch_receipt(method=method, host=host, path=path,
                                             body_hash=body_hash, scope=scope).sequence

    def reserve_dispatch_receipt(self, *, method, host, path, body_hash, scope):
        if host != 'api.deepseek.com':
            raise LedgerInvalid('unexpected_outbound_host')
        with self._transaction():
            data = self._read()
            ordinary_ceiling = data['limit'] - data['reserved_for_final_real_session_gate']
            ceiling = data['limit'] if self.final_gate else ordinary_ceiling
            if data['issued'] >= ceiling:
                self.exhausted.set()
                raise RequestBudgetExceeded('request_budget_exhausted' if self.final_gate else 'final_gate_reserved')
            sequence = data['issued'] + 1
            row = dict(sequence=sequence, request_receipt_id=uuid4().hex, run_id=self.run_id,
                       dispatched_utc=datetime.now(UTC).isoformat(),
                       dispatch_boundary='httpx_native_request_hook_before_transport_send',
                       method=str(method), host=str(host), path=str(path), body_sha256=str(body_hash),
                       final_gate=self.final_gate, scope=_safe_scope(scope), response_status=None,
                       process_id=os.getpid())
            data['requests'].append(row)
            data['issued'] = sequence
            # The durable increment precedes the hook return. Failed storage
            # cannot authorize a network send; a crash never loses a dispatch.
            atomic_json(self.path, data, max_bytes=MAX_LEDGER_BYTES)
            return NativeHttpDispatchReceipt(sequence, row['request_receipt_id'], row['run_id'])

    def response(self, sequence, status, *, receipt: NativeHttpDispatchReceipt | None = None):
        with self._transaction():
            data = self._read()
            if not isinstance(sequence, int) or not 1 <= sequence <= data['issued']:
                raise LedgerInvalid('unknown_dispatch_response')
            row = data['requests'][sequence - 1]
            if receipt is not None and (
                receipt.sequence != sequence or receipt.run_id != self.run_id
                or row['request_receipt_id'] != receipt.request_receipt_id
                or row['run_id'] != receipt.run_id
            ):
                raise LedgerInvalid('response_headers_physical_receipt_mismatch')
            row['response_status'] = int(status)
            row['response_headers_utc'] = datetime.now(UTC).isoformat()
            atomic_json(self.path, data, max_bytes=MAX_LEDGER_BYTES)


    def record_response_usage(
        self, receipt: NativeHttpDispatchReceipt,
        values: dict[str, int] | None, error: str | None,
    ) -> None:
        """Update only this original physical row under its existing locks.

        Same values are byte-idempotent. Invalid/conflicting observations stay
        missing/error; they never alter count, owner, scope or response status.
        """
        with self._transaction():
            data = self._read()
            if (type(receipt.sequence) is not int or not 1 <= receipt.sequence <= data['issued']
                    or receipt.run_id != self.run_id):
                raise LedgerInvalid('usage_physical_receipt_invalid')
            row = data['requests'][receipt.sequence - 1]
            if (row['request_receipt_id'] != receipt.request_receipt_id
                    or row['run_id'] != receipt.run_id):
                raise LedgerInvalid('usage_physical_receipt_mismatch')
            previous = response_usage_projection(row)
            prior_status = previous['response_usage_status']
            if prior_status in ('invalid', 'conflict'):
                return
            if error not in (None, 'invalid', 'conflict'):
                error = 'invalid'
            checked = _actual_usage_values(values) if values is not None else None
            if error is not None or values is not None and checked is None:
                replacement = {'response_usage': None, 'response_usage_status': error or 'invalid'}
            elif checked is None:
                return
            elif prior_status == 'recorded' and previous['response_usage'] != checked:
                replacement = {'response_usage': None, 'response_usage_status': 'conflict'}
            else:
                replacement = {'response_usage': checked, 'response_usage_status': 'recorded'}
            if all(row.get(key) == item for key, item in replacement.items()):
                return
            row.update(replacement)
            # Optional accounting never makes an otherwise valid ledger exceed
            # its original size boundary. Storage/lock failure leaves missing.
            try:
                atomic_json(self.path, data, max_bytes=MAX_LEDGER_BYTES)
            except LedgerInvalid:
                raise LedgerInvalid('usage_ledger_capacity_unavailable') from None


class HttpDispatchAudit:
    """Instrument all created HTTPX pools, retaining production transports."""
    _active = None

    def __init__(self, budget=None, *, allowed_host='api.deepseek.com', deny_all=False, pass_other_hosts=False,
                 statistics=None):
        self.budget = budget
        self.allowed_host = allowed_host
        self.deny_all = deny_all
        self.pass_other_hosts = pass_other_hosts
        self._original = None
        self._api_methods = None
        # Fixed candidate-only observation; no request ledger or admission cap.
        self._statistics = statistics
        self._statistics_counts = dict.fromkeys(_STATISTICS_PURPOSES, 0)
        self._statistics_lock = threading.Lock()
        self._statistics_started = time.monotonic_ns()
        self._statistics_native_only = True
        self._statistics_calls = 0
        self._statistics_write_error = ''

    def statistics_snapshot(self, *, complete=False):
        with self._statistics_lock:
            return dict(kind='candidate_http_hook_statistics_v1', schema_version=1,
                operation_id=self._statistics[1], observation_id=self._statistics[2],
                process_id=os.getpid(), started_monotonic_ns=self._statistics_started,
                finished_monotonic_ns=time.monotonic_ns() if complete else None,
                counts=dict(self._statistics_counts), total=sum(self._statistics_counts.values()),
                complete=complete and self._statistics_calls == 0,
                active_api_calls=self._statistics_calls,
                native_transport_only=self._statistics_native_only,
                boundary='httpx_request_hook_before_transport_send',
                server_receipt_proven=False, billing_proven=False)

    def _statistics_call(self, delta):
        if self._statistics is not None:
            with self._statistics_lock:
                self._statistics_calls += delta

    def _publish_statistics(self, *, normal_exit):
        # Same audit owner, after original lifecycle cleanup; no background work.
        # Filesystem I/O has no arbitrary wall-clock completion guarantee.
        try:
            payload = self.statistics_snapshot(complete=normal_exit)
            # Never replace an observation belonging to an earlier child.
            atomic_json(self._statistics[0], payload, create_only=True)
        except Exception as error:
            # Optional observation failure must preserve the business result.
            self._statistics_write_error = type(error).__name__

    async def request_hook(self, request, *, native_transport=False):
        if HttpDispatchAudit._active is not self:
            raise LedgerInvalid('native_http_audit_not_active')
        if self.deny_all:
            raise LedgerInvalid('network_disabled_for_local_contract_validation')
        if request.url.host != self.allowed_host:
            if self.pass_other_hosts:
                return
            raise LedgerInvalid('unexpected_outbound_host')
        if self._statistics is not None:
            purpose = HTTP_SCOPE.get().get('purpose')
            if purpose == 'bootstrap':
                purpose = 'initialize'
            if not isinstance(purpose, str) or purpose not in _STATISTICS_PURPOSES:
                purpose = 'other'
            # No await, body, headers or key access; later failure/cancellation
            # does not erase arrival at this client hook boundary.
            with self._statistics_lock:
                self._statistics_counts[purpose] += 1
                self._statistics_native_only &= native_transport
            return
        if self.budget is None:
            raise LedgerInvalid('native_dispatch_without_budget')
        scope = dict(HTTP_SCOPE.get())
        owner = scope.get('owner_id', '')
        scope.update(self.budget.scope(owner))
        receipt = await self._file_transaction(
            self.budget.reserve_dispatch_receipt, method=request.method, host=request.url.host,
            path=request.url.path, body_hash=hashlib.sha256(request.content).hexdigest(), scope=scope,
        )
        request.extensions['ita_acceptance_sequence'] = receipt.sequence
        request.extensions[_USAGE_BINDING] = _HttpUsageBinding(request, self.budget, receipt)

    async def response_hook(self, response):
        if self._statistics is not None or response.request.url.host != self.allowed_host:
            return
        binding = response.request.extensions.get(_USAGE_BINDING)
        if binding is None:
            return
        if (not isinstance(binding, _HttpUsageBinding) or binding.request is not response.request
                or binding.budget is not self.budget):
            response.extensions[_RESPONSE_HEADERS_DIAGNOSTIC] = 'response_headers_receipt_request_mismatch'
            return
        try:
            await self._file_transaction(binding.budget.response, binding.receipt.sequence,
                                         response.status_code, receipt=binding.receipt)
        except Exception:
            # Admission already committed. Keep a content-free projection
            # diagnostic on this response and let the caller consume it.
            # Caller cancellation still joins the original transaction.
            response.extensions[_RESPONSE_HEADERS_DIAGNOSTIC] = 'response_headers_write_failed'

    @staticmethod
    async def _file_transaction(operation, *args, **kwargs):
        # File locks/fsync must not stop the Qt event loop. Cancellation waits
        # for the very same worker, preserving a durable conservative count
        # without authorizing the cancelled request to enter the transport.
        task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
        cancelled = False
        while True:
            try:
                result = await asyncio.shield(task)
                break
            except asyncio.CancelledError:
                cancelled = True
                if task.cancelled():
                    raise
            except BaseException:
                if cancelled:
                    raise asyncio.CancelledError from None
                raise
        if cancelled:
            raise asyncio.CancelledError
        return result

    def __enter__(self):
        import httpx

        from interview_assistant.answer.deepseek_api import DeepSeekApiClient
        if HttpDispatchAudit._active is not None:
            raise LedgerInvalid('nested_native_http_audit_not_allowed')
        if self._statistics is not None and (self.budget is not None or self.deny_all):
            raise LedgerInvalid('http_statistics_budget_mode_mixed')
        if not self.deny_all and self.budget is None and self._statistics is None:
            raise LedgerInvalid('native_dispatch_without_budget')
        # Capture every original before the first global mutation.
        self._original = httpx.AsyncClient.__init__
        original_stream = DeepSeekApiClient.stream_events
        original_post = DeepSeekApiClient.post_json
        self._api_methods = (DeepSeekApiClient, original_stream, original_post)
        original = self._original
        audit = self

        def initialize(client, *args, **kwargs):
            hooks = {key: list(value) for key, value in (kwargs.get('event_hooks') or {}).items()}
            if audit._statistics is None:
                hooks.setdefault('request', []).insert(0, audit.request_hook)
            else:
                async def statistics_hook(request):
                    # Use the same URL lookup as HTTPX sends, including mounts
                    # and proxy routes. Unavailable evidence must not fail a request.
                    try:
                        transport = client._transport_for_url(request.url)
                    except Exception:
                        transport = None
                    await audit.request_hook(request,
                        native_transport=type(transport) is httpx.AsyncHTTPTransport)
                hooks.setdefault('request', []).insert(0, statistics_hook)
            if not audit.deny_all:
                hooks.setdefault('response', []).append(audit.response_hook)
            kwargs['event_hooks'] = hooks
            return original(client, *args, **kwargs)

        async def stream(client, path, payload, **kwargs):
            scope = dict(HTTP_SCOPE.get()) | dict(owner_id=str(kwargs.get('owner_id', '')),
                                                purpose=str(kwargs.get('purpose', 'stream')))
            generator = original_stream(client, path, payload, **kwargs)
            audit._statistics_call(1)
            try:
                while True:
                    token = HTTP_SCOPE.set(scope)
                    try:
                        item = await anext(generator)
                    except StopAsyncIteration:
                        break
                    finally:
                        HTTP_SCOPE.reset(token)
                    yield item
            finally:
                token = HTTP_SCOPE.set(scope)
                try:
                    await generator.aclose()
                finally:
                    HTTP_SCOPE.reset(token)
                    audit._statistics_call(-1)

        async def post(client, path, payload, **kwargs):
            token = HTTP_SCOPE.set(dict(HTTP_SCOPE.get()) | dict(owner_id=str(kwargs.get('owner_id', '')),
                                                               purpose=str(kwargs.get('purpose', 'post'))))
            audit._statistics_call(1)
            try:
                return await original_post(client, path, payload, **kwargs)
            finally:
                HTTP_SCOPE.reset(token)
                audit._statistics_call(-1)

        try:
            httpx.AsyncClient.__init__ = initialize
            DeepSeekApiClient.stream_events = stream
            DeepSeekApiClient.post_json = post
            HttpDispatchAudit._active = self
        except BaseException as failure:
            self.__exit__(type(failure), failure, failure.__traceback__)
            raise
        return self

    def __exit__(self, *failure):
        import httpx
        if self._original is not None:
            httpx.AsyncClient.__init__ = self._original
        if self._api_methods is not None:
            klass, stream, post = self._api_methods
            klass.stream_events = stream
            klass.post_json = post
        if HttpDispatchAudit._active is self:
            HttpDispatchAudit._active = None
            if self._statistics is not None:
                self._publish_statistics(normal_exit=not failure or failure[0] is None)


def register_http_budget_owner(owner_id, scope):
    """Bind production answer identity only when native auditing is enabled."""
    audit = HttpDispatchAudit._active
    if audit is not None and audit.budget is not None:
        audit.budget.register_owner(owner_id, scope)


@contextmanager
def bind_http_budget_owner(owner_id, scope):
    """Keep this scope through the original provider stream and its cleanup."""
    audit = HttpDispatchAudit._active
    if audit is None or audit.budget is None:
        yield
        return
    with audit.budget.bound_owner(owner_id, scope):
        yield


@contextmanager
def optional_http_budget_audit(environment=None):
    """Explicit diagnostic entry shared by text/GUI/restart processes.

    Disabled by default. A configured ledger must already exist; this entry
    never creates or resets a request budget. Non-DeepSeek hosts retain their
    normal transports, including the localhost Qwen service.
    """
    environment = os.environ if environment is None else environment
    keys = (LEDGER_ENV, RUN_ID_ENV, FINAL_GATE_ENV)
    statistics_keys = (STATISTICS_ENV, STATISTICS_OPERATION_ENV,
                       STATISTICS_OBSERVATION_ENV, STATISTICS_PATH_ENV)
    if any(key in environment for key in statistics_keys):
        if any(key in environment for key in keys):
            raise LedgerInvalid('http_statistics_budget_environment_mixed')
        if (not all(type(environment.get(key)) is str and environment[key] for key in statistics_keys)
                or environment[STATISTICS_ENV] != '1'
                or re.fullmatch(r'[0-9a-f]{32}', environment[STATISTICS_OPERATION_ENV]) is None
                or re.fullmatch(r'[0-9a-f]{32}', environment[STATISTICS_OBSERVATION_ENV]) is None):
            raise LedgerInvalid('http_statistics_environment_invalid')
        operation = environment[STATISTICS_OPERATION_ENV]
        observation = environment[STATISTICS_OBSERVATION_ENV]
        path = Path(environment[STATISTICS_PATH_ENV])
        if (not path.is_absolute() or '..' in path.parts or not path.parent.is_dir()
                or path.name != f'http-dispatch-statistics-{operation}-{observation}.json'
                or path.exists()):
            raise LedgerInvalid('http_statistics_fresh_operation_path_required')
        with HttpDispatchAudit(pass_other_hosts=True,
                               statistics=(path, operation, observation)) as audit:
            yield audit
        return
    if not any(key in environment for key in keys):
        yield None
        return
    if not all(isinstance(environment.get(key), str) and environment[key] for key in keys):
        raise LedgerInvalid('request_budget_environment_incomplete')
    path = Path(environment[LEDGER_ENV])
    if not path.is_absolute() or not path.is_file():
        raise LedgerInvalid('request_budget_existing_absolute_ledger_required')
    if environment[FINAL_GATE_ENV] not in {'0', '1'}:
        raise LedgerInvalid('request_budget_final_gate_invalid')
    with HttpRequestBudget(path, run_id=environment[RUN_ID_ENV],
                           final_gate=environment[FINAL_GATE_ENV] == '1', shared=True) as budget:
        with HttpDispatchAudit(budget, pass_other_hosts=True):
            yield budget
