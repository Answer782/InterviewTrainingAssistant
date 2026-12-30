"""Strict decoder for untrusted diagnostic JSON; no arbitrary fields survive."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import UTC, datetime
from math import isfinite
from typing import TypeGuard

from .diagnostic_events import (
    _HASH,
    _RUN_ID,
    _SECRET,
    AsrDiagnosticIdentity,
    CloudUsageMetrics,
    DiagnosticEvent,
    DiagnosticLevel,
    DiagnosticScope,
    DiagnosticStage,
    DiagnosticState,
    DiagnosticStats,
    RuntimeDiagnosticMetrics,
    _identifier,
    _integer,
    _signed_integer,
)


@dataclass(frozen=True, slots=True)
class ValidatedDiagnosticRecord:
    schema_version: int
    event_id: str
    utc: str
    monotonic_ns: int
    process_sequence: int
    process_id: int
    instance_id: str
    run_id: str
    release_version: str
    generation: str
    source_sha256: str
    event: DiagnosticEvent
    sink_counters: dict[str, int]


def _string_mapping(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict) and all(type(key) is str for key in value)


def _object(value: object, expected: set[str]) -> dict[str, object]:
    if not _string_mapping(value) or set(value) != expected:
        raise ValueError("diagnostic_record_fields_invalid")
    return value


def read_string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("diagnostic_string_invalid")
    return value


def read_integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("diagnostic_integer_invalid")
    _integer(value)
    return value


def read_optional_integer(value: object) -> int | None:
    return None if value is None else read_integer(value)


def read_optional_signed_integer(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError('diagnostic_signed_integer_invalid')
    _signed_integer(value)
    return value


def read_optional_number(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("diagnostic_number_invalid")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("diagnostic_number_invalid") from None
    if not isfinite(number):
        raise ValueError("diagnostic_number_invalid")
    return number


def read_optional_flag(value: object) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise ValueError("diagnostic_flag_invalid")
    return value


def _runtime(value: object) -> RuntimeDiagnosticMetrics | None:
    if value is None:
        return None
    expected = {f.name for f in fields(RuntimeDiagnosticMetrics)}
    legacy = expected - {
        "capture_generation", "clock_spans", "pinned_clocks", "pending_finals",
        "sent_samples", "capture_samples", "wire_samples", "sender_done",
        "receiver_done", "send_locked",
    }
    # Older records omitted the capture metrics as a group. Some records
    # also omitted the task generation. Keep rejecting partial metric groups.
    if _string_mapping(value) and set(value) in (
        expected - {"task_generation"}, legacy, legacy - {"task_generation"},
    ):
        data = value
    else:
        data = _object(value, expected)
    return RuntimeDiagnosticMetrics(
        stream_id=read_string(data["stream_id"]),
        model_loaded=read_optional_flag(data["model_loaded"]),
        cuda_warmed=read_optional_flag(data["cuda_warmed"]),
        engine_healthy=read_optional_flag(data["engine_healthy"]),
        engine_failed=read_optional_flag(data["engine_failed"]),
        active_streams=read_optional_integer(data["active_streams"]),
        service_error_count=read_optional_integer(data["service_error_count"]),
        pcm_samples=read_optional_integer(data["pcm_samples"]),
        stream_sequence=read_optional_integer(data["stream_sequence"]),
        owners_attempted=read_optional_integer(data["owners_attempted"]),
        owners_confirmed=read_optional_integer(data["owners_confirmed"]),
        owners_remaining=read_optional_integer(data["owners_remaining"]),
        owners_retired=read_optional_integer(data["owners_retired"]),
        recovery_probes=read_optional_integer(data["recovery_probes"]),
        audio_duration_ms=read_optional_number(data["audio_duration_ms"]),
        timeout_ms=read_optional_number(data["timeout_ms"]),
        gpu_used_mib=read_optional_number(data["gpu_used_mib"]),
        gpu_free_mib=read_optional_number(data["gpu_free_mib"]),
        gpu_total_mib=read_optional_number(data["gpu_total_mib"]),
        gpu_utilization_pct=read_optional_number(data["gpu_utilization_pct"]),
        task_generation=read_optional_integer(data.get("task_generation")),
        capture_generation=read_optional_integer(data.get("capture_generation")),
        clock_spans=read_optional_integer(data.get("clock_spans")),
        pinned_clocks=read_optional_integer(data.get("pinned_clocks")),
        pending_finals=read_optional_integer(data.get("pending_finals")),
        sent_samples=read_optional_integer(data.get("sent_samples")),
        capture_samples=read_optional_integer(data.get("capture_samples")),
        wire_samples=read_optional_integer(data.get("wire_samples")),
        sender_done=read_optional_flag(data.get("sender_done")),
        receiver_done=read_optional_flag(data.get("receiver_done")),
        send_locked=read_optional_flag(data.get("send_locked")),
    )


def _scope(value: object) -> DiagnosticScope | None:
    if value is None:
        return None
    data = _object(value, {f.name for f in fields(DiagnosticScope)})
    return DiagnosticScope(
        project_id=read_string(data["project_id"]),
        pack_epoch=read_string(data["pack_epoch"]),
        session_id=read_string(data["session_id"]),
        question_id=read_string(data["question_id"]),
        revision=read_integer(data["revision"]),
    )


def _asr(value: object) -> AsrDiagnosticIdentity | None:
    if value is None:
        return None
    legacy_fields = {"stream_id", "utterance_id", "segment_revision", "capture_generation"}
    if _string_mapping(value) and set(value) == legacy_fields:
        # Old schema required an actual integer generation. Null is accepted
        # only by the complete new shape with a validated capture/source owner.
        return AsrDiagnosticIdentity(
            stream_id=read_string(value["stream_id"]),
            utterance_id=read_string(value["utterance_id"]),
            segment_revision=read_integer(value["segment_revision"]),
            capture_generation=read_integer(value["capture_generation"]),
        )
    capture_fields = legacy_fields | {'capture_id', 'project_id', 'pack_epoch', 'session_id'}
    if _string_mapping(value) and set(value) == capture_fields:
        # Existing v1 records carry capture identity but no acoustic endpoint
        # projection. Accept exactly that shape; partial/unknown keys reject.
        data = value
    else:
        data = _object(value, {f.name for f in fields(AsrDiagnosticIdentity)})
    return AsrDiagnosticIdentity(
        stream_id=read_string(data["stream_id"]),
        utterance_id=read_string(data["utterance_id"]),
        segment_revision=read_integer(data["segment_revision"]),
        capture_generation=read_optional_integer(data["capture_generation"]),
        capture_id=read_string(data["capture_id"]),
        project_id=read_string(data["project_id"]),
        pack_epoch=read_string(data["pack_epoch"]),
        session_id=read_string(data["session_id"]),
        start_sample=read_optional_integer(data.get('start_sample')),
        end_sample=read_optional_integer(data.get('end_sample')),
        start_monotonic_ms=read_optional_signed_integer(data.get('start_monotonic_ms')),
        end_monotonic_ms=read_optional_signed_integer(data.get('end_monotonic_ms')),
        observed_monotonic_ms=read_optional_integer(data.get('observed_monotonic_ms')),
    )


def _cloud_usage(value):
    if value is None:
        return None
    data = _object(value, {f.name for f in fields(CloudUsageMetrics)})
    if type(data["phases"]) is not list or type(data["observed_fields"]) is not list:
        raise ValueError("diagnostic_cloud_usage_sequence")
    if type(data["coverage_lost"]) is not bool or type(data["provenance_conflict"]) is not bool:
        raise ValueError("diagnostic_cloud_usage_coverage")
    return CloudUsageMetrics(
        lane=read_string(data["lane"]), model=read_string(data["model"]),
        generation=read_integer(data["generation"]),
        phases=tuple(read_string(v) for v in data["phases"]),
        input_tokens=read_optional_integer(data["input_tokens"]),
        output_tokens=read_optional_integer(data["output_tokens"]),
        duration_seconds=read_optional_number(data["duration_seconds"]),
        observed_fields=tuple(read_string(v) for v in data["observed_fields"]),
        coverage_lost=data["coverage_lost"], provenance_conflict=data["provenance_conflict"],
    )


def _event(value: object) -> DiagnosticEvent:
    expected = {f.name for f in fields(DiagnosticEvent)}
    if _string_mapping(value) and set(value) == expected - {"cloud_usage"}:
        value = {**value, "cloud_usage": None}  # Exact legacy envelope only.
    data = _object(value, expected)
    return DiagnosticEvent(
        name=read_string(data["name"]),
        stage=DiagnosticStage(read_string(data["stage"])),
        state=DiagnosticState(read_string(data["state"])),
        level=DiagnosticLevel(read_string(data["level"])),
        scope=_scope(data["scope"]),
        asr=_asr(data["asr"]),
        runtime=_runtime(data["runtime"]),
        cloud_usage=_cloud_usage(data["cloud_usage"]),
        answer_id=read_string(data["answer_id"]),
        attempt_id=read_string(data["attempt_id"]),
        request_id=read_string(data["request_id"]),
        operation_id=read_string(data["operation_id"]),
        parent_operation_id=read_string(data["parent_operation_id"]),
        cause_event_id=read_string(data["cause_event_id"]),
        error_code=read_string(data["error_code"]),
        cause_error_code=read_string(data["cause_error_code"]),
        error_type=read_string(data["error_type"]),
        elapsed_ms=read_optional_number(data["elapsed_ms"]),
        queue_depth=read_optional_integer(data["queue_depth"]),
        byte_count=read_optional_integer(data["byte_count"]),
        character_count=read_optional_integer(data["character_count"]),
        content_sha256=read_string(data["content_sha256"]),
        receipt_sha256=read_string(data["receipt_sha256"]),
        event_id=read_string(data["event_id"]),
    )


def parse_record(value: object) -> ValidatedDiagnosticRecord:
    data = _object(value, {f.name for f in fields(ValidatedDiagnosticRecord)})
    if read_integer(data["schema_version"]) != 1:
        raise ValueError("diagnostic_schema_invalid")
    event = _event(data["event"])
    event_id, instance_id = read_string(data["event_id"]), read_string(data["instance_id"])
    if event_id != event.event_id:
        raise ValueError("diagnostic_event_identity_conflict")
    if len(instance_id) != 32 or any(char not in "0123456789abcdef" for char in instance_id):
        raise ValueError("diagnostic_record_identity_invalid")
    run_id = read_string(data["run_id"])
    if not _RUN_ID.fullmatch(run_id) or _SECRET.search(run_id):
        raise ValueError("diagnostic_run_id_invalid")
    release_version, generation = read_string(data["release_version"]), read_string(data["generation"])
    _identifier(release_version)
    _identifier(generation)
    source_sha256 = read_string(data["source_sha256"])
    if source_sha256 and not _HASH.fullmatch(source_sha256):
        raise ValueError("diagnostic_source_hash_invalid")
    timestamp = read_string(data["utc"])
    if len(timestamp) > 40 or datetime.fromisoformat(timestamp).utcoffset() != UTC.utcoffset(None):
        raise ValueError("diagnostic_time_invalid")
    keys = {f.name for f in fields(DiagnosticStats)} - {"queued", "writer_alive", "last_error_code"}
    raw_counters = _object(data["sink_counters"], keys)
    counters = {key: read_integer(count) for key, count in raw_counters.items()}
    return ValidatedDiagnosticRecord(
        schema_version=1, event_id=event_id, utc=timestamp,
        monotonic_ns=read_integer(data["monotonic_ns"]),
        process_sequence=read_integer(data["process_sequence"]),
        process_id=read_integer(data["process_id"]), instance_id=instance_id,
        run_id=run_id, release_version=release_version, generation=generation,
        source_sha256=source_sha256, event=event, sink_counters=counters,
    )
