"""Validated, typed disk records used by the maintenance artifact manager.

JSON and ctypes are untyped boundaries, not reasons to make the lifecycle
records untyped. Parsers below construct every trusted field explicitly.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Literal, NotRequired, TypedDict


class SchemaError(ValueError):
    pass


MAX_EVIDENCE_DIGEST_BYTES = 16 * 1024 * 1024


def bounded_evidence_digest(value: Mapping[str, object]) -> str:
    """Hash finite maintenance evidence with the existing canonical encoding.

    Source and case inventories can exceed the promotion receipt limit. Their
    independent bound belongs to maintenance; release receipts retain their
    smaller bound. Encoding incrementally avoids a second whole JSON buffer.
    """
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256()
    size = 1  # The canonical trailing newline is part of the digest.
    try:
        for chunk in encoder.iterencode(value):
            raw = chunk.encode("utf-8")
            size += len(raw)
            if size > MAX_EVIDENCE_DIGEST_BYTES:
                raise SchemaError("maintenance_evidence_too_large")
            digest.update(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, SchemaError):
            raise
        raise SchemaError("maintenance_evidence_invalid") from exc
    digest.update(b"\n")
    return digest.hexdigest()


ProcessState = Literal["alive", "dead", "unknown"]
Outcome = Literal["succeeded", "failed", "interrupted"]
RunState = Literal["running", "succeeded", "failed", "interrupted", "deleting", "deleted"]


class ProcessIdentity(TypedDict):
    pid: int
    created: str | None
    state: ProcessState


class InventoryEntry(TypedDict):
    relative: str
    kind: Literal["directory", "file"]
    identity: list[int]
    bytes: int
    sha256: NotRequired[str]


class CleanupError(TypedDict):
    code: str
    relative: NotRequired[str]
    reasons: NotRequired[list[str]]


class CleanupItem(TypedDict, total=False):
    run_id: str
    complete: bool
    already_deleted: bool
    deleted_files: int
    deleted_bytes: int
    deleted_entries: int
    already_missing: int
    deletion_attempted: bool
    errors: list[CleanupError]


class CleanupRecord(CleanupItem):
    plan_id: str


class Reproduction(TypedDict, total=False):
    entrypoint: str
    selectors: list[str]
    seed: int


class SuccessfulScene(TypedDict):
    """Opted-in full-suite payload; completion is separate from run outcome."""

    suite_id: str
    batch_count: int | None
    collection_sha256: str | None
    complete: bool
    receipt_sha256: str | None


class SuccessSceneMembership(TypedDict):
    """Immutable admission identity, stored in the existing manager record."""

    scene_id: str
    member_key: str
    admission_sha256: str


CANDIDATE_SENSITIVE_RELATIVES = (
    "tmp/candidate-runtime/config/deepseek_api_key.dpapi",
    "tmp/candidate-runtime/config/mobile_viewer_token.txt",
    "tmp/candidate-runtime/config/mobile_controller_token.txt",
)
CLOUD_CANDIDATE_SENSITIVE_RELATIVES = CANDIDATE_SENSITIVE_RELATIVES + (
    "tmp/candidate-runtime/config/cloud_asr_api_key.dpapi",
)


class CandidateSensitiveAdmission(TypedDict):
    manager_id: str
    run_id: str
    root_identity: list[int]
    owner_pid: int
    owner_created: str
    operation_id: str
    relatives: list[str]
    mode: NotRequired[Literal["cloud_v1"]]


class CandidateSensitiveRetirement(TypedDict):
    admission_sha256: str
    operation_id: str
    quarantine_reference: dict[str, str]


class RunRecord(TypedDict):
    id: str
    manager_id: str
    registered_new: bool
    kind: str
    state: RunState
    root_identity: list[int]
    created_ns: int
    finished_ns: int | None
    heartbeat_ns: int
    inventory_generation: NotRequired[int]
    owner: ProcessIdentity
    children: list[ProcessIdentity]
    owner_released: bool
    cleanup_confirmed: bool
    reserved_bytes: int
    measured_bytes: int
    file_count: int
    dependencies: list[str]
    pinned: bool
    unresolved_issues: list[str]
    scan_error: str | None
    source_commit: str
    input_sha256: str
    last_cleanup: CleanupRecord | None
    over_reservation: bool
    cancel_requested: bool
    reproduction: Reproduction
    report_sha256: str | None
    outcome: NotRequired[Outcome]
    previous_outcome: NotRequired[Outcome]
    deleting_plan: NotRequired[str]
    success_scene: NotRequired[SuccessfulScene]
    success_scene_member: NotRequired[SuccessSceneMembership]
    candidate_sensitive_admission: NotRequired[CandidateSensitiveAdmission]
    release_operation_id: NotRequired[str]
    candidate_sensitive_retirement: NotRequired[CandidateSensitiveRetirement]


class RunView(RunRecord):
    path: str
    protection_reasons: NotRequired[list[str]]


class ManagerState(TypedDict):
    schema: int
    manager_id: str
    root_identity: list[int]
    runs_identity: list[int]
    quota_bytes: int
    failed_retention: int
    runs: dict[str, RunRecord]
    last_successful_scene_id: NotRequired[str | None]


class PlanItem(TypedDict):
    run_id: str
    root_identity: list[int]
    bytes: int
    inventory_sha256: str
    entries: NotRequired[list[InventoryEntry]]


class CleanupPlan(TypedDict):
    schema: int
    plan_id: str
    manager_id: str
    created_ns: int
    items: list[PlanItem]
    sha256: str
    completed: NotRequired[bool]
    original_plan_sha256: NotRequired[str]
    cleanup_receipt_sha256: NotRequired[str]


class CleanupReceipt(TypedDict):
    plan_id: str
    plan_sha256: str
    at_ns: int
    items: list[CleanupItem]


class QuotaTransitionReceipt(TypedDict):
    schema: int
    status: Literal["changed", "already_applied"]
    manager_id: str
    root_identity: list[int]
    runs_identity: list[int]
    expected_quota_bytes: int
    previous_quota_bytes: int
    quota_bytes: int
    before_sha256: str
    after_sha256: str


class ManagerStatus(TypedDict):
    quota_bytes: int
    committed_bytes: int
    over_quota: bool
    unregistered: list[str]
    runs: list[RunView]


def mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise SchemaError("expected object")
    result: dict[str, object] = {}
    for key, child in value.items():
        if not isinstance(key, str):
            raise SchemaError("expected string key")
        result[key] = child
    return result


def sequence(value: object) -> list[object]:
    if not isinstance(value, list):
        raise SchemaError("expected list")
    return list(value)


def string(value: object) -> str:
    if not isinstance(value, str):
        raise SchemaError("expected string")
    return value


def integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError("expected integer")
    return value


def boolean(value: object) -> bool:
    if not isinstance(value, bool):
        raise SchemaError("expected boolean")
    return value


def optional_string(value: object) -> str | None:
    return None if value is None else string(value)


def identity(value: object) -> list[int]:
    result = [integer(item) for item in sequence(value)]
    if len(result) != 2 or any(item < 0 for item in result):
        raise SchemaError("expected volume and file identity")
    return result


def strings(value: object) -> list[str]:
    return [string(item) for item in sequence(value)]


def parse_outcome(value: object) -> Outcome:
    if value == "succeeded":
        return "succeeded"
    if value == "failed":
        return "failed"
    if value == "interrupted":
        return "interrupted"
    raise SchemaError("invalid outcome")


def parse_state_name(value: object) -> RunState:
    if value == "running":
        return "running"
    if value == "deleting":
        return "deleting"
    if value == "deleted":
        return "deleted"
    return parse_outcome(value)


def parse_process(value: object) -> ProcessIdentity:
    data = mapping(value)
    pid = integer(data["pid"])
    state = data["state"]
    if pid < 1 or state not in ("alive", "dead", "unknown"):
        raise SchemaError("invalid process identity")
    actual: ProcessState = "alive" if state == "alive" else "dead" if state == "dead" else "unknown"
    created = optional_string(data["created"])
    if actual == "alive" and (created is None or not created.isdecimal()):
        raise SchemaError("live process missing creation identity")
    return {"pid": pid, "created": created, "state": actual}


def parse_reproduction(value: object) -> Reproduction:
    data = mapping(value)
    if set(data) - {"entrypoint", "selectors", "seed"}:
        raise SchemaError("unknown reproduction field")
    result: Reproduction = {}
    if "entrypoint" in data:
        result["entrypoint"] = string(data["entrypoint"])
    if "selectors" in data:
        result["selectors"] = strings(data["selectors"])
    if "seed" in data:
        result["seed"] = integer(data["seed"])
    return result


def parse_cleanup_error(value: object) -> CleanupError:
    data = mapping(value)
    result: CleanupError = {"code": string(data["code"])}
    if "relative" in data:
        result["relative"] = string(data["relative"])
    if "reasons" in data:
        result["reasons"] = strings(data["reasons"])
    return result


def parse_cleanup(value: object) -> CleanupRecord:
    data = mapping(value)
    result: CleanupRecord = {"plan_id": string(data["plan_id"])}
    if "run_id" in data:
        result["run_id"] = string(data["run_id"])
    if "complete" in data:
        result["complete"] = boolean(data["complete"])
    if "already_deleted" in data:
        result["already_deleted"] = boolean(data["already_deleted"])
    if "deleted_files" in data:
        result["deleted_files"] = integer(data["deleted_files"])
    if "deleted_bytes" in data:
        result["deleted_bytes"] = integer(data["deleted_bytes"])
    if "deleted_entries" in data:
        result["deleted_entries"] = integer(data["deleted_entries"])
    if "already_missing" in data:
        result["already_missing"] = integer(data["already_missing"])
    if "deletion_attempted" in data:
        result["deletion_attempted"] = boolean(data["deletion_attempted"])
    if "errors" in data:
        result["errors"] = [parse_cleanup_error(item) for item in sequence(data["errors"])]
    return result


def parse_success_scene(value: object) -> SuccessfulScene:
    data = mapping(value)
    if set(data) != {"suite_id", "batch_count", "collection_sha256", "complete", "receipt_sha256"}:
        raise SchemaError("invalid successful scene fields")
    count = data["batch_count"]
    result: SuccessfulScene = {
        "suite_id": string(data["suite_id"]),
        "batch_count": None if count is None else integer(count),
        "collection_sha256": optional_string(data["collection_sha256"]),
        "complete": boolean(data["complete"]),
        "receipt_sha256": optional_string(data["receipt_sha256"]),
    }
    if count is not None and result["batch_count"] is not None and result["batch_count"] <= 0:
        raise SchemaError("invalid successful scene batch count")
    return result


def parse_success_scene_member(value: object) -> SuccessSceneMembership:
    data = mapping(value)
    if set(data) != {"scene_id", "member_key", "admission_sha256"}:
        raise SchemaError("invalid scene membership fields")
    return {"scene_id": string(data["scene_id"]), "member_key": string(data["member_key"]),
            "admission_sha256": string(data["admission_sha256"])}


def parse_candidate_sensitive(value: object, run: RunRecord, *, allow_unpinned: bool = False) -> CandidateSensitiveAdmission:
    """Only fixed candidate slots; metadata remains bound after owner exit."""
    data = mapping(value)
    expected = {"manager_id", "run_id", "root_identity", "owner_pid", "owner_created", "operation_id", "relatives"}
    cloud = data.get('mode') == 'cloud_v1'
    if set(data) != (expected | {'mode'} if cloud else expected):
        raise SchemaError("invalid candidate sensitive admission fields")
    result: CandidateSensitiveAdmission = {
        "manager_id": string(data["manager_id"]), "run_id": string(data["run_id"]),
        "root_identity": identity(data["root_identity"]), "owner_pid": integer(data["owner_pid"]),
        "owner_created": string(data["owner_created"]), "operation_id": string(data["operation_id"]),
        "relatives": strings(data["relatives"]),
    }
    if cloud:
        result['mode'] = 'cloud_v1'
    relatives = CLOUD_CANDIDATE_SENSITIVE_RELATIVES if cloud else CANDIDATE_SENSITIVE_RELATIVES
    if (run["kind"] != "release-actions" or not run["registered_new"]
            or result["manager_id"] != run["manager_id"] or result["run_id"] != run["id"]
            or result["root_identity"] != run["root_identity"]
            or result["owner_pid"] != run["owner"]["pid"] or result["owner_created"] != run["owner"]["created"]
            or result["operation_id"] != run.get("release_operation_id") or (not run["pinned"] and not allow_unpinned)
            or not result["owner_created"].isdecimal()
            or re.fullmatch(r"[0-9a-f]{32}", result["operation_id"]) is None
            or tuple(result["relatives"]) != relatives):
        raise SchemaError("candidate sensitive admission identity mismatch")
    return result


def parse_candidate_retirement(value: object, run: RunRecord) -> CandidateSensitiveRetirement:
    data = mapping(value)
    if set(data) != {"admission_sha256", "operation_id", "quarantine_reference"}:
        raise SchemaError("invalid candidate retirement fields")
    ref = mapping(data["quarantine_reference"])
    if set(ref) != {"path", "sha256"}:
        raise SchemaError("invalid candidate retirement reference")
    result: CandidateSensitiveRetirement = {
        "admission_sha256": string(data["admission_sha256"]), "operation_id": string(data["operation_id"]),
        "quarantine_reference": {"path": string(ref["path"]), "sha256": string(ref["sha256"])},
    }
    admission = run.get("candidate_sensitive_admission")
    digest = hashlib.sha256((json.dumps(admission, ensure_ascii=True, sort_keys=True,
        separators=(",", ":")) + "\n").encode()).hexdigest()
    if (admission is None or result["operation_id"] != run.get("release_operation_id")
            or result["admission_sha256"] != digest
            or re.fullmatch(r"[0-9a-f]{64}", result["quarantine_reference"]["sha256"]) is None
            or run["state"] not in {"succeeded", "failed", "deleting", "deleted"}
            or not run["cleanup_confirmed"] or not run["owner_released"]):
        raise SchemaError("candidate retirement identity or closure mismatch")
    return result


def parse_run(value: object) -> RunRecord:
    d = mapping(value)
    finished = d["finished_ns"]
    cleanup = d["last_cleanup"]
    result: RunRecord = {
        "id": string(d["id"]), "manager_id": string(d["manager_id"]),
        "registered_new": boolean(d["registered_new"]), "kind": string(d["kind"]),
        "state": parse_state_name(d["state"]), "root_identity": identity(d["root_identity"]),
        "created_ns": integer(d["created_ns"]), "finished_ns": None if finished is None else integer(finished),
        "heartbeat_ns": integer(d["heartbeat_ns"]), "owner": parse_process(d["owner"]),
        "inventory_generation": integer(d.get("inventory_generation", 0)),
        "children": [parse_process(item) for item in sequence(d["children"])],
        "owner_released": boolean(d["owner_released"]), "cleanup_confirmed": boolean(d["cleanup_confirmed"]),
        "reserved_bytes": integer(d["reserved_bytes"]), "measured_bytes": integer(d["measured_bytes"]),
        "file_count": integer(d["file_count"]), "dependencies": strings(d["dependencies"]),
        "pinned": boolean(d["pinned"]), "unresolved_issues": strings(d["unresolved_issues"]),
        "scan_error": optional_string(d["scan_error"]), "source_commit": string(d["source_commit"]),
        "input_sha256": string(d["input_sha256"]), "last_cleanup": None if cleanup is None else parse_cleanup(cleanup),
        "over_reservation": boolean(d["over_reservation"]), "cancel_requested": boolean(d["cancel_requested"]),
        "reproduction": parse_reproduction(d["reproduction"]), "report_sha256": optional_string(d["report_sha256"]),
    }
    if "outcome" in d:
        result["outcome"] = parse_outcome(d["outcome"])
    if "previous_outcome" in d:
        result["previous_outcome"] = parse_outcome(d["previous_outcome"])
    if "deleting_plan" in d:
        result["deleting_plan"] = string(d["deleting_plan"])
    if "success_scene" in d:
        result["success_scene"] = parse_success_scene(d["success_scene"])
    if "success_scene_member" in d:
        result["success_scene_member"] = parse_success_scene_member(d["success_scene_member"])
    if "release_operation_id" in d:
        operation = string(d["release_operation_id"])
        if result["kind"] != "release-actions" or re.fullmatch(r"[0-9a-f]{32}", operation) is None:
            raise SchemaError("invalid release operation binding")
        result["release_operation_id"] = operation
    if "candidate_sensitive_admission" in d:
        result["candidate_sensitive_admission"] = parse_candidate_sensitive(d["candidate_sensitive_admission"], result,
            allow_unpinned="candidate_sensitive_retirement" in d)
    if "candidate_sensitive_retirement" in d:
        result["candidate_sensitive_retirement"] = parse_candidate_retirement(d["candidate_sensitive_retirement"], result)
    if min(result["reserved_bytes"], result["measured_bytes"], result["file_count"]) < 0:
        raise SchemaError("negative capacity")
    if result["inventory_generation"] < 0:
        raise SchemaError("negative inventory generation")
    if result["state"] in {"succeeded", "failed", "interrupted", "deleting", "deleted"} and result["finished_ns"] is None:
        raise SchemaError("terminal run missing finish time")
    if result["state"] != "running" and "outcome" not in result:
        raise SchemaError("terminal run missing outcome")
    return result


def parse_manager(value: object) -> ManagerState:
    d = mapping(value)
    result: ManagerState = {
        "schema": integer(d["schema"]), "manager_id": string(d["manager_id"]),
        "root_identity": identity(d["root_identity"]), "runs_identity": identity(d["runs_identity"]),
        "quota_bytes": integer(d["quota_bytes"]), "failed_retention": integer(d["failed_retention"]),
        "runs": {key: parse_run(run) for key, run in mapping(d["runs"]).items()},
    }
    if "last_successful_scene_id" in d:
        result["last_successful_scene_id"] = optional_string(d["last_successful_scene_id"])
    return result


def parse_entry(value: object) -> InventoryEntry:
    d = mapping(value)
    kind = d["kind"]
    if kind not in ("file", "directory"):
        raise SchemaError("invalid inventory kind")
    result: InventoryEntry = {"relative": string(d["relative"]), "kind": "file" if kind == "file" else "directory",
                              "identity": identity(d["identity"]), "bytes": integer(d["bytes"])}
    if "sha256" in d:
        result["sha256"] = string(d["sha256"])
    if result["bytes"] < 0 or (kind == "file" and "sha256" not in result):
        raise SchemaError("invalid inventory bytes or digest")
    return result


def parse_plan(value: object) -> CleanupPlan:
    d = mapping(value)
    items: list[PlanItem] = []
    for raw in sequence(d["items"]):
        item = mapping(raw)
        parsed: PlanItem = {"run_id": string(item["run_id"]), "root_identity": identity(item["root_identity"]),
                            "bytes": integer(item["bytes"]), "inventory_sha256": string(item["inventory_sha256"])}
        if "entries" in item:
            parsed["entries"] = [parse_entry(entry) for entry in sequence(item["entries"])]
        elif d.get("completed") is not True:
            raise SchemaError("live plan missing inventory")
        items.append(parsed)
    result: CleanupPlan = {"schema": integer(d["schema"]), "plan_id": string(d["plan_id"]),
                           "manager_id": string(d["manager_id"]), "created_ns": integer(d["created_ns"]),
                           "items": items, "sha256": string(d["sha256"])}
    if "completed" in d:
        result["completed"] = boolean(d["completed"])
    if "original_plan_sha256" in d:
        result["original_plan_sha256"] = string(d["original_plan_sha256"])
    if "cleanup_receipt_sha256" in d:
        result["cleanup_receipt_sha256"] = string(d["cleanup_receipt_sha256"])
    return result
