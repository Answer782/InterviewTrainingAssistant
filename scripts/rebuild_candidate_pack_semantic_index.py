"""Rebuild a reviewed candidate-pack semantic index after query-row changes.

This tool re-embeds the current non-local answer-library patterns and updates
the index and strict manifest under one recoverable candidate-pack
transaction. It derives every row from the current reviewed inputs.
New packs require the explicit ``--initialize-new`` switch and an absent index;
that path still encodes the current authored rows with the provided ONNX model.

It never accepts a formal/installed pack path and never changes a release
pointer.  The caller must provide the local ONNX model explicitly.
If a writer is interrupted during staging or between replacements, retry on
the same candidate to recover before encoding. The new pair is
retained once its exact receipt has been published. Retry with the original
receipt path to finish pending cleanup and recover the existing result.
An overlapping writer receives a busy error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any
from uuid import uuid4

import numpy as np
import yaml

from interview_assistant.knowledge.answer_library import (
    AnswerLibrary,
    answer_library_documents_equal,
    answer_question_patterns,
    normalize_question,
    strict_answer_card_ids,
)
from interview_assistant.knowledge.context_pack import ContextPackError, load_context_pack
from interview_assistant.knowledge.material_import_cache import MATERIAL_BUCKETS
from interview_assistant.knowledge.material_versions import check_import_index
from interview_assistant.knowledge.project_registry import calculate_pack_epoch
from interview_assistant.knowledge.semantic_index import _find_tokenizer_path, build_semantic_index
from interview_assistant.paths import (
    PORTABLE_MARKER_NAME,
    RUNTIME_ROOT_ENV,
    WINDOWS_DATA_ROOT,
    is_windows_device_name,
)

FORMAL_PROJECT_ROOT = WINDOWS_DATA_ROOT / "projects"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return _json_object(path.read_bytes(), path.name)


def _json_object(payload: bytes, name: str) -> dict[str, Any]:
    value = json.loads(payload.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"json_not_object:{name}")
    return value


def _read_yaml(payload: bytes) -> dict[str, Any]:
    value = yaml.load(payload.decode("utf-8-sig"),
                      Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(value, dict):
        raise ValueError("answer_library_yaml_not_object")
    return value


def _validate_windows_path(path: Path) -> None:
    # Win32 can reinterpret these spellings before reporting an entry's identity.
    components = path.parts[1:] if path.anchor else path.parts
    if (path.drive.startswith(("\\\\?\\", "\\\\.\\"))
            or (path.drive and not path.is_absolute())
            or any(part.endswith((".", " "))
                   or any(ord(char) < 32 or char in '\\:*?"<>|' for char in part)
                   or is_windows_device_name(part) or PureWindowsPath(part).is_reserved()
                   for part in components)):
        raise ValueError("candidate_path_alias_forbidden")


def _plain_path(path: Path) -> None:
    _validate_windows_path(path)
    absolute = path.absolute()
    for part in reversed((absolute, *absolute.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("candidate_path_alias_forbidden")


def _reject_installed_path(path: Path) -> None:
    configured = os.environ.get(RUNTIME_ROOT_ENV, "").strip()
    runtime_roots = [FORMAL_PROJECT_ROOT.resolve(), WINDOWS_DATA_ROOT.resolve()]
    if configured and (configured_root := Path(configured).expanduser()).is_absolute():
        runtime_roots.append(configured_root.resolve())
    if any(path.is_relative_to(root) for root in runtime_roots):
        raise ValueError("formal_pack_path_forbidden")
    # Versioned stores and portable installation trees can live outside the
    # default data root, including beneath folders named `*-candidate`.
    if any(part.casefold() == "project_releases" for part in path.parts):
        raise ValueError("formal_pack_path_forbidden")
    for parent in path.parents:
        if ((parent / PORTABLE_MARKER_NAME).is_file()
                or (parent / "_internal" / PORTABLE_MARKER_NAME).is_file()):
            raise ValueError("formal_pack_path_forbidden")


def candidate_pack_root(path: Path) -> tuple[Path, Path]:
    _plain_path(path)
    pack = path.resolve(strict=True)
    _reject_installed_path(pack)
    projects = pack.parent
    release_root = projects.parent
    if not pack.is_dir() or projects.name != "projects" or not release_root.name.endswith("-candidate"):
        raise ValueError("candidate_pack_path_required")
    return pack, release_root


@contextmanager
def _candidate_lock(path: Path):
    _plain_path(path)
    # Keeping a stable sidecar outside the pack lets different CLI processes
    # contend for the same OS lock without changing the pack fingerprint.
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("candidate_rebuild_busy") from exc
        yield


class _PackPaths:
    def __init__(self, pack: Path, project_id: str) -> None:
        self._pack = pack
        self._project_id = project_id

    def project_root(self, project_id: str) -> Path:
        if project_id != self._project_id:
            raise ValueError("unexpected_project_context_request")
        return self._pack


def semantic_rows(answer_library: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Build the canonical ordered query rows used by runtime lookup."""

    answers = answer_library.get("answers")
    if not isinstance(answers, list):
        raise ValueError("answer_library_answers_invalid")
    rows: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in answers:
        if not isinstance(item, dict):
            raise ValueError("answer_library_entry_invalid")
        if str(item.get("response_policy", "")).strip().upper() == "LOCAL_FINAL":
            continue
        entry_id = str(item.get("id", "")).strip()
        semantic_queries = item.get("semantic_queries")
        patterns = answer_question_patterns(item)
        if isinstance(semantic_queries, list):
            patterns += tuple(value.strip() for value in semantic_queries if isinstance(value, str))
        for pattern in patterns:
            marker = (entry_id, normalize_question(pattern))
            if entry_id and marker[1] and marker not in seen:
                seen.add(marker)
                rows.append((entry_id, pattern))
    if not rows:
        raise ValueError("semantic_query_rows_empty")
    return tuple(rows)


def _read_index(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    required = {"vectors", "entry_ids", "patterns", "metadata"}
    if set(arrays) != required:
        raise ValueError("semantic_index_layout_invalid")
    vectors = arrays["vectors"]
    if vectors.ndim != 2 or not np.all(np.isfinite(vectors)):
        raise ValueError("semantic_index_vectors_invalid")
    if len(arrays["entry_ids"]) != len(vectors) or len(arrays["patterns"]) != len(vectors):
        raise ValueError("semantic_index_row_count_invalid")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-8):
        raise ValueError("semantic_index_zero_vector")
    return arrays


def _rows_from_index(arrays: dict[str, np.ndarray]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (str(entry_id), str(pattern).strip())
        for entry_id, pattern in zip(
            arrays["entry_ids"].tolist(), arrays["patterns"].tolist(), strict=True
        )
    )


def _entry_ids_sha256(rows: tuple[tuple[str, str], ...]) -> str:
    return hashlib.sha256("\n".join(entry_id for entry_id, _ in rows).encode("utf-8")).hexdigest()


def _rows_sha256(rows: tuple[tuple[str, str], ...]) -> str:
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_LEGACY_JOURNAL = "pending.json"
_JOURNAL_SUFFIX = ".semantic-rebuild-pending.json"
_WORK_OWNER = "owner.json"
_WORK_FILES = ("new-index.npz", ".new-index.npz.tmp.npz", "new-manifest.json",
               "old-index.npz", "old-manifest.json", "pending.tmp")
_RECEIPT_TEMP_NAME = re.compile(r"\.semantic-[a-f0-9]{32}\.receipt\.tmp")
_RESERVED_RELEASE_FILE = re.compile(r"\..+\.semantic-rebuild-completed\.json\Z", re.IGNORECASE)
_RESERVED_PROJECT_SIDECAR = re.compile(r"\..+\.semantic-rebuild-(?:work|pending\.json)|\..+\.semantic-rebuild\.lock",
                                      re.IGNORECASE)


class _TransactionCleanupError(OSError):
    """Recovery proved the live generation but could not retire staging."""


def _hash_or_absent(path: Path) -> str:
    try:
        return sha256_file(path)
    except FileNotFoundError:
        return ""


def _sync_json(handle, value: dict[str, Any]) -> None:
    json.dump(value, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())


def _save_copy(source: Path, destination: Path, expected_hash: str) -> None:
    with source.open("rb") as reader, destination.open("xb") as backup:
        shutil.copyfileobj(reader, backup)
        backup.flush()
        os.fsync(backup.fileno())
    if sha256_file(destination) != expected_hash:
        raise ValueError("candidate_inputs_changed_before_publish")


def _clear_work(work: Path, *, has_owner_record: bool = False) -> None:
    if work.exists():
        for name in _WORK_FILES:
            (work / name).unlink(missing_ok=True)
        if has_owner_record:
            (work / _WORK_OWNER).unlink(missing_ok=True)
        work.rmdir()


def _work_identity(work: Path) -> list[int]:
    _plain_path(work)
    info = work.lstat()
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        raise ValueError("candidate_rebuild_work_identity_unconfirmed")
    return [info.st_dev, info.st_ino]


def _check_work_identity(work: Path, expected: list[int]) -> None:
    try:
        if _work_identity(work) != expected:
            raise ValueError("candidate_rebuild_work_identity_changed")
    except FileNotFoundError:
        pass  # Retirement may already have removed the recorded directory.


def _receipt_bytes(receipt: dict[str, Any]) -> bytes:
    return (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _retire_transaction(work: Path, journal: Path, staged: tuple[Path, bytes] | None,
                        *, completed: Path | None = None, work_identity: list[int] | None = None) -> None:
    try:
        if staged is not None:
            path, expected = staged
            _plain_path(path)
            _reject_installed_path(path)
            try:
                info = path.lstat()
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(info.st_mode) or info.st_size > len(expected):
                    raise ValueError("candidate_rebuild_receipt_temp_changed")
                # The journal reserves this unique name before creation. A
                # process interrupted during the exclusive write may have
                # left only a prefix of the exact journaled payload.
                with path.open("rb") as handle:
                    if not expected.startswith(handle.read(len(expected) + 1)):
                        raise ValueError("candidate_rebuild_receipt_temp_changed")
                path.unlink()
        # Keep the journal outside staging until even the directory is gone.
        if work_identity is not None:
            _check_work_identity(work, work_identity)
        _clear_work(work, has_owner_record=work_identity is not None)
        if completed is None:
            journal.unlink(missing_ok=True)
        else:
            _plain_path(completed)
            os.replace(journal, completed)
    except (OSError, ValueError) as exc:
        raise _TransactionCleanupError(f"candidate_transaction_cleanup_pending:work={work}") from exc


def _recover_transaction(
    work: Path, journal: Path, manifest: Path, index: Path, retry_receipt: Path | None = None,
    *, preserve_committed: bool = False, completed: Path | None = None,
) -> dict[str, object] | None:
    staged = None
    committed_receipt = None
    committed = False
    if journal.exists():
        value = _read_json(journal)
        identity = None
        if "work" in value:
            record = value["work"]
            project_prefix = re.escape(f".{manifest.parent.parent.name}.")
            if (not isinstance(record, dict) or set(record) != {"name", "identity"}
                    or not isinstance(record["name"], str)
                    or not re.fullmatch(project_prefix + r"[a-f0-9]{32}\.semantic-rebuild-work", record["name"])
                    or not isinstance(record["identity"], list) or len(record["identity"]) != 2
                    or any(type(part) is not int for part in record["identity"])
                    or record["identity"][1] <= 0):
                raise ValueError("candidate_rebuild_journal_invalid")
            work = work.with_name(record["name"])
            identity = record["identity"]
            _check_work_identity(work, identity)
            for name in (*_WORK_FILES, _WORK_OWNER):
                _plain_path(work / name)
            if set(value) == {"work"}:
                _retire_transaction(work, journal, None, work_identity=identity)
                return None
        previous = value.get("previous")
        published = value.get("published")
        receipt = value.get("receipt")
        if (not isinstance(previous, dict) or not isinstance(published, dict)
                or set(previous) != {"index", "manifest"} or set(published) != set(previous)
                or not isinstance(receipt, dict)
                or set(receipt) not in ({"path", "sha256"}, {"path", "sha256", "temp_name", "payload"})
                or not isinstance(receipt["path"], str) or not Path(receipt["path"]).is_absolute()
                or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                       for digest in (previous["manifest"], *published.values(), receipt["sha256"]))
                or not isinstance(previous["index"], str)
                or not re.fullmatch(r"(?:[0-9a-f]{64})?", previous["index"])):
            raise ValueError("candidate_rebuild_journal_invalid")
        paths = {"index": index, "manifest": manifest}
        current = {name: _hash_or_absent(path) for name, path in paths.items()}
        receipt_path = Path(receipt["path"])
        _plain_path(receipt_path)
        _reject_installed_path(receipt_path)
        if "temp_name" in receipt:
            temp_name, payload = receipt["temp_name"], receipt["payload"]
            if (not isinstance(temp_name, str) or not _RECEIPT_TEMP_NAME.fullmatch(temp_name)
                    or not isinstance(payload, dict)):
                raise ValueError("candidate_rebuild_journal_invalid")
            temp_path = receipt_path.with_name(temp_name)
            expected = _receipt_bytes(payload)
            if temp_path == receipt_path or hashlib.sha256(expected).hexdigest() != receipt["sha256"]:
                raise ValueError("candidate_rebuild_journal_invalid")
            staged = (temp_path, expected)
        if _hash_or_absent(receipt_path) == receipt["sha256"]:
            if current != published:
                raise ValueError("candidate_rebuild_recovery_conflict")
            if preserve_committed:
                # This invocation will raise its original interruption. The
                # next claimant needs the journal to prove the committed pair.
                return None
            committed = True
            if receipt_path == retry_receipt:
                raw = receipt_path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
                    raise ValueError("candidate_rebuild_recovery_conflict")
                committed_receipt = _json_object(raw, receipt_path.name)
        else:
            backups = {"index": work / "old-index.npz", "manifest": work / "old-manifest.json"}
            restore = {name for name in paths if current[name] != previous[name]}
            # A pair changed by another writer or a corrupt preimage needs
            # operator review. Leave both live files and recovery bytes alone.
            for name in restore:
                if current[name] != published[name]:
                    raise ValueError("candidate_rebuild_recovery_conflict")
                if previous[name] and _hash_or_absent(backups[name]) != previous[name]:
                    raise ValueError("candidate_rebuild_backup_mismatch")
            if "index" in restore and not previous["index"]:
                # First publication links the staging object without consuming
                # it. Matching bytes alone cannot authorize removal of a rival.
                staged_index = work / "new-index.npz"
                _plain_path(staged_index)
                try:
                    staged_info, live_info = staged_index.lstat(), index.lstat()
                except FileNotFoundError as exc:
                    raise ValueError("candidate_rebuild_recovery_conflict") from exc
                if (not staged_info.st_ino or not stat.S_ISREG(staged_info.st_mode)
                        or not stat.S_ISREG(live_info.st_mode) or not os.path.samestat(staged_info, live_info)):
                    raise ValueError("candidate_rebuild_recovery_conflict")
            for name, path in paths.items():
                if name in restore:
                    if previous[name]:
                        os.replace(backups[name], path)
                    else:
                        path.unlink()
    else:
        raise ValueError("candidate_rebuild_journal_missing")
    try:
        _retire_transaction(work, journal, staged, completed=completed if committed else None,
                            work_identity=identity)
    except _TransactionCleanupError:
        # A caller waiting on this exact receipt can recover its committed
        # result. A new rebuild must wait for the old staging to be retired.
        if committed_receipt is None:
            raise
    except KeyboardInterrupt:
        if committed_receipt is None or journal.exists():
            raise
        # The final rename took effect before the interrupt was delivered.
        # Return the already verified receipt while it is still in hand.
    return committed_receipt


def _reclaim_receipt(proof: Path, receipt_path: Path, pack: Path, release_root: Path,
                     model_path: Path, initialize_new: bool) -> dict[str, object] | None:
    if not proof.exists():
        return None
    with proof.open("rb") as handle:
        raw_proof = handle.read(128 * 1024 + 1)
    if len(raw_proof) > 128 * 1024:
        raise ValueError("candidate_rebuild_journal_invalid")
    value = _json_object(raw_proof, proof.name)
    original = value.get("receipt")
    if not isinstance(original, dict) or not isinstance(original.get("path"), str):
        raise ValueError("candidate_rebuild_journal_invalid")
    if Path(original["path"]) != receipt_path:
        return None
    published = value.get("published")
    if not isinstance(published, dict) or set(published) != {"index", "manifest"}:
        raise ValueError("candidate_rebuild_journal_invalid")
    index = pack / "knowledge/semantic_index.npz"
    manifest = pack / "knowledge/context_manifest.json"
    yaml_path = pack / "config/answer_library.yaml"
    json_path = pack / "config/answer_library.json"
    tokenizer = _find_tokenizer_path(model_path)
    for path in (index, manifest, yaml_path, json_path, receipt_path):
        _plain_path(path)
    with receipt_path.open("rb") as handle:
        payload = handle.read(64 * 1024 + 1)
    if (len(payload) > 64 * 1024
            or hashlib.sha256(payload).hexdigest() != original.get("sha256")):
        raise ValueError("candidate_rebuild_recovery_conflict")
    receipt = _json_object(payload, receipt_path.name)
    manifest_bytes = manifest.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != published["manifest"]:
        raise ValueError("candidate_rebuild_recovery_conflict")
    metadata = _json_object(manifest_bytes, manifest.name)
    context = load_context_pack(_PackPaths(pack, pack.name), pack.name)
    model = str(model_path.resolve())
    if (value.get("model_path", model) != model
            or receipt.get("project_id") != pack.name
            or receipt.get("candidate_release_root") != str(release_root)
            or receipt.get("index_initialized") is not initialize_new
            or receipt.get("index_operation") != ("initialize_new" if initialize_new else "rebuild")
            or receipt.get("model_sha256") != sha256_file(model_path)
            or receipt.get("tokenizer_sha256") != sha256_file(tokenizer)
            or receipt.get("answer_library_sha256") != sha256_file(yaml_path)
            or metadata.get("answer_library_json_sha256") != sha256_file(json_path)
            or context is None or context.sha256 != receipt.get("context_sha256")
            or _hash_or_absent(manifest) != published["manifest"]
            or _hash_or_absent(index) != published["index"]
            or receipt.get("new_index_sha256") != published["index"]):
        raise ValueError("candidate_rebuild_recovery_conflict")
    return receipt


def _reserved_receipt_path(path: Path) -> bool:
    parent = path.parent
    # A receipt is a file. These paths must be available as directories even
    # when the release or project has yet to be created.
    if ((path.name.casefold() == "projects" and parent.name.casefold().endswith("-candidate"))
            or (parent.name.casefold() == "projects" and parent.parent.name.casefold().endswith("-candidate"))):
        return True
    for part in (path, *path.parents):
        parent = part.parent
        if parent.name.casefold().endswith("-candidate") and _RESERVED_RELEASE_FILE.fullmatch(part.name):
            return True
        if (parent.name.casefold() == "projects" and parent.parent.name.casefold().endswith("-candidate")
                and _RESERVED_PROJECT_SIDECAR.fullmatch(part.name)):
            return True
        # Material ownership follows the candidate layout even for outputs
        # that another project has yet to create.
        if (part.name.casefold() in MATERIAL_BUCKETS and parent.parent.name.casefold() == "projects"
                and parent.parent.parent.name.casefold().endswith("-candidate")):
            return True
    return False


def rebuild_pack(
    *,
    pack_dir: Path,
    expected_project_id: str,
    model_path: Path,
    receipt_path: Path,
    initialize_new: bool = False,
) -> dict[str, object]:
    pack, release_root = candidate_pack_root(pack_dir)
    if pack.name != expected_project_id:
        raise ValueError("candidate_pack_project_id_mismatch")
    lock = pack.parent / f".{pack.name}.semantic-rebuild.lock"
    work = pack.parent / f".{pack.name}.semantic-rebuild-work"
    journal = work.with_suffix(_JOURNAL_SUFFIX)
    completed = release_root / f".{pack.name}.semantic-rebuild-completed.json"
    legacy_journal = work / _LEGACY_JOURNAL
    _plain_path(receipt_path)
    receipt_path = receipt_path.resolve()
    _validate_windows_path(receipt_path)
    _reject_installed_path(receipt_path)
    if _reserved_receipt_path(receipt_path):
        raise ValueError("receipt_path_conflicts_with_pack_input")
    with _candidate_lock(lock):
        _plain_path(work)
        _plain_path(journal)
        _plain_path(completed)
        for name in (*_WORK_FILES, _LEGACY_JOURNAL):
            _plain_path(work / name)
        if legacy_journal.exists():
            if journal.exists() or not legacy_journal.is_file():
                raise ValueError("candidate_rebuild_journal_conflict")
            # An interrupted pre-upgrade run must retain the same recovery
            # evidence when the old staging directory is eventually removed.
            os.replace(legacy_journal, journal)
        if journal.exists():
            manifest = pack / "knowledge/context_manifest.json"
            index = pack / "knowledge/semantic_index.npz"
            _plain_path(manifest)
            _plain_path(index)
            committed_receipt = _recover_transaction(
                work, journal, manifest, index, receipt_path, completed=completed,
            )
            if committed_receipt is not None:
                proof = journal if journal.exists() else completed
                reclaimed = _reclaim_receipt(proof, receipt_path, pack, release_root, model_path, initialize_new)
                if reclaimed is None:
                    raise ValueError("candidate_rebuild_recovery_conflict")
                return reclaimed
        previous = _reclaim_receipt(completed, receipt_path, pack, release_root, model_path, initialize_new)
        if previous is not None:
            return previous
        if work.exists():
            raise FileExistsError(f"candidate_rebuild_work_unclaimed:{work}")
        work = work.with_name(f".{pack.name}.{uuid4().hex}.semantic-rebuild-work")
        work.mkdir()
        owner = work / _WORK_OWNER
        work_identity = _work_identity(work)
        work_record = {"name": work.name, "identity": work_identity}
        try:
            with owner.open("x", encoding="utf-8") as handle:
                _sync_json(handle, {"work": work_record})
            # A hard exit before this no-clobber link can leave only the unique
            # empty stage or its owner record. Encoding starts after publication.
            os.link(owner, journal)
            return _rebuild_owned(pack, release_root, expected_project_id, model_path,
                                  receipt_path, initialize_new, work, journal, completed, work_record)
        except BaseException as rebuild_error:
            try:
                if owner.is_file() and journal.is_file() and owner.samefile(journal):
                    _retire_transaction(work, journal, None, work_identity=work_identity)
                elif work.is_dir() and not journal.exists():
                    _check_work_identity(work, work_identity)
                    _clear_work(work, has_owner_record=True)
            except (OSError, ValueError):
                rebuild_error.add_note(f"candidate_transaction_cleanup_pending:work={work}")
            raise


def _rebuild_owned(
    pack: Path, release_root: Path, expected_project_id: str, model_path: Path,
    receipt_path: Path, initialize_new: bool, work: Path, journal: Path, completed: Path,
    work_record: dict[str, Any],
) -> dict[str, object]:
    manifest_path = pack / "knowledge" / "context_manifest.json"
    yaml_path = pack / "config" / "answer_library.yaml"
    json_path = pack / "config" / "answer_library.json"
    index_path = pack / "knowledge" / "semantic_index.npz"
    if any(not path.resolve().is_relative_to(pack) for path in (
        manifest_path, yaml_path, json_path, index_path
    )):
        raise ValueError("candidate_pack_member_outside_pack")
    for path in (manifest_path, yaml_path, json_path, index_path):
        _plain_path(path)
    tokenizer_path = _find_tokenizer_path(model_path)
    for path in (manifest_path, yaml_path, json_path, model_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"required_file_missing:{path}")
    if initialize_new:
        if index_path.exists() or index_path.is_symlink():
            raise FileExistsError(f"initialize_index_already_exists:{index_path}")
    elif not index_path.is_file():
        raise FileNotFoundError(f"required_file_missing:{index_path}")
    if receipt_path.exists():
        raise FileExistsError(f"receipt_exists:{receipt_path}")
    if receipt_path.resolve() in {path.resolve() for path in (
        manifest_path, yaml_path, json_path, index_path, model_path, tokenizer_path
    )}:
        raise ValueError("receipt_path_conflicts_with_pack_input")

    original_yaml = yaml_path.read_bytes()
    original_json = json_path.read_bytes()
    original_manifest = manifest_path.read_bytes()
    answer_library = _read_yaml(original_yaml)
    if not answer_library_documents_equal(answer_library, _json_object(original_json, json_path.name)):
        raise ValueError("answer_library_mirrors_diverge")
    answers = answer_library.get("answers")
    if not isinstance(answers, list):
        raise ValueError("answer_library_answers_invalid")
    strict_answer_card_ids(answers)
    manifest = _json_object(original_manifest, manifest_path.name)
    if manifest.get("project_id") != expected_project_id:
        raise ValueError("manifest_project_id_mismatch")
    base_context_hash = str(manifest.get("pack_sha256", "")).strip().lower()
    if not base_context_hash:
        raise ValueError("manifest_base_context_hash_missing")
    declared_semantic = manifest.get("semantic_index")
    if initialize_new and declared_semantic is None:
        declared_semantic = {}
    if not isinstance(declared_semantic, dict):
        raise ValueError("manifest_semantic_index_invalid")

    source_hashes = {
        manifest_path: hashlib.sha256(original_manifest).hexdigest(),
        yaml_path: hashlib.sha256(original_yaml).hexdigest(),
        json_path: hashlib.sha256(original_json).hexdigest(),
        model_path: sha256_file(model_path),
        tokenizer_path: sha256_file(tokenizer_path),
    }
    context = load_context_pack(_PackPaths(pack, expected_project_id), expected_project_id,
                                enforce_section_length=True)
    if context is None:
        raise ValueError("candidate_context_missing")
    if getattr(context, "base_sha256", base_context_hash) != base_context_hash:
        raise ValueError("candidate_base_context_hash_mismatch")

    def check_publish_dependencies(error_code: str) -> None:
        names = (yaml_path, json_path, model_path, tokenizer_path)
        if (_find_tokenizer_path(model_path) != tokenizer_path
                or any(sha256_file(path) != source_hashes[path] for path in names)):
            raise ValueError(error_code)
        _plain_path(manifest_path)
        try:
            current = load_context_pack(_PackPaths(pack, expected_project_id), expected_project_id)
        except ContextPackError as exc:
            raise ValueError(error_code) from exc
        if (current is None or current.sha256 != context.sha256
                or getattr(current, "base_sha256", base_context_hash) != base_context_hash
                or getattr(current, "priority_sources", None) != getattr(context, "priority_sources", None)
                or getattr(current, "topic_dossiers", ()) != getattr(context, "topic_dossiers", ())):
            raise ValueError(error_code)

    rows = semantic_rows(answer_library)
    answer_hash = source_hashes[yaml_path]
    entry_ids_hash = _entry_ids_sha256(rows)
    row_hash = _rows_sha256(rows)
    temporary_index = work / "new-index.npz"
    metadata_extra = {
        "project_id": expected_project_id,
        "answer_library_sha256": answer_hash,
        "context_sha256": base_context_hash,
        "row_layout": "entry_pattern_rows_v1",
        "record_count": len(rows),
        "entry_ids_sha256": entry_ids_hash,
        "entry_pattern_rows_sha256": row_hash,
    }
    original_index_hash = sha256_file(index_path) if not initialize_new else ""
    manifest_temp = work / "new-manifest.json"
    try:
        build_semantic_index(
            rows,
            model_path=model_path,
            output_path=temporary_index,
            pack_sha256=answer_hash,
            batch_size=32,
            metadata_extra=metadata_extra,
        )
        check_import_index(temporary_index)
        arrays = _read_index(temporary_index)
        if _rows_from_index(arrays) != rows:
            raise ValueError("rebuilt_semantic_rows_mismatch")
        metadata = json.loads(str(arrays["metadata"].item()))
        if not isinstance(metadata, dict):
            raise ValueError("rebuilt_semantic_metadata_invalid")
        expected_metadata = {
            **metadata_extra,
            "pack_sha256": answer_hash,
            "model_sha256": source_hashes[model_path],
            "tokenizer_sha256": source_hashes[tokenizer_path],
            "embedding_dimension": int(arrays["vectors"].shape[1]),
        }
        if any(metadata.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError("rebuilt_semantic_identity_mismatch")
        if not np.allclose(np.linalg.norm(arrays["vectors"], axis=1), 1.0, atol=1e-4):
            raise ValueError("rebuilt_semantic_vectors_not_normalized")
        # The encoder may take minutes. Bind the published index to the same
        # inputs that were read, rather than a mixed generation authored while
        # embedding was in flight. No vectors are read from another pack.
        if (_find_tokenizer_path(model_path) != tokenizer_path
                or any(sha256_file(path) != value for path, value in source_hashes.items())):
            raise ValueError("candidate_inputs_changed_during_embedding")
        current_context = load_context_pack(_PackPaths(pack, expected_project_id), expected_project_id)
        if current_context is None or current_context.sha256 != context.sha256:
            raise ValueError("candidate_context_changed_during_embedding")
        if initialize_new:
            if index_path.exists() or index_path.is_symlink():
                raise FileExistsError(f"initialize_index_already_exists:{index_path}")
        elif sha256_file(index_path) != original_index_hash:
            raise ValueError("candidate_index_changed_during_embedding")
        index_hash = sha256_file(temporary_index)
        semantic = dict(declared_semantic)
        semantic.update(metadata, path="knowledge/semantic_index.npz", sha256=index_hash)
        new_manifest = dict(manifest)
        new_manifest["answer_library_sha256"] = answer_hash
        new_manifest["answer_library_json_sha256"] = source_hashes[json_path]
        new_manifest["semantic_index"] = semantic
        new_manifest["semantic_index_sha256"] = index_hash
        # Authored revisions deliberately invalidate the old index. Clear
        # those markers only after the rebuilt rows and every input hash have
        # passed validation, in the same rollback-protected manifest commit.
        for flag in ("semantic_rebuild_pending", "semantic_index_rebuild_required"):
            if flag in new_manifest:
                new_manifest[flag] = False
        if "semantic_index_status" in new_manifest:
            new_manifest["semantic_index_status"] = "current_verified_query_rows"
        new_manifest["pack_epoch"] = calculate_pack_epoch(
            expected_project_id,
            new_manifest,
            context_sha256=context.sha256,
            answer_library_sha256=answer_hash,
            semantic_index_sha256=index_hash,
        )
        # Use the candidate's accepted answer entries and the staged index
        # against the same identity that the registry will admit after commit.
        library = AnswerLibrary(yaml_path, semantic_index_path=temporary_index, manifest_snapshot=new_manifest)
        library._require_semantic_identity(
            expected_project_id, new_manifest, {"answer_library_sha256": answer_hash}
        )
        accepted_source = library.runtime_answer_source
        if accepted_source is None or source_hashes.get(accepted_source[0]) != accepted_source[1]:
            raise ValueError("candidate_runtime_answer_source_changed")

        if not initialize_new:
            _save_copy(index_path, work / "old-index.npz", original_index_hash)
        _save_copy(manifest_path, work / "old-manifest.json", source_hashes[manifest_path])
        with temporary_index.open("r+b") as handle:
            os.fsync(handle.fileno())
        with manifest_temp.open("x", encoding="utf-8", newline="\n") as handle:
            _sync_json(handle, new_manifest)

        receipt = {
            "project_id": expected_project_id,
            "candidate_release_root": str(release_root),
            "model_sha256": source_hashes[model_path],
            "tokenizer_sha256": source_hashes[tokenizer_path],
            "old_index_sha256": original_index_hash,
            "new_index_sha256": index_hash,
            "answer_library_sha256": answer_hash,
            "context_sha256": context.sha256,
            "semantic_index_context_sha256": base_context_hash,
            "semantic_rows": len(rows),
            "query_rows_rebuilt": True,
            "pack_epoch": new_manifest["pack_epoch"],
            "index_initialized": initialize_new,
            "index_operation": "initialize_new" if initialize_new else "rebuild",
        }
        receipt_bytes = _receipt_bytes(receipt)
        candidate_pack_root(pack)
        _plain_path(receipt_path)
        _reject_installed_path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_temp = receipt_path.with_name(f".semantic-{uuid4().hex}.receipt.tmp")
        if receipt_temp == receipt_path:
            raise ValueError("receipt_path_conflicts_with_staging")
        journal_tmp = work / "pending.tmp"
        manifest_hash = sha256_file(manifest_temp)
        receipt_hash = hashlib.sha256(receipt_bytes).hexdigest()
        with journal_tmp.open("x", encoding="utf-8") as handle:
            _sync_json(handle, {
                "work": work_record,
                "model_path": str(model_path.resolve()),
                "previous": {"index": original_index_hash, "manifest": source_hashes[manifest_path]},
                "published": {"index": index_hash, "manifest": manifest_hash},
                "receipt": {"path": str(receipt_path), "sha256": receipt_hash,
                            "temp_name": receipt_temp.name, "payload": receipt},
            })
        _check_work_identity(work, work_record["identity"])
        if not (work / _WORK_OWNER).samefile(journal):
            raise ValueError("candidate_rebuild_journal_conflict")
        os.replace(journal_tmp, journal)
        # Place the staged receipt on its destination volume so that the
        # eventual publish can be a no-clobber hard link.
        with receipt_temp.open("xb") as handle:
            handle.write(receipt_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        # No live file changes until the exact preimages and both new hashes
        # are recoverable. Commit the receipt only after the two replacements.
        check_publish_dependencies("candidate_inputs_changed_before_publish")
        for path in (manifest_path, index_path, receipt_path):
            _plain_path(path)
        if (sha256_file(manifest_path) != source_hashes[manifest_path]
                or (not initialize_new and sha256_file(index_path) != original_index_hash)):
            raise ValueError("candidate_inputs_changed_before_publish")
        if initialize_new:
            # Both paths are on the same candidate volume. Linking is an
            # atomic no-clobber install, unlike replace after an existence
            # check; a racing initializer may never overwrite its peer.
            os.link(temporary_index, index_path)
        else:
            os.replace(temporary_index, index_path)
        os.replace(manifest_temp, manifest_path)
        # The journal still owns both preimages until the receipt link commits.
        # Check the live pair and staged receipt after the large dependency
        # reads, so an edit during those reads cannot leave a success receipt.
        check_publish_dependencies("candidate_inputs_changed_before_receipt")
        for path in (manifest_path, index_path, receipt_temp, receipt_path):
            _plain_path(path)
        if sha256_file(receipt_temp) != receipt_hash:
            raise ValueError("candidate_rebuild_receipt_temp_changed")
        if sha256_file(manifest_path) != manifest_hash or sha256_file(index_path) != index_hash:
            raise ValueError("candidate_published_generation_changed")
        os.link(receipt_temp, receipt_path)
    except BaseException as publish_error:
        # An interruption can arrive after a filesystem operation took effect.
        # In-process flags cannot tell whether to restore the pair or keep it.
        if journal.is_file():
            try:
                _recover_transaction(work, journal, manifest_path, index_path, preserve_committed=True)
            except _TransactionCleanupError as cleanup_error:
                publish_error.add_note(str(cleanup_error))
            except BaseException as recovery_error:
                if (isinstance(publish_error, FileExistsError) and initialize_new
                        and isinstance(recovery_error, ValueError)
                        and str(recovery_error) == "candidate_rebuild_recovery_conflict"):
                    # A competing initializer still gets the existing no-clobber
                    # error, with the conflict and journal available for review.
                    raise publish_error from recovery_error
                raise RuntimeError(f"candidate_transaction_rollback_failed:work={work}") from recovery_error
        raise
    try:
        _retire_transaction(work, journal, (receipt_temp, receipt_bytes), completed=completed,
                            work_identity=work_record["identity"])
    except _TransactionCleanupError:
        # The published receipt commits this generation. Keep the journal
        # for another attempt to retire the temporary files.
        pass
    except KeyboardInterrupt:
        if journal.exists():
            raise
        # The final rename already retained the proof for this committed result.
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pack", required=True, type=Path)
    parser.add_argument("--expected-project-id", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument(
        "--initialize-new", action="store_true",
        help="Initialize a new candidate's absent index using fresh local ONNX embeddings; never replace an existing index.",
    )
    args = parser.parse_args(argv)
    try:
        receipt = rebuild_pack(
            pack_dir=args.candidate_pack,
            expected_project_id=args.expected_project_id,
            model_path=args.model.resolve(strict=True),
            receipt_path=args.receipt,
            initialize_new=args.initialize_new,
        )
    except Exception as exc:  # noqa: BLE001 - CLI emits a stable operator error
        print(f"rebuild_failed:{type(exc).__name__}:{exc}")
        return 1
    print(json.dumps(receipt, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
