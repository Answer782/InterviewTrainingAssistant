"""Atomic selection of validated personal pack versions in the portable data root."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from math import prod
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, mkdtemp
from threading import Lock
from zipfile import _ECD_ENTRIES_TOTAL, _ECD_SIZE, BadZipFile, ZipFile, _EndRecData

from numpy.lib import format as numpy_format

from ..paths import MAX_REGISTERED_PROJECTS, is_portable_project_id, portable_zip_member_path
from .fact_review import FactReview, FactReviewBuilder
from .material_import_cache import (
    IMPORT_MARKER,
    IMPORT_PREFIX,
    MATERIAL_BUCKETS,
    MATERIAL_LOCAL_ONLY_NAMES,
    MAX_COPY_BYTES,
    MAX_COPY_ENTRIES,
    ImportCache,
    ImportCacheCloseError,
    ImportCacheError,
    available_import_cache,
    inspect_import_cache,
    is_material_bucket,
    is_owned_import_name,
    owner_marker,
    remove_import_cache,
    remove_import_workspace,
    remove_version_directory,
    restore_staged_index,
    version_directory_identity,
)
from .passage_index import IMPORTED_PASSAGE_INDEX, compile_imported_passages
from .project_registry import (
    PackRegistryError,
    ProjectPackRegistry,
    _read_json,
    catalog_project_ids,
)

_LOG = logging.getLogger(__name__)
_CATALOG_LIMIT = 128 * 1024
_VERSION = re.compile(r"[0-9a-f]{64}\Z")
_BASE = "base"
_ROW_FIELDS = {"active", "previous", "staged", "versions"}
_RETIREMENT_LIMIT = 16
_LOCK = Lock()  # The portable desktop holds the existing process-wide single-instance guard.
FACT_AUDIT_FILE_LIMIT = 32 * 1024 * 1024
MAX_FACT_SOURCE_RECORDS = 2_000
_IMPORT_PREVIEW_LIMIT = 16
_IMPORT_SCAN_LIMIT = 4096
_SEMANTIC_INDEX = "knowledge/semantic_index.npz"
_DAMAGED_STAGED_INDEX = ".damaged-staged-index.npz"
_AUDIT_PATHS = {
    "source_manifest": "source_materials/source_manifest.json",
    "fact_ledger": "source_materials/fact_ledger.jsonl",
    "conflict_report": "source_materials/conflict_report.json",
}


@dataclass(frozen=True, slots=True)
class _RetirementCatalogObservation:
    project_id: str
    pending: bool | None
    read_error: Exception | None = None


class MaterialVersionCleanupError(PackRegistryError):
    """A cleanup error with independent directory and release evidence."""

    def __init__(self, message, *, published=False, retirement_project=None,
                 other_cleanup_unconfirmed: bool | None = None, retirement_handles_unconfirmed=False,
                 operation_error: BaseException | None = None, cleanup_error: Exception | None = None,
                 retirement_observation: _RetirementCatalogObservation | None = None):
        super().__init__(message)
        self.published = published
        self.retirement_project = retirement_project
        self.retirement_handles_unconfirmed = retirement_handles_unconfirmed
        self.operation_error = operation_error
        self.cleanup_error = cleanup_error
        self.retirement_observation = retirement_observation
        self.other_cleanup_unconfirmed = (retirement_project is None
                                          if other_cleanup_unconfirmed is None
                                          else other_cleanup_unconfirmed)
        self.publication: _VersionPublication | None = None


class MaterialVersionPublicationError(PackRegistryError):
    """Report a catalog write whose error arrived at or after publication."""

    def __init__(self, publication: _VersionPublication, operation_error: Exception):
        self.publication = publication
        self.published = publication.published
        self.operation_error = operation_error
        if self.published is None:
            message = "资料版本的提交状态未确认，已保留资料。请重新检查项目目录。"
        elif publication.staged:
            message = "待试用版已保存，操作收尾发生错误。请点击「预览待试用版」重新核对。"
        else:
            message = "版本变更已保存，操作收尾发生错误。请点击「预览当前版」重新核对。"
        super().__init__(message)


@dataclass(slots=True)
class _VersionPublication:
    project_id: str
    staged: bool
    fingerprint: str = ""
    published: bool | None = False
    remaining_retirements: bool = False
    observation_error: Exception | None = None


@contextmanager
def _report_version_publication(publication: _VersionPublication):
    try:
        yield
    except MaterialVersionCleanupError as error:
        if publication.published is not False:
            if error.published is False:
                status = ("版本变更已保存。" if publication.published
                          else "资料版本的提交状态未确认，已保留资料。")
                error.args = (f"{status}{error}",)
            error.published = publication.published
            error.publication = publication
            if error.retirement_observation is not None:
                publication.remaining_retirements = error.retirement_observation.pending is True
        raise
    except Exception as error:
        if publication.published is not False:
            raise MaterialVersionPublicationError(publication, error) from error
        raise


@contextmanager
def _version_lock():
    lock = _LOCK
    lock.acquire()
    failure = None
    try:
        yield
    except Exception as error:
        failure = error
        raise
    finally:
        try:
            lock.release()
        except (OSError, RuntimeError) as error:
            if lock.locked():
                retirement = failure if isinstance(failure, MaterialVersionCleanupError) else None
                raise MaterialVersionCleanupError(
                    f"{retirement or ''}资料操作锁的释放未确认。",
                    published=retirement.published if retirement else False,
                    retirement_project=retirement.retirement_project if retirement else None,
                    retirement_handles_unconfirmed=bool(retirement and retirement.retirement_handles_unconfirmed),
                    retirement_observation=retirement.retirement_observation if retirement else None,
                    other_cleanup_unconfirmed=True, operation_error=failure, cleanup_error=error,
                ) from (failure if failure is not None else error)
            if failure is None:
                raise
            failure.add_note(f"资料操作锁释放后报告异常：{type(error).__name__}")


@dataclass(frozen=True, slots=True)
class RollbackObservation:
    active: str | None
    previous: str
    base_epoch: str = ""
    base_fingerprint: str = ""


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise PackRegistryError("本地资料包操作已取消。")


def read_local_catalog(paths) -> dict:
    """Validate the whole atomic pointer before using any personal version."""
    return _read_local_catalog(paths)[0]


def _read_local_catalog(paths) -> tuple[dict, str | None]:
    path = paths.config / "project_registry.json"
    try:
        value, digest = _read_json(path, _CATALOG_LIMIT)
    except FileNotFoundError:
        return {"schema_version": 1, "formal_projects": []}, None
    except (OSError, ValueError, RecursionError) as exc:
        raise PackRegistryError("本地资料包目录无法读取。") from exc
    ids = catalog_project_ids(value)
    versions = value.get("material_versions", {})
    if not isinstance(versions, dict) or set(versions) - set(ids):
        raise PackRegistryError("本地资料包版本目录无效。")
    for row in versions.values():
        if (not isinstance(row, dict) or not _ROW_FIELDS <= row.keys()
                or row.keys() - _ROW_FIELDS - {"base_identity", "retired"}):
            raise PackRegistryError("本地资料包版本记录无效。")
        known = row["versions"]
        if (not isinstance(known, list) or len(known) > 6
                or any(not isinstance(v, str) or not _VERSION.fullmatch(v) for v in known)
                or len(known) != len(set(known))):
            raise PackRegistryError("本地资料包版本标识无效。")
        if any(row[field] not in (None, _BASE, *known) for field in ("active", "previous", "staged")) or row["staged"] == _BASE:
            raise PackRegistryError("本地资料包指向未知版本。")
        if "base_identity" in row:
            identity = row["base_identity"]
            if (not isinstance(identity, dict) or set(identity) != {"epoch", "fingerprint"}
                    or any(not isinstance(v, str) or not _VERSION.fullmatch(v) for v in identity.values())):
                raise PackRegistryError("本地资料包的基础版本身份无效。")
        retired = row.get("retired", {})
        if (not isinstance(retired, dict) or len(retired) > _RETIREMENT_LIMIT
                or set(retired).intersection(known)
                or any(not _VERSION.fullmatch(v) or not _valid_directory_identity(identity)
                       for v, identity in retired.items())):
            raise PackRegistryError("本地资料包的待清理版本记录无效。")
    return value, digest


def _valid_directory_identity(identity):
    return identity is None or (
        isinstance(identity, list) and len(identity) == 3
        and all(type(part) is int and 0 <= part < 2**128 for part in identity)
        and identity[1] != 0
    )


def version_path(paths, project_id: str, version: str) -> Path:
    return paths.root / "materials" / project_id / version / project_id


def version_registry(paths, project_id: str, version: str) -> ProjectPackRegistry:
    """Select one immutable directory for the complete registry validation."""
    if not is_portable_project_id(project_id) or not _VERSION.fullmatch(version):
        raise PackRegistryError("本地资料包版本标识无效。")
    root = version_path(paths, project_id, version)
    _plain_path(root)
    return ProjectPackRegistry(replace(paths, projects=root.parent, portable=False))


def prepare_version(
    paths, project_id: str, version: str, *,
    check_cancelled: Callable[[], None] | None = None,
):
    registry = version_registry(paths, project_id, version)
    if check_cancelled is not None:
        check_cancelled()
    check_import_index(registry.paths.project_root(project_id) / _SEMANTIC_INDEX)
    pack = registry.prepare(project_id, publication=True, check_cancelled=check_cancelled)
    if pack.material_fingerprint != version:
        raise PackRegistryError("保存的资料包与已验证版本的文件摘要不符。")
    return pack


def _repair_staged_index(paths, detached, publication, failure, *, cancelled):
    project = publication.project_id
    version = publication.fingerprint
    archive = version_registry(paths, project, version)
    directory = archive.paths.project_root(project)
    source = detached.paths.project_root(project) / _SEMANTIC_INDEX
    preserved = directory.parent.parent / _DAMAGED_STAGED_INDEX

    def check_cancelled():
        _check_cancelled(cancelled)

    def prove():
        expected, stored = {}, {}
        verified = detached._project_material_fingerprint(
            project, file_digests=expected, check_cancelled=check_cancelled,
        )
        archive._project_material_fingerprint(project, file_digests=stored, check_cancelled=check_cancelled)
        expected_index = expected.pop(_SEMANTIC_INDEX, "")
        stored_index = stored.pop(_SEMANTIC_INDEX, "")
        if verified != version or not expected_index or expected_index == stored_index or expected != stored:
            raise failure

    def installed():
        # The existing staged pointer already names these exact approved bytes.
        publication.published = True

    try:
        restore_staged_index(source, directory / _SEMANTIC_INDEX, preserved, prove=prove,
                             check_cancelled=check_cancelled, installed=installed)
    except ImportCacheCloseError as error:
        raise MaterialVersionCleanupError(
            f"待试用版索引恢复期间的文件占用状态未确认。{error}",
            operation_error=failure, cleanup_error=error,
        ) from error
    except (OSError, ImportCacheError) as error:
        try:
            prepare_version(paths, project, version)
        except (OSError, ValueError, PackRegistryError):
            pass
        else:
            publication.published = True
        raise PackRegistryError("无法恢复待试用版索引。请检查目录是否被占用，或是否已有留存的损坏索引。") from error


def _base_identity(paths, project_id, expected=None):
    root = paths.project_root(project_id)
    try:
        _plain_path(root / "knowledge/context_manifest.json")
    except OSError as exc:
        raise PackRegistryError("基础版本缺少可验证的资料清单。") from exc
    # The portable registry may point to a newer imported pack. Read the
    # original base directly, with the same strict rules as runtime activation.
    registry = ProjectPackRegistry(replace(paths, portable=False),
                                   catalog_path=paths.config / "project_registry.json")
    pack = registry.prepare_current(project_id)
    if pack.descriptor is None or pack.context is None:
        raise PackRegistryError("基础版本缺少可验证的资料清单或正文。")
    # The rollback receipt binds stored bytes, even when a newer runtime
    # assigns them a separate session epoch for its effective behavior.
    identity = {"epoch": pack.manifest_epoch or pack.pack_epoch, "fingerprint": pack.material_fingerprint}
    if expected is not None and identity != expected:
        raise PackRegistryError("基础版本与留存的资料身份不符。")
    return identity


def observe_rollback(paths, project_id: str, row: dict) -> RollbackObservation | None:
    previous = row.get("previous")
    if previous is None:
        return None
    if previous == _BASE:
        identity = _base_identity(paths, project_id, row.get("base_identity"))
        return RollbackObservation(row["active"], previous, identity["epoch"], identity["fingerprint"])
    prepare_version(paths, project_id, previous)
    return RollbackObservation(row["active"], previous)


def check_import_index(path: Path):
    """Bound the archive's array allocations before the standard runtime loader."""
    if not path.is_file():
        raise PackRegistryError("正式项目缺少语义索引。")
    _plain_path(path)
    expected = {"vectors.npy": 2, "entry_ids.npy": 1, "patterns.npy": 1, "metadata.npy": 0}
    try:
        if path.stat().st_size > 256 * 1024 * 1024:
            raise ValueError("index archive size")
        with path.open("rb") as reader:
            central = _EndRecData(reader)
            if (not central or central[_ECD_ENTRIES_TOTAL] != len(expected)
                    or central[_ECD_SIZE] > 64 * 1024):
                raise ValueError("index central directory")
            _check_index_arrays(reader, expected)
    except (BadZipFile, EOFError, OSError, RuntimeError, ValueError) as exc:
        raise PackRegistryError("资料包语义索引结构或展开大小无效。") from exc


def _check_index_arrays(reader, expected):
    with ZipFile(reader) as archive:
        infos = archive.infolist()
        if (len(infos) != len(expected) or set(archive.namelist()) != set(expected)
                or sum(item.file_size for item in infos) > 256 * 1024 * 1024):
            raise ValueError("index archive layout or expanded size")
        for info in infos:
            with archive.open(info) as stream:
                version = numpy_format.read_magic(stream)
                if version == (1, 0):
                    shape, _fortran, dtype = numpy_format.read_array_header_1_0(stream, max_header_size=4096)
                elif version == (2, 0):
                    shape, _fortran, dtype = numpy_format.read_array_header_2_0(stream, max_header_size=4096)
                else:
                    raise ValueError("unsupported NPY version")
                if (len(shape) != expected[info.filename] or any(not 1 <= n <= 100_000 for n in shape)
                        or dtype.hasobject or stream.tell() + prod(shape) * dtype.itemsize != info.file_size
                        or (info.filename == "vectors.npy" and (dtype.kind != "f" or dtype.itemsize != 4))
                        or (info.filename != "vectors.npy" and (dtype.kind != "U" or dtype.itemsize > 80_000))):
                    raise ValueError("index array shape or type")


def audit_relative_path(relative: str, *, archive_project_id: str | None = None) -> PurePosixPath:
    if not isinstance(relative, str) or not relative:
        raise ValueError("missing audit path")
    name = PurePosixPath(relative)
    if (name.is_absolute() or not name.parts or name.as_posix() != relative or ".." in name.parts
            or "\\" in relative or ":" in relative or any(part.rstrip(" .") != part for part in name.parts)):
        raise ValueError("invalid audit path")
    if len(name.parts) < 2 or name.parts[0].casefold() not in MATERIAL_BUCKETS:
        raise ValueError("audit path outside material directories")
    if archive_project_id is not None:
        portable_zip_member_path(f"projects/{archive_project_id}/{relative}")
    return name


def is_archive_source_eligible(path: PurePosixPath) -> bool:
    """Apply the private-path exclusions for a verified archive source."""
    return (path.suffix.lower() not in {".dpapi", ".sqlite", ".sqlite3", ".db"}
            and path.name.casefold() not in MATERIAL_LOCAL_ONLY_NAMES
            and all(not part.startswith(".") for part in path.parts))


class _AuditArchivePathError(PackRegistryError):
    """A new import declared a source that the portable archive cannot include."""


def _audit_file(root: Path, relative: str, *, archive_project_id: str | None) -> Path:
    try:
        name = audit_relative_path(relative, archive_project_id=archive_project_id)
        if archive_project_id is not None and not is_archive_source_eligible(name):
            raise ValueError("archive source path is ineligible")
    except ValueError as error:
        if archive_project_id is None or not isinstance(relative, str):
            raise
        display = relative if len(relative) <= 140 else f"{relative[:70]}…{relative[-69:]}"
        raise _AuditArchivePathError(f"资料包审计来源路径不能纳入便携备份：{display!r}。") from error
    path = root / name
    _plain_path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("audit file is not a regular file")
    return path


def _audit_digest(digest: object) -> str:
    if not isinstance(digest, str) or not _VERSION.fullmatch(digest.strip().lower()):
        raise ValueError("invalid audit digest")
    return digest.strip().lower()


def check_declared_source_material(root: Path, project_id: str, manifest: dict, library, *,
                                   require_archive_paths: bool = False) -> FactReview | None:
    """Check declared project-local provenance before accepting a publication."""
    quality = manifest.get("fact_quality", {})
    # Earlier packs may have no source-audit sidecars or declarations.
    if not any(stem + "_sha256" in manifest or (root / path).exists()
               or (isinstance(quality, dict) and (stem + "_path" in quality or stem + "_sha256" in quality))
               for stem, path in _AUDIT_PATHS.items()):
        return
    try:
        if not isinstance(quality, dict):
            raise ValueError("invalid fact quality declaration")
        # Existing versions keep their original interpretation. A newly
        # imported version is also checked against the portable archive format.
        archive_project_id = project_id if require_archive_paths else None
        documents = {}
        for stem, default_path in _AUDIT_PATHS.items():
            key = stem + "_sha256"
            digest = _audit_digest(manifest.get(key, quality.get(key)))
            if key in quality and _audit_digest(quality[key]) != digest:
                raise ValueError("conflicting audit digests")
            path = _audit_file(root, quality.get(stem + "_path", default_path), archive_project_id=archive_project_id)
            if stem == "fact_ledger":
                with path.open("rb") as stream:
                    ledger = stream.read(FACT_AUDIT_FILE_LIMIT + 1)
                if len(ledger) > FACT_AUDIT_FILE_LIMIT or sha256(ledger).hexdigest() != digest:
                    raise ValueError("fact ledger digest mismatch")
            else:
                document, observed = _read_json(path, FACT_AUDIT_FILE_LIMIT)
                if observed != digest or document.get("project_id") != project_id:
                    raise ValueError("audit document identity mismatch")
                documents[stem] = document
        source_rows = documents["source_manifest"].get("sources")
        if not isinstance(source_rows, list) or len(source_rows) > MAX_FACT_SOURCE_RECORDS:
            raise ValueError("invalid source list")
        source_ids = set()
        source_files = {}
        for row in source_rows:
            source_id = row.get("source_id") if isinstance(row, dict) else None
            if (not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids
                    or row.get("project_id", project_id) != project_id):
                raise ValueError("invalid source identity")
            relative = row.get("path")
            path = _audit_file(root, relative, archive_project_id=archive_project_id)
            if path not in source_files:
                hasher, size = sha256(), 0
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        size += len(block)
                        if size > FACT_AUDIT_FILE_LIMIT:
                            raise ValueError("source file too large")
                        hasher.update(block)
                source_files[path] = hasher.hexdigest(), size
            observed, size = source_files[path]
            if observed != _audit_digest(row.get("sha256")) or (
                    "byte_count" in row and (type(row["byte_count"]) is not int or row["byte_count"] != size)):
                raise ValueError("source digest or byte count mismatch")
            source_ids.add(source_id)
        fact_ids = set()
        review = FactReviewBuilder()
        for line in ledger.splitlines():
            if not line.strip():
                continue
            if len(fact_ids) >= 20_000 or len(line) > 1024 * 1024:
                raise ValueError("fact ledger limit")
            fact = json.loads(line.decode("utf-8-sig"))
            fact_id = fact.get("fact_id") if isinstance(fact, dict) else None
            if (not isinstance(fact_id, str) or not fact_id.strip() or fact_id in fact_ids
                    or fact.get("project_id", project_id) != project_id
                    or not isinstance(fact.get("source_id"), str) or fact["source_id"] not in source_ids):
                raise ValueError("invalid fact identity or source")
            fact_ids.add(fact_id)
            review.add(fact)
        if "fact_count" in quality and (type(quality["fact_count"]) is not int or quality["fact_count"] != len(fact_ids)):
            raise ValueError("fact count mismatch")
        known_evidence = source_ids | fact_ids
        if any(evidence not in known_evidence for entry in library._entries() for evidence in entry.evidence_ids):
            raise ValueError("unresolved card evidence")
        return review.finish(documents["conflict_report"])
    except _AuditArchivePathError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise PackRegistryError("资料包事实台账、冲突报告或来源原文校验失败。") from exc


def _plain_path(path):
    for part in (path, *path.parents):
        info = part.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise PackRegistryError("资料包路径不能包含符号链接或联接。")


def _copy_candidate(source, target, *, cancelled=None):
    _plain_path(source)
    if not source.is_dir():
        raise PackRegistryError("请选择单项目目录。顶层只接受 config、knowledge 和 source_materials。")
    # Cap both file count and bytes before copying. Each copy is bounded by the
    # observed size, so a growing input cannot consume unbounded local storage.
    names = set()
    total = 0
    pending = [source]
    target.mkdir()
    # pathlib's Windows glob collapses paths that differ only in case.
    while pending:
        parent = pending.pop()
        _plain_path(parent)
        with os.scandir(parent) as children:
            for child in children:
                _check_cancelled(cancelled)
                item = Path(child.path)
                _plain_path(item)
                if len(names) >= MAX_COPY_ENTRIES:
                    raise PackRegistryError("资料包超过 4096 个文件或目录。")
                relative = item.relative_to(source)
                name = relative.as_posix().casefold()
                if name in names:
                    raise PackRegistryError("资料包中的路径存在大小写冲突。")
                names.add(name)
                info = item.stat()
                directory = stat.S_ISDIR(info.st_mode)
                if parent == source and not (directory and is_material_bucket(item)):
                    raise PackRegistryError("请选择单项目目录。顶层只接受 config、knowledge 和 source_materials。")
                destination = target / relative
                if directory:
                    destination.mkdir()
                    pending.append(item)
                    continue
                total += info.st_size
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or total > MAX_COPY_BYTES:
                    raise PackRegistryError("资料包只接受普通文件，总大小不得超过 512 MiB。")
                with item.open("rb") as reader, destination.open("xb") as writer:
                    remaining = info.st_size
                    while remaining:
                        _check_cancelled(cancelled)
                        block = reader.read(min(remaining, 1024 * 1024))
                        if not block:
                            raise PackRegistryError("复制期间资料包发生变化，请重新导入。")
                        writer.write(block)
                        remaining -= len(block)
                    if reader.read(1):
                        raise PackRegistryError("复制期间资料包发生变化，请重新导入。")
                os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))


def _save_catalog(paths, catalog, *, cancelled=None):
    path = paths.config / "project_registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _plain_path(path.parent)
    raw = _catalog_bytes(catalog)
    if len(raw) > _CATALOG_LIMIT:
        raise PackRegistryError("本地资料包目录已满。")
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            _check_cancelled(cancelled)
            os.replace(temporary, path)
        except BaseException as operation_error:
            # The handle must be closed before Windows can unlink the temp file.
            try:
                stream.close()
                temporary.unlink(missing_ok=True)
            except OSError as error:
                raise MaterialVersionCleanupError(
                    "本地资料包目录的临时文件未确认清理。",
                    operation_error=operation_error, cleanup_error=error,
                ) from operation_error
            raise


def _catalog_bytes(catalog) -> bytes:
    return (json.dumps(catalog, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _catalog_write_observation(paths, preimage, expected):
    try:
        _, observed = _read_local_catalog(paths)
    except (OSError, PackRegistryError) as error:
        return None, error
    if observed == preimage:
        return False, None
    if observed == expected:
        return True, None
    return None, None


def _publish_catalog(paths, catalog, preimage, publication: _VersionPublication, *, cancelled=None):
    expected = sha256(_catalog_bytes(catalog)).hexdigest()
    try:
        if cancelled is None:
            _save_catalog(paths, catalog)
        else:
            _save_catalog(paths, catalog, cancelled=cancelled)
    except (OSError, PackRegistryError):
        # Still under the original mutation lock. Only its verified preimage
        # permits withdrawing files possibly referenced by the catalog.
        publication.published, publication.observation_error = _catalog_write_observation(paths, preimage, expected)
        raise
    publication.published = True
    return expected


def _prune_versions(paths, project_id, row, keep):
    protected = {row["active"], row["previous"], row["staged"]}
    existing = row["versions"]
    retained = [v for v in existing if v in protected]
    retained.extend([v for v in existing if v not in protected][:max(0, keep - len(retained))])
    row["versions"] = [v for v in existing if v in retained]
    retired = [v for v in existing if v not in retained]
    if not retired:
        return retired
    receipts = row.setdefault("retired", {})
    if len(receipts) + len(retired) > _RETIREMENT_LIMIT:
        raise PackRegistryError("此项目的待清理版本已达上限。请先重试清理。")
    for version in retired:
        try:
            identity = version_directory_identity(version_path(paths, project_id, version).parent)
        except (OSError, ImportCacheError):
            identity = None
        receipts[version] = list(identity) if identity is not None else None
    return retired


def _finish_retirements(paths, catalog, project_id, versions, *, preimage):
    if not versions:
        return
    row = catalog["material_versions"][project_id]
    receipts = row["retired"]
    removed = []
    close_failures = []
    for version in versions:
        if version in row["versions"] or version in (row["active"], row["previous"], row["staged"]):
            continue
        identity = receipts[version]
        try:
            remove_version_directory(version_path(paths, project_id, version).parent, project_id,
                                     tuple(identity) if identity is not None else None)
        except ImportCacheCloseError as exc:
            close_failures.append(exc)
            continue
        except (OSError, ImportCacheError):
            continue
        removed.append(version)
    close_detail = " ".join(str(failure) for failure in close_failures)
    if removed:
        for version in removed:
            del receipts[version]
        if not receipts:
            del row["retired"]
        expected = sha256(_catalog_bytes(catalog)).hexdigest()
        try:
            # Once the pointer commits, cleanup and its receipt still belong
            # to that operation even if desktop STOP arrives during removal.
            _save_catalog(paths, catalog)
        except (OSError, PackRegistryError) as exc:
            # Deletion precedes the ledger write. Observe the exact second
            # publication under the original lock before reporting pending.
            saved, read_error = _catalog_write_observation(paths, preimage, expected)
            pending = bool(receipts) if saved is True else (True if saved is False else None)
            if pending is None:
                detail = "退役版本的清理记录未确认，请重新检查资料目录。"
            elif saved:
                detail = "退役版本的清理记录已更新，写入收尾报告异常。"
                if pending:
                    detail += "请重试清理其余退役版本。"
            else:
                detail = "退役版本的清理记录未能更新，请重试清理。"
            temp_failure = exc if isinstance(exc, MaterialVersionCleanupError) else None
            if temp_failure is not None:
                detail += str(temp_failure)
            raise MaterialVersionCleanupError(
                f"版本变更已保存。{detail}{close_detail}", published=True,
                retirement_project=project_id if pending else None,
                other_cleanup_unconfirmed=temp_failure is not None,
                retirement_handles_unconfirmed=bool(close_failures),
                operation_error=exc,
                cleanup_error=(temp_failure.cleanup_error if temp_failure is not None else
                               (close_failures[0] if close_failures else None)),
                retirement_observation=_RetirementCatalogObservation(project_id, pending, read_error),
            ) from exc
    if len(removed) != len(versions):
        error = MaterialVersionCleanupError(
            f"版本变更已保存，退役版本的清理未确认。{close_detail}请重试清理。",
            published=True, retirement_project=project_id, retirement_handles_unconfirmed=bool(close_failures))
        if close_failures:
            raise error from close_failures[0]
        raise error


def pending_version_retirements(paths) -> tuple[str, ...]:
    if not paths.portable:
        return ()
    rows = read_local_catalog(paths).get("material_versions", {})
    return tuple(sorted(project_id for project_id, row in rows.items() if row.get("retired")))


def retry_version_retirement(paths, project_id: str, *, cancelled=None) -> tuple[str, ...]:
    """Retry only the inspected receipts owned by one project."""
    _require_portable(paths, 3)
    remaining = None
    try:
        with _version_lock():
            _check_cancelled(cancelled)
            catalog, preimage = _read_local_catalog(paths)
            rows = catalog.get("material_versions", {})
            receipts = rows.get(project_id, {}).get("retired", {})
            _finish_retirements(paths, catalog, project_id, tuple(receipts), preimage=preimage)
            remaining = tuple(sorted(project for project, row in rows.items() if row.get("retired")))
    except (OSError, RuntimeError, MaterialVersionCleanupError) as error:
        if remaining is None:
            raise
        observation = _RetirementCatalogObservation(project_id, project_id in remaining)
        if isinstance(error, MaterialVersionCleanupError):
            error.published = True
            error.retirement_observation = observation
            raise
        raise MaterialVersionCleanupError(
            "退役版本清理已结算，资料操作锁收尾报告异常。", published=True,
            other_cleanup_unconfirmed=False, cleanup_error=error, retirement_observation=observation,
        ) from error
    return remaining


def _require_portable(paths, keep):
    if not paths.portable:
        raise PackRegistryError("导入、试用和回退请使用便携版的用户资料目录。")
    if type(keep) is not int or not 2 <= keep <= 5:
        raise PackRegistryError("资料包版本保留数量须为 2–5。")


def preview_import_cleanup(paths) -> tuple[ImportCache, ...]:
    """Inventory only the importer's detached scratch in this portable root."""
    if not paths.portable or os.name != "nt":
        return ()
    if not _LOCK.acquire(blocking=False):
        raise ImportCacheError("正在处理资料包，请完成后重新预览。")
    try:
        base = paths.root / "materials"
        rows = []
        examined = attempted = 0
        try:
            _plain_path(base)
        except (FileNotFoundError, PackRegistryError):
            return ()
        with os.scandir(base) as projects:
            for project in projects:
                examined += 1
                if examined > _IMPORT_SCAN_LIMIT:
                    break
                if not is_portable_project_id(project.name) or not project.is_dir(follow_symlinks=False):
                    continue
                try:
                    _plain_path(Path(project.path))
                    with os.scandir(project.path) as candidates:
                        for candidate in candidates:
                            examined += 1
                            if examined > _IMPORT_SCAN_LIMIT or attempted >= _IMPORT_PREVIEW_LIMIT:
                                return tuple(rows)
                            if not is_owned_import_name(candidate.name):
                                continue
                            attempted += 1
                            try:
                                plan = inspect_import_cache(Path(candidate.path))
                                available_import_cache(plan)
                            except ImportCacheCloseError:
                                raise
                            except (ImportCacheError, OSError):
                                continue
                            rows.append(plan)
                except (OSError, PackRegistryError):
                    continue
        return tuple(rows)
    finally:
        _LOCK.release()


def confirm_import_cleanup(paths, plan: ImportCache) -> None:
    """Clean one approved scratch directory under the importer's mutation lock."""
    base = paths.root / "materials"
    if (not paths.portable or not isinstance(plan, ImportCache) or plan.path.parent.parent != base
            or not is_portable_project_id(plan.path.parent.name)):
        raise ImportCacheError("缓存路径不在便携版的资料导入目录内。")
    if not _LOCK.acquire(blocking=False):
        raise ImportCacheError("正在处理资料包，请完成后重新预览。")
    try:
        remove_import_cache(plan)
    except OSError as exc:
        raise ImportCacheError("无法访问缓存，请重新预览。") from exc
    finally:
        _LOCK.release()


@contextmanager
def _import_workspace(pool, publication: _VersionPublication):
    path = Path(mkdtemp(prefix=IMPORT_PREFIX, dir=pool))
    identity = None
    failure: Exception | None = None
    try:
        identity = version_directory_identity(path)
        if identity is None:
            raise ImportCacheError("无法确认导入暂存目录身份。")
        yield path
    except Exception as error:
        failure = error
        raise
    finally:
        try:
            if identity is None:
                raise ImportCacheError("无法确认导入暂存目录身份。")
            remove_import_workspace(path, identity)
        except (OSError, ImportCacheError, RecursionError) as error:
            detail = {True: "本次试用版本已登记。", False: "本次试用版本尚未登记。",
                      None: "本次试用版本的登记状态未确认，已保留资料。"}[publication.published]
            retirement = failure if isinstance(failure, MaterialVersionCleanupError) else None
            if retirement is not None:
                detail = str(retirement)
            elif isinstance(failure, PackRegistryError):
                detail = f"{failure}{detail}"
            close_detail = str(error) if isinstance(error, ImportCacheCloseError) else ""
            raise MaterialVersionCleanupError(
                f"{detail}导入暂存目录未确认清理。{close_detail}", published=publication.published,
                retirement_project=retirement.retirement_project if retirement is not None else None,
                other_cleanup_unconfirmed=True,
                retirement_handles_unconfirmed=retirement is not None and retirement.retirement_handles_unconfirmed,
                retirement_observation=retirement.retirement_observation if retirement is not None else None,
                operation_error=failure, cleanup_error=error) from (failure if failure is not None else error)


@contextmanager
def _import_owner(work: Path):
    owner = None
    failure = None
    try:
        with (work / IMPORT_MARKER).open("xb") as owner:
            try:
                yield owner
            except Exception as error:
                failure = error
                raise
    except OSError as error:
        if owner is None or error is failure:
            raise
        if not owner.closed:
            retirement = failure if isinstance(failure, MaterialVersionCleanupError) else None
            raise MaterialVersionCleanupError(
                f"{retirement or ''}导入标记句柄的释放未确认。",
                retirement_project=retirement.retirement_project if retirement else None,
                other_cleanup_unconfirmed=True,
                retirement_handles_unconfirmed=bool(retirement and retirement.retirement_handles_unconfirmed),
                retirement_observation=retirement.retirement_observation if retirement else None,
                operation_error=failure, cleanup_error=error,
            ) from (failure if failure is not None else error)
        if failure is None:
            raise
        # Releasing the marker may report a second failure after the original
        # catalog or retirement error. Preserve that first outcome.
        failure.add_note(f"导入标记关闭后报告异常：{type(error).__name__}")
        raise failure from failure.__cause__


def stage_version(paths, source: Path, *, keep: int = 3, cancelled=None, passage_builder=None):
    """Validate a disconnected copy before recording a staged version."""
    _require_portable(paths, keep)
    source = source.absolute()
    project_id = source.name
    if not is_portable_project_id(project_id):
        raise PackRegistryError("单项目目录名必须使用有效的 project_id。")
    publication = _VersionPublication(project_id, staged=True)
    with _report_version_publication(publication), _version_lock():
        _check_cancelled(cancelled)
        catalog, preimage = _read_local_catalog(paths)
        projects = catalog["formal_projects"]
        registered = project_id in projects
        if any(v.casefold() == project_id.casefold() for v in projects if v != project_id):
            raise PackRegistryError("项目 ID 与已有项目在大小写上冲突。")
        if not registered and len(projects) >= MAX_REGISTERED_PROJECTS:
            raise PackRegistryError("本地资料包目录已满。")
        row = catalog.setdefault("material_versions", {}).setdefault(project_id, {
            "active": _BASE if registered else None, "previous": None, "staged": None, "versions": [],
        })
        if row["active"] == _BASE:
            row["base_identity"] = _base_identity(paths, project_id, row.get("base_identity"))
        material_root = paths.root / "materials"
        pool = material_root / project_id
        _plain_path(paths.root)
        if material_root.exists() or material_root.is_symlink():
            _plain_path(material_root)
        pool.mkdir(parents=True, exist_ok=True)
        _plain_path(pool)
        with _import_workspace(pool, publication) as work, _import_owner(work) as owner:
            # The open marker also keeps a different Windows login's preview
            # from treating a currently running import as abandoned.
            owner.write(owner_marker(work, work.lstat()))
            owner.flush()
            parent = work / "candidate"
            parent.mkdir()
            _copy_candidate(source, parent / project_id, cancelled=cancelled)
            _check_cancelled(cancelled)
            check_import_index(parent / project_id / _SEMANTIC_INDEX)
            _check_cancelled(cancelled)
            detached = ProjectPackRegistry(replace(paths, projects=parent, portable=False), new_material_import=True)
            pack = detached.prepare(project_id, publication=True)
            from .personal_materials import parse_self_check

            parse_self_check(pack.answer_library._manifest_data().get("self_check", []))
            version = pack.material_fingerprint
            publication.fingerprint = version
            destination = version_path(paths, project_id, version).parent
            created = not destination.exists()
            if not created:
                try:
                    prepare_version(paths, project_id, version)
                except PackRegistryError as failure:
                    if os.name != "nt" or row["staged"] != version or version in (row["active"], row["previous"]):
                        raise
                    publication.remaining_retirements = bool(row.get("retired"))
                    _repair_staged_index(paths, detached, publication, failure, cancelled=cancelled)
                    return project_id, version
            derived_index = parent / IMPORTED_PASSAGE_INDEX
            installed_index = destination / IMPORTED_PASSAGE_INDEX
            if not installed_index.is_file():
                try:
                    def check_cancelled():
                        _check_cancelled(cancelled)

                    if passage_builder is None:
                        compile_imported_passages(pack, paths.models, derived_index, check_cancelled=check_cancelled)
                    else:
                        passage_builder(paths, pack, derived_index, check_cancelled=check_cancelled)
                except PackRegistryError:
                    raise
                except Exception as exc:
                    derived_index.unlink(missing_ok=True)
                    _LOG.warning("Local passage index preparation unavailable: %s", type(exc).__name__)
            _check_cancelled(cancelled)
            if not registered:
                projects.append(project_id)
            if row.get("retired") and version in row["retired"]:
                # A detached import checked these exact bytes again. The
                # staged reference and receipt removal must commit together.
                del row["retired"][version]
                if not row["retired"]:
                    del row["retired"]
            row["staged"] = version
            row["versions"] = [version, *(v for v in row["versions"] if v != version)]
            retired = _prune_versions(paths, project_id, row, keep)
            publication.remaining_retirements = bool(row.get("retired"))
            if created:
                # Once the new version is moved, finish the pointer transaction
                # or roll back that exact directory, even during desktop exit.
                _check_cancelled(cancelled)
                try:
                    destination_identity = version_directory_identity(parent)
                except (OSError, ImportCacheError):
                    destination_identity = None
                parent.rename(destination)
            elif derived_index.is_file():
                _check_cancelled(cancelled)
                derived_index.replace(installed_index)
            try:
                published_digest = _publish_catalog(
                    paths, catalog, preimage, publication, cancelled=None if created else cancelled,
                )
            except (OSError, PackRegistryError) as error:
                if created and publication.published is False:
                    try:
                        remove_version_directory(destination, project_id, destination_identity)
                    except (OSError, ImportCacheError) as exc:
                        raise MaterialVersionCleanupError(
                            "新资料包版本未确认撤回。", operation_error=error, cleanup_error=exc,
                        ) from error
                raise
            _finish_retirements(paths, catalog, project_id, retired, preimage=published_digest)
            publication.remaining_retirements = bool(row.get("retired"))
    return project_id, version


def select_version(paths, project_id: str, *, expected_epoch: str = "", expected_version: str = "",
                   rollback=False, rollback_observation: RollbackObservation | None = None,
                   keep: int = 3, cancelled=None) -> str:
    """Publish the verified selection and return its exact material fingerprint."""
    _require_portable(paths, keep)
    publication = _VersionPublication(project_id, staged=False)
    with _report_version_publication(publication), _version_lock():
        _check_cancelled(cancelled)
        catalog, preimage = _read_local_catalog(paths)
        row = catalog.get("material_versions", {}).get(project_id)
        selected = row["previous" if rollback else "staged"] if row else None
        if selected is None:
            raise PackRegistryError("没有可回退的版本。" if rollback else "没有已检查的待试用版本。")
        fingerprint = selected
        if rollback:
            observation = observe_rollback(paths, project_id, row)
            if rollback_observation is not None and observation != rollback_observation:
                raise PackRegistryError("可回退版本已变化，请重新预览后确认。")
            if selected == _BASE:
                row["base_identity"] = {"epoch": observation.base_epoch, "fingerprint": observation.base_fingerprint}
                fingerprint = observation.base_fingerprint
        else:
            pack = prepare_version(paths, project_id, selected)
            if not expected_epoch or pack.pack_epoch != expected_epoch or (expected_version and selected != expected_version):
                raise PackRegistryError("待试用版本已变化，请重新预览后确认。")
        if row["active"] == _BASE and selected != _BASE:
            row["base_identity"] = _base_identity(paths, project_id, row.get("base_identity"))
        if selected != row["active"]:
            row["previous"], row["active"] = row["active"], selected
        if not rollback:
            row["staged"] = None
        retired = _prune_versions(paths, project_id, row, keep)
        publication.fingerprint = fingerprint
        publication.remaining_retirements = bool(row.get("retired"))
        published_digest = _publish_catalog(paths, catalog, preimage, publication, cancelled=cancelled)
        _finish_retirements(paths, catalog, project_id, retired, preimage=published_digest)
        publication.remaining_retirements = bool(row.get("retired"))
        return fingerprint
