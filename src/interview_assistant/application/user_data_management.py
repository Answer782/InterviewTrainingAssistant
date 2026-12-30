"""Explicit local inventory and portable data archives."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from lzma import LZMAError
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Literal
from zipfile import _ECD_ENTRIES_TOTAL, _ECD_SIZE, ZIP_DEFLATED, BadZipFile, ZipFile, _EndRecData
from zlib import error as DeflateError

import yaml

from ..config import PHONE_READER_FIELDS, AppSettings, SettingsLoadState, SettingsStore
from ..desktop_palettes import DESKTOP_TYPOGRAPHY_FIELDS, current_desktop_scheme
from ..knowledge.material_import_cache import is_import_cache_name
from ..knowledge.material_versions import (
    FACT_AUDIT_FILE_LIMIT, MAX_FACT_SOURCE_RECORDS, _AUDIT_PATHS, audit_relative_path, is_archive_source_eligible,
    read_local_catalog, version_path,
)
from ..knowledge.project_registry import (
    PackRegistryError, ProjectPackRegistry, catalog_project_ids, manifest_topics,
    require_strict_pack_routing, requires_top_level_index_digest,
)
from ..knowledge.topic_dossier import TopicDossierCapacityError, read_topic_dossiers, topic_dossier_records
from ..paths import (
    PRIORITY_SOURCE_DIRECTORY, RuntimePaths, is_portable_project_id, portable_relative_path,
    portable_zip_member_path, priority_source_relative_path,
)

_MAX_ENTRIES = 8192
_MAX_ITEMS_SCANNED = 100_000
_MAX_BYTES = 2 * 1024**3
_MAX_FILE = 512 * 1024**2
_MAX_METADATA = 4 * 1024**2
_MAX_BACKUP_MANIFEST = 4 * 1024**2
_BLOCK = 1024**2
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_MANIFEST = "manifest.json"
_MANIFEST_TOO_LARGE = "备份清单超过大小上限。请选择较少的项目后重试。"
_PREFERENCES = "preferences.json"
_PLAIN_PREFERENCES_FORMAT = "interview-assistant-preferences"
_PLAIN_PREFERENCES_LIMIT = 16 * 1024
_BACKUP_COMMENT = b"Interview Training Assistant portable backup"
_SETTINGS = "config/settings.yaml"
_CONTEXT_MANIFEST = "knowledge/context_manifest.json"
_SOURCE_MANIFEST = _AUDIT_PATHS["source_manifest"]
_PRIORITY_MANIFEST = (PRIORITY_SOURCE_DIRECTORY / "source_manifest.json").as_posix()
_PACK_FIXED = frozenset({
    _CONTEXT_MANIFEST, _SOURCE_MANIFEST, _PRIORITY_MANIFEST,
    "config/answer_library.yaml", "config/answer_library.json", "config/glossary.yaml",
    "knowledge/interview_context.md", "knowledge/semantic_index.npz",
    "knowledge/question_bank.jsonl", "source_materials/fact_ledger.jsonl",
    "source_materials/conflict_report.json",
})
_PACK_DIGESTS = {
    "pack_sha256": "knowledge/interview_context.md",
    "answer_library_sha256": "config/answer_library.yaml",
    "answer_library_json_sha256": "config/answer_library.json",
    "semantic_index_sha256": "knowledge/semantic_index.npz",
}
# SettingsStore loads these values through its production validation. Explicit
# consent, cloud permissions, endpoints, paths, devices and identities stay local.
_OPTIONAL_PREFERENCE_FIELDS = (
    "desktop_color_scheme", "transcript_lines", "transcript_hold_when_scrolled", "answer_oral_duration",
    *DESKTOP_TYPOGRAPHY_FIELDS, *PHONE_READER_FIELDS,
)
_PREFERENCE_FIELDS = (
    "answer_detail_level", "answer_tone", "answer_structure", "answer_language_preference",
    "answer_project_code_languages", "strict_unverified_personal_facts", "show_candidate_transcript",
    "mobile_auto_scroll_speed", "recovery_mode", "cloud_usage_deepseek_request_limit",
    "cloud_usage_asr_seconds_limit", "reading_font_size",
    "reading_line_height", "reading_theme", "reading_layout", *_OPTIONAL_PREFERENCE_FIELDS,
)
PORTABLE_PREFERENCE_LABELS = {
    "desktop_color_scheme": "桌面配色",
    "desktop_chinese_font": "界面中文字体",
    "desktop_english_font": "界面英文字体",
    "desktop_ui_font_size": "界面字号",
    "reading_font_size": "桌面字号",
    "reading_line_height": "桌面行距",
    "reading_theme": "桌面正文主题",
    "reading_layout": "桌面阅读布局",
    "transcript_lines": "桌面转写行数",
    "transcript_hold_when_scrolled": "转写回看时暂停跟随",
    "phone_reader_font_size": "手机 A 字号",
    "phone_reader_line_height": "手机 A 行距",
    "phone_reader_theme": "手机 A 主题",
    "phone_reader_show_transcripts": "手机 A 显示转写",
    "phone_reader_update_mode": "手机 A 新答案跟随",
    "phone_reader_wrap_code": "手机 A 长代码折行",
    "show_candidate_transcript": "桌面显示本人转写",
    "answer_detail_level": "回答详略",
    "answer_tone": "回答表达方式",
    "answer_structure": "回答结构",
    "answer_language_preference": "回答语言",
    "answer_oral_duration": "普通题口述时长",
    "cloud_usage_deepseek_request_limit": "答题用量提醒阈值",
    "cloud_usage_asr_seconds_limit": "语音时长提醒阈值",
}
_SOURCE_SUFFIXES = frozenset({
    ".md", ".txt", ".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".tsv", ".json", ".jsonl",
    ".png", ".jpg", ".jpeg", ".webp", ".yaml", ".yml", ".c", ".h", ".cpp", ".v", ".vh", ".sv", ".svh", ".py",
})


class UserDataError(ValueError):
    """A finite message suitable for the local data dialog."""


class UserDataCancelled(Exception):
    """The owner stopped the operation before publication."""


_StagingPhase = Literal["staged", "prepublish", "committed"]


class UserDataCleanupError(UserDataError):
    """The operation could not confirm removal of its private staging."""

    def __init__(self, phase: _StagingPhase, original_error: BaseException | None = None) -> None:
        self.phase = phase
        self.original_failure = _safe_operation_failure(original_error)
        status = {
            "staged": "暂存或校验未完成，目标未发布。",
            "prepublish": "暂存已就绪，目标未发布。",
            "committed": "目标已发布。",
        }[phase]
        super().__init__(self.original_failure + status + "本地文件操作的暂存清理未确认。")


def _safe_operation_failure(error: BaseException | None) -> str:
    # The worker's first failure may contain the source path or system text.
    # Only fixed messages cross into the completion and the dialog.
    if error is None:
        return ""
    if isinstance(error, UserDataCancelled):
        return "已取消本地文件操作。"
    if isinstance(error, FileExistsError):
        return "目标文件或目录已存在。"
    if isinstance(error, FileNotFoundError):
        return "所需文件已不存在。"
    if isinstance(error, PermissionError):
        return "原操作未获准访问文件。"
    if isinstance(error, (UserDataError, BadZipFile)):
        return "原文件操作未通过校验。"
    return "原文件操作失败。"


def _check_cancel(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise UserDataCancelled("已取消本地文件操作。")


@dataclass(frozen=True, slots=True)
class DataUsage:
    label: str
    path: Path
    files: int
    size: int
    omitted: int


@dataclass(frozen=True, slots=True)
class BackupFile:
    name: str
    size: int
    source: Path | None = None
    identity: tuple[int, ...] = ()
    expected_sha256: str = ""


@dataclass(frozen=True, slots=True)
class BackupPlan:
    files: tuple[BackupFile, ...]
    preferences: bytes = b""
    strict_projects: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return sum(item.size for item in self.files)


@dataclass(frozen=True, slots=True)
class BackupDestination:
    free_bytes: int
    prior_archives: tuple[tuple[str, int], ...]
    partial: bool


@dataclass(frozen=True, slots=True)
class PreferencesPreview:
    changes: tuple[tuple[str, object, object], ...]
    skipped_invalid: tuple[str, ...]
    skipped_unknown: int


@dataclass(frozen=True, slots=True)
class RestorePlan:
    archive: Path
    destination: Path
    files: tuple[tuple[str, int, str], ...]
    conflicts: tuple[Path, ...]
    archive_identity: tuple[int, ...]
    material_projects: tuple[tuple[str, bool], ...] = ()

    @property
    def size(self) -> int:
        return sum(size for _, size, _ in self.files)


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _absolute(path: Path) -> Path:
    if not path.is_absolute() or ".." in path.parts or str(path).startswith("\\\\"):
        raise UserDataError("请选择无上级跳转的本地绝对路径。")
    return path


def _metadata(path: Path, *, missing: bool = False) -> os.stat_result | None:
    """Check the original spelling, including Windows junctions and file links."""
    _absolute(path)
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if missing:
                return None
            raise
        if _linked(info) or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1):
            raise UserDataError("备份路径或文件包含链接，无法安全读取或写入。")
    return info


def _identity(info: os.stat_result) -> tuple[int, ...]:
    # ``st_ctime_ns`` is not a stable cross-API identity on Windows.  The
    # lstat path exposes the creation-time field while fstat on an open handle
    # may expose the metadata-change time, so the same unchanged file can
    # compare unequal before and after opening.  Size, write time, device and
    # inode remain stable across both calls and still detect replacement or
    # content mutation for this local backup boundary.
    return info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino


def _read_metadata(path: Path, *, max_bytes: int = _MAX_METADATA) -> tuple[bytes, tuple[int, ...]]:
    info = _metadata(path)
    if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
        raise UserDataError("资料清单超过大小上限或文件类型不受支持。")
    identity = _identity(info)
    with path.open("rb") as stream:
        if _identity(os.fstat(stream.fileno())) != identity:
            raise UserDataError("资料清单已变化，请重新预览。")
        raw = stream.read(max_bytes + 1)
        if len(raw) != info.st_size or _identity(os.fstat(stream.fileno())) != identity:
            raise UserDataError("资料清单在读取时发生变化，请重新预览。")
    return raw, identity


def _usage_tree(root: Path, *, exclude: Path | None = None, cancelled: Callable[[], bool] | None = None):
    pending = [root]
    seen = 0
    while pending:
        _check_cancel(cancelled)
        path = pending.pop()
        if path == exclude:
            continue
        seen += 1
        if seen > _MAX_ITEMS_SCANNED:
            yield path, None
            return
        try:
            info = path.lstat()
            if _linked(info):
                yield path, None
            elif stat.S_ISDIR(info.st_mode):
                with os.scandir(path) as entries:
                    for entry in entries:
                        _check_cancel(cancelled)
                        if len(pending) + seen >= _MAX_ITEMS_SCANNED:
                            yield path, None
                            return
                        pending.append(Path(entry.path))
            elif stat.S_ISREG(info.st_mode):
                yield path, info.st_size
        except OSError:
            yield path, None


def inspect_user_data(paths: RuntimePaths, *, cancelled: Callable[[], bool] | None = None) -> tuple[DataUsage, ...]:
    """One requested scan of known app roots. Sizes are logical on-disk bytes."""
    material_root = paths.root / "materials"
    roots = (
        ("配置", paths.config), ("当前资料包", paths.projects),
        ("用户资料包版本", material_root),
        ("历史候选资料包", paths.root / "project_packs_history"),
        ("资料包发布存档", paths.root / "project_releases"),
        ("原始资料", paths.knowledge), ("本地模型", paths.models),
        ("日志", paths.logs), ("诊断", paths.telemetry_dir), ("临时数据", paths.temp),
    )
    result = []
    for label, root in roots:
        _check_cancel(cancelled)
        files = size = omitted = index_files = index_bytes = 0
        cache_files = cache_bytes = cache_omitted = 0
        try:
            info = _metadata(root, missing=True) if root.is_relative_to(paths.root) else None
            if info is not None:
                exclude = paths.projects if label == "资料包发布存档" else None
                for path, amount in _usage_tree(root, exclude=exclude, cancelled=cancelled):
                    relative = path.relative_to(root).parts if label == "用户资料包版本" else ()
                    if len(relative) >= 2 and is_import_cache_name(relative[1]):
                        if amount is None:
                            cache_omitted += 1
                        else:
                            cache_files += 1
                            cache_bytes += amount
                    elif amount is None:
                        omitted += 1
                    elif label in {"当前资料包", "用户资料包版本"} and path.name == "semantic_index.npz":
                        index_files += 1
                        index_bytes += amount
                    else:
                        files += 1
                        size += amount
        except (UserDataError, OSError):
            omitted += 1
        result.append(DataUsage(label, root, files, size, omitted))
        if label in {"当前资料包", "用户资料包版本"}:
            result.append(DataUsage(f"{label}语义索引", root, index_files, index_bytes, omitted))
        if label == "用户资料包版本":
            result.append(DataUsage("候选导入缓存", root, cache_files, cache_bytes, omitted + cache_omitted))
    return tuple(result)


def _relative(name: str) -> PurePosixPath:
    try:
        return portable_relative_path(name)
    except ValueError as error:
        raise UserDataError("备份含无效的包内路径。") from error


def _archive_relative(name: str) -> PurePosixPath:
    try:
        return portable_zip_member_path(name)
    except ValueError as error:
        raise UserDataError("备份含无效的包内路径。") from error


def _project_id(value: str) -> None:
    if not is_portable_project_id(value):
        raise UserDataError("备份含无效的项目 ID。")


def _object(raw: bytes) -> dict:
    try:
        value = json.loads(raw)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise UserDataError("备份或资料清单格式无效。") from error
    if not isinstance(value, dict):
        raise UserDataError("备份或资料清单格式无效。")
    return value


def _declared_path(value: str, *, root: str, verified_source: bool = False) -> str:
    return _check_declared_path(_relative(value), root=root, verified_source=verified_source)


def _check_declared_path(path: PurePosixPath, *, root: str, verified_source: bool) -> str:
    suffix = path.suffix.lower()
    if (path.parts[0].casefold() != root or len(path.parts) < 2
            or (not verified_source and suffix not in _SOURCE_SUFFIXES)
            or not is_archive_source_eligible(path)):
        raise UserDataError("资料清单引用了未支持的包内来源。")
    return path.as_posix()


def _declared_audit_path(project_id: str, value: str, *, verified_source: bool = False) -> str:
    try:
        path = audit_relative_path(value, archive_project_id=project_id)
    except ValueError as error:
        raise UserDataError("资料审计文件必须使用资料、知识或项目配置目录内有效的包内路径。") from error
    return _check_declared_path(path, root=path.parts[0].casefold(), verified_source=verified_source)


def _check_current_pack_members(manifest: dict, members: set[str], member_name) -> None:
    index = manifest.get("semantic_index")
    required = [
        (_PACK_DIGESTS["pack_sha256"], manifest.get("pack_sha256")),
        (_PACK_DIGESTS["answer_library_sha256"], manifest.get("answer_library_sha256")),
        (_PACK_DIGESTS["semantic_index_sha256"], index.get("sha256") if isinstance(index, dict) else None),
    ]
    if requires_top_level_index_digest(manifest):
        required.append((_PACK_DIGESTS["semantic_index_sha256"], manifest.get("semantic_index_sha256")))
    answer_json = _PACK_DIGESTS["answer_library_json_sha256"]
    if member_name(answer_json) in members or "answer_library_json_sha256" in manifest:
        required.append((answer_json, manifest.get("answer_library_json_sha256")))
    for name, expected in required:
        if member_name(name) not in members or not isinstance(expected, str) or not _DIGEST.fullmatch(expected.strip().lower()):
            raise UserDataError("严格资料包缺少正文、答案库、索引或相应摘要。")


def _pack_members(project_id: str, exists, read, member_name, *, archive_digests: dict[str, str] | None = None,
                  require_publication: bool = False, cancelled: Callable[[], bool] | None = None) -> set[str]:
    _check_cancel(cancelled)
    context_name = member_name(_CONTEXT_MANIFEST)
    if not exists(context_name):
        raise UserDataError("所选项目缺少资料包清单。")
    manifest = _object(read(context_name))
    if manifest.get("project_id") != project_id:
        raise UserDataError("所选项目与资料包清单的项目 ID 不一致。")
    verified_sources = require_publication or _declares_modern_identity(manifest)
    members = {name for fixed in sorted(_PACK_FIXED) if exists(name := member_name(fixed))}

    def include(name: str) -> str:
        canonical = member_name(name)
        members.add(canonical)
        return canonical

    try:
        schema = int(manifest.get("schema_version", 0) or 0)
    except (TypeError, ValueError, OverflowError) as error:
        raise UserDataError("资料清单的版本无效。") from error
    if schema >= 7 or manifest.get("semantic_identity_required") is True:
        try:
            require_strict_pack_routing(manifest)
        except PackRegistryError as error:
            raise UserDataError(str(error)) from error
        _check_current_pack_members(manifest, members, member_name)

    def check_digest(name, declaration, field="sha256"):
        if archive_digests is None or field not in declaration:
            return  # Older archives can omit these declarations.
        expected = declaration[field]
        # The outer digests are verified against streamed bytes before either
        # ZIP publication or restored directory publication.
        if not isinstance(expected, str) or expected.strip().lower() != archive_digests.get(member_name(name)):
            raise UserDataError("资料包声明与备份文件摘要不一致。")

    for field, name in _PACK_DIGESTS.items():
        check_digest(name, manifest, field)
    index = manifest.get("semantic_index")
    if isinstance(index, dict):
        check_digest(_PACK_DIGESTS["semantic_index_sha256"], index)

    if schema >= 7:
        def read_dossier(path):
            _check_cancel(cancelled)
            path = include(path)
            if not exists(path):
                raise UserDataError("资料包缺少清单中声明的主题档案。")
            return read(path)

        try:
            topics = manifest_topics(manifest)
            records = topic_dossier_records(manifest, (item.project_id for item in topics))
            read_topic_dossiers(records, read_dossier)
        except TopicDossierCapacityError as error:
            raise UserDataError(str(error)) from error
        except UserDataError:
            raise
        except ValueError as error:
            raise UserDataError("资料包的主题档案声明、路径或哈希校验失败。") from error
    else:
        dossiers = manifest.get("topic_dossiers", {})
        if not isinstance(dossiers, dict) or any(not isinstance(row, dict) for row in dossiers.values()):
            raise UserDataError("资料包的主题档案清单无效。")
        for row in dossiers.values():
            _check_cancel(cancelled)
            path = include(_declared_path(row.get("path"), root="knowledge"))
            check_digest(path, row)

    quality = manifest.get("fact_quality", {})
    quality = quality if isinstance(quality, dict) else {}
    audit_paths = {}
    for stem, default in _AUDIT_PATHS.items():
        path_field, hash_field = stem + "_path", stem + "_sha256"
        path = (include(_declared_audit_path(project_id, quality[path_field], verified_source=verified_sources))
                if path_field in quality else member_name(default))
        audit_paths[stem] = path
        check_digest(path, manifest, hash_field)
        check_digest(path, quality, hash_field)

    # A single manifest may serve both roles, with distinct paths for each source.
    priority_manifest = member_name(_PRIORITY_MANIFEST)
    for name, is_priority in ((audit_paths["source_manifest"], False), (priority_manifest, True)):
        if name not in members:
            continue
        # Only the fact source manifest uses the larger import budget. A
        # sidecar serving both roles remains subject to the priority limit.
        max_bytes = _MAX_METADATA if is_priority or name.casefold() == _PRIORITY_MANIFEST else FACT_AUDIT_FILE_LIMIT
        raw = read(name, max_bytes=max_bytes)
        source_manifest = _object(raw)
        if is_priority and verified_sources and source_manifest.get("project_id") != project_id:
            raise UserDataError("优先资料清单不属于当前项目。")
        sources = source_manifest.get("sources")
        if (not isinstance(sources, list)
                or (len(raw) > _MAX_METADATA and len(sources) > MAX_FACT_SOURCE_RECORDS)
                or any(not isinstance(row, dict) for row in sources)):
            raise UserDataError("资料包的来源清单无效。")
        for row in sources:
            _check_cancel(cancelled)
            value = (row.get("stored_path", row.get("path")) if is_priority
                     else row.get("path", row.get("stored_path")))
            if not is_priority and "path" in row:
                relative = _declared_audit_path(project_id, value, verified_source=verified_sources)
                check_digest(include(relative), row)
                continue
            if is_priority and "stored_path" in row:
                # Match the strict loader even if the relative spelling starts
                # with source_materials. Archive entry names stay canonical.
                try:
                    path = PRIORITY_SOURCE_DIRECTORY / priority_source_relative_path(value)
                except ValueError as error:
                    raise UserDataError(f"项目 {project_id} 的优先资料清单含无效相对路径。") from error
            else:
                path = _relative(value)
                # Keep the path-only compatibility spelling in old archives.
                if is_priority and path.parts[0] != "source_materials":
                    path = PRIORITY_SOURCE_DIRECTORY / path
            relative = _declared_path(path.as_posix(), root="source_materials", verified_source=verified_sources)
            check_digest(include(relative), row)
    for name in members:
        _check_cancel(cancelled)
        if not exists(name):
            raise UserDataError("资料包缺少清单中声明的文件。")
    return members


def _declares_modern_identity(manifest: dict) -> bool:
    return manifest.get("semantic_identity_required") is True and "pack_epoch" in manifest


def _project_roots(paths: RuntimePaths, *, cancelled: Callable[[], bool] | None = None) -> dict[str, tuple[Path, str]]:
    _metadata(paths.root)
    if paths.portable:
        _metadata(paths.config / "project_registry.json", missing=True)
        catalog = read_local_catalog(paths)
        projects = catalog_project_ids(catalog)
        versions = catalog.get("material_versions", {})
    else:
        projects = ProjectPackRegistry(paths).formal_ids
        versions = {}
    result = {}
    for project in projects:
        _check_cancel(cancelled)
        _project_id(project)
        version = versions.get(project, {}).get("active")
        if project in versions and version is None:
            continue  # A staged-only import is not the current portable version.
        version = "" if version in {None, "base"} else version
        root = version_path(paths, project, version) if version else paths.project_root(project)
        if root.is_relative_to(paths.root):
            info = _metadata(root, missing=True)
            if info is not None and stat.S_ISDIR(info.st_mode):
                result[project] = (root, version)
    return result


def backup_projects(paths: RuntimePaths, *, cancelled: Callable[[], bool] | None = None) -> tuple[str, ...]:
    """List active registered packs, without reading their source documents."""
    _check_cancel(cancelled)
    return tuple(sorted(_project_roots(paths, cancelled=cancelled)))


def _preferences(paths: RuntimePaths) -> bytes:
    path = paths.settings_file
    before = _identity(_metadata(path))
    loaded = SettingsStore(paths)._read_authoritative_settings(path)
    if (loaded.state is not SettingsLoadState.VALID or loaded.settings is None
            or _identity(_metadata(path)) != before):
        raise UserDataError("当前普通偏好无法读取，请保存有效设置后再备份。")
    value = {name: getattr(loaded.settings, name) for name in _PREFERENCE_FIELDS}
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")


def preview_plain_preferences(path: Path, current: AppSettings) -> PreferencesPreview:
    """Compare allow-listed preferences without letting the file control settings authority."""
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise UserDataError("普通偏好文件包含重复字段。")
        return result

    raw, _ = _read_metadata(path, max_bytes=_PLAIN_PREFERENCES_LIMIT)
    try:
        document = json.loads(raw, object_pairs_hook=unique_object)
    except (UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, UserDataError):
            raise
        raise UserDataError("普通偏好文件无法读取。") from exc
    if (not isinstance(document, dict) or document.get("format") != _PLAIN_PREFERENCES_FORMAT
            or type(document.get("version")) is not int or document["version"] != 1
            or not isinstance(document.get("preferences"), dict)):
        raise UserDataError("普通偏好文件的格式或版本不受支持。")
    source = document["preferences"]
    changes = []
    invalid = []
    for field, value in source.items():
        if field not in PORTABLE_PREFERENCE_LABELS:
            continue
        expected = getattr(current, field)
        if type(value) is not type(expected):
            invalid.append(field)
            continue
        if field == "desktop_color_scheme":
            value = current_desktop_scheme(value)
        try:
            normalized = getattr(SettingsStore._validated_settings({field: value}), field)
        except ValueError:
            invalid.append(field)
            continue
        if type(value) is not type(normalized) or normalized != value:
            invalid.append(field)
        elif expected != value:
            changes.append((field, expected, value))
    unknown = len(source.keys() - PORTABLE_PREFERENCE_LABELS.keys())
    return PreferencesPreview(tuple(changes), tuple(invalid), unknown)


def export_plain_preferences(path: Path, settings: AppSettings, *, cancelled=None) -> None:
    """Publish a small preference file without replacing a destination."""
    _check_cancel(cancelled)
    _relative(path.name)
    _metadata(path.parent)
    if _metadata(path, missing=True) is not None:
        raise UserDataError("偏好文件已存在，请另选文件名。")
    document = {
        "format": _PLAIN_PREFERENCES_FORMAT,
        "version": 1,
        "preferences": {field: getattr(settings, field) for field in PORTABLE_PREFERENCE_LABELS},
    }
    with _staging_directory(".ita-preferences-", path.parent) as staged:
        temporary = staged.root / "preferences.json"
        temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.publish(temporary, path, cancelled=cancelled)


def _bounded(files) -> None:
    if (not 1 <= len(files) <= _MAX_ENTRIES or sum(size for _, size in files) > _MAX_BYTES
            or any(type(size) is not int or not 0 <= size <= _MAX_FILE for _, size in files)):
        raise UserDataError("请选择要备份的内容。备份上限为 8192 个文件、合计 2 GiB。")
    prefixes = {}
    for name, _ in files:
        branch = prefixes
        for part in _archive_relative(name).parts:
            original, branch = branch.setdefault(part.casefold(), (part, {}))
            if original != part:
                raise UserDataError("备份中的路径存在大小写冲突。")


def _backup_manifest(files, strict_projects: tuple[str, ...]) -> bytes:
    entries = [{"name": name, "size": size, "sha256": digest} for name, size, digest in files]
    manifest = {"schema_version": 1, "files": entries}
    if strict_projects:
        manifest.update(schema_version=2, strict_projects=strict_projects)
    data = bytearray()
    # Bound the actual UTF-8 serialization, including JSON punctuation and
    # escaping, without first building an arbitrarily large JSON string.
    for chunk in json.JSONEncoder(ensure_ascii=False).iterencode(manifest):
        raw = chunk.encode("utf-8")
        if len(data) + len(raw) > _MAX_BACKUP_MANIFEST:
            raise UserDataError(_MANIFEST_TOO_LARGE)
        data.extend(raw)
    return bytes(data)


def _check_backup_plan(plan: BackupPlan) -> None:
    sizes = [(item.name, item.size) for item in plan.files]
    _bounded(sizes)
    # Every actual SHA-256 is 64 ASCII hex characters, so the placeholder
    # gives the exact same manifest size before reading any backup payloads.
    _backup_manifest(((name, size, "0" * 64) for name, size in sizes), plan.strict_projects)


def _require_same_path(original: Path, canonical: Path) -> None:
    first = _metadata(original, missing=True)
    second = _metadata(canonical, missing=True)
    if first is None or second is None or not first.st_ino or not os.path.samestat(first, second):
        raise UserDataError("备份中的路径存在大小写冲突。")


def _canonical_pack_member(root: Path, name: str, prefixes: dict[str, PurePosixPath], *,
                           actual: dict[str, str], folded: dict[str, str | None]) -> str:
    """Use observed physical spellings and merge aliases only for the same objects."""
    relative = _archive_relative(name)
    if name not in actual and (physical_name := folded.get(name.casefold())) is not None:
        physical = _archive_relative(physical_name)
        for original, observed in zip((relative, *relative.parents), (physical, *physical.parents), strict=True):
            if original != observed:
                _require_same_path(root / original, root / observed)
        relative = physical
    canonical = PurePosixPath()
    for prefix in (*reversed(relative.parents), relative):
        if not prefix.parts:
            continue
        key = prefix.as_posix().casefold()
        existing = prefixes.get(key)
        if existing is None:
            canonical = prefixes[key] = canonical / prefix.name
            continue
        if existing.as_posix() != prefix.as_posix():
            _require_same_path(root / prefix, root / existing)
        canonical = existing
    return canonical.as_posix()


def _verify_archive_pack(paths: RuntimePaths, project: str, *, publication: bool,
                         version: str = "", capture_digests: bool = False,
                         cancelled: Callable[[], bool] | None = None) -> dict[str, str]:
    try:
        return ProjectPackRegistry(paths).verify_archive_material(
            project, publication=publication, expected_fingerprint=version, capture_digests=capture_digests,
            check_cancelled=lambda: _check_cancel(cancelled),
        )
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError, BadZipFile) as error:
        raise UserDataError(f"资料包身份校验失败：{error}" if isinstance(error, PackRegistryError)
                            else "资料包身份或索引校验失败。") from error


def preview_backup(paths: RuntimePaths, *, projects: tuple[str, ...], preferences: bool,
                   cancelled: Callable[[], bool] | None = None) -> BackupPlan:
    """Freeze the selected local source paths and bounded file metadata."""
    _check_cancel(cancelled)
    roots = _project_roots(paths, cancelled=cancelled) if projects else {}
    files = []
    strict_projects = []
    if len(set(projects)) != len(projects) or set(projects) - roots.keys():
        raise UserDataError("所选资料包不可用，请刷新后重新选择。")
    for project in sorted(projects):
        root, version = roots[project]
        detached = replace(paths, projects=root.parent, portable=False)
        declarations: dict[str, tuple[bytes, tuple[int, ...]]] = {}
        prefixes: dict[str, PurePosixPath] = {}
        digests = {}
        folded_names = {}

        def capture_verified_members():
            verified = _verify_archive_pack(detached, project, publication=bool(version), version=version,
                                            capture_digests=True, cancelled=cancelled)
            # A portable spelling alone cannot select one of two distinct files.
            for actual_name in verified:
                key = actual_name.casefold()
                folded_names[key] = None if key in folded_names else actual_name
            return verified

        if version:
            digests = capture_verified_members()
            strict_projects.append(project)

        def exists(name, root=root):
            return _metadata(root / name, missing=True) is not None

        def read(name, *, max_bytes=_MAX_METADATA, root=root, declarations=declarations):
            if name not in declarations:
                declarations[name] = _read_metadata(root / name, max_bytes=max_bytes)
            return declarations[name][0]

        def member_name(name):
            return _canonical_pack_member(root, name, prefixes, actual=digests, folded=folded_names)

        members = _pack_members(project, exists, read, member_name,
                                require_publication=bool(version), cancelled=cancelled)
        if not version and _declares_modern_identity(_object(read(member_name(_CONTEXT_MANIFEST)))):
            digests = capture_verified_members()
            # The declaration pass also validates legacy layouts. Once a base
            # pack is verified, use physical names for the final member set and
            # keep the exact declaration bytes that selected those members.
            prefixes.clear()
            members = {member_name(name) for name in sorted(members)}
            declarations = {member_name(name): cached for name, cached in declarations.items()}
        for name in sorted(members):
            _check_cancel(cancelled)
            source = root / name
            member = f"projects/{project}/{name}"
            expected = digests.get(name, "")
            if digests and not expected:
                raise UserDataError("资料包成员已变化，请重新预览。")
            if name in declarations:
                # Bind the archive member to the same bytes that selected the
                # attachments, without retaining every pack's JSON in the plan.
                raw, identity = declarations[name]
                digest = sha256(raw).hexdigest()
                if expected and digest != expected:
                    raise UserDataError("备份清单已变化，请重新预览。")
                files.append(BackupFile(member, len(raw), source, identity, digest))
                continue
            info = _metadata(source)
            if not stat.S_ISREG(info.st_mode):
                raise UserDataError("资料包中发现非普通文件，已停止备份。")
            files.append(BackupFile(member, info.st_size, source, _identity(info), expected))
    _check_cancel(cancelled)
    raw = _preferences(paths) if preferences else b""
    if preferences:
        files.append(BackupFile(_PREFERENCES, len(raw)))
    plan = BackupPlan(tuple(files), raw, tuple(strict_projects))
    _check_backup_plan(plan)
    return plan


def _copy(reader, writer, size: int, *, cancelled: Callable[[], bool] | None = None) -> str:
    digest = sha256()
    remaining = size
    while remaining:
        _check_cancel(cancelled)
        data = reader.read(min(remaining, _BLOCK))
        if not data:
            raise UserDataError("文件大小与预览不符，请重新检查。")
        if writer is not None:
            writer.write(data)
        digest.update(data)
        remaining -= len(data)
    _check_cancel(cancelled)
    if reader.read(1):
        raise UserDataError("文件大小与预览不符，请重新检查。")
    return digest.hexdigest()


def _publish(source: Path, target: Path, *, cancelled: Callable[[], bool] | None = None) -> None:
    _relative(target.name)
    if _metadata(target, missing=True) is not None:
        raise UserDataError("目标已经存在，请另选新名称。")
    # Once the rename is admitted, report its actual result even if a stop
    # arrives while Windows is publishing the new name.
    _check_cancel(cancelled)
    # Windows rename rejects a target created after the final check. Source
    # and target are on the same volume and the new name is published once.
    source.rename(target)


@dataclass(slots=True)
class _StagedOperation:
    root: Path
    phase: _StagingPhase = "staged"

    def publish(self, source: Path, target: Path, *, cancelled: Callable[[], bool] | None) -> None:
        self.phase = "prepublish"
        _publish(source, target, cancelled=cancelled)
        self.phase = "committed"


@contextmanager
def _staging_directory(prefix: str, parent: Path):
    staging = TemporaryDirectory(prefix=prefix, dir=parent)
    operation = _StagedOperation(Path(staging.name))
    original_error: BaseException | None = None
    try:
        yield operation
    except BaseException as error:
        original_error = error
        raise
    finally:
        try:
            staging.cleanup()
        except OSError:
            raise UserDataCleanupError(operation.phase, original_error) from None


def write_backup(plan: BackupPlan, archive: Path, *, cancelled: Callable[[], bool] | None = None) -> None:
    """Validate a private ZIP with the restore rules before publishing it."""
    _check_cancel(cancelled)
    _relative(archive.name)
    _metadata(archive.parent)
    if _metadata(archive, missing=True) is not None:
        raise UserDataError("备份文件已存在，请另选新名称。")
    _check_backup_plan(plan)
    with _staging_directory(".ita-backup-", archive.parent) as work:
        temporary = work.root / "backup.zip"
        files = []
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as output:
            output.comment = _BACKUP_COMMENT
            for item in plan.files:
                _check_cancel(cancelled)
                if item.source is None:
                    output.writestr(item.name, plan.preferences)
                    digest = sha256(plan.preferences).hexdigest()
                else:
                    info = _metadata(item.source, missing=True)
                    if info is None or _identity(info) != item.identity:
                        raise UserDataError("备份文件已变化，请重新预览。")
                    with item.source.open("rb") as reader, output.open(item.name, "w") as writer:
                        if _identity(os.fstat(reader.fileno())) != item.identity:
                            raise UserDataError("备份文件已变化，请重新预览。")
                        digest = _copy(reader, writer, item.size, cancelled=cancelled)
                        if _identity(os.fstat(reader.fileno())) != item.identity:
                            raise UserDataError("备份文件已变化，请重新预览。")
                    if item.expected_sha256 and digest != item.expected_sha256:
                        raise UserDataError("备份清单或已核验的资料已变化，请重新预览。")
                files.append((item.name, item.size, digest))
            output.writestr(_MANIFEST, _backup_manifest(files, plan.strict_projects))
        _check_cancel(cancelled)
        identity = _archive_identity(temporary)
        with temporary.open("rb") as reader, _open_archive(reader, identity) as source:
            actual_files, material_projects = _archive_members(source, cancelled=cancelled)
            marked_projects = tuple(project for project, strict in material_projects if strict)
            if actual_files != tuple(files) or marked_projects != plan.strict_projects:
                raise UserDataError("备份内容不符合已写入的清单。")
            _verify_archive_files(source, files, cancelled=cancelled)
            if _identity(os.fstat(reader.fileno())) != identity:
                raise UserDataError("准备发布的备份已变化，请重试。")
        if _archive_identity(temporary) != identity:
            raise UserDataError("准备发布的备份已变化，请重试。")
        work.publish(temporary, archive, cancelled=cancelled)


def _zip_metadata(archive: ZipFile, name: str, *, max_bytes: int = _MAX_METADATA) -> bytes:
    size_error = _MANIFEST_TOO_LARGE if name == _MANIFEST else "备份清单超过大小上限。"
    if archive.getinfo(name).file_size > max_bytes:
        raise UserDataError(size_error)
    with archive.open(name) as reader:
        raw = reader.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise UserDataError(size_error)
    return raw


def _archive_members(archive: ZipFile, *, aliases: dict[str, str] | None = None,
                     cancelled: Callable[[], bool] | None = None):
    _check_cancel(cancelled)
    infos = archive.infolist()
    if (not 2 <= len(infos) <= _MAX_ENTRIES + 1
            or len({item.filename for item in infos}) != len(infos)
            or any(item.is_dir() or item.flag_bits & 1
                   or stat.S_IFMT(item.external_attr >> 16) not in {0, stat.S_IFREG} for item in infos)
            or _MANIFEST not in archive.namelist()):
        raise UserDataError("备份包含重复、加密或非普通文件条目。")
    manifest = _object(_zip_metadata(archive, _MANIFEST, max_bytes=_MAX_BACKUP_MANIFEST))
    items = manifest.get("files")
    version = manifest.get("schema_version")
    strict_projects = manifest.get("strict_projects", [])
    if (type(version) is not int or version not in {1, 2}
            or set(manifest) != ({"schema_version", "files", "strict_projects"} if version == 2
                                 else {"schema_version", "files"})
            or not isinstance(strict_projects, list) or len(strict_projects) > _MAX_ENTRIES
            or any(not is_portable_project_id(project) for project in strict_projects)
            or len(strict_projects) != len(set(strict_projects)) or (version == 2 and not strict_projects)
            or not isinstance(items, list) or len(items) > _MAX_ENTRIES):
        raise UserDataError("备份版本或清单无效。")
    files = {}
    grouped = {}
    for item in items:
        _check_cancel(cancelled)
        if not isinstance(item, dict) or set(item) != {"name", "size", "sha256"}:
            raise UserDataError("备份清单条目无效。")
        name, size, digest = item["name"], item["size"], item["sha256"]
        path = _archive_relative(name)
        if (name in files or type(size) is not int or not isinstance(digest, str)
                or not _DIGEST.fullmatch(digest)):
            raise UserDataError("备份清单条目无效。")
        if name != _PREFERENCES:
            if len(path.parts) < 4 or path.parts[0] != "projects":
                raise UserDataError("备份包含未知路径。")
            _project_id(path.parts[1])
            grouped.setdefault(path.parts[1], {})[PurePosixPath(*path.parts[2:]).as_posix()] = digest
        files[name] = (size, digest)
    _bounded([(name, size) for name, (size, _) in files.items()])
    if (set(archive.namelist()) != {_MANIFEST, *files}
            or any(archive.getinfo(name).file_size != size for name, (size, _) in files.items())
            or set(strict_projects) - grouped.keys()):
        raise UserDataError("备份内容不符合清单。")
    material_projects = []
    for project, digests in grouped.items():
        # _bounded proved a unique spelling for every archive member and
        # directory prefix. Keep the original manifest and epoch byte-exact.
        by_folded_name = {name.casefold(): name for name in digests}

        def member_name(name, project=project, by_folded_name=by_folded_name):
            canonical = by_folded_name.get(name.casefold(), name)
            if aliases is not None and canonical != name:
                aliases[f"projects/{project}/{name}"] = f"projects/{project}/{canonical}"
            return canonical

        def read(name, *, max_bytes=_MAX_METADATA, project=project):
            return _zip_metadata(archive, f"projects/{project}/{name}", max_bytes=max_bytes)

        strict = project in strict_projects
        if _pack_members(project, digests.__contains__, read,
                         member_name, archive_digests=digests, require_publication=strict,
                         cancelled=cancelled) != digests.keys():
            raise UserDataError("备份包含未声明的项目文件。")
        if strict or _declares_modern_identity(_object(read(member_name(_CONTEXT_MANIFEST)))):
            material_projects.append((project, strict))
    return tuple((name, size, digest) for name, (size, digest) in files.items()), tuple(sorted(material_projects))


def _restore_conflicts(destination: Path, names) -> tuple[Path, ...]:
    info = _metadata(destination, missing=True)
    if info is None:
        return ()
    if not stat.S_ISDIR(info.st_mode):
        return (destination,)
    targets = {destination / _SETTINGS if name == _PREFERENCES else
               destination.joinpath(*PurePosixPath(name).parts[:2]) for name in names}
    return (destination, *(path for path in sorted(targets) if _metadata(path, missing=True) is not None))


@contextmanager
def _open_archive(reader, identity: tuple[int, ...]):
    if _identity(os.fstat(reader.fileno())) != identity:
        raise UserDataError("备份已变化，请重新预览。")
    # CPython's reader loads the whole central directory in its constructor.
    # Check its own end record first so a chosen archive cannot exhaust memory.
    central = _EndRecData(reader)
    if (not central or central[_ECD_ENTRIES_TOTAL] > _MAX_ENTRIES + 1
            or central[_ECD_SIZE] > 16 * 1024**2):
        raise UserDataError("备份目录缺失或超出大小上限。")
    try:
        with ZipFile(reader) as archive:
            yield archive
    except (DeflateError, LZMAError, EOFError) as error:
        # The directory can be intact even if a member fails during decompression.
        raise BadZipFile("Compressed ZIP member could not be read.") from error


def _archive_identity(archive: Path) -> tuple[int, ...]:
    info = _metadata(archive)
    if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES + 32 * _MAX_METADATA:
        raise UserDataError("备份文件类型或大小无效。")
    return _identity(info)


def backup_destination(directory: Path, *, cancelled=None) -> BackupDestination:
    """Recognize this tool's archives in one selected directory without extracting them."""
    if not stat.S_ISDIR(_metadata(directory).st_mode):
        raise UserDataError("请选择本地文件夹。")
    free_bytes = shutil.disk_usage(directory).free
    recognized = []
    omitted = False
    checked = 0
    with os.scandir(directory) as children:
        for child in children:
            _check_cancel(cancelled)
            if not child.name.lower().endswith(".zip") or not child.is_file(follow_symlinks=False):
                continue
            if checked >= 100:
                omitted = True
                break
            checked += 1
            path = Path(child.path)
            try:
                identity = _archive_identity(path)
                with path.open("rb") as reader, _open_archive(reader, identity) as archive:
                    if archive.comment not in (b"", _BACKUP_COMMENT):
                        continue
                    # Old backups predate the comment. Verify the same manifest
                    # shape and declared pack membership used by restore.
                    _archive_members(archive, cancelled=cancelled)
            except (OSError, UserDataError, KeyError, BadZipFile, RuntimeError, NotImplementedError):
                continue
            recognized.append((child.name, identity[0], identity[1]))
    recognized.sort(key=lambda item: (item[2], item[0]), reverse=True)
    return BackupDestination(free_bytes, tuple((name, size) for name, size, _ in recognized), omitted)


def preview_restore(archive: Path, destination: Path, *, cancelled: Callable[[], bool] | None = None) -> RestorePlan:
    """Check the archive declaration and preview collisions before any write."""
    _check_cancel(cancelled)
    _relative(destination.name)
    identity = _archive_identity(archive)
    _metadata(destination.parent)
    try:
        with archive.open("rb") as reader, _open_archive(reader, identity) as source:
            files, material_projects = _archive_members(source, cancelled=cancelled)
    except (BadZipFile, NotImplementedError, RuntimeError, ValueError) as error:
        if isinstance(error, UserDataError):
            raise
        raise UserDataError("无法读取备份 ZIP。") from error
    conflicts = _restore_conflicts(destination, (name for name, _, _ in files))
    return RestorePlan(archive, destination, files, conflicts, identity, material_projects)


def _restored_preferences(raw: bytes) -> str:
    values = _object(raw)
    # Old archives may include the retired cost reminder and research pause.
    for field in ("cloud_usage_confirm_research", "cloud_usage_cost_fen_limit"):
        values.pop(field, None)
    fields = set(_PREFERENCE_FIELDS)
    if not fields.difference(_OPTIONAL_PREFERENCE_FIELDS) <= values.keys() <= fields:
        raise UserDataError("备份包含不受支持的偏好字段。")
    if isinstance(values.get("desktop_color_scheme"), str):
        values["desktop_color_scheme"] = current_desktop_scheme(values["desktop_color_scheme"])
    settings = SettingsStore._validated_settings(values)
    restored = SettingsStore._safe_onboarding_settings()
    # The saved file must be readable before the user imports a project, yet
    # no imported settings may activate a project or a cloud workspace.
    restored.active_project_id = "default"
    restored.cloud_asr_endpoint = ""
    for name in values:
        value = getattr(settings, name)
        if type(value) is not type(values[name]) or value != values[name]:
            raise UserDataError("备份包含不受支持的偏好值。")
        setattr(restored, name, value)
    return yaml.safe_dump(SettingsStore._grouped_settings(restored), allow_unicode=True)


def _verify_archive_files(source: ZipFile, files, destination: Path | None = None, *,
                          cancelled: Callable[[], bool] | None = None) -> None:
    for name, size, expected in files:
        _check_cancel(cancelled)
        if name == _PREFERENCES:
            raw = _zip_metadata(source, name)
            if sha256(raw).hexdigest() != expected:
                raise UserDataError("备份偏好校验失败。")
            settings = _restored_preferences(raw)
            if destination is not None:
                target = destination / _SETTINGS
                target.parent.mkdir()
                target.write_text(settings, encoding="utf-8")
            continue
        with source.open(name) as reader:
            if destination is None:
                digest = _copy(reader, None, size, cancelled=cancelled)
            else:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as writer:
                    digest = _copy(reader, writer, size, cancelled=cancelled)
        if digest != expected:
            raise UserDataError("备份文件校验失败。")


def restore_backup(plan: RestorePlan, *, cancelled: Callable[[], bool] | None = None) -> None:
    """Verify exact bytes in private staging, then publish a new destination."""
    _check_cancel(cancelled)
    if plan.conflicts or _restore_conflicts(plan.destination, (name for name, _, _ in plan.files)):
        raise UserDataError("恢复目标已存在，请选择一个新目录。")
    if _identity(_metadata(plan.archive)) != plan.archive_identity:
        raise UserDataError("备份已变化，请重新预览。")
    with _staging_directory(".ita-restore-", plan.destination.parent) as work:
        staged = work.root / "data"
        staged.mkdir()
        aliases: dict[str, str] = {}
        try:
            with plan.archive.open("rb") as reader, _open_archive(reader, plan.archive_identity) as source:
                if _archive_members(source, aliases=aliases, cancelled=cancelled) != (plan.files, plan.material_projects):
                    raise UserDataError("备份已变化，请重新预览。")
                _verify_archive_files(source, plan.files, staged, cancelled=cancelled)
            # The target filesystem ultimately decides which spellings are
            # aliases. Reopen the exact declarations before publishing.
            for original, canonical in aliases.items():
                _check_cancel(cancelled)
                _require_same_path(staged / original, staged / canonical)
            paths = RuntimePaths(staged, staged / "config", staged / "database", staged / "knowledge",
                                 staged / "models", staged / "reports", staged / "logs", staged / "recordings",
                                 staged / "temp", staged / "projects")
            for project, strict in plan.material_projects:
                _check_cancel(cancelled)
                _verify_archive_pack(paths, project, publication=strict, cancelled=cancelled)
        except (BadZipFile, NotImplementedError, RuntimeError, ValueError) as error:
            if isinstance(error, UserDataError):
                raise
            raise UserDataError("恢复时无法校验备份内容。") from error
        work.publish(staged, plan.destination, cancelled=cancelled)
