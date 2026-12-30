"""Runtime paths. Mutable user data never lives in the source checkout."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

RUNTIME_ROOT_ENV = "INTERVIEW_TRAINING_ASSISTANT_DATA_DIR"
PROJECT_PACK_ROOT_ENV = "INTERVIEW_TRAINING_ASSISTANT_PROJECT_PACK_ROOT"
WINDOWS_DATA_ROOT = Path("D:/InterviewTrainingAssistant/data")
PROJECT_PACK_POINTER_NAME = "project_packs_current.json"
PORTABLE_MARKER_NAME = "portable-mode.txt"
PRIORITY_SOURCE_DIRECTORY = PurePosixPath("source_materials/priority")
MAX_REGISTERED_PROJECTS = 256
_MAX_PROJECT_PACK_POINTER_BYTES = 64 * 1024
_SAFE_PROJECT_PACK_VERSION = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_PROJECT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_LEGACY_PROJECT_IDS = frozenset({"default", "shared"})
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]", re.I)
_MAX_ZIP_MEMBER_NAME_BYTES = (1 << 16) - 1  # ZIP's encoded filename length field.
_MAX_ZIP_MEMBER_COMPONENTS = 512


def is_windows_device_name(component: str) -> bool:
    return _WINDOWS_DEVICE.fullmatch(component.split(".", 1)[0].rstrip(" ")) is not None


def is_portable_project_id(value: object) -> bool:
    return (isinstance(value, str) and _PROJECT_ID.fullmatch(value) is not None
            and value.casefold() not in _LEGACY_PROJECT_IDS and not is_windows_device_name(value))


def portable_relative_path(value: str) -> PurePosixPath:
    """Parse a canonical project or archive member path usable on Windows."""
    if not isinstance(value, str) or not 1 <= len(value) <= 512:
        raise ValueError("Invalid portable relative path")
    return _portable_path(value)


def portable_zip_member_path(value: str) -> PurePosixPath:
    """Parse a portable member name within the bounded restore path budget."""
    if (not isinstance(value, str) or not 1 <= len(value) <= _MAX_ZIP_MEMBER_NAME_BYTES
            or len(value.encode("utf-8")) > _MAX_ZIP_MEMBER_NAME_BYTES
            or value.count("/") >= _MAX_ZIP_MEMBER_COMPONENTS):
        raise ValueError("Invalid portable ZIP member path")
    return _portable_path(value)


def _portable_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (path.is_absolute() or path.as_posix() != value or not path.parts
            or any(part in {".", ".."} or part.endswith((" ", "."))
                   or is_windows_device_name(part)
                   or any(ord(char) < 32 or char in '\\:*?"<>|' for char in part)
                   for part in path.parts)):
        raise ValueError("Invalid portable relative path")
    return path


def priority_source_relative_path(value: object) -> PurePosixPath:
    """Interpret a manifest's portable path relative to the priority directory."""
    if not isinstance(value, str):
        raise ValueError("Invalid priority source path")
    # Older Windows authors serialized Path objects into stored_path. Normalize
    # that spelling before enforcing the same component rules as the archive.
    return portable_relative_path(value.replace("\\", "/"))


class ProjectPackPointerError(ValueError):
    def __init__(self, path: Path, message: str) -> None:
        super().__init__(message)
        self.path = path


def _is_reparse_path(path: Path) -> bool:
    """Reject symlink/reparse components before selecting a pack root.

    The release pointer is user-data metadata, not trusted code.  A pointer
    that resolves through a junction could otherwise make a versioned release
    silently read an unrelated directory.
    """

    try:
        info = path.lstat()
    except OSError:
        return True
    return path.is_symlink() or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(__import__("stat"), "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _resolve_project_pack_root(base: Path, *, portable: bool = False) -> Path:
    """Resolve the atomically selected versioned project-pack directory.

    Before v1.4 promotion there is no pointer and the historical
    ``data/projects`` root remains authoritative.  Once a pointer exists, an
    invalid or missing target fails closed instead of silently falling back to
    legacy packs.
    """

    # A source-level v2.0 candidate must be able to exercise a versioned pack
    # without changing the production pointer used by v1.3.38.  This override
    # is intentionally unavailable to normal releases: it is accepted only
    # from the explicit one-process v2.0 entry point and still has to live
    # below this runtime's immutable ``project_releases`` directory.
    override_raw = "" if portable else os.environ.get(PROJECT_PACK_ROOT_ENV, "").strip()
    if override_raw:
        if os.environ.get("INTERVIEW_V200_DIRECT_RUNTIME") != "1":
            raise ValueError("候选资料包根只能由 v2.0 直启运行时使用。")
        override = Path(override_raw).expanduser()
        if not override.is_absolute() or ".." in override.parts:
            raise ValueError("候选资料包根必须是绝对本地路径。")
        # Validate the user's spelling before resolve erases a junction or
        # in-parent alias. Canonical containment remains a separate check.
        original = Path(override.anchor)
        for part in override.parts[1:]:
            original /= part
            if _is_reparse_path(original):
                raise ValueError("候选资料包路径包含符号链接或重解析点。")
        expected_parent = (base / "project_releases").resolve()
        resolved = override.resolve()
        try:
            relative = resolved.relative_to(expected_parent)
        except ValueError as exc:
            raise ValueError("候选资料包根不在版本化资料目录内。") from exc
        if len(relative.parts) != 2 or relative.parts[1] != "projects":
            raise ValueError("候选资料包根必须指向 project_releases/<版本>/projects。")
        current = expected_parent
        for part in relative.parts:
            current = current / part
            if _is_reparse_path(current):
                raise ValueError("候选资料包路径包含符号链接或重解析点。")
        if not resolved.is_dir():
            raise ValueError("候选资料包根不存在。")
        return resolved

    pointer = base / "config" / PROJECT_PACK_POINTER_NAME
    try:
        size = pointer.lstat().st_size
    except FileNotFoundError:
        legacy = base / "projects"
        # Preserve the historical path when it is absent, but never silently
        # follow a junction/symlink when an old root is present.
        if (legacy.exists() or legacy.is_symlink()) and _is_reparse_path(legacy):
            raise ProjectPackPointerError(pointer, "旧项目资料包根包含符号链接或重解析点。")
        return legacy
    except OSError as exc:
        raise ProjectPackPointerError(pointer, "项目资料包指针无法读取。") from exc
    try:
        return _read_project_pack_pointer(base, pointer, size)
    except ValueError as exc:
        raise ProjectPackPointerError(pointer, str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise ProjectPackPointerError(pointer, "项目资料包指针或目标无法读取。") from exc


def _read_project_pack_pointer(base: Path, pointer: Path, size: int) -> Path:
    if _is_reparse_path(pointer) or size > _MAX_PROJECT_PACK_POINTER_BYTES:
        raise ValueError("项目资料包指针无效或超过大小上限。")
    try:
        with pointer.open("rb") as stream:
            payload = stream.read(_MAX_PROJECT_PACK_POINTER_BYTES + 1)
        if len(payload) > _MAX_PROJECT_PACK_POINTER_BYTES:
            raise ValueError("项目资料包指针超过大小上限。")
        value = json.loads(payload.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("项目资料包指针无法读取。") from exc
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int
            or value["schema_version"] != 1):
        raise ValueError("项目资料包指针 schema 无效。")
    version_value = value.get("version")
    if type(version_value) is not str:
        raise ValueError("项目资料包指针版本无效。")
    version = version_value.strip()
    relative_raw = str(value.get("projects_root") or "").strip().replace("\\", "/")
    if not _SAFE_PROJECT_PACK_VERSION.fullmatch(version):
        raise ValueError("项目资料包指针版本无效。")
    relative = Path(relative_raw)
    if (
        not relative_raw
        or relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) != 3
        or relative.parts[0] != "project_releases"
        or relative.parts[1] != version
        or relative.parts[2] != "projects"
    ):
        raise ValueError("项目资料包指针路径不在版本化资料目录内。")
    target = (base / relative).resolve()
    base_resolved = base.resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("项目资料包指针越出正式数据根。") from exc
    current = base
    for part in relative.parts:
        current = current / part
        if _is_reparse_path(current):
            raise ValueError("项目资料包路径包含符号链接或重解析点。")
    if not target.is_dir():
        raise ValueError("项目资料包指针目标不存在。")
    return target


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    root: Path
    config: Path
    database: Path
    knowledge: Path
    models: Path
    reports: Path
    logs: Path
    recordings: Path
    temp: Path
    projects: Path
    portable: bool = False

    @classmethod
    def default(
        cls, *, portable_root: Path | None = None, projects_root: Path | None = None
    ) -> "RuntimePaths":
        """Resolve mutable data for an installed or explicitly portable entry.

        An absolute ``INTERVIEW_TRAINING_ASSISTANT_DATA_DIR`` takes precedence.
        The frozen portable entry supplies its executable directory, so its
        default moves with the extracted package regardless of the working
        directory. Unmarked entries keep their established defaults.
        Read-only candidate tools can supply their own projects root so the
        active pack pointer and direct-runtime override cannot select it.
        """

        configured = os.environ.get(RUNTIME_ROOT_ENV, "").strip()
        if configured:
            base = Path(configured).expanduser()
            if not base.is_absolute():
                raise ValueError(
                    f"{RUNTIME_ROOT_ENV} 必须是绝对本地路径，不能使用相对路径：{configured}"
                )
        elif portable_root is not None:
            base = portable_root / "user-data"
        elif os.name == "nt" and Path("D:/").is_dir():
            base = WINDOWS_DATA_ROOT
        else:
            base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local")) / "InterviewTrainingAssistant"
        return cls(
            root=base,
            config=base / "config",
            database=base / "database",
            knowledge=base / "knowledge" / "source_files",
            models=base / "models",
            reports=base / "reports",
            logs=base / "logs",
            recordings=base / "recordings",
            temp=base / "temp",
            projects=(
                _resolve_project_pack_root(base, portable=portable_root is not None)
                if projects_root is None else projects_root.resolve()
            ),
            portable=portable_root is not None,
        )

    def ensure(self) -> None:
        """Create ordinary runtime roots without implying recording consent.

        ``recordings`` is deliberately excluded.  That directory is evidence
        that raw audio may exist, so it is created lazily by
        :class:`SessionRecordingWriter` only after the user has enabled
        recording and the first normalized audio frame is actually written.
        """

        for path in (
            self.root,
            self.config,
            self.database,
            self.knowledge,
            self.models,
            self.reports,
            self.logs,
            self.temp,
            self.projects,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def database_file(self) -> Path:
        return self.database / "assistant.sqlite"

    @property
    def settings_file(self) -> Path:
        return self.config / "settings.yaml"

    @property
    def consent_file(self) -> Path:
        return self.config / "consent.yaml"

    @property
    def answer_library_file(self) -> Path:
        return self.config / "answer_library.yaml"

    @property
    def glossary_file(self) -> Path:
        return self.config / "glossary.yaml"

    @property
    def deepseek_key_file(self) -> Path:
        """The DPAPI-protected DeepSeek key, never stored in SQLite."""

        return self.config / "deepseek_api_key.dpapi"

    @property
    def legacy_deepseek_key_file(self) -> Path:
        """Pre-v1.4 plaintext key retained only until verified migration."""

        return self.config / "deepseek_api_key.txt"

    @property
    def mobile_web_token_file(self) -> Path:
        """The persistent LAN-page pairing token.

        The token is deliberately separate from YAML settings: it is an
        access credential used in a browser URL, not an application option.
        The mobile web server keeps it stable across normal application
        restarts and exposes an explicit rotation action when the user wants
        to revoke a copied URL.
        """

        return self.config / "mobile_web_token.txt"

    @property
    def mobile_viewer_token_file(self) -> Path:
        """The DPAPI-protected token for the read-only answer phone.

        The legacy ``mobile_web_token.txt`` remains the compatibility token
        for the ordinary one-phone page.  Dual-phone mode deliberately keeps
        its role credentials in separate files so a controller URL can never
        be mistaken for a viewer URL during a restart or token rotation.
        """

        return self.config / "mobile_viewer_token.txt"

    @property
    def mobile_controller_token_file(self) -> Path:
        """The DPAPI-protected token for the four-button remote phone."""

        return self.config / "mobile_controller_token.txt"

    @property
    def mobile_role_pair_file(self) -> Path:
        """One protected record for both credentials after a local rotation."""

        return self.config / "mobile_role_pair.dpapi"

    @property
    def restart_state_file(self) -> Path:
        """One-shot local metadata used to resume an explicit app restart."""

        return self.config / "restart_state.json"

    @property
    def telemetry_dir(self) -> Path:
        """Local diagnostics directory, separate from user-facing logs."""

        return self.root / "telemetry"

    @property
    def diagnostic_events_dir(self) -> Path:
        """Shared across processes using this runtime, with one global quota."""

        return self.telemetry_dir / "events"

    @property
    def qwen_runtime_telemetry_file(self) -> Path:
        """Safe Qwen runtime metrics; never contains audio or transcript text."""

        return self.telemetry_dir / "qwen_runtime.jsonl"

    @property
    def application_runtime_telemetry_file(self) -> Path:
        """Safe non-Qwen startup/lifecycle diagnostics for one local runtime."""

        return self.telemetry_dir / "application_runtime.jsonl"

    @property
    def startup_history_file(self) -> Path:
        """Bounded local timing samples used only for truthful startup ETA."""

        return self.telemetry_dir / "startup_history.json"

    def project_root(self, project_id: str) -> Path:
        if type(project_id) is not str:
            raise ValueError("项目 ID 必须是文本。")
        safe_id = "".join(character for character in project_id if character.isalnum() or character in "-_")
        if (not safe_id or project_id != safe_id or len(safe_id) > 128
                or is_windows_device_name(safe_id)
                or (safe_id.casefold() in _LEGACY_PROJECT_IDS and safe_id not in _LEGACY_PROJECT_IDS)):
            raise ValueError("项目 ID 必须完整有效，不能通过删去字符映射到另一个项目。")
        return self.projects / safe_id

    def project_config_file(self, project_id: str, filename: str) -> Path:
        relative = portable_relative_path(filename.replace("\\", "/") if isinstance(filename, str) else filename)
        if len(relative.parts) != 1:
            raise ValueError("项目配置文件名必须是单个相对文件名。")
        return self.project_root(project_id) / "config" / relative.name

    def project_answer_library_file(self, project_id: str) -> Path:
        """Return the local answer-library path owned by one interview project."""

        return self.project_config_file(project_id, "answer_library.yaml")

    def project_glossary_file(self, project_id: str) -> Path:
        """Return the local, user-editable ASR glossary path for one project.

        The shared seed is copied here only when this file does not exist. A
        project's later edits remain isolated from other interviews and from
        the repository's anonymous default vocabulary.
        """

        return self.project_config_file(project_id, "glossary.yaml")

    def project_source_root(self, project_id: str) -> Path:
        return self.project_root(project_id) / "knowledge" / "source_files"
