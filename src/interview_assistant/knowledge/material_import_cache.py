"""Identify abandoned material import scratch and remove an approved snapshot."""

from __future__ import annotations

import ctypes
import os
import re
import stat
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path

from .passage_index import IMPORTED_PASSAGE_INDEX, MAX_INDEX_BYTES

IMPORT_PREFIX = ".import-owned-"
IMPORT_MARKER = ".ita-import-owner"
MATERIAL_BUCKETS = frozenset({"config", "knowledge", "source_materials"})
MATERIAL_LOCAL_ONLY_NAMES = frozenset({
    "settings.yaml", "consent.yaml", "deepseek_api_key.txt", "cloud_asr_api_key.txt",
    "mobile_web_token.txt", "mobile_viewer_token.txt", "mobile_controller_token.txt",
})
MAX_COPY_ENTRIES = 4096
MAX_COPY_BYTES = 512 * 1024**2
_IMPORT_NAME = re.compile(r"\.import-(?:owned-)?[a-z0-9_]{8}\Z")
_OWNED_NAME = re.compile(r"\.import-owned-[a-z0-9_]{8}\Z")
_MAX_ENTRIES = MAX_COPY_ENTRIES + 5  # The source copy, scratch structure and derived index.
_MAX_BYTES = MAX_COPY_BYTES + MAX_INDEX_BYTES + 512


class ImportCacheError(ValueError):
    """A user-facing reason why an import cache cannot be removed."""


class ImportCacheCloseError(ImportCacheError):
    """An original Windows handle acquisition or release could not be confirmed."""

    def __init__(self, unconfirmed_count, directory_removed=None, *, primary=None,
                 acquisition_unconfirmed=False):
        self.unconfirmed_count = unconfirmed_count
        self.directory_removed = directory_removed
        self.acquisition_unconfirmed = acquisition_unconfirmed
        message = "原生句柄的获取结果未确认。" if acquisition_unconfirmed else ""
        if unconfirmed_count:
            message += f"有 {unconfirmed_count} 个原生句柄的释放未确认。"
        if directory_removed is True:
            message += "目录已确认移除。"
        elif directory_removed is False:
            message += "目录仍存在。"
        if isinstance(primary, ImportCacheError) and not isinstance(primary, ImportCacheCloseError):
            message = f"{primary}{message}"
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class _Entry:
    path: Path
    directory: bool
    identity: tuple[int, int, int, int, int]
    read_only: bool


@dataclass(frozen=True, slots=True)
class ImportCache:
    path: Path
    files: int
    size: int
    _entries: tuple[_Entry, ...] = field(repr=False)


class _WindowsIdentity(ctypes.Structure):
    _fields_ = (("volume", ctypes.c_uint64), ("number", ctypes.c_ubyte * 16))


class _WindowsRename(ctypes.Structure):
    _fields_ = (("flags", wintypes.DWORD), ("root", wintypes.HANDLE),
                ("name_bytes", wintypes.DWORD), ("name", wintypes.WCHAR * 1))


def is_import_cache_name(name: str) -> bool:
    return _IMPORT_NAME.fullmatch(name) is not None


def is_owned_import_name(name: str) -> bool:
    return _OWNED_NAME.fullmatch(name) is not None


def is_material_bucket(path: Path) -> bool:
    """Recognize a physical top-level directory by its canonical identity."""
    canonical = path.name.casefold()
    if canonical not in MATERIAL_BUCKETS:
        return False
    if path.name == canonical:
        return True
    try:
        actual = path.lstat()
        declared = path.with_name(canonical).lstat()
    except FileNotFoundError:
        return False
    return bool(actual.st_ino and os.path.samestat(actual, declared))


def owner_marker(path: Path, info: os.stat_result) -> bytes:
    """Bind the marker to the actual scratch directory made by the importer."""
    return f"ita-material-import-v1\n{path.parent.name}/{path.name}\n{info.st_dev}:{info.st_ino}\n".encode("ascii")


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _entry(path: Path) -> _Entry:
    info = path.lstat()
    directory = stat.S_ISDIR(info.st_mode)
    attributes = getattr(info, "st_file_attributes", 0)
    if (attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (directory or stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
        raise ImportCacheError("缓存含链接或特殊文件，请保留该项。")
    return _Entry(path, directory, _identity(info), bool(attributes & stat.FILE_ATTRIBUTE_READONLY))


def inspect_import_cache(path: Path) -> ImportCache:
    """Read bounded scratch metadata without reading any copied materials."""
    if not path.is_absolute() or ".." in path.parts or str(path).startswith("\\\\"):
        raise ImportCacheError("缓存路径不在本地资料目录内。")
    for part in reversed(path.parents):
        if not _entry(part).directory:
            raise ImportCacheError("缓存路径不在本地资料目录内。")
    if not is_owned_import_name(path.name) or not _entry(path).directory:
        raise ImportCacheError("该目录没有应用导入缓存的标记。")
    marker = path / IMPORT_MARKER
    expected = owner_marker(path, path.lstat())
    original = _entry(marker)
    if original.directory or original.identity[2] != len(expected):
        raise ImportCacheError("该目录没有有效的应用导入缓存标记。")
    with marker.open("rb") as stream:
        if (_identity(os.fstat(stream.fileno())) != original.identity
                or stream.read(len(expected) + 1) != expected or _entry(marker) != original):
            raise ImportCacheError("该目录没有有效的应用导入缓存标记。")

    plan = _scan_import_workspace(path)
    if original not in plan._entries:
        raise ImportCacheError("缓存发生变化，请重新预览。")
    return plan


def _scan_import_workspace(path: Path) -> ImportCache:
    marker = path / IMPORT_MARKER
    entries = []
    pending = [path]
    names = set()
    copied_project = path / "candidate" / path.parent.name
    files = size = 0
    while pending:
        current = pending.pop()
        if (str(current).casefold() in names or current.name.endswith((".", " "))
                or current.is_reserved() or any(char in ':*?"<>|' for char in current.name)):
            raise ImportCacheError("缓存包含无法安全定位的路径。")
        names.add(str(current).casefold())
        entry = _entry(current)
        if current in {path, copied_project.parent, copied_project}:
            expected_kind = entry.directory
        elif current.is_relative_to(copied_project):
            relative = current.relative_to(copied_project).parts
            # A parent is validated before any of its children are queued.
            expected_kind = len(relative) > 1 or (entry.directory and is_material_bucket(current))
        else:
            expected_kind = current in {marker, copied_project.parent / IMPORTED_PASSAGE_INDEX} and not entry.directory
            if current.name == IMPORTED_PASSAGE_INDEX and entry.identity[2] > MAX_INDEX_BYTES:
                expected_kind = False
        if not expected_kind:
            raise ImportCacheError("缓存含不属于导入副本的文件，请保留该项。")
        entries.append(entry)
        if entry.directory:
            with os.scandir(current) as children:
                for child in children:
                    if len(entries) + len(pending) >= _MAX_ENTRIES:
                        raise ImportCacheError("缓存超过可清理的项目数量。")
                    pending.append(Path(child.path))
        else:
            files += 1
            size += entry.identity[2]
            if size > _MAX_BYTES or entry.read_only:
                raise ImportCacheError("缓存超出清理上限或包含只读文件。")
    return ImportCache(path, files, size, tuple(sorted(entries, key=lambda row: row.path)))


@contextmanager
def _windows_handles(path: Path, entries: tuple[_Entry, ...], *, observe_removal: bool = False,
                     pin_ancestors: bool = False):
    """Pin ancestors and open every approved object before removing any file."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    close = api.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    get_info = api.GetFileInformationByHandleEx
    get_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    get_info.restype = wintypes.BOOL
    held = {}
    unconfirmed = 0
    opening_path = None
    invalid_handle = wintypes.HANDLE(-1).value

    def observe_open(handle, _function, _arguments):
        nonlocal opening_path
        # Keep the exact result before the native call returns to the caller.
        # If result delivery is interrupted before this point, no handle
        # number is safe to close.
        if handle == invalid_handle:
            opening_path = None
        elif type(handle) is int and handle > 0:
            held[opening_path] = handle
            opening_path = None
        return handle

    create.errcheck = observe_open

    def close_owned(path: Path) -> None:
        nonlocal unconfirmed
        # After a native close attempt the same number can belong to another
        # object. Keep uncertainty separate from the handles still owned.
        unconfirmed += 1
        handle = held.pop(path)
        if not close(handle):
            raise ImportCacheCloseError(1)
        unconfirmed -= 1

    def pin(entry: _Entry, *, delete: bool):
        nonlocal opening_path
        def same_entry():
            current = _entry(entry.path)
            if delete:
                return current == entry
            # Ancestors are pinned by identity. An independent write to a
            # sibling can change directory metadata without replacing it.
            return current.directory and current.identity[:2] == entry.identity[:2]

        if not same_entry():
            raise ImportCacheError("缓存发生变化，请重新预览。")
        # OPEN_REPARSE_POINT avoids following leaf links. FILE_LIST_DIRECTORY
        # makes Windows enforce the no-delete sharing mode for a repair's ancestors.
        flags = 0x00200000 | (0x02000000 if entry.directory else 0)
        native_path = str(entry.path)
        opening_path = entry.path
        access = 0x00010000 if delete else (0x00000001 if pin_ancestors else 0)
        create(native_path, access, 3 if entry.directory else 0, None, 3, flags, None)
        handle = held.get(entry.path)
        if handle is None:
            raise ImportCacheError("缓存正在使用或无法访问，请重新预览。")
        info = _WindowsIdentity()
        device, inode = entry.identity[:2]
        if (not get_info(handle, 18, ctypes.byref(info), ctypes.sizeof(info))
                or int.from_bytes(info.number, "little") != inode
                or (info.volume & 0xFFFFFFFF) != (device & 0xFFFFFFFF) or not same_entry()):
            raise ImportCacheError("缓存发生变化，请重新预览。")

    primary = None
    try:
        for parent in reversed(path.parents):
            pin(_entry(parent), delete=False)
        for entry in entries:
            pin(entry, delete=True)
        if any(_entry(entry.path) != entry for entry in entries if entry.directory):
            raise ImportCacheError("缓存发生变化，请重新预览。")
        yield api, held, close_owned
    except BaseException as exc:
        primary = exc
        raise
    finally:
        acquisition_unconfirmed = opening_path is not None and opening_path not in held
        cleanup_error = None
        for held_path in reversed(tuple(held)):
            try:
                close_owned(held_path)
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        if unconfirmed or acquisition_unconfirmed:
            directory_removed = None
            if observe_removal:
                try:
                    path.lstat()
                except FileNotFoundError:
                    directory_removed = True
                except OSError:
                    pass  # A pending disposition can still block observation.
                else:
                    directory_removed = False
            error = ImportCacheCloseError(unconfirmed, directory_removed, primary=primary,
                                          acquisition_unconfirmed=acquisition_unconfirmed)
            first = primary if primary is not None else cleanup_error
            if first is not None and not isinstance(first, Exception):
                first.add_note(str(error))
                if primary is None:
                    raise first
            else:
                raise error from first


def remove_import_cache(plan: ImportCache) -> None:
    """Revalidate the preview and delete only its exact objects, by handle."""
    if os.name != "nt" or inspect_import_cache(plan.path) != plan:
        raise ImportCacheError("缓存已变化，请重新预览。")
    marker = plan.path / IMPORT_MARKER
    _remove_windows_tree(plan.path, plan._entries, marker=marker)


def _remove_windows_tree(root: Path, entries: tuple[_Entry, ...], *, marker: Path | None = None):
    with _windows_handles(root, entries, observe_removal=True) as (api, held, close_owned):
        disposition = api.SetFileInformationByHandle
        disposition.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
        disposition.restype = wintypes.BOOL
        delete = wintypes.BOOL(True)
        # Keep the identity marker until the last ordinary child is closed.
        children = [entry.path for entry in reversed(entries) if entry.path not in {root, marker}]
        if marker is not None:
            children.append(marker)
        for path in (*children, root):
            if not disposition(held[path], 4, ctypes.byref(delete), ctypes.sizeof(delete)):
                if path == root and marker is not None:
                    raise ImportCacheError("缓存内容已处理，但剩余目录未能移除，无法再次自动清理。")
                raise ImportCacheError("未能清理整个缓存，请重新预览剩余项。")
            close_owned(path)
    if root.exists():
        raise ImportCacheError("缓存目录仍存在，无法确认已完全清理。")


def remove_read_only_import_file(path: Path, identity: os.stat_result) -> None:
    """Remove the original Windows staging file without changing its attributes."""
    try:
        entry = _entry(path)
        if entry.directory or entry.identity[:2] != (identity.st_dev, identity.st_ino):
            raise ImportCacheError("资料导入暂存文件身份已变化。")
        with _windows_handles(path, (entry,)) as (api, held, _close):
            disposition = api.SetFileInformationByHandle
            disposition.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
            disposition.restype = wintypes.BOOL
            # FILE_DISPOSITION_DELETE | FILE_DISPOSITION_IGNORE_READONLY_ATTRIBUTE.
            flags = wintypes.DWORD(0x11)
            if not disposition(held[path], 21, ctypes.byref(flags), ctypes.sizeof(flags)):
                raise ctypes.WinError(ctypes.get_last_error())
    except ImportCacheError as error:
        raise OSError(str(error)) from error


def available_import_cache(plan: ImportCache) -> None:
    """Test the same occupation and identity boundaries without deleting."""
    with _windows_handles(plan.path, plan._entries):
        pass


def _rename_owned_file(api, handle, destination: Path) -> None:
    rename = api.SetFileInformationByHandle
    rename.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    rename.restype = wintypes.BOOL
    name = str(destination).encode("utf-16-le")
    length = _WindowsRename.name.offset + len(name)
    buffer = ctypes.create_string_buffer(max(ctypes.sizeof(_WindowsRename), length + 2))
    request = _WindowsRename.from_buffer(buffer)
    request.name_bytes = len(name)
    ctypes.memmove(ctypes.addressof(buffer) + _WindowsRename.name.offset, name, len(name))
    # FileRenameInfo with zero flags fails if the destination is occupied.
    if not rename(handle, 3, buffer, length):
        raise ctypes.WinError(ctypes.get_last_error())


def restore_staged_index(source: Path, target: Path, preserved: Path, *, prove, check_cancelled, installed) -> None:
    """Keep the damaged bytes and install the verified index using owned handles."""
    with _windows_handles(target, (), pin_ancestors=True):
        new_index = _entry(source)
        try:
            previous = (_entry(target),)
        except FileNotFoundError:
            previous = ()
        if any(entry.directory for entry in (new_index, *previous)):
            raise ImportCacheError("待试用版索引的路径不是普通文件。")
        prove()
        with (_windows_handles(source, (new_index,), pin_ancestors=True) as (source_api, source_handles, _),
              _windows_handles(target, previous) as (target_api, target_handles, _)):
            check_cancelled()
            if previous:
                _rename_owned_file(target_api, target_handles[target], preserved)
            # After moving the old index the same attempt owns the install.
            _rename_owned_file(source_api, source_handles[source], target)
            installed()


def version_directory_identity(path: Path) -> tuple[int, int, int] | None:
    """Read a canonical directory identity, allowing only verified absence."""
    if not path.is_absolute() or ".." in path.parts or str(path).startswith("\\\\"):
        raise ImportCacheError("版本目录不在本地资料目录内。")
    for directory in (*reversed(path.parents), path):
        try:
            info = directory.lstat()
        except FileNotFoundError:
            return None
        if (not stat.S_ISDIR(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ImportCacheError("版本目录包含联接、链接或特殊文件。")
    if path.resolve(strict=True) != path or not info.st_ino:
        raise ImportCacheError("无法确认版本目录的身份。")
    # Directory mtime changes during a partial deletion. Windows creation time
    # remains stable and supplements the file ID across retries.
    birth = getattr(info, "st_birthtime_ns", info.st_ctime_ns if os.name == "nt" else 0)
    return info.st_dev, info.st_ino, birth


def remove_import_workspace(path: Path, expected: tuple[int, int, int]) -> None:
    """Reclaim this operation's original scratch, even before its marker is ready."""
    actual = version_directory_identity(path)
    if actual is None:
        return
    if not is_owned_import_name(path.name) or actual != expected:
        raise ImportCacheError("导入暂存目录身份已变化，无法确认清理。")
    entries = _scan_import_workspace(path)._entries
    if version_directory_identity(path) != expected:
        raise ImportCacheError("导入暂存目录身份已变化，无法确认清理。")
    if os.name == "nt":
        marker = path / IMPORT_MARKER
        _remove_windows_tree(path, entries, marker=marker if any(row.path == marker for row in entries) else None)
    else:
        _remove_posix_import_workspace(path, entries)
    if version_directory_identity(path) is not None:
        raise ImportCacheError("导入暂存目录仍存在，无法确认已完全清理。")


def _remove_posix_import_workspace(path: Path, entries: tuple[_Entry, ...]) -> None:
    """Use descriptor-relative removal without one live handle per nesting level."""
    directories = {row.path: row.identity[:2] for row in entries if row.directory}
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    anchor = os.open(path.parent, flags)
    try:
        for entry in reversed(entries):
            parent = path.parent
            descriptor = os.dup(anchor)
            try:
                for part in entry.path.parent.relative_to(path.parent).parts:
                    child = os.open(part, flags, dir_fd=descriptor)
                    os.close(descriptor)
                    descriptor = child
                    parent /= part
                    if _identity(os.fstat(descriptor))[:2] != directories[parent]:
                        raise ImportCacheError("导入暂存目录身份已变化，无法确认清理。")
                info = os.stat(entry.path.name, dir_fd=descriptor, follow_symlinks=False)
                # Removing children changes their original parent metadata.
                identity = _identity(info)
                unchanged = (stat.S_ISDIR(info.st_mode) and identity[:2] == entry.identity[:2]
                             if entry.directory else
                             stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and identity == entry.identity)
                if not unchanged:
                    raise ImportCacheError("导入暂存目录成员身份已变化，无法确认清理。")
                if entry.directory:
                    os.rmdir(entry.path.name, dir_fd=descriptor)
                else:
                    os.unlink(entry.path.name, dir_fd=descriptor)
            finally:
                os.close(descriptor)
    finally:
        os.close(anchor)


def remove_version_directory(path: Path, project_id: str, expected: tuple[int, int, int] | None) -> None:
    """Remove an unreferenced digest directory with the original identity."""
    actual = version_directory_identity(path)
    if actual is None:
        return
    if actual != expected:
        raise ImportCacheError("版本目录身份已变化，无法确认清理。")
    project = path / project_id
    pending = [path]
    entries = []
    names = set()
    while pending:
        current = pending.pop()
        name = str(current).casefold()
        if name in names:
            raise ImportCacheError("版本目录含大小写冲突的路径。")
        names.add(name)
        entry = _entry(current)
        if current in {path, project}:
            expected_kind = entry.directory
        elif current.is_relative_to(project):
            relative = current.relative_to(project).parts
            expected_kind = len(relative) > 1 or (entry.directory and is_material_bucket(current))
        elif current == path / IMPORTED_PASSAGE_INDEX:
            expected_kind = not entry.directory and entry.identity[2] <= MAX_INDEX_BYTES
        else:
            expected_kind = False
        if not expected_kind:
            raise ImportCacheError("版本目录含不属于资料包的文件。")
        entries.append(entry)
        if entry.directory:
            with os.scandir(current) as children:
                for child in children:
                    if len(entries) + len(pending) >= _MAX_ENTRIES:
                        raise ImportCacheError("版本目录超过可清理项数。")
                    pending.append(Path(child.path))
    if version_directory_identity(path) != expected:
        raise ImportCacheError("版本目录身份已变化，无法确认清理。")
    scanned_entries = tuple(sorted(entries, key=lambda entry: entry.path))
    if os.name == "nt":
        _remove_windows_tree(path, scanned_entries)
    else:
        _remove_posix_import_workspace(path, scanned_entries)
    if version_directory_identity(path) is not None:
        raise ImportCacheError("版本目录仍存在，无法确认清理。")
