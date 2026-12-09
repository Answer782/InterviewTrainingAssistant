"""Fingerprint the installed Python inputs used by the Windows builders."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import sysconfig
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Never

# PyInstaller uses normal site startup in its Windows Analysis subprocesses.
# Keep the same settings for both builders without suppressing its frozen pathex.
ANALYSIS_PYTHON_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "PYTHONUTF8": "1",
    "SETUPTOOLS_USE_DISTUTILS": "local",
}

_HOOK_PROVIDERS = {
    "numpy": "numpy:_pyinstaller_hooks_dir",
    "pyinstaller-hooks-contrib": "_pyinstaller_hooks_contrib:get_hook_dirs",
    "soundcard": "soundcard.__pyinstaller:get_hook_dirs",
    "winrt-runtime": "winrt.__pyinstaller:get_hook_dirs",
}


def _name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _file_hash(path: Path) -> str:
    before = path.stat(follow_symlinks=False)
    if path.is_symlink() or getattr(before, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Build environment file is a redirection: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat(follow_symlinks=False)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
    ):
        raise ValueError(f"Build environment file changed while reading: {path}")
    return digest


def _digest(rows: list[tuple[str, str]]) -> str:
    return hashlib.sha256(json.dumps(sorted(rows), separators=(",", ":")).encode()).hexdigest()


def _enumeration_error(root: Path, error: OSError) -> ValueError:
    return ValueError(f"Cannot enumerate build environment directory: {error.filename or root}")


def _directory_entries(root: Path) -> list[Path]:
    try:
        return list(root.iterdir())
    except OSError as error:
        raise _enumeration_error(root, error) from error


def _tree_files(root: Path, *, excluded: frozenset[str] = frozenset(),
                missing_ok: bool = False) -> list[Path]:
    def enumeration_failed(error: OSError) -> Never:
        raise _enumeration_error(root, error) from error

    try:
        metadata = root.lstat()
    except FileNotFoundError as error:
        if missing_ok:
            return []
        enumeration_failed(error)
    except OSError as error:
        enumeration_failed(error)
    if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Build environment directory is a redirection: {root}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"Build environment path is not a directory: {root}")
    files = []
    # A stable partial walk would match the post-build digest while omitting inputs.
    for parent, directories, names in os.walk(root, onerror=enumeration_failed):
        directories[:] = [name for name in directories if name not in excluded]
        for directory in (Path(parent) / name for name in directories):
            try:
                entry = directory.lstat()
            except OSError as error:
                enumeration_failed(error)
            if stat.S_ISLNK(entry.st_mode) or getattr(entry, "st_file_attributes", 0) & 0x400:
                raise ValueError(f"Build environment directory is a redirection: {directory}")
        files.extend(Path(parent) / name for name in names)
    return files


def distribution_digest(distribution: metadata.Distribution, site_roots: tuple[Path, ...]) -> str:
    """Read installed bytes. RECORD enumerates inputs but supplies no byte proof."""
    files = distribution.files
    if not files:
        raise ValueError(f"Build dependency has no installed file inventory: {distribution.name}")
    rows = []
    for entry in files:
        if ".." in entry.parts or entry.suffix == ".pyc":
            # Site-package caches are captured once in the full search-root
            # digest. Generated console scripts are outside the import roots.
            continue
        path = Path(distribution.locate_file(entry)).resolve(strict=True)
        if not any(path.is_relative_to(root) for root in site_roots):
            raise ValueError(f"Build dependency file is outside the selected environment: {path}")
        rows.append((str(path), _file_hash(path)))
    if not rows:
        raise ValueError(f"Build dependency has no importable files: {distribution.name}")
    return _digest(rows)


def _site_startup(prefix: Path, site_roots: tuple[Path, ...], search: list[Path]) -> dict:
    """Describe the selected normal site used by PyInstaller's children."""
    if not sys.flags.no_site:
        site = sys.modules.get("site")
        if site is None or site.ENABLE_USER_SITE is not False:
            raise ValueError("Build requires Python with the user site disabled (use -s)")
        if os.environ.get("SETUPTOOLS_USE_DISTUTILS", "local") != "local":
            raise ValueError("Build requires the locked setuptools site startup (use SETUPTOOLS_USE_DISTUTILS=local)")
    if "sitecustomize" in sys.modules or PathFinder.find_spec("sitecustomize", [str(path) for path in search]):
        raise ValueError("Additional site startup module in build environment: sitecustomize")

    startup_files = {}
    # On Windows CPython processes .pth files directly in the prefix too.
    for root in (prefix, *site_roots):
        for path in _directory_entries(root):
            if not path.match("*.pth"):
                continue
            if root not in site_roots or path.name != "distutils-precedence.pth":
                raise ValueError(f"Additional site startup file in build environment: {path.name}")
            startup_files[str(path)] = _file_hash(path)
    return {"user_site_enabled": False, "pth_sha256": startup_files}


def python_identity(source_root: Path) -> tuple[dict, tuple[Path, ...]]:
    base, prefix = Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    site_roots = tuple(sorted({Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")}))
    if not all(root.is_relative_to(prefix) for root in site_roots):
        raise ValueError("Build dependencies must belong to the selected Python environment")
    search = [Path(path).resolve() for path in sys.path]
    entry_roots = {source_root.resolve(), source_root.resolve().parent}
    if search and search[0] in entry_roots:
        search.pop(0)
    stdlib_zip = base / f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    allowed = {base, prefix, stdlib, base / "DLLs", stdlib_zip, *site_roots}
    if any(path not in allowed for path in search):
        raise ValueError("Build requires the selected Python environment without external import paths")
    site_startup = _site_startup(prefix, site_roots, search)
    files = {Path(sys.executable).resolve(), Path(sys._base_executable).resolve()}
    for root in {base, prefix}:
        files.update(path for path in _directory_entries(root)
                     if path.match("python*.dll") or path.match("vcruntime*.dll"))
    for optional in (stdlib_zip, prefix / "pyvenv.cfg"):
        try:
            entry = optional.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(entry.st_mode):
            raise ValueError(f"Build environment path is not a file: {optional}")
        files.add(optional)
    files.update(_tree_files(stdlib, excluded=frozenset({"site-packages"})))
    files.update(_tree_files(base / "DLLs", missing_ok=True))
    # Record unlisted package files and bytecode too. Python can read caches
    # with -B, and wheel RECORDs miss additions to authorized import roots.
    files.update(path for root in site_roots for path in _tree_files(root))
    return {
        "implementation": sys.implementation.name,
        "version": sys.version,
        "abi": sys.implementation.cache_tag,
        "platform": sysconfig.get_platform(),
        "search_paths": [str(path) for path in search],
        "site_startup": site_startup,
        "files_sha256": _digest([(str(path), _file_hash(path)) for path in files]),
    }, site_roots


def add_isolated_site_paths() -> None:
    """Expose the interpreter's own package directory without processing site files."""
    if not (sys.flags.isolated and sys.flags.no_site):
        raise ValueError("Candidate builds require an isolated interpreter without site startup")
    prefix = Path(sys.prefix).resolve()
    paths = [prefix, *(Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib"))]
    if not all(path.is_relative_to(prefix) for path in paths):
        raise ValueError("Build dependencies must belong to the selected Python environment")
    for path in paths:
        if str(path) not in sys.path:
            sys.path.append(str(path))


def hook_providers() -> dict[str, str]:
    """Read hook entry point metadata without importing or invoking providers."""
    providers: dict[str, str] = {}
    for entry in metadata.entry_points(group="pyinstaller40", name="hook-dirs"):
        name = _name(entry.dist.name)
        if name in providers or _HOOK_PROVIDERS.get(name) != entry.value:
            raise ValueError(f"Unrecognized PyInstaller hook provider: {name}")
        providers[name] = entry.value
    return providers


def native_search_path() -> str:
    system = Path(os.environ["SystemRoot"])
    return os.pathsep.join(map(str, (Path(sys.executable).parent, Path(sys.base_prefix), system / "System32", system)))
