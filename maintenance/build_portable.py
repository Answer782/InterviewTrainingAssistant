"""Build a Windows x64 portable application from source and locked dependencies."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = "InterviewAssistantSimplified"
ARCHIVE_NAME = f"{NAME}-windows-x64.zip"
PORTABLE_MARKER = "portable-mode.txt"
MAX_PACKAGE_BYTES = 1_000_000_000
MATH_RENDERER = "src/interview_assistant/answer/tex_svg.js"
MATH_LICENSE = "docs/licenses/mathjax-3.2.2-LICENSE.txt"
RUNTIME_FILES = ("src/interview_assistant/ui/check_mark.png", MATH_RENDERER)
PUBLIC_FILES = (
    "README.md", "LICENSE", "docs/PORTABLE_WINDOWS.md", "docs/LOCAL_PROJECT_PACK.md",
    "docs/PROJECT_PACK_FICTIONAL_EXAMPLE.zip", "docs/preview-desktop.png",
    "docs/privacy.md", "docs/THIRD_PARTY_NOTICES.md", "docs/licenses/tokenizers-0.23.2-LICENSE.txt",
    "docs/licenses/flagembedding-MIT.txt", "docs/licenses/legacy-application-MIT.txt",
    "docs/licenses/qt/GPL-3.0-only.txt", "docs/licenses/qt/LGPL-3.0-only.txt", MATH_LICENSE,
)
QT_MODULES = ("QtCore", "QtGui", "QtWidgets", "QtNetwork", "QtQml", "QtSvg")
QT_DLLS = frozenset(f"qt6{module[2:].lower()}.dll" for module in QT_MODULES)
QT_PLUGINS = (
    "pyside6/plugins/platforms/qwindows.dll",
    "pyside6/plugins/styles/qmodernwindowsstyle.dll",
)
NUMPY_ARRAY_EXTENSION = "numpy/_core/_multiarray_umath.cp311-win_amd64.pyd"
NUMPY_LINALG_EXTENSION = "numpy/linalg/_umath_linalg.cp311-win_amd64.pyd"
# Fixed entry libraries for the locked Qt and NumPy/Python ABI. Their actual
# PE imports determine the matching OpenBLAS and Visual C++ runtime DLLs.
REQUIRED_NATIVE_MEMBERS = frozenset((
    *(f"pyside6/{module.lower()}.pyd" for module in QT_MODULES),
    *(f"pyside6/{dll}" for dll in QT_DLLS),
    *QT_PLUGINS,
    "pyside6/pyside6.abi3.dll", "pyside6/pyside6qml.abi3.dll",
    "shiboken6/shiboken6.abi3.dll", "shiboken6/shiboken.pyd",
    NUMPY_ARRAY_EXTENSION, NUMPY_LINALG_EXTENSION, "numpy/fft/_pocketfft_umath.cp311-win_amd64.pyd",
))
_CRT_DLL_PREFIXES = ("msvcp140", "vcruntime140", "concrt140", "vccorlib140", "vcomp140")
_ROOT_CRT_DLLS = frozenset({"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"})
_OPENBLAS_DLL_PREFIXES = ("libscipy_openblas", "libopenblas")
WRAPPER = '''import multiprocessing
if __name__ == "__main__":
    multiprocessing.freeze_support()
    from interview_assistant.simplified_app import main
    raise SystemExit(main())
'''
VENDORED_NOTICE_PATH = "setuptools-vendored"
NOTICE_CODE_SUFFIXES = {".py", ".pyw", ".pyi", ".pyc", ".pyo", ".dll", ".pyd", ".exe"}
NATIVE_NOTICE = "notices/native-runtime.json"
MAX_NATIVE_NOTICE_BYTES = 1024 * 1024
RETRIEVAL_ASSETS = {
    "semantic/bge-small-zh-v1.5/onnx/model.onnx": "69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a",
    "semantic/bge-small-zh-v1.5/tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "semantic/gte-multilingual-base/model_int8.onnx": "ab2bd164ebd8ca9003dc49a981b611e849b5d326f504c8873ba76e07fa6c0082",
    "semantic/gte-multilingual-base/tokenizer.json": "3a56def25aa40facc030ea8b0b87f3688e4b3c39eb8b45d5702b3a1300fe2a20",
}
SOURCE_LOCK_NAME = "source-lock.json"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_tree_identity(root: Path) -> tuple[str, int]:
    """Return a stable digest for source files used by the portable build.

    Generated caches and archives are excluded so a previous failed build cannot
    silently change the source identity used in a later build.
    """
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and not any(part.casefold() in {".git", "__pycache__"} for part in path.relative_to(root).parts)
        and path.suffix.casefold() not in {".pyc", ".pyo", ".zip"}
    )
    rows = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        rows.append(f"{relative}|{_sha256(path)}|{path.stat().st_size}")
    payload = "\n".join(rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), len(files)


def _source_lock(root: Path) -> dict[str, object]:
    """Build the provenance fields copied into the bundle and archive receipt."""
    tree_sha256, file_count = _source_tree_identity(root)
    build_id = os.environ.get("INTERVIEW_BUILD_ID", "").strip()
    if not build_id:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        build_id = f"local-{stamp}-{tree_sha256[:12]}"
    github_commit = (
        os.environ.get("INTERVIEW_GITHUB_COMMIT", "").strip()
        or os.environ.get("GITHUB_SHA", "").strip()
        or "unavailable"
    )
    return {
        "schema_version": 1,
        "build_id": build_id,
        "source_root": str(root),
        "source_tree_sha256": tree_sha256,
        "source_file_count": file_count,
        "github_repository": os.environ.get(
            "INTERVIEW_GITHUB_REPOSITORY", "https://github.com/Answer782/InterviewTrainingAssistant"
        ),
        "github_commit": github_commit,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "unverified-github-commit" if github_commit == "unavailable" else "locked",
    }


def _is_reparse(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def _copy(source: Path, destination: Path, *, text_notice: bool = False) -> None:
    if any(_is_reparse(part) for part in (source, *source.parents)):
        raise ValueError(f"Reparse point in build input: {source}")
    if text_notice and not _notice_is_text(source):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _keep_bundle_entry(target: str) -> bool:
    name = target.replace("\\", "/").lower()
    basename = name.rpartition("/")[2]
    # Windows supplies API sets and the universal CRT. A DLL found on the
    # build machine's PATH must not become a redistributable input.
    if basename.startswith(("api-ms-win-", "ext-ms-win-")) or basename == "ucrtbase.dll":
        return False
    # QJSEngine executes the local typesetter without a QML scene or Qt Quick.
    if name.startswith("pyside6/qml/"):
        return False
    if name.startswith("pyside6/qt") and name.endswith(".pyd"):
        return name in REQUIRED_NATIVE_MEMBERS
    if basename.startswith("qt6") and basename.endswith(".dll"):
        return basename in QT_DLLS
    if any(part in name for part in ("providers_cuda", "providers_tensorrt", "directml", "cudnn", "cublas")):
        return False
    if name.startswith("pyside6/plugins/"):
        return name in QT_PLUGINS
    # The desktop uses raster Qt Widgets and the Windows platform plugin.
    return name != "pyside6/opengl32sw.dll" and (
        not name.startswith("pyside6/translations/") or basename == "qtbase_zh_cn.qm"
    )


def _spec(stage: Path) -> str:
    return f'''from pathlib import Path
import json
import sys
import PySide6
from PyInstaller.utils.hooks import collect_data_files

stage = Path({str(stage)!r})
sys.path.insert(0, str(stage))
from portable_build_helper import _keep_bundle_entry, QT_MODULES, RUNTIME_FILES
binary_roots = {{Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()}}
qt_root = Path(PySide6.__file__).parent
qt_excludes = ["PySide6." + path.stem for path in qt_root.glob("Qt*.pyd")
               if path.stem not in QT_MODULES]
analysis = Analysis([str(stage / "entry.py")], pathex=[str(stage / "src")],
    binaries=[(str(qt_root / "pyside6qml.abi3.dll"), "PySide6")],
    datas=[(str(stage / "project_registry.json"), "config"), (str(stage / {PORTABLE_MARKER!r}), ".")]
          + [(str(stage / name), Path(name).relative_to("src").parent.as_posix()) for name in RUNTIME_FILES]
          + collect_data_files("soundcard", includes=["mediafoundation.py.h"])
          + collect_data_files("PySide6", includes=["translations/qtbase_zh_CN.qm"])
          + collect_data_files("winrt", includes=["**/_table.pywinrt"]),
    hiddenimports=["PySide6." + module for module in QT_MODULES] +
                  ["soundcard.mediafoundation", "_cffi_backend", "onnxruntime",
                   "tokenizers", "websockets.asyncio.client", "winrt.windows.foundation",
                   "winrt.windows.foundation.collections"],
    excludes=qt_excludes + ["torch", "transformers", "torchaudio", "torchvision", "faster_whisper",
        "ctranslate2", "nvidia", "av", "qasync", "sounddevice", "pyaudio", "pyaudiowpatch", "webrtcvad",
        "onnxruntime.quantization", "onnxruntime.transformers"],
    hookspath=[str(stage / "hooks")], runtime_hooks=[], noarchive=False)

analysis.binaries = [item for item in analysis.binaries if _keep_bundle_entry(item[0])]
analysis.datas = [item for item in analysis.datas if _keep_bundle_entry(item[0])]
for name, source, kind in analysis.binaries:
    if kind in {{"BINARY", "EXTENSION"}} and not any(
        Path(source).resolve().is_relative_to(root) for root in binary_roots
    ):
        raise ValueError(f"Native dependency is outside the Python build environment: {{name}}")
(stage / "collected-inputs.json").write_text(json.dumps(sorted({{
    str(Path(source).resolve()) for _, source, kind in
    (*analysis.pure, *analysis.binaries, *analysis.datas)
    if source and kind in {{"PYMODULE", "BINARY", "EXTENSION", "DATA"}}
}})), encoding="utf-8")
(stage / "collected-native.json").write_text(json.dumps({{
    name.replace("\\\\", "/"): str(Path(source).resolve())
    for name, source, kind in (*analysis.binaries, *analysis.datas)
    if kind in {{"BINARY", "EXTENSION", "DATA"}} and name.lower().endswith((".dll", ".pyd"))
}}), encoding="utf-8")
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name={NAME!r},
          console=False, strip=False, upx=False)
COLLECT(exe, analysis.binaries, analysis.datas, name={NAME!r}, strip=False, upx=False)
'''


def _stage_sources(stage: Path) -> dict[str, str]:
    if __package__:
        from .portable_sources import portable_source, production_sources
    else:
        from portable_sources import portable_source, production_sources

    inventory = {}
    original_hashes = {}
    sources, _ = production_sources(ROOT)
    for module, source in sorted(sources.items()):
        relative = source.relative_to(ROOT)
        destination = stage / relative
        _copy(source, destination)
        original = destination.read_bytes()
        original_hashes[relative] = hashlib.sha256(original).hexdigest()
        staged = portable_source(module, original, sources)
        if staged != original:
            destination.write_bytes(staged)
        inventory[relative.as_posix()] = hashlib.sha256(staged).hexdigest()
    for relative in (*PUBLIC_FILES, *RUNTIME_FILES,
                     "requirements.lock", "maintenance/build_portable.py",
                     "maintenance/build_environment.py",
                     "maintenance/portable_sources.py"):
        _copy(ROOT / relative, stage / relative)
        inventory[relative] = _sha256(stage / relative)
        original_hashes[relative] = inventory[relative]
    if sources != production_sources(ROOT)[0] or any(
        _sha256(ROOT / relative) != digest for relative, digest in original_hashes.items()
    ):
        raise ValueError("Source inputs changed during snapshot; retry with a new output directory")
    (stage / "entry.py").write_text(WRAPPER, encoding="utf-8")
    _copy(stage / "maintenance/build_portable.py", stage / "portable_build_helper.py")
    # The default QtQml hook copies all installed QML plugins and their Qt Quick dependencies.
    # Use the normal binding dependency scan without collecting the QML import tree.
    (stage / "hooks").mkdir()
    (stage / "hooks/hook-PySide6.QtQml.py").write_text(
        "from PyInstaller.utils.hooks.qt import add_qt6_dependencies\n"
        "hiddenimports, binaries, datas = add_qt6_dependencies(__file__)\n", encoding="utf-8",
    )
    (stage / PORTABLE_MARKER).write_bytes(b"1\n")
    (stage / "project_registry.json").write_text(
        '{"schema_version": 1, "formal_projects": []}\n', encoding="utf-8",
    )
    return inventory


def _notice_file(relative: Path) -> bool:
    segments = tuple(part.casefold() for part in relative.parts)
    return ("__pycache__" not in segments and relative.suffix.casefold() not in NOTICE_CODE_SUFFIXES
            and ("licenses" in segments[:-1] or relative.name.upper().startswith((
                "LICENSE", "LICENCE", "COPYING", "NOTICE", "THIRDPARTYNOTICES", "THIRD-PARTY-NOTICES",
                "THIRD_PARTY_NOTICES",
            ))))


def _notice_is_text(path: Path) -> bool:
    payload = path.read_bytes()
    try:
        encoding = "utf-16" if payload.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        text = payload.decode(encoding)
    except UnicodeDecodeError:
        return False
    return bool(text.strip()) and not re.search(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", text)


def _dependency_notices(package: Path, collected: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Associate collected files with top-level and setuptools-vendored metadata."""
    notices = package / "notices"
    paths = set(map(Path, collected))
    runtime_packages, build_packages = {}, {}
    runtime_vendored, build_vendored = {}, {}
    distributions = list(metadata.distributions())
    vendor_roots = {Path(item.locate_file("setuptools/_vendor")).resolve() for item in distributions
                    if (item.metadata["Name"] or "").casefold() == "setuptools"}
    # PyInstaller can add the vendor directory to sys.path. Read the
    # embedded metadata explicitly so both copies have stable provenance.
    for root in sorted(vendor_roots):
        distributions.extend(metadata.distributions(path=[str(root)]))
    seen = {}
    for distribution in sorted(distributions, key=lambda item: item.metadata["Name"] or ""):
        name = distribution.metadata["Name"]
        if not name:
            continue
        location = Path(distribution.locate_file("")).resolve()
        vendored = location in vendor_roots
        key = (vendored, re.sub(r"[-_.]+", "-", name).casefold())
        identity = (location, distribution.version)
        if key in seen:
            if seen[key] != identity:
                raise ValueError(f"Conflicting distribution metadata: {name}")
            continue
        seen[key] = identity
        build_catalog = build_vendored if vendored else build_packages
        build_catalog[name] = distribution.version
        files = [path for path in distribution.files or () if not path.is_absolute() and ".." not in path.parts]
        if key[1] != "pyinstaller" and not any(location / item in paths for item in files):
            continue
        runtime_catalog = runtime_vendored if vendored else runtime_packages
        runtime_catalog[name] = distribution.version
        destination = notices / VENDORED_NOTICE_PATH / name if vendored else notices / name
        for relative in files:
            if _notice_file(relative):
                source = Path(distribution.locate_file(relative))
                if source.is_file():
                    _copy(source, destination / relative, text_notice=True)
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        _copy(python_license, notices / "Python" / "LICENSE.txt")
    notices.mkdir(exist_ok=True)
    (notices / "runtime-dependencies.json").write_text(
        json.dumps(runtime_packages, sort_keys=True, indent=2) + "\n", encoding="utf-8",
    )
    (notices / "runtime-setuptools-vendored-dependencies.json").write_text(
        json.dumps(runtime_vendored, sort_keys=True, indent=2) + "\n", encoding="utf-8",
    )
    return build_packages, build_vendored


def _native_component(name: str) -> str | None:
    normalized = name.lower()
    basename = normalized.rpartition("/")[2]
    if basename.startswith(_CRT_DLL_PREFIXES):
        return "Microsoft Visual C++ runtime"
    if normalized.startswith(("pyside6/", "shiboken6/")) or basename in QT_DLLS or basename in {
        "pyside6.abi3.dll", "pyside6qml.abi3.dll", "shiboken6.abi3.dll",
    }:
        return "Qt, PySide6 and Shiboken"
    return None


def _native_notices(package: Path, collected: dict[str, str]) -> None:
    """Record the exact native Qt and Microsoft runtime files shipped in the ZIP."""
    import pefile

    wheels = [metadata.distribution(name) for name in ("PySide6-Essentials", "shiboken6", "numpy")]
    wheel_files = {}
    for wheel in wheels:
        for relative in wheel.files or ():
            wheel_files[Path(wheel.locate_file(relative)).absolute()] = {
                "distribution": wheel.metadata["Name"], "version": wheel.version,
                "path": relative.as_posix(),
            }
    inventory = {}
    for name, source in sorted(collected.items()):
        component = _native_component(name)
        if component is None:
            continue
        path = package / "_internal" / name
        pe = pefile.PE(str(path), fast_load=True)
        try:
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
            version = None
            version_info = getattr(pe, "VS_FIXEDFILEINFO", ())
            if version_info:
                info = version_info[0]
                version = ".".join(str(part) for part in (
                    info.FileVersionMS >> 16, info.FileVersionMS & 0xFFFF,
                    info.FileVersionLS >> 16, info.FileVersionLS & 0xFFFF,
                ))
        finally:
            pe.close()
        inventory[path.relative_to(package).as_posix()] = {
            "component": component, "sha256": _sha256(path), "file_version": version,
            "wheel": wheel_files.get(Path(source)),
        }
    (package / NATIVE_NOTICE).write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8",
    )


def _pe_imports(archive: ZipFile, member: str) -> set[str]:
    import pefile

    if archive.getinfo(member).file_size > MAX_PACKAGE_BYTES:
        raise ValueError(f"Native runtime member exceeds the package size limit: {member}")
    try:
        with pefile.PE(data=archive.read(member), fast_load=True) as pe:
            if pe.FILE_HEADER.Machine != 0x8664 or pe.OPTIONAL_HEADER.Magic != 0x20B:
                raise ValueError(f"Native runtime member is not a Windows x64 binary: {member}")
            pe.parse_data_directories(directories=[
                pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
            ])
            return {entry.dll.decode("ascii").casefold()
                    for table in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT")
                    for entry in getattr(pe, table, ())}
    except (pefile.PEFormatError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid Windows x64 native runtime member: {member}") from error


def _verify_native_imports(archive: ZipFile, binaries: dict[str, str], executable: str) -> None:
    # The build emits an app-local runtime. The separately staged system-CRT
    # package is formed from this validated build and has its own receipt.
    for name, member in (*binaries.items(), (executable, executable)):
        imports = _pe_imports(archive, member)
        openblas = {dll for dll in imports if dll.startswith(_OPENBLAS_DLL_PREFIXES) and dll.endswith(".dll")}
        if name in {NUMPY_ARRAY_EXTENSION, NUMPY_LINALG_EXTENSION} and not openblas:
            raise ValueError(f"Required NumPy extension has no OpenBLAS import: {name}")
        crt = {dll for dll in imports if dll.startswith(_CRT_DLL_PREFIXES) and dll.endswith(".dll")}
        qt = {dll for dll in imports if dll.startswith(("qt6", "pyside6", "shiboken6")) and dll.endswith(".dll")}
        for dll in sorted(openblas | crt | qt):
            if dll in qt:
                providers = (f"shiboken6/{dll}" if dll.startswith("shiboken6") else f"pyside6/{dll}",)
            elif dll in openblas or "-" in dll:
                # The NumPy wheel adds numpy.libs to DLL resolution. This
                # includes the upstream wheel's renamed CRT when imported.
                providers = (f"numpy.libs/{dll}",)
            elif dll in _ROOT_CRT_DLLS:
                # CPython and the native extensions share these base DLLs
                # at the PyInstaller runtime root, before Qt loads its own.
                providers = (dll,)
            else:
                providers = (dll, f"pyside6/{dll}", f"shiboken6/{dll}")
            if not any(provider in binaries for provider in providers):
                raise ValueError(f"Missing packaged native dependency {dll} imported by {name}")


def _verify_native_archive(archive: ZipFile, package_name: str, *, require_notice: bool) -> None:
    prefix = package_name + "/"
    internal = "_internal/"
    members = archive.namelist()
    if len({member.casefold() for member in members}) != len(members):
        raise ValueError("Duplicate portable archive member")
    expected = {}
    binaries = {}
    for member in members:
        relative = member.removeprefix(prefix)
        name = relative.removeprefix(internal)
        if member.startswith(prefix + internal) and name.casefold().endswith((".dll", ".pyd")):
            binaries[name.casefold()] = member
            if (component := _native_component(name)) is not None:
                expected[relative] = component
    notice = prefix + NATIVE_NOTICE
    if notice not in members:
        if require_notice or expected:
            raise ValueError("Native runtime notice missing from archive")
        return
    if archive.getinfo(notice).file_size > MAX_NATIVE_NOTICE_BYTES:
        raise ValueError("Native runtime notice exceeds the size limit")
    inventory = json.loads(archive.read(notice))
    if not isinstance(inventory, dict) or inventory.keys() != expected.keys():
        raise ValueError("Native runtime notice does not cover the archived runtime members")
    if require_notice:
        executable = f"{prefix}{package_name}.exe"
        if executable not in members:
            raise ValueError("Required portable executable missing from archive")
        if missing := sorted(REQUIRED_NATIVE_MEMBERS - binaries.keys()):
            raise ValueError(f"Required native runtime member missing from archive: {missing[0]}")
    for relative, component in expected.items():
        record = inventory[relative]
        if not isinstance(record, dict) or record.get("component") != component:
            raise ValueError(f"Invalid native runtime notice entry: {relative}")
        with archive.open(prefix + relative) as stream:
            # A ZipExtFile has no usable OS file descriptor. Its bytes are the
            # copy the recipient will actually extract, including any late edit.
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record.get("sha256"):
            raise ValueError(f"Native runtime archive digest mismatch: {relative}")
    if require_notice:
        _verify_native_imports(archive, binaries, executable)


def _publish_archive_files(files: list[tuple[Path, Path]]) -> None:
    attempted = []
    try:
        for source, destination in files:
            attempted.append((source.stat(), destination))
            if sys.platform == "win32":
                # Win32 rename refuses to overwrite an occupied destination.
                source.rename(destination)
            else:
                os.link(source, destination)
    except BaseException as failure:
        cleanup_errors = []
        for identity, destination in reversed(attempted):
            try:
                if os.path.samestat(identity, destination.stat(follow_symlinks=False)):
                    destination.unlink()
            except FileNotFoundError:
                pass
            except OSError as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            raise BaseExceptionGroup("Portable publication and cleanup failed", [failure, *cleanup_errors]) from None
        raise


def _verify_bundled_files(archive: ZipFile, package: str, files: dict[str, str], kind: str) -> None:
    for member, expected in files.items():
        try:
            with archive.open(f"{package}/{member}") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except KeyError as error:
            raise ValueError(f"Bundled {kind} missing from archive: {member}") from error
        if actual != expected:
            raise ValueError(f"Bundled {kind} digest mismatch in archive: {member}")


def _write_archive(
    package: Path, target: Path, *, require_native_notice: bool = False,
    build_receipt: dict[str, object] | None = None,
) -> str:
    if not (package / (NAME + ".exe")).is_file() or not (package / "_internal").is_dir():
        raise ValueError("Portable executable or runtime libraries missing")
    if (package / "user-data").exists():
        raise ValueError("Refusing to archive a package containing mutable user data")
    sources = []
    for source in sorted(package.rglob("*")):
        # A first launch can create this directory during the archive scan.
        if source.relative_to(package).parts[0].casefold() == "user-data":
            raise ValueError("Refusing to archive a package containing mutable user data")
        if _is_reparse(source):
            raise ValueError(f"Reparse point in bundle: {source}")
        if source.is_file():
            sources.append(source)
    if sum(source.stat().st_size for source in sources) > MAX_PACKAGE_BYTES:
        raise ValueError("Portable bundle exceeds the package size limit")
    for source in sources:
        relative = source.relative_to(package)
        parts = tuple(part.casefold() for part in relative.parts)
        suffix = relative.suffix.casefold()
        if "__pycache__" in parts or suffix in {".pyc", ".pyo"}:
            raise ValueError(f"Generated Python cache in portable bundle: {relative.as_posix()}")
        if parts[0] == "notices" and (suffix in NOTICE_CODE_SUFFIXES or not _notice_is_text(source)):
            raise ValueError(f"Non-document notice in portable bundle: {relative.as_posix()}")
    checksum = target.with_suffix(target.suffix + ".sha256")
    with tempfile.TemporaryDirectory(prefix=".portable-publish-", dir=target.parent) as staging:
        staged = Path(staging)
        temporary = staged / target.name
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for source in sources:
                member = ZipInfo(source.relative_to(package.parent).as_posix())
                member.compress_type = ZIP_DEFLATED
                with source.open("rb") as incoming, archive.open(member, "w") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
        with ZipFile(temporary) as archive:
            damaged = archive.testzip()
            if damaged:
                raise ValueError(f"Archive readback failed: {damaged}")
            _verify_native_archive(archive, package.name, require_notice=require_native_notice)
            retrieval = (build_receipt or {}).get("retrieval_assets_sha256", {})
            if not isinstance(retrieval, dict):
                raise ValueError("Invalid bundled retrieval asset inventory")
            _verify_bundled_files(archive, package.name, retrieval, "retrieval asset")
            inputs = (build_receipt or {}).get("inputs_sha256")
            if inputs:
                # A successful PyInstaller analysis does not guarantee that a data file
                # reached the exact path used by Path(__file__).with_name() in the EXE.
                assets = {"_internal/" + name.removeprefix("src/"): inputs[name] for name in RUNTIME_FILES}
                assets[MATH_LICENSE] = inputs[MATH_LICENSE]
                _verify_bundled_files(archive, package.name, assets, "runtime asset")
        digest = _sha256(temporary)
        staged_checksum = staged / checksum.name
        staged_checksum.write_text(f"{digest}  {target.name}\n", encoding="ascii")
        publish = [(staged_checksum, checksum)]
        if build_receipt is not None:
            receipt = staged / "build-receipt.json"
            receipt.write_text(json.dumps({
                **build_receipt, "archive": target.name,
                "archive_bytes": temporary.stat().st_size, "archive_sha256": digest,
            }, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            publish.append((receipt, target.parent / receipt.name))
        # The final ZIP name is the commit marker. A failed sidecar write or
        # an occupied publication name cannot expose an incomplete new ZIP.
        _publish_archive_files([*publish, (temporary, target)])
    return digest


def _check_build_versions(lock: Path) -> dict[str, str]:
    pinned = {
        match[1].lower(): match[2]
        for line in lock.read_text(encoding="utf-8").splitlines()
        if (match := re.match(r"^([\w.-]+)==(\S+)", line))
    }
    if not pinned:
        raise ValueError("No build dependencies pinned in requirements.lock")
    for name, version in pinned.items():
        if metadata.version(name) != version:
            raise ValueError(f"{name} does not match requirements.lock")
    return pinned


def _bundle_retrieval_assets(models: Path, package: Path) -> dict[str, str]:
    inventory = {}
    for relative, expected in RETRIEVAL_ASSETS.items():
        member = "_internal/" + relative
        target = package / member
        _copy(models / relative, target)
        if _sha256(target) != expected:
            raise ValueError(f"Unexpected bundled retrieval asset: {relative}")
        inventory[member] = expected
    return inventory


def build(output: Path, *, retrieval_models: Path | None = None, keep_scratch: bool = False) -> Path:
    """Assemble a fresh distribution from the caller's locked Python environment."""
    if sys.platform != "win32" or platform.machine().upper() not in {"AMD64", "X86_64"}:
        raise RuntimeError("Build on Windows x64 with the Python version in requirements.lock")
    if sys.version_info[:3] != (3, 11, 9) or sys.maxsize <= 2**32:
        raise RuntimeError("Build with 64-bit CPython 3.11.9")
    if __package__:
        from . import build_environment
    else:
        import build_environment

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stage = output / "build-inputs"
    source_lock = _source_lock(ROOT)
    inventory = _stage_sources(stage)
    lock = stage / "requirements.lock"

    def environment_identity() -> dict:
        pinned = _check_build_versions(lock)
        python, sites = build_environment.python_identity(Path(__file__).parent)
        return {"python": python, "hooks": build_environment.hook_providers(),
                "installed_sha256": {name: build_environment.distribution_digest(metadata.distribution(name), sites)
                                     for name in pinned}}

    environment = environment_identity()
    spec = stage / "portable.spec"
    spec.write_text(_spec(stage), encoding="utf-8")
    temp = output / "tmp"
    temp.mkdir()
    cache = output / "pyinstaller-cache"
    work = output / "build"
    analysis_env = {
        **{key: value for key, value in os.environ.items() if not key.upper().startswith("PYTHON")},
        **build_environment.ANALYSIS_PYTHON_ENV,
        "PYINSTALLER_CONFIG_DIR": str(cache),
        "PATH": build_environment.native_search_path(), "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp),
    }
    # PyInstaller and its Analysis children need explicit search and temp
    # roots. Put them in a new interpreter so concurrent calls keep ownership.
    analysis = """import json
import sys
sys.path[:] = json.loads(sys.argv[1])
from PyInstaller.__main__ import run
run(sys.argv[2:])
"""
    subprocess.run([
        sys.executable, "-I", "-B", "-X", "utf8", "-c", analysis,
        json.dumps(environment["python"]["search_paths"]),
        "--noconfirm", "--clean", "--distpath", str(output), "--workpath", str(work), str(spec),
    ], cwd=stage, env=analysis_env, check=True)
    if environment_identity() != environment:
        raise ValueError("Build environment changed during portable collection")
    package = output / NAME
    for relative in (*PUBLIC_FILES, PORTABLE_MARKER):
        _copy(stage / relative, package / relative)
    (package / SOURCE_LOCK_NAME).write_text(
        json.dumps(source_lock, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    retrieval_inventory = _bundle_retrieval_assets(retrieval_models.absolute(), package) if retrieval_models else {}
    collected = json.loads((stage / "collected-inputs.json").read_text(encoding="utf-8"))
    dependencies, vendored_dependencies = _dependency_notices(package, collected)
    native = json.loads((stage / "collected-native.json").read_text(encoding="utf-8"))
    _native_notices(package, native)
    target = output / ARCHIVE_NAME
    _write_archive(package, target, require_native_notice=True, build_receipt={
        **source_lock,
        "python": platform.python_version(), "inputs_sha256": inventory,
        "python_environment_sha256": hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest(),
        "python_site_startup": environment["python"]["site_startup"],
        "build_environment_packages": dependencies,
        "build_environment_setuptools_vendored_packages": vendored_dependencies,
        "retrieval_assets_sha256": retrieval_inventory,
    })
    if not keep_scratch:
        for scratch in (work, temp, cache, stage):
            if not scratch.exists():
                continue
            try:
                shutil.rmtree(scratch)
            except OSError as error:
                print(f"Build scratch could not be fully removed: {scratch}: {error}", file=sys.stderr)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New build output directory")
    parser.add_argument("--retrieval-models", type=Path, help="Local models directory with pinned BGE and GTE assets")
    parser.add_argument("--keep-scratch", action="store_true", help="retain PyInstaller scratch after a successful build")
    args = parser.parse_args()
    print(build(args.output, retrieval_models=args.retrieval_models, keep_scratch=args.keep_scratch))


if __name__ == "__main__":
    main()
