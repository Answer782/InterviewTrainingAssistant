"""Portable first launch and archive boundaries without opening a real window."""

import json
import os
from hashlib import sha256
from pathlib import Path
from struct import pack_into
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from interview_assistant.paths import RUNTIME_ROOT_ENV, RuntimePaths
from maintenance import build_portable


@pytest.mark.parametrize("name, kept", (
    ("Qt6Gui.dll", True),
    ("Qt6Quick.dll", False),
    ("PySide6\\QtWidgets.pyd", True),
    ("PySide6\\plugins\\platforms\\qwindows.dll", True),
    ("PySide6/plugins/styles/qmodernwindowsstyle.dll", True),
    ("PySide6/plugins/platforms/qoffscreen.dll", False),
    ("PySide6/plugins/platforms/qdirect2d.dll", False),
    ("PySide6/opengl32sw.dll", False),
    ("MSVCP140_2.dll", True),
    ("numpy.libs/msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll", True),
    ("ucrtbase.dll", False),
))
def test_portable_keeps_native_runtime_dependencies_and_desktop_plugins(name, kept):
    assert build_portable._keep_bundle_entry(name) is kept


def test_portable_archive_excludes_user_data_and_verifies_readback(tmp_path):
    package = tmp_path / build_portable.NAME
    internal = package / "_internal"
    internal.mkdir(parents=True)
    exe = package / (build_portable.NAME + ".exe")
    exe.write_bytes(b"simulated executable")
    (package / build_portable.PORTABLE_MARKER).write_bytes(b"1\n")
    (internal / "simulated.dll").write_bytes(b"simulated library")

    archive_path = tmp_path / build_portable.ARCHIVE_NAME
    runtime = package / "user-data"
    runtime.mkdir()
    with pytest.raises(ValueError, match="mutable user data"):
        build_portable._write_archive(package, archive_path)
    assert not archive_path.exists()
    runtime.rmdir()

    digest = build_portable._write_archive(package, archive_path)
    assert digest == sha256(archive_path.read_bytes()).hexdigest()
    assert archive_path.with_suffix(".zip.sha256").read_text(encoding="ascii").split() == [digest, archive_path.name]
    unpacked = tmp_path / "解压 中文 空格"
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        archive.extractall(unpacked)
        assert sorted(archive.namelist()) == [
            f"{package.name}/{exe.name}", f"{package.name}/_internal/simulated.dll",
            f"{package.name}/{build_portable.PORTABLE_MARKER}",
        ]
    assert (unpacked / package.name / exe.name).read_bytes() == exe.read_bytes()


def test_portable_bundles_only_verified_public_retrieval_assets(tmp_path, monkeypatch):
    models = tmp_path / "private-models"
    package = _portable_fixture(tmp_path)
    relative = "semantic/model/tokenizer.json"
    asset = models / relative
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"verified tokenizer")
    (asset.parent / "private-index.npz").write_bytes(b"private")
    expected = sha256(asset.read_bytes()).hexdigest()
    monkeypatch.setattr(build_portable, "RETRIEVAL_ASSETS", {relative: expected})

    assert build_portable._bundle_retrieval_assets(models, package) == {"_internal/" + relative: expected}
    assert (package / "_internal" / relative).read_bytes() == asset.read_bytes()
    assert not list(package.rglob("*.npz"))

    asset.write_bytes(b"different tokenizer")
    with pytest.raises(ValueError, match="Unexpected bundled retrieval asset"):
        build_portable._bundle_retrieval_assets(models, package)


def _portable_fixture(tmp_path):
    package = tmp_path / build_portable.NAME
    (package / "_internal").mkdir(parents=True)
    (package / f"{build_portable.NAME}.exe").write_bytes(_x64_header())
    return package


def _x64_header(imports=(), *, delay_imports=()):
    """A synthetic PE header and import tables read by pefile. Never executed."""
    payload = bytearray(4096)
    payload[:2] = b"MZ"
    pack_into("<I", payload, 60, 64)
    payload[64:68] = b"PE\0\0"
    pack_into("<HHIIIHH", payload, 68, 0x8664, 0, 0, 0, 0, 240, 0x0022)
    optional = 88
    pack_into("<H", payload, optional, 0x20B)
    pack_into("<Q", payload, optional + 24, 0x140000000)
    pack_into("<II", payload, optional + 32, 4096, 512)
    pack_into("<II", payload, optional + 56, 4096, 512)
    pack_into("<I", payload, optional + 108, 16)
    for dlls, directory, table, data, width in (
        (imports, 1, 512, 1536, 20),
        (delay_imports, 13, 896, 2816, 32),
    ):
        if dlls:
            pack_into("<II", payload, optional + 112 + directory * 8, table, (len(dlls) + 1) * width)
        for index, dll in enumerate(dlls):
            name = data + index * 192
            thunk, hint = name + 96, name + 128
            encoded = dll.encode("ascii")
            payload[name:name + len(encoded)] = encoded
            pack_into("<QQ", payload, thunk, hint, 0)
            payload[hint + 2:hint + 5] = b"fn\0"
            if directory == 1:
                pack_into("<IIIII", payload, table + index * width, thunk, 0, 0, name, thunk)
            else:
                pack_into("<IIIIIIII", payload, table + index * width, 1, name, 0, thunk, thunk, 0, 0, 0)
    return bytes(payload)


_OPENBLAS_NAME = "libscipy_openblas64_-63c857e738469261263c764a36be9436.dll"
_NUMPY_CRT_ALIAS = "msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll"


def _portable_native_members(*, aliased_crt=False):
    members = dict.fromkeys(build_portable.REQUIRED_NATIVE_MEMBERS, _x64_header())
    crt = _NUMPY_CRT_ALIAS if aliased_crt else "msvcp140.dll"
    members.update({
        build_portable.NUMPY_ARRAY_EXTENSION: _x64_header((_OPENBLAS_NAME, crt), delay_imports=("vcruntime140_1.dll",)),
        build_portable.NUMPY_LINALG_EXTENSION: _x64_header((_OPENBLAS_NAME,)),
        "numpy/fft/_pocketfft_umath.cp311-win_amd64.pyd": _x64_header((crt,)),
        f"numpy.libs/{_OPENBLAS_NAME}": _x64_header(),
        "msvcp140.dll": _x64_header(),
        "vcruntime140_1.dll": _x64_header(),
    })
    if aliased_crt:
        members[f"numpy.libs/{crt}"] = _x64_header()
    return members


def _write_native_fixture(package, members):
    notice = package / build_portable.NATIVE_NOTICE
    notice.parent.mkdir()
    inventory = {}
    for name, contents in members.items():
        library = package / "_internal" / name
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(contents)
        if (component := build_portable._native_component(name)) is not None:
            inventory[library.relative_to(package).as_posix()] = {
                "component": component,
                "sha256": sha256(contents).hexdigest(),
                "file_version": None,
                "wheel": None,
            }
    notice.write_text(json.dumps(inventory), encoding="utf-8")
    return notice


@pytest.mark.parametrize("change, error", [
    ("unchanged", None),
    ("modified_library", "Native runtime archive digest mismatch"),
    ("modified_during_copy", "Native runtime archive digest mismatch"),
    ("missing_library", "Native runtime notice does not cover"),
    ("missing_notice", "Native runtime notice missing"),
    ("missing_notice_and_library", "Native runtime notice missing"),
    ("unlisted_library", "Native runtime notice does not cover"),
])
def test_portable_archive_checks_native_notice_against_archived_members(tmp_path, monkeypatch, change, error):
    package = _portable_fixture(tmp_path)
    internal = package / "_internal"
    dll = internal / "pyside6" / "qt6core.dll"
    relative = dll.relative_to(package).as_posix()
    notice = _write_native_fixture(package, _portable_native_members())
    if change == "modified_library":
        dll.write_bytes(b"changed runtime bytes")
    elif change == "modified_during_copy":
        original_open = Path.open

        def change_before_read(path, *args, **kwargs):
            if path == dll and args == ("rb",):
                path.write_bytes(b"changed runtime bytes during archive copy")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", change_before_read)
    if change in {"missing_library", "missing_notice_and_library"}:
        dll.unlink()
    if change in {"missing_notice", "missing_notice_and_library"}:
        notice.unlink()
    if change == "unlisted_library":
        (internal / "VCRUNTIME140_EXTRA.dll").write_bytes(b"unlisted runtime bytes")

    target = tmp_path / build_portable.ARCHIVE_NAME
    digest_path = target.with_suffix(".zip.sha256")
    if error is not None:
        with pytest.raises(ValueError, match=error):
            build_portable._write_archive(package, target, require_native_notice=True)
        assert not target.exists() and not digest_path.exists()
        return

    digest = build_portable._write_archive(package, target, require_native_notice=True)
    assert digest_path.read_text(encoding="ascii").split() == [digest, target.name]
    with ZipFile(target) as archive:
        assert archive.read(f"{package.name}/{relative}") == dll.read_bytes()


@pytest.mark.parametrize("member", [
    None, "pyside6/qt6core.dll", "pyside6/plugins/platforms/qwindows.dll",
    "pyside6/plugins/styles/qmodernwindowsstyle.dll", "shiboken6/shiboken.pyd", build_portable.NUMPY_ARRAY_EXTENSION,
])
def test_portable_rejects_incomplete_native_layout_even_with_matching_notice(tmp_path, member):
    package = _portable_fixture(tmp_path)
    members = _portable_native_members() if member else {}
    if member:
        del members[member]
    _write_native_fixture(package, members)
    target = tmp_path / "candidate.zip"
    with pytest.raises(ValueError, match="Required native runtime member missing"):
        build_portable._write_archive(package, target, require_native_notice=True)
    assert not target.exists()


@pytest.mark.parametrize("contents", [b"", _x64_header()[:68] + b"\x4c\x01" + _x64_header()[70:]])
def test_portable_rejects_native_member_with_wrong_architecture(tmp_path, contents):
    package = _portable_fixture(tmp_path)
    members = _portable_native_members()
    members["pyside6/qt6core.dll"] = contents
    _write_native_fixture(package, members)
    with pytest.raises(ValueError, match="Windows x64"):
        build_portable._write_archive(package, tmp_path / "candidate.zip", require_native_notice=True)


@pytest.mark.parametrize("aliased_crt", [False, True])
def test_portable_native_gate_accepts_numpy_standard_and_renamed_crt_imports(tmp_path, aliased_crt):
    package = _portable_fixture(tmp_path)
    _write_native_fixture(package, _portable_native_members(aliased_crt=aliased_crt))
    target = tmp_path / "candidate.zip"
    assert build_portable._write_archive(package, target, require_native_notice=True)


@pytest.mark.parametrize(("missing", "aliased_crt"), [
    (f"numpy.libs/{_OPENBLAS_NAME}", False),
    (f"numpy.libs/{_NUMPY_CRT_ALIAS}", True),
    ("msvcp140.dll", False),
    ("vcruntime140_1.dll", False),
])
def test_portable_native_gate_requires_the_library_used_by_direct_or_delayed_import(tmp_path, missing, aliased_crt):
    package = _portable_fixture(tmp_path)
    members = _portable_native_members(aliased_crt=aliased_crt)
    del members[missing]
    _write_native_fixture(package, members)
    target = tmp_path / "candidate.zip"
    with pytest.raises(ValueError, match="Missing packaged native dependency") as failure:
        build_portable._write_archive(package, target, require_native_notice=True)
    assert missing.rsplit("/", 1)[-1] in str(failure.value)
    assert not target.exists()


def test_portable_native_gate_requires_numpy_to_import_the_packaged_openblas(tmp_path):
    package = _portable_fixture(tmp_path)
    members = _portable_native_members()
    members[build_portable.NUMPY_ARRAY_EXTENSION] = _x64_header(("msvcp140.dll",))
    _write_native_fixture(package, members)
    with pytest.raises(ValueError, match="Required NumPy extension has no OpenBLAS import"):
        build_portable._write_archive(package, tmp_path / "candidate.zip", require_native_notice=True)


def test_portable_archive_rejects_duplicate_windows_paths(tmp_path):
    target = tmp_path / "duplicate.zip"
    with ZipFile(target, "w") as archive:
        archive.writestr("build/_internal/PySide6/Qt6Core.dll", _x64_header())
        archive.writestr("build/_internal/pyside6/qt6core.dll", _x64_header())
    with ZipFile(target) as archive, pytest.raises(ValueError, match="Duplicate portable archive member"):
        build_portable._verify_native_archive(archive, "build", require_notice=True)


@pytest.mark.parametrize("occupied", ["candidate.zip.sha256", "build-receipt.json", "candidate.zip"])
def test_portable_archive_publication_keeps_occupied_paths_and_retires_own_files(tmp_path, occupied):
    package = _portable_fixture(tmp_path)
    target = tmp_path / "candidate.zip"
    competing = tmp_path / occupied
    competing.write_bytes(b"existing published entry")

    with pytest.raises(OSError):
        build_portable._write_archive(package, target, build_receipt={})

    assert competing.read_bytes() == b"existing published entry"
    assert set(tmp_path.iterdir()) == {package, competing}


@pytest.mark.parametrize("failed_name", ["candidate.zip.sha256", "build-receipt.json"])
def test_portable_archive_is_hidden_when_preparing_sidecars_fails(tmp_path, monkeypatch, failed_name):
    package = _portable_fixture(tmp_path)
    target = tmp_path / "candidate.zip"
    write_text = Path.write_text

    def write(path, *args, **kwargs):
        assert not target.exists()
        if path.name == failed_name:
            raise PermissionError("synthetic sidecar failure")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(PermissionError, match="synthetic sidecar failure"):
        build_portable._write_archive(package, target, build_receipt={})
    assert set(tmp_path.iterdir()) == {package}


@pytest.mark.skipif(os.name != "nt", reason="Windows no-clobber publication")
def test_portable_archive_cleanup_retains_sidecar_that_changed_owner(tmp_path, monkeypatch):
    package = _portable_fixture(tmp_path)
    target = tmp_path / "candidate.zip"
    checksum = target.with_suffix(".zip.sha256")
    receipt = tmp_path / "build-receipt.json"
    competitor = tmp_path / "next-checksum"
    competitor.write_bytes(b"different owner's checksum")
    rename = Path.rename

    def publish(path, destination):
        if destination == target:
            assert checksum.is_file() and receipt.is_file()
            competitor.replace(checksum)
            raise OSError("synthetic final publication failure")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", publish)
    with pytest.raises(OSError, match="synthetic final publication failure"):
        build_portable._write_archive(package, target, build_receipt={})
    assert checksum.read_bytes() == b"different owner's checksum"
    assert set(tmp_path.iterdir()) == {package, checksum}


def test_portable_archive_rejects_runtime_data_discovered_during_scan(monkeypatch, tmp_path):
    package = tmp_path / build_portable.NAME
    (package / "_internal").mkdir(parents=True)
    (package / f"{build_portable.NAME}.exe").write_bytes(b"simulated executable")
    archive_path = tmp_path / build_portable.ARCHIVE_NAME
    occupant = package / "User-Data" / "config" / "placeholder.txt"
    rglob = Path.rglob

    def scan_staging_tree(path, pattern):
        assert path == package
        occupant.parent.mkdir(parents=True)
        occupant.write_bytes(b"synthetic data")
        return rglob(path, pattern)

    monkeypatch.setattr(Path, "rglob", scan_staging_tree)
    with pytest.raises(ValueError, match="mutable user data"):
        build_portable._write_archive(package, archive_path)
    assert occupant.read_bytes() == b"synthetic data"
    assert not archive_path.exists()
    assert not archive_path.with_suffix(".zip.partial").exists()
    assert not archive_path.with_suffix(".zip.sha256").exists()


def test_portable_notices_preserve_dependency_origins_and_exclude_generated_files(monkeypatch, tmp_path):
    installed = tmp_path / "site-packages"
    vendor = installed / "setuptools" / "_vendor"

    def wheel_record(location, name, version, files):
        info = location / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
        record = []
        for name, payload in files.items():
            item = location / name
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(payload)
            record.append(f"{name},,\n")
        (info / "RECORD").write_text("".join(record), encoding="utf-8")

    wheel_record(installed, "setuptools", "81.0.0", {"setuptools/__init__.py": b""})
    wheel_record(installed, "packaging", "26.3", {
        "packaging/__init__.py": b"__version__ = '26.3'",
        "packaging-26.3.dist-info/licenses/LICENSE": b"top-level license\n",
        "packaging-26.3.dist-info/licenses/NOTICE.md": b"top-level notice\n",
        "packaging/licenses/__init__.py": b"# source module, not a notice",
        "packaging/licenses/__pycache__/__init__.cpython-311.pyc": b"generated local path",
        "packaging-26.3.dist-info/licenses/NOTICE.pyc": b"generated local path",
        "packaging-26.3.dist-info/licenses/NOTICE.bin": b"\x00\xff\xf0",
    })
    wheel_record(vendor, "packaging", "26.0", {
        "packaging/__init__.py": b"__version__ = '26.0'",
        "packaging-26.0.dist-info/licenses/LICENSE": b"vendored license\n",
        "packaging-26.0.dist-info/licenses/NOTICE.txt": "vendored notice\n".encode("utf-16"),
    })
    distributions = build_portable.metadata.distributions

    def isolated_distributions(*, path=None):
        # PyInstaller can already have exposed the vendor root on sys.path.
        return distributions(path=path if path is not None else [str(installed), str(vendor)])

    monkeypatch.setattr(build_portable.metadata, "distributions", isolated_distributions)
    monkeypatch.setattr(build_portable.sys, "base_prefix", str(tmp_path / "no-interpreter-license"))
    package = tmp_path / build_portable.NAME
    (package / "_internal").mkdir(parents=True)
    (package / f"{build_portable.NAME}.exe").write_bytes(b"simulated executable")
    collected = [str(root / "packaging/__init__.py") for root in (installed, vendor)]
    packages, vendored = build_portable._dependency_notices(package, collected)

    assert packages == {"packaging": "26.3", "setuptools": "81.0.0"}
    assert vendored == {"packaging": "26.0"}
    archive_path = tmp_path / build_portable.ARCHIVE_NAME
    build_portable._write_archive(package, archive_path)
    prefix = f"{package.name}/notices/"
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read(prefix + "runtime-dependencies.json")) == {"packaging": "26.3"}
        assert json.loads(archive.read(prefix + "runtime-setuptools-vendored-dependencies.json")) == {
            "packaging": "26.0",
        }
        assert {member.removeprefix(prefix) for member in archive.namelist() if member.startswith(prefix)} == {
            "runtime-dependencies.json", "runtime-setuptools-vendored-dependencies.json",
            "packaging/packaging-26.3.dist-info/licenses/LICENSE",
            "packaging/packaging-26.3.dist-info/licenses/NOTICE.md",
            "setuptools-vendored/packaging/packaging-26.0.dist-info/licenses/LICENSE",
            "setuptools-vendored/packaging/packaging-26.0.dist-info/licenses/NOTICE.txt",
        }
        assert archive.read(prefix + "packaging/packaging-26.3.dist-info/licenses/LICENSE") == b"top-level license\n"
        assert archive.read(prefix + "setuptools-vendored/packaging/packaging-26.0.dist-info/licenses/LICENSE") == (
            b"vendored license\n"
        )


@pytest.mark.parametrize("name, payload, error", (
    ("licenses/__pycache__/LICENSE.txt", b"generated", "Generated Python cache"),
    ("licenses/NOTICE.pyc", b"generated", "Generated Python cache"),
    ("licenses/NOTICE.py", b"# source code", "Non-document notice"),
    ("licenses/LICENSE", b"\x00\xff\xf0", "Non-document notice"),
))
def test_portable_archive_rejects_generated_or_non_document_notices(tmp_path, name, payload, error):
    package = tmp_path / build_portable.NAME
    (package / "_internal").mkdir(parents=True)
    (package / f"{build_portable.NAME}.exe").write_bytes(b"simulated executable")
    notice = package / "notices" / Path(name)
    notice.parent.mkdir(parents=True)
    notice.write_bytes(payload)
    archive_path = tmp_path / build_portable.ARCHIVE_NAME

    with pytest.raises(ValueError, match=error):
        build_portable._write_archive(package, archive_path)

    assert not archive_path.exists()
    assert not archive_path.with_suffix(".zip.partial").exists()


def test_portable_notice_rejects_reparse_input_before_reading_content(tmp_path, monkeypatch):
    installed = tmp_path / "site-packages"
    relative = Path("audit-1.0.dist-info/licenses/LICENSE.txt")
    source = installed / relative
    source.parent.mkdir(parents=True)
    source.write_text("synthetic license", encoding="utf-8")
    distribution = SimpleNamespace(
        metadata={"Name": "audit"}, version="1.0", files=(relative,),
        locate_file=lambda relative: installed / relative,
    )
    package = tmp_path / build_portable.NAME
    monkeypatch.setattr(build_portable.metadata, "distributions", lambda: [distribution])
    monkeypatch.setattr(build_portable, "_is_reparse", lambda path: path == source)
    monkeypatch.setattr(build_portable, "_notice_is_text", lambda path: pytest.fail("Read a reparse input"))

    with pytest.raises(ValueError, match="Reparse point in build input"):
        build_portable._dependency_notices(package, [str(source)])

    assert not (package / "notices").exists()


def test_portable_archive_rejects_over_budget_before_reading_notices(tmp_path, monkeypatch):
    package = tmp_path / build_portable.NAME
    (package / "_internal").mkdir(parents=True)
    (package / f"{build_portable.NAME}.exe").write_bytes(b"simulated executable")
    notices = package / "notices"
    notices.mkdir()
    (notices / "LICENSE.txt").write_bytes(b"x" * 64)
    archive_path = tmp_path / build_portable.ARCHIVE_NAME
    monkeypatch.setattr(build_portable, "MAX_PACKAGE_BYTES", 64)
    monkeypatch.setattr(build_portable, "_notice_is_text", lambda path: pytest.fail("Read before the size limit"))

    with pytest.raises(ValueError, match="Portable bundle exceeds the package size limit"):
        build_portable._write_archive(package, archive_path)

    assert not archive_path.exists()
    assert not archive_path.with_suffix(".zip.partial").exists()


def test_portable_staging_copies_current_cloud_owners_and_omits_legacy_asr(tmp_path):
    inventory = build_portable._stage_sources(tmp_path)
    prefix = "src/interview_assistant/"
    for relative in ("simplified_app.py", "application/session_audio.py", "asr/cloud_protocol.py",
                     "application/session_worker.py", "session/speaker_transcripts.py"):
        assert prefix + relative in inventory
    for relative in ("application/asr_pipeline.py", "application/cloud_asr_pipeline.py",
                     "application/controller.py", "application/speech_question_bridge.py",
                     "application/answer_draft_lifecycle.py", "application/answer_execution_composition.py",
                     "application/answer_execution_delivery.py", "application/answer_execution_root.py",
                     "release_live_observation.py", "asr/hallucinations.py", "asr/qwen_provider.py",
                     "storage/speaker_profiles.py"):
        assert prefix + relative not in inventory
        assert not (tmp_path / (prefix + relative)).exists()


def test_empty_portable_root_opens_stopped_shell_without_writing_authority(monkeypatch, tmp_path):
    from PySide6 import QtCore, QtWidgets

    from interview_assistant import simplified_app
    from interview_assistant.application import session_desktop_runtime
    from interview_assistant.ui import qt_language, session_desktop

    monkeypatch.delenv(RUNTIME_ROOT_ENV, raising=False)
    paths = RuntimePaths.default(portable_root=tmp_path / "全新 便携目录")
    observed = []
    pending = []

    class StubApplication:
        def exec(self):
            observed.append("event loop")
            assert len(pending) == 1
            pending.pop()()
            return 0

        def quit(self):
            pytest.fail("First launch quit unexpectedly")

    class StubWindow:
        def __init__(self, settings, project_options):
            assert project_options == ()
            assert settings.cloud_asr_endpoint == ""
            assert settings.deepseek_external_enabled and settings.mobile_web_enabled
            assert settings.phone_start_mode == "auto"
            assert not settings.auto_start_training

        def show(self):
            observed.append("window")

        def apply_event(self, event):
            observed.append(event["code"])

        def request_start(self):
            pytest.fail("First launch requested a session")

        def show_first_use_guide(self):
            observed.append("first use guide")

    def schedule_guide(delay, window, callback):
        assert delay == 0 and isinstance(window, StubWindow)
        assert callback == window.show_first_use_guide
        pending.append(callback)

    with monkeypatch.context() as local:
        local.setattr(QtWidgets, "QApplication", lambda args: StubApplication())
        local.setattr(qt_language, "install_chinese_qt", lambda app: observed.append("locale"))
        local.setattr(QtCore.QTimer, "start", lambda timer: None)
        local.setattr(QtCore.QTimer, "singleShot", schedule_guide)
        local.setattr(session_desktop, "SessionDesktop", StubWindow)
        local.setattr(session_desktop_runtime, "SessionDesktopRuntime",
                      lambda *args, **kwargs: SimpleNamespace(
                          lifecycle=None,
                          start_qwen_warmup=lambda: observed.append("start Qwen owner"),
                          stop_qwen_warmup=lambda: observed.append("stop Qwen owner"),
                          start_application_phone=lambda: observed.append("start phone owner"),
                          stop_application_phone=lambda: observed.append("stop phone owner"),
                          local_data_cleanup="not_requested",
                          phone_preflight_cleanup="not_requested",
                          preflight_cleanup="not_requested",
                      ))
        simplified_app._desktop(Event(), None, Event(), paths)

    assert observed == ["locale", "window", "start Qwen owner", "start phone owner",
                        "START-PORTABLE-PROJECT-REQUIRED", "event loop", "first use guide",
                        "stop Qwen owner", "stop phone owner"]
    assert paths.config.is_dir() and paths.projects.is_dir()
    assert not paths.settings_file.exists()
    assert not (paths.logs / "automatic-diagnostics").exists()
    assert not paths.consent_file.exists()
    assert not paths.deepseek_key_file.exists()


def test_settings_allow_an_unconfigured_asr_endpoint_but_runtime_requires_one(monkeypatch, tmp_path):
    from interview_assistant.asr.cloud_protocol import CloudAsrConfig
    from interview_assistant.config import AppSettings, SettingsLoadState, SettingsStore

    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path / "便携 配置"))
    store = SettingsStore(RuntimePaths.default(portable_root=tmp_path))
    assert store.save(AppSettings(active_project_id="fictional", auto_start_training=False))
    loaded = store.load_result()
    assert loaded.state is SettingsLoadState.VALID
    assert loaded.settings.cloud_asr_endpoint == ""
    with pytest.raises(ValueError, match="authorized Beijing workspace"):
        CloudAsrConfig(loaded.settings.cloud_asr_endpoint)
