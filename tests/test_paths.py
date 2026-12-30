from __future__ import annotations

import sys

import pytest

from interview_assistant.paths import (
    PORTABLE_MARKER_NAME,
    PROJECT_PACK_ROOT_ENV,
    RUNTIME_ROOT_ENV,
    RuntimePaths,
)


def test_runtime_paths_honor_explicit_absolute_data_root(monkeypatch, tmp_path):
    requested = tmp_path / "interview-data"
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(requested))

    paths = RuntimePaths.default()

    assert paths.root == requested
    assert paths.models == requested / "models"
    assert paths.database_file == requested / "database" / "assistant.sqlite"
    paths.ensure()
    assert paths.reports.is_dir()
    assert not paths.recordings.exists()


def test_runtime_paths_initialization_defers_recordings_directory(tmp_path):
    root = tmp_path / "interview-data"
    paths = RuntimePaths(
        root=root,
        config=root / "config",
        database=root / "database",
        knowledge=root / "knowledge" / "source_files",
        models=root / "models",
        reports=root / "reports",
        logs=root / "logs",
        recordings=root / "recordings",
        temp=root / "temp",
        projects=root / "projects",
    )

    paths.ensure()

    assert paths.root.is_dir()
    assert not paths.recordings.exists()


def test_runtime_paths_reject_relative_data_root(monkeypatch):
    monkeypatch.setenv(RUNTIME_ROOT_ENV, "relative-data-root")

    with pytest.raises(ValueError, match="绝对本地路径"):
        RuntimePaths.default()


def test_v200_candidate_pack_override_is_isolated_from_production_pointer(monkeypatch, tmp_path):
    base = tmp_path / "interview-data"
    candidate = base / "project_releases" / "v200-candidate" / "projects"
    candidate.mkdir(parents=True)
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(base))
    monkeypatch.setenv(PROJECT_PACK_ROOT_ENV, str(candidate))
    monkeypatch.setenv("INTERVIEW_V200_DIRECT_RUNTIME", "1")

    assert RuntimePaths.default().projects == candidate.resolve()


def test_candidate_pack_override_is_rejected_outside_v200_direct_runtime(monkeypatch, tmp_path):
    base = tmp_path / "interview-data"
    candidate = base / "project_releases" / "v200-candidate" / "projects"
    candidate.mkdir(parents=True)
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(base))
    monkeypatch.setenv(PROJECT_PACK_ROOT_ENV, str(candidate))

    with pytest.raises(ValueError, match="v2.0"):
        RuntimePaths.default()


def test_frozen_portable_entry_uses_executable_location_and_custom_data(monkeypatch, tmp_path):
    from interview_assistant import simplified_app
    from interview_assistant.application import gui_guardian
    from interview_assistant.session import windows_mutex

    package = tmp_path / "便携 测试"
    internal = package / "_internal"
    internal.mkdir(parents=True)
    (internal / PORTABLE_MARKER_NAME).write_bytes(b"1\n")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(sys, "executable", str(package / "InterviewAssistantSimplified.exe"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(RUNTIME_ROOT_ENV, raising=False)
    monkeypatch.setenv(PROJECT_PACK_ROOT_ENV, str(tmp_path / "unrelated-personal-data"))
    launched, locks = [], []

    class Mutex:
        def __init__(self, name):
            locks.append(name)

        def acquire(self):
            return True

        def release(self):
            pass

    def guardian(desktop, paths, session_ended, mute_intent, desktop_seen=None, **kwargs):
        assert not session_ended.value
        assert not mute_intent.value
        assert desktop_seen is not None
        assert not desktop_seen.value
        launched.append(paths)
        return 0

    monkeypatch.setattr(windows_mutex, "WindowsSingleInstance", Mutex)
    monkeypatch.setattr(windows_mutex, "_older_portable_instance_running", lambda: False)
    monkeypatch.setattr(gui_guardian, "run_gui_guardian", guardian)
    assert simplified_app.main() == 0
    assert launched[-1].portable
    assert launched[-1].root == package / "user-data"
    assert launched[-1].projects == package / "user-data" / "projects"

    custom = tmp_path / "用户 资料"
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(custom))
    assert simplified_app.main() == 0
    assert launched[-1].config == custom / "config"
    assert launched[-1].projects == custom / "projects"
    guard_names = [windows_mutex.DESKTOP_INSTANCE_MUTEX_NAME, windows_mutex.DIRECT_V200_MUTEX_NAME,
                   windows_mutex.STABLE_LAUNCHER_MUTEX_NAME]
    assert locks == guard_names * 2

    (internal / PORTABLE_MARKER_NAME).unlink()
    monkeypatch.delenv(PROJECT_PACK_ROOT_ENV)
    assert simplified_app.main() == 0
    assert not launched[-1].portable
    assert launched[-1].root == custom
    assert locks == guard_names * 3


def test_portable_registry_only_reads_local_declarations(monkeypatch, tmp_path):
    from interview_assistant.knowledge import project_registry

    data = tmp_path / "本机 自有资料"
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(data))
    paths = RuntimePaths.default(portable_root=tmp_path)
    paths.config.mkdir(parents=True)
    local_catalog = paths.config / "project_registry.json"
    bundled = tmp_path / "installed-catalog.json"
    bundled.write_text('{"schema_version": 1, "formal_projects": ["installed"]}', encoding="utf-8")
    monkeypatch.setattr(project_registry, "bundled_catalog_path", lambda: bundled)

    assert project_registry.ProjectPackRegistry(paths).formal_ids == set()
    local_catalog.write_text('{"schema_version": 1, "formal_projects": ["fictional"]}', encoding="utf-8")
    assert project_registry.ProjectPackRegistry(paths).formal_ids == {"fictional"}
    assert project_registry.ProjectPackRegistry(RuntimePaths.default()).formal_ids == {"installed"}
    local_catalog.write_text('{"schema_version": 1, "formal_projects": ["shared"]}', encoding="utf-8")
    with pytest.raises(project_registry.PackRegistryError):
        project_registry.ProjectPackRegistry(paths)
