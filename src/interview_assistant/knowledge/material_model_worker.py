"""Isolate cold native model calls from the desktop's Python event loop."""

from __future__ import annotations

import asyncio
import os
import shutil
import stat
import tempfile
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

from ..application.process_lifecycle import ProcessState, SessionProcessLifecycle
from ..session.process_owner import spawn_process
from .material_versions import MaterialVersionCleanupError
from .passage_index import IMPORTED_PASSAGE_INDEX, compile_imported_passages, gte_asset_directory
from .project_registry import PackRegistryError, ProjectPackRegistry

_MODEL_WORK_SECONDS = 240


def _check_stop(stop):
    if stop():
        raise PackRegistryError("本地资料包操作已取消。")


def _compile(paths, stop, scratch, projects, project_id, epoch, context_digest):
    registry = ProjectPackRegistry(replace(paths, projects=projects, portable=False))
    pack = registry._prepare_once(project_id, load_semantic_model=False)
    if pack.pack_epoch != epoch or pack.context.sha256 != context_digest:
        raise PackRegistryError("本地资料的索引版本已变化，请重新导入。")
    compile_imported_passages(pack, paths.models, scratch / IMPORTED_PASSAGE_INDEX,
                              check_cancelled=lambda: _check_stop(stop))


def _self_check(paths, stop, _scratch, project_id, staged, question):
    from .personal_materials import PersonalMaterials, check_prepared_pack

    prepared, _ = PersonalMaterials(paths)._prepared(project_id, staged)
    return asyncio.run(check_prepared_pack(
        prepared, question, passage_model_root=paths.models, check_cancelled=lambda: _check_stop(stop)))


def _material_model_process(stop, connection, operation, paths, scratch, args):
    # The parent owns this temporary root and can clean it after a forced stop.
    tempfile.tempdir = str(scratch)
    try:
        result = operation(paths, stop.is_set, scratch, *args)
    except PackRegistryError as error:
        connection.send(("rejected", str(error)[:480]))
    except Exception as error:
        connection.send(("failed", type(error).__name__))
    else:
        connection.send(("complete", result))


def _remove_snapshot(function, path, _error):
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    function(path)


def _run_model_work(paths, operation, args, *, check_cancelled, destination=None):
    check_cancelled()
    temp_root = paths.temp.resolve()
    temp_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="material-model-", dir=temp_root))
    owner = SessionProcessLifecycle(
        lambda: spawn_process(_material_model_process, operation, paths, scratch, args))
    message = None
    try:
        try:
            if not owner.start():
                raise RuntimeError("无法打开本地资料模型进程。")
            worker = owner.worker
            deadline = monotonic() + _MODEL_WORK_SECONDS
            while monotonic() < deadline:
                check_cancelled()
                if worker.connection.poll(0.05):
                    try:
                        message = worker.connection.recv()
                    except EOFError:
                        pass
                    break
                if not worker.process.is_alive():
                    break
        finally:
            owner.full_exit(stop_grace_seconds=0.5)
            while owner.state is ProcessState.STOPPING:
                owner.tick()
                if owner.state is ProcessState.STOPPING:
                    sleep(0.02)
            if owner.worker is not None:
                raise MaterialVersionCleanupError("本地资料模型进程的释放未确认。")

        check_cancelled()
        if message is None or owner.last_stop.worker_exit_code != 0:
            raise RuntimeError("本地资料模型没有正常完成。")
        status, value = message
        if status == "rejected":
            raise PackRegistryError(value)
        if status != "complete":
            raise RuntimeError(f"本地资料模型运行失败（{value}）。")
        index_file = scratch / IMPORTED_PASSAGE_INDEX
        if destination is not None and index_file.is_file():
            shutil.copyfile(index_file, destination)
        return value
    finally:
        if owner.worker is None and scratch.resolve().parent == temp_root:
            try:
                shutil.rmtree(scratch, onerror=_remove_snapshot)
            except OSError as error:
                raise MaterialVersionCleanupError("本地资料模型临时文件未确认清理。") from error


def compile_in_worker(paths, prepared, destination, *, check_cancelled):
    if gte_asset_directory(paths.models) is None:
        return
    path = prepared.context.path
    _run_model_work(paths, _compile, (
        path.parents[2], prepared.context.project_id, prepared.pack_epoch,
        prepared.context.sha256,
    ), check_cancelled=check_cancelled, destination=destination)


def self_check_in_worker(paths, project_id, staged, question, *, cancelled):
    return _run_model_work(paths, _self_check, (project_id, staged, question),
                           check_cancelled=lambda: _check_stop(cancelled))
