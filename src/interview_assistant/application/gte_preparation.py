"""Prepare GTE indexes and time the same local selection path used in a scene."""

import asyncio
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic

from ..config import SEMANTIC_QUERY_CHARACTER_LIMITS
from ..cpu_availability import available_logical_cpus
from ..knowledge.passage_index import (
    compile_imported_passages,
    gte_asset_directory,
    imported_index_path,
    index_path,
    verify_cached_passages,
)
from ..knowledge.passage_retriever import prepared_passage_retriever
from ..knowledge.project_registry import ProjectPackRegistry
from .semantic_timing import recommend_timing, timing_questions

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _VerifiedIndex:
    fingerprint: str
    epoch: str
    imported: Path | None
    signature: tuple

    def current(self, registry, project):
        registry.require_current(project)
        return (self.signature == _index_signature(self.epoch, self.imported, registry.paths.models)
                and not registry.material_fingerprint_changed(project, self.fingerprint))


def _prepare_gte(registry, project, check_cancelled, *, verified=None, build=True, report_vectors=None,
                 index_only=False):
    check_cancelled()
    if verified is not None:
        known = verified.get(project)
        if known is not None and known.current(registry, project):
            check_cancelled()
            # A batch only needs to know the index is ready. Session startup
            # still owns its independent, complete validation of the pack.
            return None, None
    prepared = registry.prepare_current(project)
    models = registry.paths.models
    # Index-only batches need the persisted vectors and pinned assets. Timing
    # and actual session admission always construct a live retriever.
    cached = index_only and verify_cached_passages(prepared, models, check_cancelled)
    retriever = None if cached else prepared_passage_retriever(prepared, models)
    if not cached and retriever is None and build:
        destination = index_path(models, prepared.pack_epoch)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep incomplete cache data invisible to the session worker. Source
        # material and indexes included in the project are left alone.
        with TemporaryDirectory(prefix="gte-", dir=destination.parent) as scratch:
            staging = Path(scratch) / destination.name
            # The model pool uses weak references. Keep the just-built encoder
            # alive until the new index has been independently reopened.
            _encoder = compile_imported_passages(prepared, models, staging, check_cancelled=check_cancelled,
                                                 report_vectors=report_vectors)
            if staging.is_file():
                check_cancelled()
                staging.replace(destination)
        retriever = prepared_passage_retriever(prepared, models)
    if not cached and retriever is None:
        raise ValueError("找不到可用的 GTE 模型或当前资料包的索引。")
    if verified is not None:
        check_cancelled()
        imported = imported_index_path(prepared)
        signature = _index_signature(prepared.pack_epoch, imported, models)
        if signature is not None:
            verified[project] = _VerifiedIndex(prepared.material_fingerprint, prepared.pack_epoch, imported, signature)
        else:
            verified.pop(project, None)
    return prepared, retriever


def _index_signature(epoch, imported, models):
    assets = gte_asset_directory(models)
    indexes = (index_path(models, epoch), imported)
    candidates = [item for item in indexes if item is not None and item.is_file()]
    if assets is None or not candidates:
        return None
    files = (*candidates, assets / "model_int8.onnx", assets / "tokenizer.json")
    try:
        return tuple((path, (stat := path.stat()).st_size, stat.st_mtime_ns, stat.st_ino) for path in files)
    except FileNotFoundError:
        return None


def prepare_gte_projects(paths, projects, *, check_cancelled, report_progress, report_current=None, verified=None,
                         report_vectors=None, index_only=False):
    registry = ProjectPackRegistry(paths)
    failed = 0
    for done, project in enumerate(projects):
        check_cancelled()
        report_progress(done, len(projects))
        ready = True
        try:
            _prepare_gte(registry, project, check_cancelled, verified=verified, report_vectors=report_vectors,
                         index_only=index_only)
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError, MemoryError) as error:
            ready = False
            if verified is not None:
                verified.pop(project, None)
            _LOG.warning("GTE project preparation failed: %s", type(error).__name__)
            failed += 1
        if done == 0 and report_current is not None:
            report_current(ready)
    report_progress(len(projects), len(projects))
    return len(projects) - failed, failed


@dataclass
class _IndexBatch:
    projects: tuple[str, ...]
    cancel: Event = field(default_factory=Event)
    worker: Thread | None = None
    current: str = "gte_indexing"
    completed: int = 0
    failed: int = 0
    vectors_done: int = 0
    vectors_total: int = 0
    encoding_started: float = 0.0
    encoding_elapsed: float = 0.0


class GteIndexPreparation:
    """One desktop operation shared by opening, settings and app shutdown."""

    def __init__(self, paths, *, priority=None, isolate=False):
        self._paths = paths
        self._isolate = isolate
        self._priority = priority
        self._lock = Lock()
        self._batch: _IndexBatch | None = None
        self._verified = {}

    def prepare_all(self, current, projects):
        order = tuple(dict.fromkeys((current, *projects)))
        with self._lock:
            previous = self._batch
            if previous is not None and previous.worker.is_alive():
                if previous.projects == order and not previous.cancel.is_set():
                    return
                previous.cancel.set()
            batch = self._batch = _IndexBatch(order)
            batch.worker = Thread(target=self._run, args=(batch, previous), name="gte-index-preparation", daemon=True)
            batch.worker.start()

    def ready_for(self, project):
        return self._verified.get(project) is not None

    def invalidate(self, project):
        self.cancel_indexing()
        self._verified.pop(project, None)

    def cancel_indexing(self):
        with self._lock:
            batch = self._batch
            if batch is not None and batch.worker.is_alive():
                batch.cancel.set()
                if batch.current == "gte_indexing":
                    batch.current = "cancelled"

    def status(self):
        with self._lock:
            batch = self._batch
            if batch is None:
                return "idle", 0, 0, 0, False, False
            return (batch.current, batch.completed, len(batch.projects), batch.failed,
                    batch.worker.is_alive(), batch.cancel.is_set())

    def preparation_progress(self):
        with self._lock:
            batch = self._batch
            if batch is None:
                return "idle", 0, 0, None
            done, total = batch.vectors_done, batch.vectors_total
            remaining = None
            if total and done == total:
                remaining = 0.0
            elif done and batch.encoding_elapsed > 0:
                remaining = (total - done) * batch.encoding_elapsed / done
            return batch.current, done, total, remaining

    def _run(self, batch, previous):
        def check_cancelled():
            if batch.cancel.is_set():
                raise InterruptedError("GTE index preparation cancelled")

        def report(done, _total):
            with self._lock:
                batch.completed = done
                batch.vectors_done = batch.vectors_total = 0
                batch.encoding_elapsed = 0.0
            if done and done < _total and self._priority is not None:
                self._priority.checkpoint(batch.cancel.is_set)
                check_cancelled()

        def report_vectors(done, total):
            with self._lock:
                now = monotonic()
                if done == 0:
                    batch.encoding_started = now
                batch.vectors_done = done
                batch.vectors_total = total
                batch.encoding_elapsed = now - batch.encoding_started
            if batch.completed and done < total and self._priority is not None:
                # Do not charge the wait to the next batch's measured speed.
                self._priority.checkpoint(batch.cancel.is_set)
                check_cancelled()
                batch.encoding_started += monotonic() - now

        def current_ready(ready):
            with self._lock:
                if not batch.cancel.is_set() and batch.current == "gte_indexing":
                    batch.current = "ready" if ready else "failed"

        if previous is not None:
            previous.worker.join()
        try:
            check_cancelled()
            prepare = prepare_gte_projects
            if self._isolate:
                from .gte_index_worker import prepare_offscreen
                prepare = prepare_offscreen
            _ready, failed = prepare(self._paths, batch.projects, check_cancelled=check_cancelled,
                                     report_progress=report, report_current=current_ready,
                                     verified=self._verified, report_vectors=report_vectors)
        except InterruptedError:
            return
        except (OSError, ValueError, RuntimeError, MemoryError) as error:
            _LOG.warning("GTE index preparation unavailable: %s", type(error).__name__)
            failed = 1
            current_ready(False)
        with self._lock:
            batch.failed = failed


def measure_gte(paths, settings, size, *, recommend, check_cancelled, report_progress):
    from .session_requests import SessionRequestFactory

    prepared, retriever = _prepare_gte(ProjectPackRegistry(paths), settings.active_project_id, check_cancelled, build=False)
    # The saved limit belongs to the old configuration. Each generated sample
    # already has exactly the desired length, including larger proposed steps.
    configuration = replace(settings, gte_query_character_limit=SEMANTIC_QUERY_CHARACTER_LIMITS[-1])
    factory = SessionRequestFactory(prepared, configuration, retriever=retriever)
    broad = settings.answer_material_strategy == "broad"

    async def sample(characters, *, quick=False):
        samples = []
        for question in timing_questions(characters, quick=quick):
            check_cancelled()
            started = monotonic()
            await factory._select_material(question, question, "", full_pack=False, images=False, broad=broad)
            samples.append(monotonic() - started)
        return mean(samples)

    async def run():
        report_progress(0, 0)
        if not recommend:
            return size, await sample(size)
        first = min(size, available_logical_cpus() * 500)
        return await recommend_timing(SEMANTIC_QUERY_CHARACTER_LIMITS, settings.gte_recommendation_seconds,
                                      first, lambda count: sample(count, quick=True), verify=sample)

    return asyncio.run(run())
