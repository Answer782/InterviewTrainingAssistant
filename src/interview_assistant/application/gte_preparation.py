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
    gte_assets_match,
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

    def current(self, registry, project, check_cancelled):
        registry.require_current(project)
        # The imported directory can remain on disk after rollback to a
        # byte-identical base. The base has no access to its derived index.
        if registry.paths.portable and registry._local_version(project) != (
                self.fingerprint if self.imported is not None else ""):
            return False
        models = registry.paths.models
        assets = gte_asset_directory(models)
        # Only the preparation worker reopens these files. A restored mtime
        # cannot prove that the pinned model and tokenizer are still present.
        return (assets is not None and self.signature is not None
                and not registry.material_fingerprint_changed(
                    project, self.fingerprint, check_cancelled=check_cancelled)
                and gte_assets_match(assets, check_cancelled)
                and self.signature == _index_signature(self.epoch, self.imported, models, check_cancelled)
                and not registry._selection_changed(project))


def check_existing_index(registry, project, check_cancelled):
    """Verify a persisted index on the preparation thread, never start an encoder here."""
    check_cancelled()
    prepared = registry._inspect_current_index(project, check_cancelled)
    models = registry.paths.models
    epoch = prepared.pack_epoch
    imported = imported_index_path(prepared)
    signature = _index_signature(epoch, imported, models, check_cancelled)
    if signature is None or not verify_cached_passages(
            prepared, models, check_cancelled, defer_assets_to_receipt=True):
        return None
    check_cancelled()
    record = _VerifiedIndex(prepared.material_fingerprint, epoch, imported, signature)
    return record if record.current(registry, project, check_cancelled) else None


def _prepare_gte(registry, project, check_cancelled, *, verified=None, build=True, report_vectors=None,
                 index_only=False):
    check_cancelled()
    if verified is not None:
        known = verified.get(project)
        if known is not None and known.current(registry, project, check_cancelled):
            check_cancelled()
            # A batch only needs to know the index is ready. Session startup
            # still owns its independent, complete validation of the pack.
            return None, None
    prepared = registry.prepare_current(project, check_cancelled=check_cancelled)
    models = registry.paths.models
    # Bind the receipt to the bytes reopened here, even for uncached jobs.
    imported = imported_index_path(prepared)
    signature = _index_signature(prepared.pack_epoch, imported, models, check_cancelled)
    # Index-only batches need the persisted vectors and pinned assets. Timing
    # and actual session admission always construct a live retriever.
    cached = index_only and verify_cached_passages(
        prepared, models, check_cancelled, defer_assets_to_receipt=True)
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
        signature = _index_signature(prepared.pack_epoch, imported, models, check_cancelled)
        retriever = prepared_passage_retriever(prepared, models)
    if not cached and retriever is None:
        raise ValueError("找不到可用的 GTE 模型或当前资料包的索引。")
    check_cancelled()
    if signature is None:
        raise ValueError("GTE index no longer available")
    record = _VerifiedIndex(prepared.material_fingerprint, prepared.pack_epoch, imported, signature)
    if not record.current(registry, project, check_cancelled):
        raise ValueError("GTE index or project changed during preparation")
    if verified is not None:
        verified[project] = record
    return prepared, retriever


def _index_signature(epoch, imported, models, check_cancelled=None):
    from ..knowledge.semantic_index import sha256_file

    assets = gte_asset_directory(models)
    indexes = (index_path(models, epoch), imported)
    candidates = [item for item in indexes if item is not None and item.is_file()]
    if assets is None or not candidates:
        return None
    files = (*candidates, assets / "model_int8.onnx", assets / "tokenizer.json")
    try:
        metadata = tuple((path, (stat := path.stat()).st_size, stat.st_mtime_ns, stat.st_ino) for path in files)
        # Derived NPZ files sit outside the project digest. An in-place edit
        # can preserve every stat above. Hash only these files on the worker.
        return metadata, tuple(sha256_file(path, check_cancelled=check_cancelled) for path in candidates)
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
    launch_failed: bool = False
    waiting_for_predecessor: bool = False
    predecessor: "_IndexBatch | None" = None
    finished: Event = field(default_factory=Event, repr=False)

    @property
    def running(self):
        # A queued replacement is active even before its worker is published.
        # It owns no native resources while waiting for the retiring batch.
        return ((self.waiting_for_predecessor and not self.cancel.is_set())
                or (self.worker is not None and self.worker.is_alive()))


class _IndexReleaseError(RuntimeError):
    def __init__(self, lifecycle):
        super().__init__("GTE index worker release unconfirmed")
        self.lifecycle = lifecycle


class GteIndexPreparation:
    """One desktop operation shared by opening, settings and app shutdown."""

    def __init__(self, paths, *, priority=None, isolate=False):
        self._paths = paths
        self._isolate = isolate
        self._priority = priority
        self._lock = Lock()
        self._batch: _IndexBatch | None = None
        self._verified = {}
        self._cleanup_lock = Lock()
        self._unreleased = None
        self._cleanup_in_progress = False
        self._replacement_requested = False

    @property
    def cleanup_unconfirmed(self):
        """The index thread may have ended while its original Job is still held."""
        with self._lock:
            return self._unreleased is not None

    def retry_cleanup(self):
        """Recheck a retired worker off the GUI thread. Never start a new one."""
        with self._lock:
            if self._cleanup_in_progress or (self._batch is not None and self._batch.running):
                return False
            self._cleanup_in_progress = True
        try:
            return self._retry_cleanup()
        finally:
            with self._lock:
                self._cleanup_in_progress = False

    def _retry_cleanup(self):
        # Serialize an explicit retry with a successor's admission, without
        # holding the status lock across a native process release operation.
        with self._cleanup_lock:
            with self._lock:
                original = self._unreleased
            if original is None:
                return True
            from .gte_index_worker import release_index_worker
            try:
                release_index_worker(original)
            except Exception as error:
                _LOG.warning("GTE worker cleanup retry failed: %s", type(error).__name__)
                return False
            if original.worker is not None:
                return False
            with self._lock:
                self._unreleased = None
            return True

    def prepare_all(self, current, projects):
        order = tuple(dict.fromkeys((current, *projects)))
        with self._lock:
            previous = self._batch
            if (previous is not None and previous.running
                    and previous.waiting_for_predecessor and self._cleanup_in_progress):
                # The cleanup owner closes over this waiting batch. A newer
                # project request must replace its payload in place so the
                # already-running handoff starts the newest project.
                previous.projects = order
                previous.cancel.clear()
                previous.current = "waiting"
                previous.completed = previous.failed = 0
                previous.vectors_done = previous.vectors_total = 0
                previous.launch_failed = False
                return
            if previous is not None and previous.running:
                # Standby requests only the current project. Saving a draft or
                # starting another scene must not truncate an explicit all-project batch.
                if (not previous.launch_failed and not previous.cancel.is_set()
                        and (previous.projects == order or previous.projects[:1] == order)):
                    return
                previous.cancel.set()
                # Keep the retiring batch observable until its native cleanup
                # really exits. The successor is allowed to queue immediately,
                # but its worker waits off the GUI thread before touching native
                # index/model resources.
                if previous.current == "gte_indexing":
                    previous.current = "cancelled"
                # An explicit invalidate requests a replacement. Publish only
                # a lightweight queued batch now. Its worker is started by the
                # retiring worker after all native work has returned, so a
                # replacement never creates a second native owner concurrently.
                if self._replacement_requested and not previous.waiting_for_predecessor:
                    batch = _IndexBatch(order, current="waiting", waiting_for_predecessor=True,
                                        predecessor=previous)
                    self._batch = batch
                    self._replacement_requested = False
                return
            self._replacement_requested = False
            # A predecessor can have returned while its native process owner
            # is still unconfirmed. Do not create a successor worker that
            # blocks synchronously in _retry_cleanup(). Keep a lightweight
            # waiting batch and admit the real index worker only after release
            # is confirmed by one cleanup owner.
            if self._unreleased is not None:
                if self._cleanup_in_progress:
                    # A project switch during the single cleanup handoff must
                    # replace the queued request instead of silently dropping
                    # it. Reuse the waiting batch because the cleanup owner
                    # already closes over that exact object.
                    waiting = self._batch
                    if waiting is not None and waiting.waiting_for_predecessor:
                        waiting.projects = order
                        waiting.cancel.clear()
                        waiting.current = "waiting"
                        waiting.completed = waiting.failed = 0
                        waiting.vectors_done = waiting.vectors_total = 0
                        waiting.launch_failed = False
                    return
                batch = self._batch = _IndexBatch(order, current="waiting",
                                                  waiting_for_predecessor=True,
                                                  predecessor=previous)
                self._cleanup_in_progress = True
                try:
                    Thread(target=self._cleanup_then_start, args=(batch,),
                           name="gte-cleanup-handoff", daemon=True).start()
                except (MemoryError, OSError, RuntimeError) as error:
                    self._cleanup_in_progress = False
                    batch.waiting_for_predecessor = False
                    batch.current, batch.failed, batch.launch_failed = "failed", 1, True
                    _LOG.warning("GTE cleanup handoff unavailable: %s", type(error).__name__)
                return
            batch = self._batch = _IndexBatch(order)
            try:
                worker = Thread(target=self._run, args=(batch, previous), name="gte-index-preparation", daemon=True)
                # Publish the handle before start while the status lock is held.
                # This closes the tiny window in which a successor could miss a
                # just-started predecessor and begin native work concurrently.
                batch.worker = worker
                worker.start()
            except (MemoryError, OSError, RuntimeError) as error:
                # No unstarted thread may be joined. A cancelled predecessor
                # can still be releasing its Job and must remain observable.
                batch.worker = previous.worker if previous is not None else None
                batch.current, batch.failed, batch.launch_failed = "failed", 1, True
                self._verified.pop(current, None)
                _LOG.warning("GTE preparation thread unavailable: %s", type(error).__name__)

    @property
    def first_project(self):
        """The current status belongs to this project, even if the form selection has changed."""
        with self._lock:
            return self._batch.projects[0] if self._batch is not None else None

    def ready_for(self, project):
        with self._lock:
            return self._unreleased is None and self._verified.get(project) is not None

    def invalidate(self, project):
        with self._lock:
            self._cancel_locked()
            self._verified.pop(project, None)
            batch = self._batch
            if batch is not None and batch.projects and batch.projects[0] == project:
                self._replacement_requested = True
            if batch is not None and batch.projects[0] == project and batch.current == "ready":
                # Standby observes preparation_progress, settings observes
                # ready_for. Neither can keep a revoked first-project receipt.
                if batch.running:
                    batch.current = "cancelled"
                else:
                    self._batch = None

    def cancel_indexing(self):
        with self._lock:
            self._cancel_locked()

    def _cancel_locked(self):
        batch = self._batch
        if batch is not None and batch.running:
            batch.cancel.set()
            if batch.current in {"gte_indexing", "waiting"}:
                batch.current = "cancelled"

    def status(self):
        with self._lock:
            batch = self._batch
            if batch is None:
                return "idle", 0, 0, 0, False, False
            return (batch.current, batch.completed, len(batch.projects), batch.failed,
                    batch.running, batch.cancel.is_set())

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
        try:
            self._run_body(batch, previous)
        finally:
            batch.finished.set()
            self._handoff(batch)

    def _handoff(self, retired):
        """Start an explicitly queued replacement after the old worker returns."""
        with self._lock:
            pending = self._batch
            if (pending is None or pending.predecessor is not retired
                    or not pending.waiting_for_predecessor):
                return
            pending.waiting_for_predecessor = False
            if pending.cancel.is_set():
                pending.current = "cancelled"
                return
            try:
                pending.current = "gte_indexing"
                worker = Thread(target=self._run, args=(pending, retired),
                                name="gte-index-preparation", daemon=True)
                pending.worker = worker
                worker.start()
            except (MemoryError, OSError, RuntimeError) as error:
                pending.current, pending.failed, pending.launch_failed = "failed", 1, True
                self._verified.pop(pending.projects[0], None)
                _LOG.warning("GTE preparation successor unavailable: %s", type(error).__name__)

    def _cleanup_then_start(self, batch):
        """Release one retired native owner before admitting its successor."""
        try:
            released = self._retry_cleanup()
            with self._lock:
                if self._batch is not batch:
                    return
                if batch.cancel.is_set():
                    batch.waiting_for_predecessor = False
                    batch.current = "cancelled"
                    return
                if not released or self._unreleased is not None:
                    batch.waiting_for_predecessor = False
                    batch.current, batch.failed = "failed", 1
                    return
                batch.waiting_for_predecessor = False
                batch.current = "gte_indexing"
                try:
                    worker = Thread(target=self._run, args=(batch, None),
                                    name="gte-index-preparation", daemon=True)
                    batch.worker = worker
                    worker.start()
                except (MemoryError, OSError, RuntimeError) as error:
                    batch.current, batch.failed, batch.launch_failed = "failed", 1, True
                    _LOG.warning("GTE preparation successor unavailable: %s", type(error).__name__)
        finally:
            with self._lock:
                self._cleanup_in_progress = False

    def _run_body(self, batch, previous):
        def check_cancelled():
            if batch.cancel.is_set():
                raise InterruptedError("GTE index preparation cancelled")

        def publish(project):
            # Only the current batch can publish results, under the same lock as invalidate().
            if self._batch is not batch or batch.cancel.is_set():
                return
            if project in verified:
                self._verified[project] = verified[project]
            else:
                self._verified.pop(project, None)

        def report(done, _total):
            with self._lock:
                check_cancelled()
                if done > 1:
                    # The first project is already published by current_ready().
                    publish(batch.projects[done - 1])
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
                if self._batch is batch and not batch.cancel.is_set() and batch.current == "gte_indexing":
                    if not ready:
                        verified.pop(batch.projects[0], None)
                    publish(batch.projects[0])
                    batch.current = "ready" if ready else "failed"

        verified = {}
        try:
            if previous is not None and previous.worker is not None:
                # prepare_all keeps a live predecessor observable and does not
                # create a successor. This guard protects direct callers and
                # prevents an accidental unbounded native-owner wait.
                if previous.worker.is_alive() and not previous.finished.is_set():
                    raise InterruptedError("Previous GTE index worker still releasing")
                # A completed predecessor has no wait budget left. The timeout
                # keeps this invariant explicit if Thread internals change.
                if getattr(previous.worker, "ident", None) is not None:
                    previous.worker.join(timeout=0.0)
            with self._lock:
                cleanup_pending = self._unreleased is not None
            if cleanup_pending:
                raise RuntimeError("Previous GTE index worker release pending")
            if not self._retry_cleanup():
                raise RuntimeError("Previous GTE index worker release unconfirmed")
            with self._lock:
                check_cancelled()
                verified.update(self._verified)
            prepare = prepare_gte_projects
            if self._isolate:
                from .gte_index_worker import prepare_offscreen
                prepare = prepare_offscreen
            _ready, failed = prepare(self._paths, batch.projects, check_cancelled=check_cancelled,
                                     report_progress=report, report_current=current_ready,
                                     verified=verified, report_vectors=report_vectors)
            if batch.current == "gte_indexing":
                raise RuntimeError("GTE index worker returned no current project status")
        except InterruptedError:
            with self._lock:
                if self._batch is batch:
                    self._cancel_locked()
            return
        except _IndexReleaseError as error:
            # A first-project readiness event can precede a failed child close.
            # Keep this receipt for a later, explicit cleanup retry.
            _LOG.warning("GTE index worker release unconfirmed")
            with self._lock:
                if error.lifecycle.worker is not None:
                    self._unreleased = error.lifecycle
                for project in batch.projects:
                    self._verified.pop(project, None)
                batch.current = "failed"
                batch.failed = 1
            return
        except Exception as error:  # No exception may leave a dead thread marked as indexing.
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
