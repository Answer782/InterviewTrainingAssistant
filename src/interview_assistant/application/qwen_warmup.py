"""Own the app's Qwen server and warm the latest selected pack off the GUI thread."""

import asyncio
import logging
from statistics import mean
from threading import Condition, Thread
from time import monotonic

from ..config import QWEN_QUERY_CHARACTER_LIMITS, AppSettings
from ..cpu_availability import available_logical_cpus
from ..knowledge.passage_retriever import prepared_passage_retriever
from ..knowledge.project_registry import ProjectPackRegistry
from ..knowledge.qwen_model_files import check_component_path
from ..knowledge.qwen_passage_ranker import (
    QwenEndpoint,
    QwenPassageRanker,
    qwen_query_profile,
)
from ..paths import RuntimePaths
from .semantic_timing import recommend_timing, timing_questions

_LOG = logging.getLogger(__name__)


class _TimingRanker(QwenPassageRanker):
    """A timing-only borrower. A GTE fallback must not look like fast Qwen."""

    returned = False
    timed_out = False

    def _query_timed_out(self):
        self.timed_out = True
        super()._query_timed_out()

    async def rank_query(self, question):
        ranking = await super().rank_query(question)
        self.returned = ranking is not None
        return ranking


class QwenWarmup:
    """Share one local embedding service across desktop sessions."""

    def __init__(self, paths: RuntimePaths, *, priority=None) -> None:
        self._paths = paths
        self._priority = priority
        self._condition = Condition()
        self._selected: QwenEndpoint | None = None
        self._running: QwenEndpoint | None = None
        self._project_id = ""
        self._revision = 0
        self._profile = (True, 1000)
        self._ready_revision = -1
        self._failed_revision = -1
        self._standby_recovery_revision = -1
        self._progress = ("loading", 0, 0, monotonic(), 0.0)
        self._pack_caches = {}
        self._verified_indexes = {}
        self._verified_sources = {}
        self._latest_pack = None
        self._keep_indexes = False
        self._batch_pending = []
        self._batch_revision = 0
        self._indexing_cancelled = False
        self._batch_total = self._batch_finished = self._batch_failed = 0
        self._batch_project = ""
        self._closed = False
        self._worker: Thread | None = None
        self._owner: QwenPassageRanker | None = None
        self._warmer: QwenPassageRanker | None = None
        self._wake: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None

    @property
    def endpoint(self) -> QwenEndpoint | None:
        """Return the selected service address, including during cold startup."""
        with self._condition:
            return self._selected

    def sync(self, settings: AppSettings, *, refresh: bool = False, exact_profile: bool = False) -> None:
        """Apply a saved model or project selection and wake the background owner."""
        with self._condition:
            if self._closed:
                return
            self._keep_indexes = settings.qwen_keep_project_indexes
            if settings.semantic_retrieval_model != "qwen4b":
                self._indexing_cancelled = False
                self._project_id = settings.active_project_id
                if self._selected is not None:
                    self._suspend()
                return
            ceiling = qwen_query_profile(settings.qwen_query_character_limit)[0]
            profile = (settings.qwen_use_gpu, ceiling)
            if (not exact_profile and self._selected is not None and self._profile[0] == profile[0]
                    and self._profile[1] >= ceiling):
                profile = self._profile
            if (self._indexing_cancelled and not refresh and not exact_profile
                    and self._project_id == settings.active_project_id
                    and self._profile[0] == settings.qwen_use_gpu and self._profile[1] >= ceiling):
                return
            # The desktop replays prepare_all after the old standby retires.
            # A replacement that already failed must not get another restart
            # from that handoff. An explicit retry uses refresh=True.
            if (not refresh and not exact_profile and self._selected is not None
                    and self._standby_recovery_revision == self._revision
                    and self._project_id == settings.active_project_id and self._profile == profile):
                return
            self._indexing_cancelled = False
            if self._selected is not None and self._profile != profile:
                self._suspend()
            if self._runtime_exited():
                self._suspend()
            project = settings.active_project_id
            changed_pack = project != self._project_id or refresh
            if (not changed_pack and self._selected is not None and self._selected.active
                    and self._failed_revision != self._revision):
                return
            if self._selected is None or not self._selected.active:
                endpoint = self._reserve_endpoint()
                if endpoint is None:
                    return
                self._selected = endpoint
            self._project_id = project
            self._profile = profile
            self._start_revision()

    def _start_revision(self) -> None:
        self._revision += 1
        self._progress = ("loading", 0, 0, monotonic(), 0.0)
        if self._warmer is not None:
            self._warmer.request_stop()
        self._notify()
        if self._worker is None:
            self._worker = Thread(target=self._run, name="qwen-app-warmup", daemon=True)
            self._worker.start()

    def _runtime_exited(self) -> bool:
        # Only the process that published this endpoint can revoke its
        # readiness. A retiring owner can overlap a new reservation.
        return (self._selected is not None and self._selected is self._running
                and self._selected.ready and self._owner is not None and not self._owner.runtime_alive)

    def recover_standby(self, settings: AppSettings) -> None:
        """Replace a lost, previously ready service once while the desktop is idle."""
        with self._condition:
            if (self._closed or self._indexing_cancelled or settings.semantic_retrieval_model != "qwen4b"
                    or self._revision != self._ready_revision
                    or self._revision in (self._failed_revision, self._standby_recovery_revision)
                    or not self.matches(settings) or not self._selected.active or not self._runtime_exited()):
                return
            replacement = self._reserve_endpoint()
            if replacement is None:
                self._failed_revision = self._revision
                return
            # Revoke all borrowers first. The existing worker waits for the
            # previous owner to close before it can serve this reservation.
            self._suspend()
            self._selected = replacement
            self._start_revision()
            self._standby_recovery_revision = self._revision

    def prepare_all(self, settings: AppSettings, projects) -> None:
        """Give the selected pack priority and prepare the rest serially."""
        with self._condition:
            self._indexing_cancelled = False
            self.sync(settings)
            if (self._selected is None or settings.semantic_retrieval_model != "qwen4b"
                    or self.preparation_status() == "failed"):
                return
            pending = [project for project in dict.fromkeys(projects) if project and project != self._project_id]
            if self._batch_pending:
                new = [project for project in pending if project not in self._batch_pending]
                self._batch_pending.extend(new)
                self._batch_total += len(new)
                return
            self._batch_revision += 1
            self._batch_pending = pending
            self._batch_total = len(self._batch_pending)
            self._batch_finished = self._batch_failed = 0
            self._notify()

    def cancel_indexing(self):
        """Cancel unpublished indexes and retain a ready scene's model server."""
        with self._condition:
            status = self.preparation_status()
            if not self._batch_pending and status in {"idle", "ready", "failed", "cancelled"}:
                return
            self._indexing_cancelled = True
            if status != "ready":
                self._suspend()
            else:
                self._batch_revision += 1
                self._batch_pending.clear()
                self._batch_total = self._batch_finished
                if self._warmer is not None:
                    self._warmer.request_stop()
                self._notify()

    def indexing_status(self):
        with self._condition:
            active = not self._indexing_cancelled and (
                bool(self._batch_pending) or self.preparation_status() in {"loading", "indexing", "tail"})
            return active, self._indexing_cancelled

    def batch_progress(self):
        with self._condition:
            return (self._batch_project, self._batch_finished, self._batch_total,
                    self._batch_failed, self._stage_progress())

    def preparation_status(self) -> str:
        """Report the selected project and model's current stage."""
        with self._condition:
            if self._selected is None:
                return "cancelled" if self._indexing_cancelled else "idle"
            if self._revision == self._failed_revision or not self._selected.active or self._runtime_exited():
                return "failed"
            if self._revision == self._ready_revision:
                return "ready"
            return self._progress[0] if self._selected.ready else "loading"

    def preparation_progress(self) -> tuple[str, int, int, float | None]:
        """Return the measured work and ETA for the current stage."""
        with self._condition:
            status = self.preparation_status()
            if status not in {"indexing", "tail"}:
                return (status, 1, 1, 0.0) if status == "ready" else (status, 0, 0, None)
            return self._stage_progress()

    def _stage_progress(self):
        stage, done, total, _, rate = self._progress
        remaining = max(0, total - done) / rate if rate and total else None
        return stage, done, total, remaining

    def matches(self, settings: AppSettings) -> bool:
        with self._condition:
            return (self._selected is not None and self._project_id == settings.active_project_id
                    and self._profile[0] == settings.qwen_use_gpu
                    and self._profile[1] >= settings.qwen_query_character_limit)

    def _report_pack_progress(self, endpoint, revision, stage, done, total, *, batch_revision=None):
        with self._condition:
            if (self._selected is not endpoint or self._revision != revision
                    or (batch_revision is not None and self._batch_revision != batch_revision)):
                return
            previous_stage, previous_done, _, updated, rate = self._progress
            now = monotonic()
            if stage == previous_stage and done > previous_done and now > updated:
                measured = (done - previous_done) / (now - updated)
                rate = 0.60 * rate + 0.40 * measured if rate else measured
            else:
                rate = 0.0
            self._progress = (stage, done, total, now, rate)
        if batch_revision is not None and done < total and self._priority is not None:
            # The progress callback runs on the encoder thread. Never hold
            # the desktop's selection lock while waiting for an answer.
            def obsolete():
                return (self._selected is not endpoint or self._revision != revision
                        or self._batch_revision != batch_revision)

            if not self._priority.checkpoint(obsolete):
                raise asyncio.CancelledError
            with self._condition:
                if not obsolete():
                    self._progress = (stage, done, total, monotonic(), rate)

    def ready_owner(self) -> QwenPassageRanker | None:
        """Borrow the warmed process for a user-initiated local timing check."""
        with self._condition:
            owner = self._owner
            if (owner is not None and self._selected is not None and self._running is self._selected and self._selected.ready
                    and owner.backend and owner.runtime_alive):
                return owner
            return None

    def measure(self, settings: AppSettings, *, recommend: bool, minimum: int = QWEN_QUERY_CHARACTER_LIMITS[0],
                previous=None, on_sample=None):
        """Time the actual local hybrid path, borrowing the app's ready server."""
        from .session_requests import SessionRequestFactory

        owner = self.ready_owner()
        endpoint = self.endpoint
        if (owner is None or endpoint is None or self.preparation_status() != "ready"
                or not self.matches(settings)):
            raise RuntimeError("请等当前项目索引就绪，再测试耗时。")
        prepared = ProjectPackRegistry(self._paths).prepare_current(settings.active_project_id)
        retriever = prepared_passage_retriever(prepared, self._paths.models)
        if retriever is None:
            raise RuntimeError("找不到可用的 GTE 索引，请重新建立索引。")
        factory = SessionRequestFactory(prepared, settings, retriever=retriever)
        # Each synthetic input already has its chosen length. Permit every step
        # loaded in this profile, including steps above the current saved limit.
        ranker = _TimingRanker(
            prepared, retriever, self._paths.models, endpoint=endpoint, build_index=False,
            use_gpu=settings.qwen_use_gpu, query_character_limit=owner.query_profile[0],
            query_wait_seconds=settings.qwen_wait_seconds if recommend else 75.0,
        )
        factory._qwen = ranker
        broad = settings.answer_material_strategy == "broad"

        async def run():
            async def sample(size, *, quick=False):
                elapsed = []
                if on_sample is not None:
                    on_sample(owner.backend, size)
                for text in timing_questions(size, quick=quick):
                    if self.ready_owner() is not owner or self.endpoint is not endpoint or not self.matches(settings):
                        raise RuntimeError("测速期间项目或模型已切换，请重新测试。")
                    ranker.returned = False
                    ranker.timed_out = False
                    started = monotonic()
                    await factory._select_material(text, text, "", full_pack=False, images=False, broad=broad)
                    if not ranker.returned:
                        if not ranker.timed_out:
                            # A missing rank can also mean unavailable service,
                            # invalid output, or a retrieval exclusion.
                            raise RuntimeError("qwen_timing_no_ranking")
                        return None
                    elapsed.append(monotonic() - started)
                if self.ready_owner() is not owner or self.endpoint is not endpoint or not self.matches(settings):
                    raise RuntimeError("测速期间项目或模型已切换，请重新测试。")
                return mean(elapsed)

            if not recommend:
                size = settings.qwen_query_character_limit
                return owner.backend, size, await sample(size), False
            limits = tuple(size for size in QWEN_QUERY_CHARACTER_LIMITS if minimum <= size <= owner.query_profile[0])
            wait, target = settings.qwen_wait_seconds, settings.qwen_recommendation_seconds
            if previous is not None and previous[1]:
                size, elapsed = previous
                first = size * min(target, wait) / elapsed
            else:
                cores = available_logical_cpus()
                first = (max(2000, settings.qwen_query_character_limit) if owner.backend == "gpu"
                         else min(max(500, cores * 125), settings.qwen_query_character_limit))

            best, elapsed = await recommend_timing(
                limits, target, first, lambda size: sample(size, quick=True), wait=wait, verify=sample,
            )
            return owner.backend, best, elapsed, True

        async def timed():
            try:
                # A changed/missing index can otherwise leave a borrower waiting
                # indefinitely for a publisher that finished before this check.
                if not await asyncio.wait_for(ranker.warm_pack(), 15.0):
                    raise RuntimeError("无法读取当前项目的 Qwen 索引，请重新建立索引。")
                return await run()
            except TimeoutError as error:
                raise RuntimeError("读取当前项目的 Qwen 索引超时，请重新建立索引。") from error
            finally:
                await factory.close_semantic_model()

        return asyncio.run(timed())

    def stop(self, timeout: float = 5.0) -> bool:
        """Suspend warmup and confirm the server is closed before component removal."""
        with self._condition:
            self._suspend()
            return self._condition.wait_for(lambda: self._running is None and self._owner is None, timeout)

    def close(self, timeout: float = 5.0) -> bool:
        """Stop the server and wait for the app's background owner to exit."""
        self.request_close()
        with self._condition:
            worker = self._worker
        if worker is None:
            return True
        worker.join(timeout)
        with self._condition:
            return not worker.is_alive() and self._owner is None

    def request_close(self) -> None:
        """Begin final shutdown without waiting in the GUI event loop."""
        with self._condition:
            if not self._closed:
                self._closed = True
                self._suspend()

    @staticmethod
    def _reserve_endpoint() -> QwenEndpoint | None:
        try:
            return QwenEndpoint.reserve()
        except OSError as error:
            _LOG.warning("Qwen warmup address unavailable: %s", type(error).__name__)
            return None

    def _notify(self) -> None:
        self._condition.notify_all()
        if self._wake is not None:
            loop, wake = self._wake
            loop.call_soon_threadsafe(wake.set)

    def _suspend(self) -> None:
        if self._selected is not None:
            self._selected.retire()
        self._selected = None
        self._batch_revision += 1
        self._batch_pending.clear()
        self._batch_project = ""
        self._batch_total = self._batch_finished = self._batch_failed = 0
        if self._warmer is not None:
            self._warmer.request_stop()
        if self._owner is not None:
            self._owner.request_stop()
        self._notify()

    def _run(self) -> None:
        try:
            self._run_selected_endpoints()
        finally:
            self._retire_inactive_pack_caches()

    def _run_selected_endpoints(self) -> None:
        previous = None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda retired=previous: self._closed or (
                        self._owner is None and self._selected is not None and self._selected is not retired
                    )
                )
                if self._closed:
                    return
                previous = self._running = self._selected
                revision = self._revision
            try:
                asyncio.run(self._serve(previous))
            except asyncio.CancelledError:
                pass
            except Exception as error:
                _LOG.warning("Qwen application warmup unavailable: %s", type(error).__name__)
            finally:
                previous.retire()
                with self._condition:
                    self._running = None
                    # An install signal can race a failed launch of the missing component.
                    if (self._selected is previous and self._owner is None and not previous.active
                            and self._revision != revision):
                        self._selected = self._reserve_endpoint() or previous
                    self._condition.notify_all()

    async def _serve(self, endpoint: QwenEndpoint) -> None:
        wake = asyncio.Event()
        owner = None
        try:
            with self._condition:
                if self._selected is not endpoint:
                    return
                use_gpu, ceiling = self._profile
                owner = QwenPassageRanker(None, None, self._paths.models, endpoint=endpoint, owns_endpoint=True,
                                          use_gpu=use_gpu, query_character_limit=ceiling)
                self._owner = owner
                self._wake = (asyncio.get_running_loop(), wake)
            if not await owner.warm_runtime():
                with self._condition:
                    if self._selected is endpoint:
                        self._failed_revision = self._revision
                return
            completed_revision = None
            while True:
                with self._condition:
                    if self._selected is not endpoint:
                        return
                    revision, project = self._revision, self._project_id
                    wake.clear()
                    queued = self._batch_pending[0] if self._batch_pending and revision == completed_revision else ""
                    self._batch_project = queued
                    if queued or revision != completed_revision:
                        self._progress = ("indexing", 0, 0, monotonic(), 0.0)
                    batch_revision = self._batch_revision
                if queued:
                    ready = await self._warm_pack(endpoint, revision, queued, batch_revision=batch_revision)
                    with self._condition:
                        if self._batch_project == queued:
                            self._batch_project = ""
                        if (self._selected is endpoint and self._revision == revision
                                and self._batch_revision == batch_revision and self._batch_pending and self._batch_pending[0] == queued):
                            self._batch_pending.pop(0)
                            self._batch_finished += 1
                            self._batch_failed += not ready
                            self._condition.notify_all()
                elif revision == completed_revision:
                    await wake.wait()
                else:
                    completed_revision = revision
                    if project:
                        ready = await self._warm_pack(endpoint, revision, project)
                        with self._condition:
                            if self._selected is endpoint and self._revision == revision:
                                if ready:
                                    self._ready_revision = revision
                                else:
                                    self._failed_revision = revision
        finally:
            # Detach the wakeup callback before asyncio.run closes its loop.
            with self._condition:
                self._wake = None
            if owner is not None:
                await owner.close()
            with self._condition:
                self._owner = None

    @staticmethod
    def _file_signature(paths):
        try:
            return tuple((path, (stat := path.stat()).st_size, stat.st_mtime_ns, stat.st_ino) for path in sorted(paths))
        except FileNotFoundError:
            return None

    async def _warm_pack(self, endpoint: QwenEndpoint, revision: int, project: str, *, batch_revision=None) -> bool:
        try:
            if batch_revision is not None and self._priority is not None:
                # Do not allocate a second GTE encoder for another project
                # while the new scene is still loading its own model.
                def obsolete():
                    return (self._selected is not endpoint or self._revision != revision
                            or self._batch_revision != batch_revision)

                if not await asyncio.to_thread(self._priority.checkpoint, obsolete):
                    return False
            registry = ProjectPackRegistry(self._paths)
            epoch, fingerprint = self._verified_sources.get(project, ("", ""))
            prepared = None
            if fingerprint:
                registry.require_current(project)
            if not fingerprint or registry.material_fingerprint_changed(project, fingerprint):
                prepared = registry.prepare_current(project)
                epoch = prepared.pack_epoch
                fingerprint = getattr(prepared, "material_fingerprint", "")
            pack_key = (project, epoch)
            known = self._verified_indexes.get(pack_key)
            if known and known == self._file_signature(self._pack_caches.get(pack_key, ())):
                self._verified_sources[project] = epoch, fingerprint
                with self._condition:
                    if project == self._project_id and self._revision == revision:
                        self._latest_pack = pack_key
                return True
            if prepared is None:
                prepared = registry.prepare_current(project)
                pack_key = (project, prepared.pack_epoch)
            retriever = prepared_passage_retriever(prepared, self._paths.models)
            if retriever is None:
                return False
            warmer = QwenPassageRanker(
                prepared, retriever, self._paths.models, endpoint=endpoint,
                report_progress=lambda *args: self._report_pack_progress(
                    endpoint, revision, *args, batch_revision=batch_revision),
            )
            try:
                with self._condition:
                    if (self._selected is not endpoint or self._revision != revision
                            or (batch_revision is not None and self._batch_revision != batch_revision)):
                        return False
                    self._warmer = warmer
                    if project == self._project_id:
                        self._latest_pack = pack_key
                ready = await warmer.warm_pack()
                if ready:
                    self._verified_indexes[pack_key] = self._file_signature(warmer.index_files)
                    self._verified_sources[project] = prepared.pack_epoch, getattr(prepared, "material_fingerprint", "")
                return ready
            finally:
                await warmer.close()
                if warmer.index_files:
                    self._pack_caches[pack_key] = set(warmer.index_files)
                with self._condition:
                    self._warmer = None
        except asyncio.CancelledError:
            # Project changes cancel the obsolete index build, keeping the server.
            return False
        except (OSError, RuntimeError, ValueError, MemoryError) as error:
            _LOG.warning("Qwen project warmup unavailable: %s", type(error).__name__)
            return False

    def _retire_inactive_pack_caches(self) -> None:
        """Keep the last selected pack for the next launch and clear other derived files."""
        if self._keep_indexes:
            return
        selected = self._latest_pack if self._latest_pack and self._latest_pack[0] == self._project_id else None
        kept = self._pack_caches.get(selected, set())
        paths = set().union(*self._pack_caches.values()) - kept
        self._pack_caches.clear()
        for path in paths:
            try:
                check_component_path(path)
                path.unlink(missing_ok=True)
            except (OSError, ValueError) as error:
                _LOG.warning("Old Qwen index cleanup failed: %s", type(error).__name__)
