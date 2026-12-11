"""Own the app's Qwen server and warm the latest selected pack off the GUI thread."""

import asyncio
import logging
from statistics import mean
from threading import Condition, Thread
from time import monotonic

import httpx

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


class QwenWarmup:
    """Share one local embedding service across desktop sessions."""

    def __init__(self, paths: RuntimePaths) -> None:
        self._paths = paths
        self._condition = Condition()
        self._selected: QwenEndpoint | None = None
        self._running: QwenEndpoint | None = None
        self._project_id = ""
        self._revision = 0
        self._profile = (True, 1000)
        self._ready_revision = -1
        self._failed_revision = -1
        self._progress = ("loading", 0, 0, monotonic(), 0.0)
        self._pack_caches = {}
        self._verified_indexes = {}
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
            self._indexing_cancelled = False
            if self._selected is not None and self._profile != profile:
                self._suspend()
            if (self._selected is not None and self._selected.ready
                    and self._owner is not None and not self._owner.runtime_alive):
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
            self._revision += 1
            self._progress = ("loading", 0, 0, monotonic(), 0.0)
            if self._warmer is not None:
                self._warmer.request_stop()
            self._notify()
            if self._worker is None:
                self._worker = Thread(target=self._run, name="qwen-app-warmup", daemon=True)
                self._worker.start()

    def prepare_all(self, settings: AppSettings, projects) -> None:
        """Give the selected pack priority and prepare the rest serially."""
        with self._condition:
            self._indexing_cancelled = False
            self.sync(settings)
            if self._selected is None or settings.semantic_retrieval_model != "qwen4b":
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
            if self._revision == self._failed_revision or not self._selected.active:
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
        """Time local Qwen only after the selected project has been prepared."""
        owner = self.ready_owner()
        if owner is None or self.preparation_status() != "ready":
            raise RuntimeError("请等当前项目索引就绪，再测试耗时。")

        async def run():
            async def sample(size, timeout):
                elapsed = []
                if on_sample is not None:
                    on_sample(owner.backend, size)
                for text in timing_questions(size, quick=recommend):
                    started = monotonic()
                    try:
                        await owner._query_vector(text, client=owner._client, timeout=timeout)
                    except httpx.TimeoutException:
                        return None
                    except httpx.HTTPStatusError as error:
                        if error.response.status_code == 400:
                            return None
                        raise
                    elapsed.append(monotonic() - started)
                return mean(elapsed)

            if not recommend:
                size = settings.qwen_query_character_limit
                return owner.backend, size, await sample(size, 75.0), False
            limits = tuple(size for size in QWEN_QUERY_CHARACTER_LIMITS if minimum <= size <= owner.query_profile[0])
            wait, target = settings.qwen_wait_seconds, settings.qwen_recommendation_seconds
            if previous is not None:
                size, elapsed = previous
                first = size * min(target, wait) / elapsed
            else:
                cores = available_logical_cpus()
                first = (max(2000, settings.qwen_query_character_limit) if owner.backend == "gpu"
                         else min(max(500, cores * 125), settings.qwen_query_character_limit))

            async def measure(size):
                return await sample(size, wait)

            best, elapsed = await recommend_timing(limits, target, first, measure, wait=wait)
            return owner.backend, best, elapsed, True

        return asyncio.run(run())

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
            return tuple((path, (stat := path.stat()).st_size, stat.st_mtime_ns) for path in sorted(paths))
        except FileNotFoundError:
            return None

    async def _warm_pack(self, endpoint: QwenEndpoint, revision: int, project: str, *, batch_revision=None) -> bool:
        try:
            prepared = ProjectPackRegistry(self._paths).prepare_current(project)
            pack_key = (project, prepared.pack_epoch)
            known = self._verified_indexes.get(pack_key)
            if known and known == self._file_signature(self._pack_caches.get(pack_key, ())):
                with self._condition:
                    if project == self._project_id and self._revision == revision:
                        self._latest_pack = pack_key
                return True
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
