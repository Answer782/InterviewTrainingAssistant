"""Optional Qwen ranking for the active pack, using an owned loopback process."""

import asyncio
from ctypes import c_byte, c_int
from dataclasses import dataclass, field, replace
from hashlib import sha256
import logging
import re
from multiprocessing import get_context
from pathlib import Path
import socket
import ssl
import subprocess
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from time import monotonic
from uuid import uuid4
from zipfile import BadZipFile

import httpx
import numpy as np

from ..config import DEFAULT_QWEN_WAIT_SECONDS
from ..cpu_availability import available_logical_cpus
from ..domain import Evidence
from .context_retriever import _check_retrieval_cancelled, _run_retrieval
from .passage_index import (
    GTE_MODEL_SHA256, GTE_TOKENIZER_SHA256, PassageIndex, aliases_for_passages, encode_batches, passage_title,
    valid_unit_rows,
)
from .passage_nomination import nomination_views
from .passage_retriever import _spoken_query_focus, _trailing_request
from .question_intents import _REQUEST_NEAR_END, explicit_question_parts, requests_personal_intro_material
from .qwen_model_files import (
    QWEN_WEIGHTS_SHA256, check_component_path, qwen_component, qwen_runtime, verify_qwen_runtime,
)
from .semantic_encoder import normalize_embedding_rows

_LOG = logging.getLogger(__name__)
_DIMENSIONS = 2560
_MAX_VECTORS = 5800
_MAX_TAIL_VIEWS = 512
_QUERY = ("Instruct: Given an interview question, retrieve passages from the current material pack "
          "that contain evidence needed to answer it.\nQuery: ")
_VIEW_BYTES = 720
_UNPUNCTUATED_TAIL_BYTES = 384

_MODEL_ERRORS = (OSError, RuntimeError, ValueError, MemoryError, httpx.HTTPError)
_GPU_DEVICE = re.compile(r"^\s+((?:Vulkan|CUDA)\d+):")
_QUERY_PROFILES = ((1000, 1024, 768), (3000, 4096, 4096), (6000, 8192, 8192))
# The pinned causal embedding runtime can process a long query in several
# batches. Allocating a whole 8192-token GPU batch can spill even a short
# question into shared RAM. Keep the context intact, including its last token.
_GPU_BATCH_LIMIT = 2048


def _loopback_context():
    # HTTPX otherwise loads a public CA bundle synchronously for every local
    # HTTP query. Only the fixed loopback endpoint uses this empty trust store.
    return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def qwen_query_profile(characters: int) -> tuple[int, int, int]:
    """Return the supported character ceiling, slot context, and token batch."""
    return next(profile for profile in _QUERY_PROFILES if characters <= profile[0])


@dataclass(frozen=True, slots=True)
class QwenQueryRanking:
    order: tuple[Evidence, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class QwenEndpoint:
    """An app-owned loopback identity that scene processes can borrow."""

    token: str = field(repr=False)
    _port: c_int = field(repr=False)
    _active: c_byte = field(repr=False)

    @classmethod
    def reserve(cls) -> "QwenEndpoint":
        context = get_context("spawn")
        return cls(uuid4().hex, context.RawValue("i", 0), context.RawValue("b", 1))

    @property
    def port(self) -> int:
        return self._port.value

    @property
    def ready(self) -> bool:
        return self._port.value > 0 and self.active

    @property
    def active(self) -> bool:
        return bool(self._active.value)

    def _publish_ready(self, port: int) -> None:
        self._port.value = port

    def retire(self) -> None:
        """Invalidate this endpoint before its temporary server is closed."""
        self._active.value = 0


class QwenPassageRanker:
    """Keep GTE available while the enhanced model prepares its same-pack index."""

    def __init__(self, prepared, retriever, models: Path, *,
                 endpoint: QwenEndpoint | None = None, owns_endpoint: bool = False, build_index: bool = True,
                 use_gpu: bool = True, query_character_limit: int = 500,
                 query_wait_seconds: float = DEFAULT_QWEN_WAIT_SECONDS, report_progress=None):
        self._prepared = prepared
        self._retriever = retriever
        self._models = models
        self._index_root = qwen_component(models)
        self._endpoint = endpoint
        self._owns_process = endpoint is None or owns_endpoint
        self._build_index = build_index
        self._wait_for_index = True
        self._use_gpu = use_gpu
        self._query_character_limit = query_character_limit
        self._query_wait_seconds = query_wait_seconds
        self.query_profile = qwen_query_profile(query_character_limit)
        self.backend = ""
        self._gpu_device = ""
        self.index_files: set[Path] = set()
        self._report_progress = report_progress
        self._index_work_total = self._index_work_done = 0
        self._logical_cpus = available_logical_cpus()
        self._stop = Event()
        self._process_lock = Lock()
        self._process = None
        self._client = None
        self._index = None
        self._tails = None
        self._loading = None

    def start(self) -> None:
        self._loading = asyncio.create_task(self._prepare_in_background())

    @property
    def runtime_alive(self) -> bool:
        """Observe the original locally owned process without waiting for it."""
        process = self._process
        return process is not None and process.poll() is None

    @property
    def runtime_port(self) -> int | None:
        """Expose only the port of this ranker's own connected loopback client.

        QwenWarmup uses this as a reconciliation point when the server has
        passed its health check but the shared endpoint flag was not published
        before the worker observed readiness. It never discovers or adopts an
        unrelated process.
        """
        client = self._client
        if client is None:
            return None
        try:
            port = client.base_url.port
        except (AttributeError, TypeError, ValueError):
            return None
        return port if isinstance(port, int) and 1 <= port <= 65535 else None

    async def warm_runtime(self) -> bool:
        """Load the app-owned model before any scene or pack needs it."""
        try:
            ready = await _run_retrieval(self._ensure_runtime)
        except _MODEL_ERRORS as error:
            _LOG.warning("Qwen passage model unavailable: %s", type(error).__name__)
            ready = False
        if not ready:
            self.request_stop()
            await asyncio.to_thread(self._close_process)
        return ready

    async def warm_pack(self, *, wait_for_index: bool = True) -> bool:
        self._wait_for_index = wait_for_index
        self.start()
        await self._loading
        return self._index is not None

    async def _prepare_in_background(self) -> None:
        try:
            self._index = await _run_retrieval(self._prepare_with_tails)
        except _MODEL_ERRORS as error:
            _LOG.warning("Qwen passage model unavailable: %s", type(error).__name__)
            await asyncio.to_thread(self._close_process)

    def _check_stop(self) -> None:
        _check_retrieval_cancelled()
        if self._stop.is_set():
            raise asyncio.CancelledError
        if self._endpoint is not None and not self._endpoint.active:
            # App model shutdown after rank's readiness check still leaves GTE usable.
            raise RuntimeError("Qwen app endpoint retired")

    def _prepare_with_tails(self) -> PassageIndex | None:
        index = self._prepare()
        if index is None:
            return None
        # GTE accepts 192 tokens, including the heading. Cover the gap before
        # the former 320-character offset and the final (possibly short) fact.
        chunks = self._retriever._chunks
        views = [(row, offset) for row, item in enumerate(chunks)
                 for offset in range(144, len(item.text) - 16, 144)]
        if views:
            # Spread a bounded cache across the entire pack, not just its first pages.
            if len(views) > _MAX_TAIL_VIEWS:
                views = [views[i] for i in np.linspace(0, len(views) - 1, _MAX_TAIL_VIEWS, dtype=int)]
            texts = tuple(f"{passage_title(chunks[row])[:24]}\n{chunks[row].text[offset:offset + 400]}"
                          for row, offset in views)
            vectors = self._tail_vectors(texts)
            self._check_stop()
            self._tails = (np.asarray([row for row, _ in views], dtype=np.int32), vectors)
            self._retriever._tail_views = self._tails
        return index

    def _tail_vectors(self, texts: tuple[str, ...]) -> np.ndarray:
        """Reuse the verified GTE tail vectors when reopening the same pack."""
        # The GTE encoder changes its padded batch splitting and thread pool at
        # these CPU boundaries. Keep the existing numerical behavior per profile.
        cpu_profile = 2 if self._logical_cpus < 8 else (4 if self._logical_cpus < 16 else 6)
        epoch = self._prepared.pack_epoch
        identity = f"gte-tail-v1:{GTE_MODEL_SHA256}:{GTE_TOKENIZER_SHA256}:{cpu_profile}:{epoch}"
        cache_key = sha256(identity.encode())
        for text in texts:
            body = text.encode()
            cache_key.update(len(body).to_bytes(4, "little"))
            cache_key.update(body)
        path = qwen_component(self._models) / "indexes" / f"{cache_key.hexdigest()}.gte-tails"
        self.index_files.add(path)
        progress = self._report_progress
        completed = 0
        if progress is not None:
            progress("tail", completed, len(texts))

        def batch_completed(count):
            nonlocal completed
            completed += count
            progress("tail", completed, len(texts))

        def encode():
            return encode_batches(self._retriever.encoder, texts, check_cancelled=self._check_stop,
                                  batch_completed=batch_completed if progress is not None else None)
        dimensions = self._retriever.passage_index.body.shape[1]
        size = 32 + len(texts) * dimensions * 4
        self._check_stop()
        try:
            check_component_path(path)
            with path.open("rb") as handle:
                stored = handle.read(size + 1)
            checksum, body = stored[:32], stored[32:]
            if len(stored) == size and sha256(body).digest() == checksum:
                cached = np.frombuffer(body, dtype="<f4").reshape(len(texts), dimensions)
                if valid_unit_rows(cached):
                    return cached
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            return encode()

        vectors = encode()
        body = vectors.astype("<f4", copy=False).tobytes()
        temporary = None
        try:
            path.parent.mkdir(exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix=".gte-tails.tmp", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(sha256(body).digest())
                handle.write(body)
            self._check_stop()
            temporary.replace(path)
        except OSError:
            # A read-only or full model directory can still use the in-memory vectors.
            pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return vectors

    def _prepare(self) -> PassageIndex | None:
        chunks = self._retriever._chunks
        if not chunks or 2 * len(chunks) > _MAX_VECTORS or not self._ensure_runtime():
            return None
        identity = self._prepared.pack_epoch
        source_ids = tuple(item.evidence_id for item in chunks)
        digest = sha256(f"qwen4b-v1:{QWEN_WEIGHTS_SHA256}:{identity}".encode()).hexdigest()
        cache = self._index_root / "indexes" / f"{digest}.npz"
        if not self._build_index:
            # A standby worker is launched only after publication. If the file
            # was removed or corrupted, no producer remains to satisfy a wait.
            if not self._wait_for_index:
                return self._load_cached_index(cache, identity, source_ids)
            return self._wait_for_cached_index(cache, identity, source_ids)
        self.index_files.add(cache)
        cached = self._load_cached_index(cache, identity, source_ids)
        if cached is not None:
            return cached
        aliases = aliases_for_passages(self._retriever, self._prepared.answer_library)
        aliases = aliases[:_MAX_VECTORS - 2 * len(chunks)]
        if self._report_progress is not None:
            headings = tuple(passage_title(item) for item in chunks)
            texts = (*dict.fromkeys(headings), *dict.fromkeys(text for _, text in aliases),
                     *(f"{heading}\n{item.text[:400]}" for heading, item in zip(headings, chunks, strict=True)))
            self._index_work_total = sum(self._index_weight(text) for text in texts)
            self._report_progress("indexing", 0, self._index_work_total)
        index = PassageIndex.build(self, chunks, aliases, check_cancelled=self._check_stop,
                                   reuse_heading_vectors=True)
        self._check_stop()
        cache.parent.mkdir(exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                index.save(stream, epoch=identity, evidence_ids=source_ids)
            self._check_stop()
            temporary.replace(cache)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return index

    @staticmethod
    def _load_cached_index(cache: Path, identity: str, source_ids: tuple[str, ...]) -> PassageIndex | None:
        check_component_path(cache)
        try:
            with cache.open("rb") as stream:
                return PassageIndex.load(stream, epoch=identity, evidence_ids=source_ids, dimensions=_DIMENSIONS)
        except (FileNotFoundError, ValueError, BadZipFile):
            return None

    def _wait_for_cached_index(self, cache: Path, identity: str, source_ids: tuple[str, ...]) -> PassageIndex:
        # A scene can start while the app's warmer is still encoding this pack.
        # Leave GTE in charge until the warmer publishes this exact index.
        observed = None
        while True:
            self._check_stop()
            try:
                status = cache.stat()
            except FileNotFoundError:
                observed = None
            else:
                stamp = (status.st_ino, status.st_size, status.st_mtime_ns)
                if stamp != observed:
                    observed = stamp
                    cached = self._load_cached_index(cache, identity, source_ids)
                    if cached is not None:
                        return cached
            self._stop.wait(0.2)

    def _ensure_runtime(self) -> bool:
        endpoint = self._endpoint
        if not self._owns_process:
            assert endpoint is not None
            while not endpoint.ready:
                self._check_stop()
                self._stop.wait(0.2)
            with self._process_lock:
                self._check_stop()
                if self._client is None:
                    self._client = self._connect(endpoint.port, endpoint.token)
            return True
        if self.runtime_alive:
            return True
        runtime = qwen_runtime(self._models)
        if runtime is None:
            return False
        weights, server = runtime
        self._index_root = weights.parent
        actual_hash = sha256()
        with weights.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                self._check_stop()
                actual_hash.update(block)
        if actual_hash.hexdigest() != QWEN_WEIGHTS_SHA256:
            raise ValueError("Qwen weights changed")
        verify_qwen_runtime(server.parent, cancelled=self._stop.is_set)
        self._check_stop()
        devices = self._available_gpus(server) if self._use_gpu else ()
        for self._gpu_device in devices:
            if self._launch(weights, server, "99"):
                self.backend = "gpu"
                return True
            self._close_process()
        if not self._launch(weights, server, "0"):
            raise RuntimeError("Qwen model did not become ready")
        self.backend = "cpu"
        return True

    @staticmethod
    def _available_gpus(server: Path) -> tuple[str, ...]:
        try:
            result = subprocess.run(
                [str(server), "--list-devices"], cwd=server.parent, timeout=8,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ()
        return tuple(match[1] for line in result.stdout.splitlines() if (match := _GPU_DEVICE.match(line)))

    @staticmethod
    def _connect(port: int, token: str) -> httpx.Client:
        return httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30,
                            trust_env=False, verify=_loopback_context(), headers={"Authorization": f"Bearer {token}"})

    def _launch(self, weights: Path, server: Path, gpu_layers: str) -> bool:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        endpoint = self._endpoint
        secret = endpoint.token if endpoint is not None else uuid4().hex
        # Keep the per-slot context while reducing concurrent work on small CPUs.
        _, context, batch = self.query_profile
        if gpu_layers != "0":
            batch = min(batch, _GPU_BATCH_LIMIT)
        slots = 1 if self._logical_cpus <= 2 or context > 1024 else 4
        threads = str(self._logical_cpus)
        cpu_args = ("--threads", threads, "--threads-batch", threads) if slots == 1 else ()
        device = self._gpu_device if gpu_layers != "0" else "none"
        device_args = ("--device", device) if device else ()
        with self._process_lock:
            self._check_stop()
            self._process = subprocess.Popen(
                [str(server), "--model", str(weights), "--embedding", "--pooling", "last",
                 "--ctx-size", str(context * slots), "--parallel", str(slots),
                 "--batch-size", str(batch), "--ubatch-size", str(batch),
                 *cpu_args, *device_args,
                 "--host", "127.0.0.1", "--port", str(port), "--api-key", secret, "--n-gpu-layers", gpu_layers],
                cwd=server.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )
            self._client = self._connect(port, secret)
        deadline = monotonic() + 30
        while self._process.poll() is None and monotonic() < deadline:
            self._check_stop()
            try:
                health = self._client.get("/health", timeout=0.5)
                if health.is_success:
                    if endpoint is not None:
                        with self._process_lock:
                            self._check_stop()
                            endpoint._publish_ready(port)
                    return True
            except httpx.TransportError:
                pass
            self._stop.wait(0.2)
        return False

    def encode(self, texts) -> np.ndarray:
        self._check_stop()
        # Index inputs and retrieval views may contain unusually dense symbols.
        # Restrict each embedding view without modifying the source evidence.
        values = [text.encode("utf-8")[:_VIEW_BYTES].decode("utf-8", "ignore") for text in texts]
        if self._logical_cpus > 2 or len(values) <= 2:
            return self._encode_index_batch(values)
        parts = []
        for offset in range(0, len(values), 2):
            self._check_stop()
            parts.append(self._encode_index_batch(values[offset:offset + 2]))
        return np.vstack(parts)

    def _encode_index_batch(self, values):
        result = self._encode_batch(values)
        if self._report_progress is not None and self._index_work_total:
            self._index_work_done += sum(self._index_weight(text) for text in values)
            self._report_progress("indexing", self._index_work_done, self._index_work_total)
        return result

    @staticmethod
    def _index_weight(text: str) -> int:
        return 24 + len(text.encode("utf-8")[:_VIEW_BYTES].decode("utf-8", "ignore").encode("utf-8"))

    def _encode_batch(self, values: list[str]) -> np.ndarray:
        response = self._client.post("/v1/embeddings", json={"input": values})
        response.raise_for_status()
        return self._embedding_rows(response, len(values))

    @staticmethod
    def _embedding_rows(response: httpx.Response, count: int) -> np.ndarray:
        try:
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            # Each vector must map to its exact input before the passage index
            # is saved. Shape alone cannot detect duplicate or missing ordinals.
            if len(rows) != count or any(
                type(row["index"]) is not int or row["index"] != index
                for index, row in enumerate(rows)
            ):
                raise ValueError("Invalid Qwen embedding indices")
            matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("Invalid Qwen embeddings") from error
        if matrix.shape != (count, _DIMENSIONS) or not np.isfinite(matrix).all():
            raise ValueError("Invalid Qwen embeddings")
        return normalize_embedding_rows(matrix)

    async def rank_query(self, question: str) -> QwenQueryRanking | None:
        """Rank against the ready pack independently of the GTE result."""
        index, client = self._index, self._client
        if (index is None or client is None or self._stop.is_set()
                or (self._endpoint is not None and not self._endpoint.ready)):
            return None
        query = _spoken_query_focus(question[-self._query_character_limit:])
        try:
            async with asyncio.timeout(self._query_wait_seconds):
                vectors = await self._query_vector(query, client=client, timeout=self._query_wait_seconds)
                self._check_stop()
                retriever = self._retriever
                body, _, heading = index.score_components(vectors)
                semantic = 0.55 * body[0] + 0.45 * heading[0]
                ranking = np.argsort(-(semantic + 0.20 * retriever._specific_terms(query)), kind="stable")
                return QwenQueryRanking(tuple(retriever._chunks[i] for i in ranking), float(semantic[ranking[0]]))
        except (TimeoutError, httpx.TimeoutException):
            self._query_timed_out()
            return None
        except MemoryError:
            await self._disable_after_memory_error()
            return None
        except _MODEL_ERRORS as error:
            _LOG.debug("Qwen query skipped: %s", type(error).__name__)
            return None

    def _query_timed_out(self) -> None:
        _LOG.debug("Qwen query exceeded the local wait limit")

    async def _query_vector(self, query: str, *, client: httpx.Client, timeout: float) -> np.ndarray:
        async with httpx.AsyncClient(base_url=client.base_url, headers=client.headers,
                                     timeout=timeout, trust_env=False, verify=_loopback_context()) as search:
            response = await search.post("/v1/embeddings", json={"input": [_QUERY + query]})
            response.raise_for_status()
            return self._embedding_rows(response, 1)

    async def rank(self, query, evidence, *, allow_unpunctuated_tail=False):
        if (self._index is None or not evidence.hits or self._stop.is_set()
                or (self._endpoint is not None and not self._endpoint.ready)):
            return evidence, ()
        try:
            return await _run_retrieval(self._rank, query, evidence, allow_unpunctuated_tail)
        except MemoryError:
            await self._disable_after_memory_error()
            return evidence, ()
        except (OSError, RuntimeError, ValueError, httpx.HTTPError) as error:
            _LOG.warning("Qwen query fell back to GTE: %s", type(error).__name__)
            return evidence, ()

    def _rank(self, query, evidence, allow_unpunctuated_tail=False):
        index = self._index
        if index is None:
            return evidence, ()
        retriever = self._retriever
        focus = _spoken_query_focus(query)
        leading = ()
        view_bytes = _VIEW_BYTES - len(_QUERY)
        focus_bytes = focus.encode("utf-8")
        if len(focus_bytes) > view_bytes:
            tail = _trailing_request(query) if focus == query else ""
            if allow_unpunctuated_tail and focus == query and not tail and _REQUEST_NEAR_END.search(query[-56:]):
                # A long ASR turn can lack a sentence break before its final question.
                view = focus_bytes[-min(view_bytes, _UNPUNCTUATED_TAIL_BYTES):].decode("utf-8", "ignore")
                tail = _spoken_query_focus(view)
            if not tail or len(tail.encode("utf-8")) > view_bytes:
                return evidence, ()
            # A tail view can omit earlier requests. Keep their GTE leads in
            # front and use the 4B scores to place the late evidence next.
            leading = evidence.hits[:max(4, 2 * len(explicit_question_parts(query)))]
            focus = tail
        query = focus
        explicit = explicit_question_parts(query)
        views, personal = nomination_views(query, explicit, retriever._topic_anchors)
        intro = requests_personal_intro_material(query)
        clauses = tuple(dict.fromkeys(view for view in views if view != query))[:6] if explicit or personal or intro else ()
        forms = (query, *clauses)
        vectors = self.encode(tuple(_QUERY + form for form in forms))
        body, _, heading = index.score_components(vectors)
        lexical = np.stack([retriever._specific_terms(form) for form in forms])
        scores = 0.55 * body + 0.45 * heading + 0.20 * lexical
        ranking = tuple(retriever._chunks[i] for i in np.argsort(-scores[0], kind="stable"))
        key = retriever._fact_keys
        retained = evidence.hits[:16] if evidence.retrieval_mode in {"MULTI_ANCHORED", "PERSONAL_CORE"} else ()
        selected = {}
        for item in (*retained, *ranking[:16], *evidence.hits):
            selected.setdefault(key.get(item.evidence_id, item.evidence_id), item)
        primary = tuple(selected.values())
        restored = dict(tuple(selected.items())[:4])
        additional = self._tail_matches(forms) if clauses else ()
        if clauses:
            local = np.argsort(-scores[1:], axis=1, kind="stable")[:, :4].T.ravel()
            additional = (*additional, *(retriever._chunks[i] for i in local))
        for item in additional:
            restored.setdefault(key[item.evidence_id], item)
            if len(restored) >= 10:
                break
        for item in primary:
            restored.setdefault(key.get(item.evidence_id, item.evidence_id), item)
        hits = tuple(restored.values())
        if personal or intro:
            verified = retriever.verified_profile_evidence_ids()
            complement = next((item for item in ranking if item.evidence_id in verified
                               and key[item.evidence_id] not in restored), None)
            if complement is not None:
                hits = (*hits[:12], complement, *hits[12:])
        if leading:
            ordered = {}
            for item in (*leading, *hits):
                ordered.setdefault(key[item.evidence_id], item)
            hits = tuple(ordered.values())
        return replace(evidence, hits=hits), ranking

    def _tail_matches(self, forms):
        tails = self._tails
        if tails is None:
            return ()
        retriever = self._retriever
        rows, vectors = tails
        encoded = retriever.encoder.encode(forms)
        tail = encoded @ vectors.T
        prefix = encoded @ retriever.passage_index.body[rows].T
        qualifying = np.where((tail >= 0.625) & (tail - prefix >= 0.035), tail, 0).max(axis=0)
        matches = {}
        for position in np.argsort(-qualifying, kind="stable"):
            if qualifying[position] == 0 or len(matches) == 2:
                break
            row = rows[position]
            matches.setdefault(row, retriever._chunks[row])
        return tuple(matches.values())

    async def _disable_after_memory_error(self) -> None:
        if self._index is not None:
            self._release_index()
            _LOG.warning("Qwen ran out of memory; continuing with GTE for this scene")
            await asyncio.to_thread(self._close_process)

    def _release_index(self) -> None:
        if self._tails is not None and getattr(self._retriever, "_tail_views", None) is self._tails:
            self._retriever._tail_views = None
        self._index, self._tails = None, None

    def _close_process(self) -> None:
        with self._process_lock:
            try:
                if self._owns_process and self._process is not None and self._process.poll() is None:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=2)
            finally:
                if self._client is not None:
                    self._client.close()
                    self._client = None

    def request_stop(self) -> None:
        self._stop.set()
        if self._owns_process and self._endpoint is not None:
            self._endpoint.retire()

    async def close(self) -> None:
        self.request_stop()
        await asyncio.to_thread(self._close_process)
        if self._loading is not None:
            await asyncio.gather(self._loading, return_exceptions=True)
        self._release_index()
