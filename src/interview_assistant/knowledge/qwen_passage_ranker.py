"""Optional Qwen ranking for the active pack, using an owned loopback process."""

import asyncio
from dataclasses import replace
from hashlib import sha256
import logging
from pathlib import Path
import socket
import subprocess
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from time import monotonic
from uuid import uuid4
from zipfile import BadZipFile

import httpx
import numpy as np

from .context_retriever import _check_retrieval_cancelled, _run_retrieval
from .passage_index import PassageIndex, aliases_for_passages, encode_batches, passage_title
from .passage_nomination import nomination_views
from .passage_retriever import _spoken_query_focus, _trailing_request
from .question_intents import explicit_question_parts, requests_personal_intro_material
from .qwen_model_files import QWEN_WEIGHTS_SHA256, check_component_path, qwen_runtime, verify_qwen_runtime
from .semantic_encoder import normalize_embedding_rows

_LOG = logging.getLogger(__name__)
_DIMENSIONS = 2560
_MAX_VECTORS = 5800
_MAX_TAIL_VIEWS = 512
_QUERY = ("Instruct: Given an interview question, retrieve passages from the current material pack "
          "that contain evidence needed to answer it.\nQuery: ")
_VIEW_BYTES = 720


class QwenPassageRanker:
    """Keep GTE available while the enhanced model prepares its same-pack index."""

    def __init__(self, prepared, retriever, models: Path):
        self._prepared = prepared
        self._retriever = retriever
        self._models = models
        self._stop = Event()
        self._process_lock = Lock()
        self._process = None
        self._client = None
        self._index = None
        self._tails = None
        self._loading = None

    def start(self) -> None:
        self._loading = asyncio.create_task(self._prepare_in_background())

    async def _prepare_in_background(self) -> None:
        try:
            self._index = await _run_retrieval(self._prepare_with_tails)
        except (OSError, RuntimeError, ValueError, MemoryError, httpx.HTTPError) as error:
            _LOG.warning("Qwen passage model unavailable: %s", type(error).__name__)
            await asyncio.to_thread(self._close_process)

    def _check_stop(self) -> None:
        _check_retrieval_cancelled()
        if self._stop.is_set():
            raise asyncio.CancelledError

    def _prepare_with_tails(self) -> PassageIndex | None:
        index = self._prepare()
        if index is None:
            return None
        rows, texts = [], []
        for row, item in enumerate(self._retriever._chunks):
            for offset in range(320, len(item.text) - 80, 320):
                rows.append(row)
                texts.append(f"{passage_title(item)}\n{item.text[offset:offset + 400]}")
            if len(rows) >= _MAX_TAIL_VIEWS:
                break
        if rows:
            self._tails = (np.asarray(rows[:_MAX_TAIL_VIEWS], dtype=np.int32),
                           encode_batches(self._retriever.encoder, tuple(texts[:_MAX_TAIL_VIEWS]),
                                          check_cancelled=self._check_stop))
        return index

    def _prepare(self) -> PassageIndex | None:
        runtime = qwen_runtime(self._models)
        if runtime is None:
            return None
        weights, server = runtime
        chunks = self._retriever._chunks
        if not chunks or 2 * len(chunks) > _MAX_VECTORS:
            return None
        aliases = aliases_for_passages(self._retriever, self._prepared.answer_library)
        aliases = aliases[:_MAX_VECTORS - 2 * len(chunks)]
        actual_hash = sha256()
        with weights.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                self._check_stop()
                actual_hash.update(block)
        if actual_hash.hexdigest() != QWEN_WEIGHTS_SHA256:
            raise ValueError("Qwen weights changed")
        verify_qwen_runtime(server.parent, cancelled=self._stop.is_set)
        self._check_stop()
        if not self._launch(weights, server, "99"):
            self._close_process()
            if not self._launch(weights, server, "0"):
                raise RuntimeError("Qwen model did not become ready")
        identity = self._prepared.pack_epoch
        source_ids = tuple(item.evidence_id for item in chunks)
        digest = sha256(f"qwen4b-v1:{QWEN_WEIGHTS_SHA256}:{identity}".encode()).hexdigest()
        cache = weights.parent / "indexes" / f"{digest}.npz"
        check_component_path(cache)
        try:
            with cache.open("rb") as stream:
                return PassageIndex.load(stream, epoch=identity, evidence_ids=source_ids, dimensions=_DIMENSIONS)
        except (FileNotFoundError, ValueError, BadZipFile):
            pass
        index = PassageIndex.build(self, chunks, aliases, check_cancelled=self._check_stop)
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

    def _launch(self, weights: Path, server: Path, gpu_layers: str) -> bool:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        secret = uuid4().hex
        with self._process_lock:
            self._check_stop()
            self._process = subprocess.Popen(
                [str(server), "--model", str(weights), "--embedding", "--pooling", "last",
                 "--ctx-size", "4096", "--parallel", "4", "--batch-size", "768", "--ubatch-size", "768",
                 "--host", "127.0.0.1", "--port", str(port), "--api-key", secret, "--n-gpu-layers", gpu_layers],
                cwd=server.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )
            self._client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=6,
                                        trust_env=False, headers={"Authorization": f"Bearer {secret}"})
        deadline = monotonic() + 30
        while self._process.poll() is None and monotonic() < deadline:
            self._check_stop()
            try:
                health = self._client.get("/health", timeout=0.5)
                if health.is_success:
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
        response = self._client.post("/v1/embeddings", json={"input": values})
        response.raise_for_status()
        try:
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("Invalid Qwen embeddings") from error
        if matrix.shape != (len(values), _DIMENSIONS) or not np.isfinite(matrix).all():
            raise ValueError("Invalid Qwen embeddings")
        return normalize_embedding_rows(matrix)

    async def rank(self, query, evidence):
        if self._index is None or not evidence.hits or self._stop.is_set():
            return evidence, ()
        try:
            return await _run_retrieval(self._rank, query, evidence)
        except MemoryError:
            if self._index is not None:
                self._index, self._tails = None, None
                _LOG.warning("Qwen ran out of memory; continuing with GTE for this scene")
                await asyncio.to_thread(self._close_process)
            return evidence, ()
        except (OSError, RuntimeError, ValueError, httpx.HTTPError) as error:
            _LOG.warning("Qwen query fell back to GTE: %s", type(error).__name__)
            return evidence, ()

    def _rank(self, query, evidence):
        index = self._index
        if index is None:
            return evidence, ()
        retriever = self._retriever
        focus = _spoken_query_focus(query)
        leading = ()
        if len(focus.encode("utf-8")) > _VIEW_BYTES - len(_QUERY):
            tail = _trailing_request(query) if focus == query else ""
            if not tail or len(tail.encode("utf-8")) > _VIEW_BYTES - len(_QUERY):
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

    def _close_process(self) -> None:
        with self._process_lock:
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
                self._process.wait(timeout=2)
            if self._client is not None:
                self._client.close()

    async def close(self) -> None:
        self._stop.set()
        await asyncio.to_thread(self._close_process)
        if self._loading is not None:
            await asyncio.gather(self._loading, return_exceptions=True)
