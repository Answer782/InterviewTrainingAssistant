"""Optional CPU ONNX semantic index for the bounded answer library.

The lexical matcher remains the first safety gate.  This module only adds a
local paraphrase signal for dynamic knowledge cards; it can never authorize a
personal ``LOCAL_FINAL`` card by itself.  The model and index are immutable
runtime data, loaded lazily so tests and CPU-only installations remain usable
without a network request.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .semantic_encoder import (
    LocalEncoderAssetMismatch,
    LocalSemanticEncoder,
    normalize_embedding_rows,
    read_tokenizer_asset,
    snapshot_onnx_model,
    validate_encoder_options,
)


@dataclass(frozen=True, slots=True)
class SemanticHit:
    entry_id: str
    pattern: str
    score: float


def sha256_file(path: Path, *, check_cancelled=None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            if check_cancelled is not None:
                check_cancelled()
            digest.update(block)
    return digest.hexdigest()


def read_semantic_rows(path: Path):
    """Read and validate the stored rows independently of the query encoder."""
    with np.load(path, allow_pickle=False) as data:
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        entry_ids = tuple(str(value) for value in data["entry_ids"].tolist())
        patterns = tuple(str(value) for value in data["patterns"].tolist())
        raw_metadata = data["metadata"].item()
    metadata = json.loads(str(raw_metadata))
    if not isinstance(metadata, dict):
        raise ValueError("semantic index metadata is not an object")
    if vectors.ndim != 2 or len(entry_ids) != vectors.shape[0] or len(patterns) != vectors.shape[0]:
        raise ValueError("semantic index rows are inconsistent")
    return normalize_embedding_rows(vectors), entry_ids, patterns, metadata


def semantic_encoder_options(metadata: dict[str, object]) -> tuple[int, str | None, str | None]:
    """Decode the same stored encoder options for archive validation and runtime."""
    max_length = int(metadata.get("max_length", 256))
    model_sha256 = str(metadata.get("model_sha256", "")) or None
    tokenizer_sha256 = str(metadata.get("tokenizer_sha256", "")) or None
    validate_encoder_options(max_length, model_sha256, tokenizer_sha256)
    return max_length, model_sha256, tokenizer_sha256


def semantic_answer_library_sha256(metadata: dict[str, object]) -> str:
    """Read the index's answer digest, including the older metadata spelling."""
    return str(metadata.get("answer_library_sha256", metadata.get("pack_sha256", ""))).strip().lower()


def _normalise_pack_epoch(value: object) -> str:
    """Keep generation comparison deterministic while accepting legacy blanks."""
    return str(value or "").strip().lower()


class SemanticOnnxIndex:
    """Load a precomputed vector index and encode only the current question.

    ``SemanticOnnxIndex`` is intentionally reusable because answer libraries
    keep one optional semantic layer around for the lifetime of a session.
    The first implementation cached a failed ``load`` forever, though.  When
    a staged material import replaced the model or index, that object could
    therefore remain permanently unavailable.  A pack epoch is a cheap,
    explicit generation fence.  Owners call :meth:`bind_generation` when a
    candidate is ready to be activated and a changed epoch clears all derived
    state before the next load.
    """

    def __init__(self, index_path: Path, model_path: Path, *, pack_epoch: str = "") -> None:
        self.index_path = Path(index_path)
        self.model_path = Path(model_path)
        self._pack_epoch = _normalise_pack_epoch(pack_epoch)
        self._base_pack_epoch = self._pack_epoch
        # A scoped runtime epoch may be derived from the manifest epoch after
        # the index is loaded. Keep both identities acceptable for metadata
        # validation while the rows remain fenced to the current object.
        self._accepted_pack_epochs: set[str] = ({self._pack_epoch} if self._pack_epoch else set())
        self._session = None
        self._tokenizer = None
        self._input_names: frozenset[str] = frozenset()
        self._vectors: np.ndarray | None = None
        self._entry_ids: tuple[str, ...] = ()
        self._patterns: tuple[str, ...] = ()
        self._metadata: dict[str, object] = {}
        self._loaded = False
        self._load_attempted = False
        self._load_lock = threading.RLock()
        self._load_error = ""
        self._encoder: LocalSemanticEncoder | None = None

    @property
    def available(self) -> bool:
        return self._loaded and self._vectors is not None and bool(self._entry_ids)

    @property
    def load_error(self) -> str:
        return self._load_error

    @property
    def pack_epoch(self) -> str:
        """The generation currently bound to this optional index."""
        return self._pack_epoch

    @property
    def generation(self) -> str:
        """Alias used by diagnostics that display all generation fences."""
        return self._pack_epoch

    @property
    def metadata(self) -> dict[str, object]:
        return dict(self._metadata)

    def diagnostics(self) -> dict[str, object]:
        """Return non-sensitive load state for startup and scene diagnostics."""
        return {
            "pack_epoch": self._pack_epoch,
            "loaded": bool(self._loaded),
            "load_attempted": bool(self._load_attempted),
            "load_error": self._load_error,
        }

    def bind_generation(self, pack_epoch: str, *, reason: str = "pack_generation_changed") -> bool:
        """Bind this object to one pack generation.

        The return value reports whether the bound generation changed.  The
        first bind only records the generation.  A later bind invalidates all
        loaded vectors and failure state atomically under the same lock used
        by :meth:`load`.  The process-wide encoder session is retained because
        pack epochs identify evidence rows, while model assets are shared.
        """
        generation = _normalise_pack_epoch(pack_epoch)
        with self._load_lock:
            if generation == self._pack_epoch:
                return False
            previous = self._pack_epoch
            self._pack_epoch = generation
            self._accepted_pack_epochs = {
                value for value in (self._base_pack_epoch, generation) if value
            }
            # An empty initial generation is an unbound legacy caller.  If it
            # already attempted a load, clear that result so the newly bound
            # generation gets a fresh asset check.
            changed = bool(previous or self._load_attempted)
            if changed:
                # A pack epoch changes the rows and their ownership.  The
                # model asset is process-wide and remains immutable across
                # pack generations, so retain its native session and avoid a
                # needless ONNX reinitialization.
                self._invalidate_locked(reason, preserve_encoder=True)
            return changed

    def load(self) -> bool:
        with self._load_lock:
            return self._load_once()

    def invalidate(self, *, reason: str = "invalidated") -> None:
        """Forget a failed or stale load so a new material generation can retry.

        The index object is intentionally reusable across project preparation,
        but a failed first load must not poison later asset replacement.  The
        lock keeps invalidation atomic with ``load`` and clears all derived
        arrays before the next generation is allowed to publish.
        """
        with self._load_lock:
            self._invalidate_locked(reason)

    def _invalidate_locked(self, reason: str, *, preserve_encoder: bool = False) -> None:
        """Clear derived state while ``_load_lock`` is held."""
        if not preserve_encoder:
            self._session = None
            self._tokenizer = None
            self._input_names = frozenset()
            self._encoder = None
        self._vectors = None
        self._entry_ids = ()
        self._patterns = ()
        self._metadata = {}
        self._loaded = False
        self._load_attempted = False
        self._load_error = str(reason or "invalidated")

    def _load_once(self) -> bool:
        if self._load_attempted:
            return self.available
        self._load_attempted = True
        try:
            if not self.index_path.is_file() or not self.model_path.is_file():
                self._load_error = "semantic index or ONNX model is absent"
                return False
            self._vectors, self._entry_ids, self._patterns, self._metadata = read_semantic_rows(self.index_path)
            declared_epoch = _normalise_pack_epoch(self._metadata.get("pack_epoch", ""))
            if (self._pack_epoch and declared_epoch
                    and declared_epoch not in self._accepted_pack_epochs):
                raise ValueError("semantic index pack epoch differs from current generation")
            self._load_session()
            if self._encoder is None:
                raise ValueError("semantic encoder is absent")
            probe = self._encoder.encode(['资料包维度校验'])
            if probe.shape != (1, self._vectors.shape[1]):
                raise ValueError("semantic index dimension differs from encoder output")
            self._loaded = True
            self._load_error = ""
            return self.available
        except Exception as exc:  # optional enhancement must never break startup
            self._load_error = "encoder_asset_mismatch" if isinstance(exc, LocalEncoderAssetMismatch) else type(exc).__name__
            self._vectors = None
            self._entry_ids = ()
            self._patterns = ()
            self._metadata = {}
            self._encoder = None
            return False

    def _load_session(self) -> None:
        max_length, model_sha256, tokenizer_sha256 = semantic_encoder_options(self._metadata)
        tokenizer_path = _find_tokenizer_path(self.model_path)
        self._encoder = LocalSemanticEncoder.shared(
            self.model_path, tokenizer_path, max_length=max_length,
            model_sha256=model_sha256, tokenizer_sha256=tokenizer_sha256,
        )

    @property
    def encoder(self) -> LocalSemanticEncoder:
        if not self.load() or self._encoder is None:
            raise RuntimeError(self._load_error or "semantic encoder unavailable")
        return self._encoder

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.encoder.encode(texts)

    def search(self, query: str, *, limit: int = 32) -> tuple[SemanticHit, ...]:
        if not str(query or "").strip() or not self.load() or self._vectors is None:
            return ()
        vector = self._encode([query])[0]
        scores = self._vectors @ vector
        count = min(max(1, int(limit)), scores.size)
        indices = np.argpartition(-scores, count - 1)[:count]
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        return tuple(
            SemanticHit(self._entry_ids[int(index)], self._patterns[int(index)], float(scores[int(index)]))
            for index in indices
        )


def build_semantic_index(
    records: Iterable[tuple[str, str]],
    *,
    model_path: Path,
    output_path: Path,
    pack_sha256: str = "",
    batch_size: int = 32,
    max_length: int = 256,
    metadata_extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Encode records once for runtime's query-only semantic lookup."""

    records = tuple((str(entry_id), str(pattern).strip()) for entry_id, pattern in records if str(pattern).strip())
    if not records:
        raise ValueError("cannot build an empty semantic index")
    model_path = Path(model_path)
    output_path = Path(output_path)
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except Exception as exc:  # pragma: no cover - optional build dependency
        raise RuntimeError("tokenizers/onnxruntime unavailable") from exc
    tokenizer_path = _find_tokenizer_path(model_path)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(str(tokenizer_path))
    tokenizer_bytes = read_tokenizer_asset(tokenizer_path)
    tokenizer_hash = hashlib.sha256(tokenizer_bytes).hexdigest()
    tokenizer = Tokenizer.from_buffer(tokenizer_bytes)
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.enable_padding(length=max_length, pad_id=0, pad_token="[PAD]")
    with snapshot_onnx_model(model_path) as (snapshot, model_hash):
        session = ort.InferenceSession(str(snapshot), providers=["CPUExecutionProvider"])
        session.disable_fallback()
    vectors: list[np.ndarray] = []
    for start in range(0, len(records), max(1, int(batch_size))):
        batch = records[start : start + max(1, int(batch_size))]
        encoded = tokenizer.encode_batch([pattern for _entry_id, pattern in batch])
        all_inputs = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
        }
        input_names = frozenset(item.name for item in session.get_inputs())
        inputs = {name: value for name, value in all_inputs.items() if name in input_names}
        output = np.asarray(session.run(None, inputs)[0], dtype=np.float32)
        if output.ndim == 3:
            output = output[:, 0, :]
        elif output.ndim != 2:
            raise ValueError(f"unexpected ONNX embedding rank: {output.ndim}")
        if output.shape[0] != len(batch):
            raise ValueError("ONNX embedding row count differs from batch size")
        vectors.append(normalize_embedding_rows(output))
    matrix = np.concatenate(vectors, axis=0).astype(np.float32, copy=False)
    metadata = {
        "schema_version": 1,
        "model": "Xenova/bge-small-zh-v1.5",
        "model_sha256": model_hash,
        "pack_sha256": pack_sha256,
        "pooling": "cls",
        "max_length": max_length,
        "record_count": len(records),
        "embedding_dimension": int(matrix.shape[1]),
        "tokenizer_sha256": tokenizer_hash,
        "input_names": sorted(input_names),
    }
    if metadata_extra:
        # Builders for strict interview packs may bind the immutable index to
        # the owning project, but the encoder determines the asset hashes.
        for key, value in metadata_extra.items():
            name = str(key)
            if name not in {"model_sha256", "tokenizer_sha256"}:
                metadata[name] = value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    np.savez_compressed(
        temporary,
        vectors=matrix,
        entry_ids=np.asarray([entry_id for entry_id, _pattern in records]),
        patterns=np.asarray([pattern for _entry_id, pattern in records]),
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    generated = Path(f"{temporary}.npz")
    generated.replace(output_path)
    return metadata


def _find_tokenizer_path(model_path: Path) -> Path:
    """Resolve the tokenizer beside either an ONNX file or model directory.

    Hugging Face exports normally place ``model.onnx`` under an ``onnx``
    subdirectory while ``tokenizer.json`` stays at the model root.  Keeping a
    same-directory candidate first also supports flat test fixtures and makes
    the loader portable across packaged layouts.
    """

    model_path = Path(model_path)
    candidates = (
        model_path.parent / "tokenizer.json",
        model_path.parent.parent / "tokenizer.json",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), candidates[0])


__all__ = ["SemanticHit", "SemanticOnnxIndex", "build_semantic_index", "sha256_file"]
