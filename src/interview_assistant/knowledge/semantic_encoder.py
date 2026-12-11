"""Shared local ONNX encoder, independent of any company's evidence index.

Instances share immutable model assets, never text caches or project evidence.
Call from a bounded worker, not the Qt or audio callback thread.
"""
from __future__ import annotations

import hashlib
import os
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, Sequence

import numpy as np

from ..cpu_availability import available_logical_cpus

_ASSET_BYTE_LIMIT = (1 << 31) - 1  # Single-file ONNX protobuf limit.
_FILE_BLOCK_BYTES = 1024 * 1024
# Keep a full seven-view query at the shipped 192-token GTE width intact.
_GTE_LOW_CPU_PADDED_TOKENS = 7 * 192
# The shipped BGE assets accept a variable sequence width and preserve the
# same CLS vector when only trailing padding is omitted.
_BGE_DYNAMIC_PADDING_ASSETS = (
    "69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a",
    "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
)


class LocalEncoderAssetMismatch(ValueError):
    """The verified index names different encoder assets."""


def normalize_embedding_rows(rows: np.ndarray) -> np.ndarray:
    """Normalize float32 embedding rows without overflowing their L2 norms."""
    if rows.ndim != 2 or not rows.size or not np.all(np.isfinite(rows)):
        raise ValueError('Invalid local embeddings')
    # A finite float32 row can have a norm above the float32 range. Keep both
    # the accumulation and division in float64, then verify the stored rows.
    norms = np.sqrt(np.einsum('ij,ij->i', rows, rows, dtype=np.float64))
    if np.any(norms <= 1e-8):
        raise ValueError('Invalid local embeddings')
    normalized = np.empty_like(rows, dtype=np.float32)
    np.divide(rows, norms[:, None], out=normalized)
    squared_norms = np.einsum('ij,ij->i', normalized, normalized, dtype=np.float64)
    if not np.allclose(squared_norms, 1.0, rtol=1e-6, atol=0):
        raise ValueError('Invalid normalized local embeddings')
    return normalized


def read_tokenizer_asset(path: Path) -> bytes:
    """Read bounded tokenizer bytes for hashing and native loading."""
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if not 0 < size <= _ASSET_BYTE_LIMIT:
            raise ValueError("Invalid local encoder asset size")
        payload = handle.read(size)
        if len(payload) != size or handle.read(1):
            raise ValueError("Local encoder asset changed while reading")
    return payload


@contextmanager
def snapshot_onnx_model(path: Path) -> Iterator[tuple[Path, str]]:
    """Stream one verified native input into private, read-only staging."""
    with TemporaryDirectory(prefix="ita-semantic-model-") as work:
        snapshot = Path(work) / "model.onnx"
        digest = hashlib.sha256()
        with path.open("rb") as source, snapshot.open("xb") as target:
            remaining = os.fstat(source.fileno()).st_size
            if not 0 < remaining <= _ASSET_BYTE_LIMIT:
                raise ValueError("Invalid local encoder asset size")
            while remaining:
                block = source.read(min(remaining, _FILE_BLOCK_BYTES))
                if not block:
                    raise ValueError("Local encoder asset changed while reading")
                target.write(block)
                digest.update(block)
                remaining -= len(block)
            if source.read(1):
                raise ValueError("Local encoder asset changed while reading")
        # The private snapshot is isolated from the published model path and
        # is read-only during native loading. TemporaryDirectory reaps it
        # both after successful initialization and after a native error.
        snapshot.chmod(0o400)
        yield snapshot, digest.hexdigest()


def _content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_FILE_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_encoder_options(
    max_length: int, model_sha256: str | None, tokenizer_sha256: str | None,
) -> None:
    """Check encoder settings that do not depend on the installed assets."""
    if not 8 <= max_length <= 1024:
        raise ValueError("Invalid local encoder token limit")
    for identity in (model_sha256, tokenizer_sha256):
        if identity is not None and (
            len(identity) != 64 or any(char not in "0123456789abcdef" for char in identity)
        ):
            raise ValueError("Invalid validated local encoder identity")


class LocalSemanticEncoder:
    _pool: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
    _pool_lock = threading.RLock()

    @classmethod
    def shared(
        cls, model: Path, tokenizer: Path, *, max_length: int = 256,
        model_sha256: str | None = None, tokenizer_sha256: str | None = None,
        pooled_output: str | None = None,
    ):
        validate_encoder_options(max_length, model_sha256, tokenizer_sha256)
        model, tokenizer = Path(model).resolve(strict=True), Path(tokenizer).resolve(strict=True)
        model_hash = _content_hash(model) if model_sha256 is None else model_sha256
        tokenizer_hash = _content_hash(tokenizer) if tokenizer_sha256 is None else tokenizer_sha256
        key = (str(model), model_hash, str(tokenizer), tokenizer_hash, max_length, pooled_output)
        with cls._pool_lock:
            encoder = cls._pool.get(key)
            if encoder is None:
                # The native loaders must consume the bytes whose digests
                # name the encoder. Reopening a verified path can load a
                # same-shaped replacement and misidentify it in the pool.
                tokenizer_bytes = read_tokenizer_asset(tokenizer)
                if hashlib.sha256(tokenizer_bytes).hexdigest() != tokenizer_hash:
                    raise LocalEncoderAssetMismatch("Local encoder asset hash mismatch")
                with snapshot_onnx_model(model) as (snapshot, snapshot_hash):
                    if snapshot_hash != model_hash:
                        raise LocalEncoderAssetMismatch("Local encoder asset hash mismatch")
                    options = {"pooled_output": pooled_output} if pooled_output else {}
                    if (model_hash, tokenizer_hash) == _BGE_DYNAMIC_PADDING_ASSETS:
                        options["dynamic_padding"] = True
                    encoder = cls(snapshot, tokenizer_bytes, max_length=max_length, **options)
                    # The CPU-only session has loaded the model. It cannot
                    # reinitialize providers once staging has been retired.
                    encoder._session.disable_fallback()
                cls._pool[key] = encoder
                return encoder
        # A shared session is bound to its original bytes. Check the current
        # files with a streaming hash before admitting a new consumer.
        if ((model_sha256 is not None and _content_hash(model) != model_hash)
                or (tokenizer_sha256 is not None and _content_hash(tokenizer) != tokenizer_hash)):
            raise LocalEncoderAssetMismatch("Local encoder asset hash mismatch")
        return encoder

    def __init__(self, model: Path, tokenizer: Path | bytes, *, max_length: int,
                 pooled_output: str | None = None, dynamic_padding: bool = False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._lock = threading.Lock()
        self._padded_token_limit = None
        self._tokenizer = (Tokenizer.from_buffer(tokenizer) if isinstance(tokenizer, bytes)
                           else Tokenizer.from_file(str(tokenizer)))
        self._tokenizer.enable_truncation(max_length=max_length)
        options = {}
        if pooled_output:
            # This ONNX contract exposes pooled vectors and accepts dynamic lengths.
            self._tokenizer.enable_padding(pad_id=self._tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        else:
            width = None if dynamic_padding else max_length
            self._tokenizer.enable_padding(length=width, pad_id=0, pad_token="[PAD]")
        if pooled_output or dynamic_padding:
            session_options = ort.SessionOptions()
            # Spinning native workers contend with actual inference on limited CPU cores.
            session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            if pooled_output:
                # Keep CPU capacity for audio and Qt. Wide CPUs can shorten
                # the tail of multi-clause inference with six workers.
                cpus = available_logical_cpus()
                threads = 4 if cpus >= 8 else 2
                if cpus >= 16:
                    threads = 6
                if cpus < 8 and pooled_output == "sentence_embedding":
                    self._padded_token_limit = _GTE_LOW_CPU_PADDED_TOKENS
                session_options.intra_op_num_threads = threads
                session_options.inter_op_num_threads = 1
                # Release long-batch scratch space after each GTE inference.
                session_options.enable_cpu_mem_arena = False
            options["sess_options"] = session_options
        self._output_names = [pooled_output] if pooled_output else None
        self._session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"], **options)
        self._input_names = frozenset(item.name for item in self._session.get_inputs())

    def encode(self, texts: Sequence[str], *, check_cancelled=None, keep_tail: bool = False) -> np.ndarray:
        if not texts or len(texts) > 32 or any(len(t.encode('utf-8')) > 65536 for t in texts):
            raise ValueError('Local encoding batch exceeds bounds')
        with self._lock:
            if keep_tail:
                truncation = self._tokenizer.truncation
                self._tokenizer.enable_truncation(**dict(truncation, direction="left"))
                try:
                    encoded = self._tokenizer.encode_batch(list(texts))
                finally:
                    self._tokenizer.enable_truncation(**truncation)
            else:
                encoded = self._tokenizer.encode_batch(list(texts))
            all_inputs = {
                'input_ids': np.asarray([item.ids for item in encoded], dtype=np.int64),
                'attention_mask': np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
                'token_type_ids': np.asarray([item.type_ids for item in encoded], dtype=np.int64),
            }
            inputs = {name: value for name, value in all_inputs.items() if name in self._input_names}
            rows = len(texts)
            if self._padded_token_limit is not None:
                width = all_inputs["input_ids"].shape[1]
                rows = max(1, self._padded_token_limit // width)
            if rows >= len(texts):
                output = np.asarray(self._session.run(self._output_names, inputs)[0], dtype=np.float32)
            else:
                # Slice padded tensors, keeping each input's original token
                # width and position while bounding native attention scratch.
                chunks = []
                for begin in range(0, len(texts), rows):
                    if begin and check_cancelled is not None:
                        check_cancelled()
                    batch = {name: value[begin:begin + rows] for name, value in inputs.items()}
                    chunks.append(np.asarray(self._session.run(self._output_names, batch)[0], dtype=np.float32))
                output = np.concatenate(chunks, axis=0)
        if output.ndim == 3:
            output = output[:, 0, :]
        if output.ndim != 2 or output.shape[0] != len(texts) or output.shape[1] == 0:
            raise ValueError('Invalid local embedding shape')
        return normalize_embedding_rows(output)
