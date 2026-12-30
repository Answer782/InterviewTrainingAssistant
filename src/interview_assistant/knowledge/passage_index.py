"""Local passage embeddings bound to one active project's evidence order."""

import sys
import zlib
from math import prod
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .chunker import card_heading_tokens
from .semantic_encoder import LocalSemanticEncoder

GTE_MODEL_SHA256 = "ab2bd164ebd8ca9003dc49a981b611e849b5d326f504c8873ba76e07fa6c0082"
GTE_TOKENIZER_SHA256 = "3a56def25aa40facc030ea8b0b87f3688e4b3c39eb8b45d5702b3a1300fe2a20"
MODEL_DIRECTORY = Path("semantic/gte-multilingual-base")
MAX_INDEX_BYTES = 64 * 1024 * 1024
IMPORTED_PASSAGE_INDEX = ".passage-index.npz"
# Two vectors per passage and one per alias. Bound the native work needed
# for one import independently of the format's maximum decoded size.
_IMPORT_VECTOR_LIMIT = 8192
_NAMES = {"epoch", "evidence_ids", "body", "title", "alias_row", "alias"}
_LEGACY_ALIAS_LAYOUT = 0
_CARD_HEADING_ALIAS_LAYOUT = 1


def _check_array_header(archive, member):
    """Check decoded byte counts before NumPy allocates a cache member."""
    with archive.open(member) as stream:
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = fmt.read_array_header_1_0(stream, max_header_size=4096)
        elif version == (2, 0):
            shape, _, dtype = fmt.read_array_header_2_0(stream, max_header_size=4096)
        else:
            raise ValueError("Unexpected passage array version")
        if (len(shape) > 2 or any(type(n) is not int or not 0 <= n <= MAX_INDEX_BYTES for n in shape)
                or dtype.hasobject or dtype.itemsize <= 0
                or stream.tell() + prod(shape) * dtype.itemsize != member.file_size):
            raise ValueError("Invalid passage array header")


def valid_unit_rows(table: np.ndarray) -> bool:
    """Check the stored rows without changing calibrated scores."""
    if table.dtype != np.float32 or not np.isfinite(table).all():
        return False
    squared = np.einsum("ij,ij->i", table, table, dtype=np.float64)
    return bool(np.allclose(squared, 1.0, rtol=1e-6, atol=0))


def gte_asset_directory(models: Path) -> Path | None:
    bundled_root = getattr(sys, "_MEIPASS", None)
    roots = (Path(bundled_root), models) if bundled_root else (models,)
    for root in roots:
        directory = root / MODEL_DIRECTORY
        if (directory / "model_int8.onnx").is_file() and (directory / "tokenizer.json").is_file():
            return directory
    return None


def gte_encoder(directory: Path) -> LocalSemanticEncoder:
    return LocalSemanticEncoder.shared(
        directory / "model_int8.onnx", directory / "tokenizer.json",
        max_length=192, pooled_output="sentence_embedding",
        model_sha256=GTE_MODEL_SHA256, tokenizer_sha256=GTE_TOKENIZER_SHA256,
    )


def index_path(models: Path, pack_epoch: str) -> Path:
    return models / MODEL_DIRECTORY / "indexes" / f"{pack_epoch}.npz"


def encode_batches(encoder: LocalSemanticEncoder, texts: tuple[str, ...], *, check_cancelled=None,
                   batch_completed=None) -> np.ndarray:
    batches = []
    for begin in range(0, len(texts), 12):
        group = texts[begin:begin + 12]
        if check_cancelled is not None:
            check_cancelled()
        if check_cancelled is not None and isinstance(encoder, LocalSemanticEncoder):
            batches.append(encoder.encode(group, check_cancelled=check_cancelled))
        else:
            batches.append(encoder.encode(group))
        if batch_completed is not None:
            batch_completed(len(group))
    return np.vstack(batches)


def passage_title(item) -> str:
    return item.location.rsplit(" > ", 1)[-1].split("｜")[-1].strip()


def _authored_aliases(chunks, library, heading_ids):
    entries = {entry.entry_id: entry for entry in library._entries() if entry.response_policy != "LOCAL_FINAL"}
    aliases = []
    for row, item in enumerate(chunks):
        for entry_id in sorted(entries.keys() & heading_ids(item.location)):
            entry = entries[entry_id]
            aliases.extend((row, text) for text in (*entry.patterns, *entry.semantic_patterns))
    return tuple(dict.fromkeys(aliases))


def _legacy_heading_ids(location: str) -> tuple[str, ...]:
    parts = location.rsplit("｜", 2)
    return (parts[1],) if len(parts) == 3 else ()


def aliases_for_passages(retriever, library, reviewed=()):
    """Bind owned author aliases to their matching context headings."""
    authored = _authored_aliases(retriever._chunks, library, card_heading_tokens)
    if not reviewed:
        return authored
    by_id = {item.evidence_id: row for row, item in enumerate(retriever._chunks)}
    aliases = list(authored)
    aliases.extend((by_id[identifier], text) for identifier, text in reviewed)
    return tuple(dict.fromkeys(aliases))


def imported_index_path(prepared) -> Path | None:
    version = prepared.context.path.parent.parent.parent
    if version.name != prepared.material_fingerprint:
        return None
    return version / IMPORTED_PASSAGE_INDEX


def verify_cached_passages(prepared, models: Path, check_cancelled, *, defer_assets_to_receipt=False) -> bool:
    """Check cached vectors. Only a worker issuing a final receipt can defer its asset digest."""
    from .context_retriever import ContextPackRetriever

    file = index_path(models, prepared.pack_epoch)
    if not file.is_file():
        file = imported_index_path(prepared)
    if file is None or not file.is_file():
        return False
    assets = gte_asset_directory(models)
    if assets is None:
        return False
    try:
        ids = tuple(item.evidence_id for item in ContextPackRetriever(prepared.context)._chunks)
        with file.open("rb") as stream:
            index = PassageIndex.load(stream, epoch=prepared.pack_epoch, evidence_ids=ids)
        if index.alias_layout != _CARD_HEADING_ALIAS_LAYOUT:
            return False
    except (OSError, ValueError, BadZipFile):
        return False
    if not defer_assets_to_receipt and not gte_assets_match(assets, check_cancelled):
        raise ValueError("GTE asset mismatch")
    return True


def gte_assets_match(assets: Path, check_cancelled) -> bool:
    from .semantic_index import sha256_file

    for filename, digest in (("model_int8.onnx", GTE_MODEL_SHA256), ("tokenizer.json", GTE_TOKENIZER_SHA256)):
        check_cancelled()
        if sha256_file(assets / filename, check_cancelled=check_cancelled) != digest:
            return False
    return True


def compile_imported_passages(prepared, models: Path, destination: Path, *, check_cancelled,
                              report_vectors=None) -> LocalSemanticEncoder | None:
    """Build a derived index and let the caller retain its encoder through verification."""
    from .context_retriever import ContextPackRetriever

    assets = gte_asset_directory(models)
    if assets is None:
        return
    check_cancelled()
    retriever = ContextPackRetriever(prepared.context)
    items = retriever._chunks
    if not items or 2 * len(items) > _IMPORT_VECTOR_LIMIT:
        return
    ids = tuple(item.evidence_id for item in items)
    prebuilt = index_path(models, prepared.pack_epoch)
    if prebuilt.is_file():
        try:
            with prebuilt.open("rb") as stream:
                PassageIndex.load(stream, epoch=prepared.pack_epoch, evidence_ids=ids)
            return
        except (OSError, ValueError, BadZipFile):
            # A bad optional cache can be replaced by a derived index inside
            # this new version, without touching the configured model cache.
            pass
    aliases = aliases_for_passages(retriever, prepared.answer_library)
    if 2 * len(items) + len(aliases) > _IMPORT_VECTOR_LIMIT:
        return
    encoder = gte_encoder(assets)
    index = PassageIndex.build(encoder, items, aliases, check_cancelled=check_cancelled,
                               report_vectors=report_vectors)
    check_cancelled()
    with destination.open("xb") as stream:
        index.save(stream, epoch=prepared.pack_epoch, evidence_ids=ids)
    return encoder


@dataclass(frozen=True)
class PassageIndex:
    """Rank the existing corpus while keeping its original text outside the index."""

    body: np.ndarray
    title: np.ndarray
    alias_row: np.ndarray
    alias: np.ndarray
    alias_layout: int = _CARD_HEADING_ALIAS_LAYOUT

    @classmethod
    def build(cls, encoder, evidence, aliases, *, check_cancelled=None,
              reuse_heading_vectors: bool = False, report_vectors=None) -> "PassageIndex":
        headings = tuple(passage_title(item) for item in evidence)
        passages = tuple(f"{heading}\n{item.text[:400]}" for heading, item in zip(headings, evidence, strict=True))
        examples = tuple(dict.fromkeys(text for _row, text in aliases))
        unique_headings = tuple(dict.fromkeys(headings)) if reuse_heading_vectors else headings
        batch_completed = None
        if report_vectors is not None:
            total = len(passages) + len(examples) + len(unique_headings)
            finished = 0
            report_vectors(finished, total)

            def batch_completed(count):
                nonlocal finished
                finished += count
                report_vectors(finished, total)

        options = dict(check_cancelled=check_cancelled, batch_completed=batch_completed)
        body = encode_batches(encoder, passages, **options)
        if examples:
            encoded = encode_batches(encoder, examples, **options)
            ordinal = {text: row for row, text in enumerate(examples)}
            alias = encoded[[ordinal[text] for _row, text in aliases]]
        else:
            alias = np.empty((0, body.shape[1]), dtype=np.float32)
        title = encode_batches(encoder, unique_headings, **options)
        if len(unique_headings) != len(headings):
            title_rows = {text: row for row, text in enumerate(unique_headings)}
            title = title[[title_rows[text] for text in headings]]
        return cls(body, title, np.asarray([row for row, _text in aliases], dtype=np.int32), alias)

    def with_imported_aliases(self, chunks, library, encoder) -> "PassageIndex":
        """Rebind only aliases affected by older imports' heading parser."""
        if self.alias_layout != _LEGACY_ALIAS_LAYOUT:
            return self
        previous = _authored_aliases(chunks, library, _legacy_heading_ids)
        corrected = _authored_aliases(chunks, library, card_heading_tokens)
        if previous == corrected:
            return self
        if 2 * len(chunks) + len(corrected) > _IMPORT_VECTOR_LIMIT:
            corrected = ()

        # The old compiler emitted one row per exact (section, alias) pair.
        # Reuse its vectors by text only when that entire sequence matches.
        vectors = {}
        if self.alias_row.tolist() == [row for row, _ in previous]:
            vectors = {text: vector for (_, text), vector in zip(previous, self.alias, strict=True)}
        missing = tuple(dict.fromkeys(text for _, text in corrected if text not in vectors))
        if missing:
            vectors.update(zip(missing, encode_batches(encoder, missing), strict=True))
        alias = (np.stack([vectors[text] for _, text in corrected]) if corrected
                 else np.empty((0, self.body.shape[1]), dtype=np.float32))
        return replace(self, alias_row=np.asarray([row for row, _ in corrected], dtype=np.int32), alias=alias,
                       alias_layout=_CARD_HEADING_ALIAS_LAYOUT)

    def score_components(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        title = queries @ self.title.T
        heading = title
        if self.alias_row.size:
            heading = title.copy()
            scores = queries @ self.alias.T
            np.maximum.at(heading.T, self.alias_row, scores.T)
        return queries @ self.body.T, title, heading

    def scores(self, queries: np.ndarray) -> np.ndarray:
        body, _, heading = self.score_components(queries)
        return 0.65 * body + 0.35 * heading

    def save(self, file, *, epoch: str, evidence_ids: tuple[str, ...]) -> None:
        np.savez_compressed(
            file, epoch=epoch, evidence_ids=evidence_ids, body=self.body, title=self.title,
            alias_row=self.alias_row, alias=self.alias, alias_layout=self.alias_layout,
        )

    @classmethod
    def load(cls, file, *, epoch: str, evidence_ids: tuple[str, ...], dimensions: int = 768) -> "PassageIndex":
        try:
            return cls._decode(file, epoch, evidence_ids, dimensions)
        except (BadZipFile, EOFError, KeyError, TypeError, AttributeError, OverflowError,
                RecursionError, RuntimeError, zlib.error) as exc:
            raise ValueError("Invalid passage index archive") from exc

    @classmethod
    def _decode(cls, file, epoch, evidence_ids, dimensions):
        with ZipFile(file) as archive:
            members = archive.infolist()
            legacy = {name + ".npy" for name in _NAMES}
            names = {item.filename for item in members}
            if (len(members) != len(names) or names not in (legacy, legacy | {"alias_layout.npy"})
                    or sum(item.file_size for item in members) > MAX_INDEX_BYTES):
                raise ValueError("Unexpected passage index layout")
            for member in members:
                _check_array_header(archive, member)
        file.seek(0)
        with np.load(file, allow_pickle=False) as content:
            ids = content["evidence_ids"]
            if (str(content["epoch"].item()) != epoch or ids.shape != (len(evidence_ids),)
                    or tuple(ids) != evidence_ids):
                raise ValueError("Passage index does not match the current pack")
            body, title, alias_row, alias = (
                content["body"], content["title"], content["alias_row"], content["alias"],
            )
            layout = content["alias_layout"].item() if "alias_layout" in content else _LEGACY_ALIAS_LAYOUT
        if type(layout) is not int or layout not in (_LEGACY_ALIAS_LAYOUT, _CARD_HEADING_ALIAS_LAYOUT):
            raise ValueError("Unexpected passage alias layout")
        if (body.shape != (len(evidence_ids), dimensions) or title.shape != body.shape
                or alias_row.ndim != 1 or alias_row.dtype != np.int32 or alias.shape != (alias_row.size, dimensions)
                or np.any(alias_row < 0) or np.any(alias_row >= len(evidence_ids))):
            raise ValueError("Invalid passage embeddings")
        # Both encoders store normalized float32 rows. Use the same squared
        # norm tolerance as normalize_embedding_rows, including empty aliases.
        for table in (body, title, alias):
            if not valid_unit_rows(table):
                raise ValueError("Passage embeddings must be unit vectors")
        return cls(body, title, alias_row, alias, layout)
