"""Pack-bound ONNX candidates for evidence retrieval, never answer routing.

The registry owns validation and the immutable library snapshot. This adapter
reuses its index and returns identifiers only: source text is resolved by the
current ContextPackRetriever. It never calls the answer matcher or authorises
a LOCAL_FINAL response.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .answer_library import normalize_question
from .semantic_index import semantic_answer_library_sha256

if TYPE_CHECKING:
    from .project_registry import PreparedProjectPack

_MAX_QUERY_CHARACTERS = 4096
_MAX_SEARCH_ROWS = 128
_MAX_CANDIDATES = 32
_MAX_CACHE_ENTRIES = 128
_HASH_RE = re.compile(r"[0-9a-f]{64}")
_PROJECT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ContextSemanticCandidate:
    entry_id: str
    score: float
    pattern: str
    fact_level: str = ""
    category: str = ""


class ContextSemanticCandidateAdapter:
    """One verified generation's bounded evidence-candidate service.

    Call ``candidates`` in the existing retrieval worker. The model encoder
    already serialises its shared tokenizer/session. The adapter lock protects
    only cache/diagnostic transitions and is released before inference. No
    cache is shared between packs and no additional worker queue is created.
    """

    def __init__(
        self,
        *,
        project_id: str,
        context_sha256: str,
        base_context_sha256: str,
        pack_epoch: str,
        answer_library_sha256: str,
        index,
        entries,
        require_pack_epoch: bool = False,
    ) -> None:
        self.project_id = str(project_id).strip()
        self.context_sha256 = str(context_sha256).strip().lower()
        self.base_context_sha256 = str(base_context_sha256).strip().lower()
        self.pack_epoch = str(pack_epoch).strip().lower()
        self.answer_library_sha256 = str(answer_library_sha256).strip().lower()
        self.require_pack_epoch = bool(require_pack_epoch)
        if not self.project_id or any(not _HASH_RE.fullmatch(value) for value in (
            self.context_sha256, self.base_context_sha256, self.pack_epoch,
            self.answer_library_sha256,
        )):
            raise ValueError("context_semantic_identity_invalid")
        self._index = index
        self._entries = {
            entry.entry_id: entry for entry in entries
            if entry.response_policy != "LOCAL_FINAL"
        }
        if not self._entries or len(self._entries) > 100_000:
            raise ValueError("context_semantic_entries_invalid")
        if any(not entry_id or len(entry_id) > 256 for entry_id in self._entries):
            raise ValueError("context_semantic_entries_invalid")
        self._patterns = {
            entry_id: frozenset((*entry.patterns, *entry.semantic_patterns))
            for entry_id, entry in self._entries.items()
        }
        self._cache: OrderedDict[str, tuple[ContextSemanticCandidate, ...]] = OrderedDict()
        self._lock = threading.RLock()
        self._status = "ready"
        self._last_failure = ""
        self._inference_count = 0
        self._cache_hit_count = 0
        self._failure_count = 0
        if not self._index.available or not self._valid_index_identity():
            raise ValueError("context_semantic_index_identity_mismatch")

    @classmethod
    def from_prepared(cls, prepared: PreparedProjectPack):
        """Reuse registry-validated, already loaded objects without a disk scan."""

        pack = prepared.context
        library = prepared.answer_library
        epoch = str(prepared.pack_epoch or "").strip().lower()
        if not epoch or epoch != str(pack.pack_epoch or "").strip().lower():
            raise ValueError("context_semantic_prepared_epoch_mismatch")
        if not getattr(library, "_snapshot_frozen", False):
            raise ValueError("context_semantic_library_not_frozen")
        manifest = library._manifest_data()
        if str(manifest.get("project_id", "")).strip() != pack.project_id:
            raise ValueError("context_semantic_prepared_project_mismatch")
        index = library._semantic_index()
        if index is None or not index.available:
            raise ValueError("context_semantic_prepared_index_unavailable")
        return cls(
            project_id=pack.project_id,
            context_sha256=pack.sha256,
            base_context_sha256=pack.base_sha256 or pack.sha256,
            pack_epoch=epoch,
            answer_library_sha256=str(manifest.get("answer_library_sha256", "")),
            index=index,
            entries=library._entries(),
            # ``semantic_identity_required`` predates the non-cyclic index
            # epoch metadata protocol.  Do not infer strict index metadata
            # enforcement from that older flag because existing generated
            # indexes may legitimately omit ``pack_epoch``.  Strict checking
            # is an explicit opt-in once a pack has declared the new field.
            require_pack_epoch=bool(manifest.get("pack_epoch_required", False)),
        )

    @property
    def entry_ids(self) -> frozenset[str]:
        return frozenset(self._entries)

    @property
    def diagnostics(self) -> dict[str, object]:
        with self._lock:
            return {
                "status": self._status,
                "project_id": self.project_id,
                "context_sha256": self.context_sha256,
                "pack_epoch": self.pack_epoch,
                "require_pack_epoch": self.require_pack_epoch,
                "candidate_entry_count": len(self._entries),
                "cache_entry_count": len(self._cache),
                "inference_count": self._inference_count,
                "cache_hit_count": self._cache_hit_count,
                "failure_count": self._failure_count,
                "last_failure": self._last_failure,
            }

    def _valid_index_identity(self) -> bool:
        metadata = self._index.metadata
        matched = metadata.get("project_id")
        if isinstance(matched, str) and _PROJECT_ID_RE.fullmatch(matched) and matched != self.project_id:
            name = getattr(getattr(self._index, "index_path", None), "name", "semantic_index.npz")
            if name == "semantic_index.npz":
                _LOG.warning("foreign_material_rejected project=%s index=%s", matched, name)
        epoch = str(metadata.get("pack_epoch", "")).strip().lower()
        epoch_ok = (not self.require_pack_epoch) or epoch == self.pack_epoch
        return (str(matched or "").strip() == self.project_id
                and str(metadata.get("context_sha256", "")).strip().lower() == self.base_context_sha256
                and semantic_answer_library_sha256(metadata) == self.answer_library_sha256
                and epoch_ok)

    def candidates(self, query: str, *, limit: int = 32) -> tuple[ContextSemanticCandidate, ...]:
        """Return bounded identifiers; invalid/failed inference yields no evidence.

        The query is used only for local lookup. Oversize questions are not
        truncated into a different intent; the caller retains lexical results.
        """

        raw = str(query or "").strip()
        count = min(_MAX_CANDIDATES, max(0, int(limit)))
        if not raw or not count:
            return ()
        with self._lock:
            if len(raw) > _MAX_QUERY_CHARACTERS:
                self._status = "query_bound_lexical_fallback"
                return ()
            if not self._index.available or not self._valid_index_identity():
                self._status = "identity_rejected_lexical_fallback"
                self._last_failure = self._status
                self._failure_count += 1
                self._cache.clear()
                return ()
            cached = self._cache.get(raw)
            if cached is not None:
                self._cache.move_to_end(raw)
                self._cache_hit_count += 1
                self._status = "cache_hit"
                return cached[:count]
            self._inference_count += 1
        normalized = normalize_question(raw)
        # The registry snapshot owns the model/index. Holding our state lock
        # across model work would block diagnostics/identity invalidation and
        # introduce a second model ownership domain.
        try:
            hits = self._index.search(raw, limit=_MAX_SEARCH_ROWS)
            if len(hits) > _MAX_SEARCH_ROWS:
                raise ValueError("context_semantic_candidate_bound")
            unique: dict[str, ContextSemanticCandidate] = {}
            for hit in hits:
                entry = self._entries.get(hit.entry_id)
                score = float(hit.score)
                if (entry is None or not math.isfinite(score) or not -1.00001 <= score <= 1.00001
                        or normalize_question(hit.pattern) not in self._patterns[hit.entry_id]):
                    raise ValueError("context_semantic_candidate_identity")
                # Float32 dot products of unit vectors may exceed one by a
                # few ulps; reject actual corruption, normalise roundoff only.
                score = max(-1.0, min(1.0, score))
                if any(term and term in normalized
                       for term in (*entry.forbidden_terms, *entry.hard_negatives)):
                    continue
                # Missing reviewed terms never receive a weaker gate than
                # the answer library's existing missing-term semantic rule.
                has_required = all(term in normalized for term in entry.required_terms)
                has_any = (not entry.required_any_terms
                           or any(term in normalized for term in entry.required_any_terms))
                if score < (0.68 if has_required and has_any else 0.80):
                    continue
                candidate = ContextSemanticCandidate(
                    hit.entry_id, score, hit.pattern,
                    entry.fact_level, entry.category,
                )
                previous = unique.get(hit.entry_id)
                if previous is None or score > previous.score:
                    unique[hit.entry_id] = candidate
            result = tuple(sorted(unique.values(), key=lambda item: (-item.score, item.entry_id)))[:_MAX_CANDIDATES]
        except Exception as exc:  # optional local enhancement retains proven lexical evidence
            with self._lock:
                self._status = f"model_failed_lexical_fallback:{type(exc).__name__}"
                self._last_failure = self._status
                self._failure_count += 1
            return ()
        with self._lock:
            # Model work can outlive a version/identity failure. A successful
            # old result must be rejected before cache insertion or release.
            if not self._index.available or not self._valid_index_identity():
                self._status = "identity_rejected_after_inference_lexical_fallback"
                self._last_failure = self._status
                self._failure_count += 1
                self._cache.clear()
                return ()
            self._cache[raw] = result
            self._cache.move_to_end(raw)
            while len(self._cache) > _MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)
            self._status = "ready"
            return result[:count]
