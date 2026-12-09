"""Compose one context retriever from the registry's frozen generation.

The registry remains the material authority. Legacy/scratch packs retain their
lexical path; verified strict packs reuse their already loaded semantic index.
No controller activation path should independently construct another model or
resolve source text outside the prepared context snapshot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from .context_pack import ContextPack
from .context_retriever import ContextPackRetriever
from .project_registry import PackRegistryError

if TYPE_CHECKING:
    from .project_registry import PreparedProjectPack


@overload
def build_context_pack_retriever(
    pack: ContextPack, prepared: PreparedProjectPack | None = None,
) -> ContextPackRetriever: ...


@overload
def build_context_pack_retriever(
    pack: None, prepared: PreparedProjectPack | None = None,
) -> None: ...


def build_context_pack_retriever(
    pack: ContextPack | None,
    prepared: PreparedProjectPack | None = None,
) -> ContextPackRetriever | None:
    """Reuse verified evidence candidates without widening legacy scope.

    Strict registry preparation has already proved the descriptor and index.
    Reject an accidentally mixed context before constructing a candidate
    adapter, so a project switch or recovery cannot pair generations.
    """

    if pack is None:
        if prepared is not None and prepared.context is not None:
            raise PackRegistryError("context_retriever_prepared_context_mismatch")
        return None
    if prepared is not None and prepared.context is not pack:
        raise PackRegistryError("context_retriever_prepared_context_mismatch")
    if pack.runtime_isolation != "strict":
        return ContextPackRetriever(pack)
    if prepared is None or getattr(prepared, "descriptor", None) is None:
        raise PackRegistryError("context_semantic_strict_prepared_required")
    if prepared.descriptor.project_id != pack.project_id:
        raise PackRegistryError("context_semantic_prepared_descriptor_mismatch")

    from .context_semantic_candidates import ContextSemanticCandidateAdapter

    try:
        candidates = ContextSemanticCandidateAdapter.from_prepared(prepared)
        return ContextPackRetriever(pack, semantic_candidates=candidates)
    except (ValueError, TypeError) as exc:
        # Registry failures already converge through the controller's existing
        # startup/switch/restore error paths. Keep raw model/source details out
        # of those public messages and do not hide invalid strict authority.
        raise PackRegistryError("context_semantic_prepared_authority_invalid") from exc
