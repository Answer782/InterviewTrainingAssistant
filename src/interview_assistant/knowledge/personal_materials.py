"""Local material review, version selection, and offline checks."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path

from ..asr.cloud_protocol import current_pack_hints
from .context_pack import ContextPackError
from .context_retriever import DEFAULT_COMPOUND_EVIDENCE_LIMIT
from .context_retriever_factory import build_context_pack_retriever
from .fact_review import FactReview
from .material_versions import (
    RollbackObservation, observe_rollback, pending_version_retirements, prepare_version,
    read_local_catalog, retry_version_retirement, select_version, stage_version,
)
from .passage_retriever import PASSAGE_LIMIT, prepared_passage_retriever
from .project_registry import PackRegistryError, ProjectPackRegistry


class MaterialVersionPreviewError(PackRegistryError):
    """The version was published, but its verified preview is unavailable."""

    published = True

    def __init__(self, project_id: str, fingerprint: str, *, staged: bool) -> None:
        self.project_id = project_id
        self.fingerprint = fingerprint
        self.staged = staged
        super().__init__("待试用版已保存。暂时无法预览，请点击「预览待试用版」重试。" if staged
                         else "版本变更已保存。暂时无法预览，请点击「预览当前版」重试。")


@dataclass(frozen=True, slots=True)
class PackPreview:
    project_id: str
    company: str
    role: str
    version: str
    updated_at: str
    epoch: str
    fingerprint: str
    fixed_cards: tuple[tuple[str, str], ...]
    notes: tuple[str, ...]
    hotwords: tuple[str, ...]
    aliases: tuple[tuple[str, tuple[str, ...], str], ...]
    can_activate: bool
    can_rollback: bool
    rollback_observation: RollbackObservation | None = None
    rollback_error: str = ""
    index_digest: str = ""
    personal_sources: tuple[str, ...] = ()
    source_directory: Path | None = None
    fact_review: FactReview | None = None


@dataclass(frozen=True, slots=True)
class CheckResult:
    case_id: str
    question: str
    fixed_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    alias_anchors: tuple[str, ...]
    status: str


class PersonalMaterials:
    """Inspect a prepared generation without starting a session or a provider."""

    def __init__(self, paths, *, isolate_models=False):
        self.paths = paths
        self._isolate_models = isolate_models

    def projects(self) -> tuple[str, ...]:
        if self.paths.portable:
            return tuple(sorted(read_local_catalog(self.paths)["formal_projects"]))
        return tuple(sorted(ProjectPackRegistry(self.paths).formal_ids))

    def _prepared(self, project_id, staged):
        row = (read_local_catalog(self.paths).get("material_versions", {}).get(project_id, {})
               if self.paths.portable else {})
        if staged:
            if not row.get("staged"):
                raise PackRegistryError("这个项目没有待试用版本。")
            return prepare_version(self.paths, project_id, row["staged"]), row
        return ProjectPackRegistry(self.paths).prepare_current(project_id), row

    def preview(self, project_id: str, *, staged=False, hotwords=None) -> PackPreview:
        prepared, row = self._prepared(project_id, staged)
        pack, descriptor, library = prepared.context, prepared.descriptor, prepared.answer_library
        if pack is None or descriptor is None:
            raise PackRegistryError("项目缺少可预览的资料清单。")
        manifest = library._manifest_data()
        root = pack.path.parent.parent
        sources = pack.priority_sources or ()
        personal_sources = tuple(
            source.path.relative_to(root).as_posix() for source in sources if source.path.is_relative_to(root)
        )
        semantic = manifest.get("semantic_index")
        index_digest = manifest.get("semantic_index_sha256") or (
            semantic.get("sha256") if isinstance(semantic, dict) else None
        )
        dossier_paths = tuple(record["path"] for record in manifest.get("topic_dossiers", {}).values())
        priority_notes = tuple(f"优先笔记 {source_id}" for source_id in pack.priority_source_ids)
        hints = current_pack_hints(pack, vocabulary=hotwords or ())[1] if hotwords != () else ()
        aliases = [(canonical, forms, "") for canonical, forms in pack.asr_aliases]
        aliases.extend((rule.canonical_terms[0], rule.query_forms, " / ".join(rule.canonical_terms[1:]))
                       for rule in pack.query_alias_rules)
        rollback_observation, rollback_error = None, ""
        try:
            rollback_observation = observe_rollback(self.paths, project_id, row)
        except (OSError, PackRegistryError, ContextPackError) as exc:
            rollback_error = f"无法回退到上次版本。{exc}"
        return PackPreview(
            project_id, descriptor.company, descriptor.role, str(manifest.get("pack_version") or ""),
            pack.modified_at.isoformat(timespec="seconds"), prepared.pack_epoch, prepared.material_fingerprint,
            library.fixed_card_index(), ("knowledge/interview_context.md", *dossier_paths, *priority_notes),
            tuple(term for term, _weight in hints), tuple(aliases[:256]),
            bool(row.get("staged")), rollback_observation is not None, rollback_observation, rollback_error,
            str(index_digest or ""), personal_sources, root, prepared.fact_review,
        )

    def stage(self, source_dir: Path, *, keep=3, hotwords=None, cancelled=None) -> PackPreview:
        passage_builder = None
        if self._isolate_models:
            from .material_model_worker import compile_in_worker

            passage_builder = compile_in_worker
        project_id, fingerprint = stage_version(
            self.paths, source_dir, keep=keep, cancelled=cancelled, passage_builder=passage_builder)
        return self._preview_published(project_id, fingerprint, staged=True, hotwords=hotwords)

    def activate(self, project_id: str, *, expected_epoch: str, expected_version="", keep=3,
                 hotwords=None, cancelled=None) -> PackPreview:
        fingerprint = select_version(self.paths, project_id, expected_epoch=expected_epoch,
                                     expected_version=expected_version, keep=keep, cancelled=cancelled)
        return self._preview_published(project_id, fingerprint, staged=False, hotwords=hotwords)

    def rollback(self, project_id: str, *, rollback_observation: RollbackObservation | None = None,
                 keep=3, hotwords=None, cancelled=None) -> PackPreview:
        fingerprint = select_version(self.paths, project_id, rollback=True, rollback_observation=rollback_observation,
                                     keep=keep, cancelled=cancelled)
        return self._preview_published(project_id, fingerprint, staged=False, hotwords=hotwords)

    def _preview_published(self, project_id: str, fingerprint: str, *, staged: bool, hotwords) -> PackPreview:
        # The catalog lock is released before this independent read. Keep the
        # published identity even if a later version wins or verification fails.
        try:
            value = self.preview(project_id, staged=staged, hotwords=hotwords)
        except Exception as exc:
            raise MaterialVersionPreviewError(project_id, fingerprint, staged=staged) from exc
        if value.fingerprint != fingerprint:
            raise MaterialVersionPreviewError(project_id, fingerprint, staged=staged)
        return value

    def pending_retirements(self) -> tuple[str, ...]:
        return pending_version_retirements(self.paths)

    def retry_retirement(self, project_id: str, *, cancelled=None) -> tuple[str, ...]:
        return retry_version_retirement(self.paths, project_id, cancelled=cancelled)

    async def self_check(self, project_id: str, *, staged=False, question='', cancelled=None,
                         expected_identity: tuple[str, str] | None = None) -> tuple[CheckResult, ...]:
        """Run cases from the verified manifest or a locally entered question."""
        from .passage_index import gte_asset_directory

        if self._isolate_models and gte_asset_directory(self.paths.models) is not None:
            from .material_model_worker import self_check_in_worker

            return await asyncio.to_thread(self_check_in_worker, self.paths, project_id, staged, question,
                                           cancelled=cancelled or (lambda: False), expected_identity=expected_identity)

        def check_cancelled():
            if cancelled is not None and cancelled():
                raise PackRegistryError("本地资料包操作已取消。")

        check_cancelled()
        try:
            prepared, _row = await asyncio.to_thread(self._prepared, project_id, staged)
        except FileNotFoundError as exc:
            raise PackRegistryError("资料版本已变化或文件缺失，请重新预览后测试。") from exc
        if expected_identity is not None and (prepared.pack_epoch, prepared.material_fingerprint) != expected_identity:
            raise PackRegistryError("资料版本已变化，请重新预览后测试。")
        check_cancelled()
        results = await check_prepared_pack(prepared, question, passage_model_root=self.paths.models,
                                            check_cancelled=check_cancelled)
        check_cancelled()
        if expected_identity is not None:
            try:
                await asyncio.to_thread(
                    self._verify_checked_version, project_id, staged, expected_identity[1], check_cancelled)
            except FileNotFoundError as exc:
                raise PackRegistryError("资料版本已变化或文件缺失，请重新预览后测试。") from exc
        return results

    def _verify_checked_version(self, project_id, staged, fingerprint, check_cancelled):
        # Recheck the files and the selected slot after a potentially long local measurement.
        if staged:
            from .material_versions import version_registry
            registry = version_registry(self.paths, project_id, fingerprint)
        else:
            registry = ProjectPackRegistry(self.paths)
        if registry.material_fingerprint_changed(project_id, fingerprint, check_cancelled=check_cancelled):
            raise PackRegistryError("测试期间资料包已变化，请重新预览后测试。")
        if staged:
            row = read_local_catalog(self.paths).get("material_versions", {}).get(project_id, {})
            if row.get("staged") != fingerprint:
                raise PackRegistryError("待试用版本已变化，请重新预览后测试。")
        check_cancelled()


async def check_prepared_pack(prepared, question='', *, passage_model_root=None,
                              check_cancelled=None) -> tuple[CheckResult, ...]:
    library = prepared.answer_library
    passage_retriever = await asyncio.to_thread(prepared_passage_retriever, prepared, passage_model_root)
    retriever = passage_retriever or await asyncio.to_thread(build_context_pack_retriever, prepared.context, prepared)
    assert retriever is not None
    authored = library._manifest_data().get("self_check", [])
    cases = parse_self_check(authored)
    if question.strip():
        if len(question) > 4096:
            raise PackRegistryError("自检问题不得超过 4096 字符。")
        cases = (("manual", question, None, ()),)
    results = []
    for case_id, text, expected_fixed, expected_evidence in cases:
        if check_cancelled is not None:
            check_cancelled()
        fixed = await asyncio.to_thread(library.fixed_route_ids, text)
        if passage_retriever is not None:
            retrieval = await retriever.retrieve_many(text, limit=PASSAGE_LIMIT)
            # Report alias diagnostics for the same result without re-ranking
            # it through the older context evidence selector.
            diagnostics = await asyncio.to_thread(
                lambda: {} if retriever._is_hard_negative(text) else retriever._compound_diagnostics(
                    text, PASSAGE_LIMIT, retriever._compound_groups(text), {}, retrieval.hits))
        else:
            retrieval, diagnostics = await retriever.retrieve_many_with_diagnostics(
                text, limit=min(DEFAULT_COMPOUND_EVIDENCE_LIMIT, prepared.context.maximum_evidence_chunks),
            )
        evidence = tuple(item.evidence_id for item in retrieval.hits)
        # A denied query can have matching rules in its diagnostic trace,
        # but the retrieval gate stopped before any of them could be used.
        anchors = () if diagnostics.get("status") == "hard_negative" else tuple(dict.fromkeys(
            item for group in diagnostics.get("groups", ()) for item in group.get("query_alias_anchors", ())))
        locators = tuple(item.location for item in retrieval.hits)
        if expected_fixed is None and not expected_evidence:
            status = "observed"
        else:
            status = "passed" if (
                (expected_fixed is None or set(fixed) == set(expected_fixed))
                and all((expected in evidence if re.fullmatch(r"context:[0-9a-f]{16}:[0-9]+", expected)
                         else any(expected in label for label in (*evidence, *locators)))
                        for expected in expected_evidence)) else "mismatch"
        results.append(CheckResult(case_id, text, fixed, evidence, anchors, status))
    return tuple(results)


_CASE_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}\Z")


def parse_self_check(value):
    if not isinstance(value, list) or len(value) > 16:
        raise PackRegistryError("资料包自检案例最多 16 条。")
    cases = []
    seen = set()
    for item in value:
        if not isinstance(item, dict) or set(item) - {"id", "question", "fixed_ids", "evidence_contains"}:
            raise PackRegistryError("资料包自检案例字段无效。")
        case_id, question = item.get("id"), item.get("question")
        if (not isinstance(case_id, str) or not _CASE_ID.fullmatch(case_id) or case_id in seen
                or not isinstance(question, str) or len(question) > 4096 or not question.strip()):
            raise PackRegistryError("资料包自检案例 ID 或问题无效。")
        seen.add(case_id)
        requested = []
        for field in ("fixed_ids", "evidence_contains"):
            expected = item.get(field, [])
            if (not isinstance(expected, list) or len(expected) > 16 or any(
                    not isinstance(term, str) or len(term) > 128 or not term.strip() for term in expected)):
                raise PackRegistryError("资料包自检预期项无效。")
            requested.append(tuple(expected))
        cases.append((case_id, question, requested[0] if "fixed_ids" in item else None, requested[1]))
    return tuple(cases)
