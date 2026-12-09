"""Resolve an answer's local reference through the same verified generation."""

from __future__ import annotations

from hashlib import sha256

from ..domain import AnswerBasis
from .answer_library import _MAX_ANSWER_LIBRARY_BYTES
from .context_pack import _has_no_reparse_ancestor
from .context_retriever_factory import build_context_pack_retriever
from .project_registry import PackRegistryError, ProjectPackRegistry

_FIXED_LABELS = {
    "verified": "已使用固定稿，逐字核对通过",
    "not_selected": "本题未使用固定稿",
    "fixed_card_id_missing": "未收到固定稿选择标记",
    "fixed_card_id_outside_catalog": "固定稿核对失败：稿件编号不在本次发送的目录中",
    "fixed_card_extra_content": "固定稿核对失败：答案有额外内容",
    "fixed_card_missing_content": "固定稿核对失败：答案缺少稿件内容",
    "fixed_card_text_differs": "固定稿核对失败：答案与审核原文有差异",
    "fixed_card_id_header_incomplete": "固定稿核对失败：稿件标记不完整",
    "fixed_card_id_header_too_long": "固定稿核对失败：稿件编号超过长度限制",
    "fixed_card_id_invalid": "固定稿核对失败：稿件编号格式无效",
    "fixed_card_id_duplicate": "固定稿核对失败：模型返回多个稿件编号",
}


def format_fixed_card_status(status: str, card_id: str = "") -> str:
    label = _FIXED_LABELS.get(status, "固定稿核对失败：稿件标记无效" if status else "")
    return f"{label} · {card_id}" if status == "verified" and card_id else label


def format_answer_basis(*, complete: bool, references, basis: str = "") -> str:
    if not complete:
        return ""
    if basis == AnswerBasis.MISSING_INPUT:
        return "题面有缺失（模型判断）"
    if basis == AnswerBasis.PERSONAL_FACTS_UNCONFIRMED:
        return "个人事实待核实（模型判断）"
    if references:
        return "本次请求附有可核对的本地资料"
    if basis == AnswerBasis.GENERAL_KNOWLEDGE_WITH_CATALOG:
        return "按一般知识回答（模型判断）"
    return "按一般知识回答" if basis == AnswerBasis.GENERAL_KNOWLEDGE else "回答依据未确认"


def read_reference(paths, project_id: str, pack_epoch: str, kind: str, reference_id: str) -> tuple[str, str]:
    """Open a verified reference, projecting only the selected fixed-card body."""
    prepared = ProjectPackRegistry(paths).prepare_current(project_id)
    if not pack_epoch or prepared.pack_epoch != pack_epoch:
        raise PackRegistryError("所选答案属于另一资料版本。")
    pack, library = prepared.context, prepared.answer_library
    root = pack.path.parent.parent
    limit = 64 * 1024 * 1024
    fixed_body = None
    if kind == "fixed":
        source = library.fixed_card_original(reference_id)
        if source is None:
            raise PackRegistryError("未能确认该固定稿的运行原文。")
        path, digest, fixed_body = source
        limit = _MAX_ANSWER_LIBRARY_BYTES
    elif kind == "topic":
        row = library._manifest_data().get("topic_dossiers", {}).get(reference_id)
        if row is None:
            raise PackRegistryError("资料条目与当前资料版本不一致。")
        path, digest = root / row["path"], row["sha256"]
    elif kind in {"context", "priority"}:
        retriever = build_context_pack_retriever(pack, prepared)
        resolved = retriever.resolve_evidence_ids((reference_id,))
        expected_kind = "CONTEXT_PACK_PRIORITY" if kind == "priority" else "CONTEXT_PACK"
        if len(resolved) != 1 or resolved[0].source_kind != expected_kind:
            raise PackRegistryError("资料条目与当前资料版本不一致。")
        if kind == "context":
            path, digest = pack.path, pack.base_sha256
        else:
            source_id = retriever.priority_source_id(resolved[0].evidence_id)
            source = next((item for item in pack.priority_sources or () if item.source_id == source_id), None)
            if source is None:
                raise PackRegistryError("此条目位于优先资料索引，未指向独立原文。")
            path, digest = source.path, source.sha256
    else:
        raise PackRegistryError("资料条目与当前资料版本不一致。")
    if (not _has_no_reparse_ancestor(path)
            or not path.resolve(strict=True).is_relative_to(root.resolve(strict=True))):
        raise PackRegistryError("资料原文越出当前项目目录。")
    relative_path = path.relative_to(root).as_posix()
    # The card is already parsed from the verified generation. Recheck the
    # original file after preparation without retaining another copy of it.
    if fixed_body is not None:
        actual = sha256()
        remaining = limit
        with path.open("rb") as file:
            while block := file.read(min(1024 * 1024, remaining + 1)):
                remaining -= len(block)
                if remaining < 0:
                    break
                actual.update(block)
        if remaining < 0 or actual.hexdigest() != digest:
            raise PackRegistryError("资料原文已变化或超过读取上限。")
        return relative_path, fixed_body

    # Other references retain their original complete text.
    with path.open("rb") as file:
        raw = file.read(limit + 1)
    if len(raw) > limit or sha256(raw).hexdigest() != str(digest or "").strip().lower():
        raise PackRegistryError("资料原文已变化或超过读取上限。")
    return relative_path, raw.decode("utf-8-sig")
