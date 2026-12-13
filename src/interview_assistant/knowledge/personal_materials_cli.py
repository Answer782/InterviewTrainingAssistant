"""Create fictional reference inputs and validate personal packs entirely offline."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from ..paths import RuntimePaths
from .material_versions import _plain_path, check_import_index
from .personal_materials import check_prepared_pack, parse_self_check
from .project_registry import ProjectPackRegistry

DEMO_ID = "example_catalog_probe"
DEMO_FIXED_QUESTION = "请介绍虚构目录示例"
DEMO_TECHNICAL_QUESTION = "虚构目录工具怎样保持同名记录的输入次序"
DEMO_SECOND_KEY_QUESTION = "多一个排序键时顺序又怎样"


def _write_json(path: Path, value) -> str:
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def write_demo_sources(target: Path) -> Path:
    """Create a new authoring tree containing no personal or company facts."""
    if target.name != DEMO_ID or target.parent.name != "projects" or not target.parent.parent.name.endswith("-candidate"):
        raise ValueError(f"请指定一个新目录 <版本>-candidate/projects/{DEMO_ID}。")
    existing = next(path for path in target.parents if path.exists())
    _plain_path(existing)
    target.mkdir(parents=True, exist_ok=False)
    for directory in ("config", "knowledge/topic_dossiers", "source_materials/audit_sources"):
        (target / directory).mkdir(parents=True)
    source_path = "source_materials/audit_sources/catalog-notes.md"
    source = "虚构目录工具按名称进行稳定排序。样例记录 A 和 B 的名称相同，输入次序为 A、B。"
    raw = (source + "\n").encode("utf-8")
    (target / source_path).write_bytes(raw)
    source_hash = sha256(raw).hexdigest()
    sources = {"project_id": DEMO_ID, "sources": [
        {"source_id": "SRC-DEMO-01", "path": source_path, "sha256": source_hash, "byte_count": len(raw)}]}
    source_manifest_hash = _write_json(target / "source_materials/source_manifest.json", sources)
    ledger = {"project_id": DEMO_ID, "fact_id": "FACT-DEMO-01", "source_id": "SRC-DEMO-01",
              "fact_level": "general_knowledge", "content": source, "allowed_claims": [source],
              "forbidden_claims": ["将虚构工具描述为候选人的真实经历"], "conflict_status": "none"}
    ledger_bytes = (json.dumps(ledger, ensure_ascii=False) + "\n").encode("utf-8")
    (target / "source_materials/fact_ledger.jsonl").write_bytes(ledger_bytes)
    conflict_hash = _write_json(target / "source_materials/conflict_report.json", {"project_id": DEMO_ID, "conflicts": []})
    technical = ("稳定排序保留排序键相等记录的输入顺序。虚构目录的记录 A 和 B 同名，"
                 "输入次序是 A、B，所以按名称稳定排序后仍按 A、B 出现。"
                 "只有名称是相等的排序键时才适用该结论。")
    second_key = ("若先按名称、再按另一个键排序，则需要比较完整排序键。"
                  "只在完整键相等时，稳定排序保证保留 A、B 的相对输入次序。"
                  "若第二个键不同，则结果按第二个键决定。")
    context = ("# 虚构目录示例\n\n## 稳定排序（stable sorting）\n\n"
               f"### {DEMO_TECHNICAL_QUESTION}？\n\n{technical}\n\n来源：FACT-DEMO-01。\n\n"
               f"## 多个排序键\n\n{second_key}\n\n这是在该算例之外引入第二个键的假设。\n").encode()
    (target / "knowledge/interview_context.md").write_bytes(context)
    dossier_path = "knowledge/topic_dossiers/catalog.md"
    dossier = f"# 虚构目录工具\n\n{source}\n\n{technical}\n\n{second_key}\n".encode()
    (target / dossier_path).write_bytes(dossier)
    support = {"source_id": "SRC-DEMO-01", "path": source_path, "sha256": source_hash,
               "excerpt": source, "excerpt_sha256": sha256(source.encode("utf-8")).hexdigest(),
               "line_start": 1, "line_end": 1}
    fixed = ("这是一个完全虚构的资料包示例。假设目录内有两条叫作同一名称的记录，先输入 A，再输入 B。"
             "该示例以名称为唯一排序键，并用稳定排序展示同名记录如何保留原来的相对顺序。"
             "因为两条记录的名称相同，排序后仍然先看到 A，再看到 B。"
             "如果增加另一排序键，就应先检查完整的键是否相等。")
    cards = {"answers": [
        {"id": "DEMO-DYNAMIC", "category": "course_theory", "response_policy": "LOCAL_THEN_DEEPSEEK",
         "question_patterns_zh": [DEMO_TECHNICAL_QUESTION, DEMO_SECOND_KEY_QUESTION],
         "answer_30s": technical, "answer_60s_zh": f"{technical}\n{second_key}",
         "answer_90s": f"{technical}\n{second_key}", "fact_level": "general_knowledge",
         "evidence_ids": ["FACT-DEMO-01"], "source_support": [support]},
        {"id": "DEMO-FIXED", "category": "course_theory", "response_policy": "LOCAL_FINAL",
         "question_patterns_zh": [DEMO_FIXED_QUESTION], "answer_60s_zh": fixed,
         "answer_30s": fixed, "answer_90s": fixed, "fact_level": "general_knowledge",
         "fixed_route": {"required_any": ["虚构目录示例"],
                         "full_question_forms": [[["", "请"], ["介绍", "介绍一下"], ["虚构目录示例"]]]},
         "evidence_ids": ["FACT-DEMO-01"], "source_support": [support]},
    ]}
    for suffix in ("yaml", "json"):
        _write_json(target / f"config/answer_library.{suffix}", cards)
    hashes = {"source_manifest_sha256": source_manifest_hash, "fact_ledger_sha256": sha256(ledger_bytes).hexdigest(),
              "conflict_report_sha256": conflict_hash}
    manifest = {
        "schema_version": 8, "project_id": DEMO_ID, "company": "虚构示例", "role": "目录工具练习", "pack_version": "demo-2",
        "pack_sha256": sha256(context).hexdigest(), "semantic_identity_required": True,
        "routing": {"runtime_isolation": "strict", "include_shared_evidence": False, "require_remote_answer": True,
                    "fixed_via_deepseek": True, "declarative_fixed_routes_required": True,
                    "allow_local_outline_fallback": False, "fixed_long_candidate_ids": []},
        "fixed_long_candidate_ids": [], "fixed_answer_card_count": 1,
        "project_scope": {"allowed_resume_projects": ["catalog"]}, "resume_project_labels": {"catalog": "虚构目录示例"},
        "topic_dossiers": {"catalog": {"path": dossier_path, "sha256": sha256(dossier).hexdigest(),
                                       "provenance": "SRC-DEMO-01"}},
        "retrieval": {"topic_anchors": ["稳定排序", "排序键"], "hard_negatives": [], "query_alias_rules": [{
            "rule_id": "demo-stable-sorting", "canonical_terms": ["稳定排序", "stable sorting"],
            "query_forms": ["稳订排序"], "require_any": ["虚构目录工具"]}]},
        "self_check": [
            {"id": "fictional-fixed", "question": DEMO_FIXED_QUESTION, "fixed_ids": ["DEMO-FIXED"]},
            {"id": "fictional-alias", "question": "虚构目录工具使用稳订排序，怎样保持同名记录的输入次序？",
             "fixed_ids": [], "evidence_contains": ["稳定排序"]},
            {"id": "fictional-fixed-variant", "question": "介绍一下虚构目录示例。", "fixed_ids": ["DEMO-FIXED"]},
            {"id": "fictional-compound", "question": f"{DEMO_FIXED_QUESTION}，{DEMO_SECOND_KEY_QUESTION}？",
             "fixed_ids": [], "evidence_contains": ["多个排序键"]},
            {"id": "fictional-language-change", "question": f"{DEMO_FIXED_QUESTION}，用英文。", "fixed_ids": []},
        ],
        "semantic_index": {}, **hashes,
        "fact_quality": {**hashes, "fact_count": 1, "semantic_human_review_complete": False,
                         "source_manifest_path": "source_materials/source_manifest.json",
                         "fact_ledger_path": "source_materials/fact_ledger.jsonl",
                         "conflict_report_path": "source_materials/conflict_report.json"},
    }
    _write_json(target / "knowledge/context_manifest.json", manifest)
    return target


def _prepare(source, models):
    _plain_path(source)
    check_import_index(source / "knowledge/semantic_index.npz")
    root = source.parent
    paths = RuntimePaths(root, root / "config", root / "database", root / "knowledge", models,
                         root / "reports", root / "logs", root / "recordings", root / "temp", root)
    prepared = ProjectPackRegistry(paths, new_material_import=True).prepare(source.name, publication=True)
    parse_self_check(prepared.answer_library._manifest_data().get("self_check", []))
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    demo = commands.add_parser("demo-sources", help="write the fictional source tree in a new candidate directory")
    demo.add_argument("--target", type=Path, required=True)
    for action in ("validate", "check"):
        command = commands.add_parser(action)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--models", type=Path, required=True, help="local models root with the configured ONNX model")
        if action == "check":
            command.add_argument("--question", default="", help="optional local question instead of the authored cases")
    args = parser.parse_args(argv)
    try:
        if args.operation == "demo-sources":
            report = {"status": "fictional_sources_written", "source": str(write_demo_sources(args.target.absolute()))}
        else:
            prepared = _prepare(args.source.absolute(), args.models.absolute())
            report = {"status": "validated", "project_id": prepared.context.project_id,
                      "pack_epoch": prepared.pack_epoch, "pack_fingerprint": prepared.material_fingerprint}
            if prepared.fact_review is not None:
                report["fact_review"] = asdict(prepared.fact_review)
            if args.operation == "check":
                cases = asyncio.run(check_prepared_pack(prepared, args.question, passage_model_root=args.models))
                report["cases"] = [asdict(case) for case in cases]
                if any(case.status == "mismatch" for case in cases):
                    report["status"] = "self_check_mismatch"
    except (OSError, ValueError, RuntimeError) as exc:
        report = {"status": "rejected", "reason": str(exc)[:480]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return {"rejected": 2, "self_check_mismatch": 1}.get(report["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
