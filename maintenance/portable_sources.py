"""Find the portable application's in-tree import closure without executing it."""

from __future__ import annotations

import ast
import codecs
import importlib.util
from collections.abc import Callable
from pathlib import Path
from pprint import pformat

ENTRY = "interview_assistant.simplified_app"
RETIRED = ("interview_assistant.resident", "interview_assistant.application.controller",
           "interview_assistant.application.composition", "interview_assistant.ui.main_window",
           "interview_assistant.application.asr_pipeline",
           "interview_assistant.application.cloud_asr_pipeline",
           "interview_assistant.application.question_coordinator",
           "interview_assistant.asr.qwen", "interview_assistant.speaker",
           "interview_assistant.storage.sqlite_store", "interview_assistant.storage.async_writer",
           "interview_assistant.storage.runtime_v", "interview_assistant.release_",
           "interview_assistant.web.mobile_server", "interview_assistant.web.dual_phone_server",
           "interview_assistant.main", "interview_assistant.launcher", "interview_assistant.qwen_standby_app",
           "interview_assistant.asr.faster_whisper_provider", "interview_assistant.storage.speaker_profiles")


def _assignment_value(tree: ast.Module, name: str) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return node.value
    return None


def portable_source(module: str, source: bytes, included: dict[str, Path]) -> bytes:
    """Project a lazy package's declared exports onto the modules being shipped."""
    if included[module].name != "__init__.py":
        return source
    tree = ast.parse(source)
    declaration = _assignment_value(tree, "_EXPORTS")
    if declaration is None:
        return source
    exports = ast.literal_eval(declaration)
    retained = {name: target for name, target in exports.items()
                if importlib.util.resolve_name(target[0], module) in included}
    if retained == exports:
        return source

    edits = [(declaration, retained)]
    public = _assignment_value(tree, "__all__")
    if isinstance(public, (ast.List, ast.Tuple)):
        names = ast.literal_eval(public)
        removed = exports.keys() - retained.keys()
        edits.append((public, type(names)(name for name in names if name not in removed)))

    # AST columns are byte offsets. Rewrite declarations while keeping
    # surrounding code and the original newline convention intact.
    prefix = codecs.BOM_UTF8 if source.startswith(codecs.BOM_UTF8) else b""
    body = source[len(prefix):]
    lines = body.splitlines(keepends=True)
    newline = "\r\n" if b"\r\n" in body else "\n"
    for node, value in sorted(edits, key=lambda edit: (edit[0].lineno, edit[0].col_offset), reverse=True):
        start = sum(map(len, lines[:node.lineno - 1])) + node.col_offset
        end = sum(map(len, lines[:node.end_lineno - 1])) + node.end_col_offset
        replacement = pformat(value, sort_dicts=False).replace("\n", newline).encode("utf-8")
        body = body[:start] + replacement + body[end:]
    return prefix + body


def production_sources(
    workspace: Path, *, entries: tuple[str, ...] = (ENTRY,), read_source: Callable[[Path], str] | None = None,
) -> tuple[dict[str, Path], list[str]]:
    """Follow local imports, including function-local imports, without executing them."""
    modules, trees, exports = {}, {}, {}
    for path in (workspace / "src/interview_assistant").rglob("*.py"):
        parts = path.relative_to(workspace / "src").with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        modules[name] = path
        source = path.read_text(encoding="utf-8-sig") if read_source is None else read_source(path)
        trees[name] = ast.parse(source)
        declaration = _assignment_value(trees[name], "_EXPORTS") if path.name == "__init__.py" else None
        if declaration is not None:
            exports[name] = ast.literal_eval(declaration)

    def walk(node):
        if isinstance(node, ast.If) and (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"):
            for child in node.orelse:
                yield from walk(child)
            return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    selected, pending = {}, list(entries)
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        if name.startswith(RETIRED):
            raise ValueError(f"retired import still reachable: {name}")
        selected[name] = modules[name]
        package = name if modules[name].name == "__init__.py" else name.rpartition(".")[0]
        parent = name.rpartition(".")[0]
        while parent:
            if parent in modules:
                pending.append(parent)
            parent = parent.rpartition(".")[0]
        for node in walk(trees[name]):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names if alias.name in modules)
            elif isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
                if base in modules:
                    pending.append(base)
                for alias in node.names:
                    child = str(base) + "." + alias.name
                    if child in modules:
                        pending.append(child)
                    target = exports.get(base, {}).get(alias.name)
                    if target:
                        pending.append(importlib.util.resolve_name(target[0], base))
    excluded = sorted(name for name in modules if name.startswith(RETIRED))
    return selected, excluded
