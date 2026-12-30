"""Supported answer services and provider-independent answer utilities.

The resident Launcher imports the transport submodule for its startup probe.
Importing every provider here used to construct the full answer/knowledge
graph as a side effect, so a missing GUI-only project catalog could crash the
Launcher before it created its mobile token.

Keep the historical public names, but resolve them lazily. The GUI still gets
the same objects when it imports them; lightweight callers can load one
submodule without importing project packs, Qt, or answer history.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS: dict[str, tuple[str, str]] = {
    "DeepSeekAnswerProvider": (".deepseek_provider", "DeepSeekAnswerProvider"),
    "DeepSeekProviderUnavailable": (".deepseek_provider", "DeepSeekProviderUnavailable"),
    "DeepSeekContextLimit": (".deepseek_provider", "DeepSeekContextLimit"),
    "AnswerProviderUnavailable": (".errors", "AnswerProviderUnavailable"),
    "DeepSeekWebResearchProvider": (".web_research", "DeepSeekWebResearchProvider"),
    "WebResearchUnavailable": (".web_research", "WebResearchUnavailable"),
    "ProviderStreamCancelled": (".streaming", "ProviderStreamCancelled"),
    "ProviderStreamCleanupError": (".streaming", "ProviderStreamCleanupError"),
    "ProviderStreamTimeout": (".streaming", "ProviderStreamTimeout"),
    "iter_bounded_provider_stream": (".streaming", "iter_bounded_provider_stream"),
    "TaggedAnswerStreamParser": (".tagged_stream", "TaggedAnswerStreamParser"),
    "TaggedText": (".tagged_stream", "TaggedText"),
    "close_async_resource": (".response_utils", "close_async_resource"),
    "parse_tagged_or_json": (".response_utils", "parse_tagged_or_json"),
    "AnswerBundleMember": (".bundles", "AnswerBundleMember"),
    "AnswerBundleCoordinator": (".bundles", "AnswerBundleCoordinator"),
    "AnswerRequestAttempt": (".bundles", "AnswerRequestAttempt"),
    "AnswerRequestBundle": (".bundles", "AnswerRequestBundle"),
    "BundleConflict": (".bundles", "BundleConflict"),
    "BundleLateEvent": (".bundles", "BundleLateEvent"),
    "BundleState": (".bundles", "BundleState"),
    "BundleTerminalConflict": (".bundles", "BundleTerminalConflict"),
    "CoverageReceipt": (".bundles", "CoverageReceipt"),
    "LogicalQuestionBundleMember": (".bundles", "LogicalQuestion"),
    "MergeReceipt": (".bundles", "MergeReceipt"),
    "has_answer_content": (".output_parser", "has_answer_content"),
    "parse_structured_answer": (".output_parser", "parse_structured_answer"),
    "strip_section_markers": (".output_parser", "strip_section_markers"),
}


def __getattr__(name: str):
    """Resolve one legacy export without importing unrelated providers."""

    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = list(_EXPORTS)
