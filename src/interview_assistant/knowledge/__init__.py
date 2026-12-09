"""Public package exports, loaded only when explicitly requested.

The simplified session imports leaf modules without activating retired owners.
"""

from importlib import import_module

_EXPORTS = {'AnswerLibrary': ('.answer_library', 'AnswerLibrary'),
 'LibraryMatch': ('.answer_library', 'LibraryMatch'),
 'LocalAnswerDecision': ('.answer_library', 'LocalAnswerDecision'),
 'ContextPackIndexInfo': ('.context_retriever', 'ContextPackIndexInfo'),
 'ContextPackRetriever': ('.context_retriever', 'ContextPackRetriever'),
 'build_context_anchor': ('.context_retriever', 'build_context_anchor'),
 'FORMAL_INTERVIEW_PROJECT_IDS': ('.context_pack',
                                  'FORMAL_INTERVIEW_PROJECT_IDS'),
 'ContextPack': ('.context_pack', 'ContextPack'),
 'ContextPackError': ('.context_pack', 'ContextPackError'),
 'ContextPackIsolationError': ('.context_pack', 'ContextPackIsolationError'),
 'context_pack_path': ('.context_pack', 'context_pack_path'),
 'load_context_pack': ('.context_pack', 'load_context_pack'),
 'requires_strict_project_isolation': ('.context_pack',
                                       'requires_strict_project_isolation')}

__all__ = ['AnswerLibrary',
 'LibraryMatch',
 'ContextPack',
 'ContextPackIndexInfo',
 'ContextPackRetriever',
 'ContextPackError',
 'ContextPackIsolationError',
 'FORMAL_INTERVIEW_PROJECT_IDS',
 'build_context_anchor',
 'context_pack_path',
 'load_context_pack',
 'requires_strict_project_isolation']


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module, attribute = target
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
