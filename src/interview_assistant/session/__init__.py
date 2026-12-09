"""Public package exports, loaded only when explicitly requested.

The simplified session imports leaf modules without activating retired owners.
"""

from importlib import import_module

_EXPORTS = {'ConversationCoordinator': ('.conversation', 'ConversationCoordinator'),
 'ConversationHistorySnapshot': ('.conversation',
                                 'ConversationHistorySnapshot'),
 'ConversationSummary': ('.conversation', 'ConversationSummary'),
 'ConversationSummaryBatch': ('.conversation', 'ConversationSummaryBatch'),
 'ConversationTurnReference': ('.conversation', 'ConversationTurnReference')}

__all__ = ['ConversationCoordinator',
 'ConversationHistorySnapshot',
 'ConversationSummary',
 'ConversationSummaryBatch',
 'ConversationTurnReference']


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
