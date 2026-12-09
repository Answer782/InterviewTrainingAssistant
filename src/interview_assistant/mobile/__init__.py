"""Phone primitives loaded only when their public names are requested."""

from importlib import import_module

_EXPORTS = {'AnswerNavigator': ('.dual_phone', 'AnswerNavigator'),
 'AnswerRecord': ('.dual_phone', 'AnswerRecord'),
 'LogicalQuestionRevisionKey': ('.dual_phone', 'LogicalQuestionRevisionKey'),
 'MobileRole': ('.dual_phone', 'MobileRole'),
 'PhysicalAnswerKey': ('.dual_phone', 'PhysicalAnswerKey'),
 'RemoteCommand': ('.dual_phone', 'RemoteCommand'),
 'RemoteScope': ('.dual_phone', 'RemoteScope'),
 'RoleTokenSet': ('.dual_phone', 'RoleTokenSet')}

__all__ = ['AnswerNavigator',
 'AnswerRecord',
 'LogicalQuestionRevisionKey',
 'MobileRole',
 'PhysicalAnswerKey',
 'RemoteCommand',
 'RemoteScope',
 'RoleTokenSet']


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
