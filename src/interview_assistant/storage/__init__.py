"""Public package exports, loaded only when explicitly requested.

The simplified session imports leaf modules without activating retired owners.
"""

from importlib import import_module

_EXPORTS = {'SecretProtectionError': ('.dpapi', 'SecretProtectionError'),
 'UserSecretFile': ('.dpapi', 'UserSecretFile'),
 'protect_for_current_user': ('.dpapi', 'protect_for_current_user'),
 'unprotect_for_current_user': ('.dpapi', 'unprotect_for_current_user')}

__all__ = ['SecretProtectionError',
 'UserSecretFile',
 'protect_for_current_user',
 'unprotect_for_current_user']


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
