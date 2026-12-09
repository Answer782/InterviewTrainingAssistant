"""PySide6 presentation layer."""

from importlib import import_module

_EXPORTS = {}
__all__ = list(_EXPORTS)


def __getattr__(name):
    # The new thin desktop must not load the retired controller/resident graph
    # merely because it shares a presentation package with historical code.
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module, attribute = target
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value
