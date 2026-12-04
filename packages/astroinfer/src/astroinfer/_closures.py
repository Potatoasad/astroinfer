"""Functions as pytrees.

A distribution often holds a function written inline, such as a field
``lambda v: dist.Normal(v["x"] + m, 0.1)`` that closes over an array ``m``.
``Closure`` makes such a function a pytree: the arrays it captures are leaves,
and its code and other captured values are static. Inside ``ai.map`` or
``jax.vmap`` the captured arrays are then batched rather than leaked, and
under ``jax.jit`` two functions made by the same line, with the same static
captures, give the same compiled program.
"""
import types

import jax
import numpy as np

_EMPTY = object()


class _Same:
    """Static data compared by identity (a module's globals)."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, _Same) and self.value is other.value


def _has_arrays(value):
    return any(isinstance(v, (jax.Array, np.ndarray, np.generic))
               for v in jax.tree_util.tree_leaves(value))


def _cells(fn):
    out = []
    for c in fn.__closure__ or ():
        try:
            out.append(c.cell_contents)
        except ValueError:  # a cell not yet filled
            out.append(_EMPTY)
    return out


def _captures_arrays(fn, seen=None):
    """True if ``fn`` captures arrays, directly or through captured functions."""
    seen = set() if seen is None else seen
    if not isinstance(fn, types.FunctionType) or id(fn) in seen:
        return False
    seen.add(id(fn))
    for v in _cells(fn):
        if isinstance(v, types.FunctionType):
            if _captures_arrays(v, seen):
                return True
        elif v is not _EMPTY and _has_arrays(v):
            return True
    return False


class Closure:
    """A callable as a pytree; ``.fn`` rebuilds the function."""

    __slots__ = ("fn",)

    def __init__(self, fn):
        self.fn = fn


def _flatten(c):
    from .distributions.base import _Static

    fn = c.fn
    if not isinstance(fn, types.FunctionType):
        return (), ("static", _Static(fn))
    children, layout = [], []
    for v in _cells(fn):
        if isinstance(v, types.FunctionType) and v is not fn and _captures_arrays(v):
            children.append(Closure(v))
            layout.append(("closure", None))
        elif v is not _EMPTY and not isinstance(v, types.FunctionType) and _has_arrays(v):
            children.append(v)
            layout.append(("dynamic", None))
        else:
            layout.append(("static", _Static(v)))
    aux = ("function", fn.__code__, _Same(fn.__globals__), fn.__name__, fn.__qualname__,
           _Static(fn.__defaults__), _Static(fn.__kwdefaults__), tuple(layout))
    return tuple(children), aux


def _unflatten(aux, children):
    if aux[0] == "static":
        return Closure(aux[1].value)
    _, code, glob, name, qualname, defaults, kwdefaults, layout = aux
    it = iter(children)
    cells = []
    for kind, static in layout:
        if kind == "static":
            v = static.value
        else:
            v = next(it)
            if kind == "closure" and isinstance(v, Closure):
                v = v.fn
        cells.append(types.CellType() if v is _EMPTY else types.CellType(v))
    fn = types.FunctionType(code, glob.value, name, defaults.value, tuple(cells))
    fn.__qualname__ = qualname
    fn.__kwdefaults__ = kwdefaults.value
    return Closure(fn)


jax.tree_util.register_pytree_node(Closure, _flatten, _unflatten)


def is_function(value):
    return isinstance(value, types.FunctionType)


def wrap(value):
    """A function as a ``Closure``; other values unchanged."""
    return Closure(value) if isinstance(value, types.FunctionType) else value


def unwrap(value):
    return value.fn if isinstance(value, Closure) else value
