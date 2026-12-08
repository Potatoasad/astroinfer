"""Pytree registration for core objects.

A core object's dynamic fields (arrays, NamedArrays, typed values, other laws,
NumPyro distributions, and functions with captured arrays) are pytree
children; everything else is static configuration, compared by value so that
rebuilding an equal object does not make ``jax.jit`` recompile.

A field can be forced static with ``dataclasses.field(metadata={"static": True})``.
"""
from __future__ import annotations

import dataclasses
import types

import jax
import numpy as np

_EMPTY = object()


class Static:
    """A static value, compared by equality when possible, else identity."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return stable_hash(self.value)

    def __eq__(self, other):
        if not isinstance(other, Static):
            return NotImplemented
        if self.value is other.value:
            return True
        try:
            return bool(self.value == other.value)
        except Exception:  # noqa: BLE001 - arrays and other unhashables
            return False

    def __repr__(self):
        return f"Static({self.value!r})"


def stable_hash(value, depth=0):
    """A hash consistent with equality for nested static configuration."""
    try:
        return hash(value)
    except TypeError:
        pass
    if depth > 8:
        return hash(type(value).__name__)
    if isinstance(value, dict):
        return hash(tuple(sorted((repr(k), stable_hash(v, depth + 1)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return hash(tuple(stable_hash(v, depth + 1) for v in value))
    return hash(type(value).__name__)


def has_arrays(value) -> bool:
    return any(isinstance(v, (jax.Array, np.ndarray, np.generic))
               for v in jax.tree_util.tree_leaves(value))


def is_dynamic(value) -> bool:
    """True for values that hold numbers a JAX transformation should see."""
    from numpyro.distributions import Distribution as NumPyroDistribution

    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        return True
    if isinstance(value, NumPyroDistribution):
        return True
    if isinstance(value, types.FunctionType):
        return True
    t = type(value)
    if hasattr(t, "_ai_batch_layout") or getattr(t, "_ai_pytree", False):
        return True
    if isinstance(value, (tuple, list, dict)):
        return any(is_dynamic(v) for v in (value.values() if isinstance(value, dict) else value))
    return False


# ============================================================
# Functions as pytrees
# ============================================================

class _Same:
    """Static data compared by identity (a module's globals)."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, _Same) and self.value is other.value


def cells(fn):
    out = []
    for c in fn.__closure__ or ():
        try:
            out.append(c.cell_contents)
        except ValueError:
            out.append(_EMPTY)
    return out


def _captures_arrays(fn, seen=None) -> bool:
    seen = set() if seen is None else seen
    if not isinstance(fn, types.FunctionType) or id(fn) in seen:
        return False
    seen.add(id(fn))
    for v in cells(fn):
        if isinstance(v, types.FunctionType):
            if _captures_arrays(v, seen):
                return True
        elif v is not _EMPTY and has_arrays(v):
            return True
    return False


class Closure:
    """A callable as a pytree: captured arrays are leaves, code is static."""

    __slots__ = ("fn",)

    def __init__(self, fn):
        self.fn = fn


def _closure_flatten(c):
    fn = c.fn
    if not isinstance(fn, types.FunctionType):
        return (), ("static", Static(fn))
    children, layout = [], []
    for v in cells(fn):
        if isinstance(v, types.FunctionType) and v is not fn and _captures_arrays(v):
            children.append(Closure(v))
            layout.append(("closure", None))
        elif v is not _EMPTY and not isinstance(v, types.FunctionType) and has_arrays(v):
            children.append(v)
            layout.append(("dynamic", None))
        else:
            layout.append(("static", Static(v)))
    aux = ("function", fn.__code__, _Same(fn.__globals__), fn.__name__, fn.__qualname__,
           Static(fn.__defaults__), Static(fn.__kwdefaults__), tuple(layout))
    return tuple(children), aux


def _closure_unflatten(aux, children):
    if aux[0] == "static":
        return Closure(aux[1].value)
    _, code, glob, name, qualname, defaults, kwdefaults, layout = aux
    it = iter(children)
    new_cells = []
    for kind, static in layout:
        if kind == "static":
            v = static.value
        else:
            v = next(it)
            if kind == "closure" and isinstance(v, Closure):
                v = v.fn
        new_cells.append(types.CellType() if v is _EMPTY else types.CellType(v))
    fn = types.FunctionType(code, glob.value, name, defaults.value, tuple(new_cells))
    fn.__qualname__ = qualname
    fn.__kwdefaults__ = kwdefaults.value
    return Closure(fn)


jax.tree_util.register_pytree_node(Closure, _closure_flatten, _closure_unflatten)


def wrap(value):
    return Closure(value) if isinstance(value, types.FunctionType) else value


def unwrap(value):
    return value.fn if isinstance(value, Closure) else value


# ============================================================
# Registering classes
# ============================================================

def _static_names(cls) -> frozenset:
    if dataclasses.is_dataclass(cls):
        return frozenset(f.name for f in dataclasses.fields(cls) if f.metadata.get("static"))
    return frozenset()


def _refers_to(value, obj, depth=0) -> bool:
    if value is obj:
        return True
    if depth > 6:
        return False
    if isinstance(value, types.FunctionType):
        return any(_refers_to(v, obj, depth + 1) for v in cells(value))
    if isinstance(value, (tuple, list)):
        return any(_refers_to(v, obj, depth + 1) for v in value)
    if isinstance(value, dict):
        return any(_refers_to(v, obj, depth + 1) for v in value.values())
    return False


_DYN = "__ai_dynamic__"


def flatten_object(obj):
    d = obj.__dict__
    names = sorted(n for n in d if n != _DYN)
    if _DYN in d:
        # Rebuilt from a pytree: keep the same split, whatever the leaves now
        # hold (JAX flattens structures whose leaves are placeholders).
        dyn = d[_DYN]
    else:
        forced = _static_names(type(obj))
        dyn = tuple(n for n in names
                    if n not in forced and is_dynamic(d[n]) and not _refers_to(d[n], obj))
    static = tuple((n, Static(d[n])) for n in names if n not in dyn)
    return tuple(wrap(d[n]) for n in dyn), (dyn, static)


def unflatten_object(cls, aux, children):
    dyn, static = aux
    obj = object.__new__(cls)
    for n, v in static:
        obj.__dict__[n] = v.value
    for n, v in zip(dyn, children):
        obj.__dict__[n] = unwrap(v)
    obj.__dict__[_DYN] = dyn
    return obj


def register(cls):
    """Register ``cls`` (and nothing else) as a pytree of its ``__dict__``."""
    jax.tree_util.register_pytree_node(
        cls, flatten_object, lambda aux, children: unflatten_object(cls, aux, children)
    )
    return cls
