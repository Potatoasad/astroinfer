"""
Named batch axes.

A batch axis is identified by its name, a string. ``AxisLayout`` records the
names and sizes of the external (batch) axes of an object; ``NamedArray`` is a
JAX array whose leading dimensions carry such names and whose trailing
dimensions are the intrinsic (core) dimensions of ONE value.

Matching names pair; different names form every combination. Axes made
without a name get a deterministic positional name ``__batch0`` (the last
batch dimension), ``__batch1`` (the one before it), ... so unnamed batches
align from the right as NumPy arrays do. Two unrelated batches with automatic
names can therefore align by accident; name independent batches explicitly
before combining them.
"""
from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

AUTO_PREFIX = "__batch"


class AxisError(ValueError):
    """A batch axis is missing, repeated or has the wrong size."""


def auto_name(k: int) -> str:
    """The automatic name of the k-th batch dimension counted from the right."""
    return f"{AUTO_PREFIX}{k}"


def is_auto(name: str) -> bool:
    return isinstance(name, str) and name.startswith(AUTO_PREFIX)


def auto_names(n: int) -> tuple[str, ...]:
    """Automatic names for n leading batch dimensions, right-aligned."""
    return tuple(auto_name(n - 1 - i) for i in range(n))


def check_axes(names, what="axis names") -> tuple[str, ...]:
    """``names`` as a tuple of unique nonempty strings."""
    if names is None:
        return ()
    if isinstance(names, str):
        names = (names,)
    names = tuple(names)
    for n in names:
        if not isinstance(n, str) or not n:
            raise AxisError(f"{what} must be nonempty strings, got {n!r}")
    if len(set(names)) != len(names):
        raise AxisError(f"Repeated {what}: {names}")
    return names


def free_name(base: str, taken) -> str:
    """``base`` if unused, else ``base_1``, ``base_2``, ..."""
    taken = set(taken)
    if base not in taken:
        return base
    k = 1
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


def display_name(name: str) -> str:
    """How an axis is shown: automatic names as ``#0``, ``#1``."""
    return f"#{name[len(AUTO_PREFIX):]}" if is_auto(name) else name


INDEX_SYMBOLS = {"event": "e", "component": "k", "node": "i", "draw": "j", "chain": "c",
                 "mass_node": "m", "item": "n"}


def index_symbols(axes) -> dict[str, str]:
    """A distinct index symbol for every axis, for equations."""
    out, used = {}, set()
    for a in axes:
        base = INDEX_SYMBOLS.get(a)
        if base is None:
            stem = a[len(AUTO_PREFIX):] if is_auto(a) else a
            base = "b" if is_auto(a) else (stem.lstrip("_")[:1] or "a").lower()
        sym, k = base, 1
        while sym in used:
            sym = f"{base}_{k}"
            k += 1
        used.add(sym)
        out[a] = sym
    return out


# ============================================================
# AxisLayout
# ============================================================

@dataclass(frozen=True)
class AxisLayout:
    """The names and sizes of an object's external axes, in order."""

    names: tuple[str, ...] = ()
    shape: tuple[int, ...] = ()

    def __post_init__(self):
        names = check_axes(self.names)
        shape = tuple(int(s) for s in self.shape)
        if len(names) != len(shape):
            raise AxisError(f"{len(names)} axis names {names} for shape {shape}")
        if any(s < 0 for s in shape):
            raise AxisError(f"Negative axis size in {shape}")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "shape", shape)

    @classmethod
    def from_sizes(cls, sizes: Mapping[str, int]) -> AxisLayout:
        return cls(tuple(sizes), tuple(sizes.values()))

    @property
    def sizes(self) -> dict[str, int]:
        return dict(zip(self.names, self.shape))

    @property
    def ndim(self) -> int:
        return len(self.names)

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        return iter(self.names)

    def __contains__(self, axis) -> bool:
        return axis in self.names

    def index(self, axis: str) -> int:
        try:
            return self.names.index(axis)
        except ValueError:
            raise AxisError(f"No axis {axis!r} in {self}") from None

    def size(self, axis: str) -> int:
        return self.shape[self.index(axis)]

    def select(self, axes) -> AxisLayout:
        axes = check_axes(axes)
        return AxisLayout(axes, tuple(self.size(a) for a in axes))

    def drop(self, *axes: str) -> AxisLayout:
        for a in axes:
            self.index(a)
        keep = [i for i, n in enumerate(self.names) if n not in axes]
        return AxisLayout(tuple(self.names[i] for i in keep), tuple(self.shape[i] for i in keep))

    def rename(self, mapping: Mapping[str, str]) -> AxisLayout:
        for old in mapping:
            self.index(old)
        names = tuple(mapping.get(n, n) for n in self.names)
        if len(set(names)) != len(names):
            raise AxisError(f"Renaming {dict(mapping)} makes repeated axis names {names}")
        return AxisLayout(names, self.shape)

    @classmethod
    def union(cls, *layouts: AxisLayout, what: str | None = None) -> AxisLayout:
        """
        Axes of all layouts in first-occurrence order. Equal names align;
        their sizes must be equal or one of them 1 (which broadcasts).
        """
        sizes: dict[str, int] = {}
        for lay in layouts:
            if lay is None:
                continue
            for n, s in zip(lay.names, lay.shape):
                if n not in sizes:
                    sizes[n] = s
                elif sizes[n] != s:
                    if sizes[n] == 1:
                        sizes[n] = s
                    elif s != 1:
                        where = f" in {what}" if what else ""
                        raise AxisError(
                            f"Axis {display_name(n)!r} has sizes {sizes[n]} and {s}{where}; "
                            "the same name must have the same size (or size 1)"
                        )
        return cls.from_sizes(sizes)

    def __str__(self):
        return "(" + ", ".join(f"{display_name(n)}={s}" for n, s in zip(self.names, self.shape)) + ")"

    def __repr__(self):
        return f"AxisLayout{self}"


# ============================================================
# NamedArray
# ============================================================

def _is_arraylike(x) -> bool:
    return isinstance(x, (jax.Array, np.ndarray, np.generic, int, float, complex, bool))


def _normalize_index(i, size, axis):
    """An integer, slice or 1-D integer index for one named axis."""
    if isinstance(i, slice):
        return i
    if isinstance(i, (int, np.integer)):
        i = int(i)
        if not -size <= i < size:
            raise IndexError(f"Index {i} out of range for axis {display_name(axis)!r} of size {size}")
        return i
    arr = jnp.asarray(i)
    if arr.dtype == jnp.bool_:
        if isinstance(arr, jax.core.Tracer):
            raise IndexError(
                f"Boolean masks on axis {display_name(axis)!r} have a data-dependent size "
                "under a JAX transformation; use integer indices"
            )
        if arr.shape != (size,):
            raise IndexError(f"A mask of shape {arr.shape} for axis {display_name(axis)!r} of size {size}")
        return jnp.asarray(np.flatnonzero(np.asarray(arr)))
    if arr.ndim == 0:
        return arr
    if arr.ndim != 1:
        raise IndexError(f"Index arrays for axis {display_name(axis)!r} must be 1-D")
    return arr


def _selection_drops(i) -> bool:
    return not isinstance(i, slice) and jnp.ndim(i) == 0


def _wrap(values, axes):
    """A NamedArray, or the plain array if no named axes remain."""
    return NamedArray(values, axes) if axes else values


class NamedArray:
    """
    A JAX array whose leading dimensions are named batch axes.

    ``values`` holds the data; ``axes`` names its first ``len(axes)``
    dimensions, and the remaining dimensions are the core (intrinsic)
    dimensions of one value. It is a pytree: the values are traced by JAX,
    the names are static.
    """

    __slots__ = ("_values", "_axes")
    __array_priority__ = 100

    def __init__(self, values, axes=()):
        axes = check_axes(axes, "NamedArray axes")
        if isinstance(values, NamedArray):
            raise TypeError("NamedArray(NamedArray) is ambiguous; use rename_axes or with_axes")
        if not isinstance(values, jax.Array):
            values = jnp.asarray(values)
        if len(axes) > values.ndim:
            raise AxisError(f"{len(axes)} axis names {axes} for an array of shape {values.shape}")
        self._values = values
        self._axes = axes

    def tree_flatten(self):
        return (self._values,), self._axes

    @classmethod
    def tree_unflatten(cls, axes, children):
        obj = object.__new__(cls)
        obj._values = children[0]
        obj._axes = axes
        return obj

    # --- metadata

    @property
    def values(self):
        return self._values

    @property
    def axes(self) -> tuple[str, ...]:
        return self._axes

    @property
    def shape(self):
        return tuple(self._values.shape)

    @property
    def layout(self) -> AxisLayout:
        return AxisLayout(self._axes, self.shape[: len(self._axes)])

    @property
    def sizes(self) -> dict[str, int]:
        return self.layout.sizes

    @property
    def core_shape(self):
        return self.shape[len(self._axes):]

    @property
    def ndim(self) -> int:
        return self._values.ndim

    @property
    def size(self) -> int:
        return int(prod(self.shape))

    @property
    def dtype(self):
        return self._values.dtype

    def _ai_batch_layout(self) -> AxisLayout:
        return self.layout

    # --- conversion

    def __jax_array__(self):
        return self._values

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self._values)
        return a.astype(dtype) if dtype is not None else a

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of a 0-d NamedArray")
        return self.shape[0]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __float__(self):
        return float(self._values)

    def __int__(self):
        return int(self._values)

    def __complex__(self):
        return complex(self._values)

    def __index__(self):
        return operator.index(self._values)

    def __bool__(self):
        return bool(self._values)

    def item(self):
        return self._values.item()

    def tolist(self):
        return np.asarray(self._values).tolist()

    def astype(self, dtype) -> NamedArray:
        return NamedArray(self._values.astype(dtype), self._axes)

    __hash__ = None

    # --- named operations

    def isel(self, **selection):
        """Index named axes: an integer removes the axis, a slice or a 1-D
        integer array keeps it."""
        values, axes = self._values, list(self._axes)
        lay = self.layout
        for name, i in selection.items():
            if name not in axes:
                raise AxisError(f"No axis {display_name(name)!r} in {lay}")
            pos = axes.index(name)
            i = _normalize_index(i, values.shape[pos], name)
            values = values[(slice(None),) * pos + (i,)]
            if _selection_drops(i):
                axes.pop(pos)
        return _wrap(values, tuple(axes))

    def transpose(self, *axes) -> NamedArray:
        """Permute the named axes; the core dimensions are unchanged."""
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        axes = check_axes(axes)
        if set(axes) != set(self._axes):
            raise AxisError(f"transpose needs every named axis {self._axes}, got {axes}")
        perm = [self._axes.index(a) for a in axes] + list(range(len(self._axes), self.ndim))
        return NamedArray(jnp.transpose(self._values, perm), axes)

    def rename_axes(self, mapping=None, **names) -> NamedArray:
        mapping = {**(mapping or {}), **names}
        return NamedArray(self._values, self.layout.rename(mapping).names)

    def stack_axes(self, axes, axis: str) -> NamedArray:
        """Merge the named ``axes`` (in that order) into one axis ``axis``,
        placed where the first of them was."""
        axes = check_axes(axes)
        for a in axes:
            self.layout.index(a)
        rest = [a for a in self._axes if a not in axes]
        if axis in rest:
            raise AxisError(f"Axis {axis!r} already exists in {self.layout}")
        first = min(self._axes.index(a) for a in axes)
        before = [a for a in self._axes[:first] if a not in axes]
        after = [a for a in self._axes[first:] if a not in axes]
        order = before + list(axes) + after
        t = self.transpose(*order)
        n_before = len(before)
        shape = t.shape
        merged = shape[:n_before] + (int(prod(shape[n_before:n_before + len(axes)])),) + shape[n_before + len(axes):]
        return NamedArray(t.values.reshape(merged), tuple(before) + (axis,) + tuple(after))

    # --- reductions

    def _dims(self, axis):
        """Array dimensions for an axis selector, and the named axes kept."""
        if axis is None:
            return tuple(range(self.ndim))
        sel = axis if isinstance(axis, tuple) else (axis,)
        dims = []
        for a in sel:
            if isinstance(a, str):
                if a not in self._axes:
                    raise AxisError(f"No axis {display_name(a)!r} in {self.layout}")
                dims.append(self._axes.index(a))
            else:
                d = int(a)
                dims.append(d % self.ndim if self.ndim else d)
        return tuple(sorted(set(dims)))

    def _reduce(self, fn, axis, keepdims=False, **kw):
        dims = self._dims(axis)
        out = fn(self._values, axis=dims, keepdims=keepdims, **kw)
        if keepdims:
            return _wrap(out, self._axes)
        kept = tuple(a for i, a in enumerate(self._axes) if i not in dims)
        return _wrap(out, kept)

    def sum(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.sum, axis, keepdims)

    def mean(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.mean, axis, keepdims)

    def std(self, axis=None, *, ddof=0, keepdims=False):
        return self._reduce(jnp.std, axis, keepdims, ddof=ddof)

    def var(self, axis=None, *, ddof=0, keepdims=False):
        return self._reduce(jnp.var, axis, keepdims, ddof=ddof)

    def min(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.min, axis, keepdims)

    def max(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.max, axis, keepdims)

    def prod(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.prod, axis, keepdims)

    def any(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.any, axis, keepdims)

    def all(self, axis=None, *, keepdims=False, out=None, **kw):
        return self._reduce(jnp.all, axis, keepdims)

    def logsumexp(self, axis=None, *, keepdims=False):
        return self._reduce(jax.scipy.special.logsumexp, axis, keepdims)

    def logmeanexp(self, axis=None, *, keepdims=False):
        dims = self._dims(axis)
        n = prod(self.shape[d] for d in dims)
        out = self.logsumexp(axis, keepdims=keepdims)
        return out - jnp.log(n)

    # --- indexing

    def __getitem__(self, key):
        if isinstance(key, Mapping):
            return self.isel(**key)
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str):
            return self.isel(**{key[0]: key[1]})
        if isinstance(key, str):
            raise TypeError("Index a named axis with x.isel(name=i) or x['name', i]")
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is None for k in key):
            # New dimensions have no axis to name: the result is a plain array
            # (as matplotlib and NumPy code expect).
            return self._values[key]
        if any(isinstance(k, (jax.Array, np.ndarray, list)) for k in key):
            raise IndexError(
                "NamedArray supports integers, slices and ... by position; use .isel for "
                "index arrays on named axes, or .values for other indexing"
            )
        n_ell = sum(k is Ellipsis for k in key)
        if n_ell > 1:
            raise IndexError("At most one ... in an index")
        if n_ell:
            i = key.index(Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1:]
        if len(key) > self.ndim:
            raise IndexError(f"Too many indices for shape {self.shape}")
        axes = tuple(a for i, a in enumerate(self._axes)
                     if i >= len(key) or isinstance(key[i], slice))
        return _wrap(self._values[key], axes)

    # --- arithmetic

    def _binary(self, other, op, reverse=False):
        if isinstance(other, NamedArray):
            a, b, axes = _align_pair(self, other)
        else:
            if not _is_arraylike(other) and not hasattr(other, "__jax_array__"):
                return NotImplemented
            other = jnp.asarray(other)
            a, b, axes = self._values, other, self._axes
            if other.ndim > self.ndim:
                raise AxisError(
                    f"A plain array of shape {other.shape} has more dimensions than this "
                    f"NamedArray {self.shape} {self.layout}; name its axes with with_axes"
                )
        out = op(b, a) if reverse else op(a, b)
        return _wrap(out, axes)

    def __add__(self, o): return self._binary(o, operator.add)
    def __radd__(self, o): return self._binary(o, operator.add, True)
    def __sub__(self, o): return self._binary(o, operator.sub)
    def __rsub__(self, o): return self._binary(o, operator.sub, True)
    def __mul__(self, o): return self._binary(o, operator.mul)
    def __rmul__(self, o): return self._binary(o, operator.mul, True)
    def __truediv__(self, o): return self._binary(o, operator.truediv)
    def __rtruediv__(self, o): return self._binary(o, operator.truediv, True)
    def __floordiv__(self, o): return self._binary(o, operator.floordiv)
    def __mod__(self, o): return self._binary(o, operator.mod)
    def __pow__(self, o): return self._binary(o, operator.pow)
    def __rpow__(self, o): return self._binary(o, operator.pow, True)
    def __and__(self, o): return self._binary(o, operator.and_)
    def __rand__(self, o): return self._binary(o, operator.and_, True)
    def __or__(self, o): return self._binary(o, operator.or_)
    def __ror__(self, o): return self._binary(o, operator.or_, True)
    def __lt__(self, o): return self._binary(o, operator.lt)
    def __le__(self, o): return self._binary(o, operator.le)
    def __gt__(self, o): return self._binary(o, operator.gt)
    def __ge__(self, o): return self._binary(o, operator.ge)
    def __eq__(self, o): return self._binary(o, jnp.equal)
    def __ne__(self, o): return self._binary(o, jnp.not_equal)

    def __matmul__(self, o):
        return _matmul(self, o)

    def __rmatmul__(self, o):
        return _matmul(o, self)

    def __neg__(self):
        return NamedArray(-self._values, self._axes)

    def __pos__(self):
        return self

    def __abs__(self):
        return NamedArray(jnp.abs(self._values), self._axes)

    def __invert__(self):
        return NamedArray(~self._values, self._axes)

    def __repr__(self):
        from .display import preview_text

        v = self._values
        if isinstance(v, jax.core.Tracer):
            body = f"traced {v.dtype}{list(v.shape)}"
        else:
            text = preview_text(v).replace("\n", "\n      ")
            body = f"Array({text}, dtype={v.dtype})"
        if not self._axes:
            return body
        return f"{body}\naxes: ({', '.join(f'{display_name(a)}={s}' for a, s in self.sizes.items())})"


jax.tree_util.register_pytree_node(NamedArray, NamedArray.tree_flatten, NamedArray.tree_unflatten)


def _aligned(x: NamedArray, layout: AxisLayout, core_rank: int):
    """``x.values`` with its named axes in ``layout`` order (size 1 where
    absent) and its core padded on the left to ``core_rank`` dimensions."""
    v = x.values
    present = [a for a in layout.names if a in x.axes]
    perm = [x.axes.index(a) for a in present] + list(range(len(x.axes), v.ndim))
    v = jnp.transpose(v, perm)
    shape = []
    it = iter(v.shape[: len(present)])
    for a in layout.names:
        shape.append(next(it) if a in x.axes else 1)
    core = v.shape[len(present):]
    return v.reshape(tuple(shape) + (1,) * (core_rank - len(core)) + core)


def _align_pair(a: NamedArray, b: NamedArray):
    layout = AxisLayout.union(a.layout, b.layout)
    rank = max(len(a.core_shape), len(b.core_shape))
    return _aligned(a, layout, rank), _aligned(b, layout, rank), layout.names


def align(*arrays: NamedArray):
    """The values of several NamedArrays aligned on the union of their axes."""
    layout = AxisLayout.union(*(x.layout for x in arrays))
    rank = max(len(x.core_shape) for x in arrays)
    return [_aligned(x, layout, rank) for x in arrays], layout


def _matmul(x, y):
    """``x @ y`` on the core dimensions, aligned by name over the batch axes."""
    xs = x if isinstance(x, NamedArray) else NamedArray(jnp.asarray(x))
    ys = y if isinstance(y, NamedArray) else NamedArray(jnp.asarray(y))
    layout = AxisLayout.union(xs.layout, ys.layout)
    a = _aligned(xs, layout, len(xs.core_shape))
    b = _aligned(ys, layout, len(ys.core_shape))
    n = layout.ndim
    a = jnp.broadcast_to(a, layout.shape + a.shape[n:])
    b = jnp.broadcast_to(b, layout.shape + b.shape[n:])
    flat_a = a.reshape((-1,) + a.shape[n:])
    flat_b = b.reshape((-1,) + b.shape[n:])
    out = jax.vmap(jnp.matmul)(flat_a, flat_b)
    return _wrap(out.reshape(layout.shape + out.shape[1:]), layout.names)


# ============================================================
# Module functions
# ============================================================

def layout_of(x) -> AxisLayout | None:
    """The external layout of a structural object or NamedArray, else None."""
    fn = getattr(type(x), "_ai_batch_layout", None)
    return fn(x) if fn is not None else None


def with_axes(value, axes):
    """
    Name the external dimensions of ``value``.

    A plain array gets its leading dimensions named. A NamedArray, typed value,
    distribution or measure has its existing external axes renamed, in order
    (the number of names must match). Intrinsic dimensions are never named.
    """
    axes = check_axes(axes)
    if isinstance(value, NamedArray):
        if value.axes:
            if len(axes) != len(value.axes):
                raise AxisError(f"{len(axes)} names {axes} for the axes {value.axes}")
            return value.rename_axes(dict(zip(value.axes, axes)))
        return NamedArray(value.values, axes)
    lay = layout_of(value)
    if lay is not None:
        if len(axes) != lay.ndim:
            raise AxisError(
                f"{len(axes)} names {axes} for the {lay.ndim} batch axes {lay} of "
                f"{type(value).__name__}"
            )
        return rename_axes(value, dict(zip(lay.names, axes)))
    if _is_arraylike(value) or hasattr(value, "__jax_array__"):
        return NamedArray(value, axes)
    raise TypeError(f"with_axes does not know how to name the axes of {type(value).__name__}")


def rename_axes(obj, mapping: Mapping[str, str]):
    """Rename axes everywhere in a pytree of NamedArrays and typed objects."""
    mapping = {k: v for k, v in mapping.items() if k != v}
    if not mapping:
        return obj
    lay = layout_of(obj)
    if lay is not None:
        lay.rename({k: v for k, v in mapping.items() if k in lay})

    def one(x):
        if isinstance(x, NamedArray):
            new = tuple(mapping.get(a, a) for a in x.axes)
            if len(set(new)) != len(new):
                raise AxisError(f"Renaming {mapping} makes repeated axes {new}")
            return NamedArray(x.values, new)
        return x

    def static(x):
        hook = getattr(type(x), "_ai_renamed", None)
        return hook(x, mapping) if hook is not None else x

    out = jax.tree_util.tree_map(one, obj, is_leaf=lambda x: isinstance(x, NamedArray))
    return _apply_static(out, static)


def _apply_static(obj, fn):
    """Apply ``fn`` to every structural object in ``obj`` (outermost first)."""
    obj = fn(obj)
    if isinstance(obj, NamedArray):
        return obj
    leaves, td = jax.tree_util.tree_flatten(
        obj, is_leaf=lambda x: x is not obj and hasattr(type(x), "_ai_renamed"))
    if any(hasattr(type(x), "_ai_renamed") for x in leaves):
        leaves = [_apply_static(x, fn) if hasattr(type(x), "_ai_renamed") else x for x in leaves]
        return jax.tree_util.tree_unflatten(td, leaves)
    return obj


def map(fn, *args, **kwargs):  # noqa: A001 - the public name in the specification
    """
    Call ``fn`` (written for ONE value of each argument) over the named batch
    axes of its arguments.

    The batch axes of all NamedArray, typed and distribution arguments are
    combined (matching names pair, different names form every combination);
    plain arrays and other Python values are shared by every call. Numeric
    outputs get the mapped axes in front of their own axes.
    """
    from ._batch import map_over

    return map_over(fn, args, kwargs)


def batched(fn):
    """Decorate a function written for ONE value of each argument so that it
    maps over the named batch axes of all its arguments."""
    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        return map(fn, *args, **kwargs)

    return wrapper


def batched_method(fn):
    """Decorate a method written for ONE object so that it maps over the
    batch axes of ``self``; the other arguments are shared."""
    from functools import wraps

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        return map(lambda s: fn(s, *args, **kwargs), self)

    return wrapper


def stack(values: Sequence, axis: str):
    """Stack compatible objects along a new leading axis ``axis``."""
    from ._batch import stack_objects

    return stack_objects(list(values), check_axes(axis)[0])


def concatenate(values: Sequence, axis: str):
    """Join compatible objects along their existing axis ``axis``."""
    from ._batch import concatenate_objects

    return concatenate_objects(list(values), check_axes(axis)[0])
