"""Named axes: layouts, named arrays, alignment and ``map``.

Every batched AstroInfer object names its external batch axes. This module
holds the one implementation of what those names mean, shared by parameter
dataclasses, numerical results and (in later layers) distributions and
measures.

Alignment rules for external batch axes:

1. Identically named axes pair element by element.
2. Differently named axes form a Cartesian product.
3. An object missing an axis is shared along it.

Same-name axes must have the same size. Output axes follow the order of
first occurrence among the inputs. An object with batch axes but no names
cannot be aligned with named objects; name it with ``with_axes``.

Objects take part in alignment through a small protocol, so this module does
not import the classes that implement it:

    _ai_layout()        AxisLayout of the external batch axes; None if the
                        object is batched but unnamed
    _ai_batch_shape()   positional batch shape
    _ai_strip(names)    (pytree with every axis name removed,
                         leading axis names of each of its leaves)
    _ai_restore(outer)  the object returned by a vmapped function, with the
                        mapped axes ``outer`` prepended to its own names
    _ai_with_axes(axes) the same object with its batch axes renamed

A leaf's leading axis names are the trailing names of its owner (NumPy
right alignment within one object); a leaf axis of length 1 where its owner
has a longer axis is broadcast inside the owner.
"""
import builtins
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Number

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp as _logsumexp


__all__ = [
    "AxisError",
    "AxisLayout",
    "NamedArray",
    "concatenate",
    "map",
    "stack",
    "with_axes",
]


class AxisError(ValueError):
    """Named axes that cannot be combined as requested."""


# ============================================================
# AxisLayout
# ============================================================

_AUTO_COUNTER = itertools.count(1)

#: Conventional index symbols for display, by axis name.
INDEX_SYMBOLS = {
    "experiment": "e", "event": "e", "component": "k", "node": "i", "draw": "j",
    "chain": "c", "hyper": "h", "star": "s", "planet": "p", "binary": "b",
    "hypothesis": "h", "grid": "g", "item": "n",
}


class Axis:
    """
    A batch axis: a name, an optional LaTeX index symbol and an identity.

    An axis named by the user (``"event"`` or ``Axis("event", latex="e")``)
    is identified by its name: every axis called ``"event"`` is the same axis,
    so objects with it pair element by element. An axis made automatically by
    an operation (the ``draw`` axis of ``sample(N=...)``, the ``node`` axis of
    a rule) also carries a hidden identity. Objects derived from it keep the
    identity and pair with it; an independent axis with the same name is a
    different axis, and combining the two raises an error instead of pairing
    them by accident. The LaTeX symbol is display only.
    """

    __slots__ = ("name", "latex", "uid")

    def __init__(self, name, latex=None, uid=None):
        if not isinstance(name, str) or not name:
            raise AxisError(f"Axis names must be non-empty strings, got {name!r}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "latex", latex)
        object.__setattr__(self, "uid", uid)

    def __setattr__(self, key, value):
        raise AttributeError("Axis is immutable")

    @classmethod
    def auto(cls, name, seed=None, latex=None):
        """An automatic axis. With ``seed`` (hashable) the identity is
        deterministic, so rebuilding the same object gives the same axis."""
        uid = ("seed", hash((name, seed))) if seed is not None else ("n", next(_AUTO_COUNTER))
        return cls(name, latex, uid)

    @property
    def automatic(self):
        return self.uid is not None

    def __eq__(self, other):
        # An axis equals its display name, so ``x.batch_axes == ("draw",)``
        # reads naturally. Alignment compares identities with same_axis.
        if isinstance(other, str):
            return self.name == other
        if isinstance(other, Axis):
            return self.name == other.name and self.uid == other.uid
        return NotImplemented

    def __hash__(self):
        return hash(self.name)

    def __str__(self):
        return self.name

    def __repr__(self):
        return repr(self.name) if self.uid is None else f"{self.name}"

    def __reduce__(self):
        return (Axis, (self.name, self.latex, self.uid))


def same_axis(a, b):
    """Whether ``a`` and ``b`` are the same axis (names and identities)."""
    ua = a.uid if isinstance(a, Axis) else None
    ub = b.uid if isinstance(b, Axis) else None
    return axis_name(a) == axis_name(b) and ua == ub


def axis_name(a):
    """The display name of an axis (a string or an ``Axis``)."""
    return a.name if isinstance(a, Axis) else a


def axis_key(a):
    """An axis as stored: a plain string for a user-named axis without LaTeX."""
    if isinstance(a, Axis) and a.uid is None and a.latex is None:
        return a.name
    return a


def free_name(base, taken):
    """``base``, or ``base_1``, ``base_2``, ... if that name is taken."""
    taken = {axis_name(t) for t in taken}
    if base not in taken:
        return base
    k = 1
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


def check_names(names, what="axis names"):
    """``names`` as a tuple of unique axes (strings or ``Axis``)."""
    if isinstance(names, (str, Axis)):
        names = (names,)
    names = tuple(axis_key(n) for n in names)
    for n in names:
        if not isinstance(n, (str, Axis)) or not axis_name(n):
            raise AxisError(f"{what} must be non-empty strings, got {n!r}")
    labels = [axis_name(n) for n in names]
    if len(set(labels)) != len(labels):
        dup = sorted({n for n in labels if labels.count(n) > 1})
        raise AxisError(f"Repeated {what} {dup}; names must be unique")
    return names


def index_symbols(axes):
    """Short LaTeX index symbols for ``axes``, distinct within the list."""
    out, used = [], set()
    pool = "ijklmnpqrstuvwxyzabcdfgh"
    for a in axes:
        name = axis_name(a)
        if isinstance(a, Axis) and a.latex:
            sym = a.latex
        else:
            sym = INDEX_SYMBOLS.get(name, name[0].lower() if name[0].isalpha() else "i")
        if sym in used:
            base = sym
            sym = next((c for c in pool if c not in used), base + "'")
        used.add(sym)
        out.append(sym)
    return out


@dataclass(frozen=True)
class AxisLayout:
    """Axes (strings or ``Axis``) and their sizes, in order."""

    names: tuple = ()
    shape: tuple = ()

    def __post_init__(self):
        names = check_names(self.names)
        shape = tuple(int(s) for s in self.shape)
        if len(names) != len(shape):
            raise AxisError(f"{len(names)} axis names {names} for shape {shape}")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "shape", shape)

    @classmethod
    def from_sizes(cls, sizes: Mapping):
        return cls(tuple(sizes), tuple(sizes.values()))

    @property
    def labels(self) -> tuple:
        """The display names of the axes."""
        return tuple(axis_name(n) for n in self.names)

    @property
    def sizes(self) -> dict:
        """``{display name: size}``."""
        return dict(zip(self.labels, self.shape))

    @property
    def ndim(self) -> int:
        return len(self.names)

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        return iter(self.names)

    def _find(self, name):
        """Position of ``name``: the axis itself, or its display name."""
        for i, n in enumerate(self.names):
            if same_axis(n, name):
                return i
        if isinstance(name, str):
            for i, n in enumerate(self.names):
                if axis_name(n) == name:
                    return i
        return None

    def __contains__(self, name):
        return self._find(name) is not None

    def key(self, name):
        """The stored axis for ``name`` (a display name or an axis)."""
        return self.names[self.index(name)]

    def index(self, name) -> int:
        i = self._find(name)
        if i is None:
            raise AxisError(f"No axis {axis_name(name)!r} in ({self})")
        return i

    def size(self, name) -> int:
        return self.shape[self.index(name)]

    def select(self, names):
        """The layout of ``names``, in the given order."""
        return AxisLayout(tuple(self.key(n) for n in names), tuple(self.size(n) for n in names))

    def drop(self, *names):
        drop = {self.index(n) for n in names}
        return self.select([n for i, n in enumerate(self.names) if i not in drop])

    def rename(self, mapping):
        new = list(self.names)
        for old, to in mapping.items():
            new[self.index(old)] = to
        return AxisLayout(tuple(new), self.shape)

    @classmethod
    def union(cls, *layouts, what=None):
        """
        Every axis of the layouts, in order of first occurrence.

        The same axis must have the same size everywhere. Two different axes
        with the same name (two independent automatic ``draw`` axes, say) are
        an error: they would otherwise pair or cross by accident.
        """
        where = f" in {what}" if what else ""
        names, shape, by_label = [], [], {}
        for layout in layouts:
            for n, s in zip(layout.names, layout.shape):
                label = axis_name(n)
                if label in by_label:
                    i = by_label[label]
                    if not same_axis(names[i], n):
                        raise AxisError(
                            f"Two different axes are both called {label!r}{where}: they "
                            "come from independent operations (two separate samples, "
                            "say). Name one explicitly (axis=...) or rename it with "
                            ".rename_axes(...) to cross them, or derive both from the "
                            "same object to pair them."
                        )
                    if shape[i] != s:
                        raise AxisError(
                            f"Axis {label!r} has size {shape[i]} in one input and {s} in "
                            f"another{where}. The same axis pairs element by element and "
                            "must have equal sizes."
                        )
                    continue
                by_label[label] = len(names)
                names.append(n)
                shape.append(s)
        return cls(tuple(names), tuple(shape))

    def __str__(self):
        return ", ".join(f"{axis_name(n)}={s}" for n, s in zip(self.names, self.shape))

    def __repr__(self):
        return f"AxisLayout({self})"


# ============================================================
# The unit protocol
# ============================================================

def is_unit(x) -> bool:
    """True for objects that take part in named alignment."""
    return hasattr(type(x), "_ai_strip")


def layout_of(x):
    """The external batch layout of ``x``: AxisLayout, () layout, or None.

    Raw arrays and other values are shared, so their layout is empty.
    """
    return x._ai_layout() if is_unit(x) else AxisLayout()


def _leaf_rank(x):
    return jnp.ndim(x) if isinstance(x, (Number, np.ndarray, np.generic, jax.Array)) else 0


def _prepare_leaf(leaf, leaf_names, union, mapped):
    """
    ``(array, names)`` for one leaf: broadcast length-1 axes among ``mapped``
    removed, then the mapped axes first in the order of ``union``, then the
    others in their own order.
    """
    if not leaf_names:
        return leaf, ()
    leaf = jnp.asarray(leaf)
    squeeze = tuple(
        i for i, n in enumerate(leaf_names)
        if n in mapped and leaf.shape[i] == 1 and union.size(n) != 1
    )
    if squeeze:
        leaf = jnp.squeeze(leaf, axis=squeeze)
        leaf_names = tuple(n for i, n in enumerate(leaf_names) if i not in squeeze)
    k = len(leaf_names)
    first = sorted(
        (i for i in range(k) if leaf_names[i] in mapped),
        key=lambda i: union.index(leaf_names[i]),
    )
    order = first + [i for i in range(k) if leaf_names[i] not in mapped]
    if order != list(range(k)):
        leaf = jnp.transpose(leaf, tuple(order) + tuple(range(k, leaf.ndim)))
        leaf_names = tuple(leaf_names[i] for i in order)
    return leaf, leaf_names


class _Const:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def _is_array_leaf(x):
    return isinstance(x, (Number, np.ndarray, np.generic, jax.Array))


# ============================================================
# map
# ============================================================

def map(fn, *args, **kwargs):
    """
    Given ONE function operating on individual mathematical objects, and
    possibly batched arguments, evaluate the function over their aligned
    external batch axes and return the batched result.

    Batched arguments are parameter dataclasses, NamedArrays and batched
    distributions (and other objects implementing the alignment protocol),
    anywhere inside the positional and keyword arguments. Each call of
    ``fn`` receives one element of each: an object without batch axes, or
    the array of a NamedArray's unnamed trailing axes. Everything else
    (Python numbers, raw arrays, unbatched objects, callables) is shared by
    every call unchanged; raw arrays are never mapped.

    The result has the aligned axes leading every output: arrays become
    NamedArrays, and returned NamedArrays, parameter dataclasses and
    distributions keep their own axes after the mapped ones. Without
    batched arguments, ``fn`` is called once and its result returned
    unchanged.

    When no argument has axis names, batched parameter dataclasses
    broadcast positionally as in NumPy and the result carries no names.
    Mixing named and unnamed batched arguments is an error.
    """
    return _map(fn, args, kwargs)


def _map(fn, args, kwargs, *, only=None, inner_names=True, positional_output=False):
    """
    The engine behind ``map``.

    only:
        Map over these axes only (None: every axis). Objects keep their
        other axes; inside ``fn`` they still carry those names unless
        ``inner_names`` is False.
    positional_output:
        Return the vmapped result without naming its axes (for callers that
        use private axis names to express positional batching).
    """
    # Keyword values are flattened in the order given, not sorted by name,
    # so the output axes follow the order the caller wrote.
    keys = tuple(kwargs)
    flat, treedef = jax.tree_util.tree_flatten(
        (args, tuple(kwargs[k] for k in keys)), is_leaf=is_unit
    )
    # A NamedArray without named axes is ONE value: pass its array.
    flat = [x.values if isinstance(x, NamedArray) and not x.axes else x for x in flat]
    args, kw = treedef.unflatten(flat)
    kwargs = dict(zip(keys, kw))
    units = [i for i, x in enumerate(flat) if is_unit(x)]
    layouts = {i: flat[i]._ai_layout() for i in units}
    named = [i for i in units if layouts[i] is not None and layouts[i].ndim]
    unnamed = [i for i in units if layouts[i] is None]

    if named and unnamed:
        # Some inputs have axis names and some do not: drop the names and
        # broadcast every input by position, as plain arrays would.
        for i in named:
            flat[i] = with_axes(flat[i], None)
            layouts[i] = flat[i]._ai_layout()
        unnamed = [i for i in units if layouts[i] is None]
        named = []
    if not named and not unnamed:
        return fn(*args, **kwargs)

    positional = not named
    if positional:
        shapes = [flat[i]._ai_batch_shape() for i in unnamed]
        try:
            shape = np.broadcast_shapes(*shapes)
        except ValueError:
            raise AxisError(
                f"Unnamed batch shapes {shapes} do not broadcast"
            ) from None
        temp = tuple(f"__axis{k}" for k in range(len(shape)))
        union = AxisLayout(temp, shape)
        unit_names = {
            i: temp[len(temp) - len(flat[i]._ai_batch_shape()):] for i in unnamed
        }
        inner_names = False
    else:
        union = AxisLayout.union(*(layouts[i] for i in named))
        unit_names = {i: layouts[i].names for i in named}

    mapped = union if only is None else union.select([n for n in union.names if n in only])
    if not mapped.ndim:
        return fn(*args, **kwargs)

    pieces = {}            # unit index -> (stripped treedef, leaf slice, remaining names)
    leaves, leaf_names = [], []
    for i in sorted(unit_names):
        stripped, names_per_leaf = flat[i]._ai_strip(unit_names[i])
        ls, td = jax.tree_util.tree_flatten(stripped)
        if len(ls) != len(names_per_leaf):
            raise AxisError(
                f"{type(flat[i]).__name__} reported {len(names_per_leaf)} leaf "
                f"layouts for {len(ls)} leaves"
            )
        # Array leaves go through vmap; anything else (a callable inside a
        # distribution, say) is passed unchanged by closure.
        slots = []
        for leaf, ln in zip(ls, names_per_leaf):
            if _is_array_leaf(leaf):
                leaf, ln = _prepare_leaf(leaf, ln, union, mapped)
                slots.append(len(leaves))
                leaves.append(leaf)
                leaf_names.append(ln)
            else:
                slots.append(_Const(leaf))
        remaining = tuple(n for n in unit_names[i] if n not in mapped)
        pieces[i] = (td, slots, remaining if inner_names else ())

    def body(*mapped_leaves):
        values = list(flat)
        for i, (td, slots, remaining) in pieces.items():
            obj = td.unflatten([
                s.value if isinstance(s, _Const) else mapped_leaves[s] for s in slots
            ])
            if remaining:
                obj = with_axes(obj, remaining)
            values[i] = obj
        a, k = treedef.unflatten(values)
        return fn(*a, **dict(zip(keys, k)))

    f = body
    for name in reversed(mapped.names):
        in_axes = tuple(0 if name in ln else None for ln in leaf_names)
        f = jax.vmap(f, in_axes=in_axes)
    out = f(*leaves)

    if positional_output:
        return out
    if positional:
        def check(x):
            if is_unit(x) and (x._ai_layout() or AxisLayout()).ndim:
                raise AxisError(
                    "A function mapped over unnamed batch axes returned an object "
                    "with named axes; name the inputs' axes too."
                )
            return x
        jax.tree_util.tree_map(check, out, is_leaf=is_unit)
        return out
    return restore(out, mapped)


def restore(out, outer: AxisLayout):
    """Name the leading ``outer`` axes of every leaf of a vmapped result."""
    def one(x):
        if is_unit(x):
            return x._ai_restore(outer)
        if isinstance(x, (Number, np.ndarray, np.generic, jax.Array)):
            return NamedArray(x, outer.names)
        return x
    return jax.tree_util.tree_map(one, out, is_leaf=is_unit)


# ============================================================
# with_axes, stack, concatenate
# ============================================================

def with_axes(obj, axes):
    """
    ``obj`` with its batch axes named ``axes`` (None removes the names).

    Declares what existing leading axes mean; the numbers do not change.
    A raw array becomes a NamedArray whose leading axes are ``axes``.
    """
    if is_unit(obj):
        return obj._ai_with_axes(None if axes is None else check_names(axes))
    if axes is None:
        return obj
    return NamedArray(obj, axes)


def stack(objects: Sequence, axis=None):
    """Stack objects with identical layouts along a new leading axis ``axis``
    (an automatic ``item`` axis by default)."""
    objects = list(objects)
    if not objects:
        raise ValueError("stack needs at least one object")
    if axis is None:
        taken = AxisLayout.union(*(layout_of(o) or AxisLayout() for o in objects)).names
        axis = Axis.auto(free_name("item", taken))
    first = objects[0]
    if not all(type(o) is type(first) for o in objects):
        raise TypeError("stack needs objects of one type")
    if not hasattr(type(first), "_ai_stack"):
        if is_unit(first):
            raise TypeError(f"{type(first).__name__} cannot be stacked")
        return NamedArray(jnp.stack([jnp.asarray(o) for o in objects]), (axis,))
    return type(first)._ai_stack(objects, axis)


def concatenate(objects: Sequence, axis: str):
    """Join objects along their existing axis ``axis``."""
    objects = list(objects)
    if not objects:
        raise ValueError("concatenate needs at least one object")
    first = objects[0]
    if not all(type(o) is type(first) for o in objects):
        raise TypeError("concatenate needs objects of one type")
    if not hasattr(type(first), "_ai_concatenate"):
        raise TypeError(f"{type(first).__name__} cannot be concatenated")
    return type(first)._ai_concatenate(objects, axis)


def common_layout(objects, what):
    """The shared layout of ``objects``; their names must agree as sets."""
    layouts = [o._ai_layout() for o in objects]
    if any(lay is None for lay in layouts):
        raise AxisError(f"{what} needs named (or unbatched) objects")
    first = layouts[0]
    for lay in layouts[1:]:
        if set(lay.names) != set(first.names):
            raise AxisError(
                f"{what} needs objects with the same axes, got ({first}) and ({lay})"
            )
    return layouts


# ============================================================
# Axis operations on one array with leading named axes
# ============================================================

def _normalize_index(i, size, name):
    if isinstance(i, (bool, np.bool_)):
        raise TypeError(f"{name}: a boolean is not an index")
    if isinstance(i, (int, np.integer)):
        i = int(i)
        if not -size <= i < size:
            raise IndexError(f"Index {i} out of range for axis {name!r} of size {size}")
        return i % size
    if isinstance(i, slice):
        return i
    arr = np.asarray(i) if isinstance(i, (list, tuple, np.ndarray)) else i
    if jnp.ndim(arr) != 1:
        raise IndexError(
            f"{name}: select with an integer, a slice, or a 1-D integer or "
            "boolean array"
        )
    if isinstance(arr, np.ndarray):
        if arr.dtype.kind == "b":
            if arr.shape[0] != size:
                raise IndexError(f"{name}: boolean mask of length {arr.shape[0]} for size {size}")
            arr = np.flatnonzero(arr)
        elif arr.dtype.kind not in "iu":
            raise IndexError(f"{name}: index arrays must be integer or boolean")
        elif arr.size and (arr.min() < -size or arr.max() >= size):
            raise IndexError(f"{name}: index out of range for size {size}")
    return arr


def isel_leaf(leaf, leaf_names, layout, selections):
    """Apply ``{name: index}`` to the leading named axes of one leaf.

    An axis of length 1 broadcast inside its owner is indexed at 0 for an
    integer and left alone otherwise.
    """
    leaf = jnp.asarray(leaf)
    names = list(leaf_names)
    for name in sorted(selections, key=lambda n: -names.index(n) if n in names else 1):
        if name not in names:
            continue
        p = names.index(name)
        i = selections[name]
        broadcast = leaf.shape[p] == 1 and layout.size(name) != 1
        if isinstance(i, int):
            leaf = jnp.take(leaf, 0 if broadcast else i, axis=p)
            del names[p]
        elif not broadcast:
            idx = (slice(None),) * p + (i,)
            leaf = leaf[idx]
    return leaf, tuple(names)


def selected_layout(layout, selections):
    """The layout after ``isel`` with normalized ``selections``."""
    names, shape = [], []
    for n, s in zip(layout.names, layout.shape):
        if n not in selections:
            names.append(n)
            shape.append(s)
            continue
        i = selections[n]
        if isinstance(i, int):
            continue
        names.append(n)
        shape.append(len(range(*i.indices(s))) if isinstance(i, slice) else int(jnp.shape(i)[0]))
    return AxisLayout(tuple(names), tuple(shape))


def normalize_selections(layout, selections):
    """``{axis: normalized index}``, with display names resolved to the axes."""
    out = {}
    for name, i in selections.items():
        out[layout.key(name)] = _normalize_index(i, layout.size(name), axis_name(name))
    return out


# ============================================================
# NamedArray
# ============================================================

def _is_array_like(x):
    return isinstance(x, (np.ndarray, np.generic, jax.Array))


@jax.tree_util.register_pytree_node_class
class NamedArray:
    """
    A JAX array whose leading axes have names.

    ``NamedArray(values, axes=("event", "node"))``: the first ``len(axes)``
    axes of ``values`` are named; any further trailing axes are unnamed. It
    behaves as the array it wraps: shapes, positional indexing, reductions
    and ``jnp`` or NumPyro functions work on it (the last return plain JAX
    arrays). On top of that:

        x + y               aligns axes by name when both are NamedArrays
        x + raw_array       broadcasts by position, as JAX would
        x.isel(event=0)     selects by name; x["event", 0] does the same
        x.sum("event")      reduces by name; x.sum(0) and x.sum() by position
        x.transpose("draw", "event")
        ai.map(f, x)        applies f per element and keeps the names
    """

    __array_priority__ = 100

    def __init__(self, values, axes=()):
        values = values if isinstance(values, jax.Array) else jnp.asarray(values)
        axes = check_names(axes)
        if len(axes) > values.ndim:
            raise AxisError(
                f"{len(axes)} axis names {axes} for an array of shape {values.shape}"
            )
        self.values = values
        self.axes = axes

    # --------------------------------------------------------
    # pytree
    # --------------------------------------------------------

    def tree_flatten(self):
        return (self.values,), self.axes

    @classmethod
    def tree_unflatten(cls, axes, children):
        obj = object.__new__(cls)
        obj.values = children[0]
        obj.axes = axes
        return obj

    # --------------------------------------------------------
    # Shape information
    # --------------------------------------------------------

    @property
    def shape(self):
        return tuple(self.values.shape)

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def ndim(self):
        return self.values.ndim

    @property
    def layout(self) -> AxisLayout:
        return AxisLayout(self.axes, self.shape[: len(self.axes)])

    @property
    def sizes(self) -> dict:
        return self.layout.sizes

    batch_axes = property(lambda self: self.axes)
    batch_shape = property(lambda self: self.shape[: len(self.axes)])
    batch_sizes = sizes

    @property
    def core_shape(self):
        """Shape of the unnamed trailing axes."""
        return self.shape[len(self.axes):]

    # --------------------------------------------------------
    # Alignment protocol
    # --------------------------------------------------------

    def _ai_layout(self):
        return self.layout

    def _ai_batch_shape(self):
        return self.batch_shape

    def _ai_strip(self, names):
        return self.values, [tuple(names)]

    def _ai_restore(self, outer):
        overlap = set(outer.names) & set(self.axes)
        if overlap:
            raise AxisError(
                f"A mapped function returned axes {sorted(overlap)} that are also "
                "mapped axes; rename them"
            )
        return NamedArray(self.values, outer.names + self.axes)

    def _ai_with_axes(self, axes):
        return NamedArray(self.values, () if axes is None else axes)

    @classmethod
    def _ai_stack(cls, objects, axis):
        layouts = common_layout(objects, "stack")
        order = layouts[0].names
        if axis in order:
            raise AxisError(f"stack: axis {axis!r} already exists")
        values = [o.transpose(*order).values for o in objects]
        AxisLayout.union(*(o.layout for o in objects), what="stack")
        return NamedArray(jnp.stack(values), (axis,) + order)

    @classmethod
    def _ai_concatenate(cls, objects, axis):
        common_layout(objects, "concatenate")
        order = objects[0].axes
        if axis not in order:
            raise AxisError(f"concatenate: no axis {axis!r}")
        moved = [o.transpose(*order) for o in objects]
        others = [o.layout.drop(axis) for o in moved]
        AxisLayout.union(*others, what="concatenate")
        return NamedArray(
            jnp.concatenate([o.values for o in moved], axis=order.index(axis)), order
        )

    # --------------------------------------------------------
    # Axis manipulation
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Array interface
    # --------------------------------------------------------

    def __jax_array__(self):
        return self.values

    def __array__(self, dtype=None, copy=None):
        out = np.asarray(self.values)
        return out.astype(dtype) if dtype is not None else out

    @property
    def size(self):
        return int(np.prod(self.shape))

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of a 0-d array")
        return self.shape[0]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __float__(self):
        return float(self.values)

    def __int__(self):
        return int(self.values)

    def __complex__(self):
        return complex(self.values)

    def __index__(self):
        return int(self.values)

    def __bool__(self):
        return bool(self.values)

    def item(self):
        return self.values.item()

    def tolist(self):
        return self.values.tolist()

    def astype(self, dtype):
        return NamedArray(self.values.astype(dtype), self.axes)

    @property
    def T(self):
        """All axes reversed; the names follow when every axis is named."""
        if len(self.axes) == self.ndim:
            return NamedArray(self.values.T, tuple(reversed(self.axes)))
        return self.values.T

    def reshape(self, *shape):
        """A reshaped plain array (names cannot follow a reshape), or self if unchanged."""
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        out = self.values.reshape(shape)
        return self if out.shape == self.shape else out

    def ravel(self):
        return self.values.ravel()

    def _with_values(self, values, axes):
        """A NamedArray if ``axes`` still name a leading run of ``values``."""
        axes = tuple(axes)
        if not axes or len(axes) > jnp.ndim(values):
            # Nothing left to name: a plain JAX array, which jax.grad accepts.
            return values
        return NamedArray(values, axes)

    # --------------------------------------------------------
    # Indexing
    # --------------------------------------------------------

    def __getitem__(self, key):
        if isinstance(key, Mapping):
            return self.isel(**{str(k): v for k, v in key.items()})
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str):
            return self.isel(**{key[0]: key[1]})
        if isinstance(key, str):
            raise AxisError(
                f"Index by name with x[{key!r}, i] or x.isel({key}=i); x[{key!r}] alone "
                "does not say which entries"
            )
        values = self.values[key]
        return self._with_values(values, self._indexed_axes(key))

    def _indexed_axes(self, key):
        """Names of the leading axes after positional indexing with ``key``."""
        key = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in key):
            i = next(j for j, k in enumerate(key) if k is Ellipsis)
            consumed = sum(1 for k in key if k is not None and k is not Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - consumed) + key[i + 1:]
        advanced = [k for k in key if _is_array_like(k) and jnp.ndim(k) > 0]
        if len(advanced) > 1 or any(jnp.ndim(k) > 1 for k in advanced):
            return ()
        out, dim = [], 0
        for k in key:
            if k is None:
                out.append(None)
                continue
            name = self.axes[dim] if dim < len(self.axes) else None
            dim += 1
            if isinstance(k, (int, np.integer)) or (_is_array_like(k) and jnp.ndim(k) == 0):
                continue
            out.append(name)
        out += [self.axes[d] if d < len(self.axes) else None for d in range(dim, self.ndim)]
        lead = []
        for n in out:
            if n is None:
                break
            lead.append(n)
        return tuple(lead)

    def isel(self, **selections):
        """Select along named axes; an integer removes the axis."""
        layout = self.layout
        for n in selections:
            layout.index(n)
        sel = normalize_selections(layout, selections)
        values, names = isel_leaf(self.values, self.axes, layout, sel)
        return self._with_values(values, names)

    def transpose(self, *axes):
        """Reorder axes: by name (named axes only, unnamed ones stay last) or by position."""
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if not axes:
            return self.T
        if all(isinstance(a, (int, np.integer)) for a in axes):
            values = jnp.transpose(self.values, axes)
            names = [self.axes[a] if a < len(self.axes) else None for a in axes]
            lead = []
            for n in names:
                if n is None:
                    break
                lead.append(n)
            return self._with_values(values, lead)
        if sorted(map(str, axes)) != sorted(map(str, self.axes)):
            raise AxisError(f"transpose needs a permutation of {self.axes}, got {axes}")
        perm = tuple(self.layout.index(a) for a in axes)
        perm += tuple(range(len(self.axes), self.ndim))
        return NamedArray(jnp.transpose(self.values, perm), tuple(self.axes[p] for p in perm[:len(axes)]))

    def rename_axes(self, mapping=None, **names):
        """Rename axes (``{old: new}`` or keywords); the values do not change."""
        mapping = {**(mapping or {}), **names}
        return NamedArray(self.values, self.layout.rename(mapping).names)

    def stack_axes(self, axes, axis):
        """Merge the named ``axes`` (in this order) into one axis ``axis``."""
        axes = tuple(self.layout.key(a) for a in check_names(axes))
        rest = [a for a in self.axes if a not in axes]
        if axis in rest:
            raise AxisError(f"stack_axes: axis {axis!r} already exists")
        pos = builtins.min(self.axes.index(a) for a in axes)
        new_order = rest[:pos] + list(axes) + rest[pos:]
        moved = self.transpose(*new_order)
        sizes = moved.shape
        n = int(np.prod([self.layout.size(a) for a in axes]))
        shape = sizes[:pos] + (n,) + sizes[pos + len(axes):]
        names = tuple(rest[:pos]) + (axis,) + tuple(rest[pos:])
        return NamedArray(moved.values.reshape(shape), names)

    # --------------------------------------------------------
    # Reductions
    # --------------------------------------------------------

    def _positions(self, axis):
        if axis is None:
            return tuple(range(self.ndim))
        items = axis if isinstance(axis, (tuple, list)) else (axis,)
        out = []
        for a in items:
            if isinstance(a, (int, np.integer)):
                out.append(int(a) % self.ndim if self.ndim else 0)
            else:
                out.append(self.layout.index(a))
        return tuple(out)

    def _reduce(self, fn, axis, out=None, keepdims=False, **kw):
        if out is not None:
            raise TypeError("NamedArray reductions do not take out=")
        pos = self._positions(axis)
        values = fn(self.values, axis=pos, keepdims=keepdims, **kw)
        if keepdims:
            return self._with_values(values, self.axes)
        # The named axes are leading, so those that remain are still leading.
        names = tuple(a for i, a in enumerate(self.axes) if i not in pos)
        return self._with_values(values, names)

    def sum(self, axis=None, **kw):
        return self._reduce(jnp.sum, axis, **kw)

    def mean(self, axis=None, **kw):
        return self._reduce(jnp.mean, axis, **kw)

    def max(self, axis=None, **kw):
        return self._reduce(jnp.max, axis, **kw)

    def min(self, axis=None, **kw):
        return self._reduce(jnp.min, axis, **kw)

    def prod(self, axis=None, **kw):
        return self._reduce(jnp.prod, axis, **kw)

    def std(self, axis=None, **kw):
        return self._reduce(jnp.std, axis, **kw)

    def var(self, axis=None, **kw):
        return self._reduce(jnp.var, axis, **kw)

    def any(self, axis=None, **kw):
        return self._reduce(jnp.any, axis, **kw)

    def all(self, axis=None, **kw):
        return self._reduce(jnp.all, axis, **kw)

    def argmax(self, axis=None):
        if axis is None:
            return jnp.argmax(self.values)
        return self._reduce(lambda v, axis, keepdims: jnp.argmax(v, axis=axis[0]), axis)

    def argmin(self, axis=None):
        if axis is None:
            return jnp.argmin(self.values)
        return self._reduce(lambda v, axis, keepdims: jnp.argmin(v, axis=axis[0]), axis)

    def logsumexp(self, axis=None):
        """log sum exp over the axes, computed stably."""
        return self._reduce(_logsumexp, axis)

    def logmeanexp(self, axis=None):
        """log mean exp over the axes."""
        pos = self._positions(axis)
        n = int(np.prod([self.shape[p] for p in pos]))
        return self.logsumexp(axis) - np.log(n)

    # --------------------------------------------------------
    # Elementwise operations
    # --------------------------------------------------------

    def apply(self, fn):
        """``fn`` applied elementwise; it must not change the shape."""
        values = fn(self.values)
        if jnp.shape(values) != self.shape:
            raise AxisError(
                f"apply: the function changed the shape from {self.shape} to "
                f"{jnp.shape(values)}; it must act elementwise"
            )
        return NamedArray(values, self.axes)

    def log(self):
        return NamedArray(jnp.log(self.values), self.axes)

    def exp(self):
        return NamedArray(jnp.exp(self.values), self.axes)

    def clip(self, lower=None, upper=None):
        return NamedArray(jnp.clip(self.values, lower, upper), self.axes)

    def __neg__(self):
        return NamedArray(-self.values, self.axes)

    def __pos__(self):
        return self

    def __abs__(self):
        return NamedArray(jnp.abs(self.values), self.axes)

    def __invert__(self):
        return NamedArray(~self.values, self.axes)

    def _binary(self, other, op, reverse=False):
        if isinstance(other, NamedArray):
            (a, b), names = align(self, other)
            return NamedArray(op(b, a) if reverse else op(a, b), names)
        if isinstance(other, Number) or _is_array_like(other):
            # Positional broadcasting, as JAX does; the names stay when the
            # result keeps this array's leading axes.
            out = op(other, self.values) if reverse else op(self.values, other)
            if jnp.ndim(out) == self.ndim and tuple(jnp.shape(out)[: len(self.axes)]) == self.batch_shape:
                return self._with_values(out, self.axes)
            return out
        return NotImplemented

    def __add__(self, o):
        return self._binary(o, jnp.add)

    def __radd__(self, o):
        return self._binary(o, jnp.add, True)

    def __sub__(self, o):
        return self._binary(o, jnp.subtract)

    def __rsub__(self, o):
        return self._binary(o, jnp.subtract, True)

    def __mul__(self, o):
        return self._binary(o, jnp.multiply)

    def __rmul__(self, o):
        return self._binary(o, jnp.multiply, True)

    def __truediv__(self, o):
        return self._binary(o, jnp.true_divide)

    def __rtruediv__(self, o):
        return self._binary(o, jnp.true_divide, True)

    def __floordiv__(self, o):
        return self._binary(o, jnp.floor_divide)

    def __mod__(self, o):
        return self._binary(o, jnp.mod)

    def __pow__(self, o):
        return self._binary(o, jnp.power)

    def __rpow__(self, o):
        return self._binary(o, jnp.power, True)

    def __and__(self, o):
        return self._binary(o, jnp.logical_and)

    def __or__(self, o):
        return self._binary(o, jnp.logical_or)

    def __matmul__(self, o):
        return self.values @ (o.values if isinstance(o, NamedArray) else o)

    def __rmatmul__(self, o):
        return o @ self.values

    def __lt__(self, o):
        return self._binary(o, jnp.less)

    def __le__(self, o):
        return self._binary(o, jnp.less_equal)

    def __gt__(self, o):
        return self._binary(o, jnp.greater)

    def __ge__(self, o):
        return self._binary(o, jnp.greater_equal)

    def __eq__(self, o):
        return self._binary(o, jnp.equal)

    def __ne__(self, o):
        return self._binary(o, jnp.not_equal)

    __hash__ = object.__hash__

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    def __repr__(self):
        try:
            body = repr(self.values)
        except Exception:  # noqa: BLE001 - tracers
            body = f"Array(shape={self.shape}, dtype={self.dtype})"
        if not self.axes:
            return body
        axes = ", ".join(f"{a}: {n}" for a, n in zip(self.axes, self.batch_shape))
        return f"{body}\naxes: ({axes})"


def align(*arrays):
    """
    ``(values, names)``: the arrays' values broadcast against each other by
    axis name, and the names of the result's leading axes.

    Named axes follow the order of first occurrence; unnamed trailing axes
    broadcast as in NumPy.
    """
    union = AxisLayout.union(*(a.layout for a in arrays))
    core = builtins.max(a.ndim - len(a.axes) for a in arrays)
    out = []
    for a in arrays:
        present = [n for n in union.names if n in a.axes]
        moved = a.transpose(*present).values if present != list(a.axes) else a.values
        shape = tuple(
            a.layout.size(n) if n in a.axes else 1 for n in union.names
        ) + (1,) * (core - len(a.core_shape)) + a.core_shape
        out.append(moved.reshape(shape))
    return out, union.names
