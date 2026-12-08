"""
Typed parameters.

A parameter dataclass describes ONE physical object. Each numeric field has
an intrinsic shape declared by ``parameter(index=...)`` (scalar by default);
any further leading dimensions are external batch axes. Each field stores its
own compact layout: a field that does not depend on an axis does not store
copies along it.
"""
from __future__ import annotations

import dataclasses
import inspect
import typing
from collections.abc import Mapping
from dataclasses import MISSING, Field, dataclass, field, fields
from functools import wraps
from math import prod
from typing import Any, Callable, dataclass_transform, overload

import jax
import jax.numpy as jnp
import numpy as np

from .axes import (
    AxisError,
    AxisLayout,
    NamedArray,
    _is_arraylike,
    _normalize_index,
    _selection_drops,
    auto_name,
    check_axes,
    display_name,
    index_symbols,
    is_auto,
)
from .display import (
    RichDisplay,
    inline_math,
    inline_row,
    latex_name,
    parameter_row,
    section,
)

_SPEC_KEY = "astroinfer.parameter"


# ============================================================
# Specifications
# ============================================================

@dataclass(frozen=True)
class ParameterSpec:
    """Display name, LaTeX symbol, intrinsic index and support of one field."""

    name: str | None = None
    latex: str | None = None
    index: tuple[str, ...] = ()
    index_latex: tuple[str, ...] = ()
    support: Any = None

    def __post_init__(self):
        # A single string is one index name, not a sequence of letters.
        index = (self.index,) if isinstance(self.index, str) else tuple(self.index)
        index_latex = ((self.index_latex,) if isinstance(self.index_latex, str)
                       else tuple(self.index_latex))
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "index_latex", index_latex)
        if self.index_latex and len(self.index_latex) != len(self.index):
            raise ValueError("index_latex must be empty or as long as index")

    @property
    def rank(self) -> int:
        return len(self.index)


def parameter(*, name=None, latex=None, index=(), index_latex=(), support=None,
              default: Any = MISSING, default_factory: Any = MISSING) -> Any:
    """A field of a parameter dataclass with its display metadata, intrinsic
    index (one name per intrinsic dimension) and support."""
    spec = ParameterSpec(name, latex, index, index_latex, support)
    return field(default=default, default_factory=default_factory, metadata={_SPEC_KEY: spec})


def _is_numeric(v) -> bool:
    return isinstance(v, NamedArray) or _is_arraylike(v) or hasattr(v, "__jax_array__")


def _layout(values, axes) -> AxisLayout:
    return AxisLayout(axes, tuple(values.shape[: len(axes)]))


# ============================================================
# Parameters
# ============================================================

class Parameters(RichDisplay):
    """
    A typed value, or a batch of them, as a JAX pytree.

    Every numeric field stores its own named external axes followed by its
    intrinsic dimensions. Direct attribute access returns the stored
    (compact) array; ``field(path)`` returns it as a NamedArray.
    """

    _category = "Parameters"
    _leaf_axes: dict = {}
    _outer_rank: int = 0

    # --- pytree

    def tree_flatten(self):
        nested = self.nested_types()
        children = []
        for f in fields(self):
            v = self.__dict__.get(f.name)
            axes = self._leaf_axes.get(f.name, ())
            if f.name not in nested and axes:
                # No validation: JAX flattens structures holding placeholders.
                children.append(NamedArray.tree_unflatten(axes, (v,)))
            else:
                children.append(v)
        return tuple(children), self._outer_rank

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        nested = cls.nested_types()
        leaf_axes = {}
        for f, child in zip(fields(cls), children):
            if f.name not in nested and isinstance(child, NamedArray):
                leaf_axes[f.name] = child.axes
                child = child.values
            obj.__dict__[f.name] = child
        obj.__dict__["_leaf_axes"] = leaf_axes
        obj.__dict__["_outer_rank"] = aux
        return obj

    # --- schema

    @classmethod
    def field_specs(cls) -> dict[str, ParameterSpec]:
        return {f.name: f.metadata.get(_SPEC_KEY) or ParameterSpec() for f in fields(cls)}

    @classmethod
    def nested_types(cls) -> dict[str, type[Parameters]]:
        nested = cls.__dict__.get("_nested_fields")
        if nested is None:
            nested, _ = _resolve_nested(cls)
            cls._nested_fields = nested
        return nested

    @classmethod
    def flat_field_specs(cls) -> dict[str, ParameterSpec]:
        """Ordered dotted paths to every numeric leaf, with the effective
        intrinsic index (enclosing nested indices first)."""
        out = {}
        nested = cls.nested_types()
        for name, spec in cls.field_specs().items():
            if name in nested:
                for path, sub in nested[name].flat_field_specs().items():
                    out[f"{name}.{path}"] = ParameterSpec(
                        sub.name, sub.latex, spec.index + sub.index,
                        (spec.index_latex or tuple(latex_name(k) for k in spec.index))
                        + (sub.index_latex or tuple(latex_name(k) for k in sub.index))
                        if (spec.index_latex or sub.index_latex) else (),
                        sub.support,
                    )
            else:
                out[name] = spec
        return out

    @classmethod
    def leaf_supports(cls) -> dict:
        return {p: s.support for p, s in cls.flat_field_specs().items()}

    # --- construction

    def _setup(self, batch_axes):
        cls = type(self)
        specs = cls.field_specs()
        nested = cls.nested_types()
        explicit = None if batch_axes is None else check_axes(batch_axes, "batch axes")
        leaf_axes = {}
        entries = []   # (kind, name, value, intrinsic rank)
        for f in fields(cls):
            v = self.__dict__.get(f.name)
            spec = specs[f.name]
            if f.name in nested:
                if isinstance(v, Mapping):
                    v = nested[f.name].from_dict(v)
                if isinstance(v, (list, tuple)) and spec.rank == 1:
                    # A list of values fills the field's intrinsic index.
                    from .axes import stack

                    if not v:
                        raise ValueError(f"{cls.__name__}.{f.name}: an empty list has no entries")
                    v = stack(v, spec.index[0])
                if v is None:
                    continue
                if not isinstance(v, Parameters):
                    raise TypeError(
                        f"{cls.__name__}.{f.name} must be a {nested[f.name].__name__}, "
                        f"got {type(v).__name__}"
                    )
                if spec.rank and v._outer_rank != spec.rank:
                    v = v._consume(spec.rank, spec.index, f"{cls.__name__}.{f.name}")
                object.__setattr__(self, f.name, v)
                entries.append(("child", f.name, v, None))
            elif _is_numeric(v):
                k = spec.rank
                if isinstance(v, NamedArray):
                    if v.ndim - len(v.axes) != k:
                        raise AxisError(
                            f"{cls.__name__}.{f.name} has intrinsic rank {k} "
                            f"({spec.index or 'scalar'}); the NamedArray has core shape "
                            f"{v.core_shape}"
                        )
                    entries.append(("named", f.name, v, k))
                else:
                    arr = v if isinstance(v, jax.Array) else jnp.asarray(v)
                    if arr.ndim < k:
                        raise AxisError(
                            f"{cls.__name__}.{f.name} needs at least {k} dimensions "
                            f"(index {spec.index}), got shape {arr.shape}"
                        )
                    entries.append(("raw", f.name, v if arr.ndim == 0 else arr, k))

        # Classify the external axes: explicit names, automatic names, or none.
        def axes_of(kind, v, k):
            if kind == "named":
                return v.axes
            if kind == "child":
                return v.batch_layout.names
            return None

        has_explicit = any(
            any(not is_auto(a) for a in (axes_of(kind, v, k) or ()))
            for kind, _, v, k in entries
        )
        unnamed = [
            name for kind, name, v, k in entries
            if (kind == "raw" and jnp.ndim(v) > k)
            or (kind in ("named", "child") and any(is_auto(a) for a in axes_of(kind, v, k)))
        ]
        if explicit is None and has_explicit and unnamed:
            raise AxisError(
                f"{cls.__name__}: the fields {unnamed} have unnamed batch dimensions while "
                "other fields have named axes, so how they align is ambiguous. Name them "
                "with with_axes(...) or pass batch_axes=(...)"
            )

        def auto_to_explicit(names):
            out = []
            for a in names:
                if is_auto(a) and explicit is not None:
                    j = int(a[len("__batch"):])
                    if j >= len(explicit):
                        raise AxisError(
                            f"{cls.__name__}: an unnamed batch dimension does not match "
                            f"batch_axes={explicit}"
                        )
                    out.append(explicit[len(explicit) - 1 - j])
                else:
                    out.append(a)
            return tuple(out)

        for kind, name, v, k in entries:
            if kind == "child":
                if explicit is not None:
                    mapping = {a: b for a, b in zip(v.batch_layout.names,
                                                     auto_to_explicit(v.batch_layout.names)) if a != b}
                    if mapping:
                        v = v.rename_axes(mapping)
                        object.__setattr__(self, name, v)
                continue
            if kind == "named":
                object.__setattr__(self, name, v.values)
                axes = auto_to_explicit(v.axes)
                if axes:
                    leaf_axes[name] = axes
                continue
            r = jnp.ndim(v) - k
            object.__setattr__(self, name, v)
            if r == 0:
                continue
            if explicit is not None:
                if r != len(explicit):
                    raise AxisError(
                        f"{cls.__name__}.{name} has {r} batch dimensions (shape "
                        f"{jnp.shape(v)}) but batch_axes={explicit}; give every batch "
                        "dimension (size 1 where the field does not vary) or name a "
                        "subset with with_axes"
                    )
                leaf_axes[name] = explicit
            else:
                leaf_axes[name] = tuple(auto_name(r - 1 - i) for i in range(r))
        object.__setattr__(self, "_leaf_axes", leaf_axes)
        object.__setattr__(self, "_outer_rank", 0)
        self.batch_layout  # validates sizes

    def _consume(self, m, index, where):
        """This value as ``m`` intrinsic dimensions of a parent field: its
        last ``m`` external axes become intrinsic."""
        lay = self.batch_layout
        if lay.ndim < m:
            hint = " (pass a list, [value], for one entry)" if m == 1 else ""
            raise AxisError(
                f"{where} has intrinsic index {index}; the nested value has batch layout "
                f"{lay}, without the {m} dimension(s) to use{hint}"
            )
        if lay.ndim == m:
            # Every batch axis becomes intrinsic: nothing to choose.
            taken = lay.names
        elif all(label in lay for label in index):
            taken = tuple(index)
        else:
            taken = lay.names[lay.ndim - m:]
            for a, label in zip(taken, index):
                if not is_auto(a) and a != label:
                    raise AxisError(
                        f"{where} has intrinsic index {index} and the nested value has batch "
                        f"axes {lay}. Which of them hold the {index} is ambiguous: name that "
                        f"axis {label!r} (rename_axes) or leave it unnamed and last"
                    )
        keep = tuple(a for a in lay.names if a not in taken)
        # Remaining unnamed axes are renumbered by their position from the right.
        shift = {a: auto_name(len(keep) - 1 - i) for i, a in enumerate(keep) if is_auto(a)}
        sizes = lay.sizes

        def leaf(values, axes, rank):
            # Broadcast to every consumed axis, then move them in front of the core.
            present = [a for a in axes if a not in taken]
            order = present + [a for a in taken if a in axes]
            v = jnp.transpose(values, [axes.index(a) for a in order]
                              + list(range(len(axes), values.ndim)))
            core = v.shape[len(order):]
            shape = [v.shape[order.index(a)] for a in present]
            full = []
            it = iter(v.shape[len(present):len(order)])
            for a in taken:
                full.append(next(it) if a in axes else 1)
            v = v.reshape(tuple(shape) + tuple(full) + core)
            v = jnp.broadcast_to(v, tuple(shape) + tuple(sizes[a] for a in taken) + core)
            return v, tuple(shift.get(a, a) for a in present)

        return self._map_leaves(leaf, outer_delta=m)

    def _map_leaves(self, fn, outer_delta=0):
        """A copy whose numeric leaves are ``fn(values, axes, rank)``."""
        cls = type(self)
        nested = cls.nested_types()
        obj = object.__new__(cls)
        obj.__dict__.update(self.__dict__)
        leaf_axes = {}
        specs = cls.field_specs()
        for f in fields(cls):
            v = self.__dict__.get(f.name)
            if f.name in nested:
                if isinstance(v, Parameters):
                    obj.__dict__[f.name] = v._map_leaves(fn, outer_delta)
            elif _is_numeric(v):
                axes = self._leaf_axes.get(f.name, ())
                values = v if isinstance(v, jax.Array) else jnp.asarray(v)
                new, new_axes = fn(values, axes, specs[f.name].rank + self._outer_rank)
                obj.__dict__[f.name] = new
                if new_axes:
                    leaf_axes[f.name] = tuple(new_axes)
        obj.__dict__["_leaf_axes"] = leaf_axes
        obj.__dict__["_outer_rank"] = self._outer_rank + outer_delta
        return obj

    # --- layouts

    def _leaves(self):
        """``[(path, values, axes)]`` for every numeric leaf."""
        out = []
        nested = self.nested_types()
        for f in fields(self):
            v = self.__dict__.get(f.name)
            if f.name in nested:
                if isinstance(v, Parameters):
                    out += [(f"{f.name}.{p}", x, a) for p, x, a in v._leaves()]
            elif _is_numeric(v):
                out.append((f.name, v, self._leaf_axes.get(f.name, ())))
        return out

    @property
    def batch_layout(self) -> AxisLayout:
        return AxisLayout.union(*(_layout(jnp.asarray(v) if not hasattr(v, "shape") else v, a)
                                  for _, v, a in self._leaves()),
                                what=type(self).__name__)

    def _ai_batch_layout(self) -> AxisLayout:
        return self.batch_layout

    @property
    def batch_axes(self) -> tuple[str, ...]:
        return self.batch_layout.names

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.batch_layout.shape

    @property
    def batch_sizes(self) -> dict[str, int]:
        return self.batch_layout.sizes

    @property
    def name(self) -> str:
        return type(self)._display_name

    @property
    def latex(self) -> str:
        return type(self)._latex

    # --- named operations

    def field(self, path: str) -> NamedArray:
        """The stored leaf at ``path`` (``"a.b"``) with its named axes."""
        head, _, rest = path.partition(".")
        if head not in {f.name for f in fields(self)}:
            raise AttributeError(f"{type(self).__name__} has no field {head!r}")
        v = getattr(self, head)
        if rest:
            if not isinstance(v, Parameters):
                raise AttributeError(f"{type(self).__name__}.{head} is not a nested value")
            return v.field(rest)
        if isinstance(v, Parameters):
            raise AttributeError(f"{path!r} is a nested value; give the path to a leaf")
        return NamedArray(v, self._leaf_axes.get(head, ()))

    def isel(self, **selection):
        """Index named batch axes: an integer removes the axis, a slice or a
        1-D integer array keeps it."""
        lay = self.batch_layout
        for a in selection:
            if a not in lay:
                raise AxisError(f"No batch axis {display_name(a)!r} in {lay}")
        norm = {a: _normalize_index(i, lay.size(a), a) for a, i in selection.items()}

        def leaf(values, axes, rank):
            axes = list(axes)
            for a, i in norm.items():
                if a not in axes:
                    continue
                pos = axes.index(a)
                if values.shape[pos] == 1 and lay.size(a) != 1:
                    j = 0 if _selection_drops(i) else slice(None)
                else:
                    j = i
                values = values[(slice(None),) * pos + (j,)]
                if _selection_drops(i):
                    axes.pop(pos)
            return values, tuple(axes)

        return self._map_leaves(leaf)

    def __getitem__(self, key):
        """Positional indexing over the batch axes, in layout order; a string
        is a (dotted) field path and returns the stored field."""
        if isinstance(key, str):
            obj = self
            for part in key.split("."):
                if part not in {f.name for f in fields(obj)}:
                    raise KeyError(f"{type(obj).__name__} has no field {part!r}")
                obj = getattr(obj, part)
            return obj
        if isinstance(key, Mapping):
            return self.isel(**key)
        if not isinstance(key, tuple):
            key = (key,)
        names = self.batch_axes
        if len(key) > len(names):
            raise IndexError(f"{len(key)} indices for the batch axes {self.batch_layout}")
        return self.isel(**{a: k for a, k in zip(names, key) if not (isinstance(k, slice) and k == slice(None))})

    def transpose_axes(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        axes = check_axes(axes)
        lay = self.batch_layout
        if set(axes) != set(lay.names):
            raise AxisError(f"transpose_axes needs every batch axis {lay.names}, got {axes}")

        def leaf(values, own, rank):
            order = [a for a in axes if a in own]
            perm = [own.index(a) for a in order] + list(range(len(own), values.ndim))
            return jnp.transpose(values, perm), tuple(order)

        return self._map_leaves(leaf)

    def rename_axes(self, mapping=None, **names):
        mapping = {**(mapping or {}), **names}
        self.batch_layout.rename(mapping)
        return self._map_leaves(lambda v, a, r: (v, tuple(mapping.get(x, x) for x in a)))

    def stack_axes(self, axes, axis: str):
        """Merge the batch ``axes`` into one axis ``axis``; leaves that depend
        on some of them are broadcast over all of them first."""
        axes = check_axes(axes)
        lay = self.batch_layout
        sub = lay.select(axes)
        if axis in lay.drop(*axes):
            raise AxisError(f"Axis {axis!r} already exists in {lay}")

        def leaf(values, own, rank):
            if not set(own) & set(axes):
                return values, own
            x = NamedArray(values, own)
            from ._batch import broadcast_named
            x = broadcast_named(x, AxisLayout.union(sub, x.layout))
            return (lambda y: (y.values, y.axes))(x.stack_axes(axes, axis))

        return self._map_leaves(leaf)

    def broadcast(self):
        """Every leaf expanded to the full batch layout (may use much memory)."""
        lay = self.batch_layout
        from ._batch import broadcast_named

        def leaf(values, own, rank):
            x = broadcast_named(NamedArray(values, own), lay)
            return x.values, x.axes

        return self._map_leaves(leaf)

    def replace(self, **changes):
        """A copy with some fields replaced; other leaves keep their layouts."""
        names = {f.name for f in fields(self)}
        unknown = set(changes) - names
        if unknown:
            raise TypeError(f"{type(self).__name__} has no fields {sorted(unknown)}")
        kw = {}
        nested = self.nested_types()
        for f in fields(self):
            if f.name in changes:
                kw[f.name] = changes[f.name]
                continue
            v = self.__dict__.get(f.name)
            axes = self._leaf_axes.get(f.name, ())
            kw[f.name] = NamedArray(v, axes) if (axes and f.name not in nested) else v
        return _construct(type(self), kw, None)

    # --- conversion

    def to_dict(self) -> dict[str, Any]:
        """Nested ``{field: stored value}`` (compact arrays, no axis names)."""
        out = {}
        for f in fields(self):
            v = self.__dict__.get(f.name)
            out[f.name] = v.to_dict() if isinstance(v, Parameters) else v
        return out

    def to_flat_dict(self) -> dict[str, Any]:
        """``{dotted path: stored value}`` for every numeric leaf."""
        return {p: v for p, v, _ in self._leaves()}

    @classmethod
    def from_dict(cls, values, *, batch_axes=None):
        """Build from a nested or dotted mapping (or a table with columns)."""
        if not isinstance(values, Mapping):
            if hasattr(values, "keys") and hasattr(values, "__getitem__"):
                # A table (a DataFrame, say) may hold other columns; keep the fields'.
                wanted = set(cls.flat_field_specs()) | {f.name for f in fields(cls)}
                values = {k: np.asarray(values[k]) for k in values.keys()
                          if str(k) in wanted or str(k).split(".")[0] in wanted}
            else:
                raise TypeError(f"from_dict needs a mapping, got {type(values).__name__}")
        tree: dict = {}
        for key, v in values.items():
            parts = str(key).split(".")
            node = tree
            for p in parts[:-1]:
                node = node.setdefault(p, {})
                if not isinstance(node, dict):
                    raise ValueError(f"Conflicting entries for {key!r}")
            leaf = parts[-1]
            if leaf in node:
                if isinstance(node[leaf], dict) and isinstance(v, Mapping):
                    for k2 in v:
                        if k2 in node[leaf]:
                            raise ValueError(f"Conflicting entries for {key}.{k2}")
                    node[leaf].update(v)
                    continue
                raise ValueError(f"Conflicting entries for {key!r}")
            node[leaf] = dict(v) if isinstance(v, Mapping) else v
        return _from_tree(cls, tree, batch_axes)

    @classmethod
    def distribution(cls, *, batch_axes=None, **fields_):
        """A distribution over this type with an independent law per field."""
        from .distributions import _StructuredDistribution

        return _StructuredDistribution.build(cls, fields_, batch_axes)

    # --- display

    def __repr__(self):
        nested = self.nested_types()
        parts = []
        for f in fields(self):
            v = self.__dict__.get(f.name)
            if f.name in nested:
                parts.append(f"{f.name}={v!r}")
            elif _is_numeric(v):
                parts.append(f"{f.name}={tuple(jnp.shape(v))}")
            else:
                parts.append(f"{f.name}={v!r}")
        lay = self.batch_layout
        head = f"batch_axes={lay}, " if lay.ndim else ""
        return f"{type(self).__name__}({head}{', '.join(parts)})"

    def _symbols(self):
        return index_symbols(self.batch_axes)

    def _leaf_tex(self, spec, axes):
        sym = self._symbols()
        idx = [sym[a] for a in axes] + list(
            spec.index_latex or tuple(latex_name(k) for k in spec.index))
        var = "{" + (spec.latex or "x") + "}"
        return var + ("_{" + ",".join(idx) + "}" if idx else "")

    def _display_math(self):
        sym = self._symbols()
        root = "{" + type(self)._latex + "}"
        if not sym:
            return root
        return root + "_{" + ",".join(sym[a] for a in self.batch_axes) + "}"

    def _display_fields(self):
        rows = []
        nested = self.nested_types()
        specs = self.field_specs()
        for f in fields(self):
            spec = specs[f.name]
            v = self.__dict__.get(f.name)
            label = spec.name or f.name.replace("_", " ").title()
            if f.name in nested:
                if isinstance(v, Parameters):
                    rows.append(section(label, v._display_fields(), opened=True))
                continue
            if not _is_numeric(v):
                continue
            spec = ParameterSpec(spec.name, spec.latex or f.name, spec.index, spec.index_latex)
            rows.append(parameter_row(label, self._leaf_tex(spec, self._leaf_axes.get(f.name, ())), v))
        return "".join(rows)

    def _display_body(self):
        rows = [self._display_fields()]
        lay = self.batch_layout
        if lay.ndim:
            sym = self._symbols()
            tex = r",\quad ".join(
                rf"{sym[a]} \in 1\ldots {n}" + (r"\ (" + latex_name(a) + ")" if not is_auto(a) else "")
                for a, n in zip(lay.names, lay.shape))
            rows.append(inline_row("<strong>Batch:</strong>", inline_math(tex)))
        dims = {}
        for path, spec in type(self).flat_field_specs().items():
            for name, sym in zip(spec.index, spec.index_latex or tuple(latex_name(k) for k in spec.index)):
                dims.setdefault(name, sym)
        if dims:
            rows.append(inline_row(
                "<strong>Intrinsic:</strong>",
                inline_math(",".join(f"{latex_name(k)}" for k in dims)),
                separated=True))
        return "".join(rows)

    def _repr_markdown_(self):
        return f"**{type(self)._display_name}** ${self._display_math()}$"


def _resolve_nested(cls):
    try:
        hints = typing.get_type_hints(cls)
    except Exception:  # noqa: BLE001 - forward references not yet defined
        hints = {}
    nested, complete = {}, True
    for f in fields(cls):
        t = hints.get(f.name, f.type)
        complete &= not isinstance(t, str)
        if isinstance(t, type) and issubclass(t, Parameters):
            spec = f.metadata.get(_SPEC_KEY)
            if spec is not None and spec.support is not None:
                raise TypeError(f"{cls.__name__}.{f.name} is nested; set support on its fields")
            nested[f.name] = t
    return nested, complete


def _construct(cls, kw, batch_axes):
    return cls(**kw, batch_axes=batch_axes)


def _from_tree(cls, tree, batch_axes):
    kw = {}
    nested = cls.nested_types()
    names = {f.name for f in fields(cls)}
    for key in tree:
        if key not in names:
            raise ValueError(f"{cls.__name__} has no field {key!r}")
    for f in fields(cls):
        if f.name not in tree:
            continue
        v = tree[f.name]
        if f.name in nested and isinstance(v, dict):
            v = _from_tree(nested[f.name], v, batch_axes)
        kw[f.name] = v
    return cls(**kw, batch_axes=batch_axes)


def coerce(obj, cls):
    """``obj`` as a ``cls``: instances pass through, mappings use from_dict."""
    if cls is None or isinstance(obj, cls):
        return obj
    if isinstance(obj, Mapping) or (hasattr(obj, "keys") and hasattr(obj, "__getitem__")):
        return cls.from_dict(obj)
    raise TypeError(f"Expected {cls.__name__} or a mapping, got {type(obj).__name__}")


# ============================================================
# The decorator
# ============================================================

_RESERVED = {
    "batch_axes", "batch_layout", "batch_shape", "batch_sizes", "field", "isel",
    "rename_axes", "stack_axes", "transpose_axes", "broadcast", "replace", "to_dict",
    "to_flat_dict", "from_dict", "distribution", "name", "latex",
}


def _named_init(init):
    @wraps(init)
    def __init__(self, *args, batch_axes=None, **kwargs):
        init(self, *args, **kwargs)
        self._setup(batch_axes)
    return __init__


def _decorate(cls, *, name, latex, frozen):
    annotations = dict(inspect.get_annotations(cls))
    for field_name, annotation in annotations.items():
        if isinstance(annotation, Field):
            if field_name not in cls.__dict__:
                setattr(cls, field_name, annotation)
            annotations[field_name] = Any
    for field_name, value in tuple(vars(cls).items()):
        if isinstance(value, Field) and field_name not in annotations:
            annotations[field_name] = Any
    cls.__annotations__ = annotations
    cls = dataclass(cls, frozen=frozen, repr=False, eq=False)
    if not issubclass(cls, Parameters):
        cls = type(cls.__name__, (Parameters, cls), {
            "__module__": cls.__module__, "__qualname__": cls.__qualname__,
            "__doc__": cls.__doc__,
        })
    reserved = sorted(_RESERVED & {f.name for f in fields(cls)})
    if reserved:
        raise TypeError(f"{cls.__name__}: field name(s) {reserved} are reserved; rename them")
    cls.__init__ = _named_init(cls.__init__)
    cls._display_name = name or cls.__name__
    cls._latex = latex or cls.__name__
    nested, complete = _resolve_nested(cls)
    if complete:
        cls._nested_fields = nested
    return jax.tree_util.register_pytree_node_class(cls)


@overload
def parameter_dataclass[T](cls: type[T], /) -> type[T]: ...


@overload
def parameter_dataclass[T](*, name: str | None = None, latex: str | None = None,
                           frozen: bool = True) -> Callable[[type[T]], type[T]]: ...


@dataclass_transform(field_specifiers=(parameter,), frozen_default=True)
def parameter_dataclass(cls=None, /, *, name=None, latex=None, frozen=True):
    """Make a class a typed parameter dataclass and a JAX pytree."""
    def deco(candidate):
        return _decorate(candidate, name=name, latex=latex, frozen=frozen)
    return deco if cls is None else deco(cls)


# ============================================================
# VectorLayout
# ============================================================

@dataclass(frozen=True)
class VectorLayout:
    """How ONE unbatched typed value maps to one real vector."""

    output_type: type
    paths: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]

    @property
    def size(self) -> int:
        return int(sum(prod(s) for s in self.shapes))

    @classmethod
    def from_template(cls, value) -> VectorLayout:
        if isinstance(value, Parameters):
            if value.batch_layout.ndim:
                raise AxisError("VectorLayout needs ONE value; map layout.pack over a batch")
            leaves = value.to_flat_dict()
            return cls(type(value), tuple(leaves), tuple(tuple(jnp.shape(v)) for v in leaves.values()))
        arr = jnp.asarray(value)
        return cls(type(arr), ("",), (tuple(arr.shape),))

    def pack(self, value) -> jax.Array:
        if isinstance(value, Parameters):
            if type(value) is not self.output_type:
                raise TypeError(f"Expected {self.output_type.__name__}, got {type(value).__name__}")
            leaves = value.to_flat_dict()
            if tuple(leaves) != self.paths:
                raise ValueError(f"Fields {tuple(leaves)} differ from the layout {self.paths}")
            parts = []
            for (p, v), s in zip(leaves.items(), self.shapes):
                v = jnp.asarray(v)
                if v.shape != s:
                    raise ValueError(f"{p} has shape {v.shape}, expected {s}")
                if not jnp.issubdtype(v.dtype, jnp.inexact) and not jnp.issubdtype(v.dtype, jnp.integer):
                    raise TypeError(f"{p} is not numeric")
                parts.append(jnp.ravel(v))
            return jnp.concatenate(parts) if parts else jnp.zeros((0,))
        v = jnp.asarray(value)
        if v.shape != self.shapes[0]:
            raise ValueError(f"Expected shape {self.shapes[0]}, got {v.shape}")
        return jnp.ravel(v)

    def unpack(self, vector):
        vector = jnp.asarray(vector)
        if vector.shape != (self.size,):
            raise ValueError(f"Expected a vector of size {self.size}, got shape {vector.shape}")
        out, i = {}, 0
        for p, s in zip(self.paths, self.shapes):
            n = int(prod(s))
            out[p] = vector[i:i + n].reshape(s)
            i += n
        if self.paths == ("",):
            return out[""]
        return self.output_type.from_dict(out)
