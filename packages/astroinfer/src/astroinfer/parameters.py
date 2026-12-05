"""Typed, batched, JAX-aware parameter containers.

A ``@parameter_dataclass`` is a frozen dataclass that is also a JAX pytree.
Each field may declare *core* named axes (``index=("times", "ifo")``); any
leading axes beyond those are *batch* axes, shared and broadcast across
fields. The same machinery describes physical parameters (theta) and
observed data (d).

A field annotated with another parameter dataclass is a *nested* child:
the child object is a pytree node of its own, and the flat helpers
(``flat_field_specs``, ``to_flat_dict``) name its leaves by dotted path,
e.g. ``"masses.m1"``.
"""
import copy as copy_module
import inspect
import typing
from collections.abc import Callable, Mapping
from numbers import Number
from dataclasses import MISSING, Field, dataclass, field, fields, replace
from functools import wraps
from math import prod
from typing import Any, dataclass_transform, overload

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from .axes import (
    AxisError,
    AxisLayout,
    NamedArray,
    check_names,
    common_layout,
    isel_leaf,
    normalize_selections,
    selected_layout,
)
from .display import RichDisplay, inline_math, inline_row, latex_name, parameter_row, section

_SPEC_KEY = "dataobject.parameter"


# ============================================================
# 1. Parameter metadata
# ============================================================

@dataclass(frozen=True)
class ParameterSpec:
    name: str | None = None
    latex: str | None = None
    index: tuple[str, ...] = ()
    index_latex: tuple[str, ...] = ()
    # numpyro constraint for the field's domain (None means the real line).
    support: Any = None

    @property
    def latex_display(self) -> str:
        return f"${self.latex}$"


def parameter(
    *,
    name: str | None = None,
    latex: str | None = None,
    index: tuple[str, ...] = (),
    index_latex: tuple[str, ...] = (),
    support: Any = None,
    default: Any = MISSING,
    default_factory: Any = MISSING,
) -> Any:
    index = tuple(index)
    index_latex = tuple(index_latex)

    if index_latex and len(index) != len(index_latex):
        raise ValueError("index and index_latex must have equal lengths")

    spec = ParameterSpec(name, latex, index, index_latex, support)

    return field(
        default=default,
        default_factory=default_factory,
        metadata={_SPEC_KEY: spec},
    )


# ============================================================
# 2. Generic JAX-aware parameter base class
# ============================================================

class _type_property:
    """Read-only attribute computed from the class, on the class or an instance."""

    def __init__(self, fn):
        self.fn = fn
        self.__doc__ = fn.__doc__

    def __get__(self, obj, cls):
        return self.fn(cls)


class Parameters(RichDisplay):
    """
    JAX pytree with named core dimensions and named batch axes.

    The trailing axes of each field are its *core* axes, declared by
    ``parameter(index=...)``; they describe ONE value. Any leading axes are
    *batch* axes, shared by all fields and broadcast across them as in
    NumPy. Batch axes may be named, either at construction
    (``Thing(x=..., batch_axes=("event",))``) or afterwards with
    ``ai.with_axes``; names are what ``ai.map`` and the distributions align.
    """

    # Names of the batch axes; None when they have no names. Instances set
    # their own value; the class default covers objects made before names.
    _axes = None

    def tree_flatten(self):
        return tuple(
            getattr(self, f.name) for f in fields(self)
        ), self._axes

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        # Bypass __init__: JAX unflattens with tracers and placeholders.
        obj = object.__new__(cls)
        for f, child in zip(fields(cls), children):
            object.__setattr__(obj, f.name, child)
        object.__setattr__(obj, "_axes", aux_data)
        return obj

    @classmethod
    def field_specs(cls) -> dict[str, ParameterSpec]:
        nested = cls.nested_types()
        out = {}
        for f in fields(cls):
            if f.name in nested:
                spec = f.metadata.get(_SPEC_KEY, ParameterSpec())
                out[f.name] = replace(spec, latex=spec.latex or nested[f.name]._latex)
            else:
                out[f.name] = f.metadata.get(_SPEC_KEY, ParameterSpec(latex=f.name))
        return out

    @classmethod
    def nested_types(cls) -> dict[str, type["Parameters"]]:
        """``{field: parameter type}`` for the nested fields, in field order."""
        if "_nested_fields" in cls.__dict__:
            return cls._nested_fields
        nested, complete = _resolve_nested(cls)
        # Cache only a complete answer; an unresolved string annotation may
        # name a class defined later, so try again on the next call.
        if complete:
            cls._nested_fields = nested
        return nested

    @classmethod
    def flat_field_specs(cls) -> dict[str, ParameterSpec]:
        """``{path: spec}`` for every array field, nested ones by dotted path.

        For a type without nested fields this is ``field_specs()``.
        """
        nested = cls.nested_types()
        out = {}
        for name, spec in cls.field_specs().items():
            if name in nested:
                for path, sub in nested[name].flat_field_specs().items():
                    out[f"{name}.{path}"] = sub
            else:
                out[name] = spec
        return out

    def _flat_items(self):
        """``(path, spec, value)`` for every array field, depth first."""
        nested = self.nested_types()
        for name, spec in self.field_specs().items():
            value = getattr(self, name)
            if name in nested:
                for path, sub, v in value._flat_items():
                    yield f"{name}.{path}", sub, v
            else:
                yield name, spec, value

    def to_flat_dict(self) -> dict[str, Any]:
        """``{path: array}`` with nested fields under dotted keys."""
        return {path: value for path, _, value in self._flat_items()}

    def _dimensions(self):
        shapes = []
        axes: dict[str, int] = {}

        # Named axes share one namespace across nested fields.
        for path, spec, value in self._flat_items():
            shape = jnp.shape(value)
            n = len(spec.index)

            if len(shape) < n:
                raise ValueError(
                    f"{path}: expected {n} core axes, got {shape}"
                )

            shapes.append(shape[:-n] if n else shape)

            # Require shared named axes to have consistent sizes.
            core = shape[-n:] if n else ()

            for name, length in zip(spec.index, core):
                if name in axes and axes[name] != length:
                    raise ValueError(
                        f"Named axis {name!r} conflicts: "
                        f"{axes[name]} vs {length}"
                    )

                axes[name] = length

        return np.broadcast_shapes(*shapes), axes

    # ========================================================
    # Batch-shape manipulation
    # ========================================================

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self._dimensions()[0]

    # ========================================================
    # Named batch axes
    # ========================================================

    @property
    def batch_layout(self):
        """``AxisLayout`` of the batch axes; None if batched without names."""
        shape = self.batch_shape
        if self._axes is None:
            return AxisLayout() if not shape else None
        if len(self._axes) != len(shape):
            raise AxisError(
                f"{type(self).__name__} names batch axes {self._axes} but has "
                f"batch shape {shape}. This happens when a named object passes "
                "through jax.vmap directly; use ai.map, or remove the names "
                "first with ai.with_axes(obj, None)."
            )
        return AxisLayout(self._axes, shape)

    @property
    def batch_axes(self):
        """Names of the batch axes: () if unbatched, None if batched without names."""
        layout = self.batch_layout
        return None if layout is None else layout.names

    @property
    def batch_sizes(self) -> dict:
        """``{name: size}`` of the named batch axes."""
        return self._named_layout("batch_sizes").sizes

    def _named_layout(self, what):
        layout = self.batch_layout
        if layout is None:
            raise AxisError(
                f"{what} needs named batch axes; name them with "
                "ai.with_axes(obj, (...)) or batch_axes=(...)"
            )
        return layout

    @classmethod
    def _core_names(cls):
        return {n for spec in cls.flat_field_specs().values() for n in spec.index}

    def _leaf_names(self, value, spec, names):
        """The names of the leading batch axes of one field value."""
        nb = jnp.ndim(value) - len(spec.index)
        if nb > len(names):
            raise AxisError(
                f"A field of {type(self).__name__} has {nb} batch axes but only "
                f"{len(names)} names {names}"
            )
        return tuple(names[len(names) - nb:]) if nb > 0 else ()

    def _rebuild(self, leaf_fn, names=None):
        """
        A new object of this type with each array field replaced by
        ``leaf_fn(value, spec)``, nested fields rebuilt the same way, and
        batch axes ``names`` (validated and given to nested fields).
        """
        nested = self.nested_types()
        specs = self.field_specs()
        obj = object.__new__(type(self))
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in nested:
                v = v._rebuild(leaf_fn)
            elif v is not None:
                v = leaf_fn(v, specs[f.name])
            object.__setattr__(obj, f.name, v)
        object.__setattr__(obj, "_axes", None)
        if names is not None:
            obj._assign_names(names)
        return obj

    def _assign_names(self, names):
        """Name the batch axes of this new object in place (and its children)."""
        names = check_names(names, "batch axis names")
        shape = self.batch_shape
        if len(names) != len(shape):
            raise AxisError(
                f"{len(names)} batch axis names {names} for {type(self).__name__} "
                f"with batch shape {shape}"
            )
        clash = set(names) & self._core_names()
        if clash:
            raise AxisError(
                f"Batch axis names {sorted(map(str, clash))} are core axes of "
                f"{type(self).__name__}; use different names"
            )
        for name, child in self._nested_children():
            nb = len(child.batch_shape)
            object.__setattr__(
                self, name, child._with_names(names[len(names) - nb:] if nb else ())
            )
        object.__setattr__(self, "_axes", names or None)

    def _nested_children(self):
        nested = self.nested_types()
        return [(n, getattr(self, n)) for n in nested]

    def _with_names(self, names):
        """A shallow copy with batch axes ``names`` (None removes them)."""
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        if names is None:
            for name, child in obj._nested_children():
                object.__setattr__(obj, name, child._with_names(None))
            object.__setattr__(obj, "_axes", None)
        else:
            obj._assign_names(names)
        return obj

    def _infer_names(self):
        """Names for a new object built from named nested fields, if any."""
        children = self._nested_children()
        named = [c for _, c in children if c._axes]
        if not named:
            return
        longest = max((c._axes for c in named), key=len)
        shape = self.batch_shape
        ok = len(longest) == len(shape)
        # Unnamed parts take the name only when it is the one named axis
        # (as in axes.name_like); otherwise the alignment is ambiguous.
        single = len(longest) == 1
        for _, c in children:
            if c._axes:
                ok &= tuple(longest[len(longest) - len(c._axes):]) == c._axes
            else:
                ok &= not c.batch_shape or (single and c.batch_shape == shape)
        nested = self.nested_types()
        for f in fields(self):
            if f.name not in nested and getattr(self, f.name) is not None:
                spec = self.field_specs()[f.name]
                extra = jnp.ndim(getattr(self, f.name)) - len(spec.index)
                ok &= extra <= 0 or (single and extra == 1)
        if not ok:
            raise AxisError(
                f"Cannot infer the batch axes of {type(self).__name__} from its "
                "fields; pass batch_axes=(...) to name them"
            )
        self._assign_names(longest)

    # Alignment protocol (see astroinfer.axes)

    def _ai_layout(self):
        return self.batch_layout

    def _ai_batch_shape(self):
        return self.batch_shape

    def _ai_strip(self, names):
        out = []

        def leaf(v, spec):
            out.append(self._leaf_names(v, spec, names))
            return v

        # Walk in pytree leaf order; Python scalars count as leaves.
        stripped = self._rebuild(leaf)
        return stripped, out

    def _ai_restore(self, outer):
        inner = self._axes or ()
        n = len(outer)
        overlap = set(inner) & set(outer.names)
        if overlap:
            raise AxisError(
                f"A mapped function returned batch axes {sorted(map(str, overlap))} that are "
                "also mapped axes; rename them"
            )

        def fix(v, spec):
            v = jnp.asarray(v)
            nb = v.ndim - n - len(spec.index)
            if self._axes is None and nb > 0:
                raise AxisError(
                    f"A mapped function returned a {type(self).__name__} with "
                    "unnamed batch axes; name them with ai.with_axes"
                )
            missing = len(inner) - nb
            if missing:
                v = v.reshape(v.shape[:n] + (1,) * missing + v.shape[n:])
            return v

        return self._rebuild(fix, outer.names + tuple(inner))

    def _ai_with_axes(self, axes):
        return self._with_names(axes)

    @classmethod
    def _ai_stack(cls, objects, axis):
        layouts = common_layout(objects, "stack")
        AxisLayout.union(*layouts, what="stack")
        order = layouts[0].names
        if axis in order:
            raise AxisError(f"stack: axis {axis!r} already exists")
        expanded = [
            (o.transpose_axes(*order) if order else o)._expanded() for o in objects
        ]
        out = jax.tree_util.tree_map(
            lambda *ls: jnp.stack(jnp.broadcast_arrays(*ls)), *expanded
        )
        return out._with_names((axis,) + order)

    @classmethod
    def _ai_concatenate(cls, objects, axis):
        layouts = common_layout(objects, "concatenate")
        order = layouts[0].names
        if axis not in order:
            raise AxisError(f"concatenate: no axis {axis!r}")
        AxisLayout.union(*(lay.drop(axis) for lay in layouts), what="concatenate")
        pos = order.index(axis)
        parts = [o.transpose_axes(*order).broadcast()._with_names(None) for o in objects]
        out = jax.tree_util.tree_map(
            lambda *ls: jnp.concatenate(ls, axis=pos), *parts
        )
        return out._with_names(order)

    def _expanded(self):
        """Every field with all batch axes present (length 1 if broadcast), unnamed."""
        nb = len(self.batch_shape)

        def expand(v, spec):
            v = jnp.asarray(v)
            missing = nb - (v.ndim - len(spec.index))
            return v.reshape((1,) * missing + v.shape) if missing > 0 else v

        return self._rebuild(expand)

    def _compacted(self, names):
        """Drop leading broadcast axes of length 1 from each field, then name."""
        layout_shape = self.batch_shape

        def compact(v, spec):
            v = jnp.asarray(v)
            nb = v.ndim - len(spec.index)
            k = 0
            offset = len(layout_shape) - nb
            while k < nb and v.shape[k] == 1 and layout_shape[offset + k] != 1:
                k += 1
            return v.reshape(v.shape[k:]) if k else v

        return self._rebuild(compact, names)

    def isel(self, **selections):
        """
        Select along named batch axes.

        An integer removes the axis; a slice or a 1-D integer or boolean
        array keeps it.
        """
        return self._isel(selections)

    def _isel(self, selections):
        layout = self._named_layout("isel")
        for n in selections:
            layout.index(n)
        sel = normalize_selections(layout, selections)
        new = selected_layout(layout, sel)

        def pick(v, spec):
            leaf, _ = isel_leaf(v, self._leaf_names(v, spec, layout.names), layout, sel)
            return leaf

        return self._rebuild(pick, new.names)

    def transpose_axes(self, *axes):
        """Reorder the named batch axes."""
        layout = self._named_layout("transpose_axes")
        if sorted(map(str, axes)) != sorted(map(str, layout.names)):
            raise AxisError(
                f"transpose_axes needs a permutation of {layout.names}, got {axes}"
            )
        perm = tuple(layout.index(a) for a in axes)
        if perm == tuple(range(len(perm))):
            return self
        expanded = self._expanded()

        def move(v, spec):
            return jnp.transpose(v, perm + tuple(range(len(perm), v.ndim)))

        moved = expanded._rebuild(move)
        object.__setattr__(moved, "_axes", None)
        return moved._compacted(tuple(axes))

    def rename_axes(self, mapping=None, **names):
        """Rename batch axes (``{old: new}`` or keywords); the values do not change."""
        mapping = {**(mapping or {}), **names}
        layout = self._named_layout("rename_axes")
        return self._with_names(layout.rename(mapping).names)

    def stack_axes(self, axes, axis):
        """Merge the named batch ``axes`` (in this order) into one axis ``axis``."""
        layout = self._named_layout("stack_axes")
        axes = check_names(axes)
        for a in axes:
            layout.index(a)
        rest = [a for a in layout.names if a not in axes]
        if axis in rest:
            raise AxisError(f"stack_axes: axis {axis!r} already exists")
        pos = min(layout.index(a) for a in axes)
        order = tuple(rest[:pos]) + axes + tuple(rest[pos:])
        moved = self.transpose_axes(*order)._expanded()
        sizes = tuple(layout.size(a) for a in order)
        n = prod(layout.size(a) for a in axes)

        def merge(v, spec):
            core = v.shape[len(order):]
            target = sizes[pos:pos + len(axes)]
            lead = v.shape[:pos]
            v = jnp.broadcast_to(v, lead + target + v.shape[pos + len(axes):])
            return v.reshape(lead + (n,) + v.shape[pos + len(axes):len(order)] + core)

        names = tuple(rest[:pos]) + (axis,) + tuple(rest[pos:])
        return moved._rebuild(merge, names)

    def field(self, path: str) -> NamedArray:
        """
        One array field as a NamedArray, with its batch axes and its core
        axes named.

        The core axes stay core axes of this object; the NamedArray only
        names them. A dotted path such as ``"masses.m1"`` reaches into
        nested fields.
        """
        name, _, rest = path.partition(".")
        nested = self.nested_types()
        if name not in self.field_specs():
            raise KeyError(path)
        if name in nested:
            if not rest:
                raise TypeError(
                    f"{path!r} is a nested {nested[name].__name__}; name one of "
                    "its fields, e.g. obj.field('" + path + ".<field>')"
                )
            return getattr(self, name).field(rest)
        if rest:
            raise KeyError(path)
        spec = self.field_specs()[name]
        if len(set(spec.index)) != len(spec.index):
            raise AxisError(
                f"Field {name!r} repeats core axis names {spec.index}, so its "
                "axes cannot be told apart by name. Give each axis its own name "
                "(e.g. index=('time_out', 'time_in')), or read the array as "
                f"obj.{name}."
            )
        value = getattr(self, name)
        layout = self.batch_layout
        nb = jnp.ndim(value) - len(spec.index)
        if layout is None and nb > 0:
            raise AxisError(
                "field() needs named batch axes; name them with ai.with_axes"
            )
        batch = self._leaf_names(value, spec, layout.names) if nb > 0 else ()
        return NamedArray(value, batch + spec.index)

    def is_batched(self) -> bool:
        return bool(self.batch_shape)

    def broadcast(self, batch_shape=None):
        own_shape = self.batch_shape

        shape = (
            own_shape
            if batch_shape is None
            else np.broadcast_shapes(
                own_shape, tuple(batch_shape)
            )
        )

        values = {}
        nested = self.nested_types()

        for f in fields(self):
            if f.name in nested:
                values[f.name] = getattr(self, f.name).broadcast(shape)._with_names(None)
                continue
            v = jnp.asarray(getattr(self, f.name))
            n = len(self.field_specs()[f.name].index)

            core_shape = v.shape[-n:] if n else ()

            values[f.name] = jnp.broadcast_to(
                v, shape + core_shape
            )

        out = type(self)(**values)
        if self._axes is not None and len(shape) == len(self._axes):
            return out._with_names(self._axes)
        return out._with_names(None)

    def reshape_batch(self, shape):
        shape = tuple(shape)

        if prod(shape) != prod(self.batch_shape):
            raise ValueError(
                f"Cannot reshape batch {self.batch_shape} into {shape}"
            )

        values = {}
        obj = self.broadcast()
        nested = self.nested_types()

        for f in fields(obj):
            v = getattr(obj, f.name)
            if f.name in nested:
                values[f.name] = v.reshape_batch(shape)._with_names(None)
                continue
            n = len(self.field_specs()[f.name].index)
            core_shape = v.shape[-n:] if n else ()

            values[f.name] = jnp.reshape(
                v, shape + core_shape
            )

        out = type(self)(**values)
        if self._axes is not None and shape == self.batch_shape:
            return out._with_names(self._axes)
        return out._with_names(None)

    def __getitem__(self, key):
        if isinstance(key, str):
            # A dotted path such as "masses.m1" reaches into nested fields.
            name, _, rest = key.partition(".")
            if name not in self.field_specs() or (
                rest and name not in self.nested_types()
            ):
                raise KeyError(key)

            value = getattr(self, name)
            if not rest:
                return value
            try:
                return value[rest]
            except KeyError:
                raise KeyError(key) from None

        indices = key if isinstance(key, tuple) else (key,)

        if not self.batch_shape:
            raise IndexError("Object has no batch axes")

        if self._axes is not None:
            # Positional indexing of a named object selects along its
            # leading named axes and keeps the names of those that remain.
            names = self.batch_layout.names
            if len(indices) > len(names):
                raise IndexError(
                    f"{len(indices)} indices for batch axes {names}"
                )
            return self._isel(dict(zip(names, indices)))

        def allowed(i):
            if isinstance(i, (int, np.integer, slice)):
                return True
            # Boolean masks / integer index arrays along one batch axis.
            if isinstance(i, (list, np.ndarray, jax.Array)):
                return np.asarray(i).dtype.kind in "biu" and np.ndim(i) == 1
            return False

        if (
            len(indices) > len(self.batch_shape)
            or not all(allowed(i) for i in indices)
        ):
            raise IndexError(
                "Index only batch axes with integers, slices, "
                "or 1-D boolean / integer arrays"
            )
        indices = tuple(
            np.asarray(i) if isinstance(i, list) else i for i in indices
        )

        return jax.tree_util.tree_map(
            lambda a: a[indices],
            self.broadcast(),
        )

    # ========================================================
    # Arithmetic: field-wise +/- between objects of the same type,
    # and scaling by a number
    # ========================================================
    #
    # jax.grad / jax.jacobian with respect to a Parameters object return the
    # same type, so a step is `theta + g` / `theta - g`. Batch axes broadcast
    # as usual (core axes are trailing, so NumPy broadcasting lines them up).

    def _fieldwise(self, other, op):
        if type(other) is not type(self):
            return NotImplemented
        if self._axes is None and other._axes is None:
            return jax.tree_util.tree_map(op, self, other)
        # Named operands align by axis name.
        from .axes import map as named_map
        return named_map(
            lambda a, b: jax.tree_util.tree_map(op, a, b), self, other
        )

    def __add__(self, other):
        return self._fieldwise(other, jnp.add)

    def __sub__(self, other):
        return self._fieldwise(other, jnp.subtract)

    def __neg__(self):
        return jax.tree_util.tree_map(jnp.negative, self)

    # Scaling by a number (Python / NumPy scalar or 0-d array, including a
    # traced step size under jit), e.g. `theta - lr * g`.

    # Make NumPy scalars on the left (np.float64(0.1) * theta) defer to
    # __rmul__ instead of building an object array.
    __array_ufunc__ = None

    @staticmethod
    def _is_scalar(value):
        return (
            isinstance(value, (Number, np.ndarray, np.generic, jax.Array))
            and jnp.ndim(value) == 0
        )

    def _scaled(self, other, op):
        if not self._is_scalar(other):
            return NotImplemented
        return jax.tree_util.tree_map(lambda v: op(v, other), self)

    def __mul__(self, other):
        return self._scaled(other, jnp.multiply)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._scaled(other, jnp.true_divide)

    # ========================================================
    # Unconstrained (latent) coordinates
    # ========================================================

    def to_unconstrained(self, latent=None):
        """This point mapped to the real line, field by field.

        Returns an object of the same type holding unconstrained values,
        so ``+``, ``* lr``, ``jax.grad`` and batching work on it. Uses the
        fields' declared ``support`` unless a ``LatentSpace`` is given.
        Values on a boundary map to +/-inf.
        """
        from .latent import LatentSpace

        latent = LatentSpace.default(type(self)) if latent is None else latent
        out = latent.from_parameter(self)
        return out._with_names(self._axes) if self._axes else out

    @classmethod
    def from_unconstrained(cls, z, latent=None):
        """Inverse of ``to_unconstrained``: map ``z`` back into the supports."""
        from .latent import LatentSpace

        latent = LatentSpace.default(cls) if latent is None else latent
        if latent.parameter_type is not cls:
            raise TypeError(
                f"LatentSpace is for {latent.parameter_type.__name__}, "
                f"not {cls.__name__}"
            )
        out = latent.to_parameter(z)
        axes = getattr(z, "_axes", None)
        return out._with_names(axes) if axes else out

    # ========================================================
    # Copying
    # ========================================================

    def copy(self):
        """A new object of the same type whose arrays are all fresh copies.

        Fields may hold mutable NumPy arrays (e.g. from ``from_dict``), so
        editing ``theta.x[0] = ...`` would otherwise also change every object
        sharing that array. Nested containers in fields are rebuilt too.
        """
        def leaf(v):
            return v.copy() if hasattr(v, "copy") else copy_module.deepcopy(v)

        return jax.tree_util.tree_map(leaf, self)

    # ========================================================
    # Conversion
    # ========================================================

    def to_dict(self):
        """Only dataclass fields, preserving JAX arrays.

        Nested fields become nested dictionaries; see ``to_flat_dict`` for
        dotted keys.
        """
        nested = self.nested_types()
        return {
            f.name: (
                getattr(self, f.name).to_dict() if f.name in nested
                else getattr(self, f.name)
            )
            for f in fields(self)
        }

    @classmethod
    def from_dict(cls, values):
        """Accept a dict or DataFrame; ignore extra columns.

        A nested field may be given as a child object, a nested dict, or
        flat dotted keys such as ``"masses.m1"`` (so a DataFrame with dotted
        columns converts directly).
        """
        missing = []
        obj = cls._from_values(values, "", missing)
        if missing:
            raise KeyError(
                f"Missing fields for {cls.__name__}: {missing}"
            )
        return obj

    @classmethod
    def _from_values(cls, values, prefix, missing):
        """``cls`` from ``values``, appending absent paths to ``missing``."""
        nested = cls.nested_types()
        data = {}
        for name in (f.name for f in fields(cls)):
            child = nested.get(name)
            if name in values:
                v = values[name]
                if child is None:
                    # Convert pandas Series to NumPy arrays.
                    # Leave JAX arrays, tracers and scalars alone.
                    data[name] = v.to_numpy() if hasattr(v, "to_numpy") else v
                else:
                    if not isinstance(v, (child, Mapping, pd.DataFrame)):
                        raise TypeError(
                            f"{prefix}{name}: expected {child.__name__} or a "
                            f"dictionary/DataFrame, got {type(v).__name__}"
                        )
                    data[name] = v if isinstance(v, child) else child._from_values(
                        v, f"{prefix}{name}.", missing
                    )
            elif child is not None:
                dotted = name + "."
                data[name] = child._from_values(
                    {
                        k[len(dotted):]: values[k]
                        for k in values.keys()
                        if isinstance(k, str) and k.startswith(dotted)
                    },
                    f"{prefix}{dotted}",
                    missing,
                )
            else:
                missing.append(prefix + name)
        return None if missing else cls(**data)

    def __repr__(self):
        nested = self.nested_types()
        attrs = ", ".join(
            f"{f.name}={getattr(self, f.name)!r}" if f.name in nested
            else f"{f.name}={jnp.shape(getattr(self, f.name))}"
            for f in fields(self)
        )

        if self._axes:
            batch = f"batch_axes=({AxisLayout(self._axes, self.batch_shape)})"
        else:
            batch = f"batch_shape={self.batch_shape}"
        return f"{type(self).__name__}({batch}, {attrs})"

    # ========================================================
    # LaTeX representation
    # ========================================================

    def _batch_symbols(self, batch):
        """LaTeX symbol per batch axis: its name if named, else n or n_k."""
        if self._axes is not None and len(self._axes) == len(batch):
            from .axes import index_symbols
            return index_symbols(self._axes)
        if len(batch) == 1:
            return ["n"]
        return [f"n_{k}" for k in range(len(batch))]

    def _latex_description(self):
        batch, axis_sizes = self._dimensions()
        specs = self.field_specs()

        batch_symbols = self._batch_symbols(batch)

        rhs = []
        axis_latex = _axis_latex(type(self))
        nested = self.nested_types()

        for f in fields(self):
            spec = specs[f.name]

            # A nested field shows the child's symbol, without core axes.
            index_symbols = () if f.name in nested else (
                spec.index_latex
                or tuple(latex_name(name) for name in spec.index)
            )

            variable = "{" + (spec.latex or f.name) + "}"

            indices = batch_symbols + list(index_symbols)

            if indices:
                variable += "_{" + ",".join(indices) + "}"

            rhs.append(variable)

        root = "{" + type(self)._latex + "}"

        if batch_symbols:
            lhs = (
                r"\{"
                + root
                + "_{"
                + ",".join(batch_symbols)
                + "}"
                + r"\}"
            )
        else:
            lhs = root

        expr = (
            lhs
            + " = "
            + r"\{"
            + r",\; ".join(rhs)
            + r"\}"
        )

        where = [
            f"{symbol} \\in 1\\ldots {length}"
            for symbol, length in zip(batch_symbols, batch)
        ]

        for name, length in axis_sizes.items():
            symbol = axis_latex[name]

            where.append(
                f"{latex_name(name)}={symbol} "
                f"\\in 1\\ldots {length}"
            )

        return expr, where

    # ========================================================
    # Rich HTML display for Marimo / Jupyter
    # ========================================================

    def _display_math(self):
        """LaTeX for the collapsed object header."""
        expr, _ = self._latex_description()
        return expr.partition(" = ")[0]

    def _display_fields(self):
        """One row per field; a nested field is a section of its own rows."""
        symbols = self._batch_symbols(self.batch_shape)

        rows = []
        nested = self.nested_types()

        for f in fields(self):
            spec = self.field_specs()[f.name]

            if f.name in nested:
                rows.append(section(
                    spec.name or f.name.replace("_", " ").title(),
                    getattr(self, f.name)._display_fields(),
                    opened=True,
                ))
                continue

            index_latex = spec.index_latex or tuple(
                latex_name(k) for k in spec.index
            )

            var = "{" + (spec.latex or f.name) + "}"
            indices = symbols + list(index_latex)

            if indices:
                var += "_{" + ",".join(indices) + "}"

            rows.append(
                parameter_row(
                    spec.name or f.name.replace("_", " ").title(),
                    var,
                    getattr(self, f.name),
                )
            )

        return "".join(rows)

    def _display_body(self):
        """Parameter fields, values and named dimensions."""
        batch, named_axes = self._dimensions()

        symbols = self._batch_symbols(batch)

        rows = [self._display_fields()]
        axis_latex = _axis_latex(type(self))

        # Batch dimension display.
        if batch:
            named = self._axes if self._axes is not None and len(self._axes) == len(batch) else None
            tex = r",\quad ".join(
                rf"{symbol} \in 1\ldots {length}"
                + (r"\ (" + latex_name(str(named[k])) + ")" if named else "")
                for k, (symbol, length) in enumerate(zip(symbols, batch))
            )

            rows.append(
                inline_row(
                    "<strong>Batch:</strong>",
                    inline_math(tex),
                )
            )

        # Physical named dimensions.
        if named_axes:
            names = ",".join(latex_name(k) for k in named_axes)

            symbols_tex = ",".join(
                axis_latex[k] for k in named_axes
            )

            rows.append(
                inline_row(
                    "<strong>Dimensions:</strong>",
                    inline_math(
                        f"({names})=({symbols_tex})"
                    ),
                    "<span style='opacity:0.7'>"
                    "shape=<code>"
                    + str(tuple(named_axes.values()))
                    + "</code></span>",
                    separated=True,
                )
            )

        return "".join(rows)

    def _repr_markdown_(self) -> str:
        expr, where = self._latex_description()

        result = f"${expr}$"

        if where:
            result += (
                " where $"
                + r",\quad ".join(where)
                + "$"
            )

        return result

    @property
    def latex(self) -> str:
        return type(self)._latex

    @property
    def name(self) -> str:
        return type(self)._display_name

    @property
    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return type(self).field_specs()

    @_type_property
    def parameters(cls) -> list[str]:
        """Field names in definition order, e.g. ``['x', 'y']``.

        Works on the class (``Thing.parameters``) and on instances.
        """
        return [f.name for f in fields(cls)]


def _axis_latex(cls) -> dict[str, str]:
    """``{named axis: LaTeX symbol}`` over every array field, nested included."""
    out = {}
    for spec in cls.flat_field_specs().values():
        symbols = spec.index_latex or tuple(latex_name(k) for k in spec.index)
        for name, symbol in zip(spec.index, symbols):
            out.setdefault(name, symbol)
    return out


def _resolve_nested(cls):
    """``({field: parameter type}, complete)`` for the nested fields of ``cls``.

    String annotations are resolved with ``typing.get_type_hints``; when
    that fails (e.g. a forward reference not yet defined, or a class local
    to a function) the raw annotation is used, and ``complete`` is False if
    any annotation is still a string. A nested field may not set ``index``
    or ``support``.
    """
    try:
        hints = typing.get_type_hints(cls)
    except Exception:  # noqa: BLE001 - fall back to the raw annotations
        hints = {}
    nested, complete = {}, True
    for f in fields(cls):
        t = hints.get(f.name, f.type)
        complete &= not isinstance(t, str)
        if isinstance(t, type) and issubclass(t, Parameters):
            spec = f.metadata.get(_SPEC_KEY)
            if spec is not None and (spec.index or spec.index_latex or spec.support is not None):
                raise TypeError(
                    f"{cls.__name__}.{f.name} is a nested {t.__name__}; "
                    "it cannot set index or support (set them on its fields)"
                )
            nested[f.name] = t
    return nested, complete


def coerce(obj, cls):
    """Turn a dict / DataFrame into ``cls``; pass instances through."""
    if cls is None:
        return obj

    if isinstance(obj, cls):
        return obj

    if isinstance(obj, (Mapping, pd.DataFrame)):
        return cls.from_dict(obj)

    raise TypeError(
        f"Expected {cls.__name__} or a dictionary/DataFrame, "
        f"got {type(obj).__name__}"
    )


# ============================================================
# 3. The decorator
# ============================================================

def _decorate(
    cls: type,
    *,
    name: str | None,
    latex: str | None,
    frozen: bool,
):
    annotations = dict(inspect.get_annotations(cls))

    # Allow `x: parameter(...)` as well as `x: T = parameter(...)`.
    for field_name, annotation in annotations.items():
        if isinstance(annotation, Field):
            if field_name not in cls.__dict__:
                setattr(cls, field_name, annotation)
            annotations[field_name] = Any

    # Allow bare `x = parameter(...)` without an annotation.
    for field_name, value in tuple(vars(cls).items()):
        if isinstance(value, Field) and field_name not in annotations:
            annotations[field_name] = Any

    cls.__annotations__ = annotations

    cls = dataclass(cls, frozen=frozen, repr=False)

    if not issubclass(cls, Parameters):
        cls = type(
            cls.__name__,
            (Parameters, cls),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "__doc__": cls.__doc__,
            },
        )

    reserved = sorted(_RESERVED & {f.name for f in fields(cls)})
    if reserved:
        raise TypeError(
            f"{cls.__name__}: field name(s) {reserved} are reserved for named "
            "batch axes; rename the field(s)"
        )
    cls.__init__ = _named_init(cls.__init__)

    cls._display_name = name or cls.__name__
    cls._latex = latex or cls.__name__

    # Find nested fields now so that misuse raises here; string annotations
    # that cannot be resolved yet are retried on first use.
    nested, complete = _resolve_nested(cls)
    if complete:
        cls._nested_fields = nested

    return jax.tree_util.register_pytree_node_class(cls)


# Names used by the named-axis interface; a field with one of these names
# would hide the method or keyword.
_RESERVED = {
    "batch_axes", "batch_layout", "batch_sizes", "field", "isel",
    "rename_axes", "stack_axes", "transpose_axes",
}


def _named_init(init):
    """The dataclass __init__ plus the keyword ``batch_axes``."""
    @wraps(init)
    def __init__(self, *args, batch_axes=None, **kwargs):
        init(self, *args, **kwargs)
        object.__setattr__(self, "_axes", None)
        if batch_axes is not None:
            self._assign_names(batch_axes)
        else:
            self._infer_names()
    return __init__


@overload
def parameter_dataclass[T](cls: type[T], /) -> type[T]:
    ...


@overload
def parameter_dataclass[T](
    *,
    name: str | None = None,
    latex: str | None = None,
    frozen: bool = True,
) -> Callable[[type[T]], type[T]]:
    ...


@dataclass_transform(
    field_specifiers=(parameter,),
    frozen_default=True,
)
def parameter_dataclass[T](
    cls: type[T] | None = None,
    /,
    *,
    name: str | None = None,
    latex: str | None = None,
    frozen: bool = True,
) -> type[T] | Callable[[type[T]], type[T]]:

    def deco(candidate):
        return _decorate(
            candidate,
            name=name,
            latex=latex,
            frozen=frozen,
        )

    return deco if cls is None else deco(cls)


def batched_method(fn):
    """
    Map a method written for ONE object over every batch axis of self.

    Additional arguments are shared across the batch, whether or not they
    are batched themselves. When self has named batch axes, array results
    come back as NamedArrays with those axes; otherwise as plain arrays.
    """
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        from .axes import map as named_map
        return named_map(lambda obj: fn(obj, *args, **kwargs), self)

    return wrapper
