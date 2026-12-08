"""
Independent, identically distributed collections as laws.

``law.iid(n)`` is a new law whose ONE realization is ``n`` independent draws
of ``law``; ``law.sample(key=..., N=n)`` is ``n`` realizations of ``law``. For
an input ``c`` shared by every member,

    p_iid(x_1, ..., x_n | c) = prod_i p(x_i | c).

The members are intrinsic dimensions of one realization, not batch axes.
A typed realization stores them as leading intrinsic dimensions of every
field (``_outer_rank``), as a nested field with ``index=`` does, so

    pair = law.iid(2)              # law over Point
    pair.sample(key=0, N=100)      # batch (draw=100); x has shape (100, 2)
    pair.logpdf(draws)             # one value per pair, shape (100,)
    Pair.distribution(points=pair) # fills Pair.points (index of length 2)

An array-valued law gets the members as leading event dimensions. Optional
axis names label the member dimensions; a parent field checks them against
its ``index``.
"""
from __future__ import annotations

import math

import jax.numpy as jnp

from ._random import keys_for
from .axes import AxisLayout, NamedArray, check_axes, map
from .distributions import (
    ConditionalDistribution,
    Distribution,
    as_distribution,
    law_supports,
)


def iid_shape(n) -> tuple[int, ...]:
    """``n`` (an int or a tuple of ints) as a shape of positive sizes."""
    try:
        shape = tuple(int(s) for s in (n if isinstance(n, (tuple, list)) else (n,)))
    except (TypeError, ValueError):
        raise TypeError(f"iid needs an int or a tuple of ints, got {n!r}") from None
    if not shape or any(s < 1 for s in shape):
        raise ValueError(f"iid needs one or more positive sizes, got {n!r}")
    return shape


def _axis_names(axis, shape):
    if axis is None:
        return None
    names = check_axes((axis,) if isinstance(axis, str) else tuple(axis), "iid axes")
    if len(names) != len(shape):
        raise ValueError(f"iid of shape {shape} needs {len(shape)} axis names, got {names}")
    return names


class _IID:
    """What the unconditional and the conditional IID laws share."""

    #: The member dimensions of one realization.
    shape: tuple[int, ...]
    #: Their names, or None.
    axis: tuple[str, ...] | None

    @property
    def n_members(self) -> int:
        return math.prod(self.shape)

    @property
    def output_type(self):
        return self.base.output_type

    def _inner(self):
        """Names for the member dimensions while they are mapped over."""
        if self.axis:
            return self.axis
        return ("member",) if len(self.shape) == 1 else tuple(f"member_{i}" for i in range(len(self.shape)))

    def _event_rank(self):
        rank = self.base._event_rank()
        return None if rank is None else rank + len(self.shape)

    @property
    def unit_dim(self):
        dim = self.base.unit_dim
        return None if dim is None else self.n_members * dim

    def leaf_supports(self):
        """The base law's supports: every member has them."""
        return law_supports(self.base)

    # --- members as mapped axes and back

    def _collect(self, members):
        """Members mapped over the inner axes, as ONE realization."""
        from .parameters import Parameters

        if isinstance(members, Parameters):
            return members._consume(len(self.shape), self._inner(), "iid")
        if isinstance(members, NamedArray):
            return members.values
        raise TypeError(f"iid needs a typed or array-valued law, got draws of {type(members).__name__}")

    def _members(self, value):
        """ONE realization with its member dimensions as the inner axes."""
        from .parameters import Parameters

        inner = self._inner()
        if isinstance(value, Parameters):
            if value._outer_rank < len(self.shape):
                raise ValueError(
                    f"An iid collection of shape {self.shape} needs a value whose fields lead "
                    f"with those dimensions, as a draw of the collection has; got a "
                    f"{type(value).__name__} with {value._outer_rank} such dimensions"
                )
            lifted = value._map_leaves(lambda v, a, r: (v, tuple(a) + inner),
                                       outer_delta=-len(self.shape))
            got = tuple(lifted.batch_sizes[a] for a in inner)
        else:
            v = jnp.asarray(value)
            got = v.shape[:len(self.shape)]
            lifted = NamedArray(v, inner) if got == self.shape else None
        if got != self.shape:
            raise ValueError(f"Expected an iid collection of shape {self.shape}, got {got}")
        return lifted

    def _keys(self, key):
        return keys_for(key, AxisLayout(self._inner(), self.shape))

    def _uniforms(self, u, dim):
        return NamedArray(jnp.reshape(u, self.shape + (dim,)), self._inner())

    # --- display

    def _display_title(self):
        return f"{self.n_members} iid draws"

    def _display_math(self):
        n = self.n_members
        x, c = self._out_tex(), getattr(self, "_cond_tex", lambda: "")()
        given = rf"\mid {c}" if c else ""
        return (rf"p\!\left({x}_1,\ldots,{x}_{{{n}}}{given}\right) = "
                rf"\prod_{{i=1}}^{{{n}}} p\!\left({x}_i{given}\right)")

    def _display_model(self):
        from .display import kv_table, section

        rows = {"shape": str(self.shape)}
        if self.axis:
            rows["axes"] = ", ".join(self.axis)
        return kv_table(rows) + section("Base distribution", self.base._repr_html_())


class IIDDistribution(_IID, Distribution):
    """``n`` independent draws of one law, as ONE realization."""

    _category = "Distribution (iid)"

    def __init__(self, base, shape, axis=None):
        self.base = as_distribution(base)
        self.shape = iid_shape(shape)
        self.axis = _axis_names(axis, self.shape)

    def sample_single(self, key):
        base = self.base
        return self._collect(map(lambda k: base.sample_single(key=k), self._keys(key)))

    def logpdf_single(self, value):
        base = self.base
        return map(lambda x: base.logpdf_single(x), self._members(value)).sum()

    def from_unit_single(self, u):
        if self.unit_dim is None:
            raise NotImplementedError(f"{type(self.base).__name__} has no transport from uniforms")
        base = self.base
        return self._collect(map(lambda v: base.from_unit_single(v),
                                 self._uniforms(u, base.unit_dim)))


class IIDConditionalDistribution(_IID, ConditionalDistribution):
    """``n`` independent draws of one conditional law, all given the same input."""

    _category = "Conditional distribution (iid)"

    def __init__(self, base, shape, axis=None):
        if not isinstance(base, ConditionalDistribution):
            raise TypeError(f"Expected a conditional distribution, got {type(base).__name__}")
        self.base = base
        self.shape = iid_shape(shape)
        self.axis = _axis_names(axis, self.shape)

    @property
    def input_type(self):
        return self.base.input_type

    def _cond_tex(self):
        return self._in_tex()

    def sample_single(self, inputs, key):
        base = self.base
        return self._collect(map(lambda k: base.sample_single(inputs, key=k), self._keys(key)))

    def logpdf_single(self, value, inputs):
        base = self.base
        return map(lambda x: base.logpdf_single(x, inputs), self._members(value)).sum()

    def from_unit_single(self, u, inputs):
        base = self.base
        # A conditional law may know its number of uniforms only once given an input.
        dim = base.unit_dim if base.unit_dim is not None else base.condition(inputs).unit_dim
        if dim is None:
            raise NotImplementedError(f"{type(base).__name__} has no transport from uniforms")
        return self._collect(map(lambda v: base.from_unit_single(v, inputs), self._uniforms(u, dim)))

    def condition(self, inputs):
        """The iid collection of the base law bound to ``inputs``."""
        return IIDDistribution(self.base.condition(inputs), self.shape, self.axis)


def iid(law, n, *, axis=None):
    """
    A law whose ONE realization is ``n`` independent draws of ``law`` (``n``
    an int or a shape). A conditional law stays conditional: every member is
    drawn given the same input. ``axis`` names the member dimensions.
    """
    if isinstance(law, ConditionalDistribution):
        return IIDConditionalDistribution(law, n, axis)
    return IIDDistribution(law, n, axis)
