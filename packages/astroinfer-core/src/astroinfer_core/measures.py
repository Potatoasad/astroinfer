"""
Discrete numerical measures.

``DiscreteMeasure`` is a finite positive measure ``μ = Σ_i w_i δ_{x_i}`` for
each batch element. Its points and its log weight factors are stored
compactly: each depends only on the axes it needs, and the integration axes
are a named subset of the total layout. An integration axis may be carried by
the weights only (one point repeated) or by the points only (equal weights).
"""
from __future__ import annotations

from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from . import _tree
from ._batch import discover, is_named
from ._contract import contract, log_contract
from ._random import as_key, keys_for
from .axes import (
    AxisError,
    AxisLayout,
    NamedArray,
    _aligned,
    check_axes,
    display_name,
    free_name,
    index_symbols,
    map,
)
from .display import (
    ObjectDescription,
    RichDisplay,
    describe_value,
    format_layout,
    html_table,
    html_value,
    section,
)


def _named_mul(a, b):
    """``a * b`` keeping names whichever side is a plain array."""
    a = a if isinstance(a, NamedArray) else NamedArray(jnp.asarray(a))
    out = a * b
    return out.values if isinstance(out, NamedArray) and not out.axes else out


def _concrete(x) -> bool:
    v = x.values if isinstance(x, NamedArray) else x
    return not isinstance(v, jax.core.Tracer)


class DiscreteMeasure[T](RichDisplay):
    """``Σ_i w_i δ_{x_i}`` per batch element, over named integration axes."""

    _category = "Discrete measure"
    _describe_display = True
    _ai_pytree = True

    def __init__(self, points, log_weights, integration_axes, *, normalized=False):
        integration_axes = check_axes(integration_axes, "integration axes")
        if isinstance(points, (jax.Array, np.ndarray)) and not isinstance(points, NamedArray):
            raise TypeError(
                "Points must be named: wrap a plain array with with_axes(points, (axis, ...))"
            )
        point_layout = discover(points, what="points")
        if isinstance(log_weights, tuple):
            factors = tuple(log_weights)
        elif isinstance(log_weights, NamedArray):
            factors = (log_weights,)
        else:
            arr = jnp.asarray(log_weights)
            if arr.ndim == 0:
                factors = (arr,)
            else:
                lay = point_layout.select(integration_axes)
                if tuple(arr.shape) != lay.shape:
                    raise AxisError(
                        f"A plain weight array must have the integration shape {lay.shape}; "
                        f"got {arr.shape}. Use a NamedArray for other layouts"
                    )
                factors = (NamedArray(arr, integration_axes),)
        for f in factors:
            if isinstance(f, NamedArray) and f.core_shape:
                raise AxisError(f"Weight factors have no intrinsic dimensions; got {f.core_shape}")
            if not isinstance(f, NamedArray) and jnp.ndim(f):
                raise AxisError("Weight factors must be NamedArrays or scalars")
        total = AxisLayout.union(point_layout, *(f.layout for f in factors
                                                 if isinstance(f, NamedArray)),
                                 what="DiscreteMeasure")
        for a in integration_axes:
            if a not in total:
                raise AxisError(
                    f"Integration axis {display_name(a)!r} is in neither the points nor the "
                    f"weights ({total})"
                )
        self.points = points
        self.factors = factors
        self.integration_axes = integration_axes
        self.normalized = bool(normalized)

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _tree.register(cls)

    # --- layouts

    def _total_layout(self):
        return AxisLayout.union(
            discover(self.points),
            *(f.layout for f in self.factors if isinstance(f, NamedArray)))

    @property
    def integration_layout(self) -> AxisLayout:
        return self._total_layout().select(self.integration_axes)

    def _ai_batch_layout(self) -> AxisLayout:
        return self._total_layout().drop(*self.integration_axes)

    @property
    def batch_layout(self) -> AxisLayout:
        return self._ai_batch_layout()

    @property
    def batch_axes(self):
        return self.batch_layout.names

    @property
    def batch_shape(self):
        return self.batch_layout.shape

    @property
    def n_points(self) -> int:
        return int(prod(self.integration_layout.shape))

    @property
    def log_weight_factors(self) -> tuple:
        return tuple(f if isinstance(f, NamedArray) else NamedArray(f) for f in self.factors)

    def _factors_with_counts(self):
        """The weight factors plus a zero factor for every integration axis
        carried by the points only."""
        fs = list(self.log_weight_factors)
        carried = set().union(*(set(f.axes) for f in fs))
        lay = self.integration_layout
        for a in self.integration_axes:
            if a not in carried:
                fs.append(NamedArray(jnp.zeros(lay.size(a)), (a,)))
        return fs

    @property
    def log_weights(self) -> NamedArray:
        """Every log weight, broadcast over the batch and integration axes
        (an inspection tool; integration uses the factors)."""
        lay = AxisLayout.union(self.batch_layout, self.integration_layout)
        fs = self._factors_with_counts()
        acc = sum(jnp.broadcast_to(_aligned(f, lay, 0), lay.shape) for f in fs)
        return NamedArray(acc, lay.names) if lay.ndim else acc

    @property
    def log_mass(self):
        """``log Σ_i w_i`` for each batch element."""
        return log_contract(*self._factors_with_counts(), over=self.integration_axes)

    # --- constructors

    @classmethod
    def from_samples(cls, points, integration_axes) -> DiscreteMeasure:
        """Equal weights ``1/n`` on samples along ``integration_axes``."""
        integration_axes = check_axes(integration_axes)
        lay = discover(points).select(integration_axes)
        n = int(prod(lay.shape))
        if n == 0:
            raise ValueError("from_samples needs at least one sample")
        return cls(points, jnp.asarray(-np.log(n)), integration_axes, normalized=True)

    def _ai_renamed(self, mapping):
        return self._replace(integration_axes=tuple(mapping.get(a, a) for a in self.integration_axes))

    def _replace(self, **kw):
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        obj.__dict__.update(kw)
        return obj

    # --- operations

    def reweight(self, log_factor=None, *, log_values=None) -> DiscreteMeasure:
        """Multiply the weights by ``exp(log_factor(x))`` (ONE point in) or by
        ``exp(log_values)`` with named axes; the result is unnormalized."""
        if (log_factor is None) == (log_values is None):
            raise TypeError("Pass exactly one of log_factor and log_values=")
        if log_factor is not None:
            vals = map(log_factor, self.points)
        elif isinstance(log_values, NamedArray):
            vals = log_values
        else:
            arr = jnp.asarray(log_values)
            if arr.ndim == 0:
                vals = arr
            elif tuple(arr.shape) == self.integration_layout.shape:
                vals = NamedArray(arr, self.integration_axes)
            else:
                raise AxisError(
                    f"log_values of shape {arr.shape}: use a NamedArray, or a plain array of "
                    f"the integration shape {self.integration_layout.shape}"
                )
        if isinstance(vals, NamedArray) and vals.core_shape:
            raise AxisError("log factors are one number per point")
        return self._replace(factors=self.factors + (vals,), normalized=False)

    def _normalized_unchecked(self):
        lm = self.log_mass
        shift = -lm
        return self._replace(factors=self.factors + (shift,), normalized=True)

    def normalize(self) -> DiscreteMeasure:
        """Divide by the total mass of each batch element."""
        lm = self.log_mass
        if _concrete(lm):
            v = np.asarray(lm.values if isinstance(lm, NamedArray) else lm)
            if not np.all(np.isfinite(v)):
                raise ValueError("Cannot normalize a measure with zero, infinite or NaN mass")
        return self._normalized_unchecked()

    def sample(self, *, key, N=None, axis=None):
        """Draw points with probabilities proportional to the weights."""
        lm = self.log_mass
        if _concrete(lm):
            v = np.asarray(lm.values if isinstance(lm, NamedArray) else lm)
            if not np.all(np.isfinite(v)):
                raise ValueError("Cannot sample a measure with zero, infinite or NaN mass")
        lay = self.batch_layout
        if N is not None:
            name = axis if axis is not None else free_name("draw", lay.names + self.integration_axes)
            if name in lay or name in self.integration_axes:
                raise AxisError(f"The new axis {name!r} already exists")
            lay = AxisLayout(lay.names + (name,), lay.shape + (int(N),))
        keys = keys_for(as_key(key), lay)
        return map(lambda m, k: m._sample_single(k), self, keys)

    def _sample_single(self, key):
        lw = self.log_weights
        lay = self.integration_layout
        flat = (lw.transpose(*lay.names).values if isinstance(lw, NamedArray) else lw).reshape(-1)
        idx = jax.random.categorical(key, flat)
        multi = jnp.unravel_index(idx, lay.shape)
        where = dict(zip(lay.names, multi))

        def take(x):
            if isinstance(x, NamedArray):
                v, axes = x.values, list(x.axes)
                for a in [a for a in x.axes if a in where]:
                    pos = axes.index(a)
                    v = jnp.take(v, where[a], axis=pos)
                    axes.pop(pos)
                return NamedArray(v, tuple(axes)) if axes else v
            return x

        return jax.tree_util.tree_map(take, self.points, is_leaf=is_named)

    def _values(self, fn):
        return map(fn, self.points)

    def integrate(self, fn):
        """``Σ_i w_i fn(x_i)`` per batch element (``fn`` takes ONE point)."""
        vals = self._values(fn)
        over = self.integration_axes
        # Each factor is shifted by its maximum over the integration axes
        # (per batch element) before exponentiating, and the shifts are
        # restored at the end, so wide ranges of log weights do not underflow.
        lin, log_scale = [], 0.0
        for f in self._factors_with_counts():
            present = tuple(a for a in over if a in f.axes)
            if present and f.size == 0:
                lin.append(NamedArray(jnp.exp(f.values), f.axes))
                kept = 0.0
            elif present:
                m = f.max(present, keepdims=True)
                m = jax.lax.stop_gradient(m.values if isinstance(m, NamedArray) else m)
                m = jnp.where(jnp.isfinite(m), m, 0.0)
                lin.append(NamedArray(jnp.exp(f.values - m), f.axes))
                kept = NamedArray(m, f.axes).sum(present)
            else:
                lin.append(NamedArray(jnp.ones_like(f.values), f.axes))
                kept = f if f.axes else f.values
            log_scale = log_scale + kept
        scale = log_scale.__class__(jnp.exp(log_scale.values), log_scale.axes) \
            if isinstance(log_scale, NamedArray) else jnp.exp(log_scale)

        def one(v):
            if not isinstance(v, NamedArray):
                v = NamedArray(jnp.asarray(v))
            if not v.core_shape:
                return _named_mul(contract(v, *lin, over=over), scale)
            w = lin[0]
            for f in lin[1:]:
                w = w * f
            prod_ = v * w
            present = tuple(a for a in over if a in prod_.axes)
            total = prod_.sum(present) if present else prod_
            missing = [a for a in over if a not in prod_.axes]
            if missing:
                total = total * prod(self.integration_layout.size(a) for a in missing)
            return _named_mul(total, scale)

        return jax.tree_util.tree_map(one, vals, is_leaf=is_named)

    def log_integrate(self, log_fn=None, *, log_values=None):
        """``log Σ_i w_i exp(log_fn(x_i))`` per batch element; or with
        precomputed ``log_values`` (a NamedArray over the points' axes)."""
        if (log_fn is None) == (log_values is None):
            raise TypeError("Pass exactly one of log_fn and log_values=")
        if log_values is not None:
            return self.reweight(log_values=log_values).log_mass
        vals = self._values(log_fn)
        if isinstance(vals, NamedArray) and vals.core_shape:
            raise AxisError("log_fn must return one number per point")
        return log_contract(vals, *self._factors_with_counts(), over=self.integration_axes)

    # --- display

    def _equation(self):
        sym = index_symbols(self.integration_axes)
        i = ",".join(sym[a] for a in self.integration_axes) or "i"
        mu = r"\mu" if not self.batch_layout.ndim else (
            r"\mu_{" + ",".join(index_symbols(self.batch_axes)[a] for a in self.batch_axes) + "}")
        return (rf"{mu} = \sum_{{{i}}} w_{{{i}}}\, \delta_{{x_{{{i}}}}}")

    def describe(self):
        rows = []
        tsym = index_symbols(self.batch_axes + self.integration_axes)
        for a, n in self.batch_layout.sizes.items():
            rows.append([f"${tsym[a]}$", display_name(a), str(n), "kept"])
        for a, n in self.integration_layout.sizes.items():
            rows.append([f"${tsym[a]}$", display_name(a), str(n), "integrated"])
        axes_html = html_table(["index", "axis", "size", ""], rows)
        pts = self.points
        pts_html = pts._repr_html_() if hasattr(pts, "_repr_html_") else describe_value(pts)
        model = section("Axes", axes_html, opened=True) + section("Points", pts_html) + section(
            "Log weight factors",
            "<br>".join(f"({format_layout(f.layout) or 'scalar'})" for f in self.log_weight_factors))
        return ObjectDescription(
            title="Discrete measure", category=self._category, equation=self._equation(),
            fields={"points": f"{self.n_points} per batch element",
                    "normalized": "yes" if self.normalized else "no",
                    "batch axes": format_layout(self.batch_layout) or "none",
                    "integration axes": format_layout(self.integration_layout)},
            model_html=model,
        )

    def __repr__(self):
        return (f"DiscreteMeasure(batch=({format_layout(self.batch_layout)}), "
                f"integration=({format_layout(self.integration_layout)}), "
                f"normalized={self.normalized})")


_tree.register(DiscreteMeasure)

type Measure = DiscreteMeasure
