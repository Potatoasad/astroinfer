"""
Composing laws: independent products and mixtures.

A mixture's components are either ONE law batched over a named component
axis (homogeneous) or a tuple of laws with the same output structure
(heterogeneous). Its weights may depend on other named axes (a mass grid,
say); the components are not copied along those axes.
"""
from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ._batch import discover
from .axes import AxisError, AxisLayout, NamedArray, check_axes, display_name, map
from .distributions import Distribution, as_distribution


# ============================================================
# Independent product
# ============================================================

class _ProductDistribution(Distribution):
    """Independent laws; one draw is a tuple of one draw from each."""

    _category = "Distribution (independent product)"
    output_type = tuple

    def __init__(self, factors):
        self.factors = tuple(factors)

    @property
    def unit_dim(self):
        dims = [f.unit_dim for f in self.factors]
        return None if any(d is None for d in dims) else int(sum(dims))

    def sample_single(self, key):
        keys = jax.random.split(key, len(self.factors))
        return tuple(f.sample_single(key=k) for f, k in zip(self.factors, keys))

    def logpdf_single(self, value):
        return sum(f.logpdf_single(v) for f, v in zip(self.factors, value))

    def from_unit_single(self, u):
        if self.unit_dim is None:
            raise NotImplementedError("A factor of this product has no transport")
        out, i = [], 0
        for f in self.factors:
            out.append(f.from_unit_single(u[i:i + f.unit_dim]))
            i += f.unit_dim
        return tuple(out)

    def _display_title(self):
        return "Independent product"

    def _display_math(self):
        return r"p(x_1, \ldots) = \prod_j p_j(x_j)"

    def _display_model(self):
        from .display import section

        return "".join(section(f"Factor {j + 1}", f._repr_html_()) for j, f in enumerate(self.factors))


def product(*factors) -> Distribution:
    """The independent product of laws; draws are tuples."""
    if not factors:
        raise ValueError("product needs at least one law")
    return _ProductDistribution(as_distribution(f) for f in factors)


# ============================================================
# Mixtures
# ============================================================

class MixtureDistribution[T](Distribution):
    """``p(x) = Σ_k w_k p_k(x)``: components over a named component axis."""

    _category = "Mixture"

    def __init__(self, components, log_weights, component_axis):
        axis = check_axes(component_axis)[0]
        if isinstance(components, (tuple, list)):
            components = tuple(as_distribution(c) for c in components)
            homogeneous = False
            K = len(components)
        else:
            components = as_distribution(components)
            lay = components.batch_layout
            if axis not in lay:
                raise AxisError(
                    f"The components have batch axes {lay} without the component axis "
                    f"{axis!r}; name it with with_axes"
                )
            homogeneous = True
            K = lay.size(axis)
        if not isinstance(log_weights, NamedArray) or axis not in log_weights.axes:
            raise AxisError(f"log_weights must be a NamedArray with the axis {axis!r}")
        if log_weights.core_shape:
            raise AxisError("Mixture weights have no intrinsic dimensions")
        if log_weights.sizes[axis] != K:
            raise AxisError(f"{log_weights.sizes[axis]} weights for {K} components")
        self.components = components
        self.log_weights = log_weights
        self.component_axis = axis
        self.homogeneous = homogeneous

    def _ai_renamed(self, mapping):
        new = mapping.get(self.component_axis, self.component_axis)
        if new == self.component_axis:
            return self
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        obj.__dict__["component_axis"] = new
        return obj

    @property
    def output_type(self):
        c = self.components if self.homogeneous else self.components[0]
        return c.output_type

    @property
    def n_components(self) -> int:
        return self.log_weights.sizes[self.component_axis]

    def _ai_batch_layout(self):
        lay = AxisLayout.union(discover(self.components), self.log_weights.layout,
                               what="mixture")
        return lay.drop(self.component_axis)

    def _event_rank(self):
        c = self.components if self.homogeneous else self.components[0]
        return c._event_rank()

    def _log_weight_values(self):
        """The log weights of ONE mixture as a plain (K,) array."""
        lw = self.log_weights
        if lw.axes != (self.component_axis,):
            raise AxisError("Mixture weights still have batch axes; use the batched methods")
        return lw.values

    def _component_list(self):
        """The components of ONE mixture as a list of single laws."""
        if not self.homogeneous:
            return list(self.components)
        from ._batch import is_named

        def take(k):
            def one(x):
                if isinstance(x, NamedArray) and self.component_axis in x.axes:
                    return x.isel(**{self.component_axis: k})
                return x
            return jax.tree_util.tree_map(one, self.components, is_leaf=is_named)

        return [take(k) for k in range(self.n_components)]

    def _take(self, index):
        """The component at a (traced) index, for ONE mixture."""
        from ._batch import is_named

        axis = self.component_axis

        def one(x):
            if isinstance(x, NamedArray) and axis in x.axes:
                pos = x.axes.index(axis)
                v = jnp.take(x.values, index, axis=pos)
                rest = x.axes[:pos] + x.axes[pos + 1:]
                return NamedArray(v, rest) if rest else v
            return x

        return jax.tree_util.tree_map(one, self.components, is_leaf=is_named)

    def component_logpdfs(self, value):
        """``log p_k(value)`` for every component of ONE mixture, (K,)."""
        if self.homogeneous:
            out = map(lambda c: c.logpdf_single(value), self.components)
            if isinstance(out, NamedArray):
                return out.transpose(self.component_axis).values if out.axes != (self.component_axis,) else out.values
            return out
        return jnp.stack([c.logpdf_single(value) for c in self.components])

    def logpdf_single(self, value):
        lw = self._log_weight_values()
        lp = self.component_logpdfs(value)
        terms = jnp.where(lw == -jnp.inf, -jnp.inf, lw + jnp.where(lw == -jnp.inf, 0.0, lp))
        return jax.scipy.special.logsumexp(terms)

    def sample_single(self, key):
        k1, k2 = jax.random.split(key)
        idx = jax.random.categorical(k1, self._log_weight_values())
        if self.homogeneous:
            return self._take(idx).sample_single(key=k2)
        branches = [lambda k, c=c: c.sample_single(key=k) for c in self.components]
        return jax.lax.switch(idx, branches, k2)

    def leaf_supports(self):
        c = self.components if self.homogeneous else self.components[0]
        fn = getattr(c, "leaf_supports", None)
        return fn() if fn else None

    def _display_title(self):
        return f"Mixture of {self.n_components} components"

    def _display_math(self):
        x = self._out_tex()
        return rf"p\!\left({x}\right)=\sum_k w_k\,p_k\!\left({x}\right)"

    def _display_model(self):
        from ._law_display import fmt
        from .display import format_layout, math_block, section

        lw = self.log_weights
        w = r"w_k = " + (fmt(jnp.exp(lw.values)) if not lw.axes[1:] and lw.axes == (self.component_axis,)
                         else r"\mathrm{weights}\ (" + format_layout(lw.layout).replace("_", r"\_") + ")")
        html = math_block([w])
        if self.homogeneous:
            html += section(f"Components (one law along '{self.component_axis}')",
                            self.components._repr_html_(), opened=True)
        else:
            for k, c in enumerate(self.components):
                html += section(f"Component {k + 1}", c._repr_html_())
        return html


def _as_log_weights(weights, logits, axis, K):
    if (weights is None) == (logits is None):
        raise TypeError("Pass exactly one of weights= and logits=")
    raw = weights if logits is None else logits
    if isinstance(raw, NamedArray):
        if axis not in raw.axes:
            raise AxisError(f"The weights need the component axis {axis!r}; they have {raw.axes}")
        named = raw
    else:
        arr = jnp.asarray(raw)
        if arr.ndim != 1:
            raise AxisError(
                f"Weights of shape {arr.shape} have batch dimensions; give a NamedArray with "
                f"the component axis {axis!r} and named batch axes"
            )
        named = NamedArray(arr, (axis,))
    if named.sizes[axis] != K:
        raise AxisError(f"{named.sizes[axis]} weights for {K} components")
    if logits is None:
        v = named.values
        if not isinstance(v, jax.core.Tracer):
            arr = np.asarray(v)
            if np.any(arr < 0) or not np.all(np.isfinite(arr)):
                raise ValueError("Mixture weights must be finite and nonnegative")
            total = arr.sum(axis=named.axes.index(axis))
            if np.any(total <= 0):
                raise ValueError("Mixture weights must have a positive sum")
        logs = NamedArray(jnp.log(v), named.axes)
    else:
        logs = named
    return logs - logs.logsumexp(axis, keepdims=True)


def mixture(components, *, weights=None, logits=None, axis="component") -> MixtureDistribution:
    """
    A mixture of ONE law batched over the axis ``axis``, or of a sequence of
    laws with the same output. Exactly one of ``weights`` (nonnegative, any
    positive sum) and ``logits`` is given; a NamedArray may add batch axes.
    """
    axis = check_axes(axis)[0]
    if isinstance(components, Sequence) and not isinstance(components, str):
        comps = tuple(as_distribution(c) for c in components)
        types = {c.output_type for c in comps}
        if len(types) > 1:
            raise TypeError(f"Mixture components have different output types {types}")
        K = len(comps)
    else:
        comps = as_distribution(components)
        lay = comps.batch_layout
        if axis not in lay:
            raise AxisError(
                f"The components' batch axes {lay} do not include {display_name(axis)!r}; "
                "name the component axis with with_axes(law, (..., 'component'))"
            )
        K = lay.size(axis)
    return MixtureDistribution(comps, _as_log_weights(weights, logits, axis, K), axis)
