"""Discretization rules: ONE distribution -> ONE weighted discrete measure.

A rule is written for ONE fully conditioned distribution and ONE key. The
framework (``ai.discretize``) maps it over the named batch axes of the
distribution and of the rule's own fields, gives every element its own key,
and checks the capabilities the rule declares in ``requires``. A rule owns
the integration axes it creates; it does not know the integrand, so its
result can be reused across integrands.
"""
from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .. import axes as _axes
from ..display import RichDisplay
from ..distributions.base import AxisPytree, ConditionalDistribution
from .measure import DiscreteMeasure

_EPS = 1e-7


class DiscretizationRule(RichDisplay, AxisPytree):
    """
    Base class of discretization rules.

    Subclasses implement ``discretize_single(p, key)``: given ONE fully
    conditioned probability distribution and ONE random key if needed,
    return ONE weighted discrete approximation to that distribution.

    requires:
        The capabilities the rule needs from the distribution
        (``"sample"``, ``"logpdf"``, ``"transport"``); checked before the
        rule runs, with an error naming the part of a composition that
        lacks one.
    stochastic:
        Whether the rule needs a key.
    """

    _describe_display = True

    _category = "Discretization rule"
    _contract_methods = ("discretize_single",)
    requires = ()
    stochastic = True

    def discretize_single(self, p, key):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement discretize_single"
        )

    #: Display name of the integration axis a rule makes when ``axis`` is not given.
    default_axis = "node"

    def _resolved(self, rng):
        """A copy whose own and inner rules' missing axes are automatic axes.

        With a concrete key the identity is a function of the rule and the
        key, so discretizing again with the same key gives the same axis.
        """
        import dataclasses as _dc

        from ..distributions.base import _key_seed

        changes = {}
        if _dc.is_dataclass(self) and "axis" in {f.name for f in _dc.fields(self)} \
                and getattr(self, "axis") is None:
            seed = _key_seed(rng, (type(self).__name__, repr(self))) if self.stochastic else None
            changes["axis"] = _axes.Axis.auto(self.default_axis, seed=seed)
        inner = getattr(self, "rule", None)
        if isinstance(inner, DiscretizationRule):
            changes["rule"] = inner._resolved(rng)
        return _dc.replace(self, **changes) if changes else self

    def describe(self):
        import dataclasses as _dc

        desc = super().describe()
        config = dict(desc.configuration)
        if config.get("axis") == "None":
            config["axis"] = f"{self.default_axis} (named automatically)"
        return _dc.replace(desc, configuration=config)

    def integration_axes(self):
        """The integration axes this rule creates."""
        axis = getattr(self, "axis", None)
        if axis is None:
            return (self.default_axis,)
        return (axis,) if isinstance(axis, (str, _axes.Axis)) else tuple(axis)

    def _check(self, p):
        for cap in self.requires:
            p._require(cap, f"{type(self).__name__} discretization")


def discretize(p, *, rule, key=None, share_over=()):
    """
    Given ONE probability distribution or a named batch of them, apply the
    rule and return their weighted numerical representations.

    The rule declares the integration axes; the result keeps the batch axes
    of ``p`` (and of the rule's own fields) as external axes. A stochastic
    rule needs ``key``; every batch element gets its own key derived from it,
    except along the axes named in ``share_over``, which share one key: the
    base randomness (uniform or Sobol coordinates) is then the same along
    them, while the physical points still differ wherever the distributions
    do.
    """
    from ..distributions.adapters import as_distribution
    from ..distributions.base import _named_keys

    p = as_distribution(p, "The distribution to discretize")
    if not isinstance(rule, DiscretizationRule):
        raise TypeError(f"rule must be a DiscretizationRule, got {type(rule).__name__}")
    if p._condition_schema().kind != "none":
        raise TypeError(
            f"{p._display_title()} has free conditions "
            f"{list(p._condition_schema().labels())}; bind them with .condition(...) "
            "before discretizing"
        )
    rule._check(p)
    if rule.stochastic and key is None:
        raise TypeError(
            f"{type(rule).__name__} is random: pass key=0 (an int seed) or a jax.random.key"
        )
    rng = ConditionalDistribution._resolve_key(key) if key is not None else jax.random.key(0)
    layout = _axes.AxisLayout.union(
        _axes.layout_of(p) or _axes.AxisLayout(), rule._ai_layout(), what="discretize"
    )
    rule = rule._resolved(rng if key is not None else None)
    shared = _axes.check_names(share_over)
    for a in shared:
        if a not in layout:
            raise _axes.AxisError(
                f"share_over names {_axes.axis_name(a)!r}, which is not an axis of the "
                f"distribution or the rule ({layout})"
            )
    keys = _named_keys(rng, layout.drop(*shared) if shared else layout)
    out = _axes.map(lambda d, r, k: r.discretize_single(d, k), p, rule, keys)
    if not isinstance(out, DiscreteMeasure):
        raise TypeError(
            f"{type(rule).__name__}.discretize_single must return a DiscreteMeasure, "
            f"got {type(out).__name__}"
        )
    return out


# ============================================================
# Monte Carlo
# ============================================================

@dataclass(eq=False)
class MonteCarlo(DiscretizationRule):
    """N independent draws with equal weights 1/N."""

    N: int = 1000
    axis: Any = None

    requires = ("sample",)

    def discretize_single(self, p, key):
        """
        Given ONE sampleable probability distribution and ONE random key,
        construct ONE equal-weight Monte Carlo measure.
        """
        points = p.sample(N=self.N, axis=self.axis, key=key)
        return DiscreteMeasure.from_samples(
            points, integration_axes=(self.axis,),
            history=(f"Monte Carlo: {self.N} draws along {self.axis!r}",),
        )

    def base_points(self, dimension, key):
        """N uniform points of the unit hypercube, as a SeedBank."""
        rng = ConditionalDistribution._resolve_key(key)
        u = jax.random.uniform(rng, (self.N, dimension), minval=_EPS, maxval=1 - _EPS)
        return SeedBank(_axes.NamedArray(u, (self._resolved(rng).axis,)), kind="unit")


# ============================================================
# Sobol
# ============================================================

def sobol_points(N, dimension):
    """The first N points of the unscrambled Sobol sequence (host-side)."""
    from scipy.stats import qmc

    if N < 1 or N & (N - 1):
        raise ValueError(
            f"Sobol needs N to be a power of two to keep its balance properties; "
            f"got N={N}. The nearest are {2 ** int(np.floor(np.log2(max(N, 1))))} "
            f"and {2 ** int(np.ceil(np.log2(max(N, 1))))}"
        )
    return qmc.Sobol(dimension, scramble=False).random(N)


@dataclass(eq=False)
class Sobol(DiscretizationRule):
    """
    N Sobol points pushed through the distribution's transport, with equal
    weights 1/N.

    N:
        A power of two.
    randomize:
        ``"shift"`` (default) adds one uniform random shift modulo 1 to every
        point (a Cranley-Patterson rotation), drawn from the key, so that the
        estimate is unbiased and the key fixes the points. ``"none"`` uses the
        deterministic points shifted by 1/(2N); the key is then ignored.

    The Sobol sequence itself is computed on the host, from N and the
    distribution's ``unit_dim``, which are static; only the shift uses the key.
    """

    N: int = 1024
    axis: Any = None
    randomize: str = "shift"

    requires = ("transport",)

    @property
    def stochastic(self):
        return self.randomize != "none"

    def __post_init__(self):
        if self.randomize not in ("shift", "none"):
            raise ValueError("randomize must be 'shift' or 'none'")
        sobol_points(self.N, 1)  # validates N

    def base_points(self, dimension, key=None):
        """The N points in the unit hypercube, as a SeedBank (axis, coordinate)."""
        u = jnp.asarray(sobol_points(self.N, dimension))
        if self.randomize == "shift":
            rng = ConditionalDistribution._resolve_key(key)
            u = (u + jax.random.uniform(rng, (dimension,))) % 1.0
        else:
            u = (u + 0.5 / self.N) % 1.0
        u = jnp.clip(u, _EPS, 1 - _EPS)
        rng = ConditionalDistribution._resolve_key(key) if key is not None else None
        return SeedBank(_axes.NamedArray(u, (self._resolved(rng).axis,)), kind="unit")

    def _check(self, p):
        if _maybe_mixture(p) is not None:
            return Stratified(rule=self)._check(p)
        return super()._check(p)

    def discretize_single(self, p, key):
        """
        Given ONE distribution with a unit-cube transport and ONE key, push N
        Sobol points through the transport and weight them equally. A mixture
        is stratified: each component gets its own points, weighted by its
        probability.
        """
        if _maybe_mixture(p) is not None:
            return Stratified(rule=self).discretize_single(p, key)
        if p.unit_dim is None:
            raise ValueError(f"{p._display_title()} declares no unit_dim")
        u = self.base_points(p.unit_dim, key)
        points = p.from_unit(u.values)
        return DiscreteMeasure.from_samples(
            points, integration_axes=(self.axis,),
            history=(f"Sobol: {self.N} points along {self.axis!r} ({self.randomize})",),
        )


# ============================================================
# Quadrature
# ============================================================

def _rule_1d(family, n):
    """Nodes and weights on (0, 1) for one dimension."""
    if family == "gauss_legendre":
        t, w = np.polynomial.legendre.leggauss(n)
        return (t + 1) / 2, w / 2
    if family == "midpoint":
        return (np.arange(n) + 0.5) / n, np.full(n, 1.0 / n)
    raise ValueError(f"Unknown quadrature family {family!r}; use 'gauss_legendre' or 'midpoint'")


@dataclass(eq=False)
class Quadrature(DiscretizationRule):
    """
    A tensor-product quadrature rule on the unit hypercube, pushed through
    the distribution's transport.

    nodes:
        Nodes per dimension.
    family:
        ``"gauss_legendre"`` or ``"midpoint"``; both have positive weights.
    axis:
        One name (the ``nodes ** unit_dim`` points flattened along it) or a
        tuple with one name per unit dimension.
    """

    nodes: int = 16
    family: str = "gauss_legendre"
    axis: Any = None

    requires = ("transport",)
    stochastic = False

    def _check(self, p):
        if _maybe_mixture(p) is not None:
            return Stratified(rule=self)._check(p)
        return super()._check(p)

    def discretize_single(self, p, key):
        """
        Given ONE distribution with a unit-cube transport, return its
        quadrature nodes and weights in physical space. A mixture is
        stratified by component.
        """
        if _maybe_mixture(p) is not None:
            return Stratified(rule=self).discretize_single(p, key)
        d = p.unit_dim
        if d is None:
            raise ValueError(f"{p._display_title()} declares no unit_dim")
        x, w = _rule_1d(self.family, self.nodes)
        grids = np.meshgrid(*([x] * d), indexing="ij")
        weights = np.prod(np.meshgrid(*([w] * d), indexing="ij"), axis=0)
        u = np.stack([g for g in grids], axis=-1)
        if self.axis is None or isinstance(self.axis, (str, _axes.Axis)):
            names = (self._resolved(None).axis,) if self.axis is None else (self.axis,)
            u = u.reshape(-1, d)
            weights = weights.reshape(-1)
        else:
            names = tuple(self.axis)
            if len(names) != d:
                raise ValueError(
                    f"Quadrature has {len(names)} axis names for {d} unit dimensions"
                )
        points = p.from_unit(_axes.NamedArray(jnp.asarray(u), names))
        return DiscreteMeasure(
            points, _axes.NamedArray(jnp.log(jnp.asarray(weights)), names), names,
            normalized=True,
            history=(f"Quadrature ({self.family}): {self.nodes} nodes per dimension, "
                     f"{d} dimensions",),
        )


# ============================================================
# Importance
# ============================================================

@dataclass(eq=False)
class Importance(DiscretizationRule):
    """
    Discretize ``proposal`` with ``rule`` and reweight by p(x) / q(x).

    The weights are not normalized; call ``normalize()`` on the result for
    the self-normalized estimator. The proposal must cover the target's
    support, and both densities must be with respect to the same reference
    measure. The integration axes are those of ``rule``.
    """

    proposal: Any = None
    rule: Any = None

    requires = ("logpdf",)

    @property
    def stochastic(self):
        return self.rule.stochastic

    def integration_axes(self):
        return self.rule.integration_axes()

    def discretize_single(self, p, key):
        """
        Given ONE target distribution and ONE random key, discretize the
        configured proposal and reweight it to approximate the target.
        """
        q = self.proposal
        mu_q = discretize(q, rule=self.rule, key=key)
        pts = mu_q.points
        out = mu_q.reweight(log_values=p.logpdf(pts) - q.logpdf(pts))
        return DiscreteMeasure(
            out.points, out.log_weights, out.integration_axes,
            history=mu_q.history + (f"Importance weights p/q against {q._display_title()}",),
        )

    def _check(self, p):
        super()._check(p)
        from ..distributions.adapters import as_distribution
        q = as_distribution(self.proposal, "The proposal")
        q._require("logpdf", "Importance discretization (the proposal)")
        self.rule._check(q)


# ============================================================
# Stratified
# ============================================================

@dataclass(eq=False)
class Stratified(DiscretizationRule):
    """
    Discretize each component of ONE mixture with ``rule`` and weight it by
    its mixture probability:

        E_p[f] = sum_k eta_k E_{p_k}[f]

    The mixture's component axis becomes an integration axis, before the
    axes of ``rule``. The choice of component is then never resampled, so the
    estimate changes smoothly with the weights. Nested mixtures are not
    stratified unless you compose rules for them.
    """

    rule: Any = None

    requires = ()

    @property
    def stochastic(self):
        return self.rule.stochastic

    def integration_axes(self):
        return ("<component axis>",) + tuple(self.rule.integration_axes())

    def _check(self, p):
        mix, _ = _mixture_of(p)
        for _, c in mix._items():
            self.rule._check(c)

    def discretize_single(self, p, key):
        """
        Given ONE mixture and ONE key, discretize every component with the
        inner rule and multiply its weights by the component's probability.
        """
        from ..distributions.algebra import _component_conditions

        mix, conds = _mixture_of(p)
        log_eta, _ = mix._log_weights(conds)
        axis = mix.axis
        if mix._homogeneous:
            comps = mix.components
            schema = comps._condition_schema()
            if schema.kind != "none":
                values = _component_conditions(comps, conds)
                args, kwargs = schema.arguments(values)
                comps = comps.condition(*args, **kwargs)
            k = key if key is not None else None
            measures = discretize(comps, rule=self.rule, key=k)
        else:
            parts = []
            for i, c in enumerate(mix.components):
                schema = c._condition_schema()
                if schema.kind != "none":
                    args, kwargs = schema.arguments(_component_conditions(c, conds))
                    c = c.condition(*args, **kwargs)
                k = jax.random.fold_in(key, i) if key is not None else None
                parts.append(discretize(c, rule=self.rule, key=k))
            measures = _axes.stack(parts, axis)
        eta = _axes.NamedArray(log_eta, (axis,))
        out = measures.reweight(log_values=eta)
        return DiscreteMeasure(
            out.points, out.log_weights, (axis,) + measures.integration_axes,
            normalized=all(m for m in [measures.normalized]),
            history=measures.history + (
                f"Stratified over {mix._K} components along {axis!r}",
            ),
        )


def _maybe_mixture(p):
    """The mixture behind ``p`` (itself or a bound mixture), or None."""
    try:
        return _mixture_of(p)[0]
    except TypeError:
        return None


def _mixture_of(p):
    """``(mixture, conditions)`` of ONE (possibly bound) mixture."""
    from ..distributions.algebra import MixtureDistribution
    from ..distributions.base import BoundConditionalDistribution

    if isinstance(p, MixtureDistribution):
        return p, ({} if p._condition_schema().kind == "mapping" else ())
    if isinstance(p, BoundConditionalDistribution) and isinstance(p.parent, MixtureDistribution):
        mix = p.parent
        values = p._parent_values(())
        values = tuple(mix._coerce_conditions(values))
        schema = mix._condition_schema()
        conds = dict(zip(schema.names, values)) if schema.kind == "mapping" else values
        return mix, conds
    raise TypeError(
        f"Stratified discretizes a mixture, got {type(p).__name__}"
    )


# ============================================================
# Seed banks
# ============================================================

class SeedBank(RichDisplay):
    """
    Reusable numerical randomness: base points that are not a measure over
    physical values.

    values:
        A NamedArray: unit-cube points (``kind="unit"``) or standard normal
        variates (``kind="normal"``), with a trailing coordinate axis.

    Passing the same bank to ``from_unit`` at every likelihood evaluation
    gives common random numbers and a deterministic approximate target.
    A bank's named axis crosses with differently named axes of the
    distribution (shared base points across hyperparameter configurations).
    """

    _describe_display = True

    _category = "Seed bank"

    def __init__(self, values, kind="unit"):
        if kind not in ("unit", "normal"):
            raise ValueError("kind must be 'unit' or 'normal'")
        self.values = values
        self.kind = kind

    @classmethod
    def uniform(cls, N, dimension, *, axis="node", key):
        rng = ConditionalDistribution._resolve_key(key)
        u = jax.random.uniform(rng, (N, dimension), minval=_EPS, maxval=1 - _EPS)
        return cls(_axes.NamedArray(u, (axis,)), "unit")

    @classmethod
    def sobol(cls, N, dimension, *, axis="node", key=None):
        return Sobol(N=N, axis=axis, randomize="none" if key is None else "shift").base_points(
            dimension, key
        )

    def tree_flatten(self):
        return (self.values,), self.kind

    @classmethod
    def tree_unflatten(cls, kind, children):
        return cls(children[0], kind)

    def _display_math(self):
        return None

    def describe(self):
        from ..display import ObjectDescription, format_layout
        v = self.values
        return ObjectDescription(
            title="SeedBank", category=self._category,
            configuration={"kind": self.kind, "coordinates": str(v.core_shape[-1] if v.core_shape else 0)},
            batch_layout=v.layout,
        )


jax.tree_util.register_pytree_node_class(SeedBank)


def numerical_product(measure, rule, key, share_over=()):
    """
    nu(dx, dy) ~ sum_ij w_i v_ij delta_(x_i, y_ij): the kernel of a product
    measure discretized by ``rule`` at every point of its discrete outer
    measure. The integration axes are the outer ones followed by the rule's.
    """
    outer = measure.outer
    if not isinstance(outer, DiscreteMeasure):
        raise TypeError(
            "A numerical product needs a discrete outer measure; discretize the "
            "outer measure first (ai.discretize(outer, rule=...)). The outer "
            "measure is not discretized silently."
        )
    if measure._condition_schema().kind != "none":
        raise TypeError("Bind the product's conditions before discretizing it")
    pts = outer.points
    kernels = _axes.map(lambda x: measure.kernel_at(x), pts)
    inner = discretize(kernels, rule=rule, key=key, share_over=share_over)
    combined = _axes.map(measure.combine, pts, inner.points)
    lw = outer.log_weights + inner.log_weights
    return DiscreteMeasure(
        combined, lw, outer.integration_axes + inner.integration_axes,
        normalized=outer.normalized and inner.normalized,
        history=outer.history + inner.history + (
            f"Product with the kernel {measure._kernel_label()}, combined by "
            f"{getattr(measure.combine, '__name__', 'combine')}",
        ),
    )


def _prod(xs):
    return prod(xs)
