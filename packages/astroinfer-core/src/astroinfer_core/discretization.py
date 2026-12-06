"""
Discretization: from ONE probability law to ONE discrete measure.

``discretize`` maps a rule over the batch axes of a law (and of the rule).
Mixtures take a structure-aware path: each component is discretized once,
with its own nodes, and the mixture weights become a weight factor, so the
component nodes are not copied along axes on which only the weights depend.

    MonteCarlo, Sobol   a total budget N, split into per-component quotas
                        floor(N/K) (+1 for the first N mod K components)
    Stratified(rule)    ``rule`` in full for every component
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from . import _tree
from ._batch import discover, leaf_axes, stack_objects
from ._random import as_key, keys_for
from .axes import AxisError, AxisLayout, NamedArray, check_axes, display_name, free_name, map, rename_axes
from .display import ObjectDescription, RichDisplay, dataclass_configuration
from .measures import DiscreteMeasure


class DiscretizationRule(RichDisplay):
    """Given ONE probability law, return ONE discrete approximation of it."""

    _category = "Discretization rule"
    _describe_display = True
    _ai_pytree = True
    _axis_fields: tuple = ("axis",)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _tree.register(cls)

    def _ai_batch_layout(self) -> AxisLayout:
        return discover(_tree.flatten_object(self)[0])

    @property
    def stochastic(self) -> bool:
        return False

    def discretize_single(self, distribution, *, key=None) -> DiscreteMeasure:
        raise NotImplementedError(f"{type(self).__name__} does not implement discretize_single")

    def _resolved(self, taken):
        """This rule with default axis names that clash with ``taken``
        replaced by free names; an explicit clashing name raises."""
        if not dataclasses.is_dataclass(self):
            return self
        changes = {}
        defaults = {f.name: f.default for f in dataclasses.fields(self)}
        for name in self._axis_fields:
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            names = (value,) if isinstance(value, str) else tuple(value)
            new = []
            for a in names:
                if a in taken:
                    if value != defaults.get(name):
                        raise AxisError(
                            f"{type(self).__name__}: the axis {a!r} already exists "
                            f"({sorted(map_names(taken))}); choose another name"
                        )
                    a = free_name(a, set(taken) | set(new))
                new.append(a)
            changed = new[0] if isinstance(value, str) else tuple(new)
            if changed != value:
                changes[name] = changed
        return dataclasses.replace(self, **changes) if changes else self

    def _created_axes(self):
        out = []
        for name in self._axis_fields:
            v = getattr(self, name, None)
            if v is None:
                continue
            out += [v] if isinstance(v, str) else list(v)
        return tuple(out)

    def describe(self):
        return ObjectDescription(title=type(self).__name__, category=self._category,
                                 fields=dataclass_configuration(self))


def map_names(names):
    return [display_name(a) for a in names]


def _mixture_type():
    from .algebra import MixtureDistribution

    return MixtureDistribution


def _lift(d):
    """A typed law with a mixture field, as a mixture of copies of the typed
    law (one per component of that field); otherwise None."""
    from .distributions import _StructuredDistribution

    if not isinstance(d, _StructuredDistribution):
        return None
    Mix = _mixture_type()
    for name, law in d.laws.items():
        if not isinstance(law, Mix):
            inner = _lift(law)
            if inner is None:
                continue
            law = inner
        def copy(field_law, name=name):
            obj = object.__new__(type(d))
            obj.__dict__.update(d.__dict__)
            obj.__dict__["laws"] = {**d.laws, name: field_law}
            return obj
        if law.homogeneous:
            comps = copy(law.components)
        else:
            comps = tuple(copy(c) for c in law.components)
        return Mix(comps, law.log_weights, law.component_axis)
    return None


def _as_mixture(d):
    """``d`` if it is a mixture, its lifted form if a field is one, else None."""
    if isinstance(d, _mixture_type()):
        return d
    return _lift(d)


def discretize(distribution, *, rule, key=None, share_over=()) -> DiscreteMeasure:
    """
    Apply ``rule`` to every law in the batch of ``distribution``.

    A random rule needs ``key``; every batch element gets its own key, except
    along ``share_over``, whose elements share one: the base random numbers
    are then common, while the physical points still follow each law.
    """
    from .distributions import as_distribution

    d = as_distribution(distribution)
    if not isinstance(rule, DiscretizationRule):
        raise TypeError(f"rule must be a DiscretizationRule, got {type(rule).__name__}")
    if rule.stochastic and key is None:
        raise TypeError(f"{type(rule).__name__} is random: pass key=0 (an int seed) or a jax.random.key")
    lay = AxisLayout.union(d.batch_layout, rule._ai_batch_layout(), what="discretize")
    taken = set(lay.names) | leaf_axes(d)
    rule = rule._resolved(taken)
    shared = check_axes(share_over)
    for a in shared:
        if a not in lay:
            raise AxisError(f"share_over names {display_name(a)!r}, which is not a batch axis {lay}")
    mix = _as_mixture(d) if getattr(rule, "_handles_mixtures", False) else None
    if mix is not None:
        return _mixture_measure(mix, rule, key, shared)
    if rule.stochastic:
        keys = keys_for(as_key(key), lay, shared)
        return map(lambda dd, rr, kk: rr.discretize_single(dd, key=kk), d, rule, keys)
    return map(lambda dd, rr: rr.discretize_single(dd, key=None), d, rule)


# ============================================================
# Mixtures
# ============================================================

def _quotas(N, K):
    if N < K:
        raise ValueError(f"A budget of N={N} points cannot cover {K} mixture components")
    return [N // K + (1 if k < N % K else 0) for k in range(K)]


def _component_rule(rule):
    """The rule for each component and the quotas, if any."""
    if isinstance(rule, Stratified):
        return rule, None
    return rule, True


def _mixture_measure(mix, rule, key, shared):
    """The measure of a (possibly batched) mixture: the components'
    measures along the component axis, times the mixture weights."""
    K = mix.n_components
    axis = mix.component_axis
    inner, use_quotas = _component_rule(rule)
    quotas = None
    if use_quotas:
        quotas = _quotas(rule.N, K)
        inner = dataclasses.replace(rule, N=max(quotas))
    if mix.homogeneous:
        comps = mix.components
        lay = AxisLayout.union(comps.batch_layout, inner._ai_batch_layout())
        inner = inner._resolved(set(lay.names) | leaf_axes(comps))
        if inner.stochastic:
            keys = keys_for(as_key(key), lay, shared)
            m = map(lambda c, rr, kk: rr.discretize_single(c, key=kk), comps, inner, keys)
        else:
            m = map(lambda c, rr: rr.discretize_single(c, key=None), comps, inner)
    else:
        parts = []
        base = as_key(key) if inner.stochastic else None
        for k, c in enumerate(mix.components):
            kk = jax.random.fold_in(base, k) if base is not None else None
            part = discretize(c, rule=inner, key=kk, share_over=tuple(a for a in shared if a in c.batch_layout))
            if axis in leaf_axes(part):
                part = rename_axes(part, {axis: free_name(axis, leaf_axes(part) | {axis})})
            parts.append(part)
        parts = _pad_parts(parts)
        m = stack_objects(parts, axis)
        m = m._replace(integration_axes=parts[0].integration_axes)
    factors = list(m.factors)
    node_axes = m.integration_axes
    if quotas is not None and len(set(quotas)) > 1:
        n_max = max(quotas)
        node = node_axes[-1]
        i = np.arange(n_max)[None, :]
        q = np.asarray(quotas)[:, None]
        corr = np.where(i < q, np.log(n_max) - np.log(q), -np.inf)
        factors.append(NamedArray(jnp.asarray(corr), (axis, node)))
    factors.append(mix.log_weights)
    return DiscreteMeasure(m.points, tuple(factors), (axis,) + tuple(node_axes),
                           normalized=m.normalized)


def _pad_parts(parts):
    """Measures with the same integration axes and sizes, by adding missing
    axes as one point plus zero-weight copies, and padding shorter axes with
    zero-weight copies of the last point."""
    from ._batch import is_named

    names, sizes = [], {}
    for p in parts:
        for a, n in p.integration_layout.sizes.items():
            if a not in sizes:
                names.append(a)
            sizes[a] = max(n, sizes.get(a, 0))
    out = []
    for p in parts:
        lay = p.integration_layout
        factors = list(p.factors)
        for a in names:
            N = sizes[a]
            n = lay.size(a) if a in lay else 0
            if n == N:
                continue
            mask = np.full(N, -np.inf)
            mask[: max(n, 1)] = 0.0
            if n:
                def pad(x, a=a, extra=N - n):
                    if isinstance(x, NamedArray) and a in x.axes:
                        pos = x.axes.index(a)
                        widths = [(0, 0)] * x.ndim
                        widths[pos] = (0, extra)
                        return NamedArray(jnp.pad(x.values, widths, mode="edge"), x.axes)
                    return x
                p = p._replace(points=jax.tree_util.tree_map(pad, p.points, is_leaf=is_named))
                factors = [pad(f) if isinstance(f, NamedArray) else f for f in factors]
            factors.append(NamedArray(jnp.asarray(mask), (a,)))
        out.append(DiscreteMeasure(p.points, tuple(factors), tuple(names), normalized=p.normalized))
    return out


def _single_mixture(rule, mix, key):
    """``rule.discretize_single`` for ONE mixture (nested mixtures)."""
    return _mixture_measure(mix, rule, key, ())


# ============================================================
# Unit-cube points
# ============================================================

@lru_cache(maxsize=64)
def _sobol(N, dim):
    from scipy.stats import qmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pts = qmc.Sobol(d=dim, scramble=False).random(N)
    return np.asarray(pts)


def _open_unit(u):
    eps = jnp.finfo(u.dtype).eps
    return jnp.clip(u, eps, 1.0 - eps)


def _uniform_measure(d, u, axes, log_w, normalized=True):
    """Transport the unit points ``u`` (NamedArray over ``axes`` + (dim,))."""
    pts = d.from_unit(u)
    return DiscreteMeasure(pts, log_w, axes, normalized=normalized)


def _needs_transport(rule, d):
    if d.unit_dim is None:
        extra = ""
        if isinstance(d, _mixture_type()):
            extra = " A mixture has no joint transport; keep stratify=True or use Stratified(...)."
        raise NotImplementedError(
            f"{type(rule).__name__} needs a transport from uniforms, which "
            f"{d._display_title()} does not have (unit_dim is None).{extra}"
        )
    return d.unit_dim


# ============================================================
# Rules
# ============================================================

@dataclass(frozen=True)
class MonteCarlo(DiscretizationRule):
    """N independent draws with weights 1/N (a total budget for mixtures)."""

    N: int
    axis: str = "node"
    stratify: bool = True

    @property
    def stochastic(self):
        return True

    @property
    def _handles_mixtures(self):
        return self.stratify

    def discretize_single(self, distribution, *, key=None):
        mix = _as_mixture(distribution) if self.stratify else None
        if mix is not None:
            return _single_mixture(self, mix, key)
        pts = distribution.sample(key=key, N=self.N, axis=self.axis)
        return DiscreteMeasure(pts, jnp.asarray(-np.log(self.N)), (self.axis,), normalized=True)


@dataclass(frozen=True)
class Sobol(DiscretizationRule):
    """N Sobol points in the unit cube, transported; weights 1/N. With
    ``randomize`` the points are shifted by one uniform vector (mod 1);
    without it they are offset by 1/(2N). Powers of two keep the balance."""

    N: int
    axis: str = "node"
    randomize: bool = True
    stratify: bool = True

    @property
    def stochastic(self):
        return bool(self.randomize)

    @property
    def _handles_mixtures(self):
        return self.stratify

    def discretize_single(self, distribution, *, key=None):
        d = distribution
        mix = _as_mixture(d) if self.stratify else None
        if mix is not None:
            return _single_mixture(self, mix, key)
        dim = _needs_transport(self, d)
        base = jnp.asarray(_sobol(int(self.N), int(dim)))
        if self.randomize:
            shift = jax.random.uniform(key, (dim,), dtype=base.dtype)
            u = jnp.mod(base + shift, 1.0)
        else:
            u = jnp.mod(base + 0.5 / self.N, 1.0)
        u = NamedArray(_open_unit(u), (self.axis,))
        return _uniform_measure(d, u, (self.axis,), jnp.asarray(-np.log(self.N)))


def _rule_1d(family, n):
    if family == "gauss_legendre":
        x, w = np.polynomial.legendre.leggauss(n)
        return (x + 1) / 2, w / 2
    if family == "midpoint":
        return (np.arange(n) + 0.5) / n, np.full(n, 1.0 / n)
    raise ValueError(f"Unknown quadrature family {family!r}")


@dataclass(frozen=True)
class Quadrature(DiscretizationRule):
    """
    Tensor-product quadrature with ``nodes`` per independent dimension.

    ``gauss_legendre`` and ``midpoint`` work in the unit cube through the
    law's transport; ``matched`` uses rules matched to the law's family
    (Gauss-Hermite for Normal, Gauss-Legendre for Uniform). ``axes`` names
    one axis for all nodes, or one axis per dimension (factorized weights).
    """

    nodes: Any
    family: Literal["gauss_legendre", "midpoint", "matched"] = "gauss_legendre"
    axes: Any = "node"
    _axis_fields = ("axes",)

    @property
    def stochastic(self):
        return False

    def _counts(self, dim):
        n = self.nodes
        counts = (int(n),) * dim if isinstance(n, (int, np.integer)) else tuple(int(k) for k in n)
        if len(counts) != dim:
            raise ValueError(f"{len(counts)} node counts for {dim} dimensions")
        return counts

    def discretize_single(self, distribution, *, key=None):
        d = distribution
        if isinstance(d, _mixture_type()):
            raise NotImplementedError(
                "Quadrature does not transport a mixture; use Stratified(Quadrature(...)) "
                "for nodes in every component"
            )
        if self.family == "matched":
            fn = getattr(d, "matched_quadrature", None)
            if fn is None:
                raise NotImplementedError(
                    f"No matched quadrature for {d._display_title()}; use "
                    "family='gauss_legendre' through its transport"
                )
            m = fn(self.nodes)
            return _pack_axes(m, self.axes)
        dim = _needs_transport(self, d)
        counts = self._counts(dim)
        total = int(np.prod(counts))
        if total > 50_000_000:
            raise ValueError(f"{counts} nodes make a tensor grid of {total} points")
        rules = [_rule_1d(self.family, n) for n in counts]
        if isinstance(self.axes, str):
            grids = np.meshgrid(*[r[0] for r in rules], indexing="ij")
            u = np.stack([g.reshape(-1) for g in grids], axis=-1)
            wg = np.meshgrid(*[r[1] for r in rules], indexing="ij")
            w = np.prod(np.stack([g.reshape(-1) for g in wg]), axis=0)
            U = NamedArray(_open_unit(jnp.asarray(u)), (self.axes,))
            return _uniform_measure(d, U, (self.axes,), NamedArray(jnp.log(jnp.asarray(w)), (self.axes,)))
        names = check_axes(self.axes)
        if len(names) != dim:
            raise ValueError(f"{len(names)} axis names for {dim} dimensions")
        grids = np.meshgrid(*[r[0] for r in rules], indexing="ij")
        u = np.stack(grids, axis=-1)
        U = NamedArray(_open_unit(jnp.asarray(u)), names)
        factors = tuple(NamedArray(jnp.log(jnp.asarray(r[1])), (a,)) for a, r in zip(names, rules))
        return _uniform_measure(d, U, names, factors)


def _pack_axes(m, axes):
    """A matched-rule measure with its node axes merged into ``axes``."""
    if isinstance(axes, str):
        if m.integration_axes == (axes,):
            return m
        return _merge_axes(m, axes)
    names = check_axes(axes)
    if len(names) != len(m.integration_axes):
        return _merge_axes(m, names[0]) if len(names) == 1 else _raise_axes(m, names)
    return rename_axes(m, dict(zip(m.integration_axes, names)))._replace(integration_axes=names)


def _raise_axes(m, names):
    raise ValueError(f"{len(names)} axis names for {len(m.integration_axes)} matched dimensions")


def _merge_axes(m, axis):
    """Merge every integration axis of ``m`` into one axis ``axis``."""
    from ._batch import broadcast_named, is_named

    lay = m.integration_layout
    olds = m.integration_axes

    def merge(x):
        if isinstance(x, NamedArray) and set(x.axes) & set(olds):
            y = broadcast_named(x, AxisLayout.union(lay, x.layout))
            return y.stack_axes(olds, axis)
        return x

    pts = jax.tree_util.tree_map(merge, m.points, is_leaf=is_named)
    fs = m._factors_with_counts()
    total = sum((f for f in fs[1:]), fs[0]) if fs else jnp.zeros(())
    w = merge(total) if isinstance(total, NamedArray) else total
    return DiscreteMeasure(pts, w, (axis,), normalized=m.normalized)


@dataclass(frozen=True)
class Importance(DiscretizationRule):
    """Nodes of the proposal ``q`` (from ``rule``), reweighted by p/q."""

    proposal: Any
    rule: Any

    _axis_fields = ()

    @property
    def stochastic(self):
        return self.rule.stochastic

    def _resolved(self, taken):
        return dataclasses.replace(self, rule=self.rule._resolved(taken))

    def discretize_single(self, distribution, *, key=None):
        from .distributions import as_distribution

        q = as_distribution(self.proposal)
        mq = self.rule.discretize_single(q, key=key)
        p = distribution
        return mq.reweight(lambda x: p.logpdf_single(x) - q.logpdf_single(x))


@dataclass(frozen=True)
class Stratified(DiscretizationRule):
    """``rule`` applied in full to every mixture component; weights are the
    component probabilities times the component weights."""

    rule: Any

    _axis_fields = ()
    _handles_mixtures = True

    @property
    def stochastic(self):
        return self.rule.stochastic

    def _resolved(self, taken):
        return dataclasses.replace(self, rule=self.rule._resolved(taken))

    def discretize_single(self, distribution, *, key=None):
        mix = _as_mixture(distribution)
        if mix is not None:
            return _single_mixture(self, mix, key)
        return self.rule.discretize_single(distribution, key=key)
