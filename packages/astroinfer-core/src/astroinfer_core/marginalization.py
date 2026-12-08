"""
Marginalization: the integral of a nonnegative function against a measure,
and the normalized conditional law it defines.

    Z = ∫ f(x) μ(dx),        p(dx) = f(x) μ(dx) / Z
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from . import _tree
from ._batch import discover
from ._random import as_key, keys_for
from .axes import AxisLayout, NamedArray, map
from .display import RichDisplay


@dataclass(frozen=True)
class Marginal[T](RichDisplay):
    """The log integral ``log_value``, the normalized conditional law
    ``posterior`` and a Boolean ``valid`` per batch element."""

    log_value: Any
    posterior: Any
    valid: Any

    _category = "Marginal"
    _describe_display = True

    def _ai_batch_layout(self):
        return discover(self.log_value)

    def describe(self):
        from .display import ObjectDescription, describe_value

        return ObjectDescription(
            title="Marginal", category="Marginal",
            equation=r"Z=\int f(x)\,\mu(dx),\quad p(dx)=f(x)\,\mu(dx)/Z",
            fields={"log_value": describe_value(self.log_value),
                    "posterior": describe_value(self.posterior),
                    "valid": describe_value(self.valid)},
        )


jax.tree_util.register_pytree_node(
    Marginal,
    lambda m: ((m.log_value, m.posterior, m.valid), None),
    lambda _, c: Marginal(*c),
)


class MarginalizationRule(RichDisplay):
    """
    How to integrate ONE log function against ONE measure exactly (or by a
    rule-specific approximation that the rule documents).

    A rule implements ``marginalize_single`` (integral and conditional law)
    and may override ``log_integral_single`` to skip the conditional law.
    """

    _category = "Marginalization rule"
    _describe_display = True
    _ai_pytree = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _tree.register(cls)

    def _ai_batch_layout(self):
        return discover(_tree.flatten_object(self)[0])

    @property
    def stochastic(self) -> bool:
        return False

    def marginalize_single(self, log_fn, measure, *, key=None) -> Marginal:
        raise NotImplementedError(f"{type(self).__name__} does not return a conditional law")

    def log_integral_single(self, log_fn, measure, *, key=None):
        m = self.marginalize_single(log_fn, measure, key=key)
        return jnp.where(m.valid, m.log_value, jnp.where(jnp.isnan(m.log_value), jnp.nan, m.log_value))

    def describe(self):
        from .display import ObjectDescription, dataclass_configuration

        return ObjectDescription(title=type(self).__name__, category=self._category,
                                 fields=dataclass_configuration(self))


@dataclass(frozen=True)
class LogDensity[T]:
    """``x -> log p(x)`` for ONE law, keeping the law for analytic rules."""

    distribution: Any

    def __call__(self, value):
        return self.distribution.logpdf_single(value)


jax.tree_util.register_pytree_node(
    LogDensity, lambda d: ((d.distribution,), None), lambda _, c: LogDensity(c[0]))


def log_density(distribution) -> LogDensity:
    from .distributions import as_distribution

    return LogDensity(as_distribution(distribution))


def _discrete_marginal(log_fn, measure):
    """Evidence and normalized posterior of a discrete measure reweighted by
    ``exp(log_fn)``, with every external axis kept."""
    rw = measure.reweight(log_fn)
    log_z = rw.log_mass
    valid = jnp.isfinite(log_z.values if isinstance(log_z, NamedArray) else log_z)
    posterior = rw._normalized_unchecked()
    if isinstance(log_z, NamedArray):
        valid = NamedArray(valid, log_z.axes)
    return Marginal(log_z, posterior, valid)


def _map_rule(method, rule, log_fn, law, key):
    """Call ``rule.method(log_fn, ONE law, key=...)`` over the law's batch."""
    lay = AxisLayout.union(law.batch_layout, rule._ai_batch_layout())
    if rule.stochastic:
        keys = keys_for(as_key(key), lay)
        return map(lambda r, d, k: getattr(r, method)(log_fn, d, key=k), rule, law, keys)
    return map(lambda r, d: getattr(r, method)(log_fn, d, key=None), rule, law)


def marginalize(log_fn, *, over, rule=None, key=None) -> Marginal:
    """
    ``Z = ∫ exp(log_fn(x)) μ(dx)`` and the conditional law ``exp(log_fn) μ / Z``
    for every batch element of ``over``.

    ``over`` is a discrete measure (no rule), or a law with a discretization
    rule (the conditional law is then on the nodes) or a marginalization rule.
    """
    from .discretization import DiscretizationRule, discretize
    from .distributions import as_distribution
    from .measures import DiscreteMeasure

    if isinstance(over, DiscreteMeasure):
        if rule is not None:
            raise TypeError("A discrete measure is already discretized; pass no rule")
        return _discrete_marginal(log_fn, over)
    law = as_distribution(over)
    if isinstance(rule, MarginalizationRule):
        return _map_rule("marginalize_single", rule, log_fn, law, key)
    if isinstance(rule, DiscretizationRule):
        return _discrete_marginal(log_fn, discretize(law, rule=rule, key=key))
    raise TypeError("marginalize over a law needs rule= (a discretization or marginalization rule)")


def log_overlap(p, q, *, rule=None, key=None):
    """``log ∫ p(x) q(dx)`` with ``p`` a law (density) and ``q`` a law or a
    discrete measure, mapped over both batch layouts."""
    from .discretization import DiscretizationRule, discretize
    from .distributions import as_distribution
    from .measures import DiscreteMeasure

    p = as_distribution(p)
    if isinstance(q, DiscreteMeasure):
        if rule is not None:
            raise TypeError("A discrete measure needs no rule")
        return map(lambda pp, qq: qq.log_integrate(LogDensity(pp)), p, q)
    q = as_distribution(q)
    if isinstance(rule, MarginalizationRule):
        lay = AxisLayout.union(p.batch_layout, q.batch_layout, rule._ai_batch_layout())
        if rule.stochastic:
            keys = keys_for(as_key(key), lay)
            return map(lambda r, pp, qq, k: r.log_integral_single(LogDensity(pp), qq, key=k),
                       rule, p, q, keys)
        return map(lambda r, pp, qq: r.log_integral_single(LogDensity(pp), qq), rule, p, q)
    if isinstance(rule, DiscretizationRule):
        mu = discretize(q, rule=rule, key=key)
        return map(lambda pp, mm: mm.log_integrate(LogDensity(pp)), p, mu)
    raise TypeError("log_overlap of two laws needs rule=")


class MixtureOverlap(MarginalizationRule):
    """Integrate a log density against a mixture (or a mixture's density
    against a measure) component by component with ``component_rule``."""

    def __init__(self, component_rule):
        self.component_rule = component_rule

    @property
    def stochastic(self):
        return self.component_rule.stochastic

    @staticmethod
    def _parts(law):
        from .algebra import MixtureDistribution

        if isinstance(law, MixtureDistribution):
            return law._component_list(), law._log_weight_values()
        return [law], jnp.zeros((1,))

    def _pairs(self, log_fn, measure):
        if not isinstance(log_fn, LogDensity):
            raise TypeError("MixtureOverlap needs log_fn=ai.log_density(law)")
        ps, lwp = self._parts(log_fn.distribution)
        qs, lwq = self._parts(measure)
        return ps, lwp, qs, lwq

    def log_integral_single(self, log_fn, measure, *, key=None):
        ps, lwp, qs, lwq = self._pairs(log_fn, measure)
        terms = []
        for i, pc in enumerate(ps):
            for j, qc in enumerate(qs):
                lo = self.component_rule.log_integral_single(LogDensity(pc), qc, key=key)
                w = lwp[i] + lwq[j]
                terms.append(jnp.where(w == -jnp.inf, -jnp.inf, w + lo))
        return jax.scipy.special.logsumexp(jnp.stack(terms))

    def marginalize_single(self, log_fn, measure, *, key=None):
        from .algebra import MixtureDistribution

        ps, lwp, qs, lwq = self._pairs(log_fn, measure)
        logs, posts = [], []
        for i, pc in enumerate(ps):
            for j, qc in enumerate(qs):
                m = self.component_rule.marginalize_single(LogDensity(pc), qc, key=key)
                w = lwp[i] + lwq[j]
                logs.append(jnp.where(w == -jnp.inf, -jnp.inf, w + m.log_value))
                posts.append(m.posterior)
        logs = jnp.stack(logs)
        log_z = jax.scipy.special.logsumexp(logs)
        weights = NamedArray(jnp.where(jnp.isfinite(log_z), logs - log_z, jnp.nan), ("component",))
        return Marginal(log_z, _mixture_of(posts, weights), jnp.isfinite(log_z))


def _mixture_of(posts, weights):
    """A mixture of normalized laws, or of normalized discrete measures (a
    measure over the pairs and their nodes)."""
    from ._batch import stack_objects
    from .algebra import MixtureDistribution
    from .discretization import _pad_parts
    from .distributions import Distribution
    from .measures import DiscreteMeasure

    if all(isinstance(p, DiscreteMeasure) for p in posts):
        parts = _pad_parts(list(posts))
        m = stack_objects(parts, "component")
        return DiscreteMeasure(m.points, tuple(m.factors) + (weights,),
                               ("component",) + parts[0].integration_axes, normalized=True)
    if all(isinstance(p, Distribution) for p in posts):
        return MixtureDistribution(tuple(posts), weights, "component")
    raise TypeError(
        "MixtureOverlap: the component rule returned conditional laws that cannot be combined "
        "into one mixture (mixed laws and measures)"
    )
