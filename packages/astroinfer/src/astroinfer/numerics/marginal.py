"""Marginalization: integrals that use the integrand.

    Z = integral exp(g(x)) mu(dx),   posterior(dx) = exp(g(x)) mu(dx) / Z

A ``MarginalizationRule`` receives ONE log integrand and ONE measure and
returns ONE ``Marginal``: the log integral and, when it can, the normalized
tilted measure (the posterior). ``ai.marginalize`` maps a rule over the batch
axes of the measure, of the rule and of a ``LogDensity`` integrand. A
discrete measure, or a distribution with a discretization rule, needs no
marginalization rule: the posterior is the reweighted, normalized measure.
"""
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular

from .. import axes as _axes
from ..display import RichDisplay
from ..distributions.base import AxisPytree, ConditionalDistribution
from .measure import DiscreteMeasure


# ============================================================
# Results
# ============================================================

def _named(x):
    return x if isinstance(x, _axes.NamedArray) else _axes.NamedArray(jnp.asarray(x), ())


@dataclass(eq=False)
class Marginal(RichDisplay, AxisPytree):
    """
    The result of a marginalization.

    log_value:
        log Z, a NamedArray over the external batch axes.
    posterior:
        The normalized tilted measure exp(g) mu / Z (a distribution or a
        DiscreteMeasure), or None when the rule does not give it.
    valid:
        Whether log Z is finite, per batch element. An invalid element has
        no posterior; its posterior parameters are NaN. The structure of the
        result never depends on traced values.
    """

    _describe_display = True

    log_value: Any = None
    posterior: Any = None
    valid: Any = None

    _category = "Marginal"

    def __post_init__(self):
        self.log_value = _named(self.log_value)
        if self.valid is None:
            self.valid = self.log_value.apply(jnp.isfinite)
        else:
            self.valid = _named(self.valid)

    @property
    def log_integral(self):
        """Another name for ``log_value``."""
        return self.log_value

    def describe(self):
        from ..display import ObjectDescription, describe_value
        try:
            layout = self._ai_layout()
        except _axes.AxisError:
            layout = None
        from ..display import array_node, html_value, section
        post = self.posterior
        try:
            value = html_value(array_node(self.log_value))
            model = section("Posterior", post._repr_html_()) if post is not None else ""
        except Exception:  # noqa: BLE001 - traced values inside a transformation
            value, model = describe_value(self.log_value.values), ""
        return ObjectDescription(
            title="Marginal", category=self._category,
            math=r"\log Z = \log \int e^{g(x)}\, \mu(dx)",
            model_html=model,
            configuration={
                "log Z": value,
                "posterior": "not available" if post is None else describe_value(post),
            },
            batch_layout=layout,
        )


# ============================================================
# Log densities
# ============================================================

@dataclass(eq=False)
class LogDensity(RichDisplay, AxisPytree):
    """
    A log-density integrand that keeps its distribution.

    Calling it on ONE value returns ONE log density. Rules can inspect
    ``distribution`` (its mean, covariance, support or mixture structure),
    which an anonymous function would hide. Its batch axes are those of the
    distribution.
    """

    _describe_display = True

    distribution: Any = None

    _category = "Log density"

    def __call__(self, value):
        """Given ONE physical value, return ONE scalar log density."""
        return self.distribution.logpdf(value)


def log_density(p):
    """The log density of ``p`` as a ``LogDensity`` integrand."""
    from ..distributions.adapters import as_distribution
    return LogDensity(as_distribution(p, "log_density"))


# ============================================================
# Rules
# ============================================================

class MarginalizationRule(RichDisplay, AxisPytree):
    """
    Base class of rules that integrate a given integrand.

    Subclasses implement ``marginalize_single(log_f, measure, key)``: given
    ONE scalar log integrand and ONE compatible integration measure, return
    ONE ``Marginal`` with the log integral and, when available, the
    normalized tilted measure. ``log_integral_single`` may be overridden when
    the integral alone is cheaper.
    """

    _describe_display = True

    _category = "Marginalization rule"
    _contract_methods = ("marginalize_single", "log_integral_single")
    stochastic = False

    def marginalize_single(self, log_f, measure, key=None):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement marginalize_single"
        )

    def log_integral_single(self, log_f, measure, key=None):
        """ONE log integral; by default from ``marginalize_single``."""
        return self.marginalize_single(log_f, measure, key).log_value


def _apply_rule(method, log_f, over, rule, key):
    from ..distributions.base import _named_keys

    if rule.stochastic and key is None:
        raise TypeError(f"{type(rule).__name__} is random: pass key=")
    rng = ConditionalDistribution._resolve_key(key) if key is not None else jax.random.key(0)
    layouts = [_axes.layout_of(x) or _axes.AxisLayout() for x in (log_f, over, rule)]
    layout = _axes.AxisLayout.union(*layouts, what="marginalize")
    keys = _named_keys(rng, layout)
    return _axes.map(lambda f, m, r, k: getattr(r, method)(f, m, k), log_f, over, rule, keys)


def _over(over):
    from ..distributions.adapters import as_distribution
    if isinstance(over, DiscreteMeasure):
        return over
    return as_distribution(over, "The measure to marginalize over")


def marginalize(log_f, *, over, rule=None, key=None):
    """
    Given ONE scalar log integrand and ONE integration measure, return the
    ``Marginal``: the log integral and the normalized measure over the
    integrated variable.

    ``over`` is a discrete measure (no rule), a distribution with a
    discretization rule, or a measure with a marginalization rule. A lazy
    product with a discrete outer measure and a marginalization rule is
    integrated one outer point at a time (the rule handles the kernel).
    """
    from ..distributions.algebra import ProductMeasure
    from .rules import DiscretizationRule, discretize

    if isinstance(rule, MarginalizationRule):
        if isinstance(over, ProductMeasure) and isinstance(over.outer, DiscreteMeasure):
            return _hybrid(log_f, over, rule, key)
        out = _apply_rule("marginalize_single", log_f, _over(over), rule, key)
        _check_valid(out, rule)
        return out
    if rule is None:
        if not isinstance(over, DiscreteMeasure):
            raise TypeError(
                "Marginalizing a continuous measure needs rule=...; no rule is "
                "chosen silently"
            )
        mu = over
    elif isinstance(rule, DiscretizationRule):
        mu = discretize(over, rule=rule, key=key)
    else:
        raise TypeError(f"rule must be a discretization or marginalization rule, got {rule!r}")
    joint = mu.reweight(log_f)
    return Marginal(log_value=joint.log_mass, posterior=joint.normalize(on_invalid="nan"))


def _check_valid(out, rule):
    if not getattr(rule, "require_valid", False):
        return
    v = out.log_value.values
    if isinstance(v, jax.core.Tracer):
        return
    if np.any(np.isnan(np.asarray(v))):
        raise ValueError(
            f"{type(rule).__name__}: the integral is not defined for some batch "
            "elements (the result is NaN). For GaussianQuadratic this means the "
            "combined precision I - H is not positive definite: the quadratic is "
            "not integrable. Nothing is regularized silently."
        )


def log_integral(log_f, *, over, rule, key=None):
    """log Z from a marginalization rule, without forming the posterior."""
    from ..distributions.algebra import ProductMeasure

    if isinstance(over, ProductMeasure) and isinstance(over.outer, DiscreteMeasure):
        return _hybrid(log_f, over, rule, key).log_value
    out = _apply_rule("log_integral_single", log_f, _over(over), rule, key)
    if isinstance(out, _axes.NamedArray) and not out.axes:
        return out.values
    return out


def _hybrid(log_f, product, rule, key):
    """sum_i w_i int exp(g(x_i, y)) K(dy | x_i): the rule integrates each kernel."""
    outer = product.outer
    pts = outer.points
    kernels = _axes.map(lambda x: product.kernel_at(x), pts)

    def inner(x, k):
        return lambda y: log_f(product.combine(x, y))

    lz = _axes.map(
        lambda x, kd: rule.log_integral_single(inner(x, None), kd, None), pts, kernels
    )
    total = outer.log_integrate(log_values=lz)
    return Marginal(log_value=total, posterior=None)


def log_overlap(p, q, *, rule, key=None):
    """log integral p(x) q(dx): the log density of ``p`` integrated against ``q``.

    Shorthand for ``ai.log_integrate(ai.log_density(p), over=q, rule=rule)``.
    """
    from .integrate import log_integrate
    return log_integrate(log_density(p), over=q, rule=rule, key=key)


# ============================================================
# Gaussian quadratic
# ============================================================

@dataclass(eq=False)
class GaussianQuadratic(MarginalizationRule):
    """
    Exact integral of exp(g) against a Gaussian when g is quadratic.

    With x = m + F z, z ~ N(0, I), write g(z) = c + b.z + z.H z / 2 and
    A = I - H. Then

        log Z = c + b.A^-1 b / 2 - log det(A) / 2,    z | g ~ N(A^-1 b, A^-1).

    Choosing this rule asserts that g is quadratic; c, b and H are read off
    at z = 0 by automatic differentiation. ``check_points > 0`` compares g
    with its quadratic model at that many random points (a debugging aid;
    finitely many points prove nothing about quadraticity). A quadratic that
    is not integrable (A not positive definite) gives NaN, and
    ``ai.marginalize`` raises for it outside ``jit``.
    """

    check_points: int = 0
    tolerance: float = 1e-4

    require_valid = True

    def marginalize_single(self, log_f, measure, key=None):
        """
        Given ONE quadratic log integrand and ONE Gaussian probability
        measure, compute ONE analytic log integral and its normalized
        Gaussian posterior.
        """
        from .gaussian import gaussian_affine

        affine = gaussian_affine(measure)
        n = affine.dimension

        def g(z):
            return jnp.asarray(_scalar(log_f(affine.transform(z))))

        zero = jnp.zeros(n)
        c, b = jax.value_and_grad(g)(zero)
        H = jax.hessian(g)(zero)
        if self.check_points:
            self._check_quadratic(g, c, b, H, n)
        A = jnp.eye(n) - H
        chol = jnp.linalg.cholesky(A)
        mean_z = cho_solve((chol, True), b)
        log_z = c + 0.5 * b @ mean_z - jnp.sum(jnp.log(jnp.diag(chol)))
        factor_z = solve_triangular(chol.T, jnp.eye(n), lower=False)
        return Marginal(log_value=log_z, posterior=affine.gaussian(mean_z, factor_z))

    def _check_quadratic(self, g, c, b, H, n):
        zs = jax.random.normal(jax.random.key(0), (self.check_points, n))
        exact = jax.vmap(g)(zs)
        model = c + zs @ b + 0.5 * jnp.einsum("ki,ij,kj->k", zs, H, zs)
        err = jnp.max(jnp.abs(exact - model) / (1 + jnp.abs(exact)))
        if not isinstance(err, jax.core.Tracer) and float(err) > self.tolerance:
            raise ValueError(
                f"GaussianQuadratic: the log integrand differs from its quadratic "
                f"model by a relative {float(err):.3g} at random points"
            )


def _scalar(x):
    if isinstance(x, _axes.NamedArray):
        if x.axes:
            raise _axes.AxisError(
                f"The log integrand returned named axes {x.axes} for ONE value; it "
                "probably closes over batched data. Pass batched data as an "
                "argument (ai.map over it, or a LogDensity), so that it is aligned."
            )
        x = x.values
    if jnp.ndim(x) != 0:
        raise ValueError(f"The log integrand must return ONE scalar, got shape {jnp.shape(x)}")
    return x


# ============================================================
# Overlaps
# ============================================================

@dataclass(eq=False)
class TruncatedGaussianOverlap(MarginalizationRule):
    """
    log integral p(x) q(x) dx for two ``TruncatedGaussian`` distributions with
    independent coordinates, in closed form, with their normalized product.
    Disjoint supports give ``-inf``.
    """

    def marginalize_single(self, log_f, measure, key=None):
        """
        Given ONE truncated Gaussian density and ONE truncated Gaussian
        integration measure, compute their log overlap and their normalized
        product.
        """
        from .gaussian import TruncatedGaussian, truncated_gaussian_product

        if not isinstance(log_f, LogDensity):
            raise TypeError("TruncatedGaussianOverlap needs ai.log_density(p) as the integrand")
        p, q = log_f.distribution, measure
        for side, d in (("density", p), ("measure", q)):
            if not isinstance(d, TruncatedGaussian):
                raise TypeError(
                    f"TruncatedGaussianOverlap: the {side} is {type(d).__name__}, "
                    "not a TruncatedGaussian"
                )
        log_z, post = truncated_gaussian_product(p, q)
        return Marginal(log_value=log_z, posterior=post)


def _components(d):
    """``(kind, components, log weights, axis)`` of ONE mixture or ONE distribution.

    kind is "batch" (a distribution with the named axis), "list" or "single".
    """
    from ..distributions.algebra import MixtureDistribution, _component_batch

    if not isinstance(d, MixtureDistribution):
        return "single", d, None, None
    conds = {} if d._condition_schema().kind == "mapping" else ()
    log_w, _ = d._log_weights(conds)
    if d._homogeneous:
        return "batch", d, log_w, d.axis
    return "list", list(d.components), log_w, d.axis


@dataclass(eq=False)
class MixtureOverlap(MarginalizationRule):
    """
    Lift a component overlap rule to mixtures:

        overlap(sum_k a_k p_k, sum_l b_l q_l) = sum_kl a_k b_l overlap(p_k, q_l)

    Given ONE mixture or component distribution on each side of an overlap
    integral, apply ``component_rule`` to each pair and combine the results
    with their mixture probabilities. When both sides are batches of
    components and every pair gives a posterior, the posterior is a mixture
    over the pairs (a mixture over the density's components of mixtures over
    the measure's components).
    """

    component_rule: Any = None

    def marginalize_single(self, log_f, measure, key=None):
        """
        Given ONE mixture (or component) density and ONE mixture (or
        component) measure, return their log overlap.
        """
        if not isinstance(log_f, LogDensity):
            raise TypeError("MixtureOverlap needs ai.log_density(p) as the integrand")
        rule = self.component_rule
        pk, pc, pw, pa = _components(log_f.distribution)
        qk, qc, qw, qa = _components(measure)
        if pk == "batch" and qk == "batch":
            from ..distributions.algebra import _component_batch

            ka, la = (pa, qa) if pa != qa else (pa + "_density", qa + "_measure")
            pc = _component_batch(pc, ka)
            qc = _component_batch(qc, la)
            pair = _axes.map(
                lambda a, b: rule.marginalize_single(LogDensity(a), b, None), pc, qc
            )
            lo = pair.log_value
            lw = _axes.NamedArray(pw, (ka,)) + _axes.NamedArray(qw, (la,)) + lo
            log_z = lw.logsumexp((ka, la))
            post = None
            if pair.posterior is not None:
                post = _pair_mixture(pair.posterior, lw, log_z, ka, la, pa, qa)
            return Marginal(log_value=jnp.asarray(log_z), posterior=post)
        ps = _as_list(pk, pc, pw)
        qs = _as_list(qk, qc, qw)
        terms = []
        for a_k, p in ps:
            for b_l, q in qs:
                out = rule.marginalize_single(LogDensity(p), q, None)
                terms.append(a_k + b_l + _scalar(out.log_value))
        return Marginal(log_value=jax.scipy.special.logsumexp(jnp.stack(terms)))


def _as_list(kind, comps, log_w, n=None):
    if kind == "single":
        return [(0.0, comps)]
    if kind == "list":
        return list(zip(log_w, comps))
    raise TypeError(
        "MixtureOverlap combines a batch of components only with another batch; "
        "give both mixtures as batches or both as lists"
    )


def _pair_mixture(post, lw, log_z, ka, la, pa, qa):
    from ..distributions.algebra import mixture

    # Inner: over the measure's components l, for each density component k.
    inner_w = (lw - lw.logsumexp(la)).exp()
    inner = mixture(post, weights=inner_w, axis=la)
    outer_w = (lw.logsumexp(la) - log_z).exp()
    return mixture(inner, weights=outer_w, axis=ka)
