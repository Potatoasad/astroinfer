import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import astroinfer_core as ac

jax.config.update("jax_enable_x64", True)


def test_numerical_marginal_matches_weighted_reference():
    pts = ac.with_axes(jnp.linspace(-3, 3, 13), ("node",))
    mu = ac.DiscreteMeasure.from_samples(pts, ("node",))
    m = ac.marginalize(lambda x: -0.5 * (x - 1.0) ** 2, over=mu)
    w = jnp.exp(-0.5 * (pts.values - 1.0) ** 2) / 13
    np.testing.assert_allclose(m.log_value, jnp.log(w.sum()))
    assert bool(m.valid) and m.posterior.normalized
    np.testing.assert_allclose(m.posterior.integrate(lambda x: x), (w * pts.values).sum() / w.sum())


def test_marginal_keeps_batch_axes_and_flags_invalid():
    pts = ac.with_axes(jnp.linspace(-3, 3, 13), ("node",))
    mu = ac.DiscreteMeasure.from_samples(pts, ("node",))
    data = ac.with_axes(jnp.array([0.0, 100.0]), ("event",))
    m = ac.map(lambda d: ac.marginalize(lambda x: jnp.where(jnp.abs(x - d) < 5, 0.0, -jnp.inf), over=mu), data)
    assert m.log_value.axes == ("event",)
    np.testing.assert_array_equal(m.valid.values, [True, False])
    assert m.log_value.values[1] == -jnp.inf


def test_marginalize_with_a_rule_and_jit():
    @jax.jit
    def f(mu):
        return ac.marginalize(lambda x: dist.Normal(x, 0.5).log_prob(1.0), over=dist.Normal(mu, 1.0),
                              rule=ac.Quadrature(30, family="matched")).log_value

    np.testing.assert_allclose(f(0.0), dist.Normal(0.0, np.sqrt(1.25)).log_prob(1.0), rtol=2e-5)
    with pytest.raises(TypeError, match="rule"):
        ac.marginalize(lambda x: x, over=dist.Normal(0.0, 1.0))


def test_log_density_and_overlap_with_a_measure():
    p = dist.Normal(1.0, 0.5)
    ld = ac.log_density(p)
    np.testing.assert_allclose(ld(jnp.asarray(0.2)), p.log_prob(0.2))
    q = ac.discretize(dist.Normal(0.0, 1.0), rule=ac.Quadrature(40, family="matched"))
    np.testing.assert_allclose(ac.log_overlap(p, q), dist.Normal(0.0, np.sqrt(1.25)).log_prob(1.0), rtol=2e-5)
    np.testing.assert_allclose(
        ac.log_overlap(p, dist.Normal(0.0, 1.0), rule=ac.Quadrature(40, family="matched")),
        dist.Normal(0.0, np.sqrt(1.25)).log_prob(1.0), rtol=2e-5)


class _QuadratureRule(ac.MarginalizationRule):
    """A marginalization rule built from matched quadrature, for tests."""

    def marginalize_single(self, log_fn, measure, *, key=None):
        mu = ac.discretize(measure, rule=ac.Quadrature(30, family="matched"))
        return ac.marginalize(log_fn, over=mu)


def test_mixture_overlap_pairs_components():
    comps = ac.with_axes(ac.as_distribution(dist.Normal(jnp.array([0.0, 4.0]), 1.0)), ("component",))
    p = ac.mixture(comps, weights=jnp.array([0.3, 0.7]))
    q = ac.mixture([dist.Normal(1.0, 0.5), dist.Normal(-2.0, 2.0)], weights=jnp.array([0.5, 0.5]))
    rule = ac.MixtureOverlap(_QuadratureRule())
    out = ac.log_overlap(p, q, rule=rule)
    ref = 0.0
    for wp, mp in [(0.3, 0.0), (0.7, 4.0)]:
        for wq, mq, sq in [(0.5, 1.0, 0.5), (0.5, -2.0, 2.0)]:
            ref += wp * wq * jnp.exp(dist.Normal(mq, np.sqrt(1 + sq ** 2)).log_prob(mp))
    np.testing.assert_allclose(out, jnp.log(ref), rtol=2e-5)
    zero = ac.mixture([dist.Normal(1.0, 0.5), dist.Normal(-2.0, 2.0)], weights=jnp.array([1.0, 0.0]))
    assert np.isfinite(ac.log_overlap(p, zero, rule=rule))
    single_p = ac.mixture([dist.Normal(0.0, 1.0), dist.Normal(4.0, 1.0)], weights=jnp.array([0.3, 0.7]))
    m = rule.marginalize_single(ac.log_density(single_p), q)
    assert bool(m.valid) and m.posterior.normalized
    np.testing.assert_allclose(m.log_value, out, rtol=1e-8)
    np.testing.assert_allclose(m.posterior.log_mass, 0.0, atol=1e-10)
