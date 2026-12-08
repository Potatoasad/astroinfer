import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax import Array

import astroinfer_core as ac

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass
class Mass:
    m: float


@ac.parameter_dataclass
class Spin:
    chi: float


@ac.parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


def test_integrate_needs_rule_for_laws_and_none_for_measures():
    with pytest.raises(TypeError, match="rule"):
        ac.integrate(lambda x: x, over=dist.Normal(0.0, 1.0))
    mu = ac.discretize(dist.Normal(0.0, 1.0), rule=ac.Quadrature(5, family="matched"))
    with pytest.raises(TypeError, match="already"):
        ac.integrate(lambda x: x, over=mu, rule=ac.Quadrature(3))
    np.testing.assert_allclose(ac.integrate(lambda x: x ** 2, over=mu), 1.0)


def test_structured_and_vector_integrands():
    mu = ac.discretize(dist.MultivariateNormal(jnp.array([1.0, 2.0]), jnp.eye(2)),
                       rule=ac.Quadrature(4, family="matched"))
    out = ac.integrate(lambda v: {"mean": v, "outer": jnp.outer(v, v)}, over=mu)
    np.testing.assert_allclose(out["mean"], [1.0, 2.0])
    np.testing.assert_allclose(out["outer"], jnp.eye(2) + jnp.outer(jnp.array([1.0, 2.0]), jnp.array([1.0, 2.0])))


def test_log_integrate_against_analytic():
    # ∫ N(x; 0, 1) N(d; x, s) dx = N(d; 0, sqrt(1 + s^2))
    d, s = 1.3, 0.5
    out = ac.log_integrate(lambda x: dist.Normal(x, s).log_prob(d), over=dist.Normal(0.0, 1.0),
                           rule=ac.Quadrature(40, family="matched"))
    np.testing.assert_allclose(out, dist.Normal(0.0, np.sqrt(1 + s ** 2)).log_prob(d), rtol=1e-6)


def test_nested_hybrid_integral_matches_dense():
    """Outer mass nodes, inner spin law that depends on the mass."""
    mass_law = Mass.distribution(m=dist.Normal(30.0, 5.0))
    m_nodes = ac.discretize(mass_law, rule=ac.Quadrature(32, family="matched", axes="mass_node"))
    data_m, data_chi = 33.0, 0.4

    def inner(mass):
        spin_law = Spin.distribution(chi=dist.Normal(0.01 * mass.m, 0.2))
        return ac.log_integrate(lambda s: dist.Normal(s.chi, 0.1).log_prob(data_chi),
                                over=spin_law, rule=ac.Quadrature(24, family="matched"))

    log_z = ac.log_integrate(lambda mass: dist.Normal(mass.m, 2.0).log_prob(data_m) + inner(mass),
                             over=m_nodes)
    grid = jnp.linspace(0.0, 60.0, 20001)
    f = (dist.Normal(30.0, 5.0).log_prob(grid) + dist.Normal(grid, 2.0).log_prob(data_m)
         + dist.Normal(0.01 * grid, jnp.hypot(0.2, 0.1)).log_prob(data_chi))
    ref = jnp.log(jnp.trapezoid(jnp.exp(f), grid))
    np.testing.assert_allclose(log_z, ref, rtol=3e-4)


def test_injection_selection_measure():
    """Example H: found injections weighted by 1/(q N_generated)."""
    n_gen = 10_000
    key = jax.random.key(0)
    x = jax.random.normal(key, (n_gen,)) * 2.0
    found = x > 1.0
    truth = ac.with_axes(x[found], ("injection",))
    log_q = dist.Normal(0.0, 2.0).log_prob(truth.values)
    selection = ac.DiscreteMeasure(truth, ac.with_axes(-log_q - jnp.log(n_gen), ("injection",)),
                                   ("injection",))
    population = ac.as_distribution(dist.Normal(0.5, 1.0))
    log_alpha = ac.log_integrate(lambda t: population.logpdf_single(t), over=selection)
    ref = jnp.log(1 - jax.scipy.stats.norm.cdf(1.0, 0.5, 1.0))
    np.testing.assert_allclose(log_alpha, ref, atol=0.05)
    empty = ac.DiscreteMeasure(ac.with_axes(jnp.zeros(0), ("injection",)), ac.with_axes(jnp.zeros(0), ("injection",)),
                               ("injection",))
    assert empty.log_integrate(lambda t: 0.0) == -jnp.inf


def test_conditional_product_by_nested_integration_is_differentiable():
    def log_z(mu):
        nodes = ac.discretize(Mass.distribution(m=dist.Normal(mu, 1.0)),
                              rule=ac.Quadrature(20, family="matched"))
        return ac.log_integrate(lambda m: dist.Normal(m.m, 1.0).log_prob(0.5), over=nodes)

    ref = lambda mu: dist.Normal(mu, jnp.sqrt(2.0)).log_prob(0.5)
    np.testing.assert_allclose(jax.grad(log_z)(0.2), jax.grad(ref)(0.2), rtol=1e-6)
