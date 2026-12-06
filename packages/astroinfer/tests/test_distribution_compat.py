"""The conveniences main adds on top of the core laws."""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.stats import norm

import astroinfer as ai

jax.config.update("jax_enable_x64", True)


@ai.parameter_dataclass
class Mass:
    m: float


@ai.parameter_dataclass
class Spin:
    chi: float


@ai.parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


@ai.parameter_dataclass
class Hyper:
    f: float


def test_core_classes_have_one_identity():
    import astroinfer_core as ac

    for name in ("Parameters", "NamedArray", "Distribution", "ConditionalDistribution",
                 "DiscreteMeasure", "MixtureDistribution", "Sobol", "Gaussian", "marginalize"):
        assert getattr(ai, name) is getattr(ac, name)
    assert ai.CapabilityError is NotImplementedError
    assert ai.StructuredDistribution is type(Mass.distribution(m=dist.Normal(0.0, 1.0)))


def test_axis_shim_is_a_string():
    a = ai.Axis("event", latex="e")
    assert a == "event" and a.latex == "e" and hash(a) == hash("event")
    x = ai.with_axes(jnp.ones(3), (a,))
    assert x.axes == ("event",)


def test_removed_field_conditionals_explain_the_replacement():
    with pytest.raises(TypeError, match="ai.product"):
        ai.conditional(lambda x: dist.Normal(x["m"], 1.0), on="m")


def test_conditional_product_law():
    law = ai.product(Mass.distribution(m=dist.Uniform(10.0, 50.0)),
                     lambda mass: Spin.distribution(chi=dist.Normal(0.01 * mass.m, 0.1)),
                     combine=Binary)
    b = law.sample(key=0, N=2000)
    assert b.batch_axes == ("draw",)
    np.testing.assert_allclose(jnp.mean(b.spin.chi - 0.01 * b.mass.m), 0.0, atol=0.01)
    one = Binary(mass=Mass(m=30.0), spin=Spin(chi=0.2))
    np.testing.assert_allclose(law.logpdf(one), -jnp.log(40.0) + norm.logpdf(0.2, 0.3, 0.1))
    assert law.unit_dim == 2
    mu = ai.discretize(law, rule=ai.Sobol(1024), key=0)
    np.testing.assert_allclose(mu.integrate(lambda p: p.spin.chi), 0.3, atol=2e-3)
    ind = ai.product(dist.Normal(0.0, 1.0), dist.Normal(1.0, 1.0))
    assert len(ind.sample(key=0)) == 2
    named = ai.product(a=dist.Normal(0.0, 1.0), b=dist.Normal(1.0, 1.0))
    assert set(named.sample(key=0)) == {"a", "b"}


def test_numerical_product_measure():
    masses = ai.discretize(Mass.distribution(m=dist.Normal(30.0, 5.0)),
                           rule=ai.Quadrature(16, family="matched", axes="mass_node"))
    nu = ai.product(masses, lambda mass: Spin.distribution(chi=dist.Normal(0.01 * mass.m, 0.1)),
                    combine=Binary, rule=ai.Quadrature(8, family="matched"))
    assert nu.integration_axes == ("mass_node", "node")
    np.testing.assert_allclose(nu.integrate(lambda b: b.spin.chi), 0.3, rtol=1e-10)
    with pytest.raises(TypeError, match="rule"):
        ai.product(masses, lambda mass: Spin.distribution(chi=dist.Normal(0.0, 1.0)), combine=Binary)


def test_conditional_mixture():
    small = Spin.distribution(chi=dist.Normal(0.1, 0.05))
    large = Spin.distribution(chi=dist.Normal(0.8, 0.05))
    by_f = ai.mixture([small, large], weights=lambda h: jnp.stack([1 - h.f, h.f]), input_type=Hyper)
    assert isinstance(by_f, ai.ConditionalDistribution)
    s = Spin(chi=0.5)
    ref = jnp.logaddexp(jnp.log(0.7) + norm.logpdf(0.5, 0.1, 0.05), jnp.log(0.3) + norm.logpdf(0.5, 0.8, 0.05))
    np.testing.assert_allclose(by_f.logpdf(s, Hyper(f=0.3)), ref)
    hs = Hyper(f=ai.with_axes(jnp.array([0.1, 0.9]), ("hyper",)))
    draws = by_f.sample(hs, key=0, N=4000)
    assert draws.batch_axes == ("hyper", "draw")
    np.testing.assert_allclose(draws.field("chi").mean("draw").values, [0.17, 0.73], atol=0.02)
    fixed = ai.mixture([small, large], weights=jnp.array([0.5, 0.5]))
    assert isinstance(fixed, ai.MixtureDistribution)
