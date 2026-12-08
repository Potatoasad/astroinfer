import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax import Array

import astroinfer_core as ac
from astroinfer_core.axes import AxisError

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass(name="Image", latex="I")
class Image:
    pixel_values: Array = ac.parameter(index=("row", "col"))
    x_low: float = 0.0
    x_high: float = 1.0
    y_low: float = 0.0
    y_high: float = 1.0


@ac.parameter_dataclass
class Vec:
    v: Array = ac.parameter(index=("direction",))


@ac.parameter_dataclass
class Scalar:
    x: float


def test_bare_adapter_keeps_numpyro_shapes():
    d = ac.as_distribution(dist.Normal(jnp.zeros(5), 1.0))
    assert d.batch_shape == (5,) and d.event_shape == ()
    x = jnp.linspace(-1, 1, 5)
    np.testing.assert_allclose(d.logpdf(x).values, dist.Normal(0.0, 1.0).log_prob(x))
    mvn = ac.as_distribution(dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)))
    assert mvn.batch_shape == () and mvn.event_shape == (3,)
    assert mvn.logpdf(jnp.zeros(3)).shape == ()
    assert ac.as_distribution(d) is d


def test_automatic_event_reinterpretation():
    s = Scalar.distribution(x=dist.Normal(0.0, 1.0))
    assert s.batch_shape == ()
    v = Vec.distribution(v=dist.Normal(jnp.zeros(3), 1.0))          # batch (3,) -> event
    assert v.batch_shape == () and v.logpdf(Vec(v=jnp.zeros(3))).shape == ()
    m = Vec.distribution(v=dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)))
    assert m.batch_shape == ()
    img = Image.distribution(pixel_values=dist.Poisson(jnp.ones((7, 6))))
    assert img.batch_shape == ()
    many = Image.distribution(pixel_values=dist.Poisson(jnp.ones((5, 7, 6))), batch_axes=("image",))
    draws = many.sample(key=0)
    assert draws.batch_axes == ("image",) and many.logpdf(draws).shape == (5,)


def test_invalid_event_rank():
    with pytest.raises(AxisError, match="more intrinsic"):
        Image.distribution(pixel_values=dist.Poisson(jnp.ones(7)))
    with pytest.raises(AxisError, match="event shape"):
        Scalar.distribution(x=dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)))
    with pytest.raises(AxisError):
        Image.distribution(pixel_values=dist.Poisson(jnp.ones((5, 7, 6))), batch_axes=("a", "b"))


def test_fixed_fields_and_defaults():
    p = Image.distribution(pixel_values=dist.Poisson(jnp.full((4, 4), 3.0)), y_high=4.0)
    img = p.sample(key=1)
    assert float(img.y_high) == 4.0 and float(img.x_high) == 1.0
    assert np.isfinite(p.logpdf(img))
    wrong = img.replace(y_high=5.0)
    assert p.logpdf(wrong) == -jnp.inf
    assert set(p.laws) == {"pixel_values"}


def test_transports():
    for d, ref in [
        (dist.Normal(1.0, 2.0), lambda u: 1.0 + 2.0 * jax.scipy.special.ndtri(u[0])),
        (dist.Uniform(-1.0, 3.0), lambda u: -1.0 + 4.0 * u[0]),
    ]:
        law = ac.as_distribution(d)
        assert law.unit_dim == 1
        np.testing.assert_allclose(law.from_unit_single(jnp.array([0.3])), ref(jnp.array([0.3])))
    mvn = ac.as_distribution(dist.MultivariateNormal(jnp.ones(2), jnp.array([[2.0, 0.5], [0.5, 1.0]])))
    assert mvn.unit_dim == 2
    u = jnp.array([0.2, 0.7])
    L = jnp.linalg.cholesky(jnp.array([[2.0, 0.5], [0.5, 1.0]]))
    np.testing.assert_allclose(mvn.from_unit_single(u), 1.0 + L @ jax.scipy.special.ndtri(u))
    ind = ac.as_distribution(dist.Normal(jnp.zeros(3), 1.0).to_event(1))
    assert ind.unit_dim == 3
    assert ac.as_distribution(dist.Poisson(2.0)).unit_dim is None


def test_support_and_expanded():
    d = ac.as_distribution(dist.HalfNormal(1.0))
    assert d.support is dist.constraints.positive
    e = ac.as_distribution(dist.Normal(0.0, 1.0).expand([4]))
    assert e.batch_shape == (4,)
    assert e.sample(key=0).shape == (4,)


def test_named_adapter_maps_inside_jit():
    d = ac.with_axes(ac.as_distribution(dist.Normal(jnp.arange(3.0), 1.0)), ("component",))
    assert d.batch_axes == ("component",)
    f = jax.jit(lambda law: law.logpdf(jnp.asarray(0.5)))
    assert f(d).axes == ("component",)


import pytest as _pytest


@_pytest.mark.parametrize("d", [
    dist.Normal(1.0, 2.0), dist.Uniform(-1.0, 3.0), dist.TruncatedNormal(0.5, 1.0, low=0.0, high=2.0),
    dist.Beta(2.0, 3.0), dist.Exponential(1.5), dist.LogNormal(0.0, 0.5), dist.HalfNormal(2.0),
    dist.Cauchy(0.0, 1.0), dist.Laplace(0.0, 1.0),
])
def test_transport_is_the_quantile_function(d):
    law = ac.as_distribution(d)
    assert law.unit_dim == 1
    u = jnp.linspace(0.05, 0.95, 7)
    x = ac.map(lambda v: law.from_unit_single(jnp.array([v])), ac.with_axes(u, ("i",)))
    np.testing.assert_allclose(d.cdf(x.values), u, atol=1e-6)
    mu = ac.discretize(d, rule=ac.Sobol(4096), key=0)
    np.testing.assert_allclose(ac.integrate(lambda v: jnp.arctan(v), over=mu),
                               jnp.mean(jnp.arctan(d.sample(jax.random.key(1), (200_000,)))), atol=5e-3)


def test_bisection_transport_for_bounded_laws():
    # Beta has no closed-form inverse CDF in JAX; it is inverted by bisection.
    # (JAX's betainc has no gradient in the shape parameters, so this
    # transport is not differentiable in them.)
    mu = ac.discretize(dist.Beta(2.0, 3.0), rule=ac.Sobol(1024), key=0)
    np.testing.assert_allclose(ac.integrate(lambda v: v, over=mu), 2.0 / 5.0, atol=1e-3)
    g = jax.grad(lambda s: ac.integrate(lambda v: s * v, over=mu))(1.0)
    np.testing.assert_allclose(g, 0.4, atol=1e-3)


def test_density_is_minus_infinity_outside_the_support():
    u = ac.as_distribution(dist.Uniform(-1.0, 1.0))
    np.testing.assert_allclose(u.logpdf(jnp.array([0.5, 1.5, -3.0])).values,
                               [-np.log(2.0), -np.inf, -np.inf])
    b = Scalar.distribution(x=dist.Beta(2.0, 2.0))
    assert b.logpdf(Scalar(x=1.5)) == -jnp.inf
    g = jax.grad(lambda v: Scalar.distribution(x=dist.Beta(2.0, 2.0)).logpdf(Scalar(x=v)))(1.5)
    assert np.isfinite(g)
    t = ac.as_distribution(dist.TruncatedNormal(3.0, 1.0, low=0.0, high=20.0))
    assert t.logpdf(jnp.asarray(-1.0)) == -jnp.inf and np.isfinite(t.logpdf(jnp.asarray(3.0)))
