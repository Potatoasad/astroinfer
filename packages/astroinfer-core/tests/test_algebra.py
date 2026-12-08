import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import astroinfer_core as ac
from astroinfer_core.axes import AxisError

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass
class X:
    x: float


def test_homogeneous_mixture_logpdf_and_sampling():
    comps = ac.with_axes(ac.as_distribution(dist.Normal(jnp.array([0.0, 5.0]), 1.0)), ("component",))
    p = ac.mixture(comps, weights=jnp.array([3.0, 1.0]))
    np.testing.assert_allclose(jnp.exp(p.log_weights.values), [0.75, 0.25])
    x = jnp.asarray(1.3)
    ref = jax.scipy.special.logsumexp(jnp.log(jnp.array([0.75, 0.25])) + dist.Normal(jnp.array([0.0, 5.0]), 1.0).log_prob(x))
    np.testing.assert_allclose(p.logpdf(x), ref)
    draws = p.sample(key=0, N=4000)
    np.testing.assert_allclose(jnp.mean(draws.values > 2.5), 0.25, atol=0.03)
    assert p.n_components == 2 and p.component_axis == "component"
    assert p.batch_shape == ()


def test_heterogeneous_mixture_and_zero_weight():
    a = X.distribution(x=dist.Normal(0.0, 1.0))
    b = X.distribution(x=dist.Uniform(0.0, 1.0))
    p = ac.mixture([a, b], weights=jnp.array([1.0, 0.0]))
    np.testing.assert_allclose(p.logpdf(X(x=3.0)), dist.Normal(0, 1).log_prob(3.0))
    assert np.isfinite(jax.grad(lambda w: ac.mixture([a, b], logits=jnp.array([0.0, w])).logpdf(X(x=0.5)))(0.1))
    s = p.sample(key=0, N=100)
    assert s.batch_axes == ("draw",)
    q = ac.mixture([a, b], logits=jnp.array([0.0, -jnp.inf]))
    np.testing.assert_allclose(q.logpdf(X(x=3.0)), dist.Normal(0, 1).log_prob(3.0))


def test_weights_validation():
    a = X.distribution(x=dist.Normal(0.0, 1.0))
    with pytest.raises(TypeError, match="exactly one"):
        ac.mixture([a, a])
    with pytest.raises(ValueError):
        ac.mixture([a, a], weights=jnp.array([-1.0, 2.0]))
    with pytest.raises(AxisError, match="batch dimensions"):
        ac.mixture([a, a], weights=jnp.ones((3, 2)))
    with pytest.raises(AxisError, match="component"):
        ac.mixture(ac.as_distribution(dist.Normal(jnp.zeros(2), 1.0)), weights=jnp.ones(2))


def test_mass_dependent_weights_are_compact():
    comps = ac.with_axes(ac.as_distribution(dist.Normal(jnp.array([0.1, 0.6]), jnp.array([0.05, 0.12]))),
                         ("component",))
    f = jax.nn.sigmoid((jnp.linspace(10, 80, 100) - 35) / 5)
    w = ac.with_axes(jnp.stack([1 - f, f], -1), ("mass", "component"))
    p = ac.mixture(comps, weights=w)
    assert p.batch_layout.sizes == {"mass": 100}
    comp_sizes = [np.size(x) for x in jax.tree_util.tree_leaves(p.components)]
    assert max(comp_sizes) == 2      # not copied along mass
    lp = p.logpdf(jnp.asarray(0.3))
    assert lp.axes == ("mass",)
    i = 60
    ref = jnp.logaddexp(jnp.log(1 - f[i]) + dist.Normal(0.1, 0.05).log_prob(0.3),
                        jnp.log(f[i]) + dist.Normal(0.6, 0.12).log_prob(0.3))
    np.testing.assert_allclose(lp.values[i], ref)


def test_product():
    p = ac.product(dist.Normal(0.0, 1.0), X.distribution(x=dist.Uniform(0.0, 2.0)))
    a, b = p.sample(key=0)
    assert a.shape == () and isinstance(b, X)
    np.testing.assert_allclose(p.logpdf((a, b)), dist.Normal(0, 1).log_prob(a) + jnp.log(0.5))
    assert p.unit_dim == 2
    bat = ac.product(ac.with_axes(ac.as_distribution(dist.Normal(jnp.zeros(3), 1.0)), ("e",)),
                     dist.Normal(0.0, 1.0))
    assert bat.batch_axes == ("e",)
