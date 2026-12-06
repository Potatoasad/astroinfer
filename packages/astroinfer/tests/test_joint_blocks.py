"""Correlated fields of one typed value: a typed Gaussian, or a Distribution subclass.

Tuple-keyed joint blocks in ``Type.distribution`` were removed with the core rewrite;
``Type.distribution`` takes independent field laws, and a correlated law is a
``Gaussian`` over the type or a ``Distribution`` with its own sample and logpdf.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter_dataclass


@parameter_dataclass
class Theta:
    x: float
    y: float
    z: float


MU = jnp.array([1.0, -1.0])
COV = jnp.array([[1.0, 0.8], [0.8, 2.0]])
FULL = jnp.zeros((3, 3)).at[:2, :2].set(COV).at[2, 2].set(1.0)


def joint_theta():
    """(x, y) correlated, z independent: one Gaussian over Theta."""
    return ai.Gaussian(Theta(x=MU[0], y=MU[1], z=0.0), jnp.linalg.cholesky(FULL))


def test_typed_gaussian_density_and_draws():
    p = joint_theta()
    v = Theta(x=jnp.asarray(0.5), y=jnp.asarray(0.2), z=jnp.asarray(0.1))
    ref = dist.MultivariateNormal(MU, COV).log_prob(jnp.array([0.5, 0.2])) + norm.logpdf(0.1)
    np.testing.assert_allclose(p.logpdf(v), ref, rtol=1e-6)
    t = p.sample(key=0, N=20000)
    np.testing.assert_allclose(np.cov(np.stack([t.x, t.y])), COV, atol=0.06)


def test_field_that_depends_on_other_fields():
    class Chain(ai.Distribution):
        """(x, y) ~ MVN(MU, COV), z | x, y ~ Normal(x + y, 0.1)."""

        output_type = Theta

        def sample_single(self, key):
            k1, k2 = jax.random.split(key)
            xy = dist.MultivariateNormal(MU, COV).sample(k1)
            return Theta(x=xy[0], y=xy[1], z=xy.sum() + 0.1 * jax.random.normal(k2))

        def logpdf_single(self, v):
            xy = jnp.stack([v.x, v.y])
            return (dist.MultivariateNormal(MU, COV).log_prob(xy)
                    + norm.logpdf(v.z, v.x + v.y, 0.1))

    t = Chain().sample(key=2, N=2000)
    assert abs(float(jnp.std(t.z - t.x - t.y)) - 0.1) < 0.01
    lp = Chain().logpdf(t)
    assert lp.shape == (2000,) and bool(jnp.all(jnp.isfinite(lp)))


def test_correlated_law_in_a_numpyro_model():
    p = joint_theta()

    def model():
        ai.sample("theta", p)

    post = ai.infer(model, num_warmup=300, num_samples=1500, seed=0, summary=False)
    th = post.theta.theta
    assert th.batch_shape == (1, 1500)
    np.testing.assert_allclose(np.cov(np.stack([np.ravel(th.x), np.ravel(th.y)])), COV, atol=0.25)
