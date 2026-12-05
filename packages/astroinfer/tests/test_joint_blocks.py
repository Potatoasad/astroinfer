"""Joint stochastic blocks keyed by tuples of field names."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass


@parameter_dataclass
class Theta:
    x: float
    y: float
    z: float


@parameter_dataclass
class Hyper:
    rho: float


@parameter_dataclass
class Spins:
    chi1: float
    chi2: float


@parameter_dataclass
class Masses:
    m1: float


@parameter_dataclass
class BBH:
    masses: Masses
    spins: Spins


MU = jnp.array([1.0, -1.0])
COV = jnp.array([[1.0, 0.8], [0.8, 2.0]])


def joint_theta():
    return Theta.distribution({("x", "y"): dist.MultivariateNormal(MU, COV), "z": dist.Normal(0.0, 1.0)})


def test_joint_block_density_and_draws():
    p = joint_theta()
    assert p.order == ["(x, y)", "z"]
    v = Theta(x=jnp.asarray(0.5), y=jnp.asarray(0.2), z=jnp.asarray(0.1))
    ref = dist.MultivariateNormal(MU, COV).log_prob(jnp.array([0.5, 0.2])) + norm.logpdf(0.1)
    np.testing.assert_allclose(p.logpdf(v), ref, rtol=1e-6)
    t = p.sample(key=0, N=20000)
    np.testing.assert_allclose(np.cov(np.stack([t.x, t.y])), COV, atol=0.06)
    assert set(p.leaf_supports()) == {"x", "y", "z"}


def test_tuple_order_sets_the_packing():
    p = Theta.distribution({("y", "x"): dist.MultivariateNormal(MU, COV), "z": dist.Normal(0.0, 1.0)})
    t = p.sample(key=1, N=20000)
    np.testing.assert_allclose([t.y.mean(), t.x.mean()], MU, atol=0.05)


def test_fields_can_depend_on_a_joint_block():
    p = Theta.distribution(
        {("x", "y"): dist.MultivariateNormal(MU, COV)},
        z=ai.conditional(lambda x: dist.Normal(x["x"] + x["y"], 0.1), on="y"),
    )
    t = p.sample(key=2, N=2000)
    assert abs(float(jnp.std(t.z - t.x - t.y)) - 0.1) < 0.01


def test_conditional_joint_block():
    def joint(L):
        cov = jnp.array([[1.0, L.rho], [L.rho, 1.0]])
        return dist.MultivariateNormal(jnp.zeros(2), cov)

    p = Theta.distribution({("x", "y"): joint, "z": dist.Normal(0.0, 1.0)}).given(Hyper)
    L = Hyper(rho=jnp.array([-0.5, 0.0, 0.9]), batch_axes=("hyper",))
    t = p.sample(L, key=3, N=4000, axis="draw")
    corr = [np.corrcoef(t.x[k], t.y[k])[0, 1] for k in range(3)]
    np.testing.assert_allclose(corr, [-0.5, 0.0, 0.9], atol=0.05)


def test_joint_block_from_an_astroinfer_distribution():
    @parameter_dataclass
    class XY:
        x: float
        y: float

    @dataclass(eq=False)
    class Ring(ai.Distribution):
        data_type = XY

        def sample_single(self, key):
            a = jax.random.uniform(key, minval=0, maxval=2 * jnp.pi)
            return XY(x=jnp.cos(a), y=jnp.sin(a))

        def logpdf_single(self, v):
            return jnp.zeros(())

    p = Theta.distribution({("x", "y"): Ring(), "z": dist.Normal(0.0, 1.0)})
    t = p.sample(key=4, N=100)
    np.testing.assert_allclose(t.x**2 + t.y**2, 1.0, rtol=1e-5)


def test_nested_joint_block_and_dependency_across_nesting():
    spins = Spins.distribution({("chi1", "chi2"): dist.MultivariateNormal(jnp.zeros(2), 0.01 * jnp.eye(2))})
    p = BBH.distribution(
        masses=Masses.distribution(m1=ai.conditional(lambda x: dist.Normal(30 + 100 * x["spins.chi1"], 1.0), on="spins.chi1")),
        spins=spins,
    )
    assert p.order == ["spins.(chi1, chi2)", "masses.m1"]
    b = p.sample(key=5, N=500)
    resid = b.masses.m1 - 30 - 100 * b.spins.chi1
    assert abs(float(resid.std()) - 1.0) < 0.1


def test_joint_block_validation():
    with pytest.raises(ValueError, match="generated once"):
        Theta.distribution({("x", "y"): dist.MultivariateNormal(MU, COV)}, x=dist.Normal(0, 1), z=dist.Normal(0, 1))
    with pytest.raises(TypeError, match="unknown field"):
        Theta.distribution({("x", "w"): dist.MultivariateNormal(MU, COV)}, z=dist.Normal(0, 1))
    with pytest.raises(ValueError, match="generated once"):
        Theta.distribution({("x", "y"): dist.MultivariateNormal(MU, COV), ("y", "z"): dist.MultivariateNormal(MU, COV)})
    with pytest.raises(TypeError, match="nested"):
        BBH.distribution({("masses", "spins"): dist.MultivariateNormal(MU, COV)})
    bad = Theta.distribution({("x", "y"): dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)), "z": dist.Normal(0, 1)})
    with pytest.raises(ValueError, match=r"event shape \(2,\)"):
        bad.sample(key=0)


@parameter_dataclass
class Vec:
    a: float = parameter(index=("k",))
    b: float


def test_numpyro_joint_needs_scalar_fields():
    with pytest.raises(ValueError, match="core axes"):
        Vec.distribution({("a", "b"): dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3))})


def test_joint_block_in_a_numpyro_model():
    p = joint_theta()

    def model():
        ai.sample("theta", p)

    post = ai.infer(model, num_warmup=300, num_samples=1500, seed=0)
    th = post.theta.theta
    assert th.batch_shape == (1, 1500)
    np.testing.assert_allclose(np.cov(np.stack([np.ravel(th.x), np.ravel(th.y)])), COV, atol=0.25)
