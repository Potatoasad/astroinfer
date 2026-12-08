from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax import Array

import astroinfer_core as ac
from astroinfer_core.axes import AxisError

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass
class Velocity:
    v: Array = ac.parameter(index=("direction",))


@ac.parameter_dataclass
class Mass:
    m: float


@dataclass(frozen=True)
class VelocityLaw(ac.Distribution[Velocity]):
    output_type = Velocity
    loc: Array
    scale: Array

    @property
    def unit_dim(self):
        return self.loc.shape[-1]

    def sample_single(self, key):
        return Velocity(self.loc + self.scale * jax.random.normal(key, self.loc.shape))

    def logpdf_single(self, value):
        return dist.Normal(self.loc, self.scale).log_prob(value.v).sum()

    def from_unit_single(self, u):
        return Velocity(self.loc + self.scale * jax.scipy.special.ndtri(u))


@dataclass(frozen=True)
class Simulator(ac.Distribution[Mass]):
    output_type = Mass
    loc: Array

    def sample_single(self, key):
        return Mass(m=self.loc + jax.random.normal(key))


def velocity_given_mass(mass):
    return Velocity.distribution(
        v=dist.MultivariateNormal(jnp.zeros(3), covariance_matrix=jnp.eye(3) / mass.m))


def test_custom_law_single_and_batched():
    law = VelocityLaw(loc=jnp.zeros(3), scale=jnp.ones(3))
    one = law.sample(key=0)
    assert one.batch_shape == () and one.v.shape == (3,)
    many = law.sample(key=0, N=7, axis="star")
    assert many.batch_axes == ("star",)
    lp = law.logpdf(many)
    assert lp.axes == ("star",)
    np.testing.assert_allclose(lp.values, dist.Normal(0, 1).log_prob(many.v).sum(-1))
    batched = VelocityLaw(loc=ac.with_axes(jnp.zeros((4, 3)), ("mass",)), scale=jnp.ones(3))
    assert batched.batch_axes == ("mass",)
    assert batched.sample(key=1).batch_axes == ("mass",)
    assert batched.sample(key=1, N=2).batch_axes == ("mass", "draw")
    u = ac.with_axes(jnp.full((5, 3), 0.5), ("node",))
    pts = law.from_unit(u)
    np.testing.assert_allclose(pts.v, 0.0, atol=1e-12)
    with pytest.raises(AxisError):
        law.from_unit(jnp.full((5, 3), 0.5))


def test_sampling_is_deterministic_and_the_draw_axis_is_fresh():
    law = VelocityLaw(loc=jnp.zeros(3), scale=jnp.ones(3))
    a = law.sample(key=3, N=4)
    b = law.sample(key=3, N=4)
    np.testing.assert_array_equal(a.v, b.v)
    assert not np.allclose(a.v[0], a.v[1])
    with pytest.raises(AxisError, match="already exists"):
        VelocityLaw(loc=ac.with_axes(jnp.zeros((2, 3)), ("draw",)), scale=jnp.ones(3)).sample(
            key=0, N=2, axis="draw")
    nested = VelocityLaw(loc=ac.with_axes(jnp.zeros((2, 3)), ("draw",)), scale=jnp.ones(3))
    assert nested.sample(key=0, N=2).batch_axes == ("draw", "draw_1")
    one = law.sample(key=0, N=1)
    assert one.batch_shape == (1,)
    jit_draw = jax.jit(lambda k: law.sample(key=k, N=4))(jax.random.key(3))
    np.testing.assert_allclose(jit_draw.v, a.v)


def test_capability_failures():
    sim = Simulator(loc=jnp.asarray(1.0))
    assert sim.sample(key=0, N=3).batch_shape == (3,)
    with pytest.raises(NotImplementedError, match="Simulator does not implement logpdf_single"):
        sim.logpdf(Mass(m=1.0))
    with pytest.raises(NotImplementedError):
        sim.from_unit(jnp.array([0.5]))


def test_conditional_factory():
    kernel = ac.conditional(velocity_given_mass, input_type=Mass, output_type=Velocity)
    law = kernel.condition(Mass(m=2.0))
    vs = law.sample(N=1000, axis="star", key=0)
    assert vs.batch_axes == ("star",)
    np.testing.assert_allclose(jnp.var(vs.v, axis=0), 0.5, rtol=0.15)
    masses = Mass(m=ac.with_axes(jnp.array([1.0, 4.0]), ("mass",)))
    batched = kernel.condition(masses)
    assert batched.batch_axes == ("mass",)
    v = Velocity(v=jnp.ones(3))
    direct = kernel.logpdf(v, masses)
    bound = batched.logpdf(v)
    np.testing.assert_allclose(direct.values, bound.values)
    np.testing.assert_allclose(direct.values[1], velocity_given_mass(Mass(m=4.0)).logpdf(v))
    s = kernel.sample(masses, key=0, N=3)
    assert s.batch_axes == ("mass", "draw")


def test_conditional_subclass_and_bound_law():
    class Shift(ac.ConditionalDistribution):
        input_type = Mass
        output_type = Mass

        def sample_single(self, inputs, key):
            return Mass(m=inputs.m + jax.random.normal(key))

        def logpdf_single(self, value, inputs):
            return dist.Normal(inputs.m, 1.0).log_prob(value.m)

    k = Shift()
    law = k.condition(Mass(m=ac.with_axes(jnp.arange(3.0), ("e",))))
    assert law.batch_axes == ("e",)
    np.testing.assert_allclose(law.logpdf(Mass(m=0.0)).values, dist.Normal(jnp.arange(3.0), 1.0).log_prob(0.0))
    assert law.sample(key=0).batch_axes == ("e",)


def test_independent_batches_need_distinct_names():
    law = VelocityLaw(loc=ac.with_axes(jnp.zeros((4, 3)), ("event",)), scale=jnp.ones(3))
    values = Velocity(v=ac.with_axes(jnp.zeros((5, 3)), ("draw",)))
    assert law.logpdf(values).axes == ("event", "draw")
    same = Velocity(v=ac.with_axes(jnp.zeros((4, 3)), ("event",)))
    assert law.logpdf(same).axes == ("event",)


def test_conditional_rejects_an_input_of_another_type():
    kernel = ac.conditional(velocity_given_mass, input_type=Mass, output_type=Velocity)
    with pytest.raises(TypeError, match="takes a Mass as its input, got a Velocity"):
        kernel.sample(Velocity(v=jnp.zeros(3)), key=0)
