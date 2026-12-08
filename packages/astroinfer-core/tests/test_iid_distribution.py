"""law.iid(n): one realization is n independent draws of law."""
import jax

jax.config.update("jax_enable_x64", True)

import astroinfer_core as ac
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from astroinfer_core.axes import AxisError, with_axes
from astroinfer_core.distributions import conditional
from astroinfer_core.iid import IIDConditionalDistribution, IIDDistribution, iid
from astroinfer_core.parameters import parameter
from jax.scipy.special import ndtri
from numpyro.distributions import constraints


@ac.parameter_dataclass
class Point:
    x: float = parameter(support=constraints.real)


@ac.parameter_dataclass
class Pair:
    points: Point = parameter(index="member")


@ac.parameter_dataclass
class BlackHole:
    mass: float
    spin: jax.Array = parameter(index="xyz")


@ac.parameter_dataclass
class Binary:
    blackholes: BlackHole = parameter(index="A or B")
    distance: float


@ac.parameter_dataclass
class Hyper:
    mu: float


BASE = Point.distribution(x=dist.Normal(0.0, 1.0))
PAIR = BASE.iid(2)
JOINT = Pair.distribution(points=PAIR)
COND = conditional(lambda L: Point.distribution(x=dist.Normal(L.mu, 1.0)), input_type=Hyper,
                   output_type=Point)


def test_one_realization_is_the_whole_collection():
    one = PAIR.sample(key=0)
    assert isinstance(PAIR, IIDDistribution) and PAIR.output_type is Point
    assert isinstance(one, Point) and one.batch_shape == () and one.x.shape == (2,)
    assert one.x[0] != one.x[1]                          # independent keys
    lp = PAIR.logpdf(one)
    assert jnp.shape(lp) == ()
    np.testing.assert_allclose(lp, dist.Normal(0.0, 1.0).log_prob(one.x).sum(), rtol=1e-12)


def test_many_realizations_are_a_batch_of_collections():
    draws = PAIR.sample(key=0, N=100)
    assert draws.batch_axes == ("draw",) and draws.x.shape == (100, 2)
    lp = PAIR.logpdf(draws)
    assert lp.axes == ("draw",) and lp.shape == (100,)
    np.testing.assert_allclose(lp.values, dist.Normal(0.0, 1.0).log_prob(draws.x).sum(-1), rtol=1e-12)


def test_nested_field_absorbs_the_members():
    """The regression the feature exists for: members are core dimensions of the field."""
    draws = JOINT.sample(key=0, N=100)
    assert draws.batch_shape == (100,)
    assert draws.points.x.shape == (100, 2)
    expected = dist.Normal(0.0, 1.0).log_prob(draws.points.x).sum(axis=-1)
    np.testing.assert_allclose(JOINT.logpdf(draws).values, expected, rtol=1e-12)
    assert JOINT.sample(key=0).points.x.shape == (2,)


def test_existing_core_dimensions_are_kept():
    bh = BlackHole.distribution(mass=dist.Uniform(5.0, 50.0), spin=dist.Normal(jnp.zeros(3), 0.3))
    binary = Binary.distribution(blackholes=bh.iid(2, axis="A or B"), distance=dist.Uniform(1.0, 2.0))
    one = binary.sample(key=1)
    assert one.blackholes.mass.shape == (2,) and one.blackholes.spin.shape == (2, 3)
    draws = binary.sample(key=1, N=50)
    assert draws.batch_shape == (50,)
    assert draws.blackholes.mass.shape == (50, 2) and draws.blackholes.spin.shape == (50, 2, 3)
    expected = (dist.Uniform(5.0, 50.0).log_prob(draws.blackholes.mass).sum(-1)
                + dist.Normal(0.0, 0.3).log_prob(draws.blackholes.spin).sum((-1, -2))
                + dist.Uniform(1.0, 2.0).log_prob(draws.distance))
    np.testing.assert_allclose(binary.logpdf(draws).values, expected, rtol=1e-12)


def test_multidimensional_collection():
    grid = BASE.iid((3, 4))
    one = grid.sample(key=2)
    assert one.x.shape == (3, 4)
    np.testing.assert_allclose(grid.logpdf(one), dist.Normal(0.0, 1.0).log_prob(one.x).sum(), rtol=1e-12)
    assert len(np.unique(np.asarray(one.x))) == 12
    assert grid.sample(key=2, N=5).x.shape == (5, 3, 4)


def test_array_valued_law():
    law = iid(dist.Normal(1.0, 2.0), 3)
    one = law.sample(key=0)
    assert one.shape == (3,)
    np.testing.assert_allclose(law.logpdf(one), dist.Normal(1.0, 2.0).log_prob(one).sum(), rtol=1e-12)
    many = law.sample(key=0, N=7)
    assert many.axes == ("draw",) and many.shape == (7, 3)
    assert law.logpdf(many).shape == (7,)


def test_conditional_members_share_the_input():
    law = COND.iid(2)
    assert isinstance(law, IIDConditionalDistribution) and law.input_type is Hyper
    one = law.sample(Hyper(mu=5.0), key=0)
    assert one.x.shape == (2,) and one.x[0] != one.x[1]
    np.testing.assert_allclose(law.logpdf(one, Hyper(mu=5.0)),
                               dist.Normal(5.0, 1.0).log_prob(one.x).sum(), rtol=1e-12)


def test_batched_inputs_give_one_collection_each():
    law = COND.iid(2)
    hyper = Hyper(mu=with_axes(jnp.array([0.0, 100.0]), ("h",)))
    draws = law.sample(hyper, key=0)
    assert draws.batch_axes == ("h",) and draws.x.shape == (2, 2)
    assert np.all(np.abs(np.asarray(draws.x[1]) - 100.0) < 10)
    lp = law.logpdf(draws, hyper)
    assert lp.axes == ("h",)
    expected = dist.Normal(jnp.array([[0.0], [100.0]]), 1.0).log_prob(draws.x).sum(-1)
    np.testing.assert_allclose(lp.values, expected, rtol=1e-12)


def test_binding_before_or_after_is_the_same_law():
    h = Hyper(mu=2.0)
    a, b = COND.iid(2).condition(h), COND.condition(h).iid(2)
    xa, xb = a.sample(key=3, N=10), b.sample(key=3, N=10)
    np.testing.assert_allclose(xa.x, xb.x)
    np.testing.assert_allclose(a.logpdf(xa).values, b.logpdf(xa).values, rtol=1e-12)


def test_jit_and_grad():
    law = COND.iid(2)
    one = law.sample(Hyper(mu=0.5), key=4)
    f = jax.jit(lambda mu: law.logpdf(one, Hyper(mu=mu)))
    np.testing.assert_allclose(f(0.5), law.logpdf(one, Hyper(mu=0.5)), rtol=1e-12)
    g = jax.grad(lambda mu: law.logpdf(one, Hyper(mu=mu)))(0.5)
    np.testing.assert_allclose(g, jnp.sum(one.x - 0.5), rtol=1e-10)
    s = jax.jit(lambda k: PAIR.sample(key=k))(jax.random.key(0))
    assert s.x.shape == (2,)


def test_unit_transport_gives_each_member_its_own_block():
    assert PAIR.unit_dim == 2 and BASE.iid((3, 4)).unit_dim == 12
    u = jnp.array([0.1, 0.8])
    np.testing.assert_allclose(PAIR.from_unit_single(u).x, ndtri(u), rtol=1e-12)
    bh = BlackHole.distribution(mass=dist.Uniform(5.0, 50.0), spin=dist.Normal(jnp.zeros(3), 1.0))
    u = jnp.linspace(0.05, 0.95, 8)
    one = bh.iid(2).from_unit_single(u)
    np.testing.assert_allclose(one.mass, 5.0 + 45.0 * u[jnp.array([0, 4])], rtol=1e-12)
    np.testing.assert_allclose(one.spin, ndtri(u.reshape(2, 4)[:, 1:]), rtol=1e-10)
    law = COND.iid(2)
    np.testing.assert_allclose(law.from_unit_single(jnp.array([0.5, 0.5]), Hyper(mu=3.0)).x, 3.0)


def test_supports_pass_through():
    bounded = Point.distribution(x=dist.Uniform(0.0, 1.0)).iid(2)
    assert isinstance(bounded.leaf_supports()["x"], constraints.interval)


@pytest.mark.parametrize("n, err", [(0, ValueError), (-2, ValueError), ((), ValueError),
                                    ("two", TypeError), ((2, 0), ValueError)])
def test_invalid_shapes(n, err):
    with pytest.raises(err, match="iid needs"):
        BASE.iid(n)


def test_invalid_axes():
    with pytest.raises(ValueError, match="needs 2 axis names"):
        BASE.iid((2, 3), axis="a")
    with pytest.raises(AxisError, match="Repeated"):
        BASE.iid((2, 3), axis=("a", "a"))


def test_nested_field_checks_the_collection():
    with pytest.raises(AxisError, match="index"):
        Pair.distribution(points=BASE.iid((2, 3)))
    with pytest.raises(AxisError, match="'member'"):
        Pair.distribution(points=BASE.iid(2, axis="other"))
    Pair.distribution(points=BASE.iid(2, axis="member"))

    @ac.parameter_dataclass
    class Single:
        point: Point

    with pytest.raises(AxisError, match="no index"):
        Single.distribution(point=PAIR)


def test_value_without_the_member_dimensions_is_rejected():
    with pytest.raises(ValueError, match="iid collection of shape"):
        PAIR.logpdf_single(Point(x=0.3))


def test_display():
    html = Pair.distribution(points=BASE.iid(2, axis="member"))._repr_html_()
    assert "2 iid draws" in html and "Base distribution" in html and "member" in html
