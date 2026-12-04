"""Phase 3: mixtures, products and capability propagation.

Every single-object law below is written once and then used in larger
layouts without change.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import ndtri
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass


@parameter_dataclass
class Mass:
    m: float


@parameter_dataclass
class Spin:
    chi: float


@parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


@parameter_dataclass
class Node:
    r: float = parameter(index=("k",))


@dataclass(eq=False)
class Gauss(ai.Distribution):
    """ONE spin from a normal distribution."""

    mu: jax.Array = None
    sigma: jax.Array = None
    data_type = Spin
    unit_dim = 1

    def sample_single(self, key):
        return Spin(chi=self.mu + self.sigma * jax.random.normal(key))

    def logpdf_single(self, s):
        return norm.logpdf(s.chi, self.mu, self.sigma)

    def from_unit_single(self, u):
        return Spin(chi=self.mu + self.sigma * ndtri(u[0]))


@dataclass(eq=False)
class MassPop(ai.Distribution):
    """ONE mass, uniform on [5, 50]."""

    data_type = Mass
    unit_dim = 1

    def sample_single(self, key):
        return Mass(m=jax.random.uniform(key, minval=5.0, maxval=50.0))

    def logpdf_single(self, x):
        return jnp.where((x.m > 5) & (x.m < 50), -jnp.log(45.0), -jnp.inf)

    def from_unit_single(self, u):
        return Mass(m=5 + 45 * u[0])


class SpinGivenMass(ai.ConditionalDistribution):
    """ONE spin centred on m / 50."""

    parameter_type = Mass
    data_type = Spin
    unit_dim = 1

    def sample_single(self, mass, key):
        return Spin(chi=mass.m / 50 + 0.1 * jax.random.normal(key))

    def logpdf_single(self, s, mass):
        return norm.logpdf(s.chi, mass.m / 50, 0.1)

    def from_unit_single(self, u, mass):
        return Spin(chi=mass.m / 50 + 0.1 * ndtri(u[0]))


class TiltsNoTransport(ai.Distribution):
    """Sampling and density, but no transport."""

    data_type = Spin

    def sample_single(self, key):
        return Spin(chi=jax.random.uniform(key, minval=-1.0, maxval=1.0))

    def logpdf_single(self, s):
        return jnp.where(jnp.abs(s.chi) < 1, -jnp.log(2.0), -jnp.inf)


class SampleOnly(ai.Distribution):
    data_type = Spin

    def sample_single(self, key):
        return Spin(chi=jax.random.normal(key))


def gauss_components(mu, axis="component", sigma=0.5):
    return ai.map(lambda m: Gauss(mu=m, sigma=jnp.asarray(sigma)), ai.NamedArray(mu, (axis,)))


# ============================================================
# Products
# ============================================================

def test_independent_product_density_and_split():
    p = ai.product(MassPop(), Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(1.0)), combine=Binary)
    assert isinstance(p, ai.ProductMeasure)
    assert p.capabilities == {"sample", "logpdf", "transport"}
    b = p.sample(key=0, N=7)
    assert isinstance(b, Binary) and b.batch_shape == (7,)
    ref = -jnp.log(45.0) + norm.logpdf(b.spin.chi, 0.0, 1.0)
    np.testing.assert_allclose(p.logpdf(b), ref, rtol=1e-6)


def test_conditional_product_matches_factors_and_normalizes():
    p = ai.product(MassPop(), SpinGivenMass(), combine=Binary)
    b = p.sample(key=1, N=50)
    ref = -jnp.log(45.0) + norm.logpdf(b.spin.chi, b.mass.m / 50, 0.1)
    np.testing.assert_allclose(p.logpdf(b), ref, rtol=1e-6)
    # Normalization on a grid covering the support.
    m = jnp.linspace(5.0, 50.0, 400)
    chi = jnp.linspace(-1.0, 2.0, 600)
    M, C = jnp.meshgrid(m, chi, indexing="ij")
    grid = Binary(mass=Mass(m=M), spin=Spin(chi=C))
    dens = jnp.exp(p.logpdf(grid))
    total = jnp.trapezoid(jnp.trapezoid(dens, chi, axis=1), m)
    np.testing.assert_allclose(total, 1.0, atol=5e-3)
    # The draws follow the conditional structure.
    big = p.sample(key=2, N=4000)
    resid = big.spin.chi - big.mass.m / 50
    assert abs(float(resid.mean())) < 0.01 and abs(float(resid.std()) - 0.1) < 0.01


def test_kernel_as_function_and_kernel_at():
    p = ai.product(MassPop(), lambda mass: Gauss(mu=mass.m / 50, sigma=jnp.asarray(0.1)),
                   combine=Binary)
    b = p.sample(key=3, N=20)
    q = ai.product(MassPop(), SpinGivenMass(), combine=Binary)
    np.testing.assert_allclose(p.logpdf(b), q.logpdf(b), rtol=1e-6)
    assert "transport" not in p.capabilities
    k = q.kernel_at(Mass(m=jnp.asarray(25.0)))
    np.testing.assert_allclose(k.logpdf(Spin(chi=jnp.asarray(0.5))), norm.logpdf(0.5, 0.5, 0.1), rtol=1e-6)


def test_product_transport_pushes_uniforms_forward():
    p = ai.product(MassPop(), SpinGivenMass(), combine=Binary)
    assert p.unit_dim == 2
    u = jax.random.uniform(jax.random.key(4), (5000, 2))
    b = p.from_unit(u)
    assert b.batch_shape == (5000,)
    np.testing.assert_allclose(b.mass.m, 5 + 45 * u[:, 0], rtol=1e-6)
    resid = b.spin.chi - b.mass.m / 50
    assert abs(float(resid.std()) - 0.1) < 0.01


def test_product_with_numpyro_outer_and_named_unit_points():
    @parameter_dataclass
    class Pair:
        x: float
        spin: Spin

    p = ai.product(dist.Normal(1.0, 2.0), Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(1.0)),
                   combine=Pair)
    assert p.unit_dim == 2
    v = p.sample(key=0, N=4)
    np.testing.assert_allclose(
        p.logpdf(v), norm.logpdf(v.x, 1.0, 2.0) + norm.logpdf(v.spin.chi, 0.0, 1.0), rtol=1e-6
    )
    u = ai.NamedArray(jnp.full((3, 2), 0.5), ("node",))
    out = p.from_unit(u)
    assert out.batch_sizes == {"node": 3}
    np.testing.assert_allclose(out.x, 1.0, atol=1e-6)


def test_nested_products():
    @parameter_dataclass
    class Triple:
        binary: Binary
        z: Spin

    inner = ai.product(MassPop(), SpinGivenMass(), combine=Binary)
    outer = ai.product(inner, Gauss(mu=jnp.asarray(1.0), sigma=jnp.asarray(0.2)), combine=Triple)
    t = outer.sample(key=5, N=10)
    ref = inner.logpdf(t.binary) + norm.logpdf(t.z.chi, 1.0, 0.2)
    np.testing.assert_allclose(outer.logpdf(t), ref, rtol=1e-6)
    assert outer.unit_dim == 3


def test_product_conditional_on_shared_hyperparameters():
    @parameter_dataclass
    class Hyper:
        width: float

    class SpinGiven(ai.ConditionalDistribution):
        parameter_type = {"mass": Mass, "L": Hyper}
        data_type = Spin

        def sample_single(self, *, mass, L, key):
            return Spin(chi=mass.m / 50 + L.width * jax.random.normal(key))

        def logpdf_single(self, s, *, mass, L):
            return norm.logpdf(s.chi, mass.m / 50, L.width)

    p = ai.product(MassPop(), SpinGiven(), combine=Binary)
    assert p._condition_schema().names == ("L",)
    L = Hyper(width=jnp.array([0.05, 0.1, 0.2]), batch_axes=("hyper",))
    b = p.sample(L=L, key=0, N=2000, axis="draw")
    assert b.batch_sizes == {"hyper": 3, "draw": 2000}
    resid = b.spin.field("chi") - b.mass.field("m") / 50
    sd = resid.values.std(axis=1)
    np.testing.assert_allclose(sd, [0.05, 0.1, 0.2], rtol=0.1)
    lp = p.logpdf(b, L=L)
    assert lp.axes == ("hyper", "draw")


def test_product_without_inverse_has_no_density():
    p = ai.product(MassPop(), SpinGivenMass(), combine=lambda x, y: x.m + y.chi)
    assert p.capabilities == {"sample", "transport"}
    assert p.sample(key=0, N=3).shape == (3,)
    with pytest.raises(ai.CapabilityError, match="pass split="):
        p.logpdf(jnp.zeros(3))


# ============================================================
# Mixtures
# ============================================================

def test_homogeneous_mixture_density_and_sampling():
    mu = jnp.array([-1.0, 0.0, 2.0])
    w = ai.NamedArray(jnp.array([0.2, 0.3, 0.5]), ("component",))
    mix = ai.mixture(gauss_components(mu), weights=w)
    assert mix.batch_axes == () and mix.n_components == 3
    x = Spin(chi=jnp.array([0.0, 1.0, 2.5]))
    ref = jnp.log(sum(wk * norm.pdf(x.chi, m, 0.5) for wk, m in zip(w.values, mu)))
    np.testing.assert_allclose(mix.logpdf(x), ref, rtol=1e-5)
    s = mix.sample(key=0, N=20000)
    np.testing.assert_allclose(s.chi.mean(), float(w.values @ mu), atol=0.03)


def test_heterogeneous_mixture_with_labels():
    with pytest.raises(TypeError, match="same output type"):
        ai.mixture([Gauss(mu=0.0, sigma=1.0), MassPop()], weights=jnp.array([0.5, 0.5]))
    mix = ai.mixture(
        {"narrow": Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.1)),
         "broad": Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(1.0))},
        weights={"narrow": 0.3, "broad": 0.7},
    )
    s = Spin(chi=jnp.array([0.0, 0.5]))
    ref = jnp.log(0.3 * norm.pdf(s.chi, 0, 0.1) + 0.7 * norm.pdf(s.chi, 0, 1))
    np.testing.assert_allclose(mix.logpdf(s), ref, rtol=1e-5)
    assert [label for label, _ in mix._items()] == ["narrow", "broad"]


def test_numpyro_components():
    mix = ai.mixture([dist.Normal(-1.0, 0.5), dist.Normal(1.0, 0.5)], weights=jnp.array([0.4, 0.6]))
    x = jnp.array([-1.0, 0.0, 1.0])
    ref = jnp.log(0.4 * norm.pdf(x, -1, 0.5) + 0.6 * norm.pdf(x, 1, 0.5))
    # A raw array is ONE value; a NamedArray's named axis is a batch.
    np.testing.assert_allclose(mix.logpdf(ai.NamedArray(x, ("point",))).values, ref, rtol=1e-5)
    np.testing.assert_allclose(mix.logpdf(x[0]), ref[0], rtol=1e-5)


def test_conditional_mixture_probabilities():
    comps = gauss_components(jnp.array([-1.0, 0.0, 2.0]))
    mix = ai.mixture(comps, weights=lambda node: node.r, parameter_type=Node)
    nodes = Node(r=jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), batch_axes=("node",))
    means = mix.sample(nodes, key=1, N=2000, axis="draw").field("chi").mean("draw").values
    np.testing.assert_allclose(means, [-1.0, 2.0], atol=0.05)
    lp = mix.logpdf(Spin(chi=jnp.asarray(2.0)), nodes)
    np.testing.assert_allclose(lp.values, norm.logpdf(2.0, jnp.array([-1.0, 2.0]), 0.5), rtol=1e-5)


def test_event_batched_mixture_pairs_with_event_data():
    mu = ai.NamedArray(jnp.array([[-1.0, 0.0, 2.0], [3.0, 4.0, 5.0]]), ("event", "component"))
    comps = ai.map(lambda m: Gauss(mu=m, sigma=jnp.asarray(0.5)), mu)
    w = ai.NamedArray(jnp.array([[0.2, 0.3, 0.5], [0.5, 0.25, 0.25]]), ("event", "component"))
    mix = ai.mixture(comps, weights=w)
    assert mix.batch_sizes == {"event": 2}
    x = Spin(chi=jnp.array([0.0, 4.0]), batch_axes=("event",))
    ref = [
        jnp.log(jnp.sum(w.values[e] * norm.pdf(x.chi[e], mu.values[e], 0.5))) for e in range(2)
    ]
    np.testing.assert_allclose(mix.logpdf(x).values, ref, rtol=1e-5)
    # Stacking per-event mixtures gives the same object.
    per_event = [
        ai.mixture(gauss_components(mu.values[e]), weights=w.values[e]) for e in range(2)
    ]
    stacked = ai.stack(per_event, axis="event")
    np.testing.assert_allclose(stacked.logpdf(x).values, ref, rtol=1e-5)


def test_mixture_gradient_with_respect_to_named_weights_under_jit():
    comps = gauss_components(jnp.array([-1.0, 0.0, 2.0]))
    x = Spin(chi=jnp.array([0.0, 1.0]), batch_axes=("event",))

    @jax.jit
    def f(v):
        mix = ai.mixture(comps, weights=ai.NamedArray(v, ("component",)))
        return mix.logpdf(x).sum("event").values

    v = jnp.array([0.2, 0.3, 0.5])
    g = jax.grad(f)(v)
    eps = 1e-3
    fd = [(f(v.at[k].add(eps)) - f(v.at[k].add(-eps))) / (2 * eps) for k in range(3)]
    np.testing.assert_allclose(g, fd, rtol=1e-2)


def test_shared_component_membership():
    """mixture(product, product) keeps one label for both fields; the product
    of mixtures draws them independently."""
    def pair(mu):
        return ai.product(
            Gauss(mu=jnp.asarray(mu), sigma=jnp.asarray(0.1)),
            Gauss(mu=jnp.asarray(mu), sigma=jnp.asarray(0.1)),
            combine=PairSpins,
        )

    joint = ai.mixture([pair(-1.0), pair(1.0)], weights=jnp.array([0.5, 0.5]))
    a = joint.sample(key=0, N=4000)
    assert float(jnp.mean(jnp.sign(a.a.chi) == jnp.sign(a.b.chi))) > 0.99

    m = ai.mixture(
        [Gauss(mu=jnp.asarray(-1.0), sigma=jnp.asarray(0.1)),
         Gauss(mu=jnp.asarray(1.0), sigma=jnp.asarray(0.1))],
        weights=jnp.array([0.5, 0.5]),
    )
    indep = ai.product(m, m, combine=PairSpins)
    b = indep.sample(key=0, N=4000)
    assert abs(float(jnp.mean(jnp.sign(b.a.chi) == jnp.sign(b.b.chi))) - 0.5) < 0.05
    # Densities differ accordingly: joint has no mass at mixed signs.
    mixed = PairSpins(a=Spin(chi=jnp.asarray(-1.0)), b=Spin(chi=jnp.asarray(1.0)))
    assert joint.logpdf(mixed) < indep.logpdf(mixed) - 50


@parameter_dataclass
class PairSpins:
    a: Spin
    b: Spin


def test_nested_mixture_of_homogeneous_mixtures():
    inner = ai.map(
        lambda c: ai.mixture(
            gauss_components(c + jnp.array([-0.5, 0.5]), axis="sub", sigma=0.3),
            weights=jnp.array([0.5, 0.5]), axis="sub",
        ),
        ai.NamedArray(jnp.array([0.0, 10.0]), ("component",)),
    )
    assert inner.batch_sizes == {"component": 2}
    outer = ai.mixture(inner, weights=jnp.array([0.3, 0.7]))
    z = Spin(chi=jnp.array([0.0, 10.5]))
    ref = jnp.log(
        sum(wc * 0.5 * norm.pdf(z.chi, c + d, 0.3)
            for c, wc in [(0.0, 0.3), (10.0, 0.7)] for d in (-0.5, 0.5))
    )
    np.testing.assert_allclose(outer.logpdf(z), ref, rtol=1e-5)
    np.testing.assert_allclose(outer.sample(key=0, N=8000).chi.mean(), 7.0, atol=0.15)


def test_mixture_of_products_with_conditional_kernels():
    comps = [
        ai.product(MassPop(), SpinGivenMass(), combine=Binary),
        ai.product(MassPop(), Gauss(mu=jnp.asarray(-0.5), sigma=jnp.asarray(0.05)), combine=Binary),
    ]
    mix = ai.mixture(comps, weights=jnp.array([0.25, 0.75]))
    b = mix.sample(key=0, N=100)
    ref = jnp.logaddexp(jnp.log(0.25) + comps[0].logpdf(b), jnp.log(0.75) + comps[1].logpdf(b))
    np.testing.assert_allclose(mix.logpdf(b), ref, rtol=1e-5)


# ============================================================
# Capabilities
# ============================================================

def test_capability_detection():
    assert Gauss(mu=0.0, sigma=1.0).capabilities == {"sample", "logpdf", "transport"}
    assert TiltsNoTransport().capabilities == {"sample", "logpdf"}
    assert SampleOnly().capabilities == {"sample"}
    assert ai.as_distribution(dist.Normal(0, 1)).capabilities == {"sample", "logpdf", "transport"}
    assert "transport" not in ai.as_distribution(dist.Dirichlet(jnp.ones(3))).capabilities
    with pytest.raises(ai.CapabilityError, match="density evaluation"):
        SampleOnly().logpdf(Spin(chi=jnp.asarray(0.0)))


def test_capability_error_reports_the_path():
    tilts = ai.mixture(
        {"aligned": Gauss(mu=jnp.asarray(1.0), sigma=jnp.asarray(0.1)),
         "isotropic": TiltsNoTransport()},
        weights=jnp.array([0.5, 0.5]),
    )
    sub = ai.product(MassPop(), tilts, combine=Binary)
    with pytest.raises(ai.CapabilityError) as info:
        sub.from_unit(jnp.full(3, 0.5))
    msg = str(info.value)
    assert "requires a unit-cube transport" in msg
    assert "Product" in msg and "Kernel: Mixture" in msg
    assert "no transport" in msg

    only = ai.mixture({"a": SampleOnly(), "b": Gauss(mu=0.0, sigma=1.0)}, weights=jnp.array([0.5, 0.5]))
    outer = ai.product(MassPop(), only, combine=Binary)
    with pytest.raises(ai.CapabilityError) as info:
        outer.logpdf(outer.sample(key=0, N=2))
    msg = str(info.value)
    assert "Kernel: Mixture" in msg and "a" in msg.splitlines()[4]
    assert "SampleOnly supports sampling, but does not implement density evaluation" in msg


def test_mixture_and_product_are_pytrees():
    comps = gauss_components(jnp.array([-1.0, 1.0]))
    mix = ai.mixture(comps, weights=jnp.array([0.5, 0.5]))
    p = ai.product(MassPop(), SpinGivenMass(), combine=Binary)
    for obj in (mix, p):
        leaves, tree = jax.tree_util.tree_flatten(obj)
        again = jax.tree_util.tree_unflatten(tree, leaves)
        assert type(again) is type(obj)

    traces = []

    @jax.jit
    def f(m):
        traces.append(1)
        return m.logpdf(Spin(chi=jnp.asarray(0.3)))

    f(mix)
    f(ai.mixture(gauss_components(jnp.array([0.0, 2.0])), weights=jnp.array([0.1, 0.9])))
    assert len(traces) == 1
