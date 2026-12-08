import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax import Array

import astroinfer_core as ac
from astroinfer_core.axes import AxisError, NamedArray

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass
class Star:
    mass: float
    velocity: Array = ac.parameter(index=("direction",))


@ac.parameter_dataclass
class X:
    x: float


def normal_x(mu, sd=0.5):
    return X.distribution(x=dist.Normal(mu, sd))


def test_sobol_joint_dimension_and_reproducibility():
    p = Star.distribution(mass=dist.Uniform(0.5, 2.0),
                          velocity=dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)))
    a = ac.discretize(p, rule=ac.Sobol(1024), key=0)
    b = ac.discretize(p, rule=ac.Sobol(1024), key=0)
    assert a.n_points == 1024
    np.testing.assert_array_equal(a.points.mass, b.points.mass)
    np.testing.assert_allclose(ac.integrate(lambda s: 0.5 * s.mass * jnp.sum(s.velocity ** 2), over=a),
                               1.875, rtol=0.02)
    det = ac.discretize(p, rule=ac.Sobol(256, randomize=False))
    assert det.n_points == 256
    with pytest.raises(TypeError, match="random"):
        ac.discretize(p, rule=ac.Sobol(8))


def test_quadrature_tensor_counts_and_exactness():
    p = Star.distribution(mass=dist.Uniform(0.5, 2.0),
                          velocity=dist.MultivariateNormal(jnp.zeros(3), jnp.eye(3)))
    q = ac.discretize(p, rule=ac.Quadrature(8))
    assert q.n_points == 8 ** 4
    u = ac.discretize(dist.Uniform(0.0, 1.0), rule=ac.Quadrature(5))
    np.testing.assert_allclose(ac.integrate(lambda x: x ** 7, over=u), 1 / 8, rtol=1e-12)
    m = ac.discretize(dist.Normal(1.0, 2.0), rule=ac.Quadrature(6, family="matched"))
    np.testing.assert_allclose(ac.integrate(lambda x: x ** 4, over=m), 1 + 6 * 4 + 3 * 16, rtol=1e-12)
    um = ac.discretize(dist.Uniform(-1.0, 3.0), rule=ac.Quadrature(4, family="matched"))
    np.testing.assert_allclose(ac.integrate(lambda x: x ** 3, over=um), (3 ** 4 - 1) / 16, rtol=1e-12)
    two = ac.discretize(dist.Uniform(0.0, 1.0), rule=ac.Quadrature(5, axes=("a",)))
    assert two.integration_axes == ("a",)
    mid = ac.discretize(dist.Uniform(0.0, 1.0), rule=ac.Quadrature(10, family="midpoint"))
    np.testing.assert_allclose(ac.integrate(lambda x: x, over=mid), 0.5)
    sm = ac.discretize(p, rule=ac.Quadrature(3, family="matched"))
    assert sm.n_points == 3 * 27
    with pytest.raises(NotImplementedError, match="matched"):
        ac.discretize(dist.Gamma(2.0, 1.0), rule=ac.Quadrature(5, family="matched"))


def test_moving_nodes_and_weights_gradients():
    def f(mu):
        return ac.integrate(lambda x: x * x, over=dist.Normal(mu, 2.0),
                            rule=ac.Quadrature(8, family="matched"))

    np.testing.assert_allclose(jax.grad(f)(3.0), 6.0, rtol=1e-12)

    def g(mu):
        return ac.integrate(lambda x: x ** 2, over=dist.Normal(mu, 1.0), rule=ac.Sobol(4096), key=0)

    eps = 1e-5
    np.testing.assert_allclose(jax.grad(g)(0.7), (g(0.7 + eps) - g(0.7 - eps)) / (2 * eps), rtol=1e-6)


def test_mixture_budget_and_padding():
    mix = ac.mixture([normal_x(-1.0), normal_x(2.0), normal_x(5.0)], weights=jnp.array([0.2, 0.3, 0.5]))
    mu = ac.discretize(mix, rule=ac.MonteCarlo(10), key=0)
    assert mu.integration_axes == ("component", "node")
    assert mu.integration_layout.sizes == {"component": 3, "node": 4}
    lw = mu.log_weights.values
    assert np.isinf(lw[1, 3]) and np.isinf(lw[2, 3]) and np.isfinite(lw[0, 3])
    np.testing.assert_allclose(jax.scipy.special.logsumexp(lw, axis=1), jnp.log(jnp.array([0.2, 0.3, 0.5])))
    st = ac.discretize(mix, rule=ac.Stratified(ac.MonteCarlo(128)), key=0)
    assert st.integration_layout.sizes == {"component": 3, "node": 128}
    with pytest.raises(ValueError, match="budget"):
        ac.discretize(mix, rule=ac.MonteCarlo(2), key=0)
    with pytest.raises(NotImplementedError, match="transport"):
        ac.discretize(mix, rule=ac.Sobol(64, stratify=False), key=0)
    with pytest.raises(NotImplementedError, match="Stratified"):
        ac.discretize(mix, rule=ac.Quadrature(4))
    sob = ac.discretize(mix, rule=ac.Sobol(512), key=0)
    np.testing.assert_allclose(ac.integrate(lambda p: p.x, over=sob), 0.2 * -1 + 0.3 * 2 + 0.5 * 5, atol=5e-3)
    q = ac.discretize(mix, rule=ac.Stratified(ac.Quadrature(8, family="matched")))
    np.testing.assert_allclose(ac.integrate(lambda p: p.x, over=q), 2.9, rtol=1e-12)


def test_nested_mixtures():
    inner = ac.mixture([normal_x(5.0), normal_x(7.0)], weights=jnp.array([0.5, 0.5]))
    outer = ac.mixture([normal_x(-1.0), inner], weights=jnp.array([0.4, 0.6]))
    mu = ac.discretize(outer, rule=ac.Stratified(ac.Quadrature(8, family="matched")))
    np.testing.assert_allclose(ac.integrate(lambda p: p.x, over=mu), 0.4 * -1 + 0.6 * 6, rtol=1e-10)


def test_common_random_numbers():
    locs = jnp.array([0.0, 10.0, 20.0])
    law = X.distribution(x=dist.Normal(locs, 1.0), batch_axes=("mass",))
    shared = ac.discretize(law, rule=ac.MonteCarlo(16), key=0, share_over="mass")
    x = shared.points.field("x").transpose("mass", "node").values
    np.testing.assert_allclose(x[0], x[1] - 10.0, atol=1e-12)
    own = ac.discretize(law, rule=ac.MonteCarlo(16), key=0)
    y = own.points.field("x").transpose("mass", "node").values
    assert not np.allclose(y[0], y[1] - 10.0)
    with pytest.raises(AxisError):
        ac.discretize(law, rule=ac.MonteCarlo(4), key=0, share_over="event")


def test_axis_resolution():
    law = X.distribution(x=dist.Normal(jnp.zeros(2), 1.0), batch_axes=("node",))
    mu = ac.discretize(law, rule=ac.MonteCarlo(4), key=0)
    assert mu.integration_axes == ("node_1",) and mu.batch_axes == ("node",)
    grid = X.distribution(x=dist.Normal(jnp.zeros(2), 1.0), batch_axes=("grid",))
    with pytest.raises(AxisError, match="already exists"):
        ac.discretize(grid, rule=ac.MonteCarlo(4, axis="grid"), key=0)


def test_importance():
    target = dist.Normal(1.0, 1.0)
    rule = ac.Importance(dist.Normal(0.0, 2.0), ac.Quadrature(40, family="matched"))
    mu = ac.discretize(target, rule=rule)
    assert not mu.normalized
    np.testing.assert_allclose(mu.log_mass, 0.0, atol=1e-6)
    np.testing.assert_allclose(ac.integrate(lambda x: x, over=mu), 1.0, atol=1e-6)


@ac.parameter_dataclass
class Thing:
    m: float
    s: X


def test_mixture_fields_are_stratified():
    spin = ac.mixture([normal_x(0.0), normal_x(10.0)], weights=jnp.array([0.2, 0.8]))
    pop = Thing.distribution(m=dist.Normal(30.0, 5.0), s=spin)
    for rule in (ac.Sobol(256), ac.MonteCarlo(2000), ac.Stratified(ac.Quadrature(8, family="matched"))):
        mu = ac.discretize(pop, rule=rule, key=1)
        assert mu.integration_axes[0] == "component"
        np.testing.assert_allclose(ac.integrate(lambda t: t.s.x, over=mu), 8.0, atol=0.05)
    # Weights that depend on a batch axis stay a separate factor.
    f = ac.with_axes(jnp.array([0.1, 0.9]), ("hyper",))
    w = ac.with_axes(jnp.stack([f.values, 1 - f.values], -1), ("hyper", "component"))
    comps = ac.with_axes(ac.as_distribution(dist.Normal(jnp.array([0.0, 10.0]), 0.5)), ("component",))
    pop2 = Thing.distribution(m=dist.Normal(30.0, 5.0),
                              s=ac.mixture(X.distribution(x=comps), weights=w))
    mu2 = ac.discretize(pop2, rule=ac.Sobol(256), key=1)
    np.testing.assert_allclose(ac.integrate(lambda t: t.s.x, over=mu2).values, [9.0, 1.0], atol=0.03)
    assert pop.sample(key=0, N=5).batch_shape == (5,)


def test_performance_gate_compact_quadrature():
    """Gate 2 of the specification: mass=1000, component=20, spin_node=512."""
    K = 20
    comps = ac.with_axes(ac.as_distribution(dist.Normal(jnp.linspace(0, 1, K), 0.1)), ("component",))
    m = jnp.linspace(5.0, 100.0, 1000)
    logits = ac.with_axes(-((m[:, None] - jnp.linspace(5, 100, K)[None]) / 20.0) ** 2,
                          ("mass", "component"))
    mu = ac.discretize(ac.mixture(comps, logits=logits),
                       rule=ac.Stratified(ac.Quadrature(512, family="matched", axes="spin_node")))
    sizes = sorted(int(np.size(x)) for x in jax.tree_util.tree_leaves(mu))
    assert max(sizes) == 20_000, sizes                  # mixture weights over (mass, component)
    assert sizes.count(10_240) >= 2                     # nodes and node weights over (component, spin_node)
    assert sum(sizes) < 50_000                          # never the 10.24 million dense weights
    assert mu.n_points == 10_240 and mu.batch_layout.sizes == {"mass": 1000}
    out = mu.integrate(lambda x: x)
    assert out.axes == ("mass",)


def test_laws_from_map_get_independent_keys_however_written():
    """A law built in ai.map from Python floats is batched like one from arrays."""
    nodes = ac.with_axes(jnp.arange(4.0), ("mass_node",))
    for make in (lambda m: X.distribution(x=dist.Normal(0.5, 0.15)),
                 lambda m: X.distribution(x=dist.Normal(jnp.asarray(0.5), jnp.asarray(0.15)))):
        laws = ac.map(make, nodes)
        assert laws.batch_axes == ("mass_node",)
        x = ac.discretize(laws, rule=ac.Sobol(8), key=0).points.field("x").transpose("mass_node", "node").values
        assert not np.allclose(x[0], x[1])
        shared = ac.discretize(laws, rule=ac.Sobol(8), key=0, share_over="mass_node")
        y = shared.points.field("x").transpose("mass_node", "node").values
        np.testing.assert_allclose(y[0], y[1])
