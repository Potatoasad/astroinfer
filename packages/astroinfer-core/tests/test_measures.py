import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import astroinfer_core as ac
from astroinfer_core.axes import AxisError, NamedArray

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass
class Star:
    mass: float
    velocity: Array = ac.parameter(index=("direction",))


def _compact():
    masses = ac.with_axes(jnp.linspace(0.5, 2.0, 100), ("mass_node",))
    vel = ac.with_axes(jax.random.normal(jax.random.key(1), (200, 3)), ("v_node",))
    return ac.DiscreteMeasure(
        Star(mass=masses, velocity=vel),
        (ac.with_axes(jnp.full((100,), -jnp.log(100.0)), ("mass_node",)),
         ac.with_axes(jnp.full((200,), -jnp.log(200.0)), ("v_node",))),
        ("mass_node", "v_node"), normalized=True)


def test_compact_points_and_factors():
    mu = _compact()
    assert mu.n_points == 20000 and mu.integration_layout.shape == (100, 200)
    assert sum(np.size(x) for x in jax.tree_util.tree_leaves(mu.points)) == 700
    assert sum(np.size(f.values) for f in mu.log_weight_factors) == 300
    np.testing.assert_allclose(mu.log_mass, 0.0, atol=1e-12)
    e = mu.integrate(lambda s: s.mass * jnp.sum(s.velocity ** 2))
    dense = np.mean(np.asarray(mu.points.mass)[:, None]
                    * np.sum(np.asarray(mu.points.velocity) ** 2, -1)[None, :])
    np.testing.assert_allclose(e, dense, rtol=1e-12)
    assert mu.log_weights.shape == (100, 200)


def test_mass_preserved_and_normalize_explicit():
    pts = ac.with_axes(jnp.arange(4.0), ("node",))
    mu = ac.DiscreteMeasure(pts, jnp.log(jnp.array([1.0, 2.0, 3.0, 4.0])), ("node",))
    assert not mu.normalized
    np.testing.assert_allclose(mu.log_mass, jnp.log(10.0))
    n = mu.normalize()
    assert n.normalized
    np.testing.assert_allclose(n.integrate(lambda x: x), (0 * 1 + 1 * 2 + 2 * 3 + 3 * 4) / 10.0)
    np.testing.assert_allclose(mu.integrate(lambda x: 1.0), 10.0)


def test_axes_retained_and_weight_only_axes():
    pts = ac.with_axes(jnp.arange(6.0).reshape(2, 3), ("event", "node"))
    mu = ac.DiscreteMeasure.from_samples(pts, ("node",))
    out = mu.integrate(lambda x: x)
    assert out.axes == ("event",)
    np.testing.assert_allclose(out.values, [1.0, 4.0])
    # A point repeated along an axis carried by the weights only.
    rep = ac.DiscreteMeasure(ac.with_axes(jnp.arange(3.0), ("node",)),
                             (ac.with_axes(jnp.log(jnp.array([1.0, 3.0])), ("copy",)),),
                             ("node", "copy"))
    np.testing.assert_allclose(rep.integrate(lambda x: x), 4.0 * (0 + 1 + 2))
    np.testing.assert_allclose(rep.log_mass, jnp.log(12.0))


def test_zero_mass_and_padding():
    pts = ac.with_axes(jnp.array([1.0, 2.0, jnp.nan]), ("node",))
    w = jnp.array([0.0, 0.0, -jnp.inf])
    mu = ac.DiscreteMeasure(ac.with_axes(jnp.array([1.0, 2.0, 1e6]), ("node",)), w, ("node",))
    np.testing.assert_allclose(mu.integrate(lambda x: x), 3.0)
    zero = ac.DiscreteMeasure(pts, jnp.full(3, -jnp.inf), ("node",))
    assert zero.log_mass == -jnp.inf
    with pytest.raises(ValueError, match="zero"):
        zero.normalize()
    with pytest.raises(ValueError):
        zero.sample(key=0)
    m = ac.marginalize(lambda x: 0.0, over=zero)
    assert not bool(m.valid)
    g = jax.grad(lambda s: ac.DiscreteMeasure(ac.with_axes(jnp.array([1.0, 2.0, 0.0]), ("node",)),
                                              jnp.array([0.0, 0.0, -jnp.inf]), ("node",)
                                              ).integrate(lambda x: jnp.sqrt(x) * s))(1.0)
    assert np.isfinite(g)


def test_reweight_and_log_integrate():
    pts = ac.with_axes(jnp.linspace(-3, 3, 7), ("node",))
    mu = ac.DiscreteMeasure.from_samples(pts, ("node",))
    rw = mu.reweight(lambda x: -0.5 * x ** 2)
    assert not rw.normalized
    np.testing.assert_allclose(rw.log_mass, jax.scipy.special.logsumexp(-0.5 * pts.values ** 2) - jnp.log(7))
    np.testing.assert_allclose(mu.log_integrate(lambda x: -0.5 * x ** 2), rw.log_mass)
    batch = ac.with_axes(jnp.array([0.0, 1.0]), ("event",))
    rw2 = mu.reweight(log_values=ac.map(lambda b, x: -(x - b) ** 2, batch, pts))
    assert rw2.batch_axes == ("event",)
    with pytest.raises(TypeError):
        mu.reweight()


def test_sample_and_from_samples():
    pts = ac.with_axes(jnp.array([10.0, 20.0]), ("node",))
    mu = ac.DiscreteMeasure(pts, jnp.log(jnp.array([1.0, 3.0])), ("node",))
    s = mu.sample(key=0, N=4000)
    assert s.axes == ("draw",)
    np.testing.assert_allclose(jnp.mean(s.values == 20.0), 0.75, atol=0.03)
    with pytest.raises(ValueError):
        ac.DiscreteMeasure.from_samples(ac.with_axes(jnp.zeros(0), ("node",)), ("node",))
    with pytest.raises(TypeError, match="named"):
        ac.DiscreteMeasure(jnp.zeros(3), jnp.zeros(3), ("node",))
    with pytest.raises(AxisError):
        ac.DiscreteMeasure(pts, jnp.zeros(5), ("node",))


def test_display_does_not_materialize():
    mu = _compact()
    html = mu._repr_html_()
    assert "mass_node" in html and "integrated" in html
    assert "20000" in html or "20,000" in html or "points" in html
