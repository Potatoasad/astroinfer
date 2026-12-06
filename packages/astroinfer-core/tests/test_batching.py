import jax
import jax.numpy as jnp
import numpy as np
import pytest

import astroinfer_core as ac
from astroinfer_core.axes import AxisError, NamedArray

jax.config.update("jax_enable_x64", True)


def test_map_two_axes_and_shared_matrix():
    x = ac.with_axes(jnp.ones((100, 3)), ("event",))
    y = ac.with_axes(jnp.ones((8, 3)), ("component",))
    calls = []

    def f(a, b, M):
        calls.append(M.shape)
        assert a.shape == (3,) and b.shape == (3,)
        return (a - b) @ M @ (a - b)

    v = ac.map(f, x, y, jnp.eye(3))
    assert v.axes == ("event", "component") and v.shape == (100, 8)
    assert calls[0] == (3, 3)  # the raw matrix is shared, not batched


def test_named_axes_align_event_component_times_mass_component():
    a = ac.with_axes(jnp.ones((4, 2)), ("event", "component"))
    b = ac.with_axes(jnp.ones((3, 2)), ("mass", "component"))
    out = ac.map(lambda x, y: x * y, a, b).sum("component")
    assert out.axes == ("event", "mass") and out.shape == (4, 3)


def test_same_name_size_conflict_raises_before_compute():
    a = ac.with_axes(jnp.ones(4), ("e",))
    b = ac.with_axes(jnp.ones(3), ("e",))
    with pytest.raises(AxisError, match="sizes 4 and 3"):
        ac.map(lambda x, y: x + y, a, b)


def test_singleton_broadcast_and_empty_axis():
    a = ac.with_axes(jnp.ones(1), ("e",))
    b = ac.with_axes(jnp.arange(5.0), ("e",))
    assert ac.map(lambda x, y: x + y, a, b).shape == (5,)
    empty = ac.with_axes(jnp.ones((0, 2)), ("e",))
    out = ac.map(lambda x: x.sum(), empty)
    assert out.shape == (0,)


def test_unbatched_call_returns_plain_values():
    assert not isinstance(ac.map(lambda x: x + 1, jnp.ones(3)), NamedArray)


def test_batched_and_batched_method():
    @ac.batched
    def f(x, y):
        return x * y

    out = f(ac.with_axes(jnp.arange(3.0), ("a",)), ac.with_axes(jnp.arange(2.0), ("b",)))
    assert out.axes == ("a", "b")

    @ac.parameter_dataclass
    class P:
        x: float

        @ac.batched_method
        def double(self, other):
            assert jnp.ndim(other) == 1
            return self.x * other.sum()

    p = P(x=ac.with_axes(jnp.arange(4.0), ("e",)))
    assert p.double(jnp.ones(3)).axes == ("e",)


def test_inner_axes_must_not_collide():
    pts = ac.with_axes(jnp.ones(5), ("node",))
    mu = ac.DiscreteMeasure.from_samples(pts, ("node",))
    other = ac.with_axes(jnp.ones(5), ("node",))
    with pytest.raises(AxisError, match="inner axes"):
        ac.map(lambda m, o: m.log_mass + o, mu, other)


def test_map_under_jit_and_grad():
    x = ac.with_axes(jnp.arange(3.0), ("e",))

    @jax.jit
    def f(s):
        return ac.map(lambda a: a * s, x).sum()

    np.testing.assert_allclose(f(2.0), 6.0)
    np.testing.assert_allclose(jax.grad(f)(2.0), 3.0)
