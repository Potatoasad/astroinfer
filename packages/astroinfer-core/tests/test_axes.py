import jax
import jax.numpy as jnp
import numpy as np
import pytest

import astroinfer_core as ac
from astroinfer_core.axes import AxisError, AxisLayout, NamedArray, auto_names, free_name

jax.config.update("jax_enable_x64", True)


def test_layout_invariants_and_union():
    a = AxisLayout(("event", "component"), (4, 2))
    b = AxisLayout(("mass", "component"), (3, 2))
    u = AxisLayout.union(a, b)
    assert u.names == ("event", "component", "mass") and u.shape == (4, 2, 3)
    assert AxisLayout.union(AxisLayout(("x",), (1,)), AxisLayout(("x",), (5,))).sizes == {"x": 5}
    assert AxisLayout.union(AxisLayout(("x",), (0,)), AxisLayout(("x",), (1,))).sizes == {"x": 0}
    with pytest.raises(AxisError, match="sizes 4 and 3"):
        AxisLayout.union(a, AxisLayout(("event",), (3,)))
    with pytest.raises(AxisError):
        AxisLayout(("x", "x"), (1, 2))
    with pytest.raises(AxisError):
        AxisLayout(("",), (1,))
    assert a.select(("component", "event")).shape == (2, 4)
    assert a.drop("event").names == ("component",)
    with pytest.raises(AxisError):
        a.rename({"event": "component"})
    assert "event" in a and a.index("component") == 1 and a.size("event") == 4 and len(a) == 2


def test_deterministic_auto_names():
    assert auto_names(2) == ("__batch1", "__batch0")
    assert free_name("draw", {"draw", "draw_1"}) == "draw_2"
    x = jnp.ones((3, 4))
    a = ac.with_axes(x, auto_names(2))
    b = ac.with_axes(x, auto_names(2))
    assert a.axes == b.axes


def test_named_array_is_an_array():
    x = ac.with_axes(jnp.arange(12.0).reshape(3, 4), ("event",))
    assert x.shape == (3, 4) and x.core_shape == (4,) and x.ndim == 2 and x.size == 12
    assert x.layout == AxisLayout(("event",), (3,))
    np.testing.assert_allclose(jnp.sin(x), jnp.sin(x.values))
    np.testing.assert_allclose(np.asarray(x), x.values)
    assert x[0].shape == (4,) and not isinstance(x[0], NamedArray)
    assert x[:, 1].axes == ("event",)
    assert x.isel(event=1).shape == (4,)
    assert x.isel(event=slice(0, 2)).axes == ("event",)
    assert x.isel(event=jnp.array([0, 2])).shape == (2, 4)
    assert x["event", 0].shape == (4,)
    with pytest.raises(IndexError):
        x.isel(event=jnp.array([True, False, True]))
    assert x.astype(jnp.float32).dtype == jnp.float32
    assert ac.with_axes(jnp.ones(3), ("e",)).tolist() == [1.0, 1.0, 1.0]
    assert "axes: (event=3)" in repr(x)


def test_two_named_operands_align_and_cores_broadcast():
    x = ac.with_axes(jnp.ones((100, 3)), ("event",))
    y = ac.with_axes(jnp.ones((8, 3)), ("component",))
    assert (x - y).axes == ("event", "component") and (x - y).shape == (100, 8, 3)
    s = ac.with_axes(jnp.arange(100.0), ("event",))    # scalar core
    v = ac.with_axes(jnp.ones((100, 3)), ("event",))   # vector core
    out = s * v
    assert out.shape == (100, 3)
    np.testing.assert_allclose(out.values[:, 1], jnp.arange(100.0))
    m = ac.with_axes(jnp.broadcast_to(jnp.eye(3), (8, 3, 3)), ("component",))
    assert (v @ m).shape == (100, 8, 3)
    assert (x == x).all() is not None


def test_raw_operands_broadcast_by_position_or_raise():
    x = ac.with_axes(jnp.ones((5, 3)), ("event",))
    assert (x + jnp.arange(3.0)).axes == ("event",)
    assert (2.0 * x).axes == ("event",)
    with pytest.raises(AxisError, match="more dimensions"):
        x + jnp.ones((2, 5, 3))


def test_reductions_and_plain_scalars_for_grad():
    x = ac.with_axes(jnp.arange(6.0).reshape(2, 3), ("a", "b"))
    assert x.sum("a").axes == ("b",)
    assert not isinstance(x.sum(), NamedArray)
    assert x.sum("a", keepdims=True).shape == (1, 3)
    assert x.mean(("a", "b")).shape == ()
    np.testing.assert_allclose(x.logsumexp("b").values, jax.scipy.special.logsumexp(x.values, 1))
    np.testing.assert_allclose(x.logmeanexp("b").values,
                               jax.scipy.special.logsumexp(x.values, 1) - np.log(3))
    g = jax.grad(lambda s: (ac.with_axes(jnp.arange(3.0) * s, ("e",)) ** 2).sum())(2.0)
    np.testing.assert_allclose(g, 2 * 2.0 * 5.0)
    assert x.std("a", ddof=1).axes == ("b",) and x.var().shape == ()


def test_transpose_rename_stack_axes():
    x = ac.with_axes(jnp.arange(24.0).reshape(2, 3, 4), ("a", "b"))
    t = x.transpose("b", "a")
    assert t.axes == ("b", "a") and t.shape == (3, 2, 4)
    assert x.rename_axes(a="c").axes == ("c", "b")
    s = x.stack_axes(("a", "b"), "ab")
    assert s.axes == ("ab",) and s.shape == (6, 4)
    np.testing.assert_allclose(s.values[4], x.values[1, 1])
    with pytest.raises(AxisError):
        x.rename_axes(a="b")


def test_pytree_axes_static():
    x = ac.with_axes(jnp.ones(3), ("e",))
    leaves, td = jax.tree_util.tree_flatten(x)
    assert len(leaves) == 1
    f = jax.jit(lambda y: y * 2)
    assert f(x).axes == ("e",)


def test_stack_and_concatenate():
    a = ac.with_axes(jnp.ones(3), ("e",))
    b = ac.with_axes(jnp.zeros(3), ("e",))
    s = ac.stack([a, b], "item")
    assert s.axes == ("item", "e") and s.shape == (2, 3)
    c = ac.concatenate([a, b], "e")
    assert c.shape == (6,)
    with pytest.raises(AxisError):
        ac.stack([a, b], "e")
