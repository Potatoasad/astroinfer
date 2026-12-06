"""``Parameters.replace``: the copy of a parameter object with some fields changed.

``Parameters.copy`` was removed; stored leaves are immutable JAX arrays, so a
modified copy is ``replace(...)``.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import astroinfer as ai
from astroinfer import AxisError, parameter, parameter_dataclass


@parameter_dataclass
class Theta:
    x: float
    y: float


@parameter_dataclass
class Strain:
    a: float
    h: float = parameter(index=("ifo",))


def test_replace_returns_a_new_object_and_keeps_other_fields():
    t = Theta(x=ai.with_axes(jnp.arange(3.0), ("event",)), y=1.0)
    c = t.replace(y=2.0)
    assert isinstance(c, Theta) and c is not t
    assert float(t.y) == 1.0 and float(c.y) == 2.0
    assert c.field("x").axes == ("event",)
    np.testing.assert_array_equal(c.x, t.x)


def test_stored_fields_do_not_share_numpy_inputs():
    x = np.arange(3.0)
    t = Theta(x=x, y=np.ones(3))
    x[0] = 100.0
    np.testing.assert_array_equal(t.x, [0.0, 1.0, 2.0])


def test_replace_preserves_shapes_and_compact_layouts():
    t = Strain(a=jnp.arange(4.0), h=np.ones((4, 3)))
    c = t.replace(a=jnp.zeros(4))
    assert c.batch_shape == t.batch_shape == (4,)
    assert c.h.shape == (4, 3)
    # A shared field stays stored once.
    s = Strain(a=ai.with_axes(jnp.arange(4.0), ("event",)), h=jnp.ones(3))
    c = s.replace(a=ai.with_axes(jnp.zeros(4), ("event",)))
    assert c.batch_axes == ("event",) and c.h.shape == (3,)


def test_replace_validates_the_new_fields():
    with pytest.raises(TypeError, match="no fields"):
        Theta(x=1.0, y=2.0).replace(z=1.0)
    with pytest.raises(AxisError, match="intrinsic"):
        Strain(a=0.0, h=jnp.ones(3)).replace(h=ai.with_axes(jnp.ones(3), ("event",)))


def test_replace_under_jit():
    out = jax.jit(lambda t: t.replace(y=t.x + t.y))(Theta(x=1.0, y=2.0))
    assert (float(out.x), float(out.y)) == (1.0, 3.0)
