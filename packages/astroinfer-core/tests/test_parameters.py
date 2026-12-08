from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import astroinfer_core as ac
from astroinfer_core.axes import AxisError, NamedArray

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass(name="Star", latex=r"\theta")
class Star:
    mass: float = ac.parameter(name="Mass", latex="m")
    velocity: Array = ac.parameter(index=("direction",))


@ac.parameter_dataclass
class Cov:
    matrix: Array = ac.parameter(index=("time", "time"))


@ac.parameter_dataclass
class Source:
    flux: float
    position: Array = ac.parameter(index=("xy",))


@ac.parameter_dataclass
class Scene:
    background: float
    sources: Source = ac.parameter(index=("source",))


def test_core_versus_batch():
    one = Cov(matrix=jnp.eye(3))
    assert one.batch_shape == ()
    many = Cov(matrix=jnp.ones((5, 3, 3)))
    assert many.batch_shape == (5,) and many.batch_axes == ("__batch0",)
    named = Cov(matrix=jnp.ones((5, 3, 3)), batch_axes=("event",))
    assert named.batch_axes == ("event",)
    with pytest.raises(AxisError, match="at least 2"):
        Cov(matrix=jnp.ones(3))


def test_compact_storage_of_independent_axes():
    s = Star(mass=ac.with_axes(jnp.linspace(1, 2, 100), ("mass_node",)),
             velocity=ac.with_axes(jnp.ones((200, 3)), ("v_node",)))
    assert s.batch_layout.sizes == {"mass_node": 100, "v_node": 200}
    stored = sum(np.size(x) for x in jax.tree_util.tree_leaves(s))
    assert stored == 100 + 200 * 3
    assert s.mass.shape == (100,)                      # raw compact field
    assert s.field("velocity").axes == ("v_node",)
    full = s.broadcast()
    assert full.mass.shape == (100, 200) and full.velocity.shape == (100, 200, 3)


def test_unnamed_batches_align_from_the_right():
    s = Star(mass=jnp.ones((4, 5)), velocity=jnp.ones((5, 3)))
    assert s.batch_shape == (4, 5)
    assert s.batch_axes == ("__batch1", "__batch0")


def test_explicit_batch_axes_need_every_dimension():
    s = Star(mass=jnp.ones(4), velocity=jnp.ones((4, 3)), batch_axes=("event",))
    assert s.batch_axes == ("event",)
    with pytest.raises(AxisError):
        Star(mass=jnp.ones((4, 2)), velocity=jnp.ones((4, 3)), batch_axes=("event",))
    shared = Star(mass=1.0, velocity=jnp.ones((4, 3)), batch_axes=("event",))
    assert shared.batch_axes == ("event",)


def test_mixing_named_and_unnamed_is_ambiguous():
    with pytest.raises(AxisError, match="ambiguous"):
        Star(mass=ac.with_axes(jnp.ones(4), ("event",)), velocity=jnp.ones((4, 3)))


def test_isel_transpose_rename_stack():
    s = Star(mass=ac.with_axes(jnp.arange(3.0), ("a",)),
             velocity=ac.with_axes(jnp.ones((2, 3, 3)), ("b", "a")))
    one = s.isel(a=1)
    assert one.batch_axes == ("b",) and one.mass.shape == ()
    t = s.transpose_axes("b", "a")
    assert t.field("velocity").axes == ("b", "a")
    r = s.rename_axes(a="event")
    assert set(r.batch_axes) == {"event", "b"}
    st = s.stack_axes(("a", "b"), "ab")
    assert st.batch_layout.sizes == {"ab": 6}
    assert s[0].batch_axes == ("b",)


def test_replace_and_dict_round_trips():
    s = Star(mass=jnp.ones(4), velocity=jnp.zeros((4, 3)), batch_axes=("event",))
    r = s.replace(mass=ac.with_axes(jnp.arange(4.0), ("event",)))
    assert r.batch_axes == ("event",) and float(r.mass[2]) == 2.0
    d = s.to_dict()
    assert set(d) == {"mass", "velocity"}
    back = Star.from_dict({"mass": 1.0, "velocity": jnp.zeros(3)})
    assert back.batch_shape == ()
    flat = Scene(background=0.0, sources=Source(flux=jnp.ones(2), position=jnp.zeros((2, 2)))).to_flat_dict()
    assert set(flat) == {"background", "sources.flux", "sources.position"}
    with pytest.raises(ValueError):
        Star.from_dict({"mass": 1.0, "velocity": jnp.zeros(3), "spin": 0.0})
    with pytest.raises(ValueError, match="Conflicting"):
        Scene.from_dict({"sources": {"flux": 1.0}, "sources.flux": 2.0, "background": 0.0})


def test_nested_intrinsic_index():
    one_scene = Scene(background=1.0, sources=Source(flux=jnp.ones(5), position=jnp.zeros((5, 2))))
    assert one_scene.batch_shape == ()
    assert one_scene.sources._outer_rank == 1
    many = Scene(background=jnp.ones(3), sources=Source(flux=jnp.ones((3, 5)), position=jnp.zeros((3, 5, 2))))
    assert many.batch_shape == (3,)
    specs = Scene.flat_field_specs()
    assert specs["sources.position"].index == ("source", "xy")
    with pytest.raises(AxisError):
        Scene(background=1.0, sources=Source(flux=1.0, position=jnp.zeros(2)))


def test_pytree_and_jit():
    s = Star(mass=jnp.ones(4), velocity=jnp.zeros((4, 3)), batch_axes=("event",))
    out = jax.jit(lambda x: x.replace(mass=x.field("mass") * 2))(s)
    assert out.batch_axes == ("event",)
    traces = []

    @jax.jit
    def f(x):
        traces.append(1)
        return x.field("mass").sum()

    f(s)
    f(Star(mass=jnp.zeros(4), velocity=jnp.zeros((4, 3)), batch_axes=("event",)))
    assert len(traces) == 1


def test_reserved_names_and_display():
    with pytest.raises(TypeError, match="reserved"):
        @ac.parameter_dataclass
        class Bad:
            batch_axes: float
    s = Star(mass=jnp.ones(4), velocity=jnp.zeros((4, 3)), batch_axes=("event",))
    html = s._repr_html_()
    assert "Mass" in html and "event" in html
    assert s.name == "Star" and s.latex == r"\theta"


def test_vector_layout():
    s = Star(mass=2.0, velocity=jnp.arange(3.0))
    lay = ac.VectorLayout.from_template(s)
    assert lay.size == 4 and lay.paths == ("mass", "velocity")
    v = lay.pack(s)
    np.testing.assert_allclose(v, [2.0, 0.0, 1.0, 2.0])
    back = lay.unpack(v)
    np.testing.assert_allclose(back.velocity, s.velocity)
    batch = Star(mass=jnp.ones(5), velocity=jnp.zeros((5, 3)), batch_axes=("e",))
    assert ac.map(lay.pack, batch).shape == (5, 4)
    with pytest.raises(AxisError):
        ac.VectorLayout.from_template(batch)


def test_string_keys_are_field_paths():
    s = Scene(background=1.0, sources=Source(flux=jnp.ones(2), position=jnp.zeros((2, 2))))
    assert s["sources.flux"].shape == (2,) and float(s["background"]) == 1.0
    with pytest.raises(KeyError):
        s["nothing"]


@ac.parameter_dataclass
class Field:
    objects: Source = ac.parameter(index="source")


def test_nested_index_takes_the_axis_when_unambiguous():
    import numpyro.distributions as dist

    assert Field.field_specs()["objects"].index == ("source",)
    law = Source.distribution(flux=dist.Uniform(0.0, 1.0), position=dist.Normal(jnp.zeros(2), 1.0))
    many = law.sample(key=1, N=100)               # one axis, named "draw"
    f = Field(many)
    assert f.batch_shape == () and f.objects.flux.shape == (100,)
    named = law.sample(key=1, N=100, axis="source")
    assert Field(named).batch_shape == ()
    # With two named axes, the one named like the index is taken.
    two = Source(flux=ac.with_axes(jnp.ones((3, 5)), ("scene", "source")),
                 position=ac.with_axes(jnp.zeros((3, 5, 2)), ("scene", "source")))
    f2 = Field(two)
    assert f2.batch_axes == ("scene",) and f2.objects.flux.shape == (3, 5)
    # Two named axes, neither named like the index: ambiguous.
    bad = Source(flux=ac.with_axes(jnp.ones((3, 5)), ("scene", "draw")),
                 position=ac.with_axes(jnp.zeros((3, 5, 2)), ("scene", "draw")))
    with pytest.raises(AxisError, match="ambiguous"):
        Field(bad)


def test_stack_of_identical_objects_keeps_the_axis():
    one = Source(flux=1.0, position=jnp.array([0.8, 0.6]))
    s = ac.stack([one, one, one], "s")
    assert s.batch_layout.sizes == {"s": 3}


def test_a_list_fills_an_indexed_nested_field():
    a = Source(flux=1.0, position=jnp.array([0.8, 0.6]))
    b = Source(flux=2.0, position=jnp.array([0.1, 0.2]))
    f = Field([a, b])
    assert f.batch_shape == () and f.objects.flux.shape == (2,)
    np.testing.assert_allclose(f.objects.position[1], [0.1, 0.2])
    assert Field([a]).objects.flux.shape == (1,)
    with pytest.raises(AxisError, match=r"\[value\]"):
        Field(a)
