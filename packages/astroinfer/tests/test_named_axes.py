"""Named batch axes: AxisLayout, NamedArray, parameter dataclasses and ai.map."""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import astroinfer as ai
from astroinfer import AxisError, AxisLayout, NamedArray


@ai.parameter_dataclass
class Mass:
    m1: float
    q: float


@ai.parameter_dataclass
class Spin:
    chi: float


@ai.parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


@ai.parameter_dataclass
class Strain:
    h: float = ai.parameter(index=("ifo", "time"))


@ai.parameter_dataclass
class Covariance:
    C: float = ai.parameter(index=("time", "time"))


@ai.parameter_dataclass
class Node:
    mass: Mass
    responsibility: float = ai.parameter(index=("tgmm_component",))


def binaries(E=4):
    return Binary(
        mass=Mass(m1=jnp.arange(E) + 10.0, q=jnp.full(E, 0.5)),
        spin=Spin(chi=0.1),
        batch_axes=("event",),
    )


def chirp_mass(b):
    """Given ONE binary, return ONE chirp mass."""
    m1, q = b.mass.m1, b.mass.q
    return m1 * q**0.6 / (1 + q) ** 0.2


# ============================================================
# AxisLayout
# ============================================================

def test_layout_union_orders_by_first_occurrence():
    a = AxisLayout(("event", "node"), (3, 5))
    b = AxisLayout(("hyper", "event"), (2, 3))
    u = AxisLayout.union(a, b)
    assert u.names == ("event", "node", "hyper")
    assert u.shape == (3, 5, 2)


def test_layout_union_rejects_size_mismatch():
    with pytest.raises(AxisError, match="event"):
        AxisLayout.union(AxisLayout(("event",), (3,)), AxisLayout(("event",), (4,)))


def test_layout_rejects_repeated_names():
    with pytest.raises(AxisError, match="Repeated"):
        AxisLayout(("a", "a"), (1, 2))


# ============================================================
# NamedArray
# ============================================================

def test_named_array_paired_and_cartesian_arithmetic():
    x = NamedArray(jnp.arange(3.0), ("event",))
    y = NamedArray(jnp.arange(3.0) * 10, ("event",))
    z = NamedArray(jnp.arange(2.0), ("hyper",))
    paired = x + y
    assert paired.axes == ("event",)
    np.testing.assert_allclose(paired, [0, 11, 22])
    crossed = x - z
    assert crossed.axes == ("event", "hyper")
    np.testing.assert_allclose(crossed, np.arange(3)[:, None] - np.arange(2)[None])


def test_named_array_aligns_by_name_not_position():
    a = NamedArray(jnp.arange(6.0).reshape(2, 3), ("hyper", "event"))
    b = NamedArray(a.values.T, ("event", "hyper"))
    out = a - b.transpose("hyper", "event")
    np.testing.assert_allclose(out, 0)
    out = a - b
    assert out.axes == ("hyper", "event")
    np.testing.assert_allclose(out, 0)


def test_named_array_scalars_and_raw_arrays():
    x = NamedArray(jnp.ones(3), ("event",))
    assert (2 * x + 1).axes == ("event",)
    assert (1 - x).axes == ("event",)
    # A raw array broadcasts by position, as in JAX, and the names stay.
    y = x + jnp.arange(3.0)
    assert y.axes == ("event",)
    np.testing.assert_allclose(y, [1.0, 2.0, 3.0])
    # A raw array that changes the shape gives a plain array.
    z = x + jnp.ones((2, 3))
    assert not isinstance(z, NamedArray) and z.shape == (2, 3)


def test_named_array_reductions_and_selection():
    x = NamedArray(jnp.arange(12.0).reshape(3, 4), ("event", "node"))
    assert x.sum(axis="node").axes == ("event",)
    np.testing.assert_allclose(x.mean(axis="event"), np.arange(12.0).reshape(3, 4).mean(0))
    lse = x.logsumexp(axis="node")
    np.testing.assert_allclose(
        lse.values, jax.scipy.special.logsumexp(x.values, axis=1), rtol=1e-6
    )
    assert x.isel(event=0).axes == ("node",)
    assert x.isel(event=slice(0, 2)).sizes == {"event": 2, "node": 4}
    assert x.isel(node=np.array([0, 3])).sizes == {"event": 3, "node": 2}
    # Positional reductions, as for jax.Array.
    assert float(x.sum()) == 66.0
    assert x.mean(axis=0).axes == ("node",)
    assert x.sum(axis=1).axes == ("event",)
    with pytest.raises(IndexError):
        x.isel(event=3)


def test_named_array_rename_transpose_stack_axes():
    x = NamedArray(jnp.arange(24.0).reshape(2, 3, 4), ("chain", "draw", "event"))
    r = x.rename_axes(event="observation")
    assert r.axes == ("chain", "draw", "observation")
    assert r.values is x.values
    s = x.stack_axes(("chain", "draw"), axis="sample")
    assert s.sizes == {"sample": 6, "event": 4}
    np.testing.assert_allclose(s, x.values.reshape(6, 4))
    t = x.stack_axes(("draw", "chain"), axis="sample")
    np.testing.assert_allclose(
        t.values, jnp.transpose(x.values, (1, 0, 2)).reshape(6, 4)
    )


def test_named_array_unnamed_trailing_axes():
    u = NamedArray(jnp.zeros((5, 3)), ("node",))
    assert u.core_shape == (3,)
    out = u + NamedArray(jnp.ones(2), ("hyper",))
    assert out.axes == ("node", "hyper")
    assert out.shape == (5, 2, 3)


def test_named_array_apply_must_be_elementwise():
    x = NamedArray(jnp.ones(3), ("event",))
    assert x.apply(jnp.tanh).axes == ("event",)
    with pytest.raises(AxisError, match="elementwise"):
        x.apply(jnp.sum)


def test_named_array_behaves_like_a_jax_array():
    x = NamedArray(jnp.arange(6.0).reshape(2, 3), ("experiment", "draw"))
    assert x.shape == (2, 3) and x.ndim == 2 and x.size == 6
    assert x[0].axes == ("draw",)
    assert x[:, 1].axes == ("experiment",)
    assert x.T.axes == ("draw", "experiment")
    assert x.reshape(-1).shape == (6,)
    assert x["draw", 1].axes == ("experiment",)
    assert x[{"experiment": 0}].axes == ("draw",)
    assert x.transpose("draw", "experiment").axes == ("draw", "experiment")
    # JAX and NumPy functions take it and return plain arrays.
    assert type(jnp.exp(x)) is not NamedArray
    np.testing.assert_allclose(jnp.sum(x, axis=1), [3.0, 12.0])
    np.testing.assert_allclose(jnp.linalg.norm(x), np.linalg.norm(np.arange(6.0)), rtol=1e-6)
    assert np.asarray(x).shape == (2, 3)
    assert float(x[1, 2]) == 5.0 and bool(x[0, 1])
    # NumPyro distributions take it as a parameter or a value.
    assert dist.Normal(x, 1.0).batch_shape == (2, 3)
    assert dist.Normal(0.0, 1.0).log_prob(x).shape == (2, 3)
    # ai.map keeps the names that jnp functions drop.
    assert ai.map(jnp.exp, x).axes == ("experiment", "draw")
    # Named alignment for two NamedArrays; positional broadcasting with jnp.add.
    h = NamedArray(jnp.ones(4), ("hyper",))
    assert (x + h).axes == ("experiment", "draw", "hyper")
    assert jnp.add(x, jnp.ones(3)).shape == (2, 3)


def test_named_array_repr_is_the_array_repr():
    x = NamedArray(jnp.arange(3.0), ("event",))
    text = repr(x)
    assert text.startswith("Array([0., 1., 2.]") and text.endswith("axes: (event: 3)")
    assert repr(x.sum()) == repr(jnp.asarray(3.0, dtype=x.dtype))
    from astroinfer.display import array_node
    assert "axes: (event: 3)" in array_node(x)


def test_named_array_under_jit_and_grad():
    traces = []

    @jax.jit
    def f(a):
        traces.append(1)
        return (a * 2).sum("draw")

    x = NamedArray(jnp.ones((2, 3)), ("event", "draw"))
    assert f(x).axes == ("event",)
    f(NamedArray(jnp.zeros((2, 3)), ("event", "draw")))
    assert len(traces) == 1
    g = jax.grad(lambda v: (NamedArray(v, ("e", "d")) ** 2).sum())(jnp.ones((2, 3)))
    np.testing.assert_allclose(g, 2.0)


# ============================================================
# Parameter dataclasses
# ============================================================

def test_construction_with_batch_axes():
    b = binaries()
    assert b.batch_axes == ("event",)
    assert b.batch_sizes == {"event": 4}
    assert b.mass.batch_axes == ("event",)
    # spin is broadcast inside the binary, so it has no batch axes of its own.
    assert b.spin.batch_axes == ()
    assert b.batch_layout == AxisLayout(("event",), (4,))


def test_unnamed_objects():
    m = Mass(m1=jnp.ones(3), q=0.5)
    assert m.batch_axes is None
    assert Mass(m1=1.0, q=0.5).batch_axes == ()
    with pytest.raises(AxisError, match="named batch axes"):
        m.batch_sizes


def test_batch_axes_validation():
    with pytest.raises(AxisError, match="batch shape"):
        Mass(m1=jnp.ones(3), q=0.5, batch_axes=("a", "b"))
    with pytest.raises(AxisError, match="Repeated"):
        Mass(m1=jnp.ones((2, 2)), q=0.5, batch_axes=("a", "a"))
    with pytest.raises(AxisError, match="core axes"):
        Strain(h=jnp.ones((3, 2, 5)), batch_axes=("time",))
    with pytest.raises(TypeError, match="reserved"):
        @ai.parameter_dataclass
        class Bad:
            batch_axes: float


def test_names_inferred_from_named_children():
    m = Mass(m1=jnp.ones(3), q=0.5, batch_axes=("event",))
    b = Binary(mass=m, spin=Spin(chi=0.0))
    assert b.batch_axes == ("event",)
    # An unnamed field whose batch shape is the one named axis takes its name.
    assert Node(mass=m, responsibility=jnp.ones((3, 2))).batch_axes == ("event",)
    grid = Mass(m1=jnp.ones((3, 4)), q=0.5, batch_axes=("event", "hyper"))
    with pytest.raises(AxisError, match="infer"):
        Node(mass=grid, responsibility=jnp.ones((3, 4, 2)))
    n = Node(mass=m, responsibility=jnp.ones((3, 2)), batch_axes=("mass_node",))
    assert n.mass.batch_axes == ("mass_node",)


def test_with_axes_declares_meaning_without_changing_values():
    m = Mass(m1=jnp.arange(3.0), q=0.5)
    named = ai.with_axes(m, ("event",))
    assert named.batch_axes == ("event",)
    assert named.m1 is m.m1
    assert ai.with_axes(named, None).batch_axes is None


def test_isel_rename_stack_axes():
    m = Mass(
        m1=jnp.arange(6.0).reshape(2, 3), q=jnp.full((1, 3), 0.5),
        batch_axes=("chain", "draw"),
    )
    one = m.isel(chain=1)
    assert one.batch_axes == ("draw",)
    np.testing.assert_allclose(one.m1, [3, 4, 5])
    assert one.q.shape == (3,)
    kept = m.isel(chain=slice(1, 2))
    assert kept.batch_sizes == {"chain": 1, "draw": 3}
    assert m.rename_axes(draw="sample").batch_axes == ("chain", "sample")
    flat = m.stack_axes(("chain", "draw"), axis="posterior_draw")
    assert flat.batch_sizes == {"posterior_draw": 6}
    np.testing.assert_allclose(flat.m1, np.arange(6.0))
    np.testing.assert_allclose(flat.q, 0.5)
    t = m.transpose_axes("draw", "chain")
    assert t.batch_sizes == {"draw": 3, "chain": 2}
    np.testing.assert_allclose(t.m1, np.arange(6.0).reshape(2, 3).T)


def test_positional_indexing_keeps_names():
    m = Mass(m1=jnp.arange(6.0).reshape(2, 3), q=0.5, batch_axes=("chain", "draw"))
    assert m[0].batch_axes == ("draw",)
    assert m[:, 1:].batch_sizes == {"chain": 2, "draw": 2}


def test_field_accessor_names_core_axes():
    d = Strain(h=jnp.zeros((4, 2, 8)), batch_axes=("event",))
    h = d.field("h")
    assert h.axes == ("event", "ifo", "time")
    assert d.batch_axes == ("event",)
    assert Strain(h=jnp.zeros((2, 8))).field("h").axes == ("ifo", "time")
    b = binaries()
    assert b.field("mass.m1").axes == ("event",)
    with pytest.raises(AxisError, match="repeats core axis"):
        Covariance(C=jnp.eye(3)).field("C")


def test_stack_and_concatenate():
    a, b = binaries(3), binaries(3)
    s = ai.stack([a, b], axis="hyper")
    assert s.batch_sizes == {"hyper": 2, "event": 3}
    c = ai.concatenate([a, binaries(2)], axis="event")
    assert c.batch_sizes == {"event": 5}
    np.testing.assert_allclose(c.spin.chi, 0.1)
    with pytest.raises(AxisError):
        ai.concatenate([a, a], axis="hyper")
    with pytest.raises(AxisError):
        ai.stack([a, ai.with_axes(a, ("other",))], axis="hyper")


def test_named_arithmetic_aligns():
    m = Mass(m1=jnp.arange(3.0), q=jnp.ones(3), batch_axes=("event",))
    shift = Mass(m1=jnp.arange(2.0), q=jnp.zeros(2), batch_axes=("hyper",))
    out = m + shift
    assert out.batch_sizes == {"event": 3, "hyper": 2}
    assert (m - m).batch_axes == ("event",)
    assert (2.0 * m).batch_axes == ("event",)
    # An unnamed input of the same length takes the one named axis.
    mixed = m + Mass(m1=jnp.ones(3), q=jnp.ones(3))
    assert mixed.batch_axes == ("event",)
    with pytest.raises(AxisError, match="ambiguous"):
        out + Mass(m1=jnp.ones(3), q=jnp.ones(3))


def test_broadcast_keeps_names_when_rank_is_unchanged():
    b = binaries()
    assert b.broadcast().batch_axes == ("event",)
    assert b.broadcast().spin.chi.shape == (4,)


# ============================================================
# ai.map
# ============================================================

def test_map_one_value():
    b = Binary(mass=Mass(m1=10.0, q=0.5), spin=Spin(chi=0.0))
    out = ai.map(chirp_mass, b)
    assert not isinstance(out, NamedArray)
    np.testing.assert_allclose(out, chirp_mass(b))


def test_map_named_batch():
    b = binaries()
    mc = ai.map(chirp_mass, b)
    assert mc.axes == ("event",)
    np.testing.assert_allclose(mc, chirp_mass(b.broadcast()), rtol=1e-6)


def test_map_paired_and_cartesian():
    def f(b, shift):
        return b.mass.m1 + shift

    b = binaries(3)
    paired = ai.map(f, b, NamedArray(jnp.arange(3.0), ("event",)))
    assert paired.axes == ("event",)
    np.testing.assert_allclose(paired, [10, 12, 14])
    crossed = ai.map(f, b, NamedArray(jnp.arange(2.0), ("hyper",)))
    assert crossed.axes == ("event", "hyper")
    np.testing.assert_allclose(crossed, (np.arange(3) + 10)[:, None] + np.arange(2))
    # Order follows the first occurrence among the inputs.
    swapped = ai.map(lambda s, b: f(b, s), NamedArray(jnp.arange(2.0), ("hyper",)), b)
    assert swapped.axes == ("hyper", "event")


def test_map_shares_unbatched_inputs_and_raw_arrays():
    raw = jnp.arange(5.0)

    def f(b, table, scale=1.0):
        assert table.shape == (5,)
        return scale * (b.mass.m1 + table.sum())

    out = ai.map(f, binaries(3), raw, scale=2.0)
    assert out.axes == ("event",)
    np.testing.assert_allclose(out, 2 * (np.arange(3) + 10 + 10))


def test_map_keyword_inputs_are_aligned():
    out = ai.map(
        lambda *, d, L: d.mass.m1 * L,
        d=binaries(3),
        L=NamedArray(jnp.array([1.0, 2.0]), ("hyper",)),
    )
    assert out.axes == ("event", "hyper")


def test_map_nested_parameter_output_and_inner_axes():
    def build(b):
        return Spin(chi=b.mass.q * 2)

    out = ai.map(build, binaries(3))
    assert isinstance(out, Spin)
    assert out.batch_axes == ("event",)

    def fractions(b):
        return NamedArray(jnp.array([0.2, 0.8]) * b.mass.q, ("population_component",))

    f = ai.map(fractions, binaries(3))
    assert f.axes == ("event", "population_component")


def test_map_inner_named_parameter_output():
    def comps(b):
        return Spin(chi=jnp.arange(4.0) * b.mass.q, batch_axes=("component",))

    out = ai.map(comps, binaries(3))
    assert out.batch_sizes == {"event": 3, "component": 4}


def test_map_event_node_component_progression():
    """The same single-object function across progressively larger layouts."""
    def log_integrand(node, L):
        """Given ONE node and ONE hyperparameter, return ONE value."""
        return node.mass.m1 * L + node.responsibility.sum()

    for axes, shape in [((), ()), (("event",), (2,)), (("event", "mass_node"), (2, 3))]:
        node = Node(
            mass=Mass(m1=jnp.ones(shape), q=jnp.ones(shape)),
            responsibility=jnp.full(shape + (4,), 0.25),
            batch_axes=axes,
        )
        L = NamedArray(jnp.arange(5.0), ("hyper",))
        out = ai.map(log_integrand, node, L)
        assert out.axes == axes + ("hyper",)
        np.testing.assert_allclose(out, np.ones(shape)[..., None] * np.arange(5) + 1)


def test_map_rejects_collisions_and_ambiguity():
    b = binaries(3)
    with pytest.raises(AxisError, match="also mapped"):
        ai.map(lambda x: NamedArray(jnp.ones(2), ("event",)), b)
    mixed = ai.map(lambda x, y: x.mass.m1 + y.m1, b, Mass(m1=jnp.ones(3), q=jnp.ones(3)))
    assert mixed.axes == ("event",)
    with pytest.raises(AxisError, match="ambiguous"):
        ai.map(lambda x, y: x.mass.m1 + y.m1, b, Mass(m1=jnp.ones(4), q=jnp.ones(4)))
    with pytest.raises(AxisError, match="size"):
        ai.map(lambda x, y: x.mass.m1 + y, b, NamedArray(jnp.ones(4), ("event",)))
    with pytest.raises(AxisError, match="unnamed batch axes"):
        ai.map(lambda x: Spin(chi=jnp.ones(2)), b)


def test_map_positional_fallback_without_names():
    m = Mass(m1=jnp.arange(6.0).reshape(2, 3), q=1.0)
    out = ai.map(lambda x: x.m1 * 2, m)
    assert not isinstance(out, NamedArray)
    np.testing.assert_allclose(out, np.arange(6.0).reshape(2, 3) * 2)


def test_nested_map_with_captured_named_object():
    data = binaries(3)
    L = NamedArray(jnp.arange(2.0), ("hyper",))
    out = ai.map(lambda l: ai.map(lambda d: d.mass.m1 * l, data), L)
    assert out.axes == ("hyper", "event")


def test_map_under_jit_and_grad():
    b = binaries(3)
    L = NamedArray(jnp.array([1.0, 2.0]), ("hyper",))

    def total(b, L):
        return ai.map(lambda x, l: chirp_mass(x) * l, b, L).sum(("event", "hyper"))

    expected = total(b, L)
    np.testing.assert_allclose(jax.jit(total)(b, L), expected, rtol=1e-6)
    g = jax.grad(total)(b, L)
    assert isinstance(g, Binary)
    assert g.batch_axes == ("event",)
    gl = jax.grad(total, argnums=1)(b, L)
    assert gl.axes == ("hyper",)
    np.testing.assert_allclose(gl, chirp_mass(b.broadcast()).sum(), rtol=1e-5)
    v, gv = jax.value_and_grad(total)(b, L)
    np.testing.assert_allclose(v, expected, rtol=1e-6)


def test_jit_reuses_compilation_when_values_change():
    traces = []

    @jax.jit
    def f(b):
        traces.append(1)
        return ai.map(chirp_mass, b)

    f(binaries(3))
    f(binaries(3) * 2.0)
    assert len(traces) == 1


def test_direct_vmap_of_named_object_reports_clearly():
    b = binaries(3)
    with pytest.raises(AxisError, match="ai.map"):
        jax.vmap(lambda x: x.batch_axes)(b.mass)


def test_batched_method_uses_names():
    @ai.parameter_dataclass
    class Thing:
        x: float

        @ai.batched_method
        def double(self, k):
            return 2 * self.x + k

    t = Thing(x=jnp.arange(3.0), batch_axes=("event",))
    out = t.double(1.0)
    assert out.axes == ("event",)
    np.testing.assert_allclose(out, [1, 3, 5])
    plain = Thing(x=jnp.arange(3.0)).double(1.0)
    assert not isinstance(plain, NamedArray)
