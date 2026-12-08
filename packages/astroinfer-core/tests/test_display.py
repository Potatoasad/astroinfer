import jax
import jax.numpy as jnp
import numpyro.distributions as dist

import astroinfer_core as ac

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass(name="Thing <b>", latex="T")
class Thing:
    x: float


def test_parameters_and_laws_render_and_escape():
    t = Thing(x=jnp.ones(3), batch_axes=("event",))
    html = t._repr_html_()
    assert "Thing &lt;b&gt;" in html and "<b>:" not in html
    assert "event" in html
    law = Thing.distribution(x=dist.Normal(0.0, 1.0))
    assert law._repr_html_()
    assert "Distribution over Thing" in repr(law) or "Thing" in repr(law)


def test_measure_display_does_not_build_the_product():
    big = ac.DiscreteMeasure(
        Thing(x=ac.with_axes(jnp.ones(10_000), ("a",))),
        (ac.with_axes(jnp.zeros(10_000), ("a",)), ac.with_axes(jnp.zeros(10_000), ("b",))),
        ("a", "b"))
    assert big.n_points == 10 ** 8
    html = big._repr_html_()
    assert "integrated" in html
    desc = big.describe()
    assert desc.title == "Discrete measure" and desc.equation


def test_traced_values_show_shape_only():
    def f(x):
        a = ac.with_axes(x, ("e",))
        assert "traced" in repr(a)
        return a.sum()

    jax.jit(f)(jnp.ones(3))


def test_named_array_repr_is_small():
    a = ac.with_axes(jnp.arange(3.0), ("e",))
    r = repr(a)
    assert r.startswith("Array(") and "axes: (e=3)" in r
    assert not hasattr(a, "_repr_html_")


def test_descriptions_display_themselves():
    mu = ac.discretize(Thing.distribution(x=dist.Normal(0.0, 1.0)), rule=ac.MonteCarlo(10), key=0)
    desc = mu.describe()
    assert desc._repr_html_() == mu._repr_html_()
    assert repr(desc).startswith("Discrete measure: ") and "integration axes" in repr(desc)
