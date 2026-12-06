"""ai.corner_plot."""
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass

pytest.importorskip("matplotlib")


@parameter_dataclass
class M:
    m1: float = parameter(latex="m_1")
    chi: float = parameter(latex=r"\chi", index=("spin",))


@parameter_dataclass
class Other:
    x: float


def test_corner_plot_layouts_and_labels():
    p = M.distribution(m1=dist.Normal(30, 5), chi=dist.Normal(jnp.zeros(2), 1).to_event(1))
    draws = p.sample(key=0, N=500)
    assert draws.batch_axes == ("draw",)
    rng = np.random.default_rng(1)
    named = M(m1=ai.with_axes(rng.normal(30, 2, (2, 50)), ("chain", "draw")),
              chi=ai.with_axes(rng.normal(0, 1, (2, 50, 2)), ("chain", "draw")))
    truth = M(m1=30.0, chi=jnp.array([0.1, -0.2]))
    fig = ai.corner_plot([draws, named, truth], labels=["prior", "posterior", "truth"])
    axes = fig.get_axes()
    visible = [a for a in axes if a.get_visible()]
    assert len(axes) == 9 and len(visible) == 6  # m1, chi_0, chi_1
    assert visible[-1].get_xlabel() == r"$\chi_{1}$"
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["prior", "posterior", "truth"]
    one = ai.corner_plot(truth, fields=["m1"])
    assert len(one.get_axes()) == 1


def test_corner_plot_automatic_axes_and_compact_fields():
    # Unnamed batch dimensions get automatic names; a field that does not
    # vary along an axis is drawn at every point of it.
    auto = M(m1=np.linspace(10, 20, 40), chi=np.zeros((40, 2)))
    assert auto.batch_axes == ("__batch0",)
    compact = M(m1=ai.with_axes(np.linspace(10, 20, 4), ("a",)),
                chi=ai.with_axes(np.zeros((3, 2)), ("b",)))
    fig = ai.corner_plot([auto, compact], fields=["m1"])
    (ax,) = fig.get_axes()
    lo, hi = ax.get_xlim()
    assert lo < 10.0 and hi > 20.0


def test_corner_plot_of_discrete_measures():
    # Two events padded to a common size: zero-weight points are not drawn.
    a = M(m1=ai.with_axes(np.array([[1.0, 2.0, 99.0], [3.0, 4.0, 5.0]]), ("event", "node")),
          chi=jnp.zeros(2))
    log_w = ai.with_axes(jnp.array([[0.0, 0.0, -jnp.inf], [0.0, 0.0, 0.0]]), ("event", "node"))
    mu = ai.DiscreteMeasure(a, log_w, ("node",))
    fig = ai.corner_plot(mu, fields=["m1"], bins=5)
    (ax,) = fig.get_axes()
    lo, hi = ax.get_xlim()
    assert lo < 1.0 and 5.0 < hi < 99.0
    heights = np.concatenate([p.get_xy()[:, 1] for p in ax.patches])
    assert np.all(np.isfinite(heights))
    samples = M.distribution(m1=dist.Normal(30, 5), chi=dist.Normal(jnp.zeros(2), 1).to_event(1))
    draws = ai.DiscreteMeasure.from_samples(samples.sample(key=0, N=200), ("draw",))
    fig = ai.corner_plot([draws, samples.sample(key=1, N=100)], labels=["measure", "draws"])
    assert len([x for x in fig.get_axes() if x.get_visible()]) == 6


def test_corner_plot_rejects_mixed_types():
    with pytest.raises(TypeError, match="one type"):
        ai.corner_plot([M(m1=1.0, chi=jnp.zeros(2)), Other(x=1.0)])
    with pytest.raises(ValueError, match="labels"):
        ai.corner_plot([M(m1=1.0, chi=jnp.zeros(2))], labels=["a", "b"])
    with pytest.raises(TypeError, match="parameter objects"):
        ai.corner_plot(ai.DiscreteMeasure.from_samples(
            ai.with_axes(jnp.zeros(3), ("node",)), ("node",)))
