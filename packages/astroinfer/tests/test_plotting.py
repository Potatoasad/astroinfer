"""ai.corner_plot."""
import jax.numpy as jnp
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
    named = ai.with_axes(p.sample(key=1, N=(2, 50)), ("chain", "draw"))
    truth = M(m1=30.0, chi=jnp.array([0.1, -0.2]))
    fig = ai.corner_plot([draws, named, truth], labels=["prior", "posterior", "truth"])
    axes = fig.get_axes()
    visible = [a for a in axes if a.get_visible()]
    assert len(axes) == 9 and len(visible) == 6  # m1, chi_0, chi_1
    assert visible[-1].get_xlabel() == r"$\chi_{1}$"
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["prior", "posterior", "truth"]
    one = ai.corner_plot(truth, fields=["m1"])
    assert len(one.get_axes()) == 1


def test_corner_plot_rejects_mixed_types():
    with pytest.raises(TypeError, match="one type"):
        ai.corner_plot([M(m1=1.0, chi=jnp.zeros(2)), Other(x=1.0)])
    with pytest.raises(ValueError, match="labels"):
        ai.corner_plot([M(m1=1.0, chi=jnp.zeros(2))], labels=["a", "b"])
