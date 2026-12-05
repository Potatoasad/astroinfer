"""Automatic axes: optional names, identities, sharing and display symbols."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import ndtri
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter_dataclass
from astroinfer.axes import Axis, index_symbols, same_axis


@parameter_dataclass
class Star:
    flux: float


@parameter_dataclass
class Seen:
    flux: float


@parameter_dataclass
class Hyper:
    mu: float


class Telescope(ai.MeasurementProcess):
    parameter_type = Star
    data_type = Seen

    def sample_single(self, s, key):
        return Seen(flux=s.flux + 0.1 * jax.random.normal(key))

    def logpdf_single(self, d, s):
        return norm.logpdf(d.flux, s.flux, 0.1)


population = Star.distribution(flux=lambda L: dist.Normal(L.mu, 1.0)).given(Hyper)
L = Hyper(mu=2.0)


def test_unnamed_sampling_pairs_by_inheritance():
    theta = population.sample(L, N=1000, key=0)
    data = Telescope().sample(theta, key=1)
    assert theta.batch_axes == ("draw",) and data.batch_axes == ("draw",)
    assert same_axis(theta.batch_axes[0], data.batch_axes[0])
    log_l = Telescope().logpdf(data, theta)
    assert log_l.shape == (1000,)
    np.testing.assert_allclose(
        log_l.values, norm.logpdf(data.flux, theta.flux, 0.1), rtol=1e-6
    )


def test_matching_automatic_names_pair_and_renaming_crosses():
    a = population.sample(L, N=100, key=0)
    b = Telescope().sample(population.sample(L, N=100, key=1), key=2)
    # Both have an automatic axis called "draw": they pair, as arrays would by position.
    assert Telescope().logpdf(b, a).shape == (100,)
    # A different name crosses them.
    crossed = Telescope().logpdf(b.rename_axes({"draw": "other"}), a)
    assert crossed.shape == (100, 100)
    assert a.batch_axes[0].automatic


def test_new_axes_are_renamed_within_an_object():
    stars = population.sample(L, N=4, key=0)
    data = Telescope().sample(stars, key=1, N=3)
    assert data.batch_axes == ("draw", "draw_1")


def test_plain_jit_does_not_recompile_for_new_samples():
    traces = []

    @jax.jit
    def mean_log_l(theta, data):
        traces.append(1)
        return Telescope().logpdf(data, theta).mean()

    for k in range(3):
        theta = population.sample(L, N=50, key=k)
        mean_log_l(theta, Telescope().sample(theta, key=k + 10))
    assert len(traces) == 1


def test_explicit_names_still_pair_and_cross():
    stars = Star(flux=jnp.arange(3.0), batch_axes=("event",))
    data = Telescope().sample(stars, key=0, N=4, axis=Axis("repeat", latex="r"))
    assert data.batch_axes == ("event", "repeat")
    hyp = Star(flux=jnp.linspace(0, 2, 5), batch_axes=("hypothesis",))
    assert Telescope().logpdf(data, hyp).axes == ("event", "repeat", "hypothesis")


def test_nested_discretization_and_automatic_stratification():
    comps = ai.map(lambda m: population.condition(Hyper(mu=m)),
                   ai.NamedArray(jnp.array([-1.0, 1.0, 3.0]), ("component",)))
    mix = ai.mixture(comps, weights=jnp.array([0.2, 0.3, 0.5]))
    assert ai.axes.axis_name(mix.axis) == "component"
    mu = ai.discretize(mix, rule=ai.Sobol(N=256), key=0)  # Sobol stratifies the mixture
    assert mu.integration_layout.labels == ("component", "node")
    np.testing.assert_allclose(ai.integrate(lambda s: s.flux, over=mu), 1.6, atol=1e-2)
    explicit = ai.discretize(mix, rule=ai.Stratified(ai.Sobol(N=256)), key=0)
    np.testing.assert_allclose(explicit.log_mass, mu.log_mass)


def test_share_over_shares_base_randomness():
    masses = ai.discretize(population.condition(L), rule=ai.Sobol(N=8, axis="mass_node"), key=0)

    @parameter_dataclass
    class Pair:
        star: Star
        spin: Seen

    kernel = lambda s: Telescope().condition(s)  # noqa: E731
    shared = ai.product(masses, kernel, combine=Pair, rule=ai.MonteCarlo(N=16), key=1,
                        share_over="mass_node")
    offsets = shared.points.spin.flux - shared.points.star.flux
    np.testing.assert_allclose(offsets[0], offsets[3], atol=1e-6)  # same base draws
    independent = ai.product(masses, kernel, combine=Pair, rule=ai.MonteCarlo(N=16), key=1)
    offs = independent.points.spin.flux - independent.points.star.flux
    assert not np.allclose(offs[0], offs[3])
    with pytest.raises(ai.AxisError, match="share_over"):
        ai.product(masses, kernel, combine=Pair, rule=ai.MonteCarlo(N=16), key=1,
                   share_over="nonexistent")


def test_index_symbols():
    assert index_symbols(["event", "component", "node"]) == ["e", "k", "i"]
    assert index_symbols(["chain", "draw"]) == ["c", "j"]
    e1, e2 = index_symbols(["experiment", "event"])
    assert e1 == "e" and e2 != "e"
    assert index_symbols([Axis("time", latex=r"\tau")]) == [r"\tau"]


def test_rebuilt_measures_do_not_recompile():
    traces = []

    @jax.jit
    def mean(mu):
        traces.append(1)
        return mu.integrate(lambda s: s.flux)

    for _ in range(3):
        mean(ai.discretize(population.condition(L), rule=ai.Sobol(N=64), key=0))
    assert len(traces) == 1
