"""Named axes through ConditionalDistribution and MeasurementProcess.

The coin-flip measurement below is written for ONE coin and ONE experiment;
none of these tests change it.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import astroinfer as ai
from astroinfer import AxisError


@ai.parameter_dataclass
class Coin:
    p: float


@ai.parameter_dataclass
class Flips:
    heads: float = ai.parameter(index=("flip",))


class CoinFlips(ai.MeasurementProcess):
    parameter_type = Coin
    data_type = Flips
    n_flips = 20

    def sample_single(self, theta, key):
        """Given ONE coin and ONE key, flip it n_flips times."""
        return Flips(heads=jax.random.bernoulli(key, theta.p, (self.n_flips,)).astype(float))

    def logpdf_single(self, d, theta):
        """Given ONE sequence of flips and ONE coin, return ONE log likelihood."""
        h = d.heads
        return jnp.sum(h * jnp.log(theta.p) + (1 - h) * jnp.log1p(-theta.p))


def experiments(E=5):
    coins = Coin(p=jnp.linspace(0.2, 0.8, E), batch_axes=("experiment",))
    return CoinFlips().sample(coins, key=0)


def test_sample_keeps_condition_axes():
    d = experiments()
    assert d.batch_axes == ("experiment",)
    assert d.heads.shape == (5, 20)


def test_named_sample_axis():
    coins = Coin(p=jnp.array([0.1, 0.9]), batch_axes=("experiment",))
    d = CoinFlips().sample(coins, key=0, N=3, axis="repeat")
    assert d.batch_sizes == {"experiment": 2, "repeat": 3}
    one = CoinFlips().sample(coins, key=0, N=1, axis="repeat")
    assert one.batch_sizes == {"experiment": 2, "repeat": 1}
    # Independent keys across experiments and repeats.
    assert not np.array_equal(d.heads[0, 0], d.heads[0, 1])
    # Without axis=, the sample axis is named automatically.
    auto = CoinFlips().sample(coins, key=0, N=3)
    assert auto.batch_sizes == {"experiment": 2, "draw": 3}
    # Automatic: its display name is "draw", but it is not the user's axis "draw".
    assert not ai.axes.same_axis(auto.batch_axes[1], "draw")


def test_unbatched_condition_with_named_sample_axis():
    d = CoinFlips().sample(Coin(p=0.5), key=0, N=4, axis="experiment")
    assert d.batch_sizes == {"experiment": 4}


def test_paired_and_cartesian_likelihood():
    """data: experiment, hypotheses: hypothesis -> experiment x hypothesis."""
    d = experiments(5)
    hyp = Coin(p=jnp.linspace(0.05, 0.95, 7), batch_axes=("hypothesis",))
    m = CoinFlips()
    log_L = m.logpdf(d, hyp)
    assert log_L.axes == ("experiment", "hypothesis")
    assert log_L.shape == (5, 7)
    for e in range(5):
        for h in range(7):
            expected = m.logpdf_single(d.isel(experiment=e), hyp.isel(hypothesis=h))
            np.testing.assert_allclose(log_L.values[e, h], expected, rtol=1e-6)

    # Renaming hypothesis -> experiment requests paired evaluation.
    paired_h = Coin(p=jnp.linspace(0.1, 0.9, 5), batch_axes=("hypothesis",))
    paired = m.logpdf(d, paired_h.rename_axes(hypothesis="experiment"))
    assert paired.axes == ("experiment",)
    crossed = m.logpdf(d, paired_h)
    np.testing.assert_allclose(paired.values, jnp.diag(crossed.values), rtol=1e-6)


def test_conditioned_distribution_matches():
    d = experiments(3)
    hyp = Coin(p=jnp.array([0.3, 0.6]), batch_axes=("hypothesis",))
    m = CoinFlips()
    a = m.logpdf(d, hyp)
    b = m.condition(hyp).logpdf(d)
    np.testing.assert_allclose(a.values, b.values)
    assert b.axes == a.axes


def test_unnamed_path_is_unchanged():
    coins = Coin(p=jnp.linspace(0.2, 0.8, 4))
    d = CoinFlips().sample(coins, key=0)
    assert d.batch_axes is None
    out = CoinFlips().logpdf(d, coins)
    assert out.shape == (4,)
    assert not isinstance(out, ai.NamedArray)


def test_named_and_unnamed_mix_is_positional():
    d = experiments(4)
    lp = CoinFlips().logpdf(d, Coin(p=jnp.linspace(0.2, 0.8, 4)))
    assert not isinstance(lp, ai.NamedArray) and lp.shape == (4,)
    with pytest.raises(AxisError, match="outer"):
        CoinFlips().logpdf(d, Coin(p=jnp.array([0.5]), batch_axes=("h",)), outer=True)


def test_evidence_by_grid_integration_under_jit():
    """log Z = log integral L(d | p) dp over a uniform prior, by midpoint rule."""
    d = experiments(3)
    K = 2000
    grid = Coin(p=(jnp.arange(K) + 0.5) / K, batch_axes=("grid",))

    @jax.jit
    def log_evidence(d):
        return CoinFlips().logpdf(d, grid).logmeanexp(axis="grid")

    log_Z = log_evidence(d)
    assert log_Z.axes == ("experiment",)
    k = d.heads.sum(-1)
    n = d.heads.shape[-1]
    exact = jax.scipy.special.betaln(k + 1, n - k + 1)
    np.testing.assert_allclose(log_Z.values, exact, rtol=1e-4)
