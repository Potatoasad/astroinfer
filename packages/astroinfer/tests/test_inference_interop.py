"""Phase 7: named plates, factors, reconstruction and posterior layouts."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass

jax.config.update("jax_enable_x64", True)

RUN = dict(num_warmup=300, num_samples=600, seed=0, summary=False)


@parameter_dataclass
class Coin:
    p: float


@parameter_dataclass
class Flips:
    heads: float = parameter(index=("flip",))


class CoinFlips(ai.MeasurementProcess):
    parameter_type = Coin
    data_type = Flips

    def sample_single(self, theta, key):
        return Flips(heads=jax.random.bernoulli(key, theta.p, (20,)).astype(float))

    def logpdf_single(self, d, theta):
        h = d.heads
        return jnp.sum(h * jnp.log(theta.p) + (1 - h) * jnp.log1p(-theta.p))


def test_coin_flip_posterior():
    flips = Flips(heads=jnp.array([1.0] * 14 + [0.0] * 6))

    def model():
        coin = ai.sample("coin", Coin.distribution(p=dist.Beta(1.0, 1.0)))
        ai.sample("flips", CoinFlips(), coin, obs=flips)

    post = ai.infer(model, **RUN)
    np.testing.assert_allclose(np.mean(post.theta.coin.p), 15 / 22, atol=0.02)


@parameter_dataclass
class Star:
    flux: float


@parameter_dataclass
class Measured:
    flux: float


class Photometry(ai.MeasurementProcess):
    parameter_type = Star
    data_type = Measured

    def sample_single(self, star, key):
        return Measured(flux=star.flux + 0.1 * jax.random.normal(key))

    def logpdf_single(self, d, star):
        return norm.logpdf(d.flux, star.flux, 0.1)


def test_named_plates_line_up_with_named_data():
    data = Measured(flux=jnp.array([1.0, 2.0, 3.0, 4.0]), batch_axes=("event",))

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        with numpyro.plate("event", 4):
            star = ai.sample("star", Star.distribution(flux=dist.Normal(mu, 1.0)))
            assert star.batch_axes == ("event",)
            ai.sample("d", Photometry(), star, obs=data)

    post = ai.infer(model, **RUN)
    assert post.theta.star.flux.shape == (1, 600, 4)
    np.testing.assert_allclose(np.mean(post.theta.mu), 2.5, atol=0.3)
    named = post.named_theta
    assert type(named.star) is Star
    assert named.star.batch_axes == ("chain", "draw", "event")
    assert named.mu.axes == ("chain", "draw")
    pred = Photometry().sample(named.star, key=0)
    assert pred.batch_sizes == {"chain": 1, "draw": 600, "event": 4}
    lp = Photometry().logpdf(data, named.star)
    assert set(lp.axes) == {"chain", "draw", "event"}


def test_factor_with_named_arrays():
    data = Measured(flux=jnp.array([0.5, 1.5]), batch_axes=("event",))

    def summed():
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        lp = ai.map(lambda d: norm.logpdf(d.flux, mu, 1.0), data)
        ai.factor("like", lp.sum("event"))

    def plated():
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        lp = ai.map(lambda d: norm.logpdf(d.flux, mu, 1.0), data)
        with numpyro.plate("event", 2):
            ai.factor("like", lp)

    a = ai.infer(summed, **RUN)
    b = ai.infer(plated, **RUN)
    np.testing.assert_allclose(np.mean(a.theta.mu), np.mean(b.theta.mu), atol=1e-8)

    def unreduced():
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        ai.factor("like", ai.map(lambda d: norm.logpdf(d.flux, mu, 1.0), data))

    with pytest.raises(ai.AxisError, match="not plates"):
        ai.infer(unreduced, **RUN)


@parameter_dataclass
class Amp:
    a: float
    b: float


@parameter_dataclass
class Hyper:
    mu: float


@parameter_dataclass
class Obs:
    y: float


# a ~ Normal(mu, 2), b ~ Normal(-1, 0.5), as ONE Gaussian over Amp (the analytic rule needs
# a Gaussian law).
PRIOR = ai.conditional(
    lambda L: ai.Gaussian(Amp(a=L.mu, b=-1.0), jnp.diag(jnp.array([2.0, 0.5]))),
    input_type=Hyper, output_type=Amp)
Y = jnp.array([0.7, 2.0, -3.0, 1.0])


def exact_mu():
    n, s2 = len(Y), 0.09 + 4.0 + 1.0
    prec = 1 / 9 + n / s2
    return float(np.sum(Y + 2) / s2 / prec), float(prec ** -0.5)


def exact_signal_mean():
    """E[a_e + 2 b_e | y] in the joint Gaussian model, by conditioning."""
    n = len(Y)
    # Variables: mu, a_1..a_n, b_1..b_n; observations y_e = a_e + 2 b_e + noise.
    dim = 1 + 2 * n
    mean = np.concatenate([[0.0], np.zeros(n), -np.ones(n)])
    cov = np.zeros((dim, dim))
    cov[0, 0] = 9.0
    for e in range(n):
        cov[0, 1 + e] = cov[1 + e, 0] = 9.0
        for f in range(n):
            cov[1 + e, 1 + f] = 9.0 + (4.0 if e == f else 0.0)
        cov[1 + n + e, 1 + n + e] = 0.25
    G = np.zeros((n, dim))
    for e in range(n):
        G[e, 1 + e], G[e, 1 + n + e] = 1.0, 2.0
    S = G @ cov @ G.T + 0.09 * np.eye(n)
    post_mean = mean + cov @ G.T @ np.linalg.solve(S, np.asarray(Y) - G @ mean)
    return G @ post_mean


def test_analytic_marginalization_with_reconstruction():
    data = Obs(y=Y, batch_axes=("event",))

    def model(data):
        mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
        prior = PRIOR.condition(Hyper(mu=mu))
        m = ai.map(lambda d: ai.marginalize(lambda t: norm.logpdf(d.y, t.a + 2 * t.b, 0.3),
                                            over=prior, rule=ai.GaussianQuadratic()), data)
        ai.factor("events", m.log_value.sum("event"))
        ai.reconstruct("amps", m.posterior)

    post = ai.infer(model, data, num_warmup=500, num_samples=2000, seed=1, summary=False)
    mean, sd = exact_mu()
    np.testing.assert_allclose(np.mean(post.theta.mu), mean, atol=0.12)
    np.testing.assert_allclose(np.std(post.theta.mu), sd, rtol=0.1)
    amps = post.theta.amps
    assert amps.a.shape == (1, 2000, 4)
    signal = np.mean(amps.a + 2 * amps.b, axis=(0, 1))
    np.testing.assert_allclose(signal, exact_signal_mean(), atol=0.05)
    assert "amps" in post.metadata["marginalized"]


def test_reconstruction_from_a_discrete_posterior():
    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
        prior = PRIOR.condition(Hyper(mu=mu))
        m = ai.marginalize(lambda t: norm.logpdf(0.7, t.a + 2 * t.b, 0.3), over=prior,
                           rule=ai.Sobol(N=1024), key=0)
        ai.factor("event", m.log_value)
        ai.reconstruct("amps", m.posterior)

    post = ai.infer(model, num_warmup=200, num_samples=400, seed=0, summary=False)
    assert post.theta.amps.a.shape == (1, 400)
    assert np.all(np.isfinite(post.theta.amps.a))


def test_deterministic_approximate_targets():
    """A fixed-key Sobol evidence gives the same potential at every call."""
    from numpyro.infer.util import potential_energy

    data = jnp.array([0.3, -0.2, 0.8])

    @dataclass(eq=False)
    class Normal1(ai.Distribution):
        mu: jax.Array = None
        data_type = Obs
        unit_dim = 1

        def sample_single(self, key):
            return Obs(y=self.mu + jax.random.normal(key))

        def logpdf_single(self, v):
            return norm.logpdf(v.y, self.mu, 1.0)

        def from_unit_single(self, u):
            return Obs(y=self.mu + jax.scipy.special.ndtri(u[0]))

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        lz = ai.log_integrate(lambda v: jnp.sum(norm.logpdf(data, v.y, 0.5)),
                              over=Normal1(mu=mu), rule=ai.Sobol(N=512), key=0)
        ai.factor("evidence", lz)

    params = {"mu": jnp.asarray(0.4)}
    e1 = potential_energy(model, (), {}, params)
    e2 = potential_energy(model, (), {}, params)
    assert e1 == e2
    post = ai.infer(model, **RUN)
    assert np.all(np.isfinite(post.theta.mu))


def test_named_posterior_prediction():
    def model():
        ai.sample("coin", Coin.distribution(p=dist.Beta(2.0, 2.0)))

    post = ai.infer(model, num_warmup=100, num_samples=50, seed=0, summary=False)
    coins = post.named_theta.coin
    assert coins.batch_axes == ("chain", "draw")
    pred = CoinFlips().sample(coins, key=0)
    assert pred.batch_axes == ("chain", "draw")
    flips = Flips(heads=jnp.ones((3, 20)), batch_axes=("event",))
    lp = CoinFlips().logpdf(flips, coins)
    assert lp.axes == ("event", "chain", "draw")
