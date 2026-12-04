"""Phase 9: scientific acceptance examples, written for ONE object each.

    ringdown     a linear Gaussian amplitude model, marginalized analytically and
                 compared with the Cholesky implementation of notebook 08
    selection    detection on observed SNR: analytic, forward-simulated and
                 found-injection selection integrals
    zero spin    a Dirac (fixed) spin population against continuous ones, with
                 common integration points shared across observations
    proposal     the event-informed proposal construction of example 4, where the
                 spin density is never evaluated
"""
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import log_ndtr, ndtr, ndtri
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass

jax.config.update("jax_enable_x64", True)


# ============================================================
# Ringdown: analytic amplitude marginalization
# ============================================================

@parameter_dataclass
class Quadratures:
    ax: float = parameter(index=("mode",))
    ay: float = parameter(index=("mode",))


@parameter_dataclass
class Strain:
    h: float = parameter(index=("time",))


T = jnp.linspace(0.0, 0.05, 200)
FREQ = jnp.array([250.0, 240.0])
TAU = jnp.array([0.004, 0.0013])
SIGMA = 0.3


def waveform(a):
    """ONE strain from ONE set of quadratures: a sum of damped sinusoids."""
    env = jnp.exp(-T[:, None] / TAU)
    phase = 2 * jnp.pi * FREQ * T[:, None]
    return jnp.sum(env * (a.ax * jnp.cos(phase) + a.ay * jnp.sin(phase)), axis=1)


class Ringdown(ai.MeasurementProcess):
    """ONE strain given ONE set of quadratures, with white noise."""

    parameter_type = Quadratures
    data_type = Strain

    def sample_single(self, a, key):
        return Strain(h=waveform(a) + SIGMA * jax.random.normal(key, T.shape))

    def logpdf_single(self, d, a):
        return jnp.sum(norm.logpdf(d.h, waveform(a), SIGMA))


SCALE = 2.0
PRIOR = Quadratures.distribution(ax=dist.Normal(jnp.zeros(2), SCALE).to_event(1),
                                 ay=dist.Normal(jnp.zeros(2), SCALE).to_event(1))


def notebook_08(d):
    """log L(d) and the posterior mean of a, as notebook 08 computes them
    (whitened design matrix, Cholesky factor of I + W^T W)."""
    s = jnp.full(4, SCALE)

    def signal(x):
        return waveform(Quadratures(ax=x[:2], ay=x[2:]))

    M = jax.jacfwd(signal)(jnp.zeros(4)) * s
    W = M / SIGMA
    z = d.h / SIGMA
    R = jnp.linalg.cholesky(jnp.eye(4) + W.T @ W)
    u = solve_triangular(R, W.T @ z, lower=True)
    log_l = (-0.5 * z @ z + 0.5 * u @ u - jnp.sum(jnp.log(jnp.diag(R)))
             - z.size * jnp.log(SIGMA) - 0.5 * z.size * jnp.log(2 * jnp.pi))
    mean = s * solve_triangular(R.T, u, lower=False)
    return log_l, mean


def test_ringdown_gaussian_quadratic_matches_notebook_08():
    truth = Quadratures(ax=jnp.array([1.0, -0.5]), ay=jnp.array([0.3, 0.8]))
    d = Ringdown().sample(truth, key=0)
    m = ai.marginalize(lambda a: Ringdown().logpdf_single(d, a), over=PRIOR,
                       rule=ai.GaussianQuadratic())
    ref, mean = notebook_08(d)
    np.testing.assert_allclose(m.log_value.values, ref, rtol=1e-10)
    np.testing.assert_allclose(m.posterior.mean, mean, rtol=1e-8, atol=1e-10)

    # Benchmark: both compiled, the same data; recorded, not asserted.
    gq = jax.jit(lambda d: ai.marginalize(lambda a: Ringdown().logpdf_single(d, a), over=PRIOR,
                                          rule=ai.GaussianQuadratic()).log_value.values)
    nb = jax.jit(lambda d: notebook_08(d)[0])
    for f in (gq, nb):
        f(d).block_until_ready()
    times = {}
    for name, f in (("GaussianQuadratic", gq), ("notebook 08", nb)):
        t0 = time.perf_counter()
        for _ in range(200):
            f(d).block_until_ready()
        times[name] = (time.perf_counter() - t0) / 200
    print("ringdown marginal likelihood, seconds per call:", times)


def test_ringdown_numerical_marginalization_agrees_and_handles_other_priors():
    truth = Quadratures(ax=jnp.array([1.0, -0.5]), ay=jnp.array([0.3, 0.8]))
    d = Ringdown().sample(truth, key=0)
    f = lambda a: Ringdown().logpdf_single(d, a)  # noqa: E731
    exact = ai.marginalize(f, over=PRIOR, rule=ai.GaussianQuadratic()).log_value.values
    importance = ai.Importance(proposal=ai.marginalize(f, over=PRIOR, rule=ai.GaussianQuadratic()).posterior,
                               rule=ai.MonteCarlo(N=4096))
    numeric = ai.log_integrate(f, over=PRIOR, rule=importance, key=1).values
    np.testing.assert_allclose(numeric, exact, atol=1e-3)
    # A Laplace amplitude prior is not Gaussian: GaussianQuadratic refuses, importance works.
    laplace = Quadratures.distribution(ax=dist.Laplace(jnp.zeros(2), SCALE).to_event(1),
                                       ay=dist.Laplace(jnp.zeros(2), SCALE).to_event(1))
    try:
        ai.marginalize(f, over=laplace, rule=ai.GaussianQuadratic())
        raise AssertionError("expected a TypeError")
    except TypeError as e:
        assert "Gaussian" in str(e)
    lz = ai.log_integrate(f, over=laplace, rule=importance, key=2).values
    assert np.isfinite(lz) and abs(lz - exact) < 5


# ============================================================
# Selection effects
# ============================================================

@parameter_dataclass
class Source:
    snr: float


@parameter_dataclass
class Detection:
    snr_obs: float


RHO_MIN = 8.0


class SNRMeasurement(ai.MeasurementProcess):
    """ONE observed SNR, Normal(true SNR, 1)."""

    parameter_type = Source
    data_type = Detection

    def sample_single(self, s, key):
        return Detection(snr_obs=s.snr + jax.random.normal(key))

    def logpdf_single(self, d, s):
        return norm.logpdf(d.snr_obs, s.snr, 1.0)


def is_detected(d):
    """Given ONE observation, whether it is detected."""
    return (d.snr_obs > RHO_MIN).astype(float)


def log_p_det(s):
    """log P(det | theta), the detection rule integrated over the noise analytically."""
    return log_ndtr(s.snr - RHO_MIN)


def test_selection_integrals_agree():
    meas = SNRMeasurement()
    s = Source(snr=jnp.asarray(8.5))
    p_det_mc = ai.integrate(is_detected, over=meas.condition(s),
                            rule=ai.MonteCarlo(N=20000, axis="noise_node"), key=0).values
    np.testing.assert_allclose(p_det_mc, ndtr(0.5), atol=0.01)

    mu, sd = 9.0, 2.0
    population = Source.distribution(snr=dist.Normal(mu, sd))
    exact = float(jnp.log(ndtr((mu - RHO_MIN) / jnp.sqrt(1 + sd ** 2))))
    log_alpha = ai.log_integrate(log_p_det, over=population, rule=ai.Sobol(N=4096), key=0).values
    np.testing.assert_allclose(log_alpha, exact, atol=2e-3)

    # Found injections: drawn from g, detected by the rule, weighted by 1/(g N_generated).
    n_gen = 200_000
    g = dist.Normal(10.0, 4.0)
    snr = g.sample(jax.random.key(3), (n_gen,))
    obs = snr + jax.random.normal(jax.random.key(4), (n_gen,))
    found = obs > RHO_MIN
    snr_found = snr[found]
    injections = ai.DiscreteMeasure(
        Source(snr=snr_found, batch_axes=("injection",)),
        log_weights=-g.log_prob(snr_found) - jnp.log(n_gen),
        integration_axes=("injection",),
    )
    widths = ai.NamedArray(jnp.array([sd]), ("hyper",))
    log_alpha_inj = injections.log_integrate(log_values=ai.map(
        lambda p, w: norm.logpdf(p.snr, mu, w), injections.points, widths))
    np.testing.assert_allclose(log_alpha_inj.values[0], exact, atol=0.01)


# ============================================================
# Zero-spin recovery
# ============================================================

@parameter_dataclass
class Binary:
    mass: float
    chi: float


@parameter_dataclass
class Estimate:
    mass_hat: float
    chi_hat: float


class Detector(ai.MeasurementProcess):
    """ONE estimate of mass and spin with Gaussian errors."""

    parameter_type = Binary
    data_type = Estimate

    def sample_single(self, b, key):
        k1, k2 = jax.random.split(key)
        return Estimate(mass_hat=b.mass + 2.0 * jax.random.normal(k1),
                        chi_hat=b.chi + 0.1 * jax.random.normal(k2))

    def logpdf_single(self, d, b):
        return norm.logpdf(d.mass_hat, b.mass, 2.0) + norm.logpdf(d.chi_hat, b.chi, 0.1)


def test_zero_spin_population_is_a_dirac_measure():
    zero = Binary.distribution(mass=dist.Normal(30.0, 5.0), chi=0.0)
    # The fixed field is not a density: values off it have zero mass, not a small density.
    assert zero.logpdf(Binary(mass=30.0, chi=0.01)) == -jnp.inf
    assert np.isfinite(zero.logpdf(Binary(mass=30.0, chi=0.0)))

    truth = zero.sample(key=0, N=5)
    data = Detector().sample(ai.with_axes(truth, ("event",)), key=1)
    assert data.batch_axes == ("event",)

    # Common points: one Sobol measure over the population, crossed with every event.
    mu = ai.discretize(zero, rule=ai.Sobol(N=2048), key=0)
    assert np.all(mu.points.chi == 0.0)
    log_z = mu.log_integrate(log_values=Detector().logpdf(data, mu.points))
    assert log_z.axes == ("event",)
    # Exact: the mass integral is Gaussian; the spin is evaluated at zero.
    ref = (norm.logpdf(data.mass_hat, 30.0, jnp.sqrt(4.0 + 25.0))
           + norm.logpdf(data.chi_hat, 0.0, 0.1))
    np.testing.assert_allclose(log_z.values, ref, atol=1e-3)

    # Continuous spin populations approach the Dirac one as they narrow.
    errors = []
    for width in (0.1, 0.01, 0.001):
        cont = Binary.distribution(mass=dist.Normal(30.0, 5.0), chi=dist.Normal(0.0, width))
        mu_c = ai.discretize(cont, rule=ai.Sobol(N=2048), key=0)
        lz = mu_c.log_integrate(log_values=Detector().logpdf(data, mu_c.points))
        errors.append(float(jnp.max(jnp.abs(lz.values - ref))))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 2e-3


# ============================================================
# Event-informed proposal (example 4)
# ============================================================

@parameter_dataclass
class Hyper:
    mu_m: float
    mu_chi: float


@dataclass(eq=False)
class MassPopulation(ai.ConditionalDistribution):
    """ONE mass given ONE hyperparameter configuration."""

    parameter_type = Hyper
    data_type = float

    def sample_single(self, L, key):
        return L.mu_m + 5.0 * jax.random.normal(key)

    def logpdf_single(self, m, L):
        return norm.logpdf(m, L.mu_m, 5.0)


class SpinPopulation(ai.ConditionalDistribution):
    """ONE spin given ONE mass and ONE hyperparameter configuration. It is
    only ever sampled through its transport; evaluating its density fails."""

    parameter_type = {"mass": float, "L": Hyper}
    data_type = float
    unit_dim = 1

    def sample_single(self, *, mass, L, key):
        return L.mu_chi + 0.01 * mass + 0.1 * jax.random.normal(key)

    def from_unit_single(self, u, *, mass, L):
        return L.mu_chi + 0.01 * mass + 0.1 * ndtri(u[0])

    def logpdf_single(self, chi, *, mass, L):
        raise AssertionError("the spin density must not be evaluated")


def test_event_informed_proposal_construction():
    L = Hyper(mu_m=30.0, mu_chi=0.2)
    d = Estimate(mass_hat=jnp.asarray(33.0), chi_hat=jnp.asarray(0.45))

    # An event-specific proposal for the mass, wider than its likelihood.
    proposal = ai.as_distribution(dist.Normal(33.0, 4.0))
    mu_mass = ai.discretize(proposal, rule=ai.Sobol(N=512, axis="mass_node"), key=0)
    mu_mass = mu_mass.reweight(log_values=-ai.map(lambda m: proposal.logpdf_single(m), mu_mass.points))
    # At the hyperparameters: the mass population density, then the spins by transport.
    mu_mass_L = mu_mass.reweight(log_values=ai.map(
        lambda m: MassPopulation().logpdf_single(m, L), mu_mass.points))
    mu_binary_L = ai.product(
        mu_mass_L, SpinPopulation().condition(L=L),
        combine=lambda m, chi: Binary(mass=m, chi=chi),
        on="mass", rule=ai.Sobol(N=64, axis="spin_node"), key=1,
    )
    assert mu_binary_L.integration_axes == ("mass_node", "spin_node")
    log_l = Detector().logpdf(d, mu_binary_L.points)
    log_z = ai.log_integrate(log_values=log_l, over=mu_binary_L).values

    # Reference: sample complete binaries from the population.
    m = 30.0 + 5.0 * jax.random.normal(jax.random.key(5), (400_000,))
    chi = 0.2 + 0.01 * m + 0.1 * jax.random.normal(jax.random.key(6), (400_000,))
    ref = jax.scipy.special.logsumexp(
        norm.logpdf(33.0, m, 2.0) + norm.logpdf(0.45, chi, 0.1)) - jnp.log(400_000)
    np.testing.assert_allclose(log_z, ref, atol=0.01)
