"""Regression tests for compositional capabilities.

1. distributions (structured ones included) made inside ai.map
2. plain jax.jit with automatically named axes
3. automatic stratification of mixtures by MonteCarlo, Sobol and Quadrature
4. share_over with mass-dependent fractions and mass-dependent components
5. named and unnamed inputs together
6. the DiscreteMeasure display
and a hierarchical population inference that uses them together.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax.scipy.special import ndtri
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter_dataclass

jax.config.update("jax_enable_x64", True)


@parameter_dataclass
class X:
    x: float


@parameter_dataclass
class Spin:
    chi: float


@parameter_dataclass
class Mass:
    m: float


@parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


@parameter_dataclass
class Hyper:
    f: float


@dataclass(eq=False)
class Gauss(ai.Distribution):
    """ONE spin from a normal distribution, with an inverse-CDF transport."""

    mu: jax.Array = None
    sigma: jax.Array = None
    data_type = Spin
    unit_dim = 1

    def sample_single(self, key):
        return Spin(chi=self.mu + self.sigma * jax.random.normal(key))

    def logpdf_single(self, s):
        return norm.logpdf(s.chi, self.mu, self.sigma)

    def from_unit_single(self, u):
        return Spin(chi=self.mu + self.sigma * ndtri(u[0]))


def normal_x(mu, sd=0.5):
    return X.distribution(x=dist.Normal(mu, sd))


# ============================================================
# 1. Mapped structured distributions
# ============================================================

@parameter_dataclass
class XY:
    x: float
    y: float


def structured_at(m):
    """ONE structured distribution whose NumPyro parameters depend on m."""
    return XY.distribution(
        x=dist.Normal(m, 1.0),
        y=ai.conditional(lambda v: dist.Normal(v["x"] + m, 0.1), on="x"),
    )


def test_structured_distributions_made_by_map():
    ms = ai.NamedArray(jnp.array([0.0, 5.0, 10.0]), ("component",))
    batch = ai.map(structured_at, ms)
    assert batch.batch_sizes == {"component": 3}
    draws = batch.sample(key=0, N=4000)
    np.testing.assert_allclose(draws.x.mean(axis=1), [0.0, 5.0, 10.0], atol=0.1)
    np.testing.assert_allclose((draws.y - draws.x).mean(axis=1), [0.0, 5.0, 10.0], atol=0.01)
    v = XY(x=jnp.asarray(5.0), y=jnp.asarray(10.0))
    ref = [structured_at(m).logpdf(v) for m in (0.0, 5.0, 10.0)]
    np.testing.assert_allclose(batch.logpdf(v), ref, rtol=1e-10)
    # A mixture of them, stratified by Sobol.
    mix = ai.mixture(batch, weights=jnp.array([0.2, 0.3, 0.5]))
    mu = ai.discretize(mix, rule=ai.Sobol(N=512), key=0)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 6.5, atol=5e-3)


def test_structured_distributions_under_jit_and_grad():
    traces = []

    @jax.jit
    def log_p(d):
        traces.append(1)
        return d.logpdf(XY(x=1.0, y=2.0))

    vals = [log_p(structured_at(jnp.asarray(m))) for m in (0.0, 1.0, 2.0)]
    assert len(traces) == 1
    np.testing.assert_allclose(vals[1], structured_at(1.0).logpdf(XY(x=1.0, y=2.0)))
    g = jax.grad(lambda m: structured_at(m).logpdf(XY(x=1.0, y=2.0)))(0.5)
    eps = 1e-6
    fd = (structured_at(0.5 + eps).logpdf(XY(x=1.0, y=2.0))
          - structured_at(0.5 - eps).logpdf(XY(x=1.0, y=2.0))) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-6)


# ============================================================
# 2. Plain jax.jit with automatic axes
# ============================================================

def test_plain_jit_reuses_compilation_for_fresh_measures_and_samples():
    pop = normal_x(1.0)
    traces = []

    @jax.jit
    def mean(mu):
        traces.append(1)
        return mu.integrate(lambda p: p.x)

    for k in range(3):
        mean(ai.discretize(pop, rule=ai.MonteCarlo(N=100), key=k))
    assert len(traces) == 1


# ============================================================
# 3. Automatic stratification
# ============================================================

MIX = ai.mixture([normal_x(-1.0), normal_x(2.0)], weights=jnp.array([0.3, 0.7]))


@pytest.mark.parametrize("rule", [ai.MonteCarlo(N=2000), ai.Sobol(N=512), ai.Quadrature(nodes=64)])
def test_rules_stratify_mixtures(rule):
    mu = ai.discretize(MIX, rule=rule, key=0)
    assert mu.integration_layout.labels == ("component", "node")
    # Each component carries its probability in its weights.
    mass = jnp.exp(mu.log_weights.values).sum(axis=1)
    np.testing.assert_allclose(mass, [0.3, 0.7], rtol=1e-10)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 1.1, atol=0.03)


def test_monte_carlo_stratification_is_smooth_in_the_weights():
    def mean(w):
        mix = ai.mixture([normal_x(-1.0), normal_x(2.0)], weights=jnp.stack([w, 1 - w]))
        return ai.integrate(lambda p: p.x, over=mix, rule=ai.MonteCarlo(N=500), key=0)

    np.testing.assert_allclose(jax.grad(mean)(0.3), -3.0, atol=0.1)


def test_nested_and_conditional_mixtures():
    inner = ai.mixture([normal_x(5.0), normal_x(7.0)], weights=jnp.array([0.5, 0.5]))
    nested = ai.mixture([MIX, inner], weights=jnp.array([0.4, 0.6]))
    mu = ai.discretize(nested, rule=ai.MonteCarlo(N=1000), key=0)
    assert mu.integration_layout.labels == ("component_1", "component", "node")
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 0.4 * 1.1 + 0.6 * 6.0, atol=0.05)
    cond = ai.mixture([normal_x(-1.0), normal_x(2.0)],
                      weights=lambda h: jnp.stack([h.f, 1 - h.f]), parameter_type=Hyper)
    mu = ai.discretize(cond.condition(Hyper(f=0.25)), rule=ai.Sobol(N=256), key=0)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 1.25, atol=1e-3)


def test_mixture_fields_of_structured_distributions_are_stratified():
    @parameter_dataclass
    class Thing:
        m: float
        s: X

    pop = Thing.distribution(
        m=dist.Normal(30.0, 5.0),
        s=ai.mixture([normal_x(0.0), normal_x(10.0)],
                     weights=lambda h: jnp.stack([h.f, 1 - h.f]), parameter_type=Hyper),
    ).given(Hyper)
    for rule in (ai.Sobol(N=256), ai.MonteCarlo(N=2000)):
        mu = ai.discretize(pop.condition(Hyper(f=0.2)), rule=rule, key=1)
        assert mu.integration_layout.labels == ("component", "node")
        np.testing.assert_allclose(mu.integrate(lambda t: t.s.x), 8.0, atol=0.05)
    batched = ai.discretize(pop.condition(Hyper(f=jnp.array([0.1, 0.9]), batch_axes=("hyper",))),
                            rule=ai.Sobol(N=256), key=1)
    np.testing.assert_allclose(batched.integrate(lambda t: t.s.x), [9.0, 1.0], atol=0.01)
    # Sampling is ordinary sampling.
    assert pop.condition(Hyper(f=0.2)).sample(key=0, N=5).batch_shape == (5,)


# ============================================================
# 4. Shared randomness
# ============================================================

def spin_mixture(mass, mass_dependent_shapes):
    """ONE spin distribution for ONE mass: an aligned and an isotropic
    component whose fractions depend on the mass, and optionally whose
    aligned mean does too."""
    eta = jax.nn.sigmoid((mass.m - 30.0) / 5.0)
    shift = 0.01 * mass.m if mass_dependent_shapes else 0.0
    return ai.mixture(
        [Gauss(mu=0.8 + shift, sigma=jnp.asarray(0.05)),
         Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.3))],
        weights=jnp.stack([1 - eta, eta]),
    )


MASSES = ai.discretize(Mass.distribution(m=dist.Uniform(10.0, 50.0)),
                       rule=ai.Sobol(N=8, axis="mass_node"), key=0)


def product(mass_dependent_shapes, share):
    return ai.product(
        MASSES, lambda mass: spin_mixture(mass, mass_dependent_shapes), combine=Binary,
        rule=ai.Sobol(N=16), key=1, share_over="mass_node" if share else (),
    )


def test_shared_randomness_with_mass_dependent_fractions():
    nu = product(False, share=True)
    assert nu.integration_layout.labels == ("mass_node", "component", "node")
    chi = nu.points.spin.chi                          # (mass_node, component, node)
    # The same physical spin points at every mass node...
    np.testing.assert_allclose(chi[0], chi[5], atol=1e-12)
    # ...while the mixture fractions in the weights change with the mass.
    w = jnp.exp(nu.log_weights.values).sum(axis=2)    # (mass_node, component)
    assert not np.allclose(w[0], w[5])
    unshared = product(False, share=False).points.spin.chi
    assert not np.allclose(unshared[0], unshared[5])


def test_shared_randomness_with_mass_dependent_components():
    nu = product(True, share=True)
    chi = nu.points.spin.chi
    m = nu.points.mass.m
    # Physical spins change with the mass...
    assert not np.allclose(chi[0, 0], chi[5, 0])
    # ...but the base coordinates are shared: standardized aligned spins agree.
    z = (chi[:, 0] - (0.8 + 0.01 * m[:, 0])) / 0.05
    np.testing.assert_allclose(z[0], z[5], atol=1e-9)
    nu_un = product(True, share=False)
    z_un = (nu_un.points.spin.chi[:, 0] - (0.8 + 0.01 * nu_un.points.mass.m[:, 0])) / 0.05
    assert not np.allclose(z_un[0], z_un[5])


# ============================================================
# 5. Named and unnamed inputs
# ============================================================

def test_unnamed_inputs_never_silently_drop_names():
    named = X(x=jnp.arange(3.0), batch_axes=("event",))
    pop = normal_x(0.0)
    assert ai.map(lambda a, b: a.x + b.x, named, X(x=jnp.ones(3))).axes == ("event",)
    grid = X(x=jnp.ones((3, 4)), batch_axes=("event", "hyper"))
    with pytest.raises(ai.AxisError, match="ambiguous"):
        ai.map(lambda a, b: a.x + b.x, grid, X(x=jnp.ones(4)))
    with pytest.raises(ai.AxisError, match="ambiguous"):
        ai.map(lambda a, b: a.x + b.x, named, X(x=jnp.ones(5)))
    # The same policy applies when a parameter is built from its fields.
    b = Binary(mass=Mass(m=jnp.ones(3), batch_axes=("event",)), spin=Spin(chi=jnp.ones(3)))
    assert b.batch_axes == ("event",) and b.spin.batch_axes == ("event",)
    with pytest.raises(ai.AxisError):
        Binary(mass=Mass(m=jnp.ones((3, 4)), batch_axes=("event", "hyper")),
               spin=Spin(chi=jnp.ones((3, 4))))
    # Unnamed with unnamed keeps the positional rules.
    assert pop.logpdf(X(x=jnp.ones((2, 3)))).shape == (2, 3)


# ============================================================
# 6. Displays
# ============================================================

def test_discrete_measure_display_equation_and_points():
    mu = ai.discretize(MIX, rule=ai.Sobol(N=8), key=0)
    desc = mu.describe()
    assert r"w_{ki} \times (\cdot)" in desc.math
    assert "reduced" in desc.model_html
    assert "X:" in desc.model_html  # the points' own parameter display


# ============================================================
# A hierarchical population inference
# ============================================================

@dataclass
class Detector(ai.MeasurementProcess):
    """ONE estimate of mass and spin, with Gaussian errors."""

    parameter_type = Binary
    data_type = Binary

    def sample_single(self, b, key):
        k1, k2 = jax.random.split(key)
        return Binary(mass=Mass(m=b.mass.m + 2.0 * jax.random.normal(k1)),
                      spin=Spin(chi=b.spin.chi + 0.1 * jax.random.normal(k2)))

    def logpdf_single(self, d, b):
        return norm.logpdf(d.mass.m, b.mass.m, 2.0) + norm.logpdf(d.spin.chi, b.spin.chi, 0.1)


@parameter_dataclass
class PopHyper:
    mu_m: float
    m_t: float


def mass_population(L):
    return Mass.distribution(m=dist.Normal(L.mu_m, 6.0))


def spin_given_mass(mass, L):
    """ONE spin distribution for ONE mass: aligned below the transition mass
    m_t, isotropic above it."""
    eta = jax.nn.sigmoid((mass.m - L.m_t) / 3.0)
    return ai.mixture([Gauss(mu=jnp.asarray(0.7), sigma=jnp.asarray(0.05)),
                       Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.3))],
                      weights=jnp.stack([1 - eta, eta]))


def event_log_evidence(data, L):
    """log Z_e(L) for every event: a Sobol numerical product with fixed keys."""
    masses = ai.discretize(mass_population(L), rule=ai.Sobol(N=64, axis="mass_node"), key=0)
    nu = ai.product(masses, lambda mass: spin_given_mass(mass, L), combine=Binary,
                    rule=ai.Sobol(N=16), key=1, share_over="mass_node")
    return nu.log_integrate(log_values=Detector().logpdf(data, nu.points))


def simulate(L, n):
    masses = mass_population(L).sample(key=0, N=n)
    spins = jax.vmap(lambda m, k: spin_given_mass(Mass(m=m), L).sample_single(key=k))(
        masses.m, jax.random.split(jax.random.key(1), n))
    return Detector().sample(Binary(mass=masses, spin=spins), key=2)


def test_hierarchical_inference_with_mixtures_products_and_shared_randomness():
    truth = PopHyper(mu_m=30.0, m_t=32.0)
    data = simulate(truth, 60)
    log_z = event_log_evidence(data, truth)
    assert log_z.axes == ("draw",) and log_z.shape == (60,)
    # The numerical product agrees with brute-force Monte Carlo at the truth.
    big = jax.random.normal(jax.random.key(9), (200_000,)) * 6.0 + 30.0
    eta = jax.nn.sigmoid((big - 32.0) / 3.0)
    aligned = jax.random.uniform(jax.random.key(10), (200_000,)) > eta
    chi = jnp.where(aligned, 0.7 + 0.05 * jax.random.normal(jax.random.key(11), (200_000,)),
                    0.3 * jax.random.normal(jax.random.key(12), (200_000,)))
    for e in range(3):
        d = data[e]
        ref = jax.scipy.special.logsumexp(
            norm.logpdf(d.mass.m, big, 2.0) + norm.logpdf(d.spin.chi, chi, 0.1)) - np.log(200_000)
        np.testing.assert_allclose(log_z[e], ref, atol=0.05)

    def model(data):
        L = ai.sample("Lambda", PopHyper.distribution(mu_m=dist.Uniform(20.0, 40.0),
                                                      m_t=dist.Uniform(20.0, 45.0)))
        ai.factor("events", event_log_evidence(data, L).sum())

    post = ai.infer(model, data, seed=0, num_warmup=300, num_samples=400, summary=False)
    L = post.theta.Lambda
    assert abs(float(L.mu_m.mean()) - 30.0) < 3 * float(L.mu_m.std()) + 0.5
    assert abs(float(L.m_t.mean()) - 32.0) < 3 * float(L.m_t.std()) + 1.0
    assert np.all(np.isfinite(L.m_t))
