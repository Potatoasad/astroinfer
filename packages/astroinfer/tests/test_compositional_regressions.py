"""Regression tests for compositional capabilities, through ``import astroinfer as ai``.

1. laws built inside ai.map, including conditional products
2. plain jax.jit with automatically named axes
3. automatic stratification of mixtures by MonteCarlo, Sobol and Stratified quadrature
4. share_over with mass-dependent fractions and mass-dependent components
5. named and unnamed inputs together
6. the DiscreteMeasure display
and a hierarchical population inference that uses them together.
"""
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
    output_type = Spin

    @property
    def unit_dim(self):
        return 1

    def sample_single(self, key):
        return Spin(chi=self.mu + self.sigma * jax.random.normal(key))

    def logpdf_single(self, s):
        return norm.logpdf(s.chi, self.mu, self.sigma)

    def from_unit_single(self, u):
        return Spin(chi=self.mu + self.sigma * ndtri(u[0]))


def normal_x(mu, sd=0.5):
    return X.distribution(x=dist.Normal(mu, sd))


# ============================================================
# 1. Laws made by ai.map
# ============================================================

@parameter_dataclass
class XY:
    x: float
    y: float


def law_at(m):
    """ONE law of (x, y) whose parameters depend on m: x ~ N(m, 1),
    y | x ~ N(x + m, 0.1)."""
    return ai.product(dist.Normal(m, 1.0), lambda x: dist.Normal(x + m, 0.1), combine=XY)


def test_laws_made_by_map():
    ms = ai.with_axes(jnp.array([0.0, 5.0, 10.0]), ("component",))
    batch = ai.map(law_at, ms)
    assert batch.batch_axes == ("component",)
    draws = batch.sample(key=0, N=4000)
    np.testing.assert_allclose(draws.field("x").mean("draw").values, [0.0, 5.0, 10.0], atol=0.1)
    np.testing.assert_allclose((draws.field("y") - draws.field("x")).mean("draw").values,
                               [0.0, 5.0, 10.0], atol=0.01)
    v = XY(x=5.0, y=10.0)
    ref = [law_at(m).logpdf(v) for m in (0.0, 5.0, 10.0)]
    np.testing.assert_allclose(batch.logpdf(v).values, ref, rtol=1e-10)
    mix = ai.mixture(batch, weights=jnp.array([0.2, 0.3, 0.5]))
    mu = ai.discretize(mix, rule=ai.Sobol(512), key=0)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 6.5, atol=0.01)


def test_laws_under_jit_and_grad():
    traces = []

    @jax.jit
    def log_p(d):
        traces.append(1)
        return d.logpdf(XY(x=1.0, y=2.0))

    vals = [log_p(law_at(jnp.asarray(m))) for m in (0.0, 1.0, 2.0)]
    assert len(traces) == 1
    np.testing.assert_allclose(vals[1], law_at(1.0).logpdf(XY(x=1.0, y=2.0)))
    g = jax.grad(lambda m: law_at(m).logpdf(XY(x=1.0, y=2.0)))(0.5)
    eps = 1e-6
    fd = (law_at(0.5 + eps).logpdf(XY(x=1.0, y=2.0)) - law_at(0.5 - eps).logpdf(XY(x=1.0, y=2.0))) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-6)


# ============================================================
# 2. Plain jax.jit with automatic axes
# ============================================================

def test_plain_jit_reuses_compilation_for_fresh_measures():
    pop = normal_x(1.0)
    traces = []

    @jax.jit
    def mean(mu):
        traces.append(1)
        return mu.integrate(lambda p: p.x)

    for k in range(3):
        mean(ai.discretize(pop, rule=ai.MonteCarlo(100), key=k))
    assert len(traces) == 1


# ============================================================
# 3. Automatic stratification
# ============================================================

MIX = ai.mixture([normal_x(-1.0), normal_x(2.0)], weights=jnp.array([0.3, 0.7]))


@pytest.mark.parametrize("rule", [ai.MonteCarlo(4000), ai.Sobol(1024),
                                  ai.Stratified(ai.Quadrature(32, family="matched"))])
def test_rules_stratify_mixtures(rule):
    mu = ai.discretize(MIX, rule=rule, key=0)
    assert mu.integration_axes == ("component", "node")
    mass = jnp.exp(mu.log_weights.values).sum(axis=1)
    np.testing.assert_allclose(mass, [0.3, 0.7], rtol=1e-10)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 1.1, atol=0.03)


def test_monte_carlo_stratification_is_smooth_in_the_weights():
    def mean(w):
        mix = ai.mixture([normal_x(-1.0), normal_x(2.0)], weights=jnp.stack([w, 1 - w]))
        return ai.integrate(lambda p: p.x, over=mix, rule=ai.MonteCarlo(1000), key=0)

    np.testing.assert_allclose(jax.grad(mean)(0.3), -3.0, atol=0.1)


def test_nested_and_conditional_mixtures():
    inner = ai.mixture([normal_x(5.0), normal_x(7.0)], weights=jnp.array([0.5, 0.5]))
    nested = ai.mixture([MIX, inner], weights=jnp.array([0.4, 0.6]))
    mu = ai.discretize(nested, rule=ai.MonteCarlo(2000), key=0)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 0.4 * 1.1 + 0.6 * 6.0, atol=0.05)
    cond = ai.mixture([normal_x(-1.0), normal_x(2.0)], weights=lambda h: jnp.stack([h.f, 1 - h.f]),
                      input_type=Hyper)
    mu = ai.discretize(cond.condition(Hyper(f=0.25)), rule=ai.Sobol(256), key=0)
    np.testing.assert_allclose(mu.integrate(lambda p: p.x), 1.25, atol=0.01)
    batched = cond.condition(Hyper(f=ai.with_axes(jnp.array([0.1, 0.9]), ("hyper",))))
    assert batched.batch_axes == ("hyper",)


@parameter_dataclass
class Thing:
    m: float
    s: X


def thing_population(h):
    """ONE population of Things for ONE hyperparameter: the field s is a mixture."""
    return Thing.distribution(
        m=dist.Normal(30.0, 5.0),
        s=ai.mixture([normal_x(0.0), normal_x(10.0)], weights=jnp.stack([h.f, 1 - h.f])))


def test_mixture_fields_are_stratified():
    for rule in (ai.Sobol(256), ai.MonteCarlo(2000)):
        mu = ai.discretize(thing_population(Hyper(f=0.2)), rule=rule, key=1)
        assert mu.integration_axes[0] == "component"
        np.testing.assert_allclose(mu.integrate(lambda t: t.s.x), 8.0, atol=0.05)
    hs = Hyper(f=ai.with_axes(jnp.array([0.1, 0.9]), ("hyper",)))
    batched = ai.discretize(ai.map(thing_population, hs), rule=ai.Sobol(256), key=1)
    np.testing.assert_allclose(batched.integrate(lambda t: t.s.x).values, [9.0, 1.0], atol=0.03)
    assert thing_population(Hyper(f=0.2)).sample(key=0, N=5).batch_shape == (5,)


# ============================================================
# 4. Shared randomness
# ============================================================

def spin_mixture(mass, mass_dependent_shapes):
    """ONE spin law for ONE mass: an aligned and an isotropic component whose
    fractions depend on the mass, and optionally whose aligned mean does too."""
    eta = jax.nn.sigmoid((mass.m - 30.0) / 5.0)
    shift = 0.01 * mass.m if mass_dependent_shapes else 0.0
    return ai.mixture([Gauss(mu=0.8 + shift, sigma=jnp.asarray(0.05)),
                       Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.3))],
                      weights=jnp.stack([1 - eta, eta]))


MASSES = ai.discretize(Mass.distribution(m=dist.Uniform(10.0, 50.0)),
                       rule=ai.Sobol(8, axis="mass_node"), key=0)


def product(mass_dependent_shapes, share):
    return ai.product(MASSES, lambda mass: spin_mixture(mass, mass_dependent_shapes),
                      combine=Binary, rule=ai.Sobol(16), key=1,
                      share_over="mass_node" if share else ())


def _spins(nu):
    return nu.points.spin.field("chi").transpose("mass_node", "component", "node").values


def test_shared_randomness_with_mass_dependent_fractions():
    nu = product(False, share=True)
    assert nu.integration_axes == ("mass_node", "component", "node")
    chi = _spins(nu)
    np.testing.assert_allclose(chi[0], chi[5], atol=1e-12)
    w = jnp.exp(nu.log_weights.transpose("mass_node", "component", "node").values).sum(axis=2)
    assert not np.allclose(w[0], w[5])
    unshared = _spins(product(False, share=False))
    assert not np.allclose(unshared[0], unshared[5])


def test_shared_randomness_with_mass_dependent_components():
    def standardized(nu):
        chi = _spins(nu)
        m = nu.points.mass.field("m").values
        return (chi[:, 0] - (0.8 + 0.01 * m[:, None])) / 0.05, chi

    z, chi = standardized(product(True, share=True))
    assert not np.allclose(chi[0, 0], chi[5, 0])
    np.testing.assert_allclose(z[0], z[5], atol=1e-9)
    z_un, _ = standardized(product(True, share=False))
    assert not np.allclose(z_un[0], z_un[5])


# ============================================================
# 5. Named and unnamed inputs
# ============================================================

def test_named_and_unnamed_inputs():
    named = X(x=jnp.arange(3.0), batch_axes=("event",))
    # A plain array is shared by every call of ai.map.
    out = ai.map(lambda a, b: a.x + b.sum(), named, jnp.ones(3))
    assert out.axes == ("event",)
    np.testing.assert_allclose(out.values, jnp.arange(3.0) + 3.0)
    # Unnamed batches align from the right, as in NumPy.
    assert normal_x(0.0).logpdf(X(x=jnp.ones((2, 3)))).shape == (2, 3)
    # Mixing a named batch with an unnamed one in one object is ambiguous.
    with pytest.raises(ai.AxisError, match="ambiguous"):
        Binary(mass=Mass(m=jnp.ones(3), batch_axes=("event",)), spin=Spin(chi=jnp.ones(3)))


# ============================================================
# 6. Displays
# ============================================================

def test_discrete_measure_display():
    mu = ai.discretize(MIX, rule=ai.Sobol(8), key=0)
    assert r"\delta" in mu.describe().equation
    html = mu._repr_html_()
    assert "integrated" in html and "component" in html


# ============================================================
# A hierarchical population inference
# ============================================================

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
    """ONE spin law for ONE mass: aligned below the transition mass m_t,
    isotropic above it."""
    eta = jax.nn.sigmoid((mass.m - L.m_t) / 3.0)
    return ai.mixture([Gauss(mu=jnp.asarray(0.7), sigma=jnp.asarray(0.05)),
                       Gauss(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.3))],
                      weights=jnp.stack([1 - eta, eta]))


def event_log_evidence(data, L):
    """log Z_e(L) for every event: a Sobol conditional product with fixed keys."""
    masses = ai.discretize(mass_population(L), rule=ai.Sobol(64, axis="mass_node"), key=0)
    # 128 spin points per component: an event in the tail of the isotropic
    # component needs them (with 8 its evidence is off by 0.85).
    nu = ai.product(masses, lambda mass: spin_given_mass(mass, L), combine=Binary,
                    rule=ai.Sobol(256), key=1, share_over="mass_node")
    return ai.map(lambda d: nu.log_integrate(lambda b: Detector().logpdf_single(d, b)), data)


def simulate(L, n):
    masses = mass_population(L).sample(key=0, N=n)
    keys = ai.with_axes(jax.random.split(jax.random.key(1), n), ("draw",))
    spins = ai.map(lambda m, k: spin_given_mass(m, L).sample_single(key=k), masses, keys)
    return Detector().sample(Binary(mass=masses, spin=spins), key=2)


def test_hierarchical_inference_with_mixtures_products_and_shared_randomness():
    truth = PopHyper(mu_m=30.0, m_t=32.0)
    data = simulate(truth, 60)
    log_z = event_log_evidence(data, truth)
    assert log_z.axes == ("draw",) and log_z.shape == (60,)
    big = jax.random.normal(jax.random.key(9), (200_000,)) * 6.0 + 30.0
    eta = jax.nn.sigmoid((big - 32.0) / 3.0)
    aligned = jax.random.uniform(jax.random.key(10), (200_000,)) > eta
    chi = jnp.where(aligned, 0.7 + 0.05 * jax.random.normal(jax.random.key(11), (200_000,)),
                    0.3 * jax.random.normal(jax.random.key(12), (200_000,)))
    for e in range(3):
        d = data.isel(draw=e)
        ref = jax.scipy.special.logsumexp(
            norm.logpdf(d.mass.m, big, 2.0) + norm.logpdf(d.spin.chi, chi, 0.1)) - np.log(200_000)
        np.testing.assert_allclose(log_z.values[e], ref, atol=0.05)

    def model(data):
        L = ai.sample("Lambda", PopHyper.distribution(mu_m=dist.Uniform(20.0, 40.0),
                                                      m_t=dist.Uniform(20.0, 45.0)))
        ai.factor("events", event_log_evidence(data, L).sum())

    post = ai.infer(model, data, seed=0, num_warmup=300, num_samples=400, summary=False)
    L = post.named_theta.Lambda
    mu_m, m_t = np.asarray(L.mu_m).ravel(), np.asarray(L.m_t).ravel()
    assert abs(mu_m.mean() - 30.0) < 3 * mu_m.std() + 0.5
    assert abs(m_t.mean() - 32.0) < 3 * m_t.std() + 1.0
