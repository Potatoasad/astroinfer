"""Phase 5: discrete measures, discretization rules and integration."""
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


@parameter_dataclass
class X:
    x: float


@parameter_dataclass
class Mass:
    m: float


@parameter_dataclass
class Spin:
    chi: float


@parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


@dataclass(eq=False)
class Normal1(ai.Distribution):
    """ONE value from N(mu, sigma^2), with an inverse-CDF transport."""

    mu: jax.Array = None
    sigma: jax.Array = None
    data_type = X
    unit_dim = 1

    def sample_single(self, key):
        return X(x=self.mu + self.sigma * jax.random.normal(key))

    def logpdf_single(self, v):
        return norm.logpdf(v.x, self.mu, self.sigma)

    def from_unit_single(self, u):
        return X(x=self.mu + self.sigma * ndtri(u[0]))


@dataclass(eq=False)
class Uniform01(ai.Distribution):
    data_type = X
    unit_dim = 1

    def sample_single(self, key):
        return X(x=jax.random.uniform(key))

    def logpdf_single(self, v):
        return jnp.where((v.x > 0) & (v.x < 1), 0.0, -jnp.inf)

    def from_unit_single(self, u):
        return X(x=u[0])


class NoTransport(ai.Distribution):
    data_type = X

    def sample_single(self, key):
        return X(x=jax.random.normal(key))

    def logpdf_single(self, v):
        return norm.logpdf(v.x)


def normal(mu=0.0, sigma=1.0):
    return Normal1(mu=jnp.asarray(mu), sigma=jnp.asarray(sigma))


# ============================================================
# DiscreteMeasure
# ============================================================

def points(values, axes=("node",)):
    return X(x=jnp.asarray(values), batch_axes=axes)


def test_construction_and_layouts():
    pts = X(x=jnp.arange(12.0).reshape(3, 4), batch_axes=("event", "node"))
    mu = ai.DiscreteMeasure(pts, jnp.log(jnp.full(4, 0.25)), ("node",))
    assert mu.points.batch_axes == ("event", "node")
    assert mu.batch_axes == ("event",)
    assert mu.integration_axes == ("node",)
    assert mu.n_points == 4
    np.testing.assert_allclose(mu.log_mass.values, 0.0, atol=1e-6)
    # Integration axes first in the points are moved after the batch axes.
    swapped = X(x=jnp.arange(12.0).reshape(4, 3), batch_axes=("node", "event"))
    mu2 = ai.DiscreteMeasure(swapped, jnp.zeros(4), ("node",))
    assert mu2.points.batch_axes == ("event", "node")
    with pytest.raises(ai.AxisError, match="lack the integration axes"):
        ai.DiscreteMeasure(pts, jnp.zeros(4), ("draw",))


def test_from_samples_weights_and_multiple_axes():
    pts = X(x=jnp.ones((2, 5, 3)), batch_axes=("event", "a", "b"))
    mu = ai.DiscreteMeasure.from_samples(pts, integration_axes=("a", "b"))
    np.testing.assert_allclose(mu.log_weights.values, -np.log(15.0))
    assert mu.normalized and mu.batch_sizes == {"event": 2}
    np.testing.assert_allclose(mu.integrate(lambda p: p.x).values, [1.0, 1.0], rtol=1e-6)


def test_reductions_keep_external_axes():
    pts = X(x=jnp.arange(6.0).reshape(2, 3), batch_axes=("event", "node"))
    lw = ai.NamedArray(jnp.log(jnp.array([0.2, 0.3, 0.5])), ("node",))
    mu = ai.DiscreteMeasure(pts, lw, ("node",))
    hyper = ai.NamedArray(jnp.array([1.0, 2.0]), ("hyper",))
    out = mu.integrate(values=ai.map(lambda p, h: h * p.x, mu.points, hyper))
    assert out.axes == ("event", "hyper")
    ref = np.array([[0.2 * 0 + 0.3 * 1 + 0.5 * 2], [0.2 * 3 + 0.3 * 4 + 0.5 * 5]]) * np.array([[1.0, 2.0]])
    np.testing.assert_allclose(out.values, ref, rtol=1e-6)
    lz = mu.log_integrate(lambda p: p.x)
    ref = np.log(np.exp(np.arange(6.0).reshape(2, 3)) @ np.array([0.2, 0.3, 0.5]))
    np.testing.assert_allclose(lz.values, ref, rtol=1e-6)


def test_unnormalized_measures_and_normalize():
    mu = ai.DiscreteMeasure(points([0.0, 1.0, 2.0]), jnp.log(jnp.array([1.0, 2.0, 5.0])), ("node",))
    assert not mu.normalized
    np.testing.assert_allclose(mu.log_mass.values, np.log(8.0), rtol=1e-6)
    n = mu.normalize()
    assert n.normalized
    np.testing.assert_allclose(n.log_mass.values, 0.0, atol=1e-6)
    np.testing.assert_allclose(n.integrate(lambda p: p.x).values, (2 + 10) / 8, rtol=1e-6)
    zero = ai.DiscreteMeasure(points([0.0, 1.0]), jnp.full(2, -jnp.inf), ("node",))
    with pytest.raises(ValueError, match="total mass is zero"):
        zero.normalize()
    bad = jax.jit(lambda m: m.normalize().log_weights.values)(zero)
    assert np.all(np.isnan(bad))
    assert "Normalized" in n.history


def test_reweight_is_pure_and_adds_axes():
    mu = ai.DiscreteMeasure.from_samples(points([0.0, 1.0, 2.0, 3.0]), ("node",))
    h = ai.NamedArray(jnp.array([0.0, 1.0]), ("hyper",))
    r = mu.reweight(log_values=ai.map(lambda p, a: a * p.x, mu.points, h))
    assert r.batch_axes == ("hyper",)
    np.testing.assert_allclose(r.log_mass.values, [0.0, np.log(np.mean(np.exp([0, 1, 2, 3.0])))], rtol=1e-6)
    np.testing.assert_allclose(mu.log_mass.values, 0.0, atol=1e-6)  # unchanged
    f = mu.reweight(lambda p: -p.x)
    np.testing.assert_allclose(f.log_weights.values, -np.log(4) - np.arange(4.0), rtol=1e-6)
    with pytest.raises(TypeError, match="exactly one"):
        mu.reweight()


def test_safe_zero_weight_masking():
    lw = jnp.log(jnp.array([0.5, 0.5, 0.0]))
    mu = ai.DiscreteMeasure(points([1.0, 2.0, 3.0]), lw, ("node",))
    vals = ai.NamedArray(jnp.array([1.0, 3.0, jnp.nan]), ("node",))
    np.testing.assert_allclose(mu.integrate(values=vals).values, 2.0)
    g = ai.NamedArray(jnp.array([0.0, 0.0, jnp.inf]), ("node",))
    np.testing.assert_allclose(mu.log_integrate(log_values=g).values, 0.0, atol=1e-6)
    # A zero weight stays zero after reweighting by NaN.
    r = mu.reweight(log_values=ai.NamedArray(jnp.array([0.0, 0.0, jnp.nan]), ("node",)))
    assert r.log_weights.values[2] == -jnp.inf
    # Gradients through masked entries are finite.
    grad = jax.grad(lambda v: mu.integrate(values=ai.NamedArray(v, ("node",))).values)(
        jnp.array([1.0, 3.0, jnp.nan])
    )
    np.testing.assert_allclose(grad, [0.5, 0.5, 0.0])
    # A nonfinite value at a positive weight is not hidden.
    vals = ai.NamedArray(jnp.array([jnp.nan, 3.0, 0.0]), ("node",))
    assert np.isnan(mu.integrate(values=vals).values)
    # All-zero weights: integral 0, log integral -inf.
    zero = ai.DiscreteMeasure(points([1.0, 2.0]), jnp.full(2, -jnp.inf), ("node",))
    assert zero.integrate(lambda p: p.x).values == 0.0
    assert zero.log_integrate(lambda p: p.x).values == -jnp.inf


def test_extreme_log_weights():
    mu = ai.DiscreteMeasure(points([1.0, 2.0]), jnp.array([1000.0, 1000.0 + np.log(3.0)]), ("node",))
    np.testing.assert_allclose(mu.log_mass.values, 1000.0 + np.log(4.0), rtol=1e-6)
    np.testing.assert_allclose(mu.normalize().integrate(lambda p: p.x).values, 1.75, rtol=1e-4)


def test_resampling_and_diagnostics():
    mu = ai.DiscreteMeasure(points([0.0, 1.0, 2.0]), jnp.log(jnp.array([0.1, 0.1, 0.8])), ("node",))
    s = mu.sample(key=0, N=20000, axis="draw")
    assert s.batch_axes == ("draw",)
    np.testing.assert_allclose(jnp.mean(s.x == 2.0), 0.8, atol=0.02)
    d = mu.diagnostics()
    np.testing.assert_allclose(d["ess"].values, 1 / (0.01 + 0.01 + 0.64), rtol=1e-5)
    np.testing.assert_allclose(d["max_weight"].values, 0.8, rtol=1e-6)
    assert int(d["n_nonzero"].values) == 3 and int(d["n_invalid"].values) == 0
    assert mu.capabilities == {"sample"}


def test_measure_is_a_pytree_and_stacks():
    a = ai.DiscreteMeasure.from_samples(points([0.0, 1.0]), ("node",))
    b = ai.DiscreteMeasure.from_samples(points([2.0, 4.0]), ("node",))
    s = ai.stack([a, b], axis="event")
    assert s.batch_sizes == {"event": 2}
    np.testing.assert_allclose(s.integrate(lambda p: p.x).values, [0.5, 3.0])
    out = jax.jit(lambda m: m.integrate(lambda p: p.x).values)(s)
    np.testing.assert_allclose(out, [0.5, 3.0])


# ============================================================
# Rules
# ============================================================

def test_monte_carlo_matches_moments_and_converges():
    p = normal(1.0, 2.0)
    errs = []
    for n in (100, 10_000):
        mu = ai.discretize(p, rule=ai.MonteCarlo(N=n), key=0)
        errs.append(abs(float(mu.integrate(lambda v: v.x ** 2).values) - 5.0))
    assert errs[1] < 0.15 and errs[1] < errs[0]
    with pytest.raises(TypeError, match="key"):
        ai.discretize(p, rule=ai.MonteCarlo(N=10))


def test_quadrature_weights_are_exact_for_polynomials():
    mu = ai.discretize(Uniform01(), rule=ai.Quadrature(nodes=5))
    np.testing.assert_allclose(jnp.exp(mu.log_weights.values).sum(), 1.0, rtol=1e-6)
    for k in range(10):  # 5 Gauss-Legendre nodes integrate degree <= 9 exactly
        np.testing.assert_allclose(mu.integrate(lambda v: v.x ** k).values, 1 / (k + 1), rtol=1e-5)
    two = ai.discretize(
        ai.product(Uniform01(), Uniform01(), combine=lambda a, b: X(x=a.x * b.x)),
        rule=ai.Quadrature(nodes=4, axis=("qa", "qb")),
    )
    assert two.integration_axes == ("qa", "qb")
    np.testing.assert_allclose(two.integrate(lambda v: v.x).values, 0.25, rtol=1e-5)


def test_quadrature_and_sobol_convergence():
    p = normal(0.0, 1.0)
    exact = float(jnp.exp(0.5))  # E[exp(x)]
    err_q = [abs(float(ai.discretize(p, rule=ai.Quadrature(nodes=n, family="midpoint"))
                       .integrate(lambda v: jnp.exp(v.x)).values) - exact) for n in (16, 256)]
    assert err_q[1] < err_q[0]
    sob = ai.discretize(p, rule=ai.Sobol(N=4096), key=0).integrate(lambda v: jnp.exp(v.x))
    np.testing.assert_allclose(sob.values, exact, rtol=5e-3)


def test_sobol_needs_transport_and_power_of_two():
    with pytest.raises(ValueError, match="power of two"):
        ai.Sobol(N=1000)
    mix = ai.mixture([normal(0.0), NoTransport()], weights=jnp.array([0.5, 0.5]))
    with pytest.raises(ai.CapabilityError) as info:
        ai.discretize(mix, rule=ai.Sobol(N=8), key=0)
    msg = str(info.value)
    # Sobol stratifies the mixture, so the component without a transport is named.
    assert "Sobol discretization requires a unit-cube transport" in msg and "NoTransport" in msg


def test_independent_randomness_across_batch_elements():
    same = ai.map(lambda m: normal(m), ai.NamedArray(jnp.zeros(3), ("event",)))
    mu = ai.discretize(same, rule=ai.MonteCarlo(N=4), key=0)
    x = mu.points.x
    assert not np.allclose(x[0], x[1]) and not np.allclose(x[1], x[2])


def test_shared_randomness_through_a_seed_bank():
    bank = ai.Sobol(N=64, axis="node").base_points(dimension=1, key=0)
    widths = ai.NamedArray(jnp.array([1.0, 2.0, 3.0]), ("hyper",))
    ps = ai.map(lambda s: normal(0.0, s), widths)
    theta = ps.from_unit(bank)
    assert theta.batch_sizes == {"hyper": 3, "node": 64}
    # Common random numbers: the same base point scales with the width.
    np.testing.assert_allclose(theta.x[1], 2 * theta.x[0], rtol=1e-5)
    np.testing.assert_allclose(theta.x[2], 3 * theta.x[0], rtol=1e-5)


def test_importance_estimators():
    target = normal(1.0, 0.5)
    q = normal(0.0, 2.0)
    mu = ai.discretize(target, rule=ai.Importance(proposal=q, rule=ai.MonteCarlo(N=40000)), key=1)
    assert not mu.normalized and mu.integration_layout.labels == ("node",)
    np.testing.assert_allclose(mu.log_mass.values, 0.0, atol=0.03)
    np.testing.assert_allclose(mu.normalize().integrate(lambda v: v.x).values, 1.0, atol=0.02)


def test_event_specific_proposals_map_with_the_rule():
    targets = ai.map(lambda m: normal(m, 0.5), ai.NamedArray(jnp.array([0.0, 3.0]), ("event",)))
    proposals = ai.map(lambda m: normal(m, 1.0), ai.NamedArray(jnp.array([0.0, 3.0]), ("event",)))
    mu = ai.discretize(targets, rule=ai.Importance(proposal=proposals, rule=ai.MonteCarlo(N=20000)), key=2)
    assert mu.batch_sizes == {"event": 2}
    np.testing.assert_allclose(mu.normalize().integrate(lambda v: v.x).values, [0.0, 3.0], atol=0.03)


def test_stratified_mixture():
    comps = ai.map(lambda m: normal(m, 0.3), ai.NamedArray(jnp.array([-1.0, 0.0, 2.0]), ("component",)))
    mix = ai.mixture(comps, weights=jnp.array([0.2, 0.3, 0.5]))
    mu = ai.discretize(mix, rule=ai.Stratified(rule=ai.Sobol(N=256)), key=0)
    assert mu.integration_layout.labels == ("component", "node")
    np.testing.assert_allclose(mu.integrate(lambda v: v.x).values, 0.8, atol=1e-2)
    np.testing.assert_allclose(mu.log_mass.values, 0.0, atol=1e-6)

    hetero = ai.mixture([normal(-1.0, 0.3), normal(2.0, 0.3)], weights=jnp.array([0.4, 0.6]))
    mu2 = ai.discretize(hetero, rule=ai.Stratified(rule=ai.Sobol(N=128)), key=0)
    np.testing.assert_allclose(mu2.integrate(lambda v: v.x).values, 0.8, atol=1e-2)


def test_stratified_estimate_is_smooth_in_the_weights():
    comps = ai.map(lambda m: normal(m, 0.3), ai.NamedArray(jnp.array([-1.0, 2.0]), ("component",)))

    def mean(w):
        mix = ai.mixture(comps, weights=jnp.stack([w, 1 - w]))
        return ai.integrate(lambda v: v.x, over=mix, rule=ai.Stratified(rule=ai.Sobol(N=64)), key=0).values

    np.testing.assert_allclose(jax.grad(mean)(0.3), -3.0, rtol=1e-2)


def test_numerical_product_nested_axes():
    @dataclass(eq=False)
    class MassPop(ai.Distribution):
        data_type = Mass
        unit_dim = 1

        def sample_single(self, key):
            return Mass(m=jax.random.uniform(key, minval=5.0, maxval=50.0))

        def logpdf_single(self, x):
            return jnp.zeros(())

        def from_unit_single(self, u):
            return Mass(m=5 + 45 * u[0])

    class SpinGivenMass(ai.ConditionalDistribution):
        parameter_type = Mass
        data_type = Spin
        unit_dim = 1

        def sample_single(self, mass, key):
            return Spin(chi=mass.m / 50 + 0.1 * jax.random.normal(key))

        def logpdf_single(self, s, mass):
            return norm.logpdf(s.chi, mass.m / 50, 0.1)

        def from_unit_single(self, u, mass):
            return Spin(chi=mass.m / 50 + 0.1 * ndtri(u[0]))

    outer = ai.discretize(MassPop(), rule=ai.Sobol(N=64, axis="mass_node"), key=0)
    nu = ai.product(outer, SpinGivenMass(), combine=Binary,
                    rule=ai.Sobol(N=32, axis="spin_node"), key=1)
    assert nu.integration_axes == ("mass_node", "spin_node")
    assert nu.points.batch_sizes == {"mass_node": 64, "spin_node": 32}
    np.testing.assert_allclose(nu.integrate(lambda b: b.spin.chi - b.mass.m / 50).values, 0.0, atol=5e-3)
    np.testing.assert_allclose(nu.log_mass.values, 0.0, atol=1e-5)
    lazy = ai.product(outer, SpinGivenMass(), combine=Binary)
    assert lazy.capabilities == frozenset()
    again = ai.integrate(lambda b: b.mass.m, over=lazy, rule=ai.Sobol(N=32, axis="spin_node"), key=1)
    np.testing.assert_allclose(again.values, outer.integrate(lambda m: m.m).values, rtol=1e-4)
    with pytest.raises(TypeError, match="discrete outer measure"):
        ai.product(MassPop(), SpinGivenMass(), combine=Binary, rule=ai.Sobol(N=8), key=0)


def test_integrate_needs_an_explicit_rule_for_continuous_measures():
    with pytest.raises(TypeError, match="needs rule="):
        ai.integrate(lambda v: v.x, over=normal())
    mu = ai.discretize(normal(), rule=ai.MonteCarlo(N=8), key=0)
    with pytest.raises(TypeError, match="already discrete"):
        ai.integrate(lambda v: v.x, over=mu, rule=ai.MonteCarlo(N=8), key=0)


def test_fixed_base_differentiable_inference():
    """A Sobol estimate with a fixed key is a deterministic, differentiable
    function of the hyperparameters, and jit compiles it once."""
    data = jnp.array([0.3, -0.2, 0.8])
    traces = []

    @jax.jit
    def log_evidence(mu):
        traces.append(1)
        p = normal(mu, 1.0)
        lz = ai.log_integrate(lambda v: jnp.sum(norm.logpdf(data, v.x, 0.5)),
                              over=p, rule=ai.Sobol(N=1024), key=0)
        return lz.values

    a, b = log_evidence(0.1), log_evidence(0.1)
    assert a == b
    g = jax.grad(log_evidence)(0.1)
    eps = 1e-3
    fd = (log_evidence(0.1 + eps) - log_evidence(0.1 - eps)) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-2)
    log_evidence(0.7)
    assert len(traces) == 1


def test_rule_descriptions():
    r = ai.MonteCarlo(N=16)
    desc = r.describe()
    assert desc.category == "Discretization rule"
    assert desc.configuration == {"N": "16", "axis": "node (named automatically)"}
    assert desc.implementation[0].name == "discretize_single"
    mu = ai.discretize(normal(), rule=ai.Sobol(N=16), key=0)
    d = mu.describe()
    assert d.category == "Discrete measure"
    assert r"\sum_{i} w_{i}" in d.math
    assert "reduced" in d.model_html and "node" in d.model_html
    assert d.construction[0].startswith("Sobol: 16 points")


def test_user_rule_midpoint():
    @dataclass(eq=False)
    class Midpoint(ai.DiscretizationRule):
        """Midpoint rule on the unit interval."""

        N: int = 8
        axis: str = "quadrature"
        requires = ("transport",)
        stochastic = False

        def discretize_single(self, p, key):
            """Given ONE distribution with a 1-D transport, return ONE midpoint measure."""
            u = (jnp.arange(self.N) + 0.5) / self.N
            pts = p.from_unit(ai.NamedArray(u[:, None], axes=(self.axis,)))
            return ai.DiscreteMeasure.from_samples(pts, integration_axes=(self.axis,))

    mu = ai.discretize(Uniform01(), rule=Midpoint(N=10))
    np.testing.assert_allclose(mu.integrate(lambda v: v.x).values, 0.5, rtol=1e-6)
    assert "Midpoint rule on the unit interval" in Midpoint()._repr_html_()
