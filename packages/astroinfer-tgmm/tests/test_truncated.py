"""TruncatedGaussian and its closed-form overlap, checked against dense quadrature."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astroinfer import (
    DiscreteMeasure,
    MixtureOverlap,
    NamedArray,
    log_contract,
    log_density,
    log_integrate,
    log_overlap,
    marginalize,
    mixture,
    parameter_dataclass,
)
from scipy.stats import truncnorm

from astroinfer_tgmm import TruncatedGaussian, TruncatedGaussianOverlap, truncated_gaussian_product

jax.config.update("jax_enable_x64", True)

RULE = TruncatedGaussianOverlap()
MIXED = MixtureOverlap(RULE)


def tg(mean, scale, lower, upper):
    return TruncatedGaussian(jnp.atleast_1d(jnp.asarray(mean, float)), jnp.atleast_1d(jnp.asarray(scale, float)),
                             jnp.atleast_1d(jnp.asarray(lower, float)), jnp.atleast_1d(jnp.asarray(upper, float)))


def scipy_logpdf(x, mean, scale, lower, upper):
    """Independent reference: sum of scipy truncnorm log densities, x (..., d)."""
    mean, scale, lower, upper = (np.broadcast_to(np.asarray(v, float), np.shape(x)[-1:])
                                 for v in (mean, scale, lower, upper))
    a, b = (lower - mean) / scale, (upper - mean) / scale
    return truncnorm.logpdf(x, a, b, loc=mean, scale=scale).sum(-1)


def legendre_grid(lo, hi, n=160):
    """Tensor Gauss-Legendre nodes (N, d) and weights (N,) on the box [lo, hi]."""
    t, w = np.polynomial.legendre.leggauss(n)
    axes, weights = [], []
    for a, b in zip(lo, hi):
        axes.append(0.5 * (b - a) * t + 0.5 * (b + a))
        weights.append(0.5 * (b - a) * w)
    pts = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], -1)
    wts = np.prod(np.stack([g.ravel() for g in np.meshgrid(*weights, indexing="ij")]), 0)
    return pts, wts


def dense_log_overlap(log_p, log_q, lo, hi, n=160):
    pts, wts = legendre_grid(lo, hi, n)
    from scipy.special import logsumexp

    return logsumexp(np.log(wts) + log_p(pts) + log_q(pts))


# ============================================================
# The law
# ============================================================

def test_logpdf_matches_scipy_and_is_minus_inf_outside():
    p = tg([0.3, -1.0], [0.5, 2.0], [0.0, -np.inf], [1.0, 0.5])
    x = jnp.array([[0.2, -3.0], [0.9, 0.4]])
    got = p.logpdf(NamedArray(x, ("point",)))
    np.testing.assert_allclose(np.asarray(got.values),
                               scipy_logpdf(np.asarray(x), [0.3, -1.0], [0.5, 2.0], [0.0, -np.inf], [1.0, 0.5]),
                               rtol=1e-12)
    assert float(p.logpdf(jnp.array([1.2, 0.0]))) == -np.inf


def test_normalizer_far_in_the_tail_is_finite():
    p = tg(0.0, 1.0, 40.0, 41.0)
    exact = truncnorm.logpdf(40.5, 40.0, 41.0) - (-0.5 * 40.5**2 - 0.5 * np.log(2 * np.pi))
    np.testing.assert_allclose(float(p.log_normalizer()), -exact, rtol=1e-10)


def test_samples_stay_in_box_and_follow_the_cdf():
    p = tg(0.4, 0.3, 0.0, 1.0)
    x = np.asarray(p.sample(key=0, N=100_000).values)[:, 0]
    assert x.min() >= 0.0 and x.max() <= 1.0
    a, b = (0.0 - 0.4) / 0.3, (1.0 - 0.4) / 0.3
    for v in (0.2, 0.5, 0.8):
        np.testing.assert_allclose(np.mean(x <= v), truncnorm.cdf(v, a, b, loc=0.4, scale=0.3), atol=5e-3)
    tail = tg(0.0, 1.0, 9.0, 12.0)
    y = np.asarray(tail.sample(key=1, N=2000).values)
    assert np.all(np.isfinite(y)) and y.min() >= 9.0 and y.max() <= 12.0


def test_transport_is_increasing_and_continuous_at_the_tail_switch():
    u = jnp.linspace(0.01, 0.99, 7)
    for m in (-1e-9, 1e-9):
        p = tg(m, 1.0, 0.0, 2.0)
        x = np.array([float(p.from_unit_single(jnp.array([v]))[0]) for v in u])
        assert np.all(np.diff(x) > 0)
    lo = np.array([float(tg(-1e-9, 1.0, 0.0, 2.0).from_unit_single(jnp.array([v]))[0]) for v in u])
    hi = np.array([float(tg(1e-9, 1.0, 0.0, 2.0).from_unit_single(jnp.array([v]))[0]) for v in u])
    np.testing.assert_allclose(lo, hi, atol=1e-7)


def test_typed_value():
    @parameter_dataclass
    class Spin:
        chi_eff: float
        chi_p: float

    p = TruncatedGaussian(Spin(0.1, 0.4), jnp.array([0.2, 0.3]), Spin(-1.0, 0.0), Spin(1.0, 1.0))
    q = TruncatedGaussian(Spin(0.0, 0.2), 0.5, Spin(-1.0, 0.0), Spin(1.0, 1.0))
    s = p.sample(key=0)
    assert isinstance(s, Spin)
    np.testing.assert_allclose(float(p.logpdf(s)),
                               scipy_logpdf(np.array([float(s.chi_eff), float(s.chi_p)]),
                                            [0.1, 0.4], [0.2, 0.3], [-1, 0], [1, 1]))
    flat = log_overlap(tg([0.1, 0.4], [0.2, 0.3], [-1, 0], [1, 1]), tg([0.0, 0.2], 0.5, [-1, 0], [1, 1]),
                       rule=RULE)
    np.testing.assert_allclose(float(log_overlap(p, q, rule=RULE)), float(flat), rtol=1e-12)
    post = marginalize(log_density(p), over=q, rule=RULE).posterior
    assert post.output_type is Spin


def test_shape_validation():
    with pytest.raises(ValueError, match="broadcast"):
        TruncatedGaussian(jnp.zeros(2), jnp.ones(3))


# ============================================================
# One pair
# ============================================================

PAIRS = [
    # (p params, q params), each (mean, scale, lower, upper), 1-D
    ((0.0, 1.0, -1.0, 2.0), (0.5, 0.5, 0.0, 3.0)),
    ((0.0, 1.0, -np.inf, np.inf), (2.0, 0.7, -np.inf, 1.5)),
    ((5.0, 1.0, 0.0, 1.0), (-4.0, 0.5, 0.2, 2.0)),        # both modes outside the shared box
    ((0.1, 0.01, 0.0, 1.0), (0.9, 0.02, 0.0, 1.0)),       # narrow, far apart
]


@pytest.mark.parametrize("pp, qq", PAIRS)
def test_pair_overlap_matches_dense_quadrature(pp, qq):
    p, q = tg(*pp), tg(*qq)
    v1, v2 = pp[1] ** 2, qq[1] ** 2
    mu, s = (pp[0] * v2 + qq[0] * v1) / (v1 + v2), np.sqrt(v1 * v2 / (v1 + v2))
    lo = max(pp[2], qq[2], mu - 20 * s)
    hi = min(pp[3], qq[3], mu + 20 * s)
    dense = dense_log_overlap(lambda x: scipy_logpdf(x, *pp), lambda x: scipy_logpdf(x, *qq),
                              [lo], [hi], n=2000)
    np.testing.assert_allclose(float(log_overlap(p, q, rule=RULE)), dense, rtol=1e-8, atol=1e-8)


def test_documented_values():
    p, q = tg(0.0, 1.0, -1.0, 2.0), tg(0.5, 0.5, 0.0, 3.0)
    m = marginalize(log_density(p), over=q, rule=RULE)
    np.testing.assert_allclose(float(m.log_value), -0.963, atol=5e-4)
    assert bool(m.valid)


def test_two_dimensional_pair_and_posterior():
    pp = ([0.2, 0.5], [0.3, 0.2], [-1.0, 0.0], [1.0, 1.0])
    qq = ([-0.1, 0.3], [0.5, 0.4], [-0.5, -np.inf], [np.inf, 0.8])
    p, q = tg(*pp), tg(*qq)
    lo, hi = [-0.5, 0.0], [1.0, 0.8]
    dense = dense_log_overlap(lambda x: scipy_logpdf(x, *pp), lambda x: scipy_logpdf(x, *qq), lo, hi)
    log_z, post = truncated_gaussian_product(p, q)
    np.testing.assert_allclose(float(log_z), dense, rtol=1e-9)
    # the conditional law is p q / Z, normalized on the intersection
    x = jnp.array([[0.1, 0.4], [-0.3, 0.75], [0.9, 0.05]])
    np.testing.assert_allclose(np.asarray(post.logpdf(NamedArray(x, ("point",))).values),
                               scipy_logpdf(np.asarray(x), *pp) + scipy_logpdf(np.asarray(x), *qq) - dense,
                               rtol=1e-9)
    pts, wts = legendre_grid(lo, hi)
    np.testing.assert_allclose(np.sum(wts * np.exp(np.asarray(post.logpdf(NamedArray(jnp.asarray(pts), ("p",))).values))),
                               1.0, rtol=1e-9)


def test_disjoint_boxes_are_zero_and_invalid():
    m = marginalize(log_density(tg(0.0, 1.0, 0.0, 1.0)), over=tg(0.0, 1.0, 2.0, 3.0), rule=RULE)
    assert float(m.log_value) == -np.inf and not bool(m.valid)
    assert np.all(np.isnan(np.asarray(m.posterior.mean)))


def test_gradients_match_finite_differences():
    def f(theta):
        m1, s1, m2 = theta
        return log_overlap(tg(m1, s1, -1.0, 2.0), tg(m2, 0.5, 0.0, 3.0), rule=RULE)

    theta = jnp.array([0.2, 0.8, 0.6])
    g = jax.grad(f)(theta)
    h = 1e-6
    fd = [(f(theta.at[i].add(h)) - f(theta.at[i].add(-h))) / (2 * h) for i in range(3)]
    np.testing.assert_allclose(np.asarray(g), np.asarray(fd), rtol=1e-6)


def test_wrong_operands_raise():
    with pytest.raises(TypeError, match="log_density"):
        RULE.log_integral_single(lambda x: 0.0, tg(0.0, 1.0, 0.0, 1.0))
    import numpyro.distributions as dist

    with pytest.raises(TypeError, match="not a TruncatedGaussian"):
        log_overlap(dist.Normal(0.0, 1.0), tg(0.0, 1.0, 0.0, 1.0), rule=RULE)
    with pytest.raises(ValueError, match="different coordinates"):
        log_overlap(tg([0.0, 0.0], 1.0, 0.0, 1.0), tg(0.0, 1.0, 0.0, 1.0), rule=RULE)


# ============================================================
# Mixtures
# ============================================================

def components(means, scale, lower, upper, axis="component"):
    return TruncatedGaussian(NamedArray(jnp.asarray(means, float), (axis,)), scale, lower, upper)


def test_mixture_overlap_documented_value_and_dense_quadrature():
    pw, qw = np.array([0.3, 0.7]), np.array([0.2, 0.5, 0.3])
    pm, qm = np.array([[-1.0], [1.0]]), np.array([[0.0], [2.0], [0.5]])
    density = mixture(components(pm, 0.5, -2.0, 3.0), weights=jnp.asarray(pw))
    measure = mixture(components(qm, 0.8, -2.0, 3.0), weights=jnp.asarray(qw))
    m = marginalize(log_density(density), over=measure, rule=MIXED)
    np.testing.assert_allclose(float(m.log_value), -1.461, atol=5e-4)

    def mix(x, w, means, s):
        return np.log(sum(wk * np.exp(scipy_logpdf(x, mk, s, -2.0, 3.0)) for wk, mk in zip(w, means)))

    dense = dense_log_overlap(lambda x: mix(x, pw, pm, 0.5), lambda x: mix(x, qw, qm, 0.8), [-2.0], [3.0], n=2000)
    np.testing.assert_allclose(float(m.log_value), dense, rtol=1e-9)
    # the conditional law is normalized and equal to p q / Z
    x = jnp.linspace(-1.9, 2.9, 7)[:, None]
    np.testing.assert_allclose(np.asarray(m.posterior.logpdf(NamedArray(x, ("point",))).values),
                               mix(np.asarray(x), pw, pm, 0.5) + mix(np.asarray(x), qw, qm, 0.8) - dense,
                               rtol=1e-8)


def test_zero_weight_disjoint_component_does_not_contaminate():
    """A padded component (weight 0) with a box disjoint from the other side
    adds nothing, and the gradient stays finite."""
    def overlap(shift):
        density = mixture(TruncatedGaussian(NamedArray(jnp.array([[0.2], [0.5 + shift]]), ("component",)), 0.3,
                                            NamedArray(jnp.array([[0.0], [5.0]]), ("component",)),
                                            NamedArray(jnp.array([[1.0], [6.0]]), ("component",))),
                          weights=jnp.array([1.0, 0.0]))
        measure = tg(0.4 + shift, 0.5, 0.0, 1.0)
        return log_overlap(density, measure, rule=MIXED)

    alone = log_overlap(tg(0.2, 0.3, 0.0, 1.0), tg(0.4, 0.5, 0.0, 1.0), rule=RULE)
    np.testing.assert_allclose(float(overlap(0.0)), float(alone), rtol=1e-12)
    g = jax.grad(overlap)(0.0)
    assert np.isfinite(float(g))


def test_tgmm_contraction_matches_mixture_overlap_and_dense_quadrature():
    """Spec section 9.1: log L[event, mass] from log_contract of
    event-component weights, pairwise overlaps and mass-dependent population
    weights; checked against MixtureOverlap and dense quadrature."""
    rng = np.random.default_rng(0)
    E, M, K, L = 3, 4, 2, 3
    lo, hi = np.array([-1.0, 0.0]), np.array([1.0, 1.0])
    ev_mean = rng.uniform(-0.5, 0.8, (E, K, 2))
    ev_scale = rng.uniform(0.1, 0.4, (E, K, 2))
    pop_mean = rng.uniform(-0.5, 0.8, (L, 2))
    pop_scale = rng.uniform(0.2, 0.5, (L, 2))
    log_r = rng.normal(size=(E, M, K))            # event weights with amplitude, per mass node
    log_f = jax.nn.log_softmax(jnp.asarray(rng.normal(size=(M, L))), -1)

    events = TruncatedGaussian(NamedArray(jnp.asarray(ev_mean), ("event", "event_component")),
                               NamedArray(jnp.asarray(ev_scale), ("event", "event_component")), lo, hi)
    population = TruncatedGaussian(NamedArray(jnp.asarray(pop_mean), ("population_component",)),
                                   NamedArray(jnp.asarray(pop_scale), ("population_component",)), lo, hi)
    log_O = log_overlap(events, population, rule=RULE)
    assert set(log_O.axes) == {"event", "event_component", "population_component"}
    log_L = log_contract(NamedArray(jnp.asarray(log_r), ("event", "mass", "event_component")), log_O,
                         NamedArray(log_f, ("mass", "population_component")),
                         over=("event_component", "population_component"))
    log_L = log_L.transpose("event", "mass")

    # the same through MixtureOverlap, mapped over event and mass
    ev_mix = mixture(TruncatedGaussian(NamedArray(jnp.asarray(ev_mean), ("event", "component")),
                                       NamedArray(jnp.asarray(ev_scale), ("event", "component")), lo, hi),
                     logits=NamedArray(jnp.asarray(log_r), ("event", "mass", "component")))
    pop_mix = mixture(TruncatedGaussian(NamedArray(jnp.asarray(pop_mean), ("component",)),
                                        NamedArray(jnp.asarray(pop_scale), ("component",)), lo, hi),
                      logits=NamedArray(log_f, ("mass", "component")))
    via_mixture = log_overlap(ev_mix, pop_mix, rule=MIXED).transpose("event", "mass")
    amplitude = jax.scipy.special.logsumexp(jnp.asarray(log_r), -1)
    np.testing.assert_allclose(np.asarray(log_L.values), np.asarray(via_mixture.values + amplitude), rtol=1e-10)

    pts, wts = legendre_grid(lo, hi, 120)
    q = np.stack([np.exp(scipy_logpdf(pts, pop_mean[k], pop_scale[k], lo, hi)) for k in range(L)])
    for e in range(E):
        p = np.stack([np.exp(scipy_logpdf(pts, ev_mean[e, k], ev_scale[e, k], lo, hi)) for k in range(K)])
        for m in range(M):
            dense = np.log(np.sum(wts * (np.exp(log_r[e, m]) @ p) * (np.exp(np.asarray(log_f[m])) @ q)))
            np.testing.assert_allclose(float(log_L.values[e, m]), dense, rtol=1e-9)


def test_hybrid_mass_nodes_with_analytic_spin_overlap():
    """Spec example F with a TGMM: mass nodes carry a discrete measure, the
    spin sector at each node is an analytic mixture overlap."""
    lo, hi = jnp.array([-1.0, 0.0]), jnp.array([1.0, 1.0])
    event_spin = mixture(TruncatedGaussian(NamedArray(jnp.array([[0.1, 0.3], [0.4, 0.6]]), ("component",)),
                                           jnp.array([0.2, 0.25]), lo, hi), weights=jnp.array([0.6, 0.4]))
    masses = NamedArray(jnp.linspace(10.0, 60.0, 16), ("mass_node",))
    mass_measure = DiscreteMeasure.from_samples(masses, ("mass_node",))

    def pop_spin(mass, tilt):
        means = jnp.stack([jnp.array([0.0, 0.2]), jnp.array([tilt * mass / 60.0, 0.5])])
        return mixture(TruncatedGaussian(NamedArray(means, ("component",)), jnp.array([0.3, 0.3]), lo, hi),
                       weights=jnp.array([0.5, 0.5]))

    def log_L(tilt):
        def log_inner(mass):
            log_mass_density = -jnp.log(50.0)
            return log_mass_density + log_overlap(event_spin, pop_spin(mass, tilt), rule=MIXED)

        return log_integrate(log_inner, over=mass_measure)

    pts, wts = legendre_grid(np.array([-1.0, 0.0]), np.array([1.0, 1.0]), 100)

    def dense(tilt):
        e = 0.6 * np.exp(scipy_logpdf(pts, [0.1, 0.3], [0.2, 0.25], [-1, 0], [1, 1])) \
            + 0.4 * np.exp(scipy_logpdf(pts, [0.4, 0.6], [0.2, 0.25], [-1, 0], [1, 1]))
        total = []
        for m in np.linspace(10.0, 60.0, 16):
            p = 0.5 * np.exp(scipy_logpdf(pts, [0.0, 0.2], 0.3, [-1, 0], [1, 1])) \
                + 0.5 * np.exp(scipy_logpdf(pts, [tilt * m / 60.0, 0.5], 0.3, [-1, 0], [1, 1]))
            total.append(np.sum(wts * e * p) / 50.0)
        return np.log(np.mean(total))

    np.testing.assert_allclose(float(log_L(0.8)), dense(0.8), rtol=1e-9)
    g = jax.grad(lambda t: log_L(t))(0.8)
    np.testing.assert_allclose(float(g), (dense(0.8 + 1e-5) - dense(0.8 - 1e-5)) / 2e-5, rtol=1e-5)
