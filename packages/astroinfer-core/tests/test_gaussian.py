import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import ndtri
from jax.scipy.stats import multivariate_normal, norm
from numpyro.distributions import constraints

import astroinfer_core as ac
from astroinfer_core.axes import AxisError
from astroinfer_core.distributions import as_distribution
from astroinfer_core.gaussian import Gaussian, GaussianFactor, GaussianQuadratic
from astroinfer_core.marginalization import LogDensity, log_overlap, marginalize
from astroinfer_core.parameters import parameter


@ac.parameter_dataclass
class Star:
    mass: float
    position: jax.Array = parameter(index=("xyz",))


@ac.parameter_dataclass
class Bounded:
    mass: float = parameter(support=constraints.positive)


def _spd(rng, n):
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _chol(c):
    return jnp.linalg.cholesky(jnp.asarray(c))


def _values(x):
    return x.values if isinstance(x, ac.NamedArray) else x


# ============================================================
# Gaussian
# ============================================================

def test_scalar_gaussian():
    g = Gaussian(1.5, jnp.array([[0.7]]))
    assert g.dimension == g.unit_dim == 1
    assert g.sample(key=0).shape == ()
    np.testing.assert_allclose(g.logpdf(0.3), norm.logpdf(0.3, 1.5, 0.7))
    np.testing.assert_allclose(g.from_unit(jnp.array([0.2])), 1.5 + 0.7 * ndtri(0.2))
    np.testing.assert_allclose(g.covariance, [[0.49]])


def test_vector_gaussian_density_and_transport():
    rng = np.random.default_rng(0)
    m, c = rng.normal(size=3), _spd(rng, 3)
    g = Gaussian(jnp.array(m), _chol(c))
    x = rng.normal(size=3)
    np.testing.assert_allclose(g.logpdf(x), multivariate_normal.logpdf(x, m, c))
    np.testing.assert_allclose(g.covariance, c, rtol=1e-12)
    u = jnp.array([0.1, 0.5, 0.8])
    np.testing.assert_allclose(g.from_unit(u), m + _chol(c) @ ndtri(u))


def test_vector_gaussian_sample_moments():
    rng = np.random.default_rng(1)
    m, c = rng.normal(size=3), _spd(rng, 3)
    g = Gaussian(jnp.array(m), _chol(c))
    M = 100_000
    x = np.asarray(_values(g.sample(key=2, N=M)))
    assert x.shape == (M, 3)
    se_mean = np.sqrt(np.diag(c) / M)
    assert np.max(np.abs(x.mean(0) - m) / se_mean) < 5
    se_cov = np.sqrt((np.outer(np.diag(c), np.diag(c)) + c**2) / M)
    assert np.max(np.abs(np.cov(x.T, bias=True) - c) / se_cov) < 5


def test_matrix_event_is_one_event():
    rng = np.random.default_rng(3)
    m, c = rng.normal(size=(2, 2)), _spd(rng, 4)
    g = Gaussian(jnp.array(m), _chol(c))
    assert g.dimension == 4 and g._event_rank() == 2
    x = rng.normal(size=(2, 2))
    np.testing.assert_allclose(g.logpdf(x), multivariate_normal.logpdf(x.ravel(), m.ravel(), c))
    assert g.sample(key=0).shape == (2, 2)


def test_typed_gaussian_pack_unpack_and_density():
    rng = np.random.default_rng(4)
    c = _spd(rng, 4)
    mean = Star(1.0, jnp.array([0.1, -0.2, 0.3]))
    g = Gaussian(mean, _chol(c))
    assert g.dimension == 4 and g._event_rank() is None
    draw = g.sample(key=0)
    assert isinstance(draw, Star) and draw.position.shape == (3,)
    layout = ac.VectorLayout.from_template(mean)
    vec = layout.pack(draw)
    np.testing.assert_allclose(layout.pack(layout.unpack(vec)), vec)
    np.testing.assert_allclose(g.logpdf(draw),
                               multivariate_normal.logpdf(vec, layout.pack(mean), c))
    u = jnp.array([0.3, 0.6, 0.2, 0.9])
    moved = g.from_unit(u)
    np.testing.assert_allclose(layout.pack(moved), layout.pack(mean) + _chol(c) @ ndtri(u))
    many = g.sample(key=1, N=5)
    assert isinstance(many, Star) and many.batch_shape == (5,)


def test_typed_gaussian_rejects_constrained_support():
    with pytest.raises(ValueError, match="truncated"):
        Gaussian(Bounded(1.0), jnp.eye(1))


def test_shape_failures():
    with pytest.raises(ValueError, match="coordinates"):
        Gaussian(jnp.zeros(3), jnp.eye(2))
    with pytest.raises(AxisError, match="with_axes"):
        Gaussian(jnp.zeros(3), jnp.ones((4, 3, 3)))
    with pytest.raises(TypeError, match="real"):
        Gaussian(jnp.zeros(2) + 0j, jnp.eye(2))
    with pytest.raises(ValueError, match="shape"):
        Gaussian(jnp.zeros(3), jnp.eye(3)).logpdf_single(jnp.zeros(2))


def test_batched_gaussian_aligns_by_name():
    rng = np.random.default_rng(5)
    means = rng.normal(size=(4, 2))
    scales = np.stack([np.linalg.cholesky(_spd(rng, 2)) for _ in range(3)])
    g = Gaussian(ac.with_axes(jnp.array(means), ("event",)),
                 ac.with_axes(jnp.array(scales), ("component",)))
    assert set(g.batch_axes) == {"event", "component"} and g.dimension == 2
    x = jnp.array([0.3, -0.1])
    lp = g.logpdf(x)
    lp = lp.transpose("event", "component").values
    ref = np.array([[multivariate_normal.logpdf(x, means[e], scales[c] @ scales[c].T)
                     for c in range(3)] for e in range(4)])
    np.testing.assert_allclose(lp, ref)
    draws = g.sample(key=0)
    assert set(draws.axes) == {"event", "component"} and draws.core_shape == (2,)
    cov = g.covariance
    assert cov.axes == ("component",)
    np.testing.assert_allclose(cov.values, scales @ np.swapaxes(scales, 1, 2))


def test_gaussian_jit_and_gradient():
    rng = np.random.default_rng(6)
    m, c = rng.normal(size=3), _spd(rng, 3)
    g = Gaussian(jnp.array(m), _chol(c))
    x = jnp.array(rng.normal(size=3))
    np.testing.assert_allclose(jax.jit(lambda g, x: g.logpdf(x))(g, x), g.logpdf(x))
    assert jax.jit(lambda g: g.sample(key=0, N=7))(g).shape == (7, 3)

    def f(mu):
        return Gaussian(mu, _chol(c)).logpdf(x)

    np.testing.assert_allclose(jax.grad(f)(jnp.array(m)), np.linalg.solve(c, x - m))


def test_zero_dimensional_gaussian():
    g = Gaussian(jnp.zeros((0,)), jnp.zeros((0, 0)))
    assert g.dimension == 0
    assert g.sample(key=0).shape == (0,)
    assert float(g.logpdf(jnp.zeros((0,)))) == 0.0
    assert g.from_unit(jnp.zeros((0,))).shape == (0,)


# ============================================================
# GaussianQuadratic
# ============================================================

def _linear_problem(seed=7, n=5, k=3):
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(n, k))
    C = _spd(rng, n)
    m, S = rng.normal(size=k), _spd(rng, k) / k
    offset = rng.normal(size=n)
    data = H @ m + offset + rng.normal(size=n)
    return H, C, m, S, offset, data


def _dense_conjugate(H, C, m, S, offset, data):
    evidence = multivariate_normal.logpdf(data, H @ m + offset, C + H @ S @ H.T)
    prec = np.linalg.inv(S) + H.T @ np.linalg.solve(C, H)
    cov = np.linalg.inv(prec)
    mean = cov @ (np.linalg.solve(S, m) + H.T @ np.linalg.solve(C, data - offset))
    return evidence, mean, cov


def _likelihood(H, C, offset, data):
    def log_fn(beta):
        return multivariate_normal.logpdf(jnp.asarray(data), H @ beta + offset, C)
    return log_fn


def test_quadratic_matches_conjugate_formula():
    H, C, m, S, offset, data = _linear_problem()
    prior = Gaussian(jnp.array(m), _chol(S))
    rule = GaussianQuadratic()
    assert rule.stochastic is False
    out = rule.marginalize_single(_likelihood(H, C, offset, data), prior)
    evidence, mean, cov = _dense_conjugate(H, C, m, S, offset, data)
    assert bool(out.valid)
    np.testing.assert_allclose(out.log_value, evidence, rtol=1e-10)
    np.testing.assert_allclose(out.posterior.mean, mean, rtol=1e-9)
    L = np.asarray(out.posterior.scale_tril)
    np.testing.assert_allclose(L, np.tril(L))
    assert np.all(np.diag(L) > 0)
    np.testing.assert_allclose(L @ L.T, cov, rtol=1e-9)
    np.testing.assert_allclose(rule.log_integral_single(_likelihood(H, C, offset, data), prior),
                               evidence, rtol=1e-10)


def test_quadratic_under_jit_and_gradient():
    H, C, m, S, offset, data = _linear_problem()
    rule = GaussianQuadratic()

    def log_z(mu):
        return rule.log_integral_single(_likelihood(H, C, offset, data), Gaussian(mu, _chol(S)))

    def dense(mu):
        return multivariate_normal.logpdf(jnp.asarray(data), H @ mu + offset, C + H @ S @ H.T)

    mu = jnp.array(m)
    np.testing.assert_allclose(jax.jit(log_z)(mu), dense(mu), rtol=1e-10)
    np.testing.assert_allclose(jax.grad(log_z)(mu), jax.grad(dense)(mu), rtol=1e-8)
    out = jax.jit(lambda g: rule.marginalize_single(_likelihood(H, C, offset, data), g))(
        Gaussian(mu, _chol(S)))
    np.testing.assert_allclose(out.log_value, dense(mu), rtol=1e-10)


def test_quadratic_typed_measure():
    rng = np.random.default_rng(8)
    S = _spd(rng, 4) / 4
    mean = Star(0.5, jnp.array([0.1, 0.2, -0.3]))
    prior = Gaussian(mean, _chol(S))
    H = rng.normal(size=(3, 4))
    C = _spd(rng, 3)
    data = rng.normal(size=3)
    layout = ac.VectorLayout.from_template(mean)

    def log_fn(star):
        return multivariate_normal.logpdf(jnp.asarray(data), H @ layout.pack(star), C)

    out = GaussianQuadratic().marginalize_single(log_fn, prior)
    evidence, post_mean, post_cov = _dense_conjugate(H, C, np.asarray(layout.pack(mean)), S,
                                                     np.zeros(3), data)
    np.testing.assert_allclose(out.log_value, evidence, rtol=1e-10)
    assert isinstance(out.posterior.mean, Star)
    np.testing.assert_allclose(layout.pack(out.posterior.mean), post_mean, rtol=1e-9)
    np.testing.assert_allclose(out.posterior.covariance, post_cov, rtol=1e-9)


def test_gaussian_overlap():
    rng = np.random.default_rng(9)
    m1, m2 = rng.normal(size=2), rng.normal(size=2)
    S1, S2 = _spd(rng, 2), _spd(rng, 2)
    p, q = Gaussian(jnp.array(m1), _chol(S1)), Gaussian(jnp.array(m2), _chol(S2))
    expected = multivariate_normal.logpdf(m1, m2, S1 + S2)
    rule = GaussianQuadratic()
    # The LogDensity of a Gaussian uses the factor algebra ...
    fast = rule.marginalize_single(LogDensity(p), q)
    # ... and an anonymous function the Hessian route; both are exact.
    slow = rule.marginalize_single(lambda x: p.logpdf_single(x), q)
    for out in (fast, slow):
        np.testing.assert_allclose(out.log_value, expected, rtol=1e-10)
        prec = np.linalg.inv(S1) + np.linalg.inv(S2)
        np.testing.assert_allclose(out.posterior.covariance, np.linalg.inv(prec), rtol=1e-9)
        np.testing.assert_allclose(
            out.posterior.mean,
            np.linalg.solve(prec, np.linalg.solve(S1, m1) + np.linalg.solve(S2, m2)), rtol=1e-9)
    np.testing.assert_allclose(log_overlap(p, q, rule=rule), expected, rtol=1e-10)


def test_batched_overlap_and_marginalize_orchestration():
    rng = np.random.default_rng(10)
    locs = rng.normal(size=5)
    p = Gaussian(ac.with_axes(jnp.array(locs), ("event",)), jnp.array([[0.3]]))
    q = Gaussian(0.1, jnp.array([[0.5]]))
    out = log_overlap(p, q, rule=GaussianQuadratic())
    assert out.axes == ("event",)
    np.testing.assert_allclose(out.values, norm.logpdf(locs, 0.1, np.sqrt(0.09 + 0.25)))
    marg = marginalize(lambda x: -0.5 * x**2, over=q, rule=GaussianQuadratic())
    # ∫ exp(-x²/2) N(x; m, s²) dx = sqrt(2π) N(m; 0, 1 + s²)
    np.testing.assert_allclose(marg.log_value,
                               0.5 * np.log(2 * np.pi) + norm.logpdf(0.1, 0, np.sqrt(1.25)))


def test_quadratic_with_factor_log_fn_skips_hessian():
    H, C, m, S, offset, data = _linear_problem()
    factor = GaussianFactor.from_observation(jnp.array(data), jnp.array(H),
                                             ac.gaussian.CholeskyCovariance(_chol(C)),
                                             offset=jnp.array(offset))
    prior = Gaussian(jnp.array(m), _chol(S))
    a = GaussianQuadratic().marginalize_single(factor, prior)
    b = GaussianQuadratic().marginalize_single(lambda beta: factor(beta), prior)
    np.testing.assert_allclose(a.log_value, b.log_value, rtol=1e-10)
    np.testing.assert_allclose(a.posterior.covariance, b.posterior.covariance, rtol=1e-9)


def test_quadratic_numpyro_measures():
    rule = GaussianQuadratic()
    log_fn = lambda x: -0.5 * jnp.sum((x - 0.4) ** 2)
    core = rule.marginalize_single(log_fn, Gaussian(0.2, jnp.array([[0.6]])))
    adapted = rule.marginalize_single(log_fn, as_distribution(dist.Normal(0.2, 0.6)))
    np.testing.assert_allclose(adapted.log_value, core.log_value)
    np.testing.assert_allclose(adapted.posterior.mean, core.posterior.mean)
    c = _spd(np.random.default_rng(11), 2)
    mvn = as_distribution(dist.MultivariateNormal(jnp.zeros(2), covariance_matrix=jnp.array(c)))
    core = rule.marginalize_single(log_fn, Gaussian(jnp.zeros(2), _chol(c)))
    adapted = rule.marginalize_single(log_fn, mvn)
    np.testing.assert_allclose(adapted.log_value, core.log_value)
    diag = as_distribution(dist.Normal(jnp.zeros(2), jnp.array([0.5, 2.0])).to_event(1))
    core = rule.marginalize_single(log_fn, Gaussian(jnp.zeros(2), jnp.diag(jnp.array([0.5, 2.0]))))
    np.testing.assert_allclose(rule.marginalize_single(log_fn, diag).log_value, core.log_value)
    with pytest.raises(TypeError, match="Gaussian"):
        rule.marginalize_single(log_fn, as_distribution(dist.Uniform(0.0, 1.0)))


def test_quadratic_structured_gaussian_law():
    """A structured law with Gaussian fields is one Gaussian over the type:
    the integral is the product of the fields' closed forms."""
    rule = GaussianQuadratic()
    pos_mu, pos_sd = jnp.array([1.0, -1.0, 0.0]), jnp.array([0.5, 1.0, 1.5])
    law = Star.distribution(mass=dist.Normal(0.5, 2.0), position=dist.Normal(pos_mu, pos_sd))
    target = jnp.array([0.3, 0.2, -0.4])
    log_fn = lambda s: (norm.logpdf(1.0, s.mass, 1.0)
                        + jnp.sum(norm.logpdf(target, s.position, 0.7)))
    out = rule.marginalize_single(log_fn, law)
    expected = (norm.logpdf(1.0, 0.5, np.hypot(1.0, 2.0))
                + jnp.sum(norm.logpdf(target, pos_mu, jnp.hypot(0.7, pos_sd))))
    np.testing.assert_allclose(out.log_value, expected, rtol=1e-12)
    post = out.posterior
    assert isinstance(post.mean, Star)
    np.testing.assert_allclose(post.mean.mass, (0.5 / 4 + 1.0) / (1 / 4 + 1), rtol=1e-12)
    np.testing.assert_allclose(post.mean.position,
                               (pos_mu / pos_sd**2 + target / 0.49) / (1 / pos_sd**2 + 1 / 0.49), rtol=1e-12)

    with pytest.raises(TypeError, match="field 'mass' has the law"):
        rule.marginalize_single(log_fn, Star.distribution(mass=dist.Uniform(0.0, 1.0),
                                                          position=dist.Normal(pos_mu, pos_sd)))
    with pytest.raises(TypeError, match="fixed"):
        rule.marginalize_single(log_fn, Star.distribution(mass=1.0, position=dist.Normal(pos_mu, pos_sd)))
    with pytest.raises(ValueError, match="not truncated automatically"):
        rule.marginalize_single(lambda b: -b.mass**2, Bounded.distribution(mass=dist.Normal(1.0, 1.0)))


def test_quadratic_invalid_non_positive_definite():
    g = Gaussian(jnp.zeros(2), jnp.eye(2))
    log_fn = lambda x: 0.5 * 3.0 * x[0] ** 2  # P = I - H has eigenvalue -2
    rule = GaussianQuadratic()
    for out in (rule.marginalize_single(log_fn, g),
                jax.jit(lambda g: rule.marginalize_single(log_fn, g))(g)):
        assert not bool(out.valid)
        assert out.log_value == np.inf
        assert out.posterior.mean.shape == (2,) and np.all(np.isnan(out.posterior.mean))
        assert out.posterior.scale_tril.shape == (2, 2)
        assert np.all(np.isnan(out.posterior.scale_tril))


def test_quadratic_debug_check():
    g = Gaussian(jnp.zeros(2), jnp.eye(2))
    quartic = lambda x: -jnp.sum(x**4)
    with pytest.raises(ValueError, match="not quadratic"):
        GaussianQuadratic(check_points=4).marginalize_single(quartic, g)
    out = jax.jit(lambda g: GaussianQuadratic(check_points=4).marginalize_single(quartic, g))(g)
    assert not bool(out.valid) and np.isnan(out.log_value)
    # Without checks the rule trusts the declaration of quadratic structure.
    assert bool(GaussianQuadratic().marginalize_single(quartic, g).valid)
    # A quadratic passes the check.
    ok = GaussianQuadratic(check_points=4).marginalize_single(lambda x: -0.5 * x @ x + x[0], g)
    assert bool(ok.valid)


def test_quadratic_rule_is_a_static_pytree():
    rule = GaussianQuadratic(check_points=3, tolerance=1e-8)
    assert jax.tree_util.tree_leaves(rule) == []
    assert jax.tree_util.tree_structure(rule) == jax.tree_util.tree_structure(
        GaussianQuadratic(check_points=3, tolerance=1e-8))
