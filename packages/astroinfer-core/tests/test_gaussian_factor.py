import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import multivariate_normal

import astroinfer_core as ac
from astroinfer_core.gaussian import (
    CholeskyCovariance,
    DiagonalCovariance,
    Gaussian,
    GaussianFactor,
    LowRankCovariance,
)


def _spd(rng, n):
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _chol(c):
    return jnp.linalg.cholesky(jnp.asarray(c))


def _covariances(rng, n):
    d = rng.uniform(0.5, 2.0, n)
    c = _spd(rng, n)
    u = rng.normal(size=(n, 2))
    return [
        (DiagonalCovariance(jnp.array(d)), np.diag(d)),
        (CholeskyCovariance(_chol(c)), c),
        (LowRankCovariance(jnp.array(d), jnp.array(u)), np.diag(d) + u @ u.T),
    ]


def _problem(seed=0, n=7, k=3):
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(n, k))
    offset = rng.normal(size=n)
    data = rng.normal(size=n)
    return rng, H, offset, data


def _dense_flat_log_z(H, C, offset, data):
    """log ∫ N(data; Hβ + offset, C) dβ for full-rank H."""
    n, k = H.shape
    r = data - offset
    Ci_H = np.linalg.solve(C, H)
    F = H.T @ Ci_H
    beta = np.linalg.solve(F, Ci_H.T @ r)
    e = r - H @ beta
    return (-0.5 * (n - k) * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(C)[1]
            - 0.5 * np.linalg.slogdet(F)[1] - 0.5 * e @ np.linalg.solve(C, e)), beta, np.linalg.inv(F)


# ------------------------------------------------------------
# Construction and evaluation
# ------------------------------------------------------------

@pytest.mark.parametrize("which", [0, 1, 2])
def test_from_observation_is_the_normalized_likelihood(which):
    rng, H, offset, data = _problem()
    cov, dense = _covariances(rng, len(data))[which]
    beta = rng.normal(size=H.shape[1])
    for off in (offset, 0.3):
        f = GaussianFactor.from_observation(jnp.array(data), jnp.array(H), cov, offset=off)
        np.testing.assert_allclose(f(beta), multivariate_normal.logpdf(data, H @ beta + off, dense),
                                   rtol=1e-12)
    assert f.dimension == 3


def test_from_prior_is_the_prior_density():
    rng = np.random.default_rng(1)
    m, S = rng.normal(size=3), _spd(rng, 3)
    prior = Gaussian(jnp.array(m), _chol(S))
    f = GaussianFactor.from_prior(prior)
    beta = rng.normal(size=3)
    np.testing.assert_allclose(f(beta), prior.logpdf(beta), rtol=1e-12)
    with pytest.raises(ac.axes.AxisError):
        GaussianFactor.from_prior(Gaussian(ac.with_axes(jnp.zeros((2, 3)), ("event",)), jnp.eye(3)))


def test_construction_failures():
    with pytest.raises(ValueError, match="target"):
        GaussianFactor(jnp.ones((3, 2)), jnp.ones(2), jnp.zeros(()))
    with pytest.raises(ValueError, match="scalar"):
        GaussianFactor(jnp.ones((3, 2)), jnp.ones(3), jnp.zeros(2))
    with pytest.raises(TypeError, match="real"):
        GaussianFactor(jnp.ones((3, 2)) + 0j, jnp.ones(3), jnp.zeros(()))
    with pytest.raises(ValueError, match="dimension"):
        GaussianFactor.from_observation(jnp.ones(3), jnp.ones((3, 2)), DiagonalCovariance(jnp.ones(4)))
    with pytest.raises(ValueError, match="shape"):
        GaussianFactor(jnp.ones((3, 2)), jnp.ones(3), jnp.zeros(()))(jnp.ones(3))


# ------------------------------------------------------------
# combine, embed, condition
# ------------------------------------------------------------

def test_combine_shared_coefficients():
    rng, H, _offset, data = _problem()
    f1 = GaussianFactor.from_observation(jnp.array(data), jnp.array(H), DiagonalCovariance(jnp.ones(7)))
    f2 = GaussianFactor.from_observation(jnp.array(data[:4]), jnp.array(H[:4] * 2),
                                         DiagonalCovariance(jnp.full(4, 0.5)))
    both = GaussianFactor.combine(f1, f2)
    beta = rng.normal(size=3)
    np.testing.assert_allclose(both(beta), f1(beta) + f2(beta), rtol=1e-12)
    assert both.design.shape == (11, 3)


def test_embed_disjoint_and_shared_coefficients():
    rng = np.random.default_rng(2)
    f1 = GaussianFactor(jnp.array(rng.normal(size=(4, 2))), jnp.array(rng.normal(size=4)), jnp.array(-1.0))
    f2 = GaussianFactor(jnp.array(rng.normal(size=(5, 2))), jnp.array(rng.normal(size=5)), jnp.array(-2.0))
    gamma = rng.normal(size=4)
    disjoint = GaussianFactor.combine(f1.embed((0, 1), 4), f2.embed((3, 2), 4))
    np.testing.assert_allclose(disjoint(gamma), f1(gamma[[0, 1]]) + f2(gamma[[3, 2]]), rtol=1e-12)
    shared = GaussianFactor.combine(f1.embed((0, 2), 4), f2.embed((2, 3), 4))
    np.testing.assert_allclose(shared(gamma), f1(gamma[[0, 2]]) + f2(gamma[[2, 3]]), rtol=1e-12)
    with pytest.raises(ValueError, match="repeated"):
        f1.embed((1, 1), 4)
    with pytest.raises(ValueError, match="outside"):
        f1.embed((0, 4), 4)
    with pytest.raises(ValueError, match="2 indices"):
        f1.embed((0, 1, 2), 4)
    with pytest.raises(ValueError, match="dimension"):
        GaussianFactor.combine(f1, f1.embed((0, 1), 3))
    with pytest.raises(ValueError, match="at least one"):
        GaussianFactor.combine()


def test_condition_keeps_order_and_value():
    rng = np.random.default_rng(3)
    f = GaussianFactor(jnp.array(rng.normal(size=(6, 5))), jnp.array(rng.normal(size=6)), jnp.array(0.5))
    beta = rng.normal(size=5)
    g = f.condition((3, 1), beta[[3, 1]])
    assert g.dimension == 3
    np.testing.assert_allclose(g(beta[[0, 2, 4]]), f(beta), rtol=1e-12)
    np.testing.assert_allclose(f.condition((), jnp.zeros(0))(beta), f(beta))
    with pytest.raises(ValueError, match="shape"):
        f.condition((0, 1), jnp.zeros(3))


def test_prior_appended_once():
    rng, H, offset, data = _problem(seed=4)
    m, S = rng.normal(size=3), _spd(rng, 3)
    prior = Gaussian(jnp.array(m), _chol(S))
    f = GaussianFactor.from_observation(jnp.array(data), jnp.array(H),
                                        DiagonalCovariance(jnp.ones(7)), offset=jnp.array(offset))
    direct = f.marginalize(prior=prior)
    as_factor = GaussianFactor.combine(f, GaussianFactor.from_prior(prior)).marginalize(prior=None)
    np.testing.assert_allclose(as_factor.log_value, direct.log_value, rtol=1e-10)
    np.testing.assert_allclose(as_factor.posterior.mean, direct.posterior.mean, rtol=1e-9)
    np.testing.assert_allclose(as_factor.posterior.covariance, direct.posterior.covariance, rtol=1e-9)


# ------------------------------------------------------------
# Compression
# ------------------------------------------------------------

def _rank_deficient(rng, n=9, k=4):
    A = rng.normal(size=(n, k))
    A[:, 2] = A[:, 0] - 2 * A[:, 1]
    return A


@pytest.mark.parametrize("kind", ["full", "rank_deficient", "wide"])
def test_compress_preserves_the_function(kind):
    rng = np.random.default_rng(5)
    A = {"full": rng.normal(size=(9, 4)), "rank_deficient": _rank_deficient(rng),
         "wide": rng.normal(size=(3, 4))}[kind]
    f = GaussianFactor(jnp.array(A), jnp.array(rng.normal(size=A.shape[0])), jnp.array(-3.0))
    g = f.compress()
    assert g.design.shape[0] == min(A.shape)
    for _ in range(5):
        beta = rng.normal(size=4) * 3
        np.testing.assert_allclose(g(beta), f(beta), rtol=1e-12)


def test_compress_blocks_then_combine():
    rng = np.random.default_rng(6)
    f1 = GaussianFactor(jnp.array(_rank_deficient(rng)), jnp.array(rng.normal(size=9)), jnp.array(1.0))
    f2 = GaussianFactor(jnp.array(rng.normal(size=(12, 4))), jnp.array(rng.normal(size=12)), jnp.array(0.0))
    full = GaussianFactor.combine(f1, f2)
    small = GaussianFactor.combine(f1.compress(), f2.compress())
    assert small.design.shape == (8, 4)
    beta = rng.normal(size=4)
    np.testing.assert_allclose(small(beta), full(beta), rtol=1e-12)
    np.testing.assert_allclose(small.marginalize(prior=None).log_value,
                               full.marginalize(prior=None).log_value, rtol=1e-10)


def test_compress_gradients():
    rng = np.random.default_rng(7)
    y = jnp.array(rng.normal(size=9))
    beta = jnp.array(rng.normal(size=4))

    def compressed(A, y):
        return GaussianFactor(A, y, jnp.zeros(())).compress()(beta)

    def direct(A, y):
        return GaussianFactor(A, y, jnp.zeros(()))(beta)

    A = jnp.array(rng.normal(size=(9, 4)))
    for i in (0, 1):
        np.testing.assert_allclose(jax.grad(compressed, i)(A, y), jax.grad(direct, i)(A, y), atol=1e-10)
    # Rank deficient: target derivatives stay exact; design derivatives are
    # reported as NaN instead of the wrong finite values of the QR rule.
    A = jnp.array(_rank_deficient(rng))
    np.testing.assert_allclose(jax.grad(compressed, 1)(A, y), jax.grad(direct, 1)(A, y), atol=1e-10)
    assert np.all(np.isnan(jax.grad(compressed, 0)(A, y)))


# ------------------------------------------------------------
# Marginalization
# ------------------------------------------------------------

@pytest.mark.parametrize("which", [0, 1, 2])
def test_proper_prior_matches_dense_conjugate(which):
    rng, H, offset, data = _problem(seed=8)
    cov, C = _covariances(rng, len(data))[which]
    m, S = rng.normal(size=3), _spd(rng, 3) / 3
    f = GaussianFactor.from_observation(jnp.array(data), jnp.array(H), cov, offset=jnp.array(offset))
    out = f.marginalize(prior=Gaussian(jnp.array(m), _chol(S)))
    assert bool(out.valid)
    np.testing.assert_allclose(out.log_value,
                               multivariate_normal.logpdf(data, H @ m + offset, C + H @ S @ H.T),
                               rtol=1e-10)
    prec = np.linalg.inv(S) + H.T @ np.linalg.solve(C, H)
    post_cov = np.linalg.inv(prec)
    post_mean = post_cov @ (np.linalg.solve(S, m) + H.T @ np.linalg.solve(C, data - offset))
    np.testing.assert_allclose(out.posterior.mean, post_mean, rtol=1e-9)
    L = np.asarray(out.posterior.scale_tril)
    np.testing.assert_allclose(L, np.tril(L))
    assert np.all(np.diag(L) > 0)
    np.testing.assert_allclose(L @ L.T, post_cov, rtol=1e-9)


def test_proper_prior_identifies_rank_deficient_factor():
    rng = np.random.default_rng(9)
    H = _rank_deficient(rng, n=6, k=4)
    C = np.diag(rng.uniform(0.5, 1.5, 6))
    data = rng.normal(size=6)
    m, S = rng.normal(size=4), _spd(rng, 4) / 4
    f = GaussianFactor.from_observation(jnp.array(data), jnp.array(H), DiagonalCovariance(jnp.diag(C)))
    assert not bool(f.marginalize(prior=None).valid)
    out = f.marginalize(prior=Gaussian(jnp.array(m), _chol(S)))
    assert bool(out.valid)
    np.testing.assert_allclose(out.log_value,
                               multivariate_normal.logpdf(data, H @ m, C + H @ S @ H.T), rtol=1e-10)


def test_flat_prior_full_rank():
    rng, H, offset, data = _problem(seed=10)
    cov, C = _covariances(rng, len(data))[2]
    f = GaussianFactor.from_observation(jnp.array(data), jnp.array(H), cov, offset=jnp.array(offset))
    out = f.marginalize(prior=None)
    log_z, beta, F_inv = _dense_flat_log_z(H, C, offset, data)
    assert bool(out.valid)
    np.testing.assert_allclose(out.log_value, log_z, rtol=1e-10)
    np.testing.assert_allclose(out.posterior.mean, beta, rtol=1e-9)
    np.testing.assert_allclose(out.posterior.covariance, F_inv, rtol=1e-9)
    beta_hat, local_cov = f.fit()
    np.testing.assert_allclose(beta_hat, beta, rtol=1e-9)
    np.testing.assert_allclose(local_cov, F_inv, rtol=1e-9)
    # The flat integral depends on coordinates: β = 2γ gives ∫ f dγ = Z / 2^k.
    g = GaussianFactor(f.design * 2, f.target, f.log_constant)
    np.testing.assert_allclose(g.marginalize(prior=None).log_value, log_z - 3 * np.log(2), rtol=1e-10)


def test_flat_prior_rank_deficient_is_invalid():
    rng = np.random.default_rng(11)
    for A in (_rank_deficient(rng), rng.normal(size=(2, 4))):
        f = GaussianFactor(jnp.array(A), jnp.array(rng.normal(size=A.shape[0])), jnp.array(0.0))
        for out in (f.marginalize(prior=None), jax.jit(lambda f: f.marginalize(prior=None))(f)):
            assert not bool(out.valid)
            assert out.log_value == np.inf
            assert out.posterior.mean.shape == (4,) and np.all(np.isnan(out.posterior.mean))
            assert out.posterior.scale_tril.shape == (4, 4)
            assert np.all(np.isnan(out.posterior.scale_tril))
        with pytest.raises(np.linalg.LinAlgError):
            f.fit()
        beta, cov = jax.jit(lambda f: f.fit())(f)
        assert np.all(np.isnan(beta)) and np.all(np.isnan(cov))


def test_identifiable_after_combination():
    rng = np.random.default_rng(12)
    A1 = rng.normal(size=(5, 3))
    A1[:, 2] = 0.0  # this block does not constrain coefficient 2
    A2 = np.zeros((4, 3))
    A2[:, 2] = rng.normal(size=4)
    f1 = GaussianFactor(jnp.array(A1), jnp.array(rng.normal(size=5)), jnp.array(0.0))
    f2 = GaussianFactor(jnp.array(A2), jnp.array(rng.normal(size=4)), jnp.array(0.0))
    assert not bool(f1.marginalize(prior=None).valid)
    assert not bool(f2.marginalize(prior=None).valid)
    both = GaussianFactor.combine(f1, f2).marginalize(prior=None)
    assert bool(both.valid) and np.isfinite(both.log_value)


def test_partial_elimination_with_correlated_prior():
    """Example G: prior as a factor, condition on retained coefficients, then
    flat elimination gives the joint density p(data, β_retained)."""
    rng = np.random.default_rng(13)
    n, K = 8, 5
    H = rng.normal(size=(n, K))
    offset = rng.normal(size=n)
    data = rng.normal(size=n)
    d, U = rng.uniform(0.5, 1.5, n), rng.normal(size=(n, 2))
    C = np.diag(d) + U @ U.T
    m, S = rng.normal(size=K), _spd(rng, K) / K
    prior = Gaussian(jnp.array(m), _chol(S))
    obs = GaussianFactor.from_observation(jnp.array(data), jnp.array(H),
                                          LowRankCovariance(jnp.array(d), jnp.array(U)),
                                          offset=jnp.array(offset))
    full = GaussianFactor.combine(obs.compress(), GaussianFactor.from_prior(prior))
    retained = (4, 1)
    elim = [0, 2, 3]
    b_r = rng.normal(size=2)
    out = full.condition(retained, jnp.array(b_r)).marginalize(prior=None)

    # Dense joint law of (data, β_retained) with β ~ N(m, S).
    r = list(retained)
    joint_mean = np.concatenate([H @ m + offset, m[r]])
    joint_cov = np.block([[H @ S @ H.T + C, H @ S[:, r]], [S[r, :] @ H.T, S[np.ix_(r, r)]]])
    expected = multivariate_normal.logpdf(np.concatenate([data, b_r]), joint_mean, joint_cov)
    assert bool(out.valid)
    np.testing.assert_allclose(out.log_value, expected, rtol=1e-10)

    # The posterior of the eliminated coefficients given data and β_retained.
    joint = np.block([[S, S @ H.T], [H @ S, H @ S @ H.T + C]])
    obs_idx = r + list(range(K, K + n))
    obs_val = np.concatenate([b_r, data - offset])
    mean_all = np.concatenate([m, H @ m])
    gain = np.linalg.solve(joint[np.ix_(obs_idx, obs_idx)], joint[np.ix_(obs_idx, elim)]).T
    cond_mean = mean_all[elim] + gain @ (obs_val - mean_all[obs_idx])
    cond_cov = joint[np.ix_(elim, elim)] - gain @ joint[np.ix_(obs_idx, elim)]
    np.testing.assert_allclose(out.posterior.mean, cond_mean, rtol=1e-9)
    np.testing.assert_allclose(out.posterior.covariance, cond_cov, rtol=1e-9, atol=1e-12)


def test_zero_coefficients():
    rng = np.random.default_rng(14)
    f = GaussianFactor(jnp.array(rng.normal(size=(4, 2))), jnp.array(rng.normal(size=4)), jnp.array(0.2))
    beta = jnp.array(rng.normal(size=2))
    g = f.condition((0, 1), beta)
    assert g.dimension == 0
    for prior in (None, Gaussian(jnp.zeros((0,)), jnp.zeros((0, 0)))):
        out = g.marginalize(prior=prior)
        assert bool(out.valid)
        np.testing.assert_allclose(out.log_value, f(beta), rtol=1e-12)
        assert out.posterior.dimension == 0
        assert out.posterior.sample(key=0).shape == (0,)
        assert float(out.posterior.logpdf(jnp.zeros((0,)))) == 0.0


# ------------------------------------------------------------
# Transformations
# ------------------------------------------------------------

def test_factor_is_a_pytree_and_jits():
    _rng, H, _offset, data = _problem(seed=15)
    f = GaussianFactor.from_observation(jnp.array(data), jnp.array(H), DiagonalCovariance(jnp.ones(7)))
    leaves = jax.tree_util.tree_leaves(f)
    assert len(leaves) == 3
    prior = Gaussian(jnp.zeros(3), jnp.eye(3))
    out = jax.jit(lambda f, p: f.marginalize(prior=p))(f, prior)
    np.testing.assert_allclose(out.log_value, f.marginalize(prior=prior).log_value, rtol=1e-12)
    assert isinstance(out.posterior, Gaussian)


def test_gradients_of_the_evidence():
    rng, H, offset, data = _problem(seed=16)
    d, U = rng.uniform(0.5, 1.5, 7), rng.normal(size=(7, 2))
    m, S = rng.normal(size=3), _spd(rng, 3) / 3

    def log_z(data, H, U):
        f = GaussianFactor.from_observation(data, H, LowRankCovariance(jnp.array(d), U),
                                            offset=jnp.array(offset))
        return f.compress().marginalize(prior=Gaussian(jnp.array(m), _chol(S))).log_value

    def dense(data, H, U):
        C = jnp.diag(jnp.array(d)) + U @ U.T
        return multivariate_normal.logpdf(data, H @ m + offset, C + H @ S @ H.T)

    args = (jnp.array(data), jnp.array(H), jnp.array(U))
    for i in range(3):
        np.testing.assert_allclose(jax.jit(jax.grad(log_z, i))(*args), jax.grad(dense, i)(*args),
                                   atol=1e-9)

    def flat(H):
        f = GaussianFactor.from_observation(jnp.array(data), H, DiagonalCovariance(jnp.ones(7)))
        return f.marginalize(prior=None).log_value

    def flat_dense(H):
        return _dense_flat_log_z(np.asarray(H), np.eye(7), 0.0, data)[0]

    g = jax.grad(flat)(jnp.array(H))
    eps = 1e-6
    fd = np.zeros(H.shape)
    for idx in np.ndindex(H.shape):
        e = np.zeros(H.shape)
        e[idx] = eps
        fd[idx] = (flat_dense(H + e) - flat_dense(H - e)) / (2 * eps)
    np.testing.assert_allclose(g, fd, atol=1e-6)


def test_batched_marginalization_with_map():
    rng, H, _offset, _data = _problem(seed=17)
    batch = rng.normal(size=(4, 7))
    prior = Gaussian(jnp.zeros(3), jnp.eye(3))
    cov = DiagonalCovariance(jnp.ones(7))

    def one(y):
        return GaussianFactor.from_observation(y, jnp.array(H), cov).marginalize(prior=prior).log_value

    out = ac.map(one, ac.with_axes(jnp.array(batch), ("event",)))
    assert out.axes == ("event",)
    ref = [multivariate_normal.logpdf(y, np.zeros(7), np.eye(7) + H @ H.T) for y in batch]
    np.testing.assert_allclose(out.values, ref, rtol=1e-10)
