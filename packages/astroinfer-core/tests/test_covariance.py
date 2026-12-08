import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from astroinfer_core.gaussian import (
    CholeskyCovariance,
    Covariance,
    DiagonalCovariance,
    LowRankCovariance,
)

N = 6


def _spd(rng, n):
    a = rng.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _operators():
    rng = np.random.default_rng(1)
    d = rng.uniform(0.5, 2.0, N)
    c = _spd(rng, N)
    u = rng.normal(size=(N, 2))
    return {
        "diagonal": (DiagonalCovariance(jnp.array(d)), np.diag(d)),
        "cholesky": (CholeskyCovariance(jnp.linalg.cholesky(jnp.array(c))), c),
        "low_rank": (LowRankCovariance(jnp.array(d), jnp.array(u)), np.diag(d) + u @ u.T),
        "low_rank_zero": (LowRankCovariance(jnp.array(d), jnp.zeros((N, 2))), np.diag(d)),
        "low_rank_r0": (LowRankCovariance(jnp.array(d), jnp.zeros((N, 0))), np.diag(d)),
    }


OPS = _operators()


@pytest.fixture(params=sorted(OPS))
def op(request):
    return OPS[request.param]


def test_protocol_and_dimension(op):
    cov, _ = op
    assert isinstance(cov, Covariance)
    assert cov.dimension == N


def test_whiten_color_are_inverse(op):
    cov, _ = op
    rng = np.random.default_rng(2)
    for x in (rng.normal(size=N), rng.normal(size=(N, 3))):
        np.testing.assert_allclose(cov.color(cov.whiten(x)), x, atol=1e-12)
        np.testing.assert_allclose(cov.whiten(cov.color(x)), x, atol=1e-12)
        assert cov.whiten(x).shape == x.shape


def test_whitener_and_colorer_match_dense(op):
    cov, dense = op
    W = np.asarray(cov.whiten(jnp.eye(N)))
    B = np.asarray(cov.color(jnp.eye(N)))
    np.testing.assert_allclose(W.T @ W, np.linalg.inv(dense), atol=1e-12)
    np.testing.assert_allclose(B @ B.T, dense, atol=1e-12)


def test_logdet_matches_dense(op):
    cov, dense = op
    np.testing.assert_allclose(cov.logdet(), np.linalg.slogdet(dense)[1], rtol=1e-12)


def test_sample_covariance_of_colored_noise(op):
    cov, dense = op
    M = 200_000
    z = jax.random.normal(jax.random.key(3), (N, M))
    x = np.asarray(cov.color(z))
    sample = x @ x.T / M
    # Standard error of a sample covariance entry of zero-mean Gaussian data.
    se = np.sqrt((np.outer(np.diag(dense), np.diag(dense)) + dense**2) / M)
    assert np.max(np.abs(sample - dense) / se) < 5.0


def test_operators_are_pytrees_and_jit(op):
    cov, dense = op
    leaves = jax.tree_util.tree_leaves(cov)
    assert leaves and all(isinstance(x, jax.Array) for x in leaves)
    x = jnp.arange(N, dtype=float)
    out = jax.jit(lambda c, x: (c.whiten(x), c.color(x), c.logdet()))(cov, x)
    np.testing.assert_allclose(out[0], cov.whiten(x))
    np.testing.assert_allclose(out[1], cov.color(x))
    np.testing.assert_allclose(out[2], np.linalg.slogdet(dense)[1])


def test_validation():
    with pytest.raises(ValueError, match="positive"):
        DiagonalCovariance(jnp.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="shape"):
        DiagonalCovariance(jnp.ones((2, 2)))
    with pytest.raises(ValueError, match="lower"):
        CholeskyCovariance(jnp.array([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="positive"):
        CholeskyCovariance(jnp.array([[-1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="positive"):
        LowRankCovariance(jnp.array([1.0, -1.0]), jnp.ones((2, 1)))
    with pytest.raises(ValueError, match="factor"):
        LowRankCovariance(jnp.ones(3), jnp.ones((2, 1)))
    with pytest.raises(TypeError, match="real"):
        DiagonalCovariance(jnp.ones(2) + 0j)
    with pytest.raises(ValueError, match="shape"):
        DiagonalCovariance(jnp.ones(3)).whiten(jnp.ones(4))


def test_validation_is_skipped_under_jit():
    # Values cannot be checked on tracers; construction under jit must work.
    out = jax.jit(lambda d: DiagonalCovariance(d).logdet())(jnp.ones(3) * 2.0)
    np.testing.assert_allclose(out, 3 * np.log(2.0))


# ------------------------------------------------------------
# Low-rank gradients
# ------------------------------------------------------------

def _nll(d, u, x):
    cov = LowRankCovariance(d, u)
    w = cov.whiten(x)
    return 0.5 * jnp.sum(w * w) + 0.5 * cov.logdet()


def _dense_nll(d, u, x):
    c = jnp.diag(d) + u @ u.T
    return 0.5 * x @ jnp.linalg.solve(c, x) + 0.5 * jnp.linalg.slogdet(c)[1]


def _finite_difference(f, u, eps=1e-6):
    g = np.zeros(u.shape)
    for idx in np.ndindex(u.shape):
        e = np.zeros(u.shape)
        e[idx] = eps
        g[idx] = (f(u + e) - f(u - e)) / (2 * eps)
    return g


def _factors():
    rng = np.random.default_rng(4)
    q, _ = np.linalg.qr(rng.normal(size=(N, 3)))
    u = rng.normal(size=(N, 3))
    return {
        "zero": np.zeros((N, 3)),
        "repeated": 1.7 * q,  # three equal singular values (constant D below)
        "rank_one_of_three": np.outer(rng.normal(size=N), [1.0, 2.0, -1.0]),
        "duplicate_columns": np.stack([u[:, 0], u[:, 0], u[:, 1]], axis=1),
        "generic": u,
    }


@pytest.mark.parametrize("name", sorted(_factors()))
def test_low_rank_gradients_finite_and_correct(name):
    u = _factors()[name]
    d = jnp.full(N, 0.8)
    x = jnp.array(np.random.default_rng(5).normal(size=N))
    g = jax.grad(_nll, argnums=1)(d, jnp.array(u), x)
    assert np.all(np.isfinite(g))
    ref = jax.grad(_dense_nll, argnums=1)(d, jnp.array(u), x)
    np.testing.assert_allclose(g, ref, atol=1e-10)
    fd = _finite_difference(lambda v: float(_nll(d, jnp.array(v), x)), u)
    np.testing.assert_allclose(g, fd, atol=1e-6)
    gd = jax.grad(_nll, argnums=0)(d, jnp.array(u), x)
    np.testing.assert_allclose(gd, jax.grad(_dense_nll, argnums=0)(d, jnp.array(u), x), atol=1e-10)


@pytest.mark.parametrize("name", sorted(_factors()))
def test_low_rank_operator_gradients_match_finite_differences(name):
    # The whitener and colorer are smooth functions of U, including at U = 0
    # and at repeated or vanishing singular values.
    u = _factors()[name]
    d = jnp.full(N, 0.8)
    x = jnp.array(np.random.default_rng(6).normal(size=N))
    a = jnp.array(np.random.default_rng(7).normal(size=N))

    def f(v):
        cov = LowRankCovariance(d, v)
        return a @ cov.whiten(x) + a @ cov.color(x)

    g = jax.grad(f)(jnp.array(u))
    assert np.all(np.isfinite(g))
    fd = _finite_difference(lambda v: float(f(jnp.array(v))), u)
    np.testing.assert_allclose(g, fd, atol=1e-6)
    # Second derivatives are finite too.
    h = jax.hessian(f)(jnp.array(u))
    assert np.all(np.isfinite(h))


def _all_shapes(jaxpr):
    shapes = []
    for eqn in jaxpr.eqns:
        shapes += [tuple(v.aval.shape) for v in eqn.outvars if hasattr(v.aval, "shape")]
        for p in eqn.params.values():
            subs = p if isinstance(p, (tuple, list)) else (p,)
            for sub in subs:
                inner = getattr(sub, "jaxpr", None)
                if inner is not None:
                    shapes += _all_shapes(getattr(inner, "jaxpr", inner))
    return shapes


def test_low_rank_never_forms_n_by_n():
    n, r = 500, 3
    d = jnp.ones(n)
    u = jnp.ones((n, r))
    x = jnp.ones(n)

    def everything(d, u, x):
        cov = LowRankCovariance(d, u)
        return cov.whiten(x), cov.color(x), cov.logdet()

    jaxpr = jax.make_jaxpr(everything)(d, u, x).jaxpr
    grad_jaxpr = jax.make_jaxpr(jax.grad(lambda u: _nll(d, u, x)))(u).jaxpr
    for shapes in (_all_shapes(jaxpr), _all_shapes(grad_jaxpr)):
        assert shapes
        assert all(sum(s >= n for s in shape) <= 1 for shape in shapes)
