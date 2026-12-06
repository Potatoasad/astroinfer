"""Phase 6: marginalization rules, overlaps and named contractions."""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter_dataclass
from astroinfer.numerics import TruncatedGaussian, TruncatedGaussianOverlap

jax.config.update("jax_enable_x64", True)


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


class Linear(ai.ConditionalDistribution):
    """ONE observation y = a + 2 b + noise."""

    input_type = Amp
    output_type = Obs

    def logpdf_single(self, d, t):
        return norm.logpdf(d.y, t.a + 2 * t.b, 0.3)


def amp_prior(mu=1.0):
    """a ~ Normal(mu, 2), b ~ Normal(-1, 0.5), as ONE Gaussian over Amp."""
    return ai.Gaussian(Amp(a=mu, b=-1.0), jnp.diag(jnp.array([2.0, 0.5])))


PRIOR = amp_prior()
G = np.array([1.0, 2.0])
MU0 = np.array([1.0, -1.0])
S0 = np.diag([4.0, 0.25])


def exact(y):
    """Evidence, posterior mean and covariance of the linear Gaussian model."""
    s2 = 0.09 + G @ S0 @ G
    log_z = norm.logpdf(y, G @ MU0, np.sqrt(s2))
    k = S0 @ G / s2
    return log_z, MU0 + k * (y - G @ MU0), S0 - np.outer(k, G @ S0)


def test_known_gaussian_integral_and_posterior():
    y = 0.7
    m = ai.marginalize(lambda t: Linear().logpdf_single(Obs(y=y), t), over=PRIOR,
                       rule=ai.GaussianQuadratic())
    log_z, mean, cov = exact(y)
    np.testing.assert_allclose(m.log_value, log_z, rtol=1e-10)
    assert bool(m.valid)
    post = m.posterior
    assert isinstance(post, ai.Gaussian)
    np.testing.assert_allclose([post.mean.a, post.mean.b], mean, rtol=1e-10)
    np.testing.assert_allclose(post.covariance, cov, rtol=1e-10, atol=1e-12)
    draws = post.sample(key=0, N=4)
    assert isinstance(draws, Amp) and draws.batch_shape == (4,)


def test_conjugate_normal_normal_with_correlated_prior():
    @parameter_dataclass
    class XY:
        x: float
        y: float

    cov = jnp.array([[1.0, 0.6], [0.6, 2.0]])
    prior = ai.Gaussian(XY(x=0.0, y=0.0), jnp.linalg.cholesky(cov))
    m = ai.marginalize(lambda v: norm.logpdf(1.5, v.x + v.y, 0.5), over=prior,
                       rule=ai.GaussianQuadratic())
    s2 = 0.25 + jnp.ones(2) @ cov @ jnp.ones(2)
    np.testing.assert_allclose(m.log_value, norm.logpdf(1.5, 0.0, jnp.sqrt(s2)), rtol=1e-10)


def test_batched_marginals_per_event():
    d = Obs(y=jnp.array([0.7, 2.0, -3.0]), batch_axes=("event",))
    out = ai.map(lambda dd: ai.marginalize(lambda t: Linear().logpdf_single(dd, t),
                                           over=PRIOR, rule=ai.GaussianQuadratic()), d)
    assert out.log_value.axes == ("event",)
    np.testing.assert_allclose(out.log_value, [exact(y)[0] for y in (0.7, 2.0, -3.0)],
                               rtol=1e-10)
    assert out.posterior.batch_layout.sizes == {"event": 3}


def test_differentiation_through_the_analytic_rule():
    prior = ai.conditional(lambda L: amp_prior(L.mu), input_type=Hyper, output_type=Amp)

    @jax.jit
    def log_z(mu):
        return ai.marginalize(lambda t: Linear().logpdf_single(Obs(y=0.7), t),
                              over=prior.condition(Hyper(mu=mu)),
                              rule=ai.GaussianQuadratic()).log_value

    ref = jax.grad(lambda mu: norm.logpdf(0.7, mu - 2.0, jnp.sqrt(0.09 + 4 + 1)))
    np.testing.assert_allclose(jax.grad(log_z)(1.0), ref(1.0), rtol=1e-8)


def test_nonintegrable_and_nonquadratic_integrands():
    # A divergent integral is an invalid result, not an exception.
    bad = ai.marginalize(lambda t: 0.5 * t.a ** 2, over=PRIOR, rule=ai.GaussianQuadratic())
    assert not bool(bad.valid) and bad.log_value == jnp.inf
    with pytest.raises(ValueError, match="not quadratic"):
        ai.marginalize(lambda t: -t.a ** 4, over=PRIOR, rule=ai.GaussianQuadratic(check_points=8))
    with pytest.raises(TypeError, match="Gaussian law"):
        ai.marginalize(lambda t: 0.0, over=Amp.distribution(a=dist.Gamma(2.0, 1.0), b=dist.Normal()),
                       rule=ai.GaussianQuadratic())


def test_discrete_marginalization_matches_log_integrate():
    mu = ai.discretize(PRIOR, rule=ai.MonteCarlo(N=100_000), key=0)
    f = lambda t: Linear().logpdf_single(Obs(y=0.7), t)  # noqa: E731
    m = ai.marginalize(f, over=mu)
    np.testing.assert_allclose(m.log_value, mu.log_integrate(f), rtol=1e-12)
    np.testing.assert_allclose(m.log_value, exact(0.7)[0], atol=0.02)
    assert m.posterior.normalized
    np.testing.assert_allclose(m.posterior.integrate(lambda t: t.a), exact(0.7)[1][0], atol=0.03)
    via_rule = ai.marginalize(f, over=PRIOR, rule=ai.MonteCarlo(N=100_000), key=0)
    np.testing.assert_allclose(via_rule.log_value, m.log_value, rtol=1e-12)


def tg(m, s, lo=-2.0, hi=3.0):
    return TruncatedGaussian(mean=jnp.atleast_1d(m), scale=jnp.atleast_1d(s),
                             lower=jnp.atleast_1d(lo), upper=jnp.atleast_1d(hi))


def numeric_overlap(p, q):
    """Trapezoid rule over the intersection of the boxes (no jumps inside)."""
    lo = float(jnp.maximum(p.lower, q.lower)[0])
    hi = float(jnp.minimum(p.upper, q.upper)[0])
    xs = jnp.linspace(lo + 1e-12, hi - 1e-12, 200_001)
    f = jax.vmap(p.logpdf_single)(xs[:, None]) + jax.vmap(q.logpdf_single)(xs[:, None])
    return jnp.log(jnp.trapezoid(jnp.exp(f), xs))


def test_truncated_gaussian_overlap_and_zero_overlap():
    p, q = tg(0.0, 1.0, -1.0, 2.0), tg(0.5, 0.5, 0.0, 3.0)
    lo = ai.log_overlap(p, q, rule=TruncatedGaussianOverlap())
    np.testing.assert_allclose(lo, numeric_overlap(p, q), atol=1e-6)
    m = ai.marginalize(ai.log_density(p), over=q, rule=TruncatedGaussianOverlap())
    xs = jnp.linspace(0.0, 2.0, 100_001)
    mass = jnp.trapezoid(jnp.exp(jax.vmap(m.posterior.logpdf_single)(xs[:, None])), xs)
    np.testing.assert_allclose(mass, 1.0, atol=1e-6)
    disjoint = tg(0.5, 0.5, 2.5, 3.0)
    out = ai.marginalize(ai.log_density(p), over=disjoint, rule=TruncatedGaussianOverlap())
    assert out.log_value == -jnp.inf and not bool(out.valid)
    assert np.isnan(out.posterior.mean).all()


def test_batched_component_pair_overlaps():
    ps = ai.map(lambda m: tg(m, 0.5), ai.NamedArray(jnp.array([-1.0, 1.0]), ("k",)))
    qs = ai.map(lambda m: tg(m, 0.8), ai.NamedArray(jnp.array([0.0, 2.0, 0.5]), ("l",)))
    pairs = ai.map(lambda a, b: TruncatedGaussianOverlap().marginalize_single(ai.LogDensity(a), b),
                   ps, qs)
    assert pairs.log_value.axes == ("k", "l")
    ref = [[numeric_overlap(tg(a, 0.5), tg(b, 0.8)) for b in (0.0, 2.0, 0.5)] for a in (-1.0, 1.0)]
    np.testing.assert_allclose(pairs.log_value, ref, atol=1e-6)


def test_mixture_overlap_and_posterior():
    P = ai.mixture(ai.map(lambda m: tg(m, 0.5), ai.NamedArray(jnp.array([-1.0, 1.0]), ("component",))),
                   weights=jnp.array([0.3, 0.7]))
    Q = ai.mixture(ai.map(lambda m: tg(m, 0.8), ai.NamedArray(jnp.array([0.0, 2.0, 0.5]), ("component",))),
                   weights=jnp.array([0.2, 0.5, 0.3]))
    rule = ai.MixtureOverlap(component_rule=TruncatedGaussianOverlap())
    m = ai.marginalize(ai.log_density(P), over=Q, rule=rule)
    xs = jnp.linspace(-2.0, 3.0, 100_001)
    grid = ai.NamedArray(xs[:, None], ("x",))
    num = jnp.trapezoid(jnp.exp(P.logpdf(grid) + Q.logpdf(grid)), xs)
    np.testing.assert_allclose(m.log_value, jnp.log(num), atol=1e-8)
    post_mass = jnp.trapezoid(jnp.exp(m.posterior.logpdf(grid)), xs)
    np.testing.assert_allclose(post_mass, 1.0, atol=1e-8)
    # A pair with disjoint supports contributes nothing; the total stays finite.
    R = ai.mixture([tg(0.0, 0.5, -2.0, -1.0), tg(1.0, 0.5, 1.5, 3.0)], weights=jnp.array([0.5, 0.5]))
    S = ai.mixture([tg(2.0, 0.5, 2.0, 3.0)], weights=jnp.array([1.0]))
    out = ai.log_overlap(R, S, rule=rule)
    np.testing.assert_allclose(out, jnp.log(0.5) + numeric_overlap(R.components[1], S.components[0]), atol=1e-6)


def test_overlap_gradient():
    q = tg(0.5, 0.5, 0.0, 3.0)
    f = lambda m: ai.log_overlap(tg(m, 1.0, -1.0, 2.0), q, rule=TruncatedGaussianOverlap())  # noqa: E731
    g = jax.grad(f)(0.2)
    fd = (f(0.2 + 1e-5) - f(0.2 - 1e-5)) / 2e-5
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def test_hybrid_discrete_and_gaussian_integral():
    """Nested integration: mass nodes outside, the analytic Gaussian rule inside."""
    @parameter_dataclass
    class M:
        m: float

    outer = ai.DiscreteMeasure.from_samples(M(m=jnp.array([1.0, 2.0, 3.0]), batch_axes=("node",)), ("node",))

    def inner(mass):
        kernel = ai.Gaussian(Amp(a=mass.m, b=jnp.asarray(0.0)), jnp.eye(2))
        return ai.log_integrate(lambda t: norm.logpdf(0.7, t.a + 2 * t.b, 0.3),
                                over=kernel, rule=ai.GaussianQuadratic())

    out = outer.log_integrate(inner)
    ref = logsumexp(jnp.array([norm.logpdf(0.7, m, jnp.sqrt(5.09)) for m in (1.0, 2.0, 3.0)])) - jnp.log(3.0)
    np.testing.assert_allclose(out, ref, rtol=1e-10)


def test_gaussian_distribution_matches_numpyro():
    cov = jnp.array([[2.0, 0.3], [0.3, 0.5]])
    g = ai.Gaussian(mean=jnp.array([1.0, -1.0]), scale_tril=jnp.linalg.cholesky(cov))
    x = jnp.array([0.4, 0.2])
    np.testing.assert_allclose(g.logpdf_single(x),
                               dist.MultivariateNormal(jnp.array([1.0, -1.0]), cov).log_prob(x),
                               rtol=1e-10)
    assert g.unit_dim == 2
    np.testing.assert_allclose(g.covariance, cov, rtol=1e-10)


def test_named_contractions():
    Z = ai.NamedArray(jax.random.normal(jax.random.key(0), (2, 5, 3)), ("event", "mass_node", "k"))
    F = ai.NamedArray(jax.random.normal(jax.random.key(1), (2, 3, 4)), ("event", "k", "pop"))
    H = ai.contract(Z, F, over="k")
    assert H.axes == ("event", "mass_node", "pop")
    np.testing.assert_allclose(H, jnp.einsum("emk,ekp->emp", Z.values, F.values), rtol=1e-10)
    big = ai.NamedArray(Z.values * 400.0, Z.axes)
    L = ai.log_contract(big, F, over="k")
    ref = logsumexp(big.values[..., None] + F.values[:, None], axis=2)
    np.testing.assert_allclose(L, ref, rtol=1e-10)
    empty = ai.NamedArray(jnp.full((2, 3), -jnp.inf), ("event", "k"))
    out = ai.log_contract(empty, ai.NamedArray(jnp.zeros(3), ("k",)), over="k")
    assert np.all(out.values == -jnp.inf)


def test_marginal_and_rule_displays():
    m = ai.marginalize(lambda t: Linear().logpdf_single(Obs(y=0.7), t), over=PRIOR,
                       rule=ai.GaussianQuadratic())
    assert m.describe().category == "Marginal"
    d = ai.GaussianQuadratic().describe()
    assert d.category == "Marginalization rule"
    assert ai.log_density(PRIOR)(Amp(a=1.0, b=-1.0)) == PRIOR.logpdf(Amp(a=1.0, b=-1.0))
