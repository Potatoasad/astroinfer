"""TGMM fits as catalog measures, with a stand-in for the fitted mixture (no Julia)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astroinfer import (
    Catalog,
    DiscreteMeasure,
    MixtureOverlap,
    NamedArray,
    PosteriorData,
    log_overlap,
    mixture,
    parameter_dataclass,
)
from astroinfer.representations import measure_info
from astroinfer_tgmm import (
    TGMMConfig,
    TGMMFit,
    TGMMFitter,
    TGMMNode,
    TruncatedGaussian,
    TruncatedGaussianOverlap,
)
from scipy.stats import truncnorm

jax.config.update("jax_enable_x64", True)

RULE = TruncatedGaussianOverlap()


@parameter_dataclass
class Params:
    m: float
    chi: float


@parameter_dataclass
class Mass:
    m: float


@parameter_dataclass
class Spin:
    chi: float


class FakeGMM:
    """The attributes of a fitted ``tgm.TGMM`` that the export reads."""

    def __init__(self, weights, chi_mean, chi_sigma, seed=0):
        K = len(weights)
        self.weights = np.asarray(weights)
        self.means = np.stack([np.full(K, 30.0), chi_mean], -1)
        self.std_deviations = np.stack([np.full(K, 10.0), chi_sigma], -1)
        self.covariances = np.stack([np.diag(s ** 2) for s in self.std_deviations])
        self.lower, self.upper = np.array([10.0, 0.0]), np.array([50.0, 1.0])
        self.domain_cols = self.image_cols = ["m", "chi"]
        self.seed = seed

    def data_product(self, analytic_columns, sampled_columns, N, seed):
        rng = np.random.default_rng(self.seed + seed)
        K = len(self.weights)
        out = {"weights": self.weights}
        if sampled_columns:
            out["m"] = rng.uniform(10.0, 50.0, (K, N))
            out["prior"] = np.full((K, N), 1 / 40.0)
        return out


def make_posterior(n=400, chi_prior=None):
    rng = np.random.default_rng(1)
    m, chi = rng.uniform(10, 50, n), rng.uniform(0, 1, n)
    lp_chi = np.zeros(n) if chi_prior is None else np.log(chi_prior(chi))
    return PosteriorData(theta=Params(m=m, chi=chi),
                         sample_stats={"log_prior[m]": np.full(n, -np.log(40.0)), "log_prior[chi]": lp_chi,
                                       "prior": np.exp(lp_chi) / 40.0})


def config(**kw):
    base = dict(columns=["m", "chi"], K=2, limits={"m": (10, 50), "chi": (0, 1)},
                analytic_columns=["chi"], sampled_columns=["m"], N=30)
    return TGMMConfig(**{**base, **kw})


def make_fit(K=2, seed=0, **kw):
    rng = np.random.default_rng(seed)
    gmm = FakeGMM(rng.dirichlet(np.ones(K)), rng.uniform(0.2, 0.8, K), rng.uniform(0.1, 0.3, K), seed)
    return TGMMFit(gmm, config(K=K, **kw), fit_key=f"k{seed}")


def pop_spin(m):
    """The population's spin law at mass m (one coordinate, truncated to [0, 1])."""
    return TruncatedGaussian(jnp.atleast_1d(0.2 + 0.01 * (m - 10.0)), jnp.array([0.2]), jnp.zeros(1), jnp.ones(1))


def log_pop(node):
    log_mass = -jnp.log(40.0)
    return log_mass + log_overlap(node.analytic, pop_spin(node.sampled.m), rule=RULE)


def reference(fit, N, seed=0):
    """Σ_k w_k (1/N) Σ_i p(m_ki) / π(m_ki) ∫ TN_k(χ) p(χ | m_ki) dχ by Gauss-Legendre."""
    t, w = np.polynomial.legendre.leggauss(400)
    chi, wq = 0.5 * t + 0.5, 0.5 * w
    gmm = fit.gmm
    dp = gmm.data_product(["chi"], ["m"], N, seed)
    total = 0.0
    for k, wk in enumerate(gmm.weights):
        mu, s = gmm.means[k, 1], gmm.std_deviations[k, 1]
        tk = truncnorm.pdf(chi, -mu / s, (1 - mu) / s, loc=mu, scale=s)
        for mi, pi in zip(dp["m"][k], dp["prior"][k]):
            pm = 0.2 + 0.01 * (mi - 10.0)
            tp = truncnorm.pdf(chi, -pm / 0.2, (1 - pm) / 0.2, loc=pm, scale=0.2)
            total += wk / N * (1 / 40.0) / pi * np.sum(wq * tk * tp)
    return np.log(total)


def test_hybrid_likelihood_matches_quadrature():
    fit = make_fit(K=3)
    mu = fit.measure_single(make_posterior(), target="likelihood", N=30, sampled_type=Mass)
    assert isinstance(mu, DiscreteMeasure) and isinstance(mu.points, TGMMNode)
    assert mu.integration_axes == ("component", "pe_node") and mu.batch_axes == ()
    assert not mu.normalized
    assert measure_info(mu) == {"representation": "tgmm", "target": "likelihood", "columns": ("chi", "m"),
                                "analytic_columns": ("chi",), "normalization": "relative"}
    np.testing.assert_allclose(float(mu.log_integrate(log_pop)), reference(fit, 30), rtol=1e-9)


def test_posterior_target_is_normalized():
    fit = make_fit(K=2)
    mu = fit.measure_single(make_posterior(), target="posterior", N=30, sampled_type=Mass)
    assert mu.normalized
    np.testing.assert_allclose(float(mu.log_mass), 0.0, atol=1e-12)
    # the posterior mean of m from the draws
    dp = fit.gmm.data_product(["chi"], ["m"], 30, 0)
    np.testing.assert_allclose(float(mu.integrate(lambda node: node.sampled.m)),
                               np.sum(fit.gmm.weights[:, None] * dp["m"]) / 30, rtol=1e-12)


def test_analytic_only_is_a_mixture_overlap():
    fit = make_fit(K=3, columns=["chi"], limits={"chi": (0, 1)}, sampled_columns=[])
    fit.gmm.means, fit.gmm.std_deviations = fit.gmm.means[:, 1:], fit.gmm.std_deviations[:, 1:]
    fit.gmm.lower, fit.gmm.upper, fit.gmm.domain_cols = fit.gmm.lower[1:], fit.gmm.upper[1:], ["chi"]
    post = make_posterior()
    mu = fit.measure_single(post, target="likelihood", analytic_columns=["chi"])
    assert mu.integration_axes == ("component",) and mu.points.sampled is None
    pop = pop_spin(30.0)
    got = mu.log_integrate(lambda node: log_overlap(node.analytic, pop, rule=RULE))
    kernels = TruncatedGaussian(NamedArray(jnp.asarray(fit.gmm.means), ("component",)),
                                NamedArray(jnp.asarray(fit.gmm.std_deviations), ("component",)),
                                jnp.zeros(1), jnp.ones(1))
    direct = log_overlap(mixture(kernels, weights=jnp.asarray(fit.gmm.weights)), pop, rule=MixtureOverlap(RULE))
    np.testing.assert_allclose(float(got), float(direct), rtol=1e-12)    # the χ prior is 1 on [0, 1]
    typed = fit.measure_single(post, target="posterior", analytic_columns=["chi"], analytic_type=Spin)
    assert typed.points.analytic.output_type is Spin


def test_catalog_measure_pads_components_across_events():
    post = make_posterior()
    cat = Catalog({"a": post, "b": post}, raw=["m", "chi"])
    cat.register_representation("tgmm", TGMMFitter(config()))
    fits = {"a": make_fit(K=2, seed=0), "b": make_fit(K=3, seed=1)}
    for name, fit in fits.items():
        cat.add_representation(name, "tgmm", fit)
    events = cat.measure(representation="tgmm", target="likelihood", allow_stale=True,
                         sampled_type=Mass)
    assert events.batch_axes == ("event",)
    assert events.integration_layout.sizes == {"component": 3, "pe_node": 30}
    assert measure_info(events)["events"] == ("a", "b")
    got = events.log_integrate(log_pop)
    assert got.axes == ("event",)
    for j, name in enumerate(("a", "b")):
        single = fits[name].measure_single(post, target="likelihood", N=30,
                                           seed=_event_seed(cat, name), sampled_type=Mass)
        np.testing.assert_allclose(float(got.values[j]), float(single.log_integrate(log_pop)), rtol=1e-10)
    g = jax.grad(lambda s: events.log_integrate(
        lambda node: log_overlap(node.analytic, TruncatedGaussian(jnp.atleast_1d(s), jnp.array([0.2]),
                                                                  jnp.zeros(1), jnp.ones(1)), rule=RULE)).sum())(0.4)
    assert np.isfinite(float(g))


def _event_seed(cat, name):
    from astroinfer.catalog import event_seed

    return event_seed(cat.seed, name)


@pytest.mark.parametrize("changes, match", [
    (dict(cov="full"), "shares a covariance block"),
    (dict(cov="full", block_structure=[0, 1]), None),
    (dict(sampled_columns=[]), "neither analytic nor sampled"),
])
def test_export_checks(changes, match):
    fit = make_fit(K=2, **changes)
    cfg = fit.config
    call = lambda: fit.measure_single(make_posterior(), target="likelihood",
                                      analytic_columns=cfg.analytic_columns, sampled_columns=cfg.sampled_columns,
                                      sampled_type=Mass)
    if match is None:
        call()
    else:
        with pytest.raises(ValueError, match=match):
            call()


def test_varying_analytic_prior_is_rejected():
    fit = make_fit(K=2)
    post = make_posterior(chi_prior=lambda chi: 2 * chi)
    with pytest.raises(ValueError, match="varies across the posterior draws"):
        fit.measure_single(post, target="likelihood", analytic_columns=["chi"], sampled_columns=["m"], sampled_type=Mass)
    fit.measure_single(post, target="posterior", analytic_columns=["chi"], sampled_columns=["m"],
                       sampled_type=Mass)
