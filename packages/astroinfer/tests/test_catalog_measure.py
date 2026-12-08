"""Mathematical exports from catalogs and fits: core DiscreteMeasure batches."""
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import Catalog, PosteriorData, RawSamples, parameter_dataclass
from astroinfer.representations import (
    BaseFit,
    BaseFitter,
    config_hash,
    measure_info,
    register,
)

jax.config.update("jax_enable_x64", True)


@parameter_dataclass
class Params:
    x: float
    y: float


def make_posterior(seed=0, n=500, log_evidence=None):
    rng = np.random.default_rng(seed)
    x = rng.normal(seed, 1.0, n)
    y = rng.uniform(0, 1, n)
    lpx = np.full(n, -np.log(10.0))
    lpy = np.zeros(n)
    meta = {"event_name": f"ev{seed}"}
    if log_evidence is not None:
        meta["log_evidence"] = log_evidence
    return PosteriorData(
        theta=Params(x=x, y=y),
        sample_stats={"log_prior[x]": lpx, "log_prior[y]": lpy, "prior": np.exp(lpx + lpy)},
        metadata=meta,
    )


@pytest.fixture
def catalog():
    return Catalog({f"ev{i}": make_posterior(i) for i in range(3)},
                   raw=RawSamples(columns=["x", "y"], N=200))


def test_raw_posterior_and_likelihood_measures(catalog):
    fit = catalog.get_fit("ev1", "raw")
    post = fit.measure_single(catalog["ev1"], target="posterior", N=500)
    assert post.normalized and post.integration_axes == ("pe_node",)
    np.testing.assert_allclose(post.integrate(lambda p: p.x),
                               np.mean(catalog["ev1"].theta.x), rtol=1e-10)
    lik = fit.measure_single(catalog["ev1"], target="likelihood", N=500)
    assert not lik.normalized and lik.batch_axes == ()
    np.testing.assert_allclose(lik.log_weights, np.log(10.0) - np.log(500.0), rtol=1e-10)
    assert measure_info(lik)["target"] == "likelihood"
    assert measure_info(lik)["normalization"] == "relative"
    assert measure_info(post)["normalization"] == "absolute"
    with pytest.raises(ValueError, match="does not export 'selection'"):
        fit.measure_single(catalog["ev1"], target="selection")


def test_absolute_normalization_with_evidence():
    cat = Catalog({"a": make_posterior(0, log_evidence=-3.5)}, raw=["x", "y"])
    fit = cat.get_fit("a", "raw")
    rel = fit.measure_single(cat["a"], target="likelihood", N=100)
    ab = fit.measure_single(cat["a"], target="likelihood", N=100, evidence=True)
    np.testing.assert_allclose(ab.log_mass - rel.log_mass, -3.5, rtol=1e-12)
    assert measure_info(ab)["normalization"] == "absolute"
    with pytest.raises(ValueError, match="log_evidence"):
        Catalog({"b": make_posterior(1)}, raw=["x", "y"]).get_fit("b", "raw").measure_single(
            None, target="likelihood", evidence=True)


def test_catalog_measure_is_a_batch_of_event_measures(catalog):
    events = catalog.measure(target="likelihood")
    assert isinstance(events, ai.DiscreteMeasure)
    assert events.batch_axes == ("event",)
    assert events.integration_axes == ("pe_node",)
    assert events.integration_layout.sizes == {"pe_node": 200}
    assert events.points.batch_axes == ("event", "pe_node")
    assert measure_info(events)["events"] == ("ev0", "ev1", "ev2")
    # Population recycling: log Z_e(L) = log mean_i p(x_i | L) / pi(x_i).
    product = catalog.dataproduct(N=200)
    x, prior = np.asarray(product["x"]), np.asarray(product["prior"])
    lz = events.log_integrate(lambda p: norm.logpdf(p.x, 1.0, 2.0))
    assert lz.axes == ("event",)
    ref = np.log(np.mean(norm.pdf(x, 1.0, 2.0) / prior, axis=1))
    np.testing.assert_allclose(lz.values, ref, rtol=1e-10)
    # The same with a batch of hyperparameters: named axes form every combination.
    width = ai.NamedArray(jnp.array([1.0, 2.0]), ("hyper",))
    lz = events.reweight(log_values=ai.map(
        lambda p, s: norm.logpdf(p.x, 1.0, s), events.points, width)).log_mass
    assert set(lz.axes) == {"event", "hyper"}
    lz = lz.transpose("event", "hyper")
    for k, s in enumerate((1.0, 2.0)):
        ref = np.log(np.mean(norm.pdf(x, 1.0, s) / prior, axis=1))
        np.testing.assert_allclose(lz.values[:, k], ref, rtol=1e-10)


def test_catalog_likelihood_is_differentiable_in_hyperparameters(catalog):
    events = catalog.measure(target="likelihood", N=50)

    def total(mu):
        return events.log_integrate(lambda p: norm.logpdf(p.x, mu, 1.5)).sum("event")

    g = jax.grad(total)(0.7)
    eps = 1e-5
    fd = (total(0.7 + eps) - total(0.7 - eps)) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def test_exports_are_reproducible_and_n_is_an_export_setting(catalog):
    a = catalog.measure(target="posterior", N=50)
    b = catalog.measure(target="posterior", N=50)
    np.testing.assert_array_equal(a.points.x, b.points.x)
    c = catalog.measure(target="posterior", N=80)
    assert c.integration_layout.sizes == {"pe_node": 80}


def test_ragged_events_are_padded_with_zero_weights():
    cat = Catalog({"a": make_posterior(0, n=30), "b": make_posterior(1, n=50)}, raw=["x", "y"])
    fits = [cat.get_fit(e, "raw").measure_single(cat[e], target="posterior") for e in ("a", "b")]
    stacked = type(cat.get_fit("a", "raw")).stack_measures(fits)
    assert stacked.integration_layout.sizes == {"pe_node": 50}
    np.testing.assert_allclose(stacked.log_mass, 0.0, atol=1e-12)
    np.testing.assert_allclose(stacked.integrate(lambda p: p.x),
                               [np.mean(cat["a"].theta.x), np.mean(cat["b"].theta.x)], rtol=1e-10)
    assert np.all(np.isfinite(stacked.points.x))
    nonzero = np.isfinite(np.asarray(stacked.log_weights.transpose("event", "pe_node")))
    assert nonzero.sum(axis=1).tolist() == [30, 50]
    # Padded points have zero weight and finite placeholder values, so a
    # gradient through an integrand that is undefined off the support stays finite.
    g = jax.grad(lambda s: stacked.integrate(lambda p: jnp.log(p.y + s)).sum("event"))(1.0)
    assert np.isfinite(g)


def test_ragged_padding_rejects_differently_named_axes():
    cat = Catalog({"a": make_posterior(0, n=30), "b": make_posterior(1, n=50)}, raw=["x", "y"])
    fa = cat.get_fit("a", "raw").measure_single(cat["a"], target="posterior")
    fb = cat.get_fit("b", "raw").measure_single(cat["b"], target="posterior", axis="other")
    with pytest.raises(ValueError, match="same names"):
        type(cat.get_fit("a", "raw")).stack_measures([fa, fb])


class GaussFit(BaseFit):
    targets = ("posterior",)

    def __init__(self, mean, sd, fit_key):
        self.mean, self.sd, self._key = float(mean), float(sd), fit_key

    @property
    def fit_key(self):
        return self._key

    def dataproduct(self, *, N, seed, inflate=1.0):
        return {"mean": np.array(self.mean), "sd": np.array(self.sd * inflate)}

    def measure_single(self, source, *, target, N=None, seed=0, inflate=1.0, **options):
        if target not in self.targets:
            return super().measure_single(source, target=target)
        return ai.Gaussian(jnp.array([self.mean]), jnp.array([[self.sd * inflate]]))

    def save(self, directory):
        (directory / "fit.txt").write_text(f"{self.mean} {self.sd} {self._key}")

    @classmethod
    def load(cls, directory, ctx):
        m, s, k = (directory / "fit.txt").read_text().split()
        return cls(m, s, k)


@register
@dataclass
class GaussFitter(BaseFitter):
    kind: ClassVar[str] = "gauss_measure_test"
    fit_type: ClassVar[type] = GaussFit
    shrink: float = 1.0
    inflate: float = 1.0  # export setting only

    def fit_key(self, eventname, source_key):
        return config_hash({"shrink": self.shrink, "source": source_key})

    def fit(self, posterior, *, eventname, source_key):
        x = np.asarray(posterior.theta.x)
        return GaussFit(x.mean() * self.shrink, x.std(), self.fit_key(eventname, source_key))

    def dataproduct_options(self, eventname):
        return {"inflate": self.inflate}

    def to_dict(self):
        return {"shrink": self.shrink, "inflate": self.inflate}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def test_fitted_representation_exports_and_staleness(catalog, tmp_path):
    catalog.register_representation("g", GaussFitter())
    catalog.fit("g")
    events = catalog.measure(representation="g", target="posterior")
    assert isinstance(events, ai.Gaussian) and events.batch_axes == ("event",)
    np.testing.assert_allclose(events.mean[:, 0], [np.mean(catalog[e].theta.x) for e in catalog.eventnames])
    # An export setting changes the export, not the fits.
    catalog.register_representation("g", GaussFitter(inflate=2.0), overwrite=True)
    assert catalog.stale("g") == []
    wider = catalog.measure(representation="g", target="posterior")
    np.testing.assert_allclose(wider.scale_tril, 2 * events.scale_tril)
    # A fit setting makes the fits stale, and stale fits are not exported.
    catalog.register_representation("g", GaussFitter(shrink=0.5), overwrite=True)
    assert catalog.stale("g") == catalog.eventnames
    with pytest.raises(ValueError, match="stale"):
        catalog.measure(representation="g", target="posterior")
    with pytest.raises(ValueError, match="does not export 'likelihood'"):
        catalog.measure(representation="g", target="likelihood", allow_stale=True)
    # Save and load give equal exports.
    catalog.register_representation("g", GaussFitter(), overwrite=True)
    catalog.save(tmp_path / "cat")
    loaded = Catalog.load(tmp_path / "cat", types=[Params])
    again = loaded.measure(representation="g", target="posterior")
    np.testing.assert_allclose(again.mean, events.mean)
    raw_a = catalog.measure(target="likelihood")
    raw_b = loaded.measure(target="likelihood")
    np.testing.assert_allclose(raw_a.points.x, raw_b.points.x)
    np.testing.assert_allclose(raw_a.log_weights.values, raw_b.log_weights.values)
