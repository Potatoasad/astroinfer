"""astroinfer.sample, factor and infer, and the NumPyro runner."""
import importlib.util
from contextlib import ExitStack

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from astroinfer import (
    AxisError,
    ConditionalDistribution,
    Distribution,
    NamedArray,
    PosteriorData,
    parameter,
    parameter_dataclass,
)
from astroinfer.graph import Graph, model_graph
from astroinfer.inference.runner import RunResult, run_mcmc
from astroinfer.modeling import factor, infer, sample, unpack
from numpyro import handlers
from numpyro.distributions import constraints
from numpyro.infer import Predictive
from numpyro.infer.util import log_density, potential_energy

import astroinfer as ai

QUIET = {"summary": False, "mcmc_kwargs": {"progress_bar": False}}


@parameter_dataclass(latex="p")
class Point:
    a: float = parameter(support=constraints.positive)
    b: float = parameter(support=constraints.unit_interval)


class Correlated(Distribution):
    """a ~ Gamma(3, 1), b | a ~ Beta(1 + a, 2): one joint density."""

    output_type = Point

    def sample_single(self, key):
        k1, k2 = jax.random.split(key)
        a = dist.Gamma(3.0, 1.0).sample(k1)
        return Point(a=a, b=dist.Beta(1 + a, 2.0).sample(k2))

    def logpdf_single(self, x):
        return dist.Gamma(3.0, 1.0).log_prob(x.a) + dist.Beta(1 + x.a, 2.0).log_prob(x.b)


@parameter_dataclass
class Obs:
    y: float


@parameter_dataclass
class Loc:
    mu: float


class Noise(ConditionalDistribution):
    input_type = Loc
    output_type = Obs

    def sample_single(self, loc, key):
        return Obs(y=loc.mu + jax.random.normal(key))

    def logpdf_single(self, d, loc):
        return dist.Normal(loc.mu, 1.0).log_prob(d.y)


def joint_model():
    sample("p", Correlated())


def hand_model():
    a = numpyro.sample("a", dist.ImproperUniform(constraints.positive, (), ()))
    b = numpyro.sample("b", dist.ImproperUniform(constraints.unit_interval, (), ()))
    numpyro.factor("lp", dist.Gamma(3.0, 1.0).log_prob(a) + dist.Beta(1 + a, 2.0).log_prob(b))


def get_trace(model, *args, **kwargs):
    return handlers.trace(handlers.seed(model, rng_seed=0)).get_trace(*args, **kwargs)


def latent(tr):
    return [k for k, s in tr.items() if s["type"] == "sample" and not s["is_observed"]]


# ============================================================
# Sites
# ============================================================

def test_numpyro_distribution_passes_through():
    def model():
        return sample("x", dist.Normal(0.0, 1.0)), sample("y", dist.Normal(0.0, 1.0), obs=0.5)

    tr = get_trace(model)
    assert list(tr) == ["x", "y"]
    assert isinstance(tr["x"]["fn"], dist.Normal)
    assert tr["x"]["infer"]["astroinfer"] == {
        "root": "x", "path": None, "kind": "numpyro", "type": None,
    }
    assert tr["y"]["is_observed"] and tr["y"]["value"] == 0.5
    with handlers.seed(rng_seed=0):
        x, y = model()
    assert jnp.shape(x) == () and y == 0.5
    with pytest.raises(TypeError, match="no inputs"):
        with handlers.seed(rng_seed=0):
            sample("x", dist.Normal(0.0, 1.0), 1.0)


def test_typed_law_gives_one_numpyro_site_per_stochastic_field():
    @parameter_dataclass
    class Star:
        m: float
        v: jax.Array = parameter(index=("direction",))
        tag: float = 7.0

    law = Star.distribution(m=dist.LogNormal(0.0, 1.0), v=dist.Normal(jnp.zeros(3), 1.0))

    def model():
        return sample("star", law)

    tr = get_trace(model)
    assert latent(tr) == ["star.m", "star.v"]
    assert isinstance(tr["star.m"]["fn"], dist.LogNormal)
    assert tr["star.v"]["fn"].event_shape == (3,)
    assert tr["star.tag"]["type"] == "deterministic"
    assert tr["star.m"]["infer"]["astroinfer"]["kind"] == "leaf"
    with handlers.seed(rng_seed=0):
        star = model()
    assert isinstance(star, Star) and star.v.shape == (3,) and star.tag == 7.0
    value = {"star.m": jnp.array(0.4), "star.v": jnp.array([0.1, -0.2, 0.3])}
    expected = -(dist.LogNormal(0.0, 1.0).log_prob(jnp.exp(0.4)) + 0.4
                 + dist.Normal(0.0, 1.0).log_prob(value["star.v"]).sum())
    np.testing.assert_allclose(potential_energy(model, (), {}, value), expected, rtol=1e-6)


def test_named_batch_axes_become_plates():
    batched = Loc.distribution(mu=dist.Normal(jnp.arange(4.0), 1.0), batch_axes=("event",))

    def model():
        return sample("loc", batched)

    tr = get_trace(model)
    assert tr["event"]["type"] == "plate" and tr["loc.mu"]["fn"].batch_shape == (4,)
    assert [f.name for f in tr["loc.mu"]["cond_indep_stack"]] == ["event"]
    with handlers.seed(rng_seed=0):
        loc = model()
    assert loc.batch_axes == ("event",)

    # Inside a plate, an unnamed batch dimension is the plate at its position.
    def inside():
        with numpyro.plate("star", 4):
            return sample("loc", Loc.distribution(mu=dist.Normal(jnp.arange(4.0), 1.0)))

    with handlers.seed(rng_seed=0):
        assert inside().batch_axes == ("star",)


def test_conditional_factory_gives_field_sites_in_plates():
    kernel = ai.conditional(lambda loc: Obs.distribution(y=dist.Normal(loc.mu, 0.5)),
                            input_type=Loc, output_type=Obs)

    def model():
        mu = sample("mu", dist.Normal(0.0, 3.0))
        with numpyro.plate("events", 3):
            return sample("obs", kernel, Loc(mu=mu))

    tr = get_trace(model)
    assert latent(tr) == ["mu", "obs.y"] and isinstance(tr["obs.y"]["fn"], dist.Normal)
    params = {"mu": jnp.array(0.2), "obs.y": jnp.array([0.1, 0.5, -0.3])}
    expected = (dist.Normal(0.0, 3.0).log_prob(0.2)
                + dist.Normal(0.2, 0.5).log_prob(params["obs.y"]).sum())
    np.testing.assert_allclose(log_density(model, (), {}, params)[0], expected, rtol=1e-6)


def test_general_law_has_leaf_sites_and_a_factor():
    tr = get_trace(joint_model)
    assert latent(tr) == ["p.a", "p.b"]
    assert tr["p.a"]["fn"].support is constraints.positive
    assert tr["p.b"]["fn"].support is constraints.unit_interval
    assert tr["p.logpdf"]["is_observed"]
    meta = tr["p.a"]["infer"]["astroinfer"]
    assert meta["root"] == "p" and meta["path"] == "a" and meta["kind"] == "leaf"
    assert meta["type"] is Point

    with handlers.seed(rng_seed=0):
        p = sample("p", Correlated())
    assert isinstance(p, Point) and p.batch_shape == ()
    assert p.a > 0 and 0 < p.b < 1


def test_potential_energy_matches_hand_written_model():
    for z in [(0.3, -0.2), (1.5, 2.0), (-1.0, 0.0)]:
        joint = potential_energy(joint_model, (), {},
                                 {"p.a": jnp.array(z[0]), "p.b": jnp.array(z[1])})
        hand = potential_energy(hand_model, (), {}, {"a": jnp.array(z[0]), "b": jnp.array(z[1])})
        np.testing.assert_allclose(joint, hand, rtol=1e-6)


def test_potential_gradient_matches_direct_jax():
    def direct(z):
        a, b = jnp.exp(z[0]), jax.nn.sigmoid(z[1])
        log_jac = z[0] + jnp.log(b) + jnp.log1p(-b)
        return -(Correlated().logpdf_single(Point(a=a, b=b)) + log_jac)

    z = jnp.array([0.4, -0.7])
    grad = jax.grad(lambda z: potential_energy(joint_model, (), {},
                                               {"p.a": z[0], "p.b": z[1]}))(z)
    np.testing.assert_allclose(grad, jax.grad(direct)(z), rtol=1e-5)


def test_nuts_means_match_hand_written_model():
    settings = dict(seed=1, num_warmup=300, num_samples=1500, **QUIET)
    joint = run_mcmc(joint_model, **settings).sites
    hand = run_mcmc(hand_model, **settings).sites
    # E[a] = 3 exactly; b from a large direct sample.
    np.testing.assert_allclose(np.mean(joint["p.a"]), np.mean(hand["a"]), atol=0.35)
    np.testing.assert_allclose(np.mean(joint["p.b"]), np.mean(hand["b"]), atol=0.04)
    np.testing.assert_allclose(np.mean(joint["p.a"]), 3.0, atol=0.35)
    direct = Correlated().sample(key=0, N=100_000)
    np.testing.assert_allclose(np.mean(joint["p.b"]), np.mean(direct.b), atol=0.04)


def test_observed_site_in_plate():
    E = 4
    data = Obs(y=jnp.array([0.1, -0.5, 1.2, 0.3]))

    def shared(data):
        mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
        with numpyro.plate("events", E):
            out = sample("d", Noise(), Loc(mu=mu), obs=data)
        return out

    def per_event(data):
        with numpyro.plate("events", E):
            mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
            sample("d", Noise(), Loc(mu=mu), obs={"y": data.y})

    def by_hand(data):
        mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
        with numpyro.plate("events", E):
            numpyro.sample("d", dist.Normal(mu, 1.0), obs=data.y)

    def by_hand_per_event(data):
        with numpyro.plate("events", E):
            mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
            numpyro.sample("d", dist.Normal(mu, 1.0), obs=data.y)

    tr = get_trace(shared, data)
    assert tr["d"]["is_observed"] and jnp.shape(tr["d"]["fn"].log_factor) == (E,)
    assert tr["d"]["infer"]["astroinfer"]["kind"] == "observed"
    with handlers.seed(rng_seed=0):
        assert shared(data) is data

    for model, ref, mu in [
        (shared, by_hand, {"mu": jnp.array(0.4)}),
        (per_event, by_hand_per_event, {"mu": jnp.array([0.4, -1.0, 2.0, 0.0])}),
    ]:
        got = log_density(model, (data,), {}, mu)[0]
        np.testing.assert_allclose(got, log_density(ref, (data,), {}, mu)[0], rtol=1e-6)

    post = infer(per_event, data, seed=0, num_warmup=100, num_samples=100, **QUIET)
    assert post.parameter_names == ["mu"]
    assert post.theta.mu.shape == (1, 100, E)
    assert type(post.theta).field_specs()["mu"].index == ("events",)


def test_latent_general_site_in_plate():
    def model():
        with numpyro.plate("events", 3):
            return sample("p", Correlated())

    tr = get_trace(model)
    assert jnp.shape(tr["p.a"]["value"]) == (3,)
    with handlers.seed(rng_seed=0):
        p = model()
    assert isinstance(p, Point) and p.batch_axes == ("events",)

    draws = Predictive(model, num_samples=5)(jax.random.PRNGKey(0))
    assert draws["p.a"].shape == (5, 3)

    post = infer(model, seed=0, num_warmup=100, num_samples=50, **QUIET)
    assert post.parameter_names == ["p.a", "p.b"]
    assert post.theta.p.a.shape == (1, 50, 3)
    assert type(post.theta.p).field_specs()["a"].index == ("events",)
    assert type(post.theta.p).field_specs()["a"].support is constraints.positive


def test_bound_distribution_and_real_line_support():
    def model():
        return sample("d", Noise().condition(Loc(mu=2.0)))

    tr = get_trace(model)
    assert tr["d.y"]["fn"].support(jnp.array(-5.0))
    with handlers.seed(rng_seed=0):
        assert isinstance(model(), Obs)
    np.testing.assert_allclose(
        potential_energy(model, (), {}, {"d.y": jnp.array(0.5)}),
        -dist.Normal(2.0, 1.0).log_prob(0.5),
        rtol=1e-6,
    )
    # Binding the input at the site gives the same density.
    np.testing.assert_allclose(
        potential_energy(lambda: sample("d", Noise(), Loc(mu=2.0)), (), {}, {"d.y": jnp.array(0.5)}),
        -dist.Normal(2.0, 1.0).log_prob(0.5),
        rtol=1e-6,
    )


def test_factor():
    def model():
        x = sample("x", dist.Normal(0.0, 1.0))
        factor("extra", -0.5 * x**2)

    tr = get_trace(model)
    assert tr["extra"]["is_observed"]
    np.testing.assert_allclose(
        potential_energy(model, (), {}, {"x": jnp.array(1.5)}),
        -dist.Normal(0.0, 1.0).log_prob(1.5) + 0.5 * 1.5**2,
        rtol=1e-6,
    )


def test_predictive_draws_unpack_to_typed_objects():
    def model():
        p = sample("p", Correlated())
        sample("s", dist.Normal(p.a, 1.0))

    draws = Predictive(model, num_samples=200)(jax.random.PRNGKey(3))
    assert draws["p.a"].shape == (200,)
    values = unpack(model, draws)
    p = values["p"]
    assert isinstance(p, Point) and p.batch_shape == (200,)
    assert values["s"].shape == (200,)
    assert jnp.all(p.a > 0) and jnp.all((p.b > 0) & (p.b < 1))
    # The draws come from Correlated.sample_single, so b follows a.
    assert np.corrcoef(p.a, p.b)[0, 1] > 0.2


def test_latent_leaves_need_continuous_supports():
    @parameter_dataclass
    class Count:
        n: int

    class Poisson(Distribution):
        output_type = Count

        def sample_single(self, key):
            return Count(n=jax.random.poisson(key, 3.0))

        def logpdf_single(self, x):
            return dist.Poisson(3.0).log_prob(x.n)

    with handlers.seed(rng_seed=0), pytest.raises(TypeError, match="continuous"):
        sample("c", Poisson())

    def observed():
        sample("c", Poisson(), obs=Count(n=jnp.array([1, 4, 2])))

    np.testing.assert_allclose(
        log_density(observed, (), {}, {})[0],
        dist.Poisson(3.0).log_prob(jnp.array([1, 4, 2])).sum(),
        rtol=1e-6,
    )


def test_untyped_output_takes_a_support_attribute():
    class Vector(Distribution):
        def sample_single(self, key):
            return jnp.exp(jax.random.normal(key, (2,)))

        def logpdf_single(self, x):
            return dist.LogNormal(0.0, 1.0).log_prob(x).sum()

    class PositiveVector(Vector):
        support = constraints.positive

    with handlers.seed(rng_seed=0):
        x = sample("x", PositiveVector())
    assert jnp.shape(x) == (2,)
    # Undeclared supports are the real line.
    assert get_trace(lambda: sample("x", Vector()))["x"]["fn"].support.base_constraint \
        is constraints.real
    np.testing.assert_allclose(
        potential_energy(lambda: sample("x", PositiveVector()), (), {}, {"x": jnp.zeros(2)}),
        -2 * dist.LogNormal(0.0, 1.0).log_prob(1.0),
        rtol=1e-6,
    )


@parameter_dataclass
class Pair:
    point: Point
    c: float


class PairDistribution(Distribution):
    output_type = Pair

    def sample_single(self, key):
        k1, k2 = jax.random.split(key)
        return Pair(point=Correlated().sample_single(key=k1), c=jax.random.normal(k2))

    def logpdf_single(self, x):
        return Correlated().logpdf_single(x.point) + dist.Normal(0.0, 1.0).log_prob(x.c)


def test_nested_output_type_uses_nested_supports():
    def model():
        return sample("pair", PairDistribution())

    assert latent(get_trace(model)) == ["pair.point.a", "pair.point.b", "pair.c"]
    z = jnp.array([0.2, -0.3, 0.7])
    a, b = jnp.exp(z[0]), jax.nn.sigmoid(z[1])
    log_jac = z[0] + jnp.log(b) + jnp.log1p(-b)
    expected = -(Correlated().logpdf_single(Point(a=a, b=b)) + log_jac
                 + dist.Normal(0.0, 1.0).log_prob(z[2]))
    params = {"pair.point.a": z[0], "pair.point.b": z[1], "pair.c": z[2]}
    np.testing.assert_allclose(potential_energy(model, (), {}, params), expected, rtol=1e-5)

    post = infer(model, seed=0, num_warmup=50, num_samples=30, **QUIET)
    assert post.parameter_names == ["pair.point.a", "pair.point.b", "pair.c"]
    assert isinstance(post.theta.pair, Pair) and isinstance(post.theta.pair.point, Point)


@parameter_dataclass
class Bounded:
    a: float = parameter(support=constraints.positive)
    b: float = parameter(support=constraints.unit_interval)
    c: float


def test_structured_law_uses_the_supports_of_its_field_laws():
    class OwnSupport(Distribution):
        """A law over Point that declares a narrower support for a."""

        output_type = Point
        support = {"a": constraints.interval(1.0, 2.0)}

        def sample_single(self, key):
            return Point(a=1.5, b=0.5)

        def logpdf_single(self, x):
            return jnp.zeros(())

    @parameter_dataclass
    class Outer:
        inner: Point
        x: float

    flat = Bounded.distribution(a=dist.Uniform(2.0, 5.0), b=dist.Beta(2.0, 2.0), c=dist.Normal())
    nested = Outer.distribution(inner=OwnSupport(), x=dist.Exponential())
    tr = get_trace(lambda: (sample("f", flat), sample("n", nested)))
    a = tr["f.a"]["fn"].support
    assert isinstance(a, constraints.interval) and (float(a.lower_bound), float(a.upper_bound)) == (2.0, 5.0)
    assert isinstance(tr["f.b"]["fn"].support, constraints.interval)        # the Beta's unit interval
    assert tr["f.c"]["fn"].support is constraints.real
    a = tr["n.inner.a"]["fn"].support
    assert (float(a.lower_bound), float(a.upper_bound)) == (1.0, 2.0)
    assert tr["n.inner.b"]["fn"].support is constraints.unit_interval      # declared by Point
    assert tr["n.x"]["fn"].support is constraints.positive

    # NUTS starts inside the field laws' supports.
    post = infer(lambda: sample("f", flat), seed=0, num_warmup=50, num_samples=30, **QUIET)
    assert np.all((post.theta.f.a > 2.0) & (post.theta.f.a < 5.0))


def test_model_graph():
    def model():
        mu = sample("mu", dist.Normal(0.0, 3.0))
        with numpyro.plate("events", 3):
            sample("d", Noise(), Loc(mu=mu), obs=Obs(y=jnp.zeros(3)))
        sample("p", Correlated())

    g = model_graph(model)
    assert isinstance(g, Graph)
    assert {"mu", "d", "root:p"} <= set(g.nodes)
    assert g.nodes["d"].kind == "observed"
    assert ("mu", "d") in g.edges
    assert "plate:events" in g.groups
    expanded = model_graph(model, expand=True)
    assert {"p.a", "p.b"} <= set(expanded.nodes)
    assert "<svg" in g._repr_html_()


# ============================================================
# infer and the runner
# ============================================================

def test_infer_builds_posterior_with_nested_theta():
    y = jnp.array([0.4, 0.9, 1.3])

    def model(y):
        p = sample("p", Correlated())
        s = sample("s", dist.Normal(0.0, 1.0))
        numpyro.deterministic("ab", p.a * p.b)
        log_like = dist.Normal(p.b + s, 1.0).log_prob(y).sum()
        numpyro.deterministic("log_likelihood", log_like)
        numpyro.sample("y", dist.Normal(p.b + s, 1.0), obs=y)

    post = infer(
        model, y, seed=2, num_warmup=100, num_samples=80, num_chains=2,
        summary=False, mcmc_kwargs={"progress_bar": False, "chain_method": "sequential"},
    )
    assert isinstance(post, PosteriorData)
    assert post.sample_dims == ("chain", "draw") and post.batch_shape == (2, 80)
    assert isinstance(post.theta.p, Point)
    assert post.parameter_names == ["p.a", "p.b", "s"]
    assert list(post.extras) == ["ab"]
    np.testing.assert_allclose(post.extras["ab"], post.theta.p.a * post.theta.p.b, rtol=1e-5)
    assert {"log_likelihood", "potential_energy", "diverging"} <= set(post.sample_stats)
    assert "y" not in post.extras and "y" not in post.parameter_names
    run = post.metadata["run"]
    assert isinstance(run, RunResult) and run.seed == 2
    np.testing.assert_array_equal(run.sites["s"], post.theta.s)


def test_run_mcmc_matches_gravpop_sampler():
    gp = pytest.importorskip("gravpop")
    y = jnp.array([0.3, 1.2, -0.4, 0.8, 2.0])

    class Likelihood:
        def logpdf(self, x):
            return dist.Normal(x["mu"], x["sigma"]).log_prob(y).sum()

    priors = {"mu": dist.Normal(0.0, 5.0), "sigma": dist.HalfNormal(2.0)}
    settings = dict(num_warmup=150, num_samples=100, target_accept_prob=0.8, max_tree_depth=5)
    sampler = gp.Sampler(priors=priors, likelihood=Likelihood(), seed=7, summary=False, **settings)
    sampler.sample()

    model = gp.Sampler(priors=priors, likelihood=Likelihood()).model
    run = run_mcmc(model, seed=7, **settings, **QUIET)
    assert run.sample_dims == ("chain", "draw")
    expected = sampler.get_samples(group_by_chain=True)
    assert set(run.sites) == set(expected) == {"mu", "sigma", "log_likelihood"}
    for name, value in run.sites.items():
        np.testing.assert_array_equal(value, expected[name])
    stats = sampler.get_sample_stats(group_by_chain=True)
    assert set(run.sample_stats) == set(stats)
    for name, value in run.sample_stats.items():
        np.testing.assert_array_equal(value, stats[name])
    np.testing.assert_array_equal(run.get_samples()["mu"], sampler.get_samples()["mu"])


@pytest.mark.skipif(importlib.util.find_spec("jaxns") is None, reason="needs jaxns")
def test_nested_sampling():
    def model():
        sample("p", Correlated())

    run = run_mcmc(model, method="nested", seed=0, num_samples=200, summary=False)
    assert run.sample_dims == ("draw",) and run.sites["p.a"].shape == (200,)
    post = infer(model, method="nested", seed=0, num_samples=200, summary=False)
    assert post.sample_dims == ("draw",) and isinstance(post.theta.p, Point)


def test_infer_accepts_non_array_model_arguments_and_fixed_fields_in_plates():
    @parameter_dataclass
    class Pt:
        a: float
        b: float

    prior = Pt.distribution(a=dist.Normal(0.0, 1.0), b=2.0)

    class Scale:  # a plain object, not an array pytree
        value = 0.5

    def model(n, scale):
        with numpyro.plate("items", n):
            pt = sample("pt", prior)
            numpyro.sample("y", dist.Normal(pt.field("a").values, scale.value), obs=jnp.zeros(n))

    post = infer(model, 3, Scale(), seed=0, num_warmup=50, num_samples=50, **QUIET)
    pt = post.theta.pt
    assert pt.a.shape == (1, 50, 3)
    assert pt.b.shape == (1, 50, 3)
    np.testing.assert_allclose(pt.b, 2.0)


def test_numpyro_site_value_is_named_by_its_plates():
    def model():
        with numpyro.plate("events", 3):
            return sample("x", dist.Normal(0.0, 1.0))

    with handlers.seed(rng_seed=0):
        x = model()
    assert isinstance(x, NamedArray) and x.axes == ("events",)


def test_mixture_as_a_latent_site():
    import numpyro
    from numpyro import handlers

    @ai.parameter_dataclass
    class SpinsM:
        chi: float = ai.parameter(support=dist.constraints.unit_interval)

    m = ai.mixture([SpinsM.distribution(chi=dist.Beta(2.0, 6.0)),
                    SpinsM.distribution(chi=dist.Beta(2.0, 3.0))], weights=jnp.array([0.3, 0.7]))
    with handlers.seed(rng_seed=0):
        s = ai.sample("s", m)
    assert 0.0 < float(s.chi) < 1.0

    def model():
        ai.sample("s", m)

    post = ai.infer(model, seed=0, num_warmup=200, num_samples=400, summary=False)
    chi = np.asarray(post.named_theta.s.chi).ravel()
    np.testing.assert_allclose(chi.mean(), 0.3 * 0.25 + 0.7 * 0.4, atol=0.03)


def test_general_law_with_constrained_fields_initializes_from_joint_draws():
    from numpyro.infer import init_to_sample

    @ai.parameter_dataclass
    class Orbit:
        period: float = ai.parameter(support=dist.constraints.positive)
        t0: float = ai.parameter(support=dist.constraints.positive)

    @ai.parameter_dataclass
    class Period:
        p: float

    law = ai.product(dist.Uniform(1.0, 3.0), lambda p: dist.Uniform(0.0, p),
                     combine=lambda p, t: Orbit(period=p, t0=t))

    class OrbitLaw(ai.Distribution):
        output_type = Orbit

        def sample_single(self, key):
            return law.sample_single(key=key)

        def logpdf_single(self, o):
            return (dist.Uniform(1.0, 3.0).log_prob(o.period)
                    + jnp.where((o.t0 > 0) & (o.t0 < o.period), -jnp.log(o.period), -jnp.inf))

    def model():
        ai.sample("orbit", OrbitLaw())

    post = ai.infer(model, seed=0, num_warmup=300, num_samples=500, summary=False,
                    sampler_kwargs={"init_strategy": init_to_sample})
    o = post.named_theta.orbit
    t0, period = np.asarray(o.t0).ravel(), np.asarray(o.period).ravel()
    assert np.all(t0 < period)
    np.testing.assert_allclose(np.mean(t0 / period), 0.5, atol=0.15)


def test_conditional_product_becomes_native_sites_with_dependent_support():
    jax.config.update("jax_enable_x64", True)

    @ai.parameter_dataclass
    class Masses:
        m1: float
        q: float

    law = ai.product(dist.Uniform(5.0, 80.0), lambda m1: dist.Uniform(5.0 / m1, 1.0), combine=Masses)

    def model():
        ai.sample("masses", law)

    tr = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace()
    assert {"masses.m1", "masses.q"} <= set(tr)
    post = ai.infer(model, seed=0, num_warmup=400, num_samples=800, summary=False)
    m = post.named_theta.masses
    m1, q = np.asarray(m.m1).ravel(), np.asarray(m.q).ravel()
    assert np.all((m1 > 5) & (m1 < 80)) and np.all(q * m1 > 5.0 - 1e-6) and np.all(q < 1)
    # p(m1) is uniform: the marginal mean of m1 is 42.5.
    np.testing.assert_allclose(m1.mean(), 42.5, atol=3.0)


def test_conditional_product_sites_in_a_plate():
    @ai.parameter_dataclass
    class Masses2:
        m1: float
        q: float

    def model():
        lo = numpyro.sample("lo", dist.Uniform(2.0, 6.0))
        law = ai.product(dist.Uniform(10.0, 50.0), lambda m1: dist.Uniform(lo / m1, 1.0), combine=Masses2)
        with numpyro.plate("event", 4):
            return ai.sample("masses", law)

    tr = numpyro.handlers.trace(numpyro.handlers.seed(model, 1)).get_trace()
    assert tr["masses.m1"]["value"].shape == (4,) and tr["masses.q"]["value"].shape == (4,)
    lo = tr["lo"]["value"]
    assert np.all(tr["masses.q"]["value"] * tr["masses.m1"]["value"] > lo - 1e-6)
    post = ai.infer(model, seed=0, num_warmup=200, num_samples=200, summary=False)
    m = post.named_theta.masses
    assert "event" in m.batch_axes


# ============================================================
# Observed sites align strictly with the site's batch axes
# ============================================================

@parameter_dataclass
class Obj:
    x: float


@parameter_dataclass
class Meas:
    y: float


NOISE = ai.conditional(lambda o: Meas.distribution(y=dist.Normal(o.x, 1.0)), input_type=Obj,
                       output_type=Meas)


def _named(axes, *shape):
    return NamedArray(jnp.arange(float(np.prod(shape))).reshape(shape) / 10, axes)


def _site_lp(tr):
    return tr["d"]["fn"].log_prob(tr["d"]["value"])


def _observe(theta, data, plates=(("planet", 167),)):
    def model():
        with ExitStack() as stack:
            for i, (p, n) in enumerate(plates):
                stack.enter_context(numpyro.plate(p, n, dim=-1 - i))
            sample("d", NOISE, theta, obs=data)

    return get_trace(model)


def test_observed_site_with_matching_axes():
    theta, data = Obj(x=_named(("planet",), 167)), Meas(y=_named(("planet",), 167) + 0.5)
    lp = _site_lp(_observe(theta, data))
    assert lp.shape == (167,)
    np.testing.assert_allclose(lp, dist.Normal(0.0, 1.0).log_prob(0.5), rtol=1e-6)


def test_observed_site_rejects_an_implicit_cartesian_product():
    theta, data = Obj(x=_named(("planet",), 167)), Meas(y=_named(("system",), 167))
    with pytest.raises(AxisError, match="implicit Cartesian product") as err:
        _observe(theta, data)
    msg = str(err.value)
    assert "Expected batch axes: ('planet',)" in msg and "Observed batch axes: ('system',)" in msg
    assert "27,889 likelihood terms instead of 167" in msg


def test_observed_site_rejects_one_observation_reused_across_a_batch():
    theta, data = Obj(x=_named(("planet",), 167)), Meas(y=0.3)
    with pytest.raises(AxisError, match="reuse one observation across the batch axes"):
        _observe(theta, data)


def test_extra_observation_axes_need_their_own_plate():
    theta = Obj(x=_named(("star",), 4))
    data = Meas(y=_named(("star", "exposure"), 4, 3))
    with pytest.raises(AxisError, match="implicit Cartesian product"):
        _observe(theta, data, plates=(("star", 4),))
    tr = _observe(theta, data, plates=(("star", 4), ("exposure", 3)))
    assert _site_lp(tr).shape == (3, 4)


def test_one_law_observed_at_iid_data():
    data = Meas(y=_named(("draw",), 50))

    def model():
        sample("d", Meas.distribution(y=dist.Normal(0.0, 1.0)), obs=data)

    lp = _site_lp(get_trace(model))
    np.testing.assert_allclose(lp.sum(), dist.Normal(0.0, 1.0).log_prob(data.y).sum(), rtol=1e-6)


def test_numpyro_site_rejects_an_observation_axis_that_is_not_a_plate():
    def model(obs):
        with numpyro.plate("planet", 5):
            sample("d", dist.Normal(0.0, 1.0), obs=obs)

    get_trace(model, _named(("planet",), 5))
    get_trace(model, jnp.zeros(5))                       # positional: the plate's dimension
    with pytest.raises(AxisError, match="implicit Cartesian product"):
        get_trace(model, _named(("system",), 5))


# ============================================================
# iid collections as latent sites
# ============================================================

@parameter_dataclass
class Member:
    m: float = parameter(support=constraints.positive)
    v: jax.Array = parameter(index="xyz")


@parameter_dataclass
class Couple:
    members: Member = parameter(index="member")
    d: float


def test_iid_collection_as_a_latent_root_and_as_a_nested_field():
    member = Member.distribution(m=dist.LogNormal(1.0, 0.2), v=dist.Normal(jnp.zeros(3), 1.0))

    def model():
        with numpyro.plate("event", 4):
            sample("pair", member.iid(2))
            sample("couple", Couple.distribution(members=member.iid(2), d=dist.Normal(0.0, 1.0)))

    tr = get_trace(model)
    assert tr["pair.m"]["value"].shape == (4, 2) and tr["pair.v"]["value"].shape == (4, 2, 3)
    assert tr["couple.members.m"]["fn"].support.base_constraint is constraints.positive
    # The factor is the iid log density: the members' log densities summed.
    lp = tr["pair.logpdf"]["fn"].log_prob(tr["pair.logpdf"]["value"])
    expected = (dist.LogNormal(1.0, 0.2).log_prob(tr["pair.m"]["value"]).sum(-1)
                + dist.Normal(0.0, 1.0).log_prob(tr["pair.v"]["value"]).sum((-1, -2)))
    np.testing.assert_allclose(lp, expected, rtol=1e-6)

    post = infer(model, seed=0, num_warmup=50, num_samples=20, **QUIET)
    assert post.theta.pair.m.shape == (1, 20, 4, 2) and post.theta.pair.v.shape == (1, 20, 4, 2, 3)
    assert type(post.theta.pair).field_specs()["m"].index == ("event", "member")
    assert post.theta.couple.members.v.shape == (1, 20, 4, 2, 3)
    # The named view rebuilds the collection, so it can be passed back to the law.
    named = post.named_theta.couple
    assert named.batch_axes == ("chain", "draw", "event") and named.members.m.shape == (1, 20, 4, 2)
    law = Couple.distribution(members=member.iid(2), d=dist.Normal(0.0, 1.0))
    assert law.logpdf(named).axes == ("chain", "draw", "event")
