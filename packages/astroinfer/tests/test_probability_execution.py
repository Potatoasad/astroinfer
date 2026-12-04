"""Phase 2: distributions as pytrees on the shared named-axis engine.

Every distribution below is written for ONE value and ONE set of
conditions; the tests change only the layouts of the inputs.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

import astroinfer as ai
from astroinfer import AxisError, NamedArray


@ai.parameter_dataclass
class Hyper:
    mu: float
    sigma: float


@ai.parameter_dataclass
class Obs:
    x_hat: float


@ai.parameter_dataclass
class Theta:
    x: float


@ai.parameter_dataclass
class Mass:
    m: float


@ai.parameter_dataclass
class Spin:
    s: float


@ai.parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


class Population(ai.ConditionalDistribution):
    parameter_type = Hyper
    data_type = Theta

    def sample_single(self, L, key):
        """Given ONE hyperparameter and ONE key, draw ONE theta."""
        return Theta(x=L.mu + L.sigma * jax.random.normal(key))

    def logpdf_single(self, theta, L):
        """Given ONE theta and ONE hyperparameter, return ONE log density."""
        return dist.Normal(L.mu, L.sigma).log_prob(theta.x)


@dataclass(eq=False)
class EventProposal(ai.ConditionalDistribution):
    width: float = 0.5
    parameter_type = {"d": Obs, "L": Hyper}
    data_type = Theta

    def sample_single(self, d, L, *, key):
        """Given ONE observation, ONE hyperparameter and ONE key, propose ONE theta."""
        centre = 0.5 * (d.x_hat + L.mu)
        return Theta(x=centre + self.width * jax.random.normal(key))

    def logpdf_single(self, theta, d, L):
        """Given ONE theta, ONE observation and ONE hyperparameter, ONE log density."""
        return dist.Normal(0.5 * (d.x_hat + L.mu), self.width).log_prob(theta.x)


@dataclass(eq=False)
class SpinGivenMass(ai.ConditionalDistribution):
    parameter_type = {"mass": Mass, "L": Hyper}
    data_type = Spin

    def sample_single(self, mass, L, *, key):
        return Spin(s=0.1 * mass.m + L.sigma * jax.random.normal(key))

    def logpdf_single(self, spin, mass, L):
        return dist.Normal(0.1 * mass.m, L.sigma).log_prob(spin.s)


@dataclass(eq=False)
class Gaussian(ai.ConditionalDistribution):
    mean: jnp.ndarray = None
    scale: jnp.ndarray = None
    label: str = "g"
    data_type = Theta

    def sample_single(self, key):
        return Theta(x=self.mean + self.scale * jax.random.normal(key))

    def logpdf_single(self, theta):
        return dist.Normal(self.mean, self.scale).log_prob(theta.x)


def events(E=4):
    return Obs(x_hat=jnp.linspace(-1.0, 1.0, E), batch_axes=("event",))


def hypers(H=3):
    return Hyper(mu=jnp.linspace(0.0, 1.0, H), sigma=jnp.full(H, 1.5), batch_axes=("hyper",))


# ============================================================
# Pytrees
# ============================================================

def test_distribution_is_a_pytree_with_static_configuration():
    g = Gaussian(mean=jnp.array(1.0), scale=jnp.array(2.0), label="a")
    leaves, treedef = jax.tree_util.tree_flatten(g)
    assert len(leaves) == 2
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(back, Gaussian) and back.label == "a"
    # Python numbers are configuration, not leaves.
    assert jax.tree_util.tree_leaves(EventProposal(width=0.5)) == []


def test_distribution_as_jit_argument_does_not_recompile():
    traces = []

    @jax.jit
    def f(g, x):
        traces.append(1)
        return g.logpdf(Theta(x=x))

    f(Gaussian(mean=jnp.array(0.0), scale=jnp.array(1.0)), 0.3)
    f(Gaussian(mean=jnp.array(2.0), scale=jnp.array(3.0)), 0.3)
    assert len(traces) == 1


def test_grad_with_respect_to_distribution_parameters():
    g = Gaussian(mean=jnp.array(0.5), scale=jnp.array(1.0))
    grad = jax.grad(lambda g: g.logpdf(Theta(x=2.0)))(g)
    np.testing.assert_allclose(grad.mean, 1.5, rtol=1e-6)


# ============================================================
# Conditioning
# ============================================================

def test_conditioning_is_pure_and_equivalent():
    calls = []

    class Counting(Population):
        def sample_single(self, L, key):
            calls.append(1)
            return super().sample_single(L, key)

        def logpdf_single(self, theta, L):
            calls.append(1)
            return super().logpdf_single(theta, L)

    pop = Counting()
    L = hypers()
    bound = pop.condition(L)
    bound._repr_html_()
    assert calls == []
    theta = Theta(x=jnp.array([0.0, 1.0]), batch_axes=("draw",))
    a = pop.logpdf(theta, L)
    b = bound.logpdf(theta)
    assert a.axes == b.axes == ("draw", "hyper")
    np.testing.assert_allclose(a.values, b.values)


def test_partial_conditioning_keeps_free_condition():
    model = SpinGivenMass()
    L = Hyper(mu=0.0, sigma=0.3)
    partial = model.condition(L=L)
    assert partial._condition_schema().names == ("mass",)
    mass = Mass(m=jnp.array([10.0, 20.0]), batch_axes=("event",))
    spin = Spin(s=jnp.array([1.0, 2.5]), batch_axes=("event",))
    np.testing.assert_allclose(
        partial.logpdf(spin, mass=mass).values, model.logpdf(spin, mass=mass, L=L).values
    )
    draws = partial.sample(mass=mass, key=0, N=5, axis="draw")
    assert draws.batch_sizes == {"event": 2, "draw": 5}


def test_dynamic_bound_hyperparameters_under_jit():
    pop = Population()
    theta = Theta(x=jnp.linspace(-1, 1, 5), batch_axes=("draw",))
    traces = []

    @jax.jit
    def total(L):
        traces.append(1)
        return pop.condition(L).logpdf(theta).sum("draw").values

    for mu in (0.0, 0.5, 1.0):
        total(Hyper(mu=jnp.array(mu), sigma=jnp.array(1.0)))
    assert len(traces) == 1
    g = jax.grad(total)(Hyper(mu=jnp.array(0.2), sigma=jnp.array(1.0)))
    expected = np.sum(np.linspace(-1, 1, 5) - 0.2)
    np.testing.assert_allclose(g.mu, expected, rtol=1e-5)


# ============================================================
# Event-dependent proposals: paired and crossed axes
# ============================================================

def test_proposal_crosses_event_and_hyper():
    q = EventProposal()
    theta = q.sample(d=events(4), L=hypers(3), N=6, axis="draw", key=0)
    assert theta.batch_sizes == {"event": 4, "hyper": 3, "draw": 6}
    log_q = q.logpdf(theta, d=events(4), L=hypers(3))
    # Axes follow first occurrence: theta comes first and carries all three.
    assert log_q.axes == ("event", "hyper", "draw")
    assert log_q.shape == (4, 3, 6)
    one = q.logpdf_single(
        theta.isel(event=1, hyper=2, draw=3), events(4).isel(event=1), hypers(3).isel(hyper=2)
    )
    np.testing.assert_allclose(log_q.values[1, 2, 3], one, rtol=1e-6)


def test_proposal_pairs_hyper_with_event():
    q = EventProposal()
    per_event = hypers(4).rename_axes(hyper="event")
    theta = q.sample(d=events(4), L=per_event, key=1)
    assert theta.batch_axes == ("event",)


def test_independent_keys_across_axes():
    q = EventProposal()
    theta = q.sample(d=events(2), L=Hyper(mu=0.0, sigma=1.0), N=50, axis="draw", key=0)
    assert not np.allclose(theta.x[0] - theta.x[0].mean(), theta.x[1] - theta.x[1].mean())


def test_mixing_named_and_unnamed_inputs_is_positional():
    q = EventProposal()
    out = q.sample(d=events(3), L=Hyper(mu=jnp.zeros(3), sigma=jnp.ones(3)), key=0)
    assert out.batch_shape == (3,) and out.batch_axes is None


def test_legacy_proposal_lambda_keyword_is_aligned():
    class Legacy(ai.Proposal):
        parameter_type = Obs
        data_type = Theta

        def sample_single(self, d, key, Lambda):
            return Theta(x=d.x_hat + Lambda.mu + jax.random.normal(key))

        def logpdf_single(self, theta, d, Lambda):
            return dist.Normal(d.x_hat + Lambda.mu, 1.0).log_prob(theta.x)

    q = Legacy()
    theta = q.sample(events(4), key=0, Lambda=hypers(3))
    assert theta.batch_sizes == {"event": 4, "hyper": 3}


# ============================================================
# Batches of distributions
# ============================================================

def component(h):
    """Given ONE hyperparameter configuration, return ONE distribution."""
    return Gaussian(mean=h.mu, scale=h.sigma)


def test_map_returns_a_batch_of_distributions():
    comps = ai.map(component, Hyper(mu=jnp.arange(3.0), sigma=jnp.ones(3), batch_axes=("component",)))
    assert isinstance(comps, Gaussian)
    assert comps.batch_sizes == {"component": 3}
    draws = comps.sample(key=0)
    assert draws.batch_axes == ("component",)
    log_p = comps.logpdf(Theta(x=jnp.array([0.0, 1.0]), batch_axes=("draw",)))
    assert log_p.axes == ("component", "draw")
    np.testing.assert_allclose(
        log_p.values, dist.Normal(jnp.arange(3.0)[:, None], 1.0).log_prob(jnp.array([0.0, 1.0]))
    )


def test_stack_and_with_axes_for_distributions():
    gs = [Gaussian(mean=jnp.array(float(k)), scale=jnp.array(1.0)) for k in range(3)]
    stacked = ai.stack(gs, axis="component")
    assert stacked.batch_sizes == {"component": 3}
    declared = ai.with_axes(Gaussian(mean=jnp.arange(3.0), scale=jnp.ones(3)), ("component",))
    assert declared.batch_sizes == {"component": 3}
    with pytest.raises(AxisError, match="lead with"):
        ai.with_axes(Gaussian(mean=jnp.arange(3.0), scale=jnp.array(1.0)), ("component",))


def test_ordinary_array_parameters_are_one_distribution():
    g = Gaussian(mean=jnp.arange(3.0), scale=jnp.ones(3))
    assert g.batch_axes == ()


# ============================================================
# Distribution-valued functions
# ============================================================

def test_conditional_distribution_adapter():
    def population(L):
        """Given ONE hyperparameter configuration, return ONE distribution over theta."""
        return Population().condition(L)

    p = ai.conditional_distribution(population, given=Hyper, returns=Theta)
    L = hypers(3)
    theta = Theta(x=jnp.array([0.0, 0.5]), batch_axes=("draw",))
    np.testing.assert_allclose(p.logpdf(theta, L).values, Population().logpdf(theta, L).values)
    np.testing.assert_allclose(
        p.sample(L, key=3).x, Population().sample(L, key=3).x
    )

    def numpyro_valued(L):
        return dist.Normal(L.mu, L.sigma)

    q = ai.conditional_distribution(
        lambda L: _ThetaFromNumPyro(numpyro_valued(L)), given=Hyper, returns=Theta
    )
    assert q.logpdf(theta, L).axes == ("draw", "hyper")


@dataclass(eq=False)
class _ThetaFromNumPyro(ai.ConditionalDistribution):
    d: object = None
    data_type = Theta

    def sample_single(self, key):
        return Theta(x=self.d.sample(key))

    def logpdf_single(self, theta):
        return self.d.log_prob(theta.x)


# ============================================================
# PopulationModel on the shared engine
# ============================================================

def test_population_model_named_and_positional():
    class Gauss(ai.PopulationModel):
        parameter_type = Theta
        hyperparameter_type = Hyper

        def sample_single(self, L, key):
            return Theta(x=L.mu + L.sigma * jax.random.normal(key))

        def logpdf_single(self, theta, L):
            return dist.Normal(L.mu, L.sigma).log_prob(theta.x)

    pop = Gauss()
    named = pop.sample(hypers(3), key=0, N=4, axis="draw")
    assert named.batch_sizes == {"hyper": 3, "draw": 4}
    plain = pop.sample(Hyper(mu=jnp.zeros(3), sigma=jnp.ones(3)), key=0, N=4)
    assert plain.batch_shape == (3, 4) and plain.batch_axes is None


def test_overridden_population_sample_maps_over_named_lambda():
    from astroinfer.generative import GenerativeModel, TruncatedNormal

    model = GenerativeModel(TruncatedNormal("x", "mu", "sigma", -50.0, 50.0), order=["x"])
    pop = ai.PopulationModel.from_generative(model, Theta)
    L = Hyper(mu=jnp.array([0.0, 10.0]), sigma=jnp.ones(2), batch_axes=("hyper",))
    theta = pop.sample(L, key=0, N=500, axis="draw")
    assert theta.batch_sizes == {"hyper": 2, "draw": 500}
    np.testing.assert_allclose(theta.x.mean(axis=1), [0.0, 10.0], atol=0.2)
    log_p = pop.logpdf(theta, L)
    assert log_p.axes == ("hyper", "draw")
