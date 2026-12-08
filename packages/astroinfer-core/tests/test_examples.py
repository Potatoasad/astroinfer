"""The end-to-end examples A to H of the specification, as tests."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax import Array

import astroinfer_core as ac

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass(name="Image", latex="I")
class Image:
    pixel_values: Array = ac.parameter(index=("row", "col"))
    x_low: float = 0.0
    x_high: float = 1.0
    y_low: float = 0.0
    y_high: float = 1.0


@ac.parameter_dataclass
class Star:
    mass: float
    velocity: Array = ac.parameter(index=("direction",))


def test_example_a_images():
    image = Image(jnp.ones((100, 100)) * 20.0, y_high=4.0)
    noise = Image.distribution(pixel_values=dist.Poisson(image.pixel_values), y_high=image.y_high)
    draws = noise.sample(N=500, axis="draw", key=0)
    logp = noise.logpdf(draws)
    assert draws.pixel_values.shape == (500, 100, 100)
    assert logp.shape == (500,) and logp.axes == ("draw",)
    np.testing.assert_allclose(float(draws.y_high), 4.0)


def test_example_b_heterogeneous_population():
    p = Star.distribution(mass=dist.Uniform(0.5, 2.0),
                          velocity=dist.MultivariateNormal(jnp.zeros(3), covariance_matrix=jnp.eye(3)))
    points = ac.discretize(p, rule=ac.Sobol(1024), key=0)
    mean_velocity = ac.integrate(lambda star: star.velocity, over=points)
    mean_energy = ac.integrate(lambda star: 0.5 * star.mass * jnp.sum(star.velocity ** 2), over=points)
    assert mean_velocity.shape == (3,)
    np.testing.assert_allclose(mean_energy, 1.875, rtol=0.02)


def test_example_c_batched_conditional_integral():
    @ac.batched
    def velocity_moments(mass):
        p_v = ac.as_distribution(dist.MultivariateNormal(jnp.zeros(3), covariance_matrix=jnp.eye(3) / mass))
        return ac.integrate(lambda v: jnp.dot(v, v), over=p_v, rule=ac.Quadrature(5, family="matched"))

    masses = ac.with_axes(jnp.linspace(0.5, 2.0, 100), ("mass",))
    result = velocity_moments(masses)
    assert result.axes == ("mass",)
    np.testing.assert_allclose(result.values, 3 / masses.values, rtol=1e-12)


def test_example_d_differentiating_an_integral():
    @jax.jit
    def expected_square(mu):
        return ac.integrate(lambda x: x * x, over=dist.Normal(mu, 2.0),
                            rule=ac.Quadrature(8, family="matched"))

    np.testing.assert_allclose(jax.grad(expected_square)(3.0), 6.0, rtol=1e-12)


def test_example_e_mass_dependent_fractions():
    components = ac.with_axes(ac.as_distribution(dist.Normal(jnp.array([0.1, 0.6]), jnp.array([0.05, 0.12]))),
                              ("component",))
    m = jnp.linspace(10.0, 80.0, 100)
    f = jax.nn.sigmoid((m - 35.0) / 5.0)
    weights = ac.with_axes(jnp.stack([1 - f, f], axis=-1), ("mass", "component"))
    p = ac.mixture(components, weights=weights)
    mu = ac.discretize(p, rule=ac.Stratified(ac.Quadrature(16, family="matched")))
    mean_spin = ac.integrate(lambda chi: chi, over=mu)
    assert mean_spin.axes == ("mass",)
    np.testing.assert_allclose(mean_spin.values, 0.1 * (1 - f) + 0.6 * f, rtol=1e-12)
    # Component nodes are not copied along mass.
    sizes = sorted(np.size(x) for x in jax.tree_util.tree_leaves(mu.points))
    assert sizes == [32]


def test_example_f_hybrid_event_likelihood():
    @ac.parameter_dataclass
    class MassNode:
        mass: float
        spin_loc: float
        spin_scale: float
        log_amplitude: float

    nodes = MassNode(
        mass=ac.with_axes(jnp.ones((12, 128)) * 30.0, ("event", "mass_node")),
        spin_loc=ac.with_axes(jnp.ones((12, 128)) * 0.2, ("event", "mass_node")),
        spin_scale=0.15, log_amplitude=0.0,
    )
    mass_measure = ac.DiscreteMeasure.from_samples(nodes, ("mass_node",))

    def log_inner(node):
        event_spin = ac.Gaussian(node.spin_loc, jnp.reshape(node.spin_scale, (1, 1)))
        pop_spin = ac.Gaussian(0.1 + 0.003 * node.mass, jnp.array([[0.12]]))
        overlap = ac.log_overlap(event_spin, pop_spin, rule=ac.GaussianQuadratic())
        log_mass_density = dist.Uniform(5.0, 100.0).log_prob(node.mass)
        return node.log_amplitude + log_mass_density + overlap

    log_Z = ac.log_integrate(log_inner, over=mass_measure)
    assert log_Z.axes == ("event",)
    ref = (dist.Normal(0.1 + 0.09, jnp.hypot(0.15, 0.12)).log_prob(0.2)
           + dist.Uniform(5.0, 100.0).log_prob(30.0))
    np.testing.assert_allclose(log_Z.values, ref, rtol=1e-10)


def test_example_g_joint_linear_gaussian():
    rng = np.random.default_rng(0)
    K = 11
    gaia_design = rng.normal(size=(40, 9))
    ground_design = rng.normal(size=(25, K))
    beta = rng.normal(size=K)
    gaia_sigma = 0.3
    ground_variance = jnp.full(25, 0.2)
    seasonal_U = rng.normal(size=(25, 2)) * 0.1
    gaia_data = gaia_design @ beta[:9] + gaia_sigma * rng.normal(size=40)
    ground_data = ground_design @ beta + rng.normal(size=25) * 0.5
    G = ac.GaussianFactor.from_observation(gaia_data, gaia_design,
                                           ac.DiagonalCovariance(jnp.full(40, gaia_sigma ** 2)))
    G = G.embed(indices=tuple(range(9)), dimension=K)
    H = ac.GaussianFactor.from_observation(ground_data, ground_design,
                                           ac.LowRankCovariance(ground_variance, seasonal_U))
    joint = ac.GaussianFactor.combine(G.compress(), H.compress())
    prior = ac.Gaussian(jnp.zeros(K), jnp.diag(jnp.full(K, 3.0)))
    result = joint.marginalize(prior=prior)
    # Dense reference: data ~ N(0, A Σ Aᵀ + C)
    A = jnp.vstack([jnp.hstack([gaia_design, jnp.zeros((40, 2))]), ground_design])
    C = jax.scipy.linalg.block_diag(jnp.eye(40) * gaia_sigma ** 2,
                                    jnp.diag(ground_variance) + seasonal_U @ seasonal_U.T)
    S = A @ (9.0 * jnp.eye(K)) @ A.T + C
    y = jnp.concatenate([gaia_data, ground_data])
    ref = jax.scipy.stats.multivariate_normal.logpdf(y, jnp.zeros(65), S)
    np.testing.assert_allclose(result.log_value, ref, rtol=1e-9)
    assert bool(result.valid)
    assert result.posterior.sample(key=0).shape == (K,)


def test_example_h_injection_selection():
    n_generated = 20_000
    x = jax.random.normal(jax.random.key(1), (n_generated,)) * 2.0
    found = np.asarray(x > 0.5)
    truth = ac.with_axes(x[found], ("injection",))
    log_q = dist.Normal(0.0, 2.0).log_prob(truth.values)
    selection = ac.DiscreteMeasure(points=truth,
                                   log_weights=ac.with_axes(-log_q - jnp.log(n_generated), ("injection",)),
                                   integration_axes=("injection",))
    population = ac.as_distribution(dist.Normal(1.0, 0.5))
    log_alpha = ac.log_integrate(lambda t: population.logpdf_single(t), over=selection)
    np.testing.assert_allclose(log_alpha, jnp.log(1 - jax.scipy.stats.norm.cdf(0.5, 1.0, 0.5)), atol=0.02)
