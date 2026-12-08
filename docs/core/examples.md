---
kernelspec:
  name: python3
  display_name: Python 3
---

# Core examples

```{code-cell} python
:tags: [remove-cell]

get_ipython().display_formatter.formatters["text/markdown"].enabled = False
import astroinfer.display
astroinfer.display.set_options(expanded=True)
```

These are the acceptance examples of the core design, run when the documentation is built. Each
one uses only `astroinfer_core`; `import astroinfer as ai` gives the same names.

```{code-cell} python
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax import Array

import astroinfer_core as ac

jax.config.update("jax_enable_x64", True)
```

## Images and automatic event dimensions

A field's `index` declares its intrinsic rank. Here one image is a 100 by 100 array of pixel
values, and four fixed bounds have defaults:

```{code-cell} python
@ac.parameter_dataclass(name="Image", latex="I")
class Image:
    pixel_values: Array = ac.parameter(index=("row", "col"))
    x_low: float = 0.0
    x_high: float = 1.0
    y_low: float = 0.0
    y_high: float = 1.0


image = Image(jnp.ones((100, 100)) * 20.0, y_high=4.0)
noise = Image.distribution(pixel_values=dist.Poisson(image.pixel_values), y_high=image.y_high)
noise
```

`dist.Poisson(image.pixel_values)` has batch shape (100, 100). The field's rank of 2 turns both
dimensions into event dimensions, so `.to_event(2)` is not needed, and the bounds are fixed
values rather than random sites. Five hundred draws and their log densities:

```{code-cell} python
draws = noise.sample(N=500, axis="draw", key=0)
logp = noise.logpdf(draws)
draws.pixel_values.shape, logp.axes
```

## A population with a vector field

```{code-cell} python
@ac.parameter_dataclass
class Star:
    mass: float
    velocity: Array = ac.parameter(index=("direction",))


p = Star.distribution(
    mass=dist.Uniform(0.5, 2.0),
    velocity=dist.MultivariateNormal(jnp.zeros(3), covariance_matrix=jnp.eye(3)),
)
points = ac.discretize(p, rule=ac.Sobol(1024), key=0)
ac.integrate(lambda star: 0.5 * star.mass * jnp.sum(star.velocity ** 2), over=points)
```

The transport has four coordinates, one for the mass and three for the velocity, so Sobol makes
1024 joint points. The estimate, 1.870, is close to the exact mean energy
$\tfrac12\,E[m]\,E[|v|^2] = 1.875$.

## A batched conditional integral

`ac.batched` maps a function written for ONE mass over a named batch of masses:

```{code-cell} python
@ac.batched
def velocity_moments(mass):
    p_v = ac.as_distribution(dist.MultivariateNormal(jnp.zeros(3), covariance_matrix=jnp.eye(3) / mass))
    return ac.integrate(lambda v: jnp.dot(v, v), over=p_v, rule=ac.Quadrature(5, family="matched"))


masses = ac.with_axes(jnp.linspace(0.5, 2.0, 100), ("mass",))
result = velocity_moments(masses)
float(jnp.max(jnp.abs(result.values - 3 / masses.values)))
```

Matched Gauss-Hermite quadrature with 5 nodes per dimension is exact for $E[v^2\mid m] = 3/m$, so
the largest error is at the level of rounding.

## Differentiating an integral

```{code-cell} python
@jax.jit
def expected_square(mu):
    return ac.integrate(lambda x: x * x, over=dist.Normal(mu, 2.0),
                        rule=ac.Quadrature(8, family="matched"))


jax.grad(expected_square)(3.0)
```

$E[x^2] = \mu^2 + 4$, so the derivative at $\mu = 3$ is 6. The quadrature nodes move with $\mu$,
and the gradient includes that motion.

## Mixture fractions that depend on mass

```{code-cell} python
components = ac.with_axes(
    ac.as_distribution(dist.Normal(jnp.array([0.1, 0.6]), jnp.array([0.05, 0.12]))), ("component",))
m = jnp.linspace(10.0, 80.0, 100)
f = jax.nn.sigmoid((m - 35.0) / 5.0)
weights = ac.with_axes(jnp.stack([1 - f, f], axis=-1), ("mass", "component"))
mu = ac.discretize(ac.mixture(components, weights=weights),
                   rule=ac.Stratified(ac.Quadrature(16, family="matched")))
mu
```

The measure has 2 by 16 points, stored once, and mixture weights over the 100 masses and 2
components; the points are not copied along the mass axis. The mean of the mixture at each mass:

```{code-cell} python
mean_spin = ac.integrate(lambda chi: chi, over=mu)
float(jnp.max(jnp.abs(mean_spin.values - (0.1 * (1 - f) + 0.6 * f))))
```

## Analytic spin overlaps at mass nodes

```{code-cell} python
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
    """ONE mass node: the event's spin likelihood overlapped with the population."""
    event_spin = ac.Gaussian(node.spin_loc, jnp.reshape(node.spin_scale, (1, 1)))
    pop_spin = ac.Gaussian(0.1 + 0.003 * node.mass, jnp.array([[0.12]]))
    overlap = ac.log_overlap(event_spin, pop_spin, rule=ac.GaussianQuadratic())
    return node.log_amplitude + dist.Uniform(5.0, 100.0).log_prob(node.mass) + overlap


log_Z = ac.log_integrate(log_inner, over=mass_measure)
log_Z
```

The spin integral at each mass node is a Gaussian overlap, computed exactly; only the mass is
discretized. The result has one log evidence per event.

## Joint linear-Gaussian elimination

Two instruments constrain a shared coefficient vector of 11 entries: the first measures 9 of
them, the second all 11, with correlated noise of low rank.

```{code-cell} python
import numpy as np

rng = np.random.default_rng(0)
K = 11
gaia_design, ground_design = rng.normal(size=(40, 9)), rng.normal(size=(25, K))
beta = rng.normal(size=K)
gaia_data = gaia_design @ beta[:9] + 0.3 * rng.normal(size=40)
ground_data = ground_design @ beta + 0.5 * rng.normal(size=25)

G = ac.GaussianFactor.from_observation(
    gaia_data, gaia_design, ac.DiagonalCovariance(jnp.full(40, 0.09))
).embed(indices=tuple(range(9)), dimension=K)
H = ac.GaussianFactor.from_observation(
    ground_data, ground_design, ac.LowRankCovariance(jnp.full(25, 0.2), rng.normal(size=(25, 2)) * 0.1))
prior = ac.Gaussian(jnp.zeros(K), jnp.diag(jnp.full(K, 3.0)))
result = ac.GaussianFactor.combine(G.compress(), H.compress()).marginalize(prior=prior)
result.log_value, result.valid
```

`embed` places the first instrument's 9 columns in the 11-coefficient vector, `compress`
replaces each block by its QR form without changing the quadratic, and the prior is appended
once.

## Selection from found injections

Only the recovered injections are stored, each weighted by $1/(q\,N_\mathrm{generated})$:

```{code-cell} python
n_generated = 20_000
x = jax.random.normal(jax.random.key(1), (n_generated,)) * 2.0
truth = ac.with_axes(x[np.asarray(x > 0.5)], ("injection",))
log_q = dist.Normal(0.0, 2.0).log_prob(truth.values)
selection = ac.DiscreteMeasure(truth, ac.with_axes(-log_q - jnp.log(n_generated), ("injection",)),
                               ("injection",))
population = ac.as_distribution(dist.Normal(1.0, 0.5))
log_alpha = ac.log_integrate(lambda t: population.logpdf_single(t), over=selection)
float(jnp.exp(log_alpha)), float(1 - jax.scipy.stats.norm.cdf(0.5, 1.0, 0.5))
```

The estimate of the detected fraction is 0.850, against the exact value of 0.841. The
denominator is the number generated, not the number found.
