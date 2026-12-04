---
kernelspec:
  name: python3
  display_name: Python 3
---

# Integration

```{code-cell} python
:tags: [remove-cell]

get_ipython().display_formatter.formatters["text/markdown"].enabled = False
import astroinfer.display
astroinfer.display.set_options(expanded=True)
```

Most numbers in hierarchical inference are integrals: an evidence, a selection fraction, an
expectation under a population. astroinfer computes them in two steps. A *discretization rule*
turns a distribution into a *discrete measure*, a set of weighted points, and integration sums an
integrand over those points. The rule never sees the integrand, so one set of points serves many
integrands.

```{code-cell} python
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtri
from jax.scipy.stats import norm

import astroinfer as ai
from astroinfer import parameter_dataclass

jax.config.update("jax_enable_x64", True)


@parameter_dataclass
class Star:
    flux: float


@dataclass(eq=False)
class LogNormalFlux(ai.Distribution):
    """ONE star's flux, log-normally distributed."""

    mu: jax.Array = None
    sigma: jax.Array = None
    data_type = Star
    unit_dim = 1

    def sample_single(self, key):
        return Star(flux=jnp.exp(self.mu + self.sigma * jax.random.normal(key)))

    def logpdf_single(self, star):
        return norm.logpdf(jnp.log(star.flux), self.mu, self.sigma) - jnp.log(star.flux)

    def from_unit_single(self, u):
        return Star(flux=jnp.exp(self.mu + self.sigma * ndtri(u[0])))


population = LogNormalFlux(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.5))
```

`LogNormalFlux` implements all three capabilities: sampling, a density, and a transport from the
unit interval, the inverse CDF.

## Discrete measures

A `DiscreteMeasure` is $\mu(dx) = \sum_i w_i\,\delta_{x_i}(dx)$. It holds points, log weights
($-\infty$ for a zero weight) and the names of its *integration axes*, the axes that integration
sums over. Any other axis of the points is an external batch axis. The measure is not necessarily
normalized and not necessarily made by sampling:

```{code-cell} python
points = Star(flux=jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), batch_axes=("event", "node"))
mu = ai.DiscreteMeasure(points, log_weights=jnp.log(jnp.array([0.2, 0.3, 0.5])),
                        integration_axes=("node",))
mu
```

The display shows the points, the log weights, the log of the total weight (`log_mass`), the
external batch axis `event` and the integration axis `node`. The log weights were given as a raw
array along `node`; a `NamedArray` may carry more axes. The log mass is 0 for both events, because
the weights sum to one. `DiscreteMeasure.from_samples(points, integration_axes=...)` gives every point
the weight $1/N$, which is right for unweighted draws.

`integrate(f)` computes $\sum_i w_i f(x_i)$ and `log_integrate(g)` computes
$\log \sum_i w_i\, e^{g(x_i)}$, stably. Both reduce the integration axes and keep the others:

```{code-cell} python
mu.integrate(lambda s: s.flux)
```

The mean fluxes of the two events are 2.3 and 5.3, one value per entry of the `event` axis. `log_integrate` is the log of an integral of
an exponential, not the integral of a log; for the latter use `integrate` with a log integrand.

`reweight` multiplies the weights by $e^{g(x)}$, from a function of one point or from values
already computed. It changes no point and does not normalize. Values with a new named axis give
one measure per entry of that axis:

```{code-cell} python
tilt = ai.NamedArray(jnp.array([0.0, -0.5]), axes=("hyper",))
tilted = mu.reweight(log_values=ai.map(lambda s, a: a * s.flux, mu.points, tilt))
tilted
```

The reweighted measure has the axes `event` and `hyper`. The first entry of `hyper` multiplies
by $e^0$ and leaves the log mass at 0; the second tilts towards small fluxes and lowers it.

`normalize()` divides by the total mass. A measure whose total mass is zero has no normalized
form: outside `jax.jit` this raises, and under `jit` the weights of such a measure become NaN.

A zero weight contributes exactly zero to every sum, even where the integrand is NaN or infinite.
This is what padded points rely on. A NaN at a point with positive weight is not hidden; it makes
the integral NaN. With every weight zero, `integrate` gives 0 and `log_integrate` gives $-\infty$.

`sample(key, N, axis)` resamples the points in proportion to their weights, and `diagnostics()`
gives the total mass, the number of points with nonzero weight, the effective sample size
$(\sum w)^2 / \sum w^2$, the largest normalized weight and the number of invalid weights. The
effective sample size describes the weights; it is not an error estimate of an integral.

## Discretization rules

`ai.discretize(p, rule=..., key=...)` applies a rule to a distribution. Here are 2048 Monte Carlo
draws and 2048 Sobol points, each used to estimate the mean flux, whose exact value is
$e^{\sigma^2/2} = 1.1331$:

```{code-cell} python
mc = ai.discretize(population, rule=ai.MonteCarlo(N=2048), key=0)
qmc = ai.discretize(population, rule=ai.Sobol(N=2048), key=0)
qmc
```

The construction at the bottom of the display records the rule. The two estimates of the mean
flux are 1.1469 (Monte Carlo) and 1.1315 (Sobol):

```{code-cell} python
mc.integrate(lambda s: s.flux), qmc.integrate(lambda s: s.flux)
```
 The rule owns its axis name,
`node` by default, so `discretize` takes none. A random rule needs a key; a deterministic one,
such as `ai.Quadrature`, ignores it.

The built-in rules are:

- `ai.MonteCarlo(N, axis)`: N independent draws, weights $1/N$. Needs sampling.
- `ai.Sobol(N, axis, randomize="shift")`: N Sobol points pushed through the transport, weights
  $1/N$. N must be a power of two. The points come from the host and depend only on N and the
  distribution's `unit_dim`; the key draws one random shift of all of them. `randomize="none"`
  uses fixed points.
- `ai.Quadrature(nodes, family, axis)`: a tensor-product Gauss-Legendre or midpoint rule on the
  unit cube, pushed through the transport. `axis` is one name for the flattened grid, or one name
  per dimension.
- `ai.Importance(proposal, rule)`: discretizes the proposal with `rule` and multiplies the weights
  by $p(x)/q(x)$. The weights are not normalized; call `normalize()` for the self-normalized
  estimator.
- `ai.Stratified(rule)`: for a mixture, discretizes each component with `rule` and weights it by
  its mixture probability. The mixture's component axis becomes an integration axis.

A rule states the capabilities it needs. Sobol and quadrature need a transport, and a
distribution without one raises `ai.CapabilityError` naming the part to blame. No rule falls back
to another.

### Writing a rule

A rule is a class with one method, `discretize_single`, written for ONE distribution and ONE key.
`ai.MonteCarlo` is implemented as follows:

```{code-cell} python
@dataclass(eq=False)
class MyMonteCarlo(ai.DiscretizationRule):
    """N independent draws with equal weights."""

    N: int = 1000
    axis: str = "node"

    requires = ("sample",)

    def discretize_single(self, p, key):
        """Given ONE sampleable distribution and ONE key, return ONE equal-weight measure."""
        points = p.sample(N=self.N, axis=self.axis, key=key)
        return ai.DiscreteMeasure.from_samples(points, integration_axes=(self.axis,))


ai.discretize(population, rule=MyMonteCarlo(N=4096), key=1).integrate(lambda s: s.flux).values
```

`ai.discretize` maps the rule over the batch axes of the distribution, gives each element its own
key and checks `requires` before running it. The display of a rule lists its configuration and
the docstring of `discretize_single`, with no display code:

```{code-cell} python
MyMonteCarlo(N=4096)
```

The built-in rules display the same way:

```{code-cell} python
ai.Sobol(N=1024)
```

## Batches of distributions

A distribution with named batch axes is discretized element by element, with independent
randomness, and the axes stay external. Here are three populations with different widths:

```{code-cell} python
widths = ai.NamedArray(jnp.array([0.25, 0.5, 1.0]), axes=("hyper",))
populations = ai.map(lambda s: LogNormalFlux(mu=jnp.asarray(0.0), sigma=s), widths)
measures = ai.discretize(populations, rule=ai.Sobol(N=1024), key=2)
measures
```

The points have the axes `hyper` and `node`; the measure integrates over `node` and keeps
`hyper`. The points of the three populations:

```{code-cell} python
ai.corner_plot([measures.points.isel(hyper=k) for k in range(3)],
               labels=["sigma = 0.25", "sigma = 0.5", "sigma = 1"])
```

and their mean fluxes:

```{code-cell} python
measures.integrate(lambda s: s.flux)
```

The estimates are 1.0314, 1.1322 and 1.6617, against exact values $e^{\sigma^2/2}$ of 1.0317,
1.1331 and 1.6487. The widest population has the heaviest tail and the largest error. A rule's own fields may also
carry named axes. An `ai.Importance` rule whose proposal has an `event` axis, for example, uses
each event's proposal for that event.

## Shared base points

Each batch element gets its own key, so the Sobol points above differ between the three widths.
To reuse the same base points everywhere, which gives common random numbers, make them once and
push them through each distribution with `from_unit`:

```{code-cell} python
bank = ai.Sobol(N=1024, axis="node").base_points(dimension=1, key=0)
bank
```

```{code-cell} python
fluxes = populations.from_unit(bank)
fluxes
```

The bank's `node` axis and the populations' `hyper` axis have different names, so they cross:
every population sees the same 1024 points.

## Integrals inside inference

With a fixed key, a Sobol estimate is a deterministic and differentiable function of the
population's parameters. That is what a gradient-based sampler such as NUTS needs: the same
target at every evaluation. Here is the log evidence of three flux measurements, under a
population with an unknown log-mean:

```{code-cell} python
fluxes_seen = jnp.array([0.8, 1.3, 1.1])


@jax.jit
def log_evidence(mu):
    p = LogNormalFlux(mu=mu, sigma=jnp.asarray(0.5))
    return ai.log_integrate(
        lambda s: jnp.sum(norm.logpdf(fluxes_seen, s.flux, 0.2)),
        over=p, rule=ai.Sobol(N=1024), key=0,
    ).values


log_evidence(0.0), jax.grad(log_evidence)(0.0)
```

The log evidence at $\mu = 0$ is $-1.059$ and its derivative 0.180. Calling `log_evidence` again
with another value of $\mu$ reuses the compiled function and the same base points.

`ai.integrate` and `ai.log_integrate` take a discrete measure directly, or a distribution with a
`rule=`. A continuous distribution without a rule raises, because no rule is chosen silently. A
discrete measure with a rule also raises, because it would be discretized again.

Fixed randomness is not enough for every integrand. A sharp detection threshold, a categorical
choice of mixture component or a transport with jumps makes the estimate discontinuous in the
parameters, and its gradient then misses those jumps. For mixtures, `ai.Stratified` keeps the
component of every point fixed, so the estimate is smooth in the mixture weights.

## Numerical products

A product measure whose outer measure is discrete can be discretized one kernel at a time.
`ai.product(outer, kernel, combine=..., rule=..., key=...)` applies `rule` to the kernel at every
outer point and multiplies the weights. The result has both sets of integration axes:

```{code-cell} python
@parameter_dataclass
class Observed:
    star: Star
    noise: Star


class NoiseGivenStar(ai.ConditionalDistribution):
    parameter_type = Star
    data_type = Star
    unit_dim = 1

    def sample_single(self, star, key):
        return Star(flux=0.1 * star.flux * jax.random.normal(key))

    def logpdf_single(self, noise, star):
        return norm.logpdf(noise.flux, 0.0, 0.1 * star.flux)

    def from_unit_single(self, u, star):
        return Star(flux=0.1 * star.flux * ndtri(u[0]))


stars = ai.discretize(population, rule=ai.Sobol(N=256, axis="star_node"), key=0)
joint = ai.product(stars, NoiseGivenStar(), combine=Observed,
                   rule=ai.Sobol(N=64, axis="noise_node"), key=1)
joint
```

The measure has two integration axes, `star_node` and `noise_node`. Its points, flattened over
both:

```{code-cell} python
ai.corner_plot(joint.points)
```

and its mean squared noise:

```{code-cell} python
joint.integrate(lambda o: o.noise.flux ** 2)
```

The mean squared noise is 0.0161, close to $0.01\,E[f^2] = 0.01\,e^{2\sigma^2} = 0.0165$. Without
`rule=`, `ai.product(stars, NoiseGivenStar(), combine=Observed)` stays a lazy product, and
`ai.integrate(..., over=joint, rule=...)` discretizes it the same way. The outer measure must
already be discrete: a continuous outer measure is never discretized silently.

## Marginalization

A discretization rule never sees the integrand. A *marginalization rule* does, which lets it
compute some integrals exactly. `ai.marginalize(log_f, over=..., rule=...)` returns a `Marginal`
with `log_value`, the log of $Z = \int e^{g(x)}\,\mu(dx)$, and `posterior`, the normalized
measure $e^{g(x)}\mu(dx)/Z$ when the rule gives it. For a discrete measure no rule is needed: the
posterior is the reweighted, normalized measure.

Here is a linear Gaussian model: two amplitudes with independent normal priors, and one
measurement of $a + 2b$ with noise 0.3:

```{code-cell} python
import numpyro.distributions as dist


@parameter_dataclass
class Amplitudes:
    a: float
    b: float


prior = Amplitudes.distribution(a=dist.Normal(1.0, 2.0), b=dist.Normal(-1.0, 0.5))


def log_likelihood(t):
    """Given ONE pair of amplitudes, return the log likelihood of the measurement 0.7."""
    return norm.logpdf(0.7, t.a + 2 * t.b, 0.3)


m = ai.marginalize(log_likelihood, over=prior, rule=ai.GaussianQuadratic())
m
```

The log evidence is $-2.0165$, the log density of 0.7 under $N(-1, 5.09)$, and the posterior
means of $a$ and $b$ are 2.336 and $-0.833$. `GaussianQuadratic` is exact when the log integrand is
quadratic in the Gaussian variables. Choosing it asserts that; astroinfer does not try to prove
it. `GaussianQuadratic(check_points=8)` compares the integrand with its quadratic model at 8
random points, which catches mistakes but proves nothing. A quadratic that cannot be integrated,
one that grows faster than the prior falls, gives NaN, and `ai.marginalize` raises for it outside
`jit`. Nothing is regularized.

### Writing a marginalization rule

A rule implements `marginalize_single(log_f, measure, key)` for ONE integrand and ONE measure.
The built-in `GaussianQuadratic` is the following class. `ai.gaussian_affine(measure)` writes the
Gaussian as $x = m + F z$ with $z \sim N(0, I)$, so the integrand becomes
$g(z) = c + b^\top z + \tfrac12 z^\top H z$, and with $A = I - H$,

$$\log Z = c + \tfrac12 b^\top A^{-1} b - \tfrac12 \log\det A, \qquad z \mid g \sim N(A^{-1} b, A^{-1}).$$

```{code-cell} python
from jax.scipy.linalg import cho_solve, solve_triangular


class MyGaussianQuadratic(ai.MarginalizationRule):
    """Exact integral of exp(g) against a Gaussian, for quadratic g."""

    def marginalize_single(self, log_f, measure, key=None):
        """Given ONE quadratic log integrand and ONE Gaussian measure, return ONE
        log integral and its Gaussian posterior."""
        affine = ai.gaussian_affine(measure)
        n = affine.dimension

        def g(z):
            return log_f(affine.transform(z))

        zero = jnp.zeros(n)
        c, b = jax.value_and_grad(g)(zero)
        H = jax.hessian(g)(zero)
        chol = jnp.linalg.cholesky(jnp.eye(n) - H)
        mean_z = cho_solve((chol, True), b)
        log_z = c + 0.5 * b @ mean_z - jnp.sum(jnp.log(jnp.diag(chol)))
        factor_z = solve_triangular(chol.T, jnp.eye(n), lower=False)
        return ai.Marginal(log_value=log_z, posterior=affine.gaussian(mean_z, factor_z))


ai.marginalize(log_likelihood, over=prior, rule=MyGaussianQuadratic()).log_value
```

The result is the same $-2.0165$. The rule uses Cholesky factors and solves, never an explicit
inverse. `gaussian_affine` works for NumPyro `Normal` and `MultivariateNormal` distributions,
structured distributions whose random fields are such distributions (including joint blocks and
fields that are functions of bound conditions), and `ai.Gaussian`; a class of your own can define
a `gaussian_affine()` method. A field that depends on another field is not Gaussian in this sense,
and `gaussian_affine` raises for it.

`ai.marginalize` maps the rule over the batch axes of the measure and of the rule. An integrand
written as a Python function is shared by every element, so data with an `event` axis must not be
captured in a closure; map over the data instead, and the marginals come back with the `event`
axis:

```{code-cell} python
@parameter_dataclass
class Measurement:
    y: float


data = Measurement(y=jnp.array([0.7, 2.0, -3.0]), batch_axes=("event",))
per_event = ai.map(
    lambda d: ai.marginalize(lambda t: norm.logpdf(d.y, t.a + 2 * t.b, 0.3),
                             over=prior, rule=ai.GaussianQuadratic()),
    data,
)
per_event
```

The marginal shows the log evidence of each event and the posterior, a Gaussian over the
amplitudes with the `event` axis. Its draws, one colour per event, against the prior:

```{code-cell} python
post_draws = per_event.posterior.sample(key=0, N=2000, axis="draw")
ai.corner_plot([prior.sample(key=1, N=2000)] + [post_draws.isel(event=e) for e in range(3)],
               labels=["prior", "y = 0.7", "y = 2.0", "y = -3.0"])
```

Each measurement constrains $a + 2b$, so each posterior is a narrow band along a line of slope
$-1/2$ in the $(a, b)$ panel.

An integrand that closes over the batched data returns a value with an `event` axis for ONE
point, which `GaussianQuadratic` reports as an error.

`ai.log_integrate(log_f, over=..., rule=...)` with a marginalization rule returns the log
integral alone. With a lazy product whose outer measure is discrete, the rule integrates the
kernel at every outer point and the outer weights combine the results, which gives exact Gaussian
integrals inside a sum over discrete points.

## Overlaps

The overlap $\int p(x)\,q(x)\,dx$ of two densities is `ai.log_overlap(p, q, rule=...)`, which is
`ai.log_integrate(ai.log_density(p), over=q, rule=...)`. `ai.log_density(p)` is a callable that
keeps `p`, so a rule can read its parameters instead of treating it as an opaque function.
`astroinfer.numerics.TruncatedGaussianOverlap` computes the overlap of two truncated Gaussians
with independent coordinates in closed form:

```{code-cell} python
from astroinfer.numerics import TruncatedGaussian, TruncatedGaussianOverlap


def truncated(mean, scale, lower, upper):
    return TruncatedGaussian(mean=jnp.array([mean]), scale=jnp.array([scale]),
                             lower=jnp.array([lower]), upper=jnp.array([upper]))


p = truncated(0.0, 1.0, -1.0, 2.0)
q = truncated(0.5, 0.5, 0.0, 3.0)
ai.marginalize(ai.log_density(p), over=q, rule=TruncatedGaussianOverlap())
```

The log overlap is $-0.963$. Boxes that do not intersect give $-\infty$, and the posterior of such
a pair has NaN parameters; `Marginal.valid` is then False.

`ai.MixtureOverlap(component_rule=...)` lifts a rule for one pair of components to mixtures,
$\int (\sum_k a_k p_k)(\sum_l b_l q_l)\,dx = \sum_{kl} a_k b_l \int p_k q_l\,dx$. The component rule
is written for ONE pair; the lifting maps it over every pair:

```{code-cell} python
density = ai.mixture(
    ai.map(lambda m: truncated(m, 0.5, -2.0, 3.0), ai.NamedArray(jnp.array([-1.0, 1.0]), axes=("component",))),
    weights=jnp.array([0.3, 0.7]),
)
measure = ai.mixture(
    ai.map(lambda m: truncated(m, 0.8, -2.0, 3.0), ai.NamedArray(jnp.array([0.0, 2.0, 0.5]), axes=("component",))),
    weights=jnp.array([0.2, 0.5, 0.3]),
)
both = ai.marginalize(ai.log_density(density), over=measure,
                      rule=ai.MixtureOverlap(component_rule=TruncatedGaussianOverlap()))
both
```

The log overlap is $-1.461$. When both sides are batches of components, the posterior is a mixture
over the density's two components of mixtures over the measure's three.

## Named contractions

Sums over a shared axis of two named arrays are `ai.contract(A, B, over=...)`, and the same in log
space is `ai.log_contract(log_A, log_B, over=...)`. Axes align by name and every axis other than
`over` is kept:

```{code-cell} python
Z = ai.NamedArray(jnp.ones((2, 5, 3)), axes=("event", "mass_node", "component"))
F = ai.NamedArray(jnp.ones((2, 3, 4)), axes=("event", "component", "population"))
ai.contract(Z, F, over="component")
```

The result has the axes `event`, `mass_node` and `population`. Both functions use `einsum`, so
the five-axis product of the two arrays is never formed, and `log_contract` shifts each array by
its maximum along `over` before exponentiating, so large log values are safe.
