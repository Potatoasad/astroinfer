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


@dataclass(frozen=True)
class LogNormalFlux(ai.Distribution):
    """ONE star's flux, log-normally distributed."""

    mu: jax.Array
    sigma: jax.Array
    output_type = Star
    unit_dim = 1

    def sample_single(self, key):
        return Star(flux=jnp.exp(self.mu + self.sigma * jax.random.normal(key)))

    def logpdf_single(self, star):
        return norm.logpdf(jnp.log(star.flux), self.mu, self.sigma) - jnp.log(star.flux)

    def from_unit_single(self, u):
        return Star(flux=jnp.exp(self.mu + self.sigma * ndtri(u[0])))


population = LogNormalFlux(mu=jnp.asarray(0.0), sigma=jnp.asarray(0.5))
```

`LogNormalFlux` implements all three single-object methods: a draw, a log density, and a
*transport* `from_unit_single`, which maps `unit_dim` uniform numbers to one value (here the
inverse CDF).

## Discrete measures

A `DiscreteMeasure` is $\mu(dx) = \sum_i w_i\,\delta_{x_i}(dx)$. It holds points, log weights
($-\infty$ for a zero weight) and the names of its *integration axes*, the axes that integration
sums over. Any other axis of the points is an external batch axis. The measure is not necessarily
normalized and not necessarily made by sampling:

```{code-cell} python
points = Star(flux=jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), batch_axes=("event", "node"))
mu = ai.DiscreteMeasure(points, jnp.log(jnp.array([0.2, 0.3, 0.5])), ("node",))
mu
```

The display shows the points, the log weights, the external batch axis `event` and the
integration axis `node`. The log weights were given as a plain array with the shape of the
integration axes; a `NamedArray`, or a tuple of them, may carry other axes. `mu.log_mass`, the log
of the total weight, is 0 because the weights sum to one, but the measure says
`normalized=False`: normalization is a declaration made by whoever builds the measure (pass
`normalized=True`), never inferred from the numbers. `DiscreteMeasure.from_samples(points,
integration_axes)` gives every point the weight $1/N$, which is right for unweighted draws.

`integrate(f)` computes $\sum_i w_i f(x_i)$ and `log_integrate(g)` computes
$\log \sum_i w_i\, e^{g(x_i)}$, stably. Both take a function of ONE point, reduce the integration
axes and keep the others:

```{code-cell} python
mu.integrate(lambda s: s.flux)
```

The mean fluxes of the two events are 2.3 and 5.3, one value per entry of the `event` axis.
`log_integrate` is the log of an integral of an exponential, not the integral of a log; for the
latter use `integrate` with a log integrand. When the log integrand is already evaluated at every
point, `log_integrate(log_values=...)` takes the values instead of a function.

`reweight` multiplies the weights by $e^{g(x)}$, from a function of one point or from values
already computed (`log_values=`). It changes no point and the result is unnormalized. Values with
a new named axis give one measure per entry of that axis:

```{code-cell} python
tilt = ai.with_axes(jnp.array([0.0, -0.5]), ("hyper",))
tilted = mu.reweight(log_values=ai.map(lambda s, a: a * s.flux, mu.points, tilt))
tilted
```

The reweighted measure has the batch axes `event` and `hyper`. The first entry of `hyper`
multiplies by $e^0$ and leaves the log mass at 0; the second tilts towards small fluxes and lowers
it to $-1.069$ and $-2.569$ for the two events:

```{code-cell} python
tilted.log_mass
```

`normalize()` divides by the total mass of each batch element. A measure whose total mass is zero
has no normalized form: outside `jax.jit` this raises, and under `jit` the weights of such a
measure become NaN.

A zero weight contributes zero to every sum, even where the integrand is NaN or infinite. Padded
points rely on this. A NaN at a point with positive weight is not hidden; it makes the integral
NaN. With every weight zero, `integrate` gives 0 and `log_integrate` gives $-\infty$.

`sample(key=..., N=...)` resamples the points in proportion to their weights, which works for an
unnormalized measure too.

## Discretization rules

`ai.discretize(p, rule=..., key=...)` applies a rule to a distribution. Here are 2048 Monte Carlo
draws and 2048 Sobol points, each used to estimate the mean flux, whose exact value is
$e^{\sigma^2/2} = 1.1331$:

```{code-cell} python
mc = ai.discretize(population, rule=ai.MonteCarlo(N=2048), key=0)
qmc = ai.discretize(population, rule=ai.Sobol(N=2048), key=0)
qmc
```

The two estimates of the mean flux are 1.1469 (Monte Carlo) and 1.1315 (Sobol):

```{code-cell} python
mc.integrate(lambda s: s.flux), qmc.integrate(lambda s: s.flux)
```

The rule owns its axis name, `node` by default, so `discretize` takes none. A random rule needs a
key, and leaving it out raises; a deterministic rule such as `ai.Quadrature` takes none.

The built-in rules are:

- `ai.MonteCarlo(N, axis="node")`: N independent draws, weights $1/N$. Needs `sample_single`.
- `ai.Sobol(N, axis="node", randomize=True)`: N Sobol points in the unit cube pushed through the
  transport, weights $1/N$. The points depend only on N and the distribution's `unit_dim`; with
  `randomize`, the key draws one random shift of all of them. Powers of two keep the balance
  properties of the sequence.
- `ai.Quadrature(nodes, family="gauss_legendre", axes="node")`: a tensor-product rule with `nodes`
  points per dimension. `gauss_legendre` and `midpoint` work on the unit cube through the
  transport; `matched` uses Gauss-Hermite nodes for normal laws and Gauss-Legendre nodes for
  uniform laws, in their own coordinates. `axes` is one name for the flattened grid, or one name per
  dimension.
- `ai.Importance(proposal, rule)`: discretizes the proposal with `rule` and multiplies the weights
  by $p(x)/q(x)$. The weights are not normalized; call `normalize()` for the self-normalized
  estimator.
- `ai.Stratified(rule)`: for a mixture, discretizes every component with the whole of `rule` and
  weights it by its mixture probability.

`MonteCarlo` and `Sobol` also stratify a mixture by themselves, with a total budget: of $N$ points
over $K$ components, each component gets $\lfloor N/K\rfloor$, plus one for the first $N \bmod K$
components, and the padding has zero weight. `ai.Stratified(ai.MonteCarlo(128))` instead gives
every component 128 points. `stratify=False` asks for the unstratified sampler.

A rule needs some methods of the distribution: Sobol and transport quadrature need
`from_unit_single`, Monte Carlo needs `sample_single`. A distribution without the method raises
`NotImplementedError`. No rule falls back to another.

The Gauss-Legendre rule with 32 nodes, for example, gives a mean flux of 1.1327:

```{code-cell} python
ai.discretize(population, rule=ai.Quadrature(32)).integrate(lambda s: s.flux)
```

### Writing a rule

A rule is a class with one method, `discretize_single`, written for ONE distribution and ONE key,
and a property `stochastic` that says whether it needs a key. A Monte Carlo rule looks like this:

```{code-cell} python
@dataclass(frozen=True)
class MyMonteCarlo(ai.DiscretizationRule):
    """N independent draws with equal weights."""

    N: int = 1000
    axis: str = "node"

    @property
    def stochastic(self):
        return True

    def discretize_single(self, distribution, *, key=None):
        """Given ONE distribution and ONE key, return ONE equal-weight measure."""
        points = distribution.sample(key=key, N=self.N, axis=self.axis)
        return ai.DiscreteMeasure.from_samples(points, (self.axis,))


ai.discretize(population, rule=MyMonteCarlo(N=4096), key=1).integrate(lambda s: s.flux)
```

`ai.discretize` maps the rule over the batch axes of the distribution and of the rule, and gives
each element its own key. The display of a rule lists its configuration:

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
widths = ai.with_axes(jnp.array([0.25, 0.5, 1.0]), ("hyper",))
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
1.1331 and 1.6487. The widest population has the heaviest tail and the largest error. A rule's own
fields may also carry named axes. An `ai.Importance` rule whose proposal has an `event` axis, for
example, uses each event's proposal for that event.

## Shared base points

Each batch element gets its own key, so the Sobol points above differ between the three widths.
`share_over` reuses the same base random numbers along the named axes, which gives common random
numbers: every population pushes the same 1024 points of the unit interval through its own
transport.

```{code-cell} python
shared = ai.discretize(populations, rule=ai.Sobol(N=1024), key=2, share_over="hyper")
shared.integrate(lambda s: s.flux)
```

The physical points still differ, because each population transports the base points with its
own width, and they stay differentiable in the width. Only the base points are shared.

## Integrals inside inference

With a fixed key, a Sobol estimate is a deterministic and differentiable function of the
population's parameters. A gradient-based sampler such as NUTS needs this: the same target at
every evaluation. Here is the log evidence of three flux measurements, under a population with an
unknown log-mean:

```{code-cell} python
fluxes_seen = jnp.array([0.8, 1.3, 1.1])


@jax.jit
def log_evidence(mu):
    p = LogNormalFlux(mu=mu, sigma=jnp.asarray(0.5))
    return ai.log_integrate(
        lambda s: jnp.sum(norm.logpdf(fluxes_seen, s.flux, 0.2)),
        over=p, rule=ai.Sobol(N=1024), key=0,
    )


log_evidence(0.0), jax.grad(log_evidence)(0.0)
```

The log evidence at $\mu = 0$ is $-1.059$ and its derivative 0.180. Calling `log_evidence` again
with another value of $\mu$ reuses the compiled function and the same base points.

`ai.integrate` and `ai.log_integrate` take a discrete measure directly, or a distribution with a
`rule=`. A distribution without a rule raises, because no rule is chosen silently. A discrete
measure with a rule also raises, because it would be discretized again.

Fixed randomness is not enough for every integrand. A sharp detection threshold, a categorical
choice of mixture component or a transport with jumps makes the estimate discontinuous in the
parameters, and its gradient then misses those jumps. For mixtures, stratification keeps the
component of every point fixed, so the estimate is smooth in the mixture weights.

## Numerical products

A product $\mu(dx)\,K(dy \mid x)$ whose outer measure $\mu$ is discrete can be discretized one
kernel at a time. `ai.product(outer, kernel, combine=..., rule=..., key=...)` applies `rule` to the
kernel's distribution at every outer point and multiplies the weights. The kernel is a
conditional distribution, or a function of ONE outer point that returns a distribution. The result
has both sets of integration axes:

```{code-cell} python
@parameter_dataclass
class Observed:
    star: Star
    noise: Star


class NoiseGivenStar(ai.ConditionalDistribution):
    input_type = Star
    output_type = Star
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

The mean squared noise is 0.0161, close to $0.01\,E[f^2] = 0.01\,e^{2\sigma^2} = 0.0165$. With a
distribution as the outer factor and no `rule=`, `ai.product(population, NoiseGivenStar(),
combine=Observed)` is the joint distribution itself, with a transport of dimension 2 when both
factors have one, and `ai.integrate(..., over=..., rule=ai.Sobol(...))` discretizes it as a whole.
A discrete outer measure without `rule=` raises, because the kernel would otherwise have to be
discretized silently.

## Marginalization

A discretization rule never sees the integrand. A *marginalization rule* does, which lets it
compute some integrals exactly. `ai.marginalize(log_f, over=..., rule=...)` returns a `Marginal`
with `log_value`, the log of $Z = \int e^{g(x)}\,\mu(dx)$, `posterior`, the normalized law
$e^{g(x)}\mu(dx)/Z$, and `valid`, which is False where the integral is zero or undefined and the
posterior is not usable. For a discrete measure no rule is needed: the posterior is the
reweighted, normalized measure.

Here is a linear Gaussian model: two amplitudes with independent normal priors, and one
measurement of $a + 2b$ with noise 0.3. `ai.Gaussian(mean, scale_tril)` is a Gaussian over every
coordinate of one value, here a typed `Amplitudes`, with a lower-triangular scale factor:

```{code-cell} python
@parameter_dataclass
class Amplitudes:
    a: float
    b: float


prior = ai.Gaussian(mean=Amplitudes(a=1.0, b=-1.0), scale_tril=jnp.diag(jnp.array([2.0, 0.5])))


def log_likelihood(t):
    """Given ONE pair of amplitudes, return the log likelihood of the measurement 0.7."""
    return norm.logpdf(0.7, t.a + 2 * t.b, 0.3)


m = ai.marginalize(log_likelihood, over=prior, rule=ai.GaussianQuadratic())
m
```

The log evidence is $-2.0165$, the log density of 0.7 under $N(-1, 5.09)$, and the posterior
means of $a$ and $b$ are 2.336 and $-0.833$:

```{code-cell} python
m.log_value, m.posterior.mean.a, m.posterior.mean.b
```

`GaussianQuadratic` is exact when the log integrand is quadratic in the coordinates of the
Gaussian. Choosing it asserts that; astroinfer does not try to prove it.
`GaussianQuadratic(check_points=8)` compares the integrand with its quadratic model at 8 fixed
points, which catches mistakes but proves nothing. A quadratic that cannot be integrated, one
that grows faster than the prior falls, gives `valid=False`. Nothing is regularized.
`GaussianQuadratic` integrates against an `ai.Gaussian` or a NumPyro `Normal` or
`MultivariateNormal`; for a typed value, build the prior with `ai.Gaussian`.

### Writing a marginalization rule

A rule implements `marginalize_single(log_fn, measure, *, key=None)` for ONE integrand and ONE
measure, and may implement `log_integral_single` with the same arguments when the integral alone
is cheaper. Here is the algebra of `GaussianQuadratic`. A Gaussian with mean $m$ and scale factor
$L$ is $x = m + L z$ with $z \sim N(0, I)$, so the integrand becomes
$g(z) = c + b^\top z + \tfrac12 z^\top H z$, and with $P = I - H$,

$$\log Z = c + \tfrac12 b^\top P^{-1} b - \tfrac12 \log\det P, \qquad z \mid g \sim N(P^{-1} b, P^{-1}).$$

`ai.VectorLayout` packs a typed value into its vector of coordinates and back:

```{code-cell} python
from jax.scipy.linalg import cho_solve, solve_triangular


class MyGaussianQuadratic(ai.MarginalizationRule):
    """Exact integral of exp(log_fn) against ONE Gaussian, for quadratic log_fn."""

    @property
    def stochastic(self):
        return False

    def marginalize_single(self, log_fn, measure, *, key=None):
        """Given ONE quadratic log integrand and ONE Gaussian, return ONE marginal."""
        layout = ai.VectorLayout.from_template(measure.mean)
        m, L = layout.pack(measure.mean), measure.scale_tril

        def g(z):
            return log_fn(layout.unpack(m + L @ z))

        zero = jnp.zeros(layout.size)
        c, b = jax.value_and_grad(g)(zero)
        H = jax.hessian(g)(zero)
        chol = jnp.linalg.cholesky(jnp.eye(layout.size) - H)
        w = solve_triangular(chol, b, lower=True)
        z_mean = solve_triangular(chol.T, w, lower=False)
        log_z = c + 0.5 * w @ w - jnp.sum(jnp.log(jnp.diag(chol)))
        covariance = L @ cho_solve((chol, True), L.T)
        posterior = ai.Gaussian(layout.unpack(m + L @ z_mean), jnp.linalg.cholesky(covariance))
        return ai.Marginal(log_z, posterior, jnp.isfinite(log_z))


ai.marginalize(log_likelihood, over=prior, rule=MyGaussianQuadratic()).log_value
```

The result is the same $-2.0165$. The rule uses Cholesky factors and solves, never an explicit
inverse. Without a `log_integral_single` of its own, `ai.log_integrate(log_f, over=...,
rule=MyGaussianQuadratic())` calls `marginalize_single` and keeps the log value.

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

The marginal holds the log evidence of each event, $-2.016$, $-2.617$ and $-2.126$, and the
posterior, a Gaussian over the amplitudes with the `event` axis. Its draws, one colour per event,
against the prior:

```{code-cell} python
post_draws = per_event.posterior.sample(key=0, N=2000, axis="draw")
ai.corner_plot([prior.sample(key=1, N=2000)] + [post_draws.isel(event=e) for e in range(3)],
               labels=["prior", "y = 0.7", "y = 2.0", "y = -3.0"])
```

Each measurement constrains $a + 2b$, so each posterior is a narrow band along a line of slope
$-1/2$ in the $(a, b)$ panel.

## Linear Gaussian factors

When the measurement is linear in the coefficients, $y = A\beta + \epsilon$ with Gaussian noise of
covariance $C$, the log likelihood is a *Gaussian factor*,
$\log f(\beta) = c - \tfrac12\lVert \tilde y - \tilde A\beta\rVert^2$, with $\tilde y$ and
$\tilde A$ whitened by the noise. `ai.GaussianFactor.from_observation(data, design, covariance)`
builds it from a covariance operator (`ai.DiagonalCovariance`, `ai.CholeskyCovariance` or
`ai.LowRankCovariance`), and `marginalize(prior=...)` integrates it exactly against a Gaussian
prior over a coefficient vector, by QR rather than by a Hessian:

```{code-cell} python
factor = ai.GaussianFactor.from_observation(
    jnp.array([0.7]), jnp.array([[1.0, 2.0]]), ai.DiagonalCovariance(jnp.array([0.09])))
vector_prior = ai.Gaussian(mean=jnp.array([1.0, -1.0]), scale_tril=jnp.diag(jnp.array([2.0, 0.5])))
exact = factor.marginalize(prior=vector_prior)
exact.log_value, exact.posterior.mean
```

This is the same model as above, with the same log evidence $-2.0165$ and posterior means 2.336
and $-0.833$. Factors of conditionally independent measurements of the same coefficients combine
with `ai.GaussianFactor.combine`, `compress()` replaces a factor by its QR-reduced form with the
same quadratic, and `embed` places a factor of a few coefficients into a longer coefficient
vector. `marginalize(prior=None)` integrates with a flat prior; that integral exists only when the
design has full column rank, and here, with one measurement of two coefficients, it gives
`valid=False`.

## Overlaps

The overlap $\int p(x)\,q(x)\,dx$ of two densities is `ai.log_overlap(p, q, rule=...)`, which is
`ai.log_integrate(ai.log_density(p), over=q, rule=...)`. `ai.log_density(p)` is a callable that
keeps `p`, so a rule can read its parameters instead of treating it as an opaque function. For two
Gaussians, `GaussianQuadratic` computes it exactly. The truncated Gaussians of the
`astroinfer-tgmm` package, which have independent coordinates truncated to a box, come with
`TruncatedGaussianOverlap`, which computes the overlap of two of them in closed form:

```{code-cell} python
from astroinfer_tgmm import TruncatedGaussian, TruncatedGaussianOverlap

p = TruncatedGaussian(mean=0.0, scale=1.0, lower=-1.0, upper=2.0)
q = TruncatedGaussian(mean=0.5, scale=0.5, lower=0.0, upper=3.0)
ai.marginalize(ai.log_density(p), over=q, rule=TruncatedGaussianOverlap())
```

The log overlap is $-0.963$. Boxes that do not intersect give $-\infty$, and the posterior of such
a pair has NaN parameters; `Marginal.valid` is then False.

`ai.MixtureOverlap(component_rule)` lifts a rule for one pair of components to mixtures,
$\int (\sum_k a_k p_k)(\sum_l b_l q_l)\,dx = \sum_{kl} a_k b_l \int p_k q_l\,dx$. The component rule
is written for ONE pair; the lifting applies it to every pair:

```{code-cell} python
density = ai.mixture(
    TruncatedGaussian(mean=ai.with_axes(jnp.array([-1.0, 1.0]), ("component",)),
                      scale=0.5, lower=-2.0, upper=3.0),
    weights=jnp.array([0.3, 0.7]),
)
measure = ai.mixture(
    TruncatedGaussian(mean=ai.with_axes(jnp.array([0.0, 2.0, 0.5]), ("component",)),
                      scale=0.8, lower=-2.0, upper=3.0),
    weights=jnp.array([0.2, 0.5, 0.3]),
)
both = ai.marginalize(ai.log_density(density), over=measure,
                      rule=ai.MixtureOverlap(TruncatedGaussianOverlap()))
both
```

The log overlap is $-1.461$, and the posterior is a mixture of the six normalized pairwise
products, weighted by the prior weights times the pairwise overlaps. Stratified Gauss-Legendre
quadrature with 400 nodes per component gives the same number:

```{code-cell} python
ai.discretize(measure, rule=ai.Stratified(ai.Quadrature(400))).log_integrate(ai.log_density(density))
```

## Named contractions

Sums over shared axes of named arrays are `ai.contract(A, B, ..., over=...)`, and the same in log
space is `ai.log_contract(log_A, log_B, ..., over=...)`. Axes align by name and every axis other
than `over` is kept:

```{code-cell} python
Z = ai.with_axes(jnp.ones((2, 5, 3)), ("event", "mass_node", "component"))
F = ai.with_axes(jnp.ones((2, 3, 4)), ("event", "component", "population"))
ai.contract(Z, F, over="component")
```

The result has the axes `event`, `mass_node` and `population`. Both functions eliminate the axes
in `over` one at a time, multiplying only the factors that carry each axis, so the full product of
all factors over every axis is not formed when it does not have to be. `log_contract` is stable
when the factors peak at different places along `over`. The arguments must be named arrays with no
core dimensions; a plain array raises, since its axes have no names to align.
