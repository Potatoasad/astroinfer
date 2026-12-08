---
kernelspec:
  name: python3
  display_name: Python 3
---

# Distributions over parameter types

```{code-cell} python
:tags: [remove-cell]

# Show astroinfer objects with their HTML display (as Jupyter does), not the short markdown one.
get_ipython().display_formatter.formatters["text/markdown"].enabled = False
# Open every object display, so readers see the contents without having to click.
import astroinfer.display
astroinfer.display.set_options(expanded=True)
```

A *distribution* is a normalized probability law $p(x)$ over values of one type, and a
*conditional distribution* is a law $p(x\mid c)$ given one structured input $c$. In astroinfer
they are subclasses of `ai.Distribution` and `ai.ConditionalDistribution`. Measurement processes
$\mathcal{L}(d\mid\theta)$, proposals $q_\Lambda(\theta\mid d)$ and population models
$\pi(\theta\mid\Lambda)$ are conditional distributions, and so are the structured distributions,
products and mixtures described on this page. All of them draw batches of objects with `sample`
and evaluate log densities with `logpdf`.

The examples describe binaries with two masses and two spins, and a set of hyperparameters for
their population:

```{code-cell} python
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro.distributions import constraints

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass

jax.config.update("jax_enable_x64", True)

@parameter_dataclass(name="Masses", latex="m")
class Masses:
    m1: float = parameter(name="Primary mass", latex="m_1", support=constraints.positive)
    q: float = parameter(name="Mass ratio", latex="q", support=constraints.unit_interval)

@parameter_dataclass(name="Spins", latex=r"\chi")
class Spins:
    chi1: float = parameter(name="Primary spin", latex=r"\chi_1", support=constraints.unit_interval)
    chi2: float = parameter(name="Secondary spin", latex=r"\chi_2", support=constraints.unit_interval)

@parameter_dataclass(name="Binary", latex=r"\theta")
class Binary:
    masses: Masses
    spins: Spins

@parameter_dataclass(name="Hyperparameters", latex=r"\Lambda")
class Hyper:
    mu_m: float = parameter(latex=r"\mu_m")
    sigma_m: float = parameter(latex=r"\sigma_m")
    mu_chi: float = parameter(latex=r"\mu_\chi")
    sigma_chi: float = parameter(latex=r"\sigma_\chi")
```

`Binary` has two nested fields; see [Nested parameter types](parameters.md#nested-parameter-types).

## Writing a distribution

Subclass `ai.Distribution` and write the mathematics for ONE value:

| member | what it is |
|---|---|
| `output_type` | the type of the value $x$ |
| `sample_single(self, key)` | one draw of $x$, using the JAX random key `key` |
| `logpdf_single(self, value)` | the scalar $\log p(x)$ of one value |
| `from_unit_single(self, u)` and `unit_dim` | optional: one value from a vector of `unit_dim` uniform numbers (a *transport*) |

Each method is a separate capability, and you write the ones your law has. A simulator with no
density is a valid distribution. Here the two spins have a joint normal distribution with
correlation 0.8, which cannot be written field by field:

```{code-cell} python
@dataclass(eq=False)
class CorrelatedSpins(ai.Distribution):
    mean: jax.Array
    cov: jax.Array
    output_type = Spins

    def law(self):
        return dist.MultivariateNormal(self.mean, self.cov)

    def sample_single(self, key):
        x = self.law().sample(key)
        return Spins(chi1=x[0], chi2=x[1])

    def logpdf_single(self, spins):
        return self.law().log_prob(jnp.stack([spins.chi1, spins.chi2]))

correlated_spins = CorrelatedSpins(jnp.array([0.5, 0.5]), jnp.array([[0.01, 0.008], [0.008, 0.01]]))
correlated_spins
```

`sample` maps `sample_single` over the batch, with one key per draw. `N=` sets the number of
draws, which go along a new axis named `draw`:

```{code-cell} python
draws = correlated_spins.sample(key=13, N=4000)
draws, float(jnp.corrcoef(draws.chi1, draws.chi2)[0, 1])
```

The sample correlation of the 4000 draws is 0.80. The `key=` argument is required, as for
[measurement processes](measurement-processes.md#simulating-data); a distribution stores no random
state.

## Writing a conditional distribution

A conditional distribution takes ONE structured input. Subclass `ai.ConditionalDistribution`, set
`input_type` and `output_type`, and write `sample_single(self, inputs, key)` and
`logpdf_single(self, value, inputs)`. When a law depends on several things, collect them in one
parameter type. Here the spins of a binary follow a normal distribution truncated to $[0, 1]$,
whose mean is $\mu_\chi$ times the mass ratio, so the input holds the masses and the
hyperparameters:

```{code-cell} python
@parameter_dataclass(name="Spin inputs", latex="c")
class SpinInputs:
    masses: Masses
    hyper: Hyper

class SpinModel(ai.ConditionalDistribution):
    input_type = SpinInputs
    output_type = Spins

    def law(self, c):
        return dist.TruncatedNormal(c.hyper.mu_chi * c.masses.q, c.hyper.sigma_chi, low=0.0, high=1.0)

    def sample_single(self, c, key):
        key1, key2 = jax.random.split(key)
        law = self.law(c)
        return Spins(chi1=law.sample(key1), chi2=law.sample(key2))

    def logpdf_single(self, spins, c):
        law = self.law(c)
        return law.log_prob(spins.chi1) + law.log_prob(spins.chi2)

spin_model = SpinModel()
spin_model
```

The display shows the density with the symbols of its types, and one row per method. `sample`
takes the input first:

```{code-cell} python
masses = Masses(m1=jnp.array([10.0, 30.0, 60.0]), q=jnp.array([0.2, 0.5, 0.9]),
                batch_axes=("binary",))
hyper = Hyper(mu_m=30.0, sigma_m=5.0, mu_chi=0.6, sigma_chi=0.1)
inputs = SpinInputs(masses=masses, hyper=hyper)

spins = spin_model.sample(inputs, key=0, N=4)
spins
```

The three binaries give the `binary` axis and the four draws the `draw` axis. With more draws, a
corner plot shows how the spins follow the mass ratio, one colour per binary:

```{code-cell} python
many = spin_model.sample(inputs, key=0, N=2000)
ai.corner_plot([many.isel(binary=k) for k in range(3)], labels=["q = 0.2", "q = 0.5", "q = 0.9"])
```

`logpdf` takes the value first and then the input, and gives one value per draw:

```{code-cell} python
spin_model.logpdf(spins, inputs)
```

## Batching

`sample` and `logpdf` call the single methods once per element of the batch. The batch axes of
the value and the input align by name: the same name pairs element by element, different names
give every combination, and an axis that only one argument has is shared by the other. [Named
axes](named-axes.md) describes these rules. `N` appends its draw axis after the axes of the input,
so `logpdf(sample(c, N=n), c)` always lines up.

Five spin values on their own axis `grid` meet the three binaries on the axis `binary`, so
`logpdf` evaluates every combination, a $5\times 3$ array:

```{code-cell} python
grid = Spins(chi1=ai.with_axes(jnp.linspace(0.1, 0.9, 5), ("grid",)), chi2=0.3)
spin_model.logpdf(grid, inputs)
```

Batches made without names get positional names, `#0` for the last batch dimension, and so align
from the right as NumPy arrays do. Five unnamed spin values against three unnamed binaries
therefore collide on `#0`:

```{code-cell} python
:tags: [raises-exception]

unnamed = SpinInputs(masses=Masses(m1=jnp.array([10.0, 30.0, 60.0]), q=jnp.array([0.2, 0.5, 0.9])),
                     hyper=hyper)
spin_model.logpdf(Spins(chi1=jnp.linspace(0.1, 0.9, 5), chi2=0.3), unnamed)
```

Name independent batches before combining them. Here two values of the hyperparameters, on their
own axis, meet the three binaries:

```{code-cell} python
two_hypers = Hyper(mu_m=30.0, sigma_m=5.0, mu_chi=ai.with_axes(jnp.array([0.2, 0.8]), ("hyper",)),
                   sigma_chi=0.1)
spin_model.sample(SpinInputs(masses=masses, hyper=two_hypers), key=1, N=5)
```

The draws have the axes `binary`, `hyper` and `draw`, of sizes 3, 2 and 5.
[Sharp bits](../sharp-bits.md) has more examples of batches that align by accident.

## Binding the input

`condition(inputs)` binds the input and returns an ordinary distribution, with the batch axes of
the input:

```{code-cell} python
given = spin_model.condition(inputs)
given
```

It draws the same values as the conditional distribution for the same key, and gives the same
log density:

```{code-cell} python
a = given.sample(key=2)
b = spin_model.sample(inputs, key=2)
bool(jnp.all(a.chi1 == b.chi1)), bool(jnp.allclose(given.logpdf(spins), spin_model.logpdf(spins, inputs)))
```

Binding only records the input. It draws nothing and uses no randomness. There is no partial
binding: to fix the masses and leave the hyperparameters free, write a Python function of the
hyperparameters that builds the input and calls `condition`.

## Distributions as JAX values

Distributions are immutable JAX pytrees. A dataclass field holding an array, a parameter object, a
`NamedArray` or another law is a leaf that JAX traces; a Python callable or another structural
choice is fixed configuration. Write fields that should change from call to call as `jnp` arrays.
Because the input is an argument, a function of the hyperparameters can be compiled once and
called with new values without recompiling:

```{code-cell} python
@jax.jit
def total_log_density(hyper):
    return spin_model.logpdf(spins, SpinInputs(masses=masses, hyper=hyper)).sum()

total_log_density(hyper), jax.grad(total_log_density)(hyper).mu_chi
```

Do not assign to the attributes of a distribution after making it; make a new one instead.

## Distribution-valued functions

Often the natural way to write a conditional distribution is a function that returns ONE
distribution for ONE input. `ai.conditional(factory, input_type=, output_type=)` turns such a
function into a conditional distribution, taking its sampling and density from the law the
function returns:

```{code-cell} python
def spins_given(c):
    """Given ONE input, return ONE distribution over Spins."""
    return spin_model.condition(c)

spins_fn = ai.conditional(spins_given, input_type=SpinInputs, output_type=Spins)
bool(jnp.allclose(spins_fn.logpdf(spins, inputs), spin_model.logpdf(spins, inputs)))
```

The function may return an astroinfer distribution or a NumPyro distribution. It should be pure
and should not capture batched arrays from the surrounding code; put those in the input, so that
they are batched and aligned like any other input.

## Structured distributions

Many laws over a parameter type can be written one field at a time. Every parameter type has a
class method `distribution(**fields)` that returns a *structured distribution*, with one
independent law per field. Each keyword names a field and gives a NumPyro distribution, an
astroinfer distribution over the field's type, or a fixed value (see
[Fixed fields](#fixed-fields)). A uniform prior on the primary mass and the mass ratio:

```{code-cell} python
mass_prior = Masses.distribution(m1=dist.Uniform(5.0, 100.0), q=dist.Uniform(0.1, 1.0))
mass_prior
```

`sample` returns `Masses` objects:

```{code-cell} python
m = mass_prior.sample(key=0, N=1000)
m
```

The log density is the sum of the fields' log densities:

```{code-cell} python
m0 = Masses(m1=30.0, q=0.5)
mass_prior.logpdf(m0), dist.Uniform(5.0, 100.0).log_prob(30.0) + dist.Uniform(0.1, 1.0).log_prob(0.5)
```

Both are $-4.449$, the logarithm of $1/(95 \times 0.9)$.

Every field must be given, either here or as a default in the dataclass. A missing field raises
an error that names it, here `Masses.q`:

```{code-cell} python
:tags: [raises-exception]

Masses.distribution(m1=dist.Uniform(5.0, 100.0))
```

The fields are independent, so a law in which fields depend on each other is either a
[conditional product](#conditional-products) or a `Distribution` subclass such as
`CorrelatedSpins`.

### Fields with core axes

A NumPyro distribution describes one value of its field. For a field with core axes, the
trailing batch dimensions of the NumPyro distribution become its event dimensions: the structured
distribution applies `.to_event` for you, with one event dimension per core axis. Here a star has
a velocity with one core axis, and a normal distribution with batch shape `(3,)` describes one
velocity vector:

```{code-cell} python
@parameter_dataclass(name="Star")
class Star:
    mass: float
    velocity: jax.Array = parameter(index=("direction",))

star_prior = Star.distribution(mass=dist.LogNormal(0.0, 1.0),
                               velocity=dist.Normal(jnp.zeros(3), 1.0))
stars = star_prior.sample(key=0, N=2)
stars, star_prior.logpdf(stars)
```

The log density has one value per star, the sum over the three components of the velocity. A
distribution that already has the event shape, such as a `MultivariateNormal`, is left as it is.
A law with too few dimensions for the field raises an error:

```{code-cell} python
:tags: [raises-exception]

Star.distribution(mass=dist.LogNormal(0.0, 1.0), velocity=dist.Normal(0.0, 1.0)).sample(key=0)
```

### Fixed fields

A field given a value instead of a distribution is a *fixed field*. It is not random: every draw
holds the given value, and it adds nothing to the log density. A field that is left out but has a
default in the dataclass is fixed at its default. Here the secondary spin is fixed at zero:

```{code-cell} python
spin_prior = Spins.distribution(chi1=dist.Uniform(0.0, 1.0), chi2=0.0)
spin_prior.sample(key=1, N=3).chi2
```

The fixed field stays a single stored value however many draws there are. `logpdf` of an object
whose fixed fields differ from the declared values is $-\infty$, since the distribution gives such
an object zero probability:

```{code-cell} python
spin_prior.logpdf(Spins(chi1=jnp.array([0.4, 0.4]), chi2=jnp.array([0.0, 0.1])))
```

The first object matches the fixed value and gets the log density of $\chi_1$ alone, 0; the
second, with $\chi_2 = 0.1$, gets $-\infty$.

### Nested fields

A nested field takes any distribution over its own type: a structured distribution, a
`Distribution` subclass, or a fixed object of that type:

```{code-cell} python
binary_prior = Binary.distribution(
    masses=mass_prior,
    spins=Spins.distribution(chi1=dist.Beta(2.0, 5.0), chi2=dist.Beta(2.0, 5.0)),
)
binary_prior
```

A corner plot of draws has one panel per pair of array fields, nested ones included:

```{code-cell} python
ai.corner_plot(binary_prior.sample(key=2, N=2000))
```

The correlated spins above can take the place of the independent ones, and draws from the two
show the correlation:

```{code-cell} python
with_correlated_spins = Binary.distribution(masses=mass_prior, spins=correlated_spins)
ai.corner_plot([with_correlated_spins.sample(key=13, N=4000).spins,
                binary_prior.sample(key=2, N=4000).spins],
               labels=["correlated spins", "independent fields"])
```

A nested field can also be fixed to one object:

```{code-cell} python
non_spinning = Binary.distribution(masses=mass_prior, spins=Spins(chi1=0.0, chi2=0.0))
non_spinning.sample(key=0, N=2)
```

### Independent copies

`law.iid(n)` is a distribution whose one draw is `n` independent draws of `law`. It differs from
`law.sample(key=..., N=n)`, which returns `n` draws of `law` along a new batch axis: the `n`
copies of `iid` are one object, which a nested field with an `index` can hold. A binary of two
black holes drawn from the same law is:

```{code-cell} python
@parameter_dataclass(name="Black hole", latex=r"\theta")
class BlackHole:
    mass: float = parameter(name="Mass", latex="m")
    spin: jax.Array = parameter(name="Spin", latex=r"\vec\chi", index="xyz")

@parameter_dataclass(name="Black hole pair", latex=r"\theta")
class BlackHolePair:
    blackholes: BlackHole = parameter(name="Black holes", index="member")
    distance: float = parameter(name="Distance", latex="D")

blackhole = BlackHole.distribution(mass=dist.LogNormal(3.0, 0.3),
                                   spin=dist.Normal(jnp.zeros(3), 0.2))
pair_prior = BlackHolePair.distribution(blackholes=blackhole.iid(2),
                                        distance=dist.Uniform(10.0, 1000.0))
pair_prior
```

The density of a pair is $p(\theta_1)\,p(\theta_2)$, with both black holes drawn from the same
law and independent keys. In a batch of 1000 pairs, the two black holes are a dimension of each
pair, after the batch axis and before the three spin components, and there is one log density
per pair:

```{code-cell} python
pairs = pair_prior.sample(key=0, N=1000)
pairs.batch_shape, pairs.blackholes.mass.shape, pairs.blackholes.spin.shape, pair_prior.logpdf(pairs).shape
```

The number of copies can be a shape, such as `iid((3, 4))`, and `axis=` names the dimensions;
in a nested field the names must be those of its `index`, and the number of dimensions must
match. A conditional distribution stays conditional, and every copy is drawn given the same
input. With a transport from uniforms, each copy takes its own block of the uniform coordinates,
so `blackhole.iid(2)` has `unit_dim` twice that of `blackhole`.

## Conditional products

`ai.product(outer, kernel, combine=T)` is the law $p(x, y) = p(x)\,K(y\mid x)$: it draws $x$ from
`outer`, then $y$ from the law the kernel gives at that $x$, and `combine(x, y)` assembles one
value. The kernel is a conditional distribution whose input is the output of `outer`, or a
function of one $x$ that returns one law. Here the mass ratio is bounded below so that the
secondary mass, $q\,m_1$, is at least 5, and `combine=Masses` builds the masses from $m_1$ and
$q$:

```{code-cell} python
masses_above_5 = ai.product(dist.Uniform(5.0, 100.0), lambda m1: dist.Uniform(5.0 / m1, 1.0),
                            combine=Masses)
m = masses_above_5.sample(key=3, N=10_000)
float(jnp.min(m.q * m.m1))
```

The smallest secondary mass in 10,000 draws is 5.003. In a corner plot the bound shows as the
empty region of small $q$ at small $m_1$:

```{code-cell} python
ai.corner_plot(m)
```

The log density is $\log p(m_1) + \log p(q\mid m_1)$. At $m_1 = 50$ the mass ratio is uniform on
$[0.1, 1]$, so the density is the same as that of `mass_prior`:

```{code-cell} python
masses_above_5.logpdf(Masses(m1=50.0, q=0.5))
```

Products nest. Here heavier binaries have smaller primary spins: the kernel is a function of one
`Masses` object that returns a structured distribution over the spins:

```{code-cell} python
mass_dependent_spins = ai.product(
    masses_above_5,
    lambda masses: Spins.distribution(chi1=dist.Beta(2.0, 2.0 + masses.m1 / 10.0),
                                      chi2=dist.Beta(2.0, 5.0)),
    combine=Binary,
)
theta = mass_dependent_spins.sample(key=14, N=3000)
ai.corner_plot(theta, fields=["masses.m1", "spins.chi1", "spins.chi2"])
```

The density needs to split a value back into $(x, y)$. That is possible when `combine` is a
parameter type with two fields, the first holding $x$ and the second $y$, as `Masses` and `Binary`
are here. For any other `combine` the product can be sampled but has no density, and `logpdf`
raises `NotImplementedError`. The density formula assumes that `combine` only puts the coordinates
side by side; a combination that changes coordinates would also need a Jacobian, which the product
does not add. When both factors have a transport, so does the product, with `unit_dim` the sum of
theirs:

```{code-cell} python
masses_above_5.unit_dim, mass_dependent_spins.unit_dim
```

### Conditional products over a measure

When `outer` is a discrete measure, `ai.product(outer, kernel, combine=T, rule=r)` discretizes
the kernel's law at every point of the measure with the rule `r`, and returns the discrete measure
of $\mu(dx)\,K(dy\mid x)$. Its integration axes are those of the outer measure followed by those of
the rule. Here eight matched quadrature nodes per mass coordinate meet 16 Monte Carlo draws of the
spins at each node:

```{code-cell} python
mass_nodes = ai.discretize(mass_prior, rule=ai.Quadrature(8, family="matched", axes=("m1_node", "q_node")))
spin_kernel = lambda masses: Spins.distribution(chi1=dist.Beta(2.0, 2.0 + masses.m1 / 10.0),
                                                chi2=dist.Beta(2.0, 5.0))
nu = ai.product(mass_nodes, spin_kernel, combine=Binary, rule=ai.MonteCarlo(16), key=0)
nu, nu.integrate(lambda b: b.spins.chi1)
```

The measure has $8\times 8\times 16$ points, and the mean primary spin under it is 0.247.
`share_over=` names outer axes along which the kernel's base random numbers are shared.
[Integration](integration.md#numerical-products) covers numerical products in more detail.

## Laws that depend on hyperparameters

A population is a law over binaries for each set of hyperparameters. Write a function that builds
the law for ONE set of hyperparameters, and wrap it with `ai.conditional`. Here the primary mass
is a truncated normal whose mean and width are hyperparameters, and so are the spins:

```{code-cell} python
def binary_population(L):
    """Given ONE set of hyperparameters, return ONE distribution over binaries."""
    masses = ai.product(dist.TruncatedNormal(L.mu_m, L.sigma_m, low=5.0, high=100.0),
                        lambda m1: dist.Uniform(5.0 / m1, 1.0), combine=Masses)
    chi = dist.TruncatedNormal(L.mu_chi, L.sigma_chi, low=0.0, high=1.0)
    return Binary.distribution(masses=masses, spins=Spins.distribution(chi1=chi, chi2=chi))

population = ai.conditional(binary_population, input_type=Hyper, output_type=Binary)
population
```

The hyperparameters follow the batching rules. Two values of $\mu_m$ on a named axis give two
batches of draws:

```{code-cell} python
two_mass_scales = Hyper(mu_m=ai.with_axes(jnp.array([20.0, 60.0]), ("hyper",)), sigma_m=5.0,
                        mu_chi=0.3, sigma_chi=0.1)
theta = population.sample(two_mass_scales, key=5, N=2000)
ai.corner_plot([theta.isel(hyper=0).masses, theta.isel(hyper=1).masses],
               labels=["mu_m = 20", "mu_m = 60"])
```

The primary masses of the two batches centre on 20 and 60. With one set of hyperparameters,
`logpdf` of draws gives one value per draw:

```{code-cell} python
Lambda = Hyper(mu_m=30.0, sigma_m=5.0, mu_chi=0.3, sigma_chi=0.1)
population.logpdf(population.sample(Lambda, key=6, N=3), Lambda)
```

A conditional distribution written as a class can be used inside such a function through
`condition`. Here the spins come from a class conditioned on the hyperparameters, which takes the
place of `Spins.distribution(...)`:

```{code-cell} python
class SpinPopulation(ai.ConditionalDistribution):
    input_type = Hyper
    output_type = Spins

    def law(self, hyper):
        return dist.TruncatedNormal(hyper.mu_chi, hyper.sigma_chi, low=0.0, high=1.0)

    def sample_single(self, hyper, key):
        key1, key2 = jax.random.split(key)
        return Spins(chi1=self.law(hyper).sample(key1), chi2=self.law(hyper).sample(key2))

    def logpdf_single(self, spins, hyper):
        return self.law(hyper).log_prob(spins.chi1) + self.law(hyper).log_prob(spins.chi2)

def with_spin_class(L):
    masses = ai.product(dist.TruncatedNormal(L.mu_m, L.sigma_m, low=5.0, high=100.0),
                        lambda m1: dist.Uniform(5.0 / m1, 1.0), combine=Masses)
    return Binary.distribution(masses=masses, spins=SpinPopulation().condition(L))

population_2 = ai.conditional(with_spin_class, input_type=Hyper, output_type=Binary)
theta = population.sample(Lambda, key=8, N=4)
population_2.logpdf(theta, Lambda) - population.logpdf(theta, Lambda)
```

The differences are zero, because the two populations have the same density.

## Independent products

`ai.product(a, b, ...)` is the independent product $p(x_a, x_b) = p_a(x_a)\,p_b(x_b)$. With
positional components the output is a tuple; with keyword components it is a dict:

```{code-cell} python
masses_and_spins = ai.product(masses=mass_prior, spins=correlated_spins)
draws = masses_and_spins.sample(key=9, N=3)
draws.keys(), masses_and_spins.logpdf(draws)
```

The output of a product is a tuple or a dict, not a `Binary`. When every component is over a
field of one parameter type, as here, `Binary.distribution(masses=..., spins=...)` gives the same
density with a `Binary` as its output. A conditional chain is not an independent product; write it
as a [conditional product](#conditional-products).

`ai.product`, `ai.mixture` and `ai.conditional` have namesakes in `astroinfer.generative` (see
[Population models](population-models.md)), which work on named scalar variables rather than on
parameter types.

## Mixtures

`ai.mixture(components, weights=w)` is the mixture $p(x) = \sum_k w_k\,p_k(x)$ of distributions
over one output type. Here 70% of binaries have small spins and 30% have large ones:

```{code-cell} python
small = Spins.distribution(chi1=dist.Beta(2.0, 8.0), chi2=dist.Beta(2.0, 8.0))
large = Spins.distribution(chi1=dist.Beta(8.0, 2.0), chi2=dist.Beta(8.0, 2.0))
spin_mixture = ai.mixture([small, large], weights=jnp.array([0.7, 0.3]))
spin_mixture
```

The weights must be finite and nonnegative, and are normalized to sum to one. The log density
marginalizes over the component with `logsumexp`, so it is differentiable with respect to the
weights. `logits=` instead of `weights=` gives unnormalized log weights:

```{code-cell} python
s0 = Spins(chi1=0.2, chi2=0.9)
same = ai.mixture([small, large], logits=jnp.log(jnp.array([0.7, 0.3])) + 1.0)
unnormalized = ai.mixture([small, large], weights=jnp.array([7.0, 3.0]))
spin_mixture.logpdf(s0), same.logpdf(s0), unnormalized.logpdf(s0)
```

All three give $-7.162$, since neither a constant added to every logit nor a common factor of the
weights changes the normalized weights.

A draw picks one component for the whole object, so both spins of a binary come from the same
component:

```{code-cell} python
s = spin_mixture.sample(key=10, N=20_000)
float(jnp.mean(s.chi1 > 0.5)), float(jnp.corrcoef(s.chi1, s.chi2)[0, 1])
```

About 31% of primary spins are above 0.5, and the two spins have a correlation coefficient of
0.84, although each component draws them independently. The corner plot shows the two components
as two clumps, with no draws mixing a small and a large spin:

```{code-cell} python
ai.corner_plot(s)
```

A product of two mixtures would instead pick a component for each factor separately and lose
this correlation. The components must have the same output type and draw objects with the same
leaf shapes.

### Weights that depend on an input

`weights` (or `logits`) may be a function of ONE input, declared with `input_type=`. The mixture
is then a conditional distribution of that input. Here the fraction of binaries with large spins
rises with the primary mass, with a steepness `alpha`; a function of `alpha` builds the mixture:

```{code-cell} python
def spins_by_mass(alpha):
    def weights(masses):
        w = jax.nn.sigmoid(alpha * (masses.m1 - 40.0))
        return jnp.stack([1.0 - w, w])
    return ai.mixture([small, large], weights=weights, input_type=Masses)

spins_by_mass(0.5)
```

Spins drawn for 5000 binaries from the mass prior follow their masses:

```{code-cell} python
m = mass_prior.sample(key=11, N=5000)
s = spins_by_mass(0.5).sample(m, key=12)
float(s.chi1[m.m1 < 30].mean()), float(s.chi1[m.m1 > 50].mean())
```

The mean primary spin is 0.20 below 30 solar masses and 0.80 above 50. Putting the masses and
spins into one `Binary` shows the switch:

```{code-cell} python
ai.corner_plot(Binary(masses=m, spins=s), fields=["masses.m1", "spins.chi1"])
```

The joint log density of the masses and spins is the sum of the two log densities, and its
gradient with respect to `alpha` is finite:

```{code-cell} python
def log_joint(alpha):
    return jnp.sum(mass_prior.logpdf(m) + spins_by_mass(alpha).logpdf(s, m))

jax.grad(log_joint)(0.5)
```

The components may themselves be conditional distributions with the same input type; they are
conditioned on the same input as the weights.

### Batches of components

Components of one kind can be given as one distribution batched along a named axis, the
*component axis*. The mixture consumes this axis: it describes one value, however many components
it has. Here `ai.map` makes three beta spin distributions from three shape parameters:

```{code-cell} python
@dataclass(eq=False)
class BetaSpins(ai.Distribution):
    a: jax.Array
    output_type = Spins

    def sample_single(self, key):
        key1, key2 = jax.random.split(key)
        law = dist.Beta(self.a, 10.0 - self.a)
        return Spins(chi1=law.sample(key1), chi2=law.sample(key2))

    def logpdf_single(self, spins):
        law = dist.Beta(self.a, 10.0 - self.a)
        return law.log_prob(spins.chi1) + law.log_prob(spins.chi2)

shapes = ai.with_axes(jnp.array([2.0, 5.0, 8.0]), ("component",))
components = ai.map(lambda a: BetaSpins(a=a), shapes)
three = ai.mixture(components, weights=jnp.array([0.5, 0.3, 0.2]))
three
```

Draws from the mixture next to draws from each component show the mixture as the weighted sum of
the three:

```{code-cell} python
component_draws = components.sample(key=16, N=3000)
ai.corner_plot([three.sample(key=15, N=6000)] + [component_draws.isel(component=k) for k in range(3)],
               labels=["mixture", "a = 2", "a = 5", "a = 8"])
```

`axis=` names a component axis other than `component`.

The weights may be a `NamedArray` with the component axis. Any other axes of the weights or the
components become batch axes of the mixture. This describes, for example, one fitted mixture per
event:

```{code-cell} python
per_event = ai.map(lambda a: BetaSpins(a=a), ai.with_axes(
    jnp.array([[2.0, 5.0, 8.0], [3.0, 4.0, 6.0]]), ("event", "component")))
w = ai.with_axes(jnp.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]]), ("event", "component"))
event_mixtures = ai.mixture(per_event, weights=w)
event_mixtures.batch_axes
```

The weights and components carry the `event` axis, so the mixture does too: one mixture per
event. Its log density pairs each event's spins with that event's mixture:

```{code-cell} python
s = Spins(chi1=jnp.array([0.2, 0.6]), chi2=jnp.array([0.3, 0.5]), batch_axes=("event",))
event_mixtures.logpdf(s)
```

The result is a `NamedArray` with one value per event. Weights and components may depend on
different axes; the components are not copied along the axes of the weights to store them.

## Missing operations

A distribution supports up to three computations: drawing a sample (`sample_single`), evaluating
a log density (`logpdf_single`) and mapping a point of the unit hypercube to a value
(`from_unit_single`, a transport with `unit_dim` uniform coordinates per value). `unit_dim` is
`None` when a law has no transport. A NumPyro distribution has a transport when NumPyro gives its
inverse CDF, a multivariate normal has one too, and so do scalar laws with finite bounds. A
structured distribution or a conditional product has one when all its parts do. `CorrelatedSpins`
has none, because it does not define `from_unit_single`:

```{code-cell} python
mass_prior.unit_dim, correlated_spins.unit_dim, spin_mixture.unit_dim
```

A mixture never has a transport, because the choice of component is a discontinuous function of
the uniform coordinates. Rules that need a transport, such as `ai.Sobol`, split a mixture into
its components instead (see [Integration](integration.md)). An operation that needs a missing
capability raises `NotImplementedError` with the class and the operation (`ai.CapabilityError` is
another name for it):

```{code-cell} python
:tags: [raises-exception]

spin_mixture.from_unit(jnp.full(4, 0.5))
```

## Products of densities over the same object

`ai.product` multiplies distributions over different objects. A product of two densities over the
same object, $p(x) \propto p_a(x)\,p_b(x)$, is not a class in astroinfer. Write it as the sum of
the log densities instead. Here a uniform mass prior is combined with a second, independent
constraint on the same masses:

```{code-cell} python
constraint = Masses.distribution(m1=dist.Normal(35.0, 5.0), q=dist.Beta(5.0, 2.0))

def log_combined(m):
    return mass_prior.logpdf(m) + constraint.logpdf(m)

log_combined(Masses(m1=jnp.array([20.0, 35.0, 120.0]), q=0.7))
```

The third value, $-150.7$, is finite although 120 is outside the uniform prior: NumPyro's
`Uniform` does not check its bounds when it evaluates a log density, so a value outside the
support has to be excluded by the model or by the support of the field. The sum leaves out the
normalizing constant $\int p_a(x)\,p_b(x)\,dx$. That is harmless only when the constant does not
depend on anything being inferred; when $p_a$ or $p_b$ depends on hyperparameters, so does the
constant, and the sum is then not the log density of the product.

In a NumPyro model whose masses are drawn from `mass_prior`, add the second log density with
`ai.factor`, which passes it to `numpyro.factor`:

```py
# inside a NumPyro model, with `masses` a Masses object drawn from mass_prior
ai.factor("mass_constraint", constraint.logpdf(masses))
```

[NumPyro models](numpyro-models.md) shows how to use these distributions inside NumPyro models,
with `ai.sample`, `ai.factor` and `ai.infer`.
