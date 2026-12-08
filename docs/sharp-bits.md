---
kernelspec:
  name: python3
  display_name: Python 3
---

# Sharp bits

```{code-cell} python
:tags: [remove-cell]

# Show astroinfer objects with their HTML display (as Jupyter does), not the short markdown one.
get_ipython().display_formatter.formatters["text/markdown"].enabled = False
# Open every object display, so readers see the contents without having to click.
import astroinfer.display
astroinfer.display.set_options(expanded=True)
```

This page collects behaviour of astroinfer that tends to surprise new users. Each section shows
the code that goes wrong, the result, the reason, and what to do instead.

The examples use the source and camera from the [quickstart](quickstart.md):

```{code-cell} python
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

import astroinfer as ai
from astroinfer import MeasurementProcess, parameter, parameter_dataclass

jax.config.update("jax_enable_x64", True)

@parameter_dataclass(name="Source", latex=r"\theta")
class Source:
    x: float = parameter(name="Position [arcsec]", latex="x")
    flux: float = parameter(name="Flux", latex="f")

@parameter_dataclass(name="Measurement", latex="d")
class Measurement:
    x_hat: float = parameter(name="Measured position [arcsec]", latex=r"\hat x")
    flux_hat: float = parameter(name="Measured flux", latex=r"\hat f")

@dataclass
class Camera(MeasurementProcess):
    sigma_x: float = 0.1
    sigma_flux: float = 0.3

    parameter_type = Source
    data_type = Measurement

    def sample_single(self, theta, key):
        key_x, key_flux = jax.random.split(key)
        return Measurement(x_hat=theta.x + self.sigma_x * jax.random.normal(key_x),
                           flux_hat=theta.flux + self.sigma_flux * jax.random.normal(key_flux))

    def logpdf_single(self, d, theta):
        norm = jax.scipy.stats.norm
        return (norm.logpdf(d.x_hat, theta.x, self.sigma_x)
                + norm.logpdf(d.flux_hat, theta.flux, self.sigma_flux))

camera = Camera()
src = Source(x=0.2, flux=3.0)
sources = Source(x=jnp.array([-0.5, 0.0, 0.5]), flux=2.0)
```

## Parameter objects are frozen

Assigning to a field raises an error:

```{code-cell} python
:tags: [raises-exception]

src.x = 1.0
```

`@parameter_dataclass` makes frozen dataclasses unless you pass `frozen=False`. To change a field
of a frozen object, make a new object with `replace`, which keeps the axes of the fields you do
not change:

```{code-cell} python
src.replace(x=1.0)
```

## Parameter objects have no arithmetic

Adding two sources, or multiplying one by a number, raises an error:

```{code-cell} python
:tags: [raises-exception]

2 * src
```

The sum of two physical objects is often meaningless (two sources do not add to a third source
at the summed position), so parameter types do not define `+`, `-`, `*` or `/`. Write the
arithmetic on the fields, and build the new object with `replace`, or map a function of one
object over the batch:

```{code-cell} python
sources.replace(flux=2 * sources.flux), ai.map(lambda s: s.replace(flux=2 * s.flux), sources)
```

The first result keeps `flux` as one number for the whole batch; the second has computed it once
per source.

## A broadcast field is stored as given

A field given as a single number stays a single number, even when the other fields make the
object a batch:

```{code-cell} python
sources.batch_shape, sources.flux, jnp.shape(sources.flux)
```

`sample` and `logpdf` broadcast the fields when they need to, so the object does not store
copies. When you need every field at the full batch shape, call `broadcast()`:

```{code-cell} python
sources.broadcast().flux
```

## Ordinary methods do not broadcast over a batch

A method written for one object usually fails on a batch, because the batch axes of its fields
meet the axes of its arguments:

```{code-cell} python
:tags: [raises-exception]

@parameter_dataclass
class Peak:
    centre: float = parameter()
    width: float = parameter()

    def profile(self, grid):
        return jnp.exp(-0.5 * ((grid - self.centre) / self.width) ** 2)

grid = jnp.linspace(-1.0, 1.0, 5)
Peak(centre=jnp.array([-0.5, 0.0, 0.5]), width=0.3).profile(grid)
```

`self.centre` has shape `(3,)` and `grid` has shape `(5,)`. Decorate the method with
`@batched_method`, which applies `jax.vmap` over every batch axis of `self` so that the body only
sees one object:

```{code-cell} python
@parameter_dataclass
class BatchedPeak:
    centre: float = parameter()
    width: float = parameter()

    @ai.batched_method
    def profile(self, grid):
        return jnp.exp(-0.5 * ((grid - self.centre) / self.width) ** 2)

BatchedPeak(centre=jnp.array([-0.5, 0.0, 0.5]), width=0.3).profile(grid).shape
```

The other arguments of a batched method are shared by every object, so each of the three peaks
is evaluated on the whole grid of 5 points.

## A plain array passed to `ai.map` is shared

`ai.map` maps a function over the named batch axes of its arguments. A plain JAX array has no
named axes, so every call receives all of it. Scaling each source's flux by its own factor
therefore gives every combination:

```{code-cell} python
scales = jnp.array([1.0, 2.0, 3.0])
ai.map(lambda s, f: s.flux * f, sources, scales)
```

Each of the 3 sources multiplied its flux by the whole array, giving a result of shape
`(3, 3)`. To pair the factors with the sources, give the array the batch axis of the sources:

```{code-cell} python
ai.map(lambda s, f: s.flux * f, sources, ai.with_axes(scales, sources.batch_axes))
```

A different name, such as `ai.with_axes(scales, ("scale",))`, gives every combination with a
named axis for the factors.

## `sample` needs a key

Distributions and measurement processes store no random state, so `sample` without a key is an
error:

```{code-cell} python
:tags: [raises-exception]

camera.sample(src)
```

Passing the same key twice gives the same measurement. For fresh noise, pass a fresh key, for
example by splitting one with `jax.random.split`:

```{code-cell} python
float(camera.sample(src, key=3).x_hat), float(camera.sample(src, key=3).x_hat)
```

## Unnamed batch axes line up from the right

A batch made without names gets positional axis names: `__batch0` for the last batch dimension,
`__batch1` for the one before it, and so on. Displays show them as `#0`, `#1`:

```{code-cell} python
sources.batch_axes
```

Objects combine by axis name, so two unnamed batches line up from the right, as NumPy arrays do.
Evaluating four measurements against three sources fails, because both batches have an axis
`#0` and the sizes differ:

```{code-cell} python
:tags: [raises-exception]

four = camera.sample(Source(x=jnp.zeros(4), flux=1.0), key=0)
camera.logpdf(four, sources)
```

When the sizes happen to agree, the two batches pair element by element, whether or not that was
meant. Three measurements of a different set of sources evaluate without complaint against the
three sources, one value per pair:

```{code-cell} python
three = camera.sample(Source(x=jnp.zeros(3), flux=1.0), key=0)
camera.logpdf(three, sources).shape
```

Name independent batches before combining them. Axes with the same name pair element by element
and axes with different names give every combination, in the order the axes first appear:

```{code-cell} python
measurements = ai.with_axes(four, ("measurement",))
catalog_sources = ai.with_axes(sources, ("source",))
camera.logpdf(measurements, catalog_sources)
```

The result has one value for each of the 4 measurements and 3 sources. Draws from `sample` with
`N` get a new axis named `draw` after the batch axes of the parameters, so data simulated from
a batch shares its axis names and evaluates against the same batch:

```{code-cell} python
four_each = camera.sample(sources, key=0, N=4)
four_each.batch_axes, camera.logpdf(four_each, sources).shape
```

## Named and unnamed batched fields cannot be mixed

One object whose fields mix a named batch axis with an unnamed batch dimension raises an error:

```{code-cell} python
:tags: [raises-exception]

Source(x=ai.with_axes(jnp.zeros(3), ("star",)), flux=jnp.ones(3))
```

astroinfer cannot tell whether the unnamed dimension of `flux` is the `star` axis or another
batch. Name it with `ai.with_axes`, or pass `batch_axes=` to the constructor, which names the
unnamed batch dimensions of every field:

```{code-cell} python
Source(x=ai.with_axes(jnp.zeros(3), ("star",)), flux=jnp.ones(3), batch_axes=("star",)).batch_axes
```

## Boolean masks work only outside `jax.jit`

Indexing a batch with a boolean mask selects the matching objects:

```{code-cell} python
sources[sources.x > -0.1]
```

The size of the result depends on the values of the mask, and JAX needs every shape before it
runs. Under `jax.jit`, `jax.grad` or inside a NumPyro model, a boolean mask raises an error:

```{code-cell} python
:tags: [raises-exception]

jax.jit(lambda s: s[s.x > -0.1])(sources)
```

Inside traced code, keep the shape fixed and use `jnp.where` to replace the values you do not
want, or select with integer indices computed outside the trace.

## A conditional law takes one structured input

A mixture whose weights depend on a fraction `f_faint` is a conditional law. Its input is one
object of the type given as `input_type`, and the weight function receives one such object:

```{code-cell} python
@parameter_dataclass
class Fraction:
    f_faint: float = parameter()

faint = Source.distribution(x=dist.Uniform(-1.0, 1.0), flux=dist.TruncatedNormal(1.0, 0.2, low=0.0))
bright = Source.distribution(x=dist.Uniform(-1.0, 1.0), flux=dist.TruncatedNormal(3.0, 1.0, low=0.0))
groups = ai.mixture([faint, bright],
                    weights=lambda frac: jnp.stack([frac.f_faint, 1.0 - frac.f_faint]),
                    input_type=Fraction)
```

Passing the fractions as a plain array fails:

```{code-cell} python
:tags: [raises-exception]

groups.sample(jnp.array([0.1, 0.5, 0.9]), key=0)
```

The weight function received an array, which has no field `f_faint`. Wrap the values in the input
type. A batch of inputs gives one law per input, and `N` adds a draw axis after the input's batch
axes:

```{code-cell} python
groups.sample(Fraction(f_faint=jnp.array([0.1, 0.5, 0.9])), key=0, N=5).batch_axes
```

When a law depends on several things, such as the masses of a binary and the hyperparameters,
define a parameter type with one field for each and pass one object of it.

## Population models check the order of their variables

Every variable a model draws must appear in `order`:

```{code-cell} python
:tags: [raises-exception]

from astroinfer.generative import GenerativeModel, TruncatedNormal, Uniform, conditional, product

GenerativeModel(product([Uniform("x", -1.0, 1.0), TruncatedNormal("flux", 3.0, 1.0, 0.0, 20.0)]),
                order=["x"])
```

A variable that a `conditional` reads must be drawn before it:

```{code-cell} python
:tags: [raises-exception]

fainter_outside = TruncatedNormal("flux", conditional(lambda x, L: 3.0 - x["x"] ** 2, on="x"),
                                  1.0, 0.0, 20.0)
GenerativeModel(product([Uniform("x", -1.0, 1.0), fainter_outside]), order=["flux", "x"])
```

The model is built once and checked then, so these mistakes raise immediately instead of producing
wrong draws inside a sampler. Put `x` first, or declare it with `external=` and pass its values
with `conditioned_on=` when sampling.

## Fixed fields of a typed distribution are not random

A typed distribution with a field given as a value gives $-\infty$ to any object whose field
differs from that value, even by a little:

```{code-cell} python
on_axis = Source.distribution(x=0.0, flux=dist.Uniform(0.0, 10.0))
on_axis.logpdf(Source(x=jnp.array([0.0, 0.01]), flux=3.0))
```

A field given a value is a fixed field. Every draw holds the value, the field gets no density, and
`logpdf` compares it with the declared value for equality. A field left out of `distribution(...)`
that has a default in the dataclass is fixed at its default, which is easy to miss. The
`fixed` attribute lists the fixed fields:

```{code-cell} python
@parameter_dataclass
class Star:
    flux: float = parameter()
    distance: float = parameter(default=10.0)

Star.distribution(flux=dist.Uniform(0.0, 10.0)).fixed
```

Give the field a distribution to make it random.

## Field laws get their event dimensions from the field

A field with a core axis takes its core dimensions from the right end of the batch shape of the
NumPyro distribution you give it. For a field with four channels, `dist.LogNormal(jnp.zeros(4), 1.0)`
(batch shape `(4,)`) becomes one law over a spectrum of four channels, as if you had written
`.to_event(1)`:

```{code-cell} python
@parameter_dataclass
class Spectrum:
    flux: float = parameter(index=("channel",))

spectra = Spectrum.distribution(flux=dist.LogNormal(jnp.zeros(4), 1.0))
spectra.batch_shape, spectra.sample(key=0, N=3).flux.shape
```

The law has an empty batch shape, and three draws hold three spectra of four channels. Any batch
dimensions to the left of the field's core dimensions become batch axes of the typed law, with
positional names. A law with batch shape `(5, 4)` is a batch of 5 laws over spectra:

```{code-cell} python
Spectrum.distribution(flux=dist.LogNormal(jnp.zeros((5, 4)), 1.0)).batch_axes
```

A distribution whose batch shape is too short for the field raises an error, since astroinfer
does not guess how to make four channels out of one scalar law:

```{code-cell} python
:tags: [raises-exception]

Spectrum.distribution(flux=dist.LogNormal(0.0, 1.0))
```

Give the law parameters with the shape of the field, here `dist.LogNormal(jnp.zeros(4), 1.0)`.
An event dimension that is already there, as for a `MultivariateNormal` or after your own
`.to_event(1)`, is kept as it is. The conversion applies only to fields of a parameter type:
`ai.as_distribution(dist.LogNormal(jnp.zeros(4), 1.0))` keeps NumPyro's batch shape `(4,)`.

## A mixture picks one component for the whole object

Two groups of sources, one faint on the left and one bright on the right, mixed with equal
weights:

```{code-cell} python
left_faint = Source.distribution(x=dist.Normal(-0.5, 0.2), flux=dist.Normal(1.0, 0.2))
right_bright = Source.distribution(x=dist.Normal(0.5, 0.2), flux=dist.Normal(3.0, 0.5))
two_groups = ai.mixture([left_faint, right_bright], weights=jnp.array([0.5, 0.5]))
drawn = two_groups.sample(key=0, N=10_000)
float(jnp.corrcoef(drawn.x, drawn.flux)[0, 1])
```

Within each component, `x` and `flux` are independent, but in the mixture their correlation
coefficient is 0.87. `ai.mixture` draws one component label per object and takes every field of
that object from the same component, so a mixture of products is not a product of mixtures. When
each field should be mixed on its own, put a NumPyro mixture on the field instead:

```{code-cell} python
field_by_field = Source.distribution(
    x=dist.MixtureSameFamily(dist.Categorical(probs=jnp.array([0.5, 0.5])),
                             dist.Normal(jnp.array([-0.5, 0.5]), 0.2)),
    flux=dist.MixtureSameFamily(dist.Categorical(probs=jnp.array([0.5, 0.5])),
                                dist.Normal(jnp.array([1.0, 3.0]), jnp.array([0.2, 0.5]))),
)
drawn = field_by_field.sample(key=0, N=10_000)
float(jnp.corrcoef(drawn.x, drawn.flux)[0, 1])
```

The correlation is now close to zero, $-0.005$. The label is not a variable of the mixture: `logpdf` sums over it with `logsumexp`.

## Leaves without a closed-form quantile are slow

Every draw from a population model is a uniform number pushed through the inverse CDF of a leaf.
`Uniform` and `TruncatedNormal` have a closed-form inverse. `Beta` and `mixture` do not, so their
draws are found by bisection, which takes many more operations:

```{code-cell} python
import time

from astroinfer.generative import Beta

def time_ms(model, Lambda, n=100_000):
    draw = jax.jit(lambda key: model.sample(Lambda, key=key, shape=(n,)))
    jax.block_until_ready(draw(jax.random.key(0)))
    start = time.perf_counter()
    jax.block_until_ready(draw(jax.random.key(1)))
    return (time.perf_counter() - start) * 1e3

closed = time_ms(GenerativeModel(TruncatedNormal("p", "mu", "sigma", 0.0, 1.0), order=["p"]),
                 {"mu": 0.5, "sigma": 0.1})
bisection = time_ms(GenerativeModel(Beta("p", "a", "b"), order=["p"]), {"a": 2.0, "b": 3.0})
f"closed form: {closed:.1f} ms, bisection: {bisection:.1f} ms"
```

The draws are still differentiable in the hyperparameters. Prefer leaves with a closed-form
quantile in code that runs many times, such as a population likelihood. A leaf you write yourself
can provide one through `cond_ppf`.

## Sobol points and quadrature need a transport

`ai.Sobol` and `ai.Quadrature` place points in the unit cube and push them through the law's
*transport*, a map from uniform numbers to draws. A law has one when NumPyro gives a closed-form
inverse CDF, for multivariate normals, and, by bisection on the CDF, for scalar laws with finite
support. A Gamma field has none of these, so Sobol integration over it fails:

```{code-cell} python
:tags: [raises-exception]

gamma_flux = Source.distribution(x=dist.Uniform(-1.0, 1.0), flux=dist.Gamma(3.0, 1.0))
ai.integrate(lambda s: s.flux, over=gamma_flux, rule=ai.Sobol(1024), key=0)
```

`unit_dim` is `None` for a law without a transport. `ai.MonteCarlo` needs only `sample`, so it
works for any law that can be sampled:

```{code-cell} python
float(ai.integrate(lambda s: s.flux, over=gamma_flux, rule=ai.MonteCarlo(10_000), key=0))
```

The mean is 3.02, against 3 for a Gamma distribution with shape 3 and rate 1. For Sobol points or
quadrature, use a law with a closed-form inverse CDF or a finite support, such as a
`TruncatedNormal`.

## Sobol integrals over a Beta law have no gradient in its shape

A Beta field has a transport, by bisection on its CDF, and Sobol integration over it works. Its
gradient with respect to a shape parameter fails:

```{code-cell} python
:tags: [raises-exception]

def mean_flux(a, rule):
    law = Source.distribution(x=dist.Uniform(-1.0, 1.0), flux=dist.Beta(a, 2.0))
    return ai.integrate(lambda s: s.flux, over=law, rule=rule, key=0)

jax.grad(mean_flux)(3.0, ai.Sobol(1024))
```

The gradient of a draw made by bisection needs the derivative of the CDF, the regularized
incomplete beta function, with respect to its shape parameters, which JAX does not provide.
NumPyro's Beta sampler has a reparameterized gradient, so `ai.MonteCarlo` differentiates:

```{code-cell} python
float(jax.grad(mean_flux)(3.0, ai.MonteCarlo(20_000)))
```

The estimate is 0.0799; the exact derivative of the mean $a/(a+2)$ at $a=3$ is 0.08. The
`Beta` leaf of `astroinfer.generative` has the same limitation. Fixed shape parameters are fine.
When a hyperparameter must set the shape and you want Sobol points, use a distribution with a
closed-form quantile, such as a `TruncatedNormal` on $[0, 1]$.

## `ai.infer` traces the model's array arguments

`ai.infer` runs NumPyro's `MCMC` with `jit_model_args=True`, the default of gravpop's sampler, so
the model's array arguments are traced by `jax.jit` and new values of the same shape reuse the
compiled sampler. Python integers stay concrete (as of NumPyro 0.22), so an integer argument can
set the size of a plate:

```{code-cell} python
import numpyro

def model(num_events):
    with numpyro.plate("events", num_events):
        ai.sample("x", dist.Normal(0.0, 1.0))

post = ai.infer(model, 3, seed=0, num_warmup=100, num_samples=100, summary=False)
post.theta.x.shape
```

A size computed from the values of a traced array cannot set a shape. Take sizes from the
shapes of array arguments, as in the [spin mixture](user-guide/numpyro-models.md#a-mass-dependent-spin-mixture),
or pass `mcmc_kwargs={"jit_model_args": False}`; the model is then compiled again for every new
argument value.

## A small `N` biases the population likelihood low

`PopulationLikelihood` estimates each source's evidence by averaging $\mathcal{L}(d_i\mid\theta)$ over `N`
draws from the population, and its `logpdf` is the sum of the logs of those averages. The log of
an average is biased low when the average is noisy. Here the same 50 measurements are evaluated
with five seeds at each `N`:

```{code-cell} python
population = GenerativeModel(
    product([Uniform("x", -1.0, 1.0), TruncatedNormal("flux", "mu", "sigma", 0.0, 20.0)]),
    order=["x", "flux"],
)
Lambda = {"mu": 3.0, "sigma": 1.0}
data = camera.sample(Source.from_dict(population.sample(Lambda, key=jax.random.key(1),
                                                         shape=(50,))), key=2)

for N in [10, 100, 1000, 20000]:
    values = [float(ai.PopulationLikelihood(camera, data, population, N=N, seed=s).logpdf(Lambda))
              for s in range(5)]
    print(f"N = {N:>5}: mean {np.mean(values):8.2f}, spread {np.std(values):6.2f}")
```

The estimate at `N = 10` is far below the converged value, and the size of the bias depends on
$\Lambda$, so a sampler run on it converges to the wrong hyperparameters. Check the effective
number of draws per source before sampling. `event_logpdf_and_neff` returns it, and a population
run records its minimum as `N_eff_min`:

```{code-cell} python
_, neff = ai.PopulationLikelihood(camera, data, population, N=100, seed=0).event_logpdf_and_neff(Lambda)
float(neff.min()), float(jnp.median(neff))
```

When the minimum is close to 1, increase `N`, or draw from a `Proposal` close to each source's
likelihood (see [Population inference](user-guide/population-inference.md)).

## Proposal draws must be smooth in the key and the hyperparameters

A `PopulationLikelihood` with a proposal redraws $\theta$ from the same key at every value of
$\Lambda$, so that its estimate is a smooth function of $\Lambda$ and NUTS can use its gradient.
`sample_single` must therefore be a smooth function of `(key, Lambda)`. Location-scale transforms,
inverse CDFs of uniform numbers and `GenerativeModel.sample(key=...)` are smooth. Rejection
sampling is not, because a small change in $\Lambda$ can change which candidate is accepted:

```py
# Not smooth: the accepted draw jumps as Lambda changes.
def sample_single(self, d, key, Lambda):
    while True:
        key, sub = jax.random.split(key)
        candidate = ...
        if accept(candidate, Lambda):
            return candidate

# Smooth: a fixed standard normal draw, moved and scaled.
def sample_single(self, d, key, Lambda):
    return Source(x=d.x_hat + 0.15 * jax.random.normal(key), flux=...)
```

## Catalogs need `types=` to load classes defined in a notebook

A catalog records the import path of its classes, such as `__main__:Source`. If the classes
were defined in a notebook or a script, loading the catalog in another session fails. Here the
catalog is saved, then loaded in a new Python process:

```{code-cell} python
import tempfile
from pathlib import Path

priors = {"x": dist.Uniform(-1.0, 1.0), "flux": dist.Uniform(0.0, 10.0)}
posterior = camera.PE(camera.sample(src, key=0), priors, seed=0, as_posterior=True,
                      num_warmup=300, num_samples=1000, summary=False)
catalog = ai.Catalog({"src_0": posterior}, raw=["x", "flux"])

tmp = tempfile.TemporaryDirectory()
root = catalog.save(Path(tmp.name) / "catalog")

import subprocess
import sys

script = f"import astroinfer as ai; ai.Catalog.load({str(root)!r})"
result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
print(result.stderr.strip().splitlines()[-1])
```

Pass the classes with `types=`:

```{code-cell} python
ai.Catalog.load(root, types=[Source, Measurement])
```

Classes defined in an installed package load without `types=`.

## Posterior draws need named sample axes

A posterior whose draws have a chain axis and a draw axis without names is rejected:

```{code-cell} python
:tags: [raises-exception]

chains = Source(x=jnp.zeros((2, 500)), flux=jnp.ones((2, 500)))
ai.PosteriorData(theta=chains)
```

`PosteriorData` cannot tell which unnamed dimension holds the chains. Name the sample axes with
`sample_dims=`; the catalog then flattens the chains into one draw axis when it adds the event:

```{code-cell} python
catalog.add_event("two_chains", ai.PosteriorData(theta=chains, sample_dims=("chain", "draw")))
catalog.eventnames
```

## `RawSamples` columns must be a list

A single column name passed as a string is rejected:

```{code-cell} python
:tags: [raises-exception]

ai.RawSamples(columns="x")
```

A string is itself a sequence of characters, so it is refused rather than read as `["x"]`. Pass a
list, `ai.RawSamples(columns=["x"])`.

## Injections do not support data with core axes

`DetectionTrigger.injections` fails when the data type has a field with a core axis:

```{code-cell} python
:tags: [raises-exception]

from astroinfer.detection import DetectionTrigger

@parameter_dataclass
class Exposures:
    flux_hat: float = parameter(index=("exposure",))

@dataclass
class RepeatCamera(MeasurementProcess):
    parameter_type = Source
    data_type = Exposures

    def sample_single(self, theta, key):
        return Exposures(flux_hat=theta.flux + 0.3 * jax.random.normal(key, (5,)))

    def logpdf_single(self, d, theta):
        return jax.scipy.stats.norm.logpdf(d.flux_hat, theta.flux, 0.3).sum()

class MeanFluxTrigger(DetectionTrigger):
    def detection_probability(self, d):
        return (np.asarray(d["flux_hat"]).mean(axis=-1) > 2.5).astype(float)

import pandas as pd

draws = pd.DataFrame({"x": np.zeros(10), "flux": np.linspace(1.0, 4.0, 10), "prior": 1.0})
MeanFluxTrigger().injections(RepeatCamera(), draws, np.random.default_rng(0))
```

`injections` writes each data field into a column of the returned DataFrame, and a DataFrame
column cannot hold a two-dimensional array. `detect` works for such data, so measure and detect
the draws yourself and keep whatever summary of the data you need:

```{code-cell} python
d = RepeatCamera().sample(Source.from_dict(draws), key=0)
draws["mean_flux_hat"] = np.asarray(d.flux_hat).mean(axis=-1)
draws["detected"] = MeanFluxTrigger().detect(d, np.random.default_rng(0))
draws[["flux", "mean_flux_hat", "detected"]].head(4)
```
