# Migrating to the core rewrite

astroinfer is now two packages. `astroinfer-core` holds the mathematics: named batch axes, typed
parameters, probability laws, discrete measures, discretization rules, integration,
marginalization and Gaussian elimination. `astroinfer` builds measurement processes, NumPyro
models, population inference and catalogs on top of it, and re-exports every core name, so
`import astroinfer as ai` keeps working and `ai.Parameters` is `astroinfer_core.Parameters`. This
page lists what changed and how to update code written for the previous version. The
[core reference](core/api.md) describes the new contracts.

## One structured input

A conditional law now takes ONE structured input. Methods are written for one object:

```python
class Kernel(ai.ConditionalDistribution):
    input_type = Hyper
    output_type = Star

    def sample_single(self, inputs, key): ...
    def logpdf_single(self, value, inputs): ...
```

The batched forms are `sample(inputs, key=, N=)`, `logpdf(value, inputs)` and
`condition(inputs)`. A tuple or a parameter dataclass can hold several conditions; there is no
longer a condition schema with positional, tuple and mapping forms, and no `**context` keywords.
`MeasurementProcess` subclasses keep `parameter_type` (the input) and `data_type` (the output).

## Populations are functions

The previous structured distributions accepted functions of the conditions as fields, and
`.given(type)` declared the conditions. A population is now an ordinary Python function that
returns ONE law for ONE value of the hyperparameters:

```python
def population(L):
    return Star.distribution(log_L=dist.Normal(L.mu, L.sigma), distance=dist.Uniform(0.5, 2.0))
```

Call it, map it over a named batch of hyperparameters with `ai.map(population, Ls)`, or wrap it
with `ai.conditional(population, input_type=Hyper, output_type=Star)` when an object with
`sample(inputs, ...)` and `logpdf(value, inputs)` is needed.

A field whose law depends on another field drawn before it was written
`ai.conditional(fn, on="m1")`. It is now a conditional product,
`ai.product(outer, kernel, combine=Type)`, which draws `x` from `outer` and then from `kernel(x)`,
or a `Distribution` subclass with its own `sample_single` and `logpdf_single`. Inside an
`ai.sample` site a conditional product becomes one NumPyro site per part, so a support that
depends on the outer value is transformed by NumPyro.

## Table of old and new names

| Before | Now |
|---|---|
| `ai.Axis(name, latex=...)` | a string; `ai.Axis` remains as a string carrying a LaTeX symbol |
| `Type.distribution(x=lambda L: ...).given(Hyper)` | a function `population(L)` returning `Type.distribution(...)` |
| `ai.conditional(fn, on="path")` fields | `ai.product(outer, kernel, combine=Type)` or a `Distribution` subclass |
| `ai.conditional_distribution(fn)` | `ai.conditional(fn, input_type=..., output_type=...)` |
| `law.condition(L=...)`, schemas with several conditions | `law.condition(inputs)` with one structured input |
| `law.logpdf(x, theta, outer=True)` | different axis names give every combination: `theta.rename_axes(...)` |
| `Parameters` arithmetic, `obj.copy()` | `obj.replace(...)`, `jax.tree_util.tree_map` |
| `obj.reshape_batch(shape)` | `ai.with_axes`, `obj.stack_axes(...)` |
| `theta.to_unconstrained()`, `Type.from_unconstrained(z)` | `ai.LatentSpace(Type).from_parameter(theta)` and `.to_parameter(z)` |
| `law.capabilities`, `law.graph()` | `law.unit_dim` and the methods a class implements; `ai.model_graph(model)` for NumPyro models |
| `measure.diagnostics()`, `measure.history`, `measure.info` | `measure.log_mass`, `measure.log_weights`; catalog metadata in `astroinfer.representations.measure_info(m)` |
| `Gaussian(mean, factor)`, `Gaussian.from_affine`, `gaussian_affine` | `ai.Gaussian(mean, scale_tril)`, `ai.GaussianFactor`, `ai.VectorLayout` |
| `ai.Quadrature(nodes, axis=...)` | `ai.Quadrature(nodes, family=..., axes=...)` |
| `ai.SeedBank`, `as_generative` | a fixed key, `share_over=` in `ai.discretize`, or a custom rule |
| `astroinfer.numerics.TruncatedGaussian`, `TruncatedGaussianOverlap` | `astroinfer_tgmm`; the old import path still works |
| `PopulationModel.sample(Lambda, shape=...)` | `sample(Lambda, key=, N=...)` |

`GenerativeModel`, `PopulationLikelihood`, `Proposal`, `ai.run_sampler`, `MeasurementProcess.PE`,
`ai.marginal` (with `NormalNormal`, `GammaPoisson` and `LinearGaussian`, now built on
`ai.GaussianFactor`), catalogs and representations keep their interfaces.

## Behaviour changes

Unnamed batch dimensions now have names. The last batch dimension of an unnamed object is called
`__batch0`, the one before it `__batch1`, and so on; displays show them as `#0`, `#1`. Objects
whose unnamed batches line up from the right therefore pair element by element, as NumPy arrays
broadcast. `batch_axes` is never None.

One object may not mix named and unnamed batch dimensions. `Binary(mass=named, spin=unnamed)`
raises `AxisError`, because the pairing of the two batches would be a guess; name the unnamed one
with `ai.with_axes` or pass `batch_axes=`.

A plain array passed to `ai.map` is shared by every call; only named and typed arguments are
mapped. A plain JAX array on the left of an arithmetic operator turns a NamedArray into a plain
array, so keep the NamedArray on the left when the names matter.

A typed field stores only the axes it depends on. `theta.m` returns the stored array, which may
have fewer dimensions than the batch; `theta.field("m")` returns it with its axis names, and
`theta.broadcast()` expands every field to the full batch.

The field rank declared by `parameter(index=...)` now decides the event dimensions of a NumPyro
field law: `Image.distribution(pixels=dist.Poisson(rate))` reinterprets the image dimensions
without `.to_event(2)`. A field left out that has a dataclass default is fixed; a different
value has log density $-\infty$.

The log density of an adapted NumPyro law is $-\infty$ outside its support. NumPyro itself only
checks the support when `validate_args=True`.

`ai.MonteCarlo(N)` and `ai.Sobol(N)` split a mixture into its components with a total budget of
`N` points: component $k$ gets $\lfloor N/K\rfloor$ points, plus one for the first $N \bmod K$.
Before, each component received `N`. `ai.Stratified(rule)` gives every component the whole rule,
and is required for quadrature on a mixture. A typed law with a mixture field is split in the
same way.

`ai.GaussianQuadratic()` integrates only against an `ai.Gaussian` law, and returns an invalid
result (`valid=False`) instead of raising when the integrand is not concave.

## Removed

The condition schemas, `.given`, function-valued fields, `ai.conditional(fn, on=...)`,
`StructuredDistribution` joint blocks keyed by tuples of field names, distribution capabilities
and graphs, parameter arithmetic, `copy`, `reshape_batch`, `outer=True` and `SeedBank` are gone.
A joint law over several fields is an `ai.Gaussian` over the type, or a `Distribution` subclass.
