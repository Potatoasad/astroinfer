# Migrating to named axes and measures

This page lists what changed in the architecture built around named batch axes, measures and
numerical rules, and how to update existing code. Older interfaces that are not mentioned here
still work.

## Breaking changes

Distributions no longer store a random key. `sample` needs an explicit `key` (an integer seed or
a `jax.random.key`), `.key` and `.seed()` are gone, and `condition()` uses no randomness. The
`key=` constructor arguments of `StructuredDistribution`, `GenerativePopulation`,
`DistributionPopulation`, `StructuredGenerativePopulation` and `GWMockCatMeasurement` were
removed. Replace `dist.sample(N=100)` with `dist.sample(key=0, N=100)`.

Distributions are immutable JAX pytrees. Their array fields are traced by `jax.jit` and
`jax.grad`; Python numbers in their fields are static configuration, so pass `jnp` arrays for
values that change between calls. Do not assign to a distribution's attributes after it is built.

`Parameters.tree_unflatten` no longer runs a user `__post_init__`.

The field names `batch_axes`, `batch_layout`, `batch_sizes`, `field`, `isel`, `rename_axes`,
`stack_axes` and `transpose_axes` are reserved in parameter dataclasses.

`CapabilityError` (a subclass of `NotImplementedError`) replaces the plain error raised when a
method such as `logpdf_single` is missing.

## Axes named automatically

`sample(N=...)` with unbatched or named conditions now returns objects with an automatic `draw`
axis, and other operations name the axes they make (`node`, `component`, `event`, `chain`,
`item`). Objects derived from them keep the axis and pair with them. An axis is identified by
its name alone: two objects with a `draw` axis of the same size pair element by element, and
renaming one crosses them. An operation that adds an axis to an object that already has one with
that name uses a free name such as `draw_1`. `batch_axes` compares equal to the plain names, so
`theta.batch_axes == ("draw",)` holds.

## Unchanged behaviour without names

Objects built from plain arrays without names keep the positional NumPy broadcasting rules they
had before, so existing models run as they did. When named and unnamed batched inputs meet, an
unnamed input takes the name of the one named axis if its batch shape matches; any other
combination raises an error asking you to name the axes.

## Named arrays

A `NamedArray` behaves as a JAX array: `jnp` and NumPyro functions accept it, `x[0]` and
`x.sum()` work by position, and arithmetic with a plain array broadcasts by position. Code that
called `.values` before passing a named array to `jnp` still works. Reductions without an axis now
reduce every axis instead of raising.

## New ways to do old things

| Before | Now |
|---|---|
| Positional batch shapes and `outer=True` | Named axes: `batch_axes=("event",)`, `ai.map`, `ai.with_axes` ([Named axes](user-guide/named-axes.md)) |
| `catalog.dataproduct()` dictionaries and hand-written recycling sums | `catalog.measure(target="likelihood")` and `ai.log_integrate` ([Catalogs](user-guide/catalogs.md#events-as-measures)) |
| `PopulationLikelihood` with a fixed key and `(E, N)` draws | `ai.discretize` with an explicit rule and key, `ai.log_integrate`, and `ai.factor` in an `ai.infer` model ([Integration](user-guide/integration.md)) |
| `ai.sample(..., marginalize=True)` with conjugate pair rules | `ai.marginalize(..., rule=ai.GaussianQuadratic())`, `ai.factor` and `ai.reconstruct` ([NumPyro models](user-guide/numpyro-models.md#integrating-values-out)) |
| `ai.product(a, b)` with tuple output | `ai.product(outer, kernel, combine=Binary)`, which keeps a typed output and allows the kernel to depend on the outer value |
| A list of mixture components | Also one distribution batched along a component axis, with `NamedArray` or conditional weights |
| Generative seed banks for fixed-randomness inference | `ai.Sobol(..., randomize="shift")` with a fixed key, or `rule.base_points(...)` shared with `from_unit` |

## Kept for now

`PopulationLikelihood`, `Proposal`, the `marginalize=True` machinery with its conjugate families,
`as_generative` and the generative seed banks, and `dataproduct()` all remain. They will be
deprecated only after their replacements have reproduced their results on the gravitational-wave
examples; that comparison is not finished.
