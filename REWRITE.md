# Architecture rewrite: status and decisions

This file records progress on the architecture specification (named axes, measures,
discretization and marginalization rules, composition, catalog export). It holds the
phase 0 audit, what each phase delivered, and every deviation from the specification.
Work happens on the `named-axes` branch.

## Phase 0: audit and baseline

The baseline on `main` (commit 7abe93f) is 359 passed, 1 skipped and 5 deselected (the
Julia TGMM tests), from `uv run pytest -m "not julia"` in about 90 seconds.

### Package layout

The workspace has three packages. `astroinfer` is the core (about 9,900 lines). It depends
on gravpop for PE and population sampling (`inference/sampling.py`). `astroinfer-tgmm` adds
`TGMMFitter` and `TGMMFit`, calls Julia through `truncatedgaussianmixtures`, and registers
itself through the `astroinfer.representations` entry point. `astroinfer-gw` holds
`GWMockCatMeasurement`, PE priors built on gravpop's `PriorBlock`, NumPyro population
distributions (`PowerLaw`, `PowerLawRedshift`, `ProjectionFactor`) and physics functions.

### What exists and how it maps onto the specification

| Specification | Current implementation | Assessment |
|---|---|---|
| Parameter dataclasses | `parameters.py`: frozen dataclass pytrees, named core axes, nested types, supports, `LatentSpace` | Keep. Batch axes were positional only. |
| `batched_method` | repeated `jax.vmap` over `self.broadcast()` | Now uses `ai.map` (phase 1). |
| `ConditionalDistribution` | `distributions/base.py`: `sample_single`/`logpdf_single`, schemas (single, tuple, mapping), `condition`, display | Keep the contract. It is a mutable dataclass that stores a JAX key; `condition()` advances that key; it is not a pytree. |
| `MeasurementProcess` | subclass adding PE, population inference and posterior prediction helpers | Keep. |
| `StructuredDistribution` | `distributions/structured.py`: fixed, NumPyro, conditional, nested and block fields; `conditional(fn, on=...)` | Keep. Tuple-keyed joint blocks need checking against the spec syntax. |
| `mixture`, `product` | `distributions/algebra.py`: `MixtureDistribution` (shared label across the whole draw, logsumexp density), `ProductDistribution` (tuple or mapping output) | Mixture semantics already match section 15. `product` is an independent product with no `combine` or kernel; section 14 is new. |
| Seed banks and transport | `distributions/transport.py` (`StructuredGenerativePopulation`, `make_seeds`), `generative/` (`GenerativeModel`, ppf inversion, custom-VJP bisection) | The unit-cube transport needed by Sobol exists for generative leaves. |
| Marginalization | `marginal.py`: `marginalize=True` NaN stand-ins, `ConjugateFamily` (`NormalNormal`, `GammaPoisson`, `LinearGaussian`), `@pair` rules | Spec section 29 replaces stand-ins with `ai.reconstruct`. Keep until replaced. |
| NumPyro integration | `modeling.py`: `ai.sample`, `ai.factor`, `ai.infer`, joint and structured sites, `JointLayout` packing | Keep; phase 7 adds named plates. |
| `PosteriorData` | `posterior.py`: theta, sample_stats, extras, `sample_dims` naming chain and draw, `isel`, `stack_samples` | Keep; its `sample_dims` are the closest existing thing to named batch axes. |
| Catalog and fits | `catalog.py`, `representations/`: `Fit`/`Fitter` protocols, `BaseFit`, `BaseFitter`, `RawFit`, `RawSamples`, registry, `fit_key` stale detection, incremental save, per-event seeds | Keep. Exports are dictionaries of arrays (`dataproduct`); `measure_single` and `Catalog.measure` are new (phase 8). |
| TGMM | `TGMMFit.dataproduct` returns weights, per-column kernel moments and sampled draws; `stack` pads to the largest K with zero weight and copies of the heaviest component | Padding already uses finite placeholders. No library code consumes TGMM products yet. |
| Population likelihoods | `PopulationModel`, `PopulationLikelihood` (fixed key, `(E, N)` draws, `log_weights` override), `Proposal` | Become thin compositions or are deprecated in phase 10. |
| Rich display | `RichDisplay` hooks `_display_title`, `_display_math`, `_display_body`; distributions add `_display_equations`, `_display_config`, `_display_methods`; `graph.py` builds DAGs | Phase 4 adds an `ObjectDescription` layer underneath. |

### Duplicated batching

Batching logic outside the shared module lives in `population.py` (per-Lambda vmaps and
keys), `modeling.py` (a NumPyro wrapper with its own vmap, lead-axis broadcasting),
`marginal.py` (element-wise marginals and draws), `distributions/transport.py`,
`inference/likelihoods.py` (`(E, 1)` reshapes and `(E, N)` broadcasts) and `posterior.py`.
These are the places later phases move onto `ai.map`.

### Example notebooks and documentation contracts

The documentation is a Jupyter Book 2 (MyST) site. Tutorials are marimo files exported to
notebooks at build time; the GW notebooks are pre-executed and committed. The specification's
examples map onto existing material as follows.

| Specification example | Existing source |
|---|---|
| 1 Coin flips | `tutorials/01_coin_flips.py`, `docs/snippets/coin_flip.py` |
| 3 Transit survey | `docs/snippets/transit_survey.py` (landing page) |
| 4 Event-informed GW proposal | `notebooks/gw/03_proposal_population.py` (`EventInformedProposal`, `SpinCancelledLikelihood`) |
| 5 Marginalized Kerr ringdown | `notebooks/gw/08_ringdown_marginalized.py` |
| 6 Zero-spin recovery | none; `docs/user-guide/distributions.md` has a fixed-spin demo |
| 7 Catalog management | `docs/user-guide/catalogs.md`, tutorials 09 and 10, GW notebooks 01 and 02 |
| 8, 9 GWTC-5 recovery | none |

The ringdown marginalization in notebook 08 solves with a Cholesky factor of `I + WᵀW`, not
a QR factorization; `marginal.LinearGaussian` is a separate library version. The phase 6
benchmark should compare against both.

### Migration strategy

New functionality is added beside the old. Objects without axis names keep their positional
behavior, so existing tutorials and tests run unchanged; named objects take the strict path.
Legacy machinery (`PopulationLikelihood`, `marginalize=True` stand-ins, generative seed
banks) is removed only in phase 10, after replacements reproduce its results.

## Phase 1: named axes (done)

Delivered:

- `astroinfer/axes.py`: `AxisLayout`, `AxisError`, `NamedArray`, `ai.map`, `ai.with_axes`,
  `ai.stack`, `ai.concatenate`, and the alignment protocol (`_ai_layout`, `_ai_strip`,
  `_ai_restore`, `_ai_with_axes`) that other classes implement.
- Parameter dataclasses take `batch_axes=` and gain `batch_axes`, `batch_layout`,
  `batch_sizes`, `isel`, `rename_axes`, `transpose_axes`, `stack_axes` and `field`. Names are
  pytree aux data, so they are static under `jit`. Positional indexing, `broadcast`,
  arithmetic and latent conversions keep names.
- `batched_method` runs on `ai.map`.
- Tests: `tests/test_named_axes.py` (37 tests, covering the phase 1 acceptance list
  including jit, grad, value_and_grad and compilation reuse).
- Documentation: `docs/user-guide/named-axes.md`.

A first slice of phase 2 is also in: `ConditionalDistribution.logpdf` and `.sample` (and so
`MeasurementProcess`) take the named path whenever an input has named axes, and `sample`
accepts `axis=` to name the sample axis made by `N`. `tests/test_named_distributions.py`
holds the specification's coin-flip test (experiment by hypothesis, and paired after
renaming) and a grid evidence check against the exact Beta-function answer.

### Deviations and decisions

1. A `NamedArray` names its leading axes and may have unnamed trailing axes. These carry
   local values (a vector per element) and broadcast as in NumPy. This is how `ai.map`
   returns array-valued outputs without guessing names.
2. Arithmetic between a `NamedArray` and a raw array with one or more dimensions raises
   instead of broadcasting, since the raw array's axes cannot be matched to names.
   Reductions require the axis to be named. `NamedArray` has no `__array__` or
   `__jax_array__`, so names are never dropped implicitly.
3. An object batched without names reports `batch_axes` as None. When no input to `ai.map`
   is named, unnamed batched inputs broadcast positionally and the result is unnamed; this
   keeps old code working. Mixing named and unnamed batched inputs raises.
4. Within one object, fields broadcast against each other with NumPy's right alignment, as
   before. A nested field reports the trailing batch axes it actually has, so `binary.spin`
   of an event-batched binary with one shared spin has no batch axes.
5. Singleton broadcasting across objects (a named axis of length 1 against a longer one) is
   not supported yet; same-name axes must have equal sizes.
6. `Parameters.tree_unflatten` now bypasses `__init__`, so it no longer runs a user
   `__post_init__`. JAX unflattens with tracers and placeholders, where validation would fail.
7. A parameter dataclass built from named nested fields without `batch_axes` takes their
   names when they agree and no other field is batched; otherwise construction raises and
   asks for `batch_axes`.
8. Field names `batch_axes`, `batch_layout`, `batch_sizes`, `field`, `isel`, `rename_axes`,
   `stack_axes` and `transpose_axes` are reserved. No existing code uses them.
9. Parameter dataclasses use `transpose_axes` (the specification only names `transpose` for
   `NamedArray`) so that the method name reads as an operation on batch axes.
10. With named conditions, `sample(N=...)` requires `axis=` and an integer `N`.
    `logpdf(..., outer=True)` with named inputs raises, since different names already give
    every combination.
11. Passing a named object directly to `jax.vmap` leaves stale names; `batch_axes` then
    raises with a message pointing to `ai.map`.

## Open questions for phase 2

These need a decision before the probability layer is refactored further.

1. Hidden random state. Every `ConditionalDistribution` stores `self.key`; `sample()` without
   a key advances it and `condition()` splits it. The specification forbids conditioning from
   advancing hidden state. Making `condition()` pure is safe. Removing the default key from
   `sample()` would break tutorials that call `sample(theta)` without a key.
2. Distributions are not pytrees. Section 7.2 needs dataclass-based pytree support so that
   distributions can be batched, stacked (TGMM components across events) and passed through
   `jit` with dynamic parameters. This changes `ConditionalDistribution` from a mutable
   dataclass to an immutable one.
3. `PopulationModel` and `Proposal` override the batched methods themselves. They should
   either move onto the shared engine or be documented as legacy.

## Next phases

Phase 2 continues with conditioning (pure, bound and free conditions on display), distributions
as pytrees, `ai.conditional_distribution`, and the remaining acceptance tests (event-dependent
proposals, dynamic bound hyperparameters under `jit`, nested and joint blocks). Phases 3 to 10
follow the specification's order.
