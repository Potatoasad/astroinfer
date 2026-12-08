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

## Phase 2: probability execution (done)

Decisions taken (2026-12-04):

1. Randomness is explicit. Distributions store no key; `seed()` and `.key` are gone, `sample`
   without a key raises, and `condition()` uses no randomness. The `key=` constructor arguments
   of `StructuredDistribution`, `GenerativePopulation`, `DistributionPopulation`,
   `StructuredGenerativePopulation` and `GWMockCatMeasurement` are removed.
2. Distributions are immutable JAX pytrees.
3. `PopulationModel` and `Proposal` run on the shared engine.

Delivered:

- Pytree registration for every `ConditionalDistribution` subclass (`__init_subclass__`).
  Arrays, parameter objects, NamedArrays, distributions, NumPyro distributions and containers of
  them are dynamic leaves; everything else is static aux data. Attributes that contain the object
  itself (a structured distribution's unit records) are static caches.
- Distributions take part in alignment. A distribution's batch layout is the union of its
  explicit axes (set by `ai.map`, `ai.stack` or `ai.with_axes`) and the named axes of the objects
  it holds. `sample` and `logpdf` map over the distribution's own axes, so `ai.map` returning a
  distribution gives a usable batch of distributions.
- `sample`, `logpdf` and `derived_parameters` run entirely on `ai.map`. Without names, the old
  rules (NumPy broadcasting of conditions, sample axes last, conditions lined up with the leading
  data axes, `outer=True`) are expressed with private axis names and the same engine.
- Context keywords with named axes are aligned like conditions; this is how `Proposal` receives a
  named `Lambda`.
- `PopulationModel` overrides of the batched methods are mapped over Lambda's axes only, through
  an internal `_map(..., only=...)`.
- `BoundConditionalDistribution` implements `sample_single` and `logpdf_single`, so a fully bound
  distribution is ONE distribution wherever one is expected.
- `ai.conditional_distribution(fn, given=..., returns=...)` (`distributions/functional.py`).
- Tests: `tests/test_probability_execution.py` (17 tests) and rewritten key tests. The suite is
  420 passed, 1 skipped; all tutorials run; every docs page runs as before (three pages fail
  under the cell-extraction check on `main` as well, see below).
- Documentation: explicit keys in the coin-flip tutorial, measurement-process guide, sharp bits,
  how it works and the package tour; new sections on distributions as JAX values and
  distribution-valued functions (`distributions.md`) and on distributions with named axes
  (`named-axes.md`).

Deviations and notes:

1. Immutability is a convention; assignments after construction are not blocked, because
   existing subclasses set attributes in `__init__`.
2. Python numbers in a distribution's fields are static configuration. A value that should be
   traced without recompiling must be a `jnp` array.
3. A structured distribution's field records (including NumPyro leaves given at construction)
   are static. Its conditions are traced as usual; its fixed NumPyro parameters are not.
4. Arrays inside a distribution belong to ONE distribution unless its axes are declared, for
   example with `ai.with_axes(dist, ("component",))`, which requires every array to lead with them.
5. Tuple-key joint blocks (section 13) were finished with phase 3; see below.

Pre-existing problems found (also on `main`):

- `package_tour/astroinfer_types.py` fails at `posterior[posterior["flux"] > 3.0]`: indexing a
  parameter object with a two-dimensional boolean mask raises `IndexError`.
- `docs/sharp-bits.md`, section "`ai.infer` traces the model's arguments": the cell tagged
  `raises-exception` (a plate sized by an integer model argument) runs without error, so the
  section describes a failure that does not happen with the installed versions.

## Phase 3: mathematical composition (done)

Delivered:

- `Measure` (base of `ConditionalDistribution`, with `normalized` and `capabilities`) and
  `ai.Distribution` (a conditional distribution without conditions). Capabilities are `sample`,
  `logpdf` and `transport`, detected from the single methods a class overrides and propagated
  through compositions. `ai.CapabilityError` reports the path to the part that lacks one, in the
  form of section 34.
- The transport contract: `unit_dim`, `from_unit_single(u, *conditions)` and the batched
  `from_unit(u, ...)`.
- `ai.as_distribution` and `NumPyroDistribution`: NumPyro distributions as factors and components,
  with a transport from the inverse CDF (univariate, `Independent` of univariate) or the Cholesky
  factor (multivariate normal).
- `ai.mixture(components, weights=..., axis="component")`: heterogeneous sequences or labelled
  mappings of components, or ONE distribution batched along the component axis (homogeneous). The
  mixture consumes the axis; other axes of the components or of `NamedArray` weights become axes of
  the mixture, so per-event mixtures stack. Weights may be arrays, `NamedArray`s, mappings or
  callables of the conditions (`weights=lambda node: node.responsibility,
  parameter_type=MassNode`). A homogeneous mixture samples only the chosen component and vmaps the
  component densities.
- `ai.product(outer, kernel, combine=..., split=None, on=None)` returns a lazy `ProductMeasure`:
  independent, conditional (a conditional distribution receiving x) or function kernels, `split`
  derived for two-field parameter types, density only with `split`, transport by concatenating
  unit coordinates, `normalized` from both factors, `kernel_at(x)`.
- Tuple-key joint blocks in `Theta.distribution({("x", "y"): dist.MultivariateNormal(...), "z":
  ...})`, also from a callable of the conditions or a distribution whose output has those fields.
  They work in `sample`, `logpdf`, `leaf_supports`, the display and NumPyro models (`ai.sample`,
  `ai.infer`).
- Tests: `tests/test_composition.py` (20) and `tests/test_joint_blocks.py` (9). The suite is
  449 passed, 1 skipped.
- Documentation: joint fields, product measures, batches of components and capabilities in
  `docs/user-guide/distributions.md`.

Deviations and notes:

1. `ai.product(a, b)` and `ai.product(masses=a, spins=b)` without `combine` keep the older
   independent product with tuple or dict output (`ProductDistribution`). `combine=` selects the
   new `ProductMeasure`.
2. `ProductMeasure` and `MixtureDistribution` are `ConditionalDistribution` subclasses: a product
   or mixture may have conditions, and without conditions it is a distribution by interface.
   `isinstance(x, ai.Distribution)` is only true for subclasses of `Distribution`; a fully bound
   conditional distribution has the interface but not the class.
3. `on=` is an addition to the specified signature of `ai.product`: it names the kernel condition
   that receives x when the types do not decide it. A kernel with several positional conditions is
   rejected.
4. `rule=` and `key=` of `ai.product` (the numerical product) arrive with `DiscreteMeasure` in
   phase 5.
5. A mixture never has a transport; the error suggests integrating over the components
   explicitly.
6. A NumPyro distribution wrapped as one value sums its log density over its batch dimensions.
   A raw array passed as data is ONE value under the unnamed batching rule, so a batch of raw
   values must be a `NamedArray`.
7. `CapabilityError` subclasses `NotImplementedError`, which the old missing-method error was.
8. A NumPyro joint block packs scalar fields only. Joint blocks are one site in NumPyro models,
   named after the label (`theta.(x, y)`). `as_generative` (fixed-bank transport) reports them as
   unsupported blocks.
9. Structured distributions store tuple-keyed entries by label, because JAX sorts dictionary keys
   when flattening and cannot compare a tuple with a string.

## Phase 4: rich display foundation (done)

Delivered:

- `astroinfer.display.ObjectDescription` and `MethodDescription`, with `render_html` and
  `render_markdown`. `RichDisplay.describe()` returns the description and both displays render it.
- Without display code, a `RichDisplay` subclass shows its title, its category (the nearest
  `_category` in its class hierarchy), the first paragraph of its class docstring, its dataclass
  configuration, and the methods it implements with their signatures and docstrings: the base
  class's `_contract_methods` it overrides and every public method defined in user code.
- Distributions describe their output type, free and bound conditions, capabilities (the method
  rows list only what is supported, and `.from_unit` appears with a transport), batch axes, owned
  axes (a mixture's component axis, a product's outer measure and kernel) and construction steps
  (condition, product, mixture). Every distribution base class has a category.
- Tests: `tests/test_display_description.py` (8), including a check that displaying mixtures,
  products, structured distributions and bound distributions calls none of their functions.
- Documentation: a "Descriptions" section in `docs/user-guide/distributions.md`.

Deviations and notes:

1. Construction steps are derived from the objects a composite holds rather than stored, so they
   add no state and cannot affect compilation. Numerical operations (discretize, reweight,
   normalize, marginalize) will record theirs as static metadata in phase 5 and 6.
2. A class that defines `_display_body` keeps its display as before (`Catalog`, `PosteriorData`,
   the fits, `LatentSpace`); the automatic sections are used only without it.
3. The Markdown rendering is a short summary (title, category, density, capabilities, batch
   axes).
4. Bound conditions are labelled "(bound condition)" in the display, where they were "(bound)".

### Revision after review (displays)

The description-based display was withdrawn for every class that had a display before the
rewrite: `RichDisplay` subclasses render their own `_display_body` as before, and conditional
distributions (including bound ones, mixtures and products) use their original display with
"Model", "Methods" and "Configuration", the original method rows and "(bound)" labels.
`describe()` remains available on every object. Only the new numerical classes render from it
(`_describe_display = True`): `DiscreteMeasure` (now with its points, log weights and log mass),
the discretization and marginalization rules, `Marginal` (with its log value and posterior),
`SeedBank` and `LogDensity`.

`ai.corner_plot(objects, labels=...)` was added for the documentation: batch axes are flattened
into points, objects without batch axes are single points, and a list of objects is drawn in
different colours. The user guide now shows objects' displays and corner plots instead of
attributes such as `batch_sizes` and `.values`.

## Phase 5: discrete measures and numerical integration (done)

Delivered (package `astroinfer/numerics`):

- `DiscreteMeasure(points, log_weights, integration_axes)`: weighted points with external and
  integration axes; `from_samples`, `log_mass`, `reweight` (a function of ONE point or named
  values, which may add axes), `normalize` (with a validity policy), `integrate`,
  `log_integrate`, weighted resampling (`sample`), `diagnostics()`, stacking and concatenation,
  pytree registration and the alignment protocol (so `ai.map` can return one per element).
- `DiscretizationRule` with `discretize_single(p, key)`, `requires` and `stochastic`; the
  built-in `MonteCarlo`, `Sobol`, `Quadrature`, `Importance` and `Stratified`; `ai.discretize`,
  which maps a rule over the batch axes of the distribution and of the rule's own fields, with an
  independent key per element, after checking capabilities with path errors.
- `SeedBank` and `rule.base_points(dimension, key)` for shared base points; `from_unit` accepts a
  bank.
- `ai.integrate` and `ai.log_integrate` over a discrete measure, or a distribution with an
  explicit rule; the numerical product `ai.product(discrete_outer, kernel, combine=...,
  rule=..., key=...)`.
- `AxisPytree`, the pytree and named-axis machinery of distributions, moved into a mixin that
  rules share.
- Tests: `tests/test_numerics.py` (24), covering the phase 5 acceptance list, including masking of
  NaN and infinite values at zero weights, all-zero measures, extreme log weights, Monte Carlo,
  Sobol and quadrature convergence, exact Gauss-Legendre polynomial integration, independent and
  shared randomness, event-specific importance proposals, stratified mixtures (with a gradient
  in the weights), nested integration axes, and a fixed-key Sobol evidence under `jit` and `grad`
  that compiles once. The suite is 481 passed, 1 skipped.
- Documentation: `docs/user-guide/integration.md`.

Deviations and notes:

1. `Sobol` requires N to be a power of two. The Sobol points are computed on the host from N and
   `unit_dim` (both static); randomization is one uniform shift modulo 1 drawn from the key (a
   Cranley-Patterson rotation), which works under `jit`. Owen scrambling is not offered.
   `randomize="none"` uses the points shifted by 1/(2N).
2. `Quadrature` offers `gauss_legendre` and `midpoint` on the unit cube, pushed through the
   transport. Rules with signed weights are not provided. Gauss-Legendre through an inverse CDF
   with infinite tails converges slowly.
3. The points of a `DiscreteMeasure` need named axes. Its capabilities are `sample` (weighted
   resampling) only.
4. `normalize()` raises outside `jit` for a measure with zero, infinite or NaN mass; under `jit`
   (and with `on_invalid="nan"`) such a measure's weights become NaN.
5. A `NamedArray` without named axes now reaches a function mapped by `ai.map` as its plain array,
   like one element of a named array.
6. `Stratified` handles ONE mixture, unconditioned or bound, with listed or batched components; it
   does not recurse into nested mixtures.
7. A lazy `ProductMeasure` with a discrete outer measure has no capabilities of its own; it is
   integrated with a rule for the kernel.
8. `ai.log_integrate(..., rule=MarginalizationRule)` is wired to `marginalize`, which arrives in
   phase 6.

## Phase 6: direct and analytic marginalization (done)

Delivered (in `astroinfer/numerics`):

- `MarginalizationRule` (`marginalize_single`, optional `log_integral_single`), `Marginal`
  (`log_value`, `posterior`, `valid`, a pytree whose structure never depends on traced values) and
  `ai.marginalize`: discrete measures without a rule, distributions with a discretization rule,
  and marginalization rules mapped over the batch axes of the measure, the rule and a `LogDensity`.
  `ai.log_integrate` with a marginalization rule calls `log_integral_single` and forms no
  posterior.
- `ai.gaussian_affine` (`GaussianAffine`: packed mean, covariance square root, packing, fixed
  fields) for NumPyro normals and multivariate normals, structured distributions of them
  (including joint blocks and functions of bound conditions), `ai.Gaussian` and classes defining
  `gaussian_affine()`. `ai.Gaussian` is a typed Gaussian distribution with sampling, density and
  transport.
- `ai.GaussianQuadratic` as specified, with Cholesky solves, an optional random-point check of
  quadraticity, and an error (outside `jit`) for non-integrable quadratics.
- `ai.LogDensity`, `ai.log_density`, `ai.log_overlap`; `numerics.TruncatedGaussian`,
  `numerics.truncated_gaussian_product` and `numerics.TruncatedGaussianOverlap`;
  `ai.MixtureOverlap`, with a mixture-of-mixtures posterior for batched components.
- Hybrid integrals: a lazy product with a discrete outer measure and a marginalization rule is
  integrated exactly at every outer point.
- `ai.contract` and `ai.log_contract` over named axes, with `einsum` and max shifts.
- Tests: `tests/test_marginalization_rules.py` (14): known Gaussian and conjugate integrals,
  posterior means and covariances, per-event marginals, gradients through the analytic rule and
  the overlap, non-integrable and non-quadratic integrands, discrete marginalization, truncated
  overlaps against quadrature, zero overlaps, batched pair overlaps, mixture overlaps with a
  normalized posterior, hybrid integrals and contractions. The suite is 495 passed, 1 skipped.
- Documentation: marginalization, a complete user implementation of `GaussianQuadratic`,
  overlaps and contractions in `docs/user-guide/integration.md`.

Deviations and notes:

1. `TruncatedGaussian` has independent coordinates (a diagonal covariance and a box), for which
   the overlap and the box masses are closed form. Full-covariance truncated Gaussians, whose box
   probabilities need numerical multivariate normal integrals, are not implemented; the TGMM
   package is the place for them (phase 9).
2. `TruncatedGaussian` and `TruncatedGaussianOverlap` are exported from `astroinfer.numerics`,
   not the top-level namespace, which keeps the vocabulary of section 31.
3. The posterior of a hybrid (discrete outer, analytic kernel) marginal is not formed; only its
   log integral is.
4. `MixtureOverlap` forms a posterior only when both sides are batches of components; listed
   components give the integral alone.
5. A log integrand that returns named axes for ONE point (because it closes over batched data)
   raises an `AxisError` that says so.
6. The comparison of `GaussianQuadratic` with the ringdown QR implementation is left to phase 9.

## Phase 7: inference interoperability (done)

Delivered:

- Named plates: a value sampled by `ai.sample` inside NumPyro plates gets the plates' names as
  batch axes (counted from the right, as NumPyro does). Named observations and conditions of one
  site are checked to have the same trailing axes and passed to NumPyro positionally.
- `ai.factor` takes a `NamedArray`: no named axes left, or only axes named after the plates
  around it, which then line up with them. Other named axes raise; nothing is summed silently.
- `ai.reconstruct(name, distribution)`: does nothing during sampling; after sampling, `ai.infer`
  runs the model at every retained draw and draws the value from the registered posterior
  (exactly for analytic posteriors, by weighted resampling for a `DiscreteMeasure`). The value is
  a field of theta. No NaN placeholders are involved.
- `PosteriorData.named_theta`: theta with the sample dims as named batch axes. For `ai.infer`
  posteriors, a `NamedFields` with one named object per root; roots sampled in plates come back
  with their own type and the plate axes as named batch axes, so posterior prediction and
  likelihoods align by name.
- Structured distributions have a transport (the sequential inverse CDF of their fields in draw
  order), so `ai.Sobol` and `ai.Quadrature` work on them.
- Tests: `tests/test_inference_interop.py` (7): coin-flip posterior, named plates with named
  data, NamedArray factors, analytic marginalization with reconstruction against the exact joint
  Gaussian posterior, reconstruction from a Sobol posterior, a deterministic approximate target,
  and named posterior prediction. The suite is 502 passed, 1 skipped; all tutorials run.
- Documentation: "Named axes in models" and the integration functions with `ai.reconstruct` in
  `docs/user-guide/numpyro-models.md`.

Deviations and notes:

1. `theta` itself keeps unnamed sample axes, so existing code is unchanged; the named view is
   `named_theta`.
2. A structured field given by a function of the conditions is assumed to return a distribution
   with an inverse CDF when the structured distribution reports a transport; a field without one
   raises when the transport is used. This is the one capability that cannot be checked without
   calling user code.
3. The older `ai.sample(..., marginalize=True)` machinery is kept beside `ai.reconstruct`.

## Phase 8: catalog integration (done)

Delivered:

- `BaseFit.targets`, `BaseFit.measure_single(source, *, target, N, seed, **options)` (rejects
  unsupported targets) and `BaseFit.stack_measures(measures, axis="event")`, which stacks
  compatible measures and pads discrete measures of different sizes with zero-weight copies of an
  existing point (finite placeholders).
- `RawFit.measure_single`: `"posterior"` (equal weights, normalized) and `"likelihood"` (weights
  1/(N pi), relative normalization, or absolute with `evidence=True` and
  `metadata["log_evidence"]`), with `point_type=` for column subsets.
- `Catalog.measure(representation=..., target=..., N=..., **options)`: resolves fits, refuses
  missing and stale ones (never refits), takes export settings from the fitter's
  `dataproduct_options`, and stacks along `event`.
- `DiscreteMeasure.info`: static export metadata (representation, target, normalization, columns,
  events), shown in the display.
- Tests: `tests/test_catalog_measure.py` (6): posterior and likelihood exports, absolute and
  relative normalization, catalog batches with population recycling checked against the raw data
  product, reproducibility, ragged padding, a fitted representation whose export setting does not
  stale its fits while a fit setting does, and save/load equality. The suite is 508 passed.
- Documentation: "Events as measures" in `docs/user-guide/catalogs.md`.

Deviations and notes:

1. `TGMMFit.measure_single` (the hybrid TGMM export of section 26) is not implemented; it needs
   full-covariance truncated Gaussians and Julia, and belongs to phase 9.
2. Export metadata lives in `DiscreteMeasure.info`; other measures (an `ai.Gaussian` from a fit)
   carry none.
3. Raw exports need a parameter type for the exported columns: the posterior's own type when the
   columns cover it, else `point_type=`.

## Phase 9: scientific acceptance examples (partly done)

Delivered as executable acceptance tests (`tests/test_acceptance_examples.py`, 5):

- Ringdown: a two-mode damped-sinusoid amplitude model written for ONE set of quadratures,
  marginalized with `GaussianQuadratic`. The log likelihood and posterior mean agree with the
  Cholesky (`I + W^T W`) formula of notebook 08 to 1e-10 and 1e-8. Compiled on this laptop's CPU,
  `GaussianQuadratic` takes 34 microseconds per call and the hand-written formula 22: the generic
  rule builds the Hessian by automatic differentiation, which costs about 1.5 times the
  specialized solve. Importance marginalization with the analytic posterior as proposal agrees to
  1e-3, and a Laplace amplitude prior is rejected by `GaussianQuadratic` and integrated
  numerically.
- Selection: detection defined on the observed SNR; P(det | theta) by forward simulation against
  the analytic `log_ndtr` form; alpha(Lambda) by Sobol integration and from found injections with
  weights 1/(g N_generated) (not the number found), both against the closed form.
- Zero-spin recovery: a structured population with the spin fixed at zero is a Dirac measure
  (off-support values have zero mass, not a small density); common Sobol points shared by every
  event; narrowing continuous spin populations converge to the Dirac result.
- Event-informed proposal (example 4): an event mass proposal discretized and divided by its
  density, reweighted by the mass population at Lambda, and combined with population spins by a
  numerical product. The spin population's `logpdf_single` raises, and the evidence matches a
  direct population Monte Carlo, so the spin density cancels by construction.

Not done:

- The GW notebooks (`GWMockCatMeasurement` proposal population, notebook 08 itself with NUTS over
  the remnant), the GWTC-5 three-subpopulation and hybrid TGMM recoveries, injection recycling
  through TGMM selection representations, and `TGMMFit.measure_single` (hybrid product exports).
  These need the Julia TGMM backend, full-covariance truncated Gaussian overlaps and long
  sampling runs.
- Memory, gradient and accuracy benchmarks beyond the ringdown timing above.

## Phase 10: polish and migration (started)

Delivered:

- `docs/migration.md`: the breaking changes (explicit keys, immutable pytree distributions,
  reserved field names, `CapabilityError`), what is unchanged without names, a table of new ways to
  do old things, and the legacy interfaces that are kept.
- `docs/api.md`: sections for named axes and for measures, rules and integration, and the new
  entries for `reconstruct`, `named_theta`, `Catalog.measure` and `BaseFit.measure_single`.
- `ai.BaseFit` and `ai.BaseFitter` are exported at the top level, completing the vocabulary of
  section 31 (every name in it now exists).

Not done, by the rule of the specification that legacy machinery stays until its replacement has
reproduced its results: no deprecation of `PopulationLikelihood`, `Proposal`, the
`marginalize=True` conjugacy registry, generative seed banks or `dataproduct()`; no change of
package boundaries. Duplicated batching still lives in `modeling.py` (NumPyro site broadcasting),
`marginal.py`, `inference/likelihoods.py` and `distributions/transport.py`.

## Next phases

Batching duplicated outside the engine remains in `modeling.py`, `marginal.py`,
`inference/likelihoods.py` and `distributions/transport.py`; it moves with phases 5 to 7.
The open items are the phase 9 GW and TGMM examples (with `TGMMFit.measure_single` and
full-covariance truncated Gaussian overlaps), and the phase 10 deprecations that depend on them.

## Named axes rework (done)

Requested after review: array first, metadata second.

1. `NamedArray` becomes a thin array wrapper: no `RichDisplay`; `repr` is the JAX array repr plus
   an `axes:` line; `__jax_array__`/`__array__` so `jnp` and NumPyro functions accept it
   (returning plain arrays); positional indexing, reductions, `.T`, `.reshape` as for
   `jax.Array`; named operations `isel`, `sum(axis="name")`, `transpose("a", "b")`,
   `x["name", i]`. `x + y` aligns by name when both are named; with a raw array it broadcasts
   by position (as JAX would) and keeps the names when the shape is unchanged.
2. `Axis(name, latex=None)`: optional; a plain string is an explicit name. Operations that make
   an axis without a name give it an automatic one (`draw`, `node`, `component`, `event`,
   `chain`) with a hidden identity. Inherited axes keep their identity, so
   `telescope.logpdf(telescope.sample(theta), theta)` pairs. Alignment: same identity pairs,
   different names cross, and two different axes with the same name raise an error that says
   to rename one (never a silent pairing or product). Objects with unnamed batch axes keep the
   positional rules; mixing them with axes falls back to positional broadcasting.
3. Identities are deterministic for a concrete key (a hash of the operation, key and size), so
   recreating the same object does not recompile a jitted function; inside a trace they come
   from a counter.
4. Display indices: conventional symbols (event e, component k, node i, draw j, chain c, others
   by first letter), collisions resolved within an equation; `Axis(latex=...)` overrides.
   `DiscreteMeasure` shows its equation, an axis table (index, size, retained or reduced),
   points and weights.
5. `Sobol` stratifies mixtures automatically; `share_over=` in `ai.discretize` and
   `ai.product(..., rule=...)` shares the base randomness along the named axes (keys are not
   split along them), so physical samples still carry those axes.
6. Tutorials: introductory ones use no explicit axis names; names appear where they solve a
   problem.

Delivered as planned above (commits ec66230 to the tutorial commit), with these notes:

1. A `NamedArray` with no named axes left (a full reduction, an unbatched integral) is a plain
   JAX array, so `jax.grad` accepts it; JAX refuses pytree or `__jax_array__` outputs there.
   `Marginal.log_value` stays a `NamedArray`, so its batch axes survive `ai.map`.
2. An automatic axis equals its display name (`x.batch_axes == ("draw",)`), and alignment
   compares identities with `same_axis`. Inside NumPyro models, automatic names follow the
   plates' positions; plain NumPyro sites sampled in plates come back as NamedArrays named after
   the plates.
3. Independently made discrete measures stack: their integration axes, which must have the
   same names, line up by position.
4. `DiscreteMeasure` methods take plain arrays aligned by position (batch axes, then
   integration axes, right-aligned).
5. Recompilation: passing objects with fresh automatic axes to a jitted function compiles once
   per new identity; a concrete key gives the same identity again. Named axes avoid it.
6. Known limits found while restyling the tutorials: a structured distribution built inside
   `ai.map` with NumPyro fields that depend on the mapped values leaks tracers (its field
   records are static); a mixture of components whose leaf supports differ needs `support=`;
   `GenerativeModel` populations are not distributions that `ai.integrate` accepts.

Tests: `tests/test_axis_identity.py` (8) and new `NamedArray` tests in `tests/test_named_axes.py`.
The suite is 525 passed, 1 skipped; every tutorial, user-guide page and the landing page run.

## Simplified axis semantics and compositional fixes (done)

Requested after review: drop hidden axis identities and any AstroInfer replacement for
`jax.jit`, and prefer simpler semantics to infrastructure that compensates for them.

1. An axis is its name. `Axis(name, latex=None)` compares and hashes by name, so it equals a
   plain string; an automatic axis only differs in a flag that lets NumPyro plates rename it.
   Matching names pair, different names cross. Two independent samples with a `draw` axis of
   the same size pair by position, as NumPy arrays would; rename one to cross them. There are
   no identities, seeds or relabeling, and no `ai.jit`.
2. An operation that adds an axis to an object that already has one with the same name picks a
   free name (`draw_1`, `node_1`, `component_1`) within that object's layout. Rules resolve
   their automatic axis against the distribution they discretize.
3. Plain `jax.jit` compiles once per set of names and sizes, so fresh samples and fresh
   measures reuse the compiled program.
4. Named and unnamed inputs: an unnamed input takes the name of the one named axis when its
   batch shape matches (in `ai.map`, distribution methods and parameter construction); every
   other combination raises an error that asks for names. Names are never dropped silently.
5. Functions held by distributions and structured fields are pytrees (`_closures.Closure`):
   captured arrays are leaves, code and other captured values are static. Structured
   distributions whose fields close over mapped values work inside `ai.map`, `jax.vmap`,
   `jax.jit` and `jax.grad`, and inline lambdas made by the same line do not recompile.
   Static configuration hashes by content for the same reason.
6. `MonteCarlo`, `Sobol` and `Quadrature` stratify explicit mixtures, nested mixtures (the
   inner component axis gets a free name), conditional mixtures and mixture fields of
   structured distributions (lifted to a mixture of copies of the structured distribution).
   `sample` stays ordinary sampling.
7. `DiscreteMeasure` equations write the product with `\times`, and its points section uses
   the parameter display.

Tests: `tests/test_compositional_regressions.py` (14), covering mapped structured
distributions, jit reuse, stratification, `share_over` with mass-dependent fractions and with
mass-dependent components (shared base coordinates, different physical spins), the named and
unnamed policy, the display, and a hierarchical inference with a mass-dependent spin mixture,
a shared-randomness numerical product and NUTS recovery of the hyperparameters.
`tests/test_axis_identity.py` now tests the name-only semantics. The suite is 540 passed,
1 skipped.

Follow-up: a mixture of components with different interval supports now takes the smallest
interval containing them (the mixture density is zero in any gap); supports that are not
intervals of the real line still need `support=`. `GenerativeModel` populations stay outside
`ai.integrate`: they belong to the legacy machinery, and structured distributions replace them.
Tutorial 11 (rotation across the Kraft break) shows `ai.map` over functions that build
distributions, mass-dependent mixtures, `ai.product` with a rule, how rules split mixtures,
Gauss quadrature in the tails, `share_over` and its cost, and pairing and crossing axes.

## Core rewrite (astroinfer-core-rewrite.md), in progress on branch core-rewrite

Phase A (done, commit a7ad19f and after): `packages/astroinfer-core` implements the
specification's public namespace (axes, parameters, distributions with the NumPyro adapter,
algebra, measures, discretization, integration, marginalization, gaussian, display) with the
test matrix of section 15.1 (`packages/astroinfer-core/tests`). Design notes:

- Unnamed batch dimensions get positional names `__batch0` (last), `__batch1`, ...; mixing
  them with explicitly named leaves in one object raises (ambiguous).
- One engine: `_batch.map_over` strips named axes one at a time with `jax.vmap`; structural
  objects expose `_ai_batch_layout` and keep inner axes (mixture components, integration axes)
  out of it; `_ai_renamed` hooks update static axis names on rename.
- NumPyro laws are stored canonically (leaves broadcast to the batch shape, batch dims named);
  the single law is rebuilt with `_trim` of stored batch shapes.
- Core calls `sample_single(..., key=k)` by keyword so keyword-only user signatures work.
- Mixtures: homogeneous (one law over a component axis) or heterogeneous tuples; discretize
  takes a structure-aware path (quotas floor(N/K) for MonteCarlo/Sobol, Stratified per
  component, padding with -inf weights) so mass-dependent weights stay compact.

Phase B (next): main package rebuilt on core; legacy features (StructuredDistribution with
`.given` and field conditionals, conditional mixtures, numerical `ai.product(outer, kernel,
...)`, CapabilityError, Axis) as compatibility shims in main.
