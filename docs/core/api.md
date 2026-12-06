# Core reference

Every name below is importable from `astroinfer_core` and from `astroinfer`. Methods described
as taking ONE value see plain JAX arrays with no batch axes; the batched forms map them over the
named batch axes of their arguments.

## Named axes

| name | contract |
|---|---|
| `AxisLayout(names, shape)` | The names and sizes of an object's external axes. `sizes`, `ndim`, `index(a)`, `size(a)`, `select(axes)`, `drop(*axes)`, `rename(mapping)`. `AxisLayout.union(*layouts)` keeps first-occurrence order; equal names align, and their sizes must be equal or one of them 1. |
| `NamedArray(values, axes=())` | A JAX array whose leading dimensions are named; the rest are core dimensions. Properties `values`, `axes`, `layout`, `sizes`, `shape`, `core_shape`, `ndim`, `size`, `dtype`. |
| `x.isel(**selection)` | An integer removes the axis; a slice or a 1-D integer array keeps it. Boolean masks are rejected (their size depends on the data). |
| `x.transpose(*axes)`, `x.rename_axes(mapping, **names)`, `x.stack_axes(axes, axis)` | Permute, rename or merge named axes; core dimensions are unchanged. |
| `x.sum`, `mean`, `std`, `var`, `min`, `max`, `prod`, `any`, `all`, `logsumexp`, `logmeanexp` | Reduce named axes (by name), dimensions (by integer) or everything (`None`). With no named axis left the result is a plain JAX array, which `jax.grad` accepts. |
| arithmetic, comparisons, `@` | Two NamedArrays align their named axes by name and broadcast their core dimensions. A plain array broadcasts by position against the full shape, and must not add dimensions. A plain JAX array on the left of an operator converts the NamedArray and drops the names. |
| `with_axes(value, axes)` | Name the leading dimensions of a plain array, or rename the existing external axes of a NamedArray, typed value, law or measure (one name per axis). |
| `map(fn, *args, **kwargs)` | Call `fn`, written for ONE value of each argument, over the union of the arguments' named batch axes. Plain arrays and other Python values are shared by every call. Numeric outputs get the mapped axes in front of their own axes. |
| `batched(fn)`, `batched_method(fn)` | Decorators: map over every argument, or over `self` only. |
| `stack(values, axis)`, `concatenate(values, axis)` | Stack compatible objects along a new leading axis, or join them along an existing one. |

## Typed parameters

| name | contract |
|---|---|
| `parameter_dataclass(cls)` or `parameter_dataclass(name=, latex=, frozen=True)` | Make a class a frozen dataclass, a JAX pytree and a `Parameters` subclass. The constructor gains the keyword `batch_axes=`. |
| `parameter(name=, latex=, index=(), index_latex=(), support=, default=, default_factory=)` | A field with display metadata, an intrinsic index (one name per intrinsic dimension; scalar by default) and a NumPyro support. A nested field with an `index` holds several nested values within ONE parent value. |
| `ParameterSpec` | The metadata of one field. |
| `Parameters` | `batch_layout`, `batch_axes`, `batch_shape`, `name`, `latex`; `field_specs()`, `flat_field_specs()`, `field(path)`, `isel(**sel)`, `obj[i]`, `transpose_axes`, `rename_axes`, `stack_axes`, `broadcast()`, `replace(**fields)`, `to_dict()`, `to_flat_dict()`, `from_dict(values, batch_axes=)`, `distribution(batch_axes=, **fields)`. Attribute access returns the stored (compact) array. |
| `VectorLayout.from_template(value)` | The ordered real coordinates of ONE unbatched value: `pack(value)`, `unpack(vector)`, `size`. |

A field stores its own external axes. Explicitly named leaves keep their axes, unnamed batch
dimensions get positional names, and one object that mixes the two raises `AxisError`. With
`batch_axes=`, every unnamed batched field must have one dimension per named axis (size 1 where
it does not vary).

## Distributions

| name | contract |
|---|---|
| `Distribution[T]` | A normalized law over values of `output_type`. Subclasses implement any of `sample_single(key)`, `logpdf_single(value)` and `from_unit_single(u)` with `unit_dim`, and get `sample(key=, N=None, axis=None)`, `logpdf(value)` and `from_unit(u)`. A missing capability raises `NotImplementedError`. |
| `ConditionalDistribution[C, T]` | A law given ONE structured input: `sample_single(inputs, key)`, `logpdf_single(value, inputs)`, `from_unit_single(u, inputs)`, the batched forms with `inputs`, and `condition(inputs)`. |
| `conditional(factory, input_type=, output_type=)` | A conditional law from a function that returns ONE law for ONE input. |
| `as_distribution(value)` | A core law; NumPyro distributions keep their batch and event shapes, with positional names for the batch dimensions. |
| `Type.distribution(**fields)` | A law with one independent law per field. A NumPyro field law has the field's intrinsic dimensions reinterpreted as event dimensions (`.to_event` is applied for you). A value, or a field left out that has a dataclass default, is fixed: every draw holds it, and a different value has log density $-\infty$. |

`sample` uses a required key (an integer or a JAX key). With `N` it adds a new axis after the
law's batch axes, named `draw` (or a free variant) unless `axis=` is given. Transports exist for
NumPyro laws with a closed-form inverse CDF, for multivariate normals, and, by bisection on the
CDF, for scalar laws with finite support bounds.

## Algebra

| name | contract |
|---|---|
| `product(*factors)` | The independent product; one draw is a tuple. |
| `mixture(components, weights=, logits=, axis="component")` | $p(x) = \sum_k w_k\,p_k(x)$ over ONE law batched along `axis`, or over a sequence of laws with the same output. Weights may carry other named axes (a mass grid, say); the components are not copied along them. |
| `MixtureDistribution` | `components`, `log_weights`, `component_axis`, `n_components`. |

## Discrete measures

| name | contract |
|---|---|
| `DiscreteMeasure(points, log_weights, integration_axes, normalized=False)` | $\sum_i w_i\,\delta_{x_i}$ for each batch element. Points are typed values or NamedArrays; log weights are a NamedArray, a tuple of factors, or a plain array with the integration shape. |
| properties | `points`, `log_weight_factors`, `log_weights` (the full tensor, for inspection), `integration_axes`, `integration_layout`, `batch_layout`, `n_points`, `normalized`, `log_mass`. |
| `from_samples(points, integration_axes)` | Equal weights $1/n$. |
| `reweight(log_factor)` or `reweight(log_values=)` | Multiply the weights; the result is unnormalized. |
| `normalize()` | Divide by the mass of each batch element; zero or nonfinite mass raises. |
| `sample(key=, N=, axis=)` | Draw points with probabilities proportional to the weights. |
| `integrate(fn)`, `log_integrate(log_fn)` | $\sum_i w_i f(x_i)$ and $\log\sum_i w_i e^{\log f(x_i)}$ per batch element; `fn` takes ONE point. |

## Discretization

| name | contract |
|---|---|
| `discretize(law, rule=, key=None, share_over=())` | Apply `rule` to every law of the batch. Random rules need `key`; every batch element gets its own key except along `share_over`, whose elements share the base random numbers while their physical points still follow each law. |
| `MonteCarlo(N, axis="node", stratify=True)` | $N$ draws, weights $1/N$. |
| `Sobol(N, axis="node", randomize=True, stratify=True)` | $N$ Sobol points in the unit cube, transported; a random shift with `randomize`. Powers of two keep the balance. |
| `Quadrature(nodes, family="gauss_legendre", axes="node")` | Tensor quadrature with `nodes` per dimension: `gauss_legendre` or `midpoint` through the transport, or `matched` (Gauss-Hermite for Normal and multivariate normal, Gauss-Legendre for Uniform, a tensor product for typed laws). |
| `Importance(proposal, rule)` | Nodes of the proposal reweighted by $p/q$, not normalized. |
| `Stratified(rule)` | `rule` in full for every mixture component. |
| `DiscretizationRule` | Base class: implement `discretize_single(law, key=)` and `stochastic`. |

`MonteCarlo` and `Sobol` treat a mixture (or a typed law with a mixture field) with a total
budget $N$: component $k$ gets $\lfloor N/K\rfloor$ points, plus one for the first $N \bmod K$
components, padded with zero weights. `Stratified(rule)` gives every component the whole rule.

## Integration and contraction

| name | contract |
|---|---|
| `integrate(fn, over=, rule=None, key=None)` | Over a measure (no rule) or over a law with a discretization rule. On a normalized measure this is an expectation. |
| `log_integrate(log_fn, over=, rule=None, key=None)` | Also accepts an analytic marginalization rule. |
| `contract(*factors, over=)`, `log_contract(*log_factors, over=)` | Multiply scalar-per-index factors aligned by name and sum out the axes `over`, one at a time; the log form is stable when the factors peak in different places. |

## Marginalization

| name | contract |
|---|---|
| `marginalize(log_fn, over=, rule=None, key=None)` | $Z = \int f\,d\mu$ and the conditional law $f\mu/Z$, as a `Marginal(log_value, posterior, valid)`. A zero or undefined integral gives `valid=False` and no usable posterior. |
| `MarginalizationRule` | Implement `marginalize_single(log_fn, measure, key=)` and optionally `log_integral_single`. |
| `log_density(law)`, `LogDensity` | $x \mapsto \log p(x)$ that keeps the law, for analytic rules. |
| `log_overlap(p, q, rule=None, key=None)` | $\log\int p(x)\,q(dx)$, with `q` a law (and a rule) or a measure. |
| `MixtureOverlap(component_rule)` | Integrates mixtures pair by pair with `component_rule`. |

## Gaussian mathematics

| name | contract |
|---|---|
| `DiagonalCovariance(variance)`, `CholeskyCovariance(scale_tril)`, `LowRankCovariance(diagonal, factor)` | ONE covariance $C$: `whiten(x)` applies $W$ with $W^\top W = C^{-1}$, `color(x)` applies $W^{-1}$, `logdet()` is $\log\det C$. The low-rank operator never forms an $n\times n$ matrix. |
| `Gaussian(mean, scale_tril)` | A nonsingular Gaussian over every real coordinate of one value (scalar, array or typed). |
| `GaussianFactor(design, target, log_constant)` | $\log f(\beta) = c - \tfrac12\lVert y - A\beta\rVert^2$: `from_observation`, `from_prior`, `combine`, `embed`, `condition`, `compress` (QR), `fit`, `marginalize(prior=)`. `prior=None` is integration with a flat prior, valid only at full column rank. |
| `GaussianQuadratic(check_points=0, tolerance=1e-6)` | Exact integration of a log function that is quadratic in the coordinates of a Gaussian law. Choosing it declares that the function is quadratic. |

## Display

| name | contract |
|---|---|
| `RichDisplay` | Base class of the notebook displays: `describe()`, `_repr_html_()`, `_repr_markdown_()`. |
| `ObjectDescription(title, category, equation, fields, methods, ...)` | What a display shows, as data. |
