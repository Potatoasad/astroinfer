# The core package

`astroinfer-core` is the mathematical layer of astroinfer. It holds named batch axes, typed
parameters, probability laws, discrete numerical measures, discretization rules, integration,
marginalization and Gaussian elimination. It has no dependency on astronomy packages, pandas,
plotting or file IO, and `import astroinfer as ai` re-exports every name in it, so most users
never import it directly:

```python
import astroinfer_core as ac   # the same classes as ai.Parameters, ai.Sobol, ...
```

## One object at a time

Every method you write, and every function the library calls for you, describes ONE object:
one star, one image, one event. A typed value stores the intrinsic dimensions of one object (a
vector field, an image, a covariance) at the end of each array; any further leading dimensions
are *external batch axes*, which have names. The library maps your single-object code over the
batch axes with `jax.vmap`, one axis at a time.

Two batches with the same axis name pair element by element. Different names form every
combination. A batch made without a name gets a positional name, `__batch0` for the last batch
dimension, `__batch1` for the one before it, and so on, which the displays show as `#0`, `#1`.
Unnamed batches therefore align from the right, as NumPy arrays do, and two unrelated unnamed
batches of the same size pair by accident. Name independent batches before combining them.

## Three kinds of object

The core keeps three mathematical objects apart:

- a *distribution* is a normalized probability law, $p(x\mid c)$;
- a *discrete measure* is a finite positive weighted sum of point masses,
  $\mu(dx) = \sum_i w_i\,\delta_{x_i}(dx)$, not necessarily normalized;
- a *Gaussian factor* is a quadratic log function of coefficients,
  $\log f(\beta) = c - \tfrac12\lVert y - A\beta\rVert^2$, not necessarily a probability law.

A distribution can be discretized into a measure with a rule. A measure can be integrated,
reweighted and normalized. A Gaussian factor can be combined with others and integrated
exactly.

## Layers

| module | contents |
|---|---|
| `axes` | `AxisLayout`, `NamedArray`, `map`, `with_axes`, `batched`, `stack`, `concatenate` |
| `parameters` | `parameter_dataclass`, `parameter`, `Parameters`, `VectorLayout` |
| `distributions` | `Distribution`, `ConditionalDistribution`, `conditional`, `as_distribution` |
| `algebra` | `mixture`, `MixtureDistribution`, `product` |
| `measures` | `DiscreteMeasure` |
| `discretization` | `discretize`, `MonteCarlo`, `Sobol`, `Quadrature`, `Importance`, `Stratified` |
| `integration` | `integrate`, `log_integrate`, `contract`, `log_contract` |
| `marginalization` | `marginalize`, `Marginal`, `MarginalizationRule`, `log_density`, `log_overlap`, `MixtureOverlap` |
| `gaussian` | covariance operators, `Gaussian`, `GaussianFactor`, `GaussianQuadratic` |
| `display` | `RichDisplay`, `ObjectDescription` |

The [core reference](api.md) lists every name with its contract, and
[the core examples](examples.md) run the acceptance examples of the design.
