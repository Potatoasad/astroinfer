---
kernelspec:
  name: python3
  display_name: Python 3
---

# Named axes

```{code-cell} python
:tags: [remove-cell]

get_ipython().display_formatter.formatters["text/markdown"].enabled = False
import astroinfer.display
astroinfer.display.set_options(expanded=True)
```

A parameter type describes ONE value: one binary, one observation, one coin. Its core axes,
declared with `parameter(index=...)`, belong to that one value. Any further leading axes are
batch axes, and they mean "many values". astroinfer gives batch axes names, mostly without you
asking, so that it can tell which batches line up with which. You can work through the
introductory examples without ever naming an axis; this page explains what happens and when
naming one yourself helps.

```{code-cell} python
import jax
import jax.numpy as jnp

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass
```

## Axes you do not name

We use a coin and a sequence of flips. `Flips` has one core axis, `flip`, because one
observation is a whole sequence. The measurement process is written for ONE coin and ONE
sequence of flips:

```{code-cell} python
@parameter_dataclass
class Coin:
    p: float = parameter(latex="p")


@parameter_dataclass
class Flips:
    heads: float = parameter(index=("flip",))


class CoinFlips(ai.MeasurementProcess):
    parameter_type = Coin
    data_type = Flips

    def sample_single(self, theta, key):
        """Given ONE coin and ONE key, flip it 20 times."""
        return Flips(heads=jax.random.bernoulli(key, theta.p, (20,)).astype(float))

    def logpdf_single(self, d, theta):
        """Given ONE sequence of flips and ONE coin, return ONE log likelihood."""
        h = d.heads
        return jnp.sum(h * jnp.log(theta.p) + (1 - h) * jnp.log1p(-theta.p))
```

Drawing 1000 coins from a prior gives them a batch axis named `draw`. Flips simulated from those
coins inherit the axis, and so their likelihood pairs each sequence with the coin that made it:

```{code-cell} python
import numpyro.distributions as dist

coins = Coin.distribution(p=dist.Beta(2.0, 2.0)).sample(N=1000, key=0)
flips = CoinFlips().sample(coins, key=1)
CoinFlips().logpdf(flips, coins)
```

The result has one value per draw. The `draw` axis was named automatically. Other operations
name the axes they make in the same way: a discretization rule makes a `node` axis, a mixture of
a batch of components a `component` axis, `catalog.measure` an `event` axis and `ai.infer` the
`chain` and `draw` axes of its draws. An axis is its name and nothing more, so two objects with a
`draw` axis of the same size pair element by element, as two arrays of the same shape do in
NumPy. When an operation adds an axis to an object that already has one with the same name, the
new axis gets a free name instead (`draw_1`, `node_1`), so the two form every combination.

An object built from plain arrays also has named batch axes. Its batch dimensions get
positional names, `__batch0` for the last one, `__batch1` for the one before it, and so on,
which displays show as `#0`, `#1`:

```{code-cell} python
Coin(p=jnp.linspace(0.2, 0.8, 5)).batch_axes
```

Positional names make unnamed batches align from the right, as NumPy arrays do. They say nothing
about what the axis means, so two unrelated unnamed batches of the same size pair by accident.
Name independent batches before combining them.

## Naming axes yourself

Pass `batch_axes` when you build an object that holds many values, or `axis=` when an operation
makes one:

```{code-cell} python
coins = Coin(p=jnp.linspace(0.2, 0.8, 5), batch_axes=("experiment",))
coins
```

The display lists the batch axis `experiment` with its five entries and the index symbol $e$
it uses in equations. `ai.with_axes(obj, names)` names the axes of an existing object, one name
per batch axis, and `obj.rename_axes(old="new")` renames them. Naming declares what the existing
axes mean; it does not change the numbers.

One object cannot mix fields with named axes and fields whose batch dimensions have no names,
because there is no way to tell how they align. astroinfer raises an error asking you to name
them:

```{code-cell} python
:tags: [raises-exception]

@parameter_dataclass
class Experiment:
    p: float
    n_flips: float


Experiment(p=ai.with_axes(jnp.linspace(0.2, 0.8, 5), ("experiment",)),
           n_flips=jnp.full(5, 20.0))
```

Passing `batch_axes=("experiment",)` instead names both fields at once.

## How named axes combine

Whenever astroinfer combines several batched inputs it uses three rules. The same axis pairs
element by element. Axes with different names form every combination. An input without an axis
is shared along it. Axes with the same name must have the same size (or size 1), and the result's axes
appear in the order they first occur among the inputs. To cross two batches whose axes share a
name, such as two samples with a `draw` axis each, rename one of them. Observed sites in a NumPyro model
are the exception: there, axes with different names raise an error instead of forming every
combination (see [Observed sites](numpyro-models.md#observed-sites)).

Each named coin makes one sequence of flips:

```{code-cell} python
flips = CoinFlips().sample(coins, key=0)
flips
```

Each coin produced one observation, so the data keep the `experiment` axis, and every
observation has its core axis `flip` of 20 entries. To compare every
experiment with seven hypotheses, give the hypotheses their own axis name:

```{code-cell} python
hypotheses = Coin(p=jnp.linspace(0.05, 0.95, 7), batch_axes=("hypothesis",))
log_L = CoinFlips().logpdf(flips, hypotheses)
log_L
```

The result is a `NamedArray` with axes `experiment` and `hypothesis`, of shape (5, 7). If
instead each experiment has its own hypothesis, rename the axis so that the names match, and
the likelihood is evaluated pairwise with shape (5,):

```{code-cell} python
own = Coin(p=jnp.linspace(0.1, 0.9, 5), batch_axes=("hypothesis",))
CoinFlips().logpdf(flips, own.rename_axes(hypothesis="experiment"))
```

`logpdf_single` did not change between the two calls. Hypotheses built from a plain array get
the positional axis `#0`, which is a different name from `experiment`, so they also form every
combination, with shape (5, 5):

```{code-cell} python
CoinFlips().logpdf(flips, Coin(p=jnp.linspace(0.1, 0.9, 5))).shape
```

A sample axis made by `N` is named `draw` automatically; `axis=` chooses the name:

```{code-cell} python
CoinFlips().sample(coins, key=1, N=3, axis="repeat")
```


## Named arrays

Many results are plain numbers per batch element. They come back as a `NamedArray`: a JAX
array whose leading axes have names. It prints as the array, followed by its axes, and it can be
used anywhere a JAX array can: `jnp` functions, NumPyro distributions, `jax.jit` and
`jax.grad` all accept it. Arithmetic between two named arrays aligns by the rules above:

```{code-cell} python
log_prior = ai.NamedArray(jnp.zeros(7), axes=("hypothesis",))
log_post = log_L + log_prior
log_post
```

Reductions and indexing work by position, as for any array, or by name. The evidence under a
uniform grid of hypotheses is a log mean over the `hypothesis` axis, one value per experiment:

```{code-cell} python
log_post.logmeanexp(axis="hypothesis")
```

The same reduction is `log_post.logmeanexp(axis=1)`, and `log_post[0]`,
`log_post["experiment", 0]` and `log_post.isel(experiment=0)` all select the first experiment.
`transpose("hypothesis", "experiment")` reorders by name.

The names survive operations that astroinfer controls: arithmetic, reductions, indexing and
`ai.map`. A `jnp` function returns a plain JAX array, because JAX has no way to carry them
through. `jnp.exp(x)` is a plain array and `ai.map(jnp.exp, x)` keeps the names. With a plain
array as the other operand, `x + array` broadcasts by position against the full shape, as
`jnp.add(x, array)` does, and keeps the names; a plain array with more dimensions than `x`
raises, since its extra axes would have no names. Axes after the named ones are unnamed
trailing axes, carried along as part of each element.

## Mapping your own functions

`ai.map(fn, *args, **kwargs)` applies a function written for ONE object over the aligned
batch axes of its arguments:

```{code-cell} python
def odds(coin, scale):
    """Given ONE coin, return ONE odds ratio."""
    return scale * coin.p / (1 - coin.p)


ai.map(odds, coins, 2.0)
```

Parameter dataclasses and named arrays anywhere in the arguments are mapped; the function
receives one element of each. Numbers, plain arrays and unbatched objects reach every call
unchanged. A plain array is shared even when its length matches a batch axis, so here every
coin sees all three scales and the result has the core shape (3,):

```{code-cell} python
ai.map(odds, coins, jnp.array([1.0, 2.0, 3.0])).shape
```

To pair the scales with something, give them a name with `ai.with_axes`. astroinfer does not look inside closures, so pass a batched object as an argument
when the function should map over it. A function may return a scalar, an array, a parameter
dataclass or a `NamedArray`; any axes a returned object names itself come after the mapped
axes. `ai.map` works inside `jax.jit` and `jax.grad`, and axis names are static, so changing
the values does not recompile.

## Distributions

Every conditional distribution takes ONE structured input and aligns its batch axes by these
rules. A proposal that needs a sequence of flips and a hyperparameter takes a parameter type
holding both. Written for ONE observation and ONE hyperparameter value, it covers every
combination when the two carry different axis names:

```{code-cell} python
@parameter_dataclass
class Hyper:
    mu: float


@parameter_dataclass
class ProposalInput:
    flips: Flips
    hyper: Hyper


class Proposal(ai.ConditionalDistribution):
    input_type = ProposalInput
    output_type = Coin

    def sample_single(self, inputs, key):
        """Given ONE sequence of flips, ONE hyperparameter and ONE key, propose ONE coin."""
        centre = 0.5 * (inputs.flips.heads.mean() + inputs.hyper.mu)
        return Coin(p=jnp.clip(centre + 0.05 * jax.random.normal(key), 0.01, 0.99))


L = Hyper(mu=jnp.array([0.3, 0.5, 0.7]), batch_axes=("hyper",))
proposed = Proposal().sample(ProposalInput(flips=flips, hyper=L), key=0, N=200, axis="draw")
proposed
```

The proposals have the axes `experiment`, `hyper` and `draw`: every experiment crossed with
every hyperparameter value, 200 draws each. A corner plot flattens every batch axis into
points; here it compares the proposals of the three hyperparameter values:

```{code-cell} python
ai.corner_plot([proposed.isel(hyper=k) for k in range(3)],
               labels=[f"mu = {m}" for m in (0.3, 0.5, 0.7)])
```

Larger values of $\mu$ move the proposed coins to larger $p$.

A distribution can be batched too. `Type.distribution(..., batch_axes=...)` names the batch
dimensions of the NumPyro laws of its fields, and a function mapped with `ai.map` may return a
distribution, which gives a batch of distributions with the mapped axes. Its `sample` and
`logpdf` map over them too:

```{code-cell} python
from dataclasses import dataclass


@dataclass(eq=False)
class BetaCoin(ai.Distribution):
    a: jax.Array
    b: jax.Array
    output_type = Coin

    def sample_single(self, key):
        return Coin(p=jax.random.beta(key, self.a, self.b))

    def logpdf_single(self, coin):
        return jax.scipy.stats.beta.logpdf(coin.p, self.a, self.b)


def prior_for(coin):
    """Given ONE coin, return ONE Beta distribution centred near it."""
    return BetaCoin(a=20 * coin.p, b=20 * (1 - coin.p))


priors = ai.map(prior_for, coins)
priors
```

The fields `a` and `b` hold one value per experiment. Sampling draws from every prior at
once, and the corner plot shows the draws from the first and last experiments next to their
coins:

```{code-cell} python
prior_draws = priors.sample(key=0, N=2000, axis="draw")
ai.corner_plot([prior_draws.isel(experiment=0), prior_draws.isel(experiment=4),
                coins.isel(experiment=0), coins.isel(experiment=4)],
               labels=["prior of experiment 0", "prior of experiment 4",
                       "coin 0", "coin 4"])
```

## Selecting, renaming and combining

These operations change which axes an object has without changing what its values mean:

```{code-cell} python
draws = Coin(p=jax.random.uniform(jax.random.key(0), (4, 250)), batch_axes=("chain", "draw"))
draws.isel(chain=0)
```

Selecting chain 0 removes the `chain` axis and leaves 250 draws. `stack_axes` merges axes
into one:

```{code-cell} python
draws.stack_axes(("chain", "draw"), axis="sample")
```

An integer in `isel` removes the axis; a slice or an index array keeps it.
`ai.stack(objects, axis=...)` makes a new leading axis and `ai.concatenate(objects,
axis=...)` joins along an existing one. `obj.field("heads")` returns one field as a
`NamedArray` with the batch axes that field has; its core axes follow as unnamed trailing
dimensions:

```{code-cell} python
flips.field("heads")
```

Core axis names such as `flip` describe the dimensions of ONE value. They are labels for
displays and never align with batch axes.

## Pitfalls

Matching names declare that two batches line up. They do not check that two independently
loaded catalogs list the same events in the same order, and two independent samples with a
`draw` axis of the same size pair by position. Rename one of them when you mean every
combination. The same holds for positional names: two unrelated batches built from plain arrays
of the same length both get `__batch0` and pair element by element.

Axis names are static, so `jax.jit` compiles a function once for each set of names and sizes.
Fresh samples with the same names and sizes reuse the compiled program.

Passing a named object straight to `jax.vmap` leaves its names describing an axis that is no
longer there, and astroinfer raises an error. Use `ai.map`, or pass the plain arrays of the
fields (`coins.p`) to `jax.vmap`.
