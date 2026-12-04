---
title: astroinfer
kernelspec:
  name: python3
  display_name: Python 3
site:
  hide_outline: true
  hide_title_block: true
---

```{code-cell} python
:tags: [remove-cell]

# Show astroinfer objects with their HTML display (as Jupyter does), not the short markdown one.
get_ipython().display_formatter.formatters["text/markdown"].enabled = False
# Open every object display, so readers see the contents without having to click.
import astroinfer.display
astroinfer.display.set_options(expanded=True)

from pathlib import Path


def run_snippet(name):
    """Run snippets/<name>.py here; the diagrams in each tab show its pieces."""
    path = Path("snippets") / f"{name}.py"
    exec(compile(path.read_text(), str(path), "exec"), globals())
```

```{image} assets/astroinfer-logo.svg
:alt: astroinfer
:width: 300px
:align: left
:class: logo-light
```

```{image} assets/astroinfer-logo-dark.svg
:alt: astroinfer
:width: 300px
:align: left
:class: logo-dark
```

**astroinfer** is a JAX-based framework for astrophysical simulation and Bayesian inference.
Define a physical system and its measurement process once, then use the same model to simulate
observations, estimate individual parameters, and model and infer population distributions.

{button}`Get started <getting-started.md>` {button}`Examples <examples.md>` {button}`Installation <installation.md>`

:::::::{tab-set}

::::::{tab-item} Coin flips

```{code-cell} python
:tags: [remove-cell]

run_snippet("coin_flip")
```

Imagine an experiment in which you flip a coin 50 times and write down the whole list of heads
and tails as your data. Here is how you would implement it:

:::::{div}
:class: rail

::::{div}
:class: rail-gut

:::{div}
:class: dag-node dag-theta

$\theta$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Parameters $\theta$
:::

A coin has a probability $p$ of landing heads.

```{literalinclude} snippets/coin_flip.py
:start-after: --- theta
:end-before: --- data
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\mathcal{L}(d\mid\theta)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Measurement process $\mathcal{L}(d\mid\theta)$
:::

Flipping the coin 50 times gives a list of heads and tails. `sample_single` simulates the 50
flips, and `logpdf_single` returns the log probability of a given list for a coin with
probability $p$.

```{literalinclude} snippets/coin_flip.py
:start-after: --- measurement
:end-before: --- end
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$d$
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Data $d$
:::

The data are the 50 flips, `True` for heads. `index` makes `heads` an array along an axis named
`flip`.

```{literalinclude} snippets/coin_flip.py
:start-after: --- data
:end-before: --- measurement
:language: python
```

::::

:::::

Every astroinfer object has a display in a notebook. The experiment shows its methods and its
settings:

```{code-cell} python
experiment = FlipCoin(n_flips=50)
experiment
```

A coin with $p = 0.7$ shows its one parameter, with the name given in `Coin`:

```{code-cell} python
coin = Coin(p=0.7)
coin
```

We ask the measurement process to run the 50-flip experiment 1000 times for this coin:

```{code-cell} python
d = experiment.sample(coin, N=1000, key=0)
d
```

`d` is one `Flips` object that holds all 1000 experiments: the display lists their batch axis,
named `draw` automatically, and the core axis `flip` of each experiment. The likelihood works on
the whole batch, and returns one value of $\log\mathcal{L}(d\mid\theta)$ per experiment:

```{code-cell} python
log_like = experiment.logpdf(d, coin)
log_like
```

`sample_single` and `logpdf_single` were written for one experiment. astroinfer applies them to
batches of any shape and manages the random keys.

Parameter estimation samples the posterior of $p$ with NUTS. Here we give it the first
experiment and a uniform prior on $p$:

```{code-cell} python
priors = {"p": dist.Uniform(0, 1)}
posterior = experiment.PE(d[0], priors, seed=0, as_posterior=True)
posterior
```

After 50 flips, 33 of them heads, the posterior is much narrower than the prior, and its 90%
interval, 0.54 to 0.76, contains the true $p = 0.7$:

```{code-cell} python
prior = Coin.distribution(p=priors["p"])
ai.corner_plot([prior.sample(key=1, N=4000), posterior.theta, coin],
               labels=["prior", "posterior", "true coin"])
```

The evidence of each experiment, $\int \mathcal{L}(d\mid p)\,\pi(p)\,dp$, is an integral over the
prior. `ai.discretize` turns the prior into 1024 weighted Sobol points, and `log_integrate` sums
the likelihood over them, for the first ten experiments at once:

```{code-cell} python
nodes = ai.discretize(prior, rule=ai.Sobol(N=1024), key=0)
nodes.log_integrate(log_values=experiment.logpdf(d[:10], nodes.points))
```

The points have an automatic `node` axis and the experiments their `draw` axis, so every
experiment meets every point, and the integral reduces `node`: one evidence per experiment.

:::{dropdown} Imports for this example
```{literalinclude} snippets/coin_flip.py
:start-after: --- imports
:end-before: --- theta
:language: python
```
:::

::::::

::::::{tab-item} Transit

```{code-cell} python
:tags: [remove-cell]

run_snippet("transit")
```

A planet that passes in front of its star blocks some of the star's light, once per orbit. A
telescope records the brightness of the star for 20 days, and from that light curve we want the
orbital period of the planet, the time of its first transit and its radius. We assume a star of
uniform brightness, a fixed transit duration and white noise:

:::::{div}
:class: rail

::::{div}
:class: rail-gut

:::{div}
:class: dag-node dag-theta

$\theta$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Parameters $\theta$
:::

A planet has an orbital period $P$, a time of first transit $T_0$ and a radius $R_p$, in units
of the radius of the star.

```{literalinclude} snippets/transit.py
:start-after: --- theta
:end-before: --- data
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\mathcal{L}(d\mid\theta)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Measurement process $\mathcal{L}(d\mid\theta)$
:::

During a transit the planet blocks a fraction $R_p^2$ of the light. `light_curve` writes this as
a box with smoothed edges, so that its gradient is defined everywhere. The telescope adds white
Gaussian noise with standard deviation `sigma` to every exposure.

```{literalinclude} snippets/transit.py
:start-after: --- measurement
:end-before: --- end
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$d$
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Data $d$
:::

The times, the measured fluxes and their errors, all along an axis named `time`, written $i$.

```{literalinclude} snippets/transit.py
:start-after: --- data
:end-before: --- measurement
:language: python
```

::::

:::::

We simulate the light curve of a planet with a period of 3 days, a first transit at 1.2 days
and a radius of 0.1 stellar radii. The `plot` method of `LightCurve` draws it with error
bars:

```{code-cell} python
telescope = Photometry(days=20.0, cadence=1 / 48, duration=0.2,
                       sigma=0.002)
truth = Planet(period=3.0, t0=1.2, radius=0.1)
lightcurve = telescope.sample(truth, key=0)

fig, ax = plt.subplots(figsize=(7, 3))
lightcurve.plot(ax, noise=True, color="#17243D")
ax.set_title("Simulated light curve");
```

The seven transits, each $R_p^2 = 0.01$ deep, stand out above the noise. We run parameter estimation with
uniform priors that span a range of periods, transit times and radii:

```{code-cell} python
priors = {"period": dist.Uniform(2, 4), "t0": dist.Uniform(0, 2),
          "radius": dist.Uniform(0, 0.3)}
posterior = telescope.PE(lightcurve, priors, seed=0, as_posterior=True)
posterior
```

`posterior.theta` holds the samples as a batch of `Planet` objects, indexed by chain and draw. A
corner plot shows every pair of parameters, with the true planet as a star:

```{code-cell} python
ai.corner_plot([posterior.theta, truth], labels=["posterior", "true planet"])
```

For the posterior predictive, `posterior_predictive` draws noiseless light curves from 100
posterior samples, picked at random, with a copy of the telescope that has `sigma=0`. With
`noise=False`, `plot` draws the batch of 100 light curves as lines over the data:

```{code-cell} python
noiseless = Photometry(days=20.0, cadence=1 / 48, duration=0.2,
                       sigma=0.0)
predictive = noiseless.posterior_predictive(posterior, draws=100, key=1)

fig, ax = plt.subplots(figsize=(7, 3))
lightcurve.plot(ax, noise=True, color="#17243D", alpha=0.3)
predictive.plot(ax, noise=False, color="#418FC5", alpha=0.05)
ax.set_title("Posterior predictive light curves and the data");
```

:::{dropdown} Imports for this example
```{literalinclude} snippets/transit.py
:start-after: --- imports
:end-before: --- theta
:language: python
```
:::

::::::

::::::{tab-item} Star population

```{code-cell} python
:tags: [remove-cell]

run_snippet("star_population")
```

A telescope measures the flux and the parallax of 200 stars. Each star has a luminosity $L$ and
a distance $r$, and the luminosities follow a population distribution with mean $\mu_L$ and
width $\sigma_L$ in $\log_{10}L$. We want those two hyperparameters, $\Lambda=(\mu_L,\sigma_L)$,
without knowing the luminosity or distance of any single star. The model has a population level
above $\theta$:

:::::{div}
:class: rail

::::{div}
:class: rail-gut

:::{div}
:class: dag-node dag-theta

$\Lambda$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Hyperparameters $\Lambda$
:::

The mean $\mu_L$ and width $\sigma_L$ of the distribution of $\log_{10}L$.

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\pi(\theta\mid\Lambda)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Population model $\pi(\theta\mid\Lambda)$
:::

$\log_{10}L$ follows a normal distribution truncated to $[-3, 5]$, and the distance is uniform
between 0.5 and 2 kpc. The population is a distribution over `Star`, given field by field, and
conditioned on the hyperparameters, a `Hyper`.

```{literalinclude} snippets/star_population.py
:start-after: --- population
:end-before: --- measurement
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$\theta$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Parameters $\theta$
:::

Each star has a log luminosity and a distance.

```{literalinclude} snippets/star_population.py
:start-after: --- theta
:end-before: --- data
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\mathcal{L}(d\mid\theta)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Measurement process $\mathcal{L}(d\mid\theta)$
:::

The flux falls off as $1/r^2$, so $\log_{10}F = \log_{10}L - 2\log_{10}r$, and the parallax in
mas is $1/r$ for $r$ in kpc. The telescope measures both with Gaussian noise.

```{literalinclude} snippets/star_population.py
:start-after: --- measurement
:end-before: --- end
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$d$
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Data $d$
:::

The measured log flux and parallax of one star.

```{literalinclude} snippets/star_population.py
:start-after: --- data
:end-before: --- population
:language: python
```

::::

:::::

We draw 200 stars from the population with $\mu_L = 0$ and $\sigma_L = 0.7$ and observe each
one. `population.sample` returns a dictionary of arrays, and `Star.from_dict` turns it into a
batch of 200 `Star` objects:

We draw 200 stars from the population and measure them:

```{code-cell} python
Lambda_true = Hyper(mu_L=0.0, sigma_L=0.7)
stars = population.sample(Lambda_true, key=0, N=200)

telescope = Telescope(sigma_log_flux=0.2, sigma_parallax=0.3)
data = telescope.sample(stars, key=1)
data
```

Nearby stars have large parallaxes, and the measured flux falls with distance, with a spread
that comes from the spread of luminosities:

```{code-cell} python
ai.corner_plot(data)
```

The likelihood of $\Lambda$ for one star integrates over its unknown $\theta$,
$\int \mathcal{L}(d\mid\theta)\,\pi(\theta\mid\Lambda)\,d\theta$. In a NumPyro model,
`ai.discretize` turns the population at the current $\Lambda$ into 2048 Sobol points, the same
points at every step because the key is fixed, and `log_integrate` sums each star's likelihood
over them, one log integral per star. The stars are independent, so the model adds them:

```{code-cell} python
hyperprior = Hyper.distribution(mu_L=dist.Uniform(-2, 2), sigma_L=dist.Uniform(0.1, 2))


def model(data):
    L = ai.sample("Lambda", hyperprior)
    nodes = ai.discretize(population.condition(L), rule=ai.Sobol(N=2048), key=0)
    log_Z = nodes.log_integrate(log_values=telescope.logpdf(data, nodes.points))
    ai.factor("stars", log_Z.sum())


posterior = ai.infer(model, data, seed=0, summary=False)
posterior.summary()
```

The posterior gives $\mu_L = 0.08 \pm 0.06$ and $\sigma_L = 0.75 \pm 0.04$, within two standard
deviations of the true values of 0 and 0.7:

```{code-cell} python
ai.corner_plot([posterior.theta.Lambda, Lambda_true], labels=["posterior", "true values"])
```

Drawing one star from the population at each posterior sample of $\Lambda$ gives the inferred
population, which we compare with the 200 true stars, which the analysis never saw:

```{code-cell} python
inferred = population.sample(posterior.named_theta.Lambda, key=2)
ai.corner_plot([inferred, stars], labels=["inferred population", "true stars"])
```

:::{dropdown} Imports for this example
```{literalinclude} snippets/star_population.py
:start-after: --- imports
:end-before: --- theta
:language: python
```
:::

::::::

::::::{tab-item} Transit survey

```{code-cell} python
:tags: [remove-cell]

run_snippet("transit_survey")
```

A survey watches many stars for 90 days and reports a planet when the combined signal of its
transits is strong enough. Large planets on short orbits around quiet stars are easy to find;
small planets on long orbits around noisy stars are missed. From the planets it does find, we
want the distribution of planet radii, a normal distribution with mean $\mu_R$ and width
$\sigma_R$. Each system is a star and a planet, so the parameters are a nested parameter type,
and the population is a distribution over that type:

:::::{div}
:class: rail

::::{div}
:class: rail-gut

:::{div}
:class: dag-node dag-theta

$\Lambda$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Hyperparameters $\Lambda$
:::

The mean $\mu_R$ and width $\sigma_R$ of the planet radii, in Earth radii.

```{literalinclude} snippets/transit_survey.py
:start-after: --- hyper
:end-before: --- population
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\pi(\theta\mid\Lambda)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Population model $\pi(\theta\mid\Lambda)$
:::

`System.distribution` mirrors the nesting of `System`. Every star has the radius of the Sun, a
fixed value rather than a random one, and a photometric noise level drawn uniformly. The period
is uniform between 1 and 30 days, and the first transit falls uniformly within the first
period, so `t0` is a conditional field that reads `period`. The planet radius is the only
field that depends on $\Lambda$: a function of the hyperparameters, whose type `.given(Hyper)`
declares.

```{literalinclude} snippets/transit_survey.py
:start-after: --- population
:end-before: --- data
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$\theta$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Parameters $\theta$
:::

A `System` holds a `Star` and a `Planet`. Its fields are reached as `system.planet.radius`, and
batches, indexing and JAX transformations work through both levels.

```{literalinclude} snippets/transit_survey.py
:start-after: --- theta
:end-before: --- hyper
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\mathcal{L}(d\mid\theta)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Measurement process $\mathcal{L}(d\mid\theta)$
:::

A transit blocks a fraction $(R_p/R_\star)^2$ of the light for 0.2 days. Averaging the
$n_\mathrm{in}$ exposures taken during transits over the 90 days gives a signal-to-noise ratio
$\rho = (R_p/R_\star)^2\sqrt{n_\mathrm{in}}/\sigma_\star$, which the search measures with unit
Gaussian noise. It also reports the period, the time of first transit and the noise level of
the star, each with a small error.

```{literalinclude} snippets/transit_survey.py
:start-after: --- measurement
:end-before: --- trigger
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$d$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Data $d$
:::

The measured SNR, period, time of first transit and noise level of one system.

```{literalinclude} snippets/transit_survey.py
:start-after: --- data
:end-before: --- measurement
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$P(\mathrm{det}\mid d)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Detection trigger $P(\mathrm{det}\mid d)$
:::

A planet enters the catalog when its measured SNR is above 7.

```{literalinclude} snippets/transit_survey.py
:start-after: --- trigger
:end-before: --- model
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$\{d_i\}$
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Catalog $\{d_i\}$
:::

The measurements of the $E$ detected planets.

::::

:::::

The population is a `StructuredDistribution`. Its display lists the fields in the order they
are drawn, with the fixed stellar radius and the dependence of $T_0$ on $P$:

```{code-cell} python
population
```

We draw 400 systems with $\mu_R = 2$ and $\sigma_R = 0.8$, observe them and keep the
detections. With `.given(Hyper)`, the hyperparameters are the first
argument of `sample`:

```{code-cell} python
truth = Hyper(mu_R=2.0, sigma_R=0.8)
systems = population.sample(truth, key=0, N=400)
survey = TransitSurvey()
observed = survey.sample(systems, key=1)
detected = trigger.detect(observed, np.random.default_rng(2))
data = observed[detected]
data
```

The survey finds 161 of the 400 planets. The detected planets are larger on average, 2.6 Earth
radii against 2.1 for all 400, and few of the small ones on long orbits are found:

```{code-cell} python
ai.corner_plot([systems[~detected].planet, systems[detected].planet],
               labels=["missed", "detected"], fields=["period", "radius"])
```

Because the catalog holds only detected planets, each event's likelihood has to be divided by
the fraction $\alpha(\Lambda)$ of the population that the survey would detect. Here the
probability of detecting a system follows from its expected SNR,
$P(\mathrm{det}\mid\theta) = \Phi(\rho(\theta) - 7)$, so $\alpha(\Lambda)$ is the integral of that
probability over the population. `ai.integrate` computes it at 4096 Sobol points pushed through
the population; with a fixed key the points are the same at every $\Lambda$, so the estimate is
a smooth, differentiable function of $\Lambda$:

```{code-cell} python
def alpha(L):
    return ai.integrate(lambda s: norm.cdf(survey.snr(s) - trigger.threshold),
                        over=population.condition(L), rule=ai.Sobol(N=4096), key=5)

alpha(truth), jax.grad(lambda L: alpha(L).values)(truth)
```

The survey detects a fraction 0.355 of the population at the true $\Lambda$, and `jax.grad`
returns the derivatives as a `Hyper`: raising $\mu_R$ by one Earth radius raises $\alpha$ by
about 0.32. A `Hyper` with a named axis of 50 values of $\mu_R$ gives the whole curve in one
call, one value per entry of the `grid` axis:

```{code-cell} python
grid = Hyper(mu_R=jnp.linspace(0.5, 4.0, 50), sigma_R=0.8, batch_axes=("grid",))
alphas = alpha(grid)

fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
ax.plot(grid.mu_R, alphas.values, color="#418FC5")
ax.set(xlabel=r"$\mu_R$ [Earth radii]", ylabel=r"$\alpha(\Lambda)$",
       title=r"Detected fraction against $\mu_R$, with $\sigma_R = 0.8$");
```

The hierarchical model is an ordinary NumPyro model. `ai.sample` draws $\Lambda$ from a
structured hyperprior and, inside a plate over the catalog, one `System` per planet from the
population; the observed `ai.sample` adds $\log\mathcal{L}(d_i\mid\theta_i)$;
and `ai.factor` adds the selection term $-E\log\alpha(\Lambda)$, with $\log\alpha$ computed by
`ai.log_integrate`:

:::{div}
:class: landing-code

```{literalinclude} snippets/transit_survey.py
:start-after: --- model
:end-before: --- end
:language: python
```
:::

`ai.infer` runs NUTS on the model, with and without the selection term:

```{code-cell} python
settings = dict(seed=0, num_warmup=500, num_samples=1000, summary=False,
                mcmc_kwargs={"progress_bar": False})
corrected = ai.infer(survey_model, data, survey, selection=True, **settings)
naive = ai.infer(survey_model, data, survey, **settings)
corrected
```

`corrected.theta` holds a `Hyper` for $\Lambda$ and a `System` for each detected planet. Without
the selection term the posterior gives $\mu_R = 2.66 \pm 0.05$ and $\sigma_R = 0.59 \pm 0.04$, the
population of the detected planets. With it, $\mu_R = 1.95 \pm 0.22$ and
$\sigma_R = 0.82 \pm 0.10$, within one standard deviation of the true 2 and 0.8:

```{code-cell} python
ai.corner_plot([naive.theta.Lambda, corrected.theta.Lambda, truth],
               labels=["without selection term", "with selection term", "true values"])
```

Drawing one planet from the population at each posterior sample shows the inferred radius
distributions against the true one:

```{code-cell} python
ai.corner_plot([population.sample(naive.named_theta.Lambda, key=6).planet,
                population.sample(corrected.named_theta.Lambda, key=7).planet,
                population.sample(truth, key=8, N=2000).planet],
               labels=["without selection term", "with selection term", "true population"],
               fields=["radius"])
```

The corrected posterior is wider than the naive one, because the catalog holds few small
planets and the selection term has to account for the ones it misses.
[Distributions over parameter types](user-guide/distributions.md) and
[NumPyro models](user-guide/numpyro-models.md) describe the pieces used here.

:::{dropdown} Imports for this example
```{literalinclude} snippets/transit_survey.py
:start-after: --- imports
:end-before: --- theta
:language: python
```
:::

::::::

::::::{tab-item} Spin subpopulations

```{code-cell} python
:tags: [remove-cell]

run_snippet("spin_population")
```

Binary black holes may form in two ways: from isolated pairs of stars, which leave small spins
aligned with the orbit, and through encounters in dense clusters, which leave larger spins in
random directions. If cluster binaries dominate above some mass, the spin distribution changes
with the mass of the binary. We model the fraction of cluster binaries as a smooth step in the
primary mass $m_1$ around a transition mass $m_t$, and infer $m_t$ from noisy measurements:

:::::{div}
:class: rail

::::{div}
:class: rail-gut

:::{div}
:class: dag-node dag-theta

$\Lambda$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Hyperparameters $\Lambda$
:::

The transition mass $m_t$.

```{literalinclude} snippets/spin_population.py
:start-after: --- hyper
:end-before: --- masses
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\pi(m)\,\pi(\chi\mid m,\Lambda)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Population model $\pi(m)\,\pi(\chi\mid m,\Lambda)$
:::

The primary mass is uniform between 5 and 80 solar masses. The secondary has at least 5 solar
masses, so the mass ratio $q$ is uniform between $5/m_1$ and 1, a conditional field that reads
`m1`:

```{literalinclude} snippets/spin_population.py
:start-after: --- masses
:end-before: --- spins
:language: python
```

The spins are a mixture of two structured distributions over `Spins`. Its weights are a
function of the conditions, the masses and $\Lambda$, so the mixture is a distribution of the
spins conditional on both: the fraction of isotropic spins is
$\eta(m_1) = 1/(1 + e^{-(m_1 - m_t)/5})$.

```{literalinclude} snippets/spin_population.py
:start-after: --- spins
:end-before: --- data
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$\theta$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Parameters $\theta$
:::

A `Binary` holds its `Masses` and its `Spins`.

```{literalinclude} snippets/spin_population.py
:start-after: --- theta
:end-before: --- hyper
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\mathcal{L}(d\mid\theta)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Measurement process $\mathcal{L}(d\mid\theta)$
:::

A toy detector measures each of the four quantities with Gaussian noise: 10 per cent on $m_1$,
0.15 on $q$, 0.1 on $\chi$ and 0.3 on $\cos t$.

```{literalinclude} snippets/spin_population.py
:start-after: --- measurement
:end-before: --- model
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$d$
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Data $d$
:::

The four measured values of one binary.

```{literalinclude} snippets/spin_population.py
:start-after: --- data
:end-before: --- measurement
:language: python
```

::::

:::::

The mixture is a conditional distribution with a mapping of conditions, `masses` and `hyper`.
Its display shows the weights as a function of the conditions and the two components:

```{code-cell} python
spin_population
```

We draw 2000 binaries with $m_t = 35$. `.condition` binds the hyperparameters, which leaves a
distribution of the spins given the masses, and the masses are a batch that `sample` maps over,
so the spins inherit their `draw` axis:

```{code-cell} python
truth = Hyper(m_t=35.0)
masses = mass_prior.sample(key=0, N=2000)
spins_at_truth = spin_population.condition(hyper=truth)
spins = spins_at_truth.sample(key=1, masses=masses)
spins
```

Below the transition mass most spins are aligned, with $\cos t$ near 1; above it they are
spread over $[-1, 1]$. The mean of $\cos t$ is 0.87 for binaries below 20 solar masses
and 0.00 above 60:

```{code-cell} python
ai.corner_plot(Binary(masses=masses, spins=spins), fields=["masses.m1", "spins.cos_tilt", "spins.chi"])
```

The fraction of binaries in the isotropic subpopulation rises through $m_t$:

```{code-cell} python
m_grid = jnp.linspace(5, 80, 200)
fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
ax.plot(m_grid, dynamical_fraction(m_grid, truth.m_t), color="#E0A348", lw=2)
ax.set(xlabel="primary mass $m_1$", ylabel=r"$\eta(m_1)$",
       title="Fraction of isotropic spins");
```

The detector observes the first 300. `Binary(masses=..., spins=...)` assembles the nested
objects from the two batches:

```{code-cell} python
detector = Detector()
binaries = Binary(masses=masses[:300], spins=spins[:300])
data = detector.sample(binaries, key=2)
data
```

The model draws $m_t$, then, for every event, the masses and the spins given the masses and
$m_t$, and adds the likelihood of the data. The mixture is one sample site whose density sums
over the two components, so the component of each binary is never a sampled variable:

:::{div}
:class: landing-code

```{literalinclude} snippets/spin_population.py
:start-after: --- model
:end-before: --- end
:language: python
```
:::

```{code-cell} python
posterior = ai.infer(spin_model, data, detector, seed=0, num_warmup=500,
                     num_samples=1000, summary=False,
                     mcmc_kwargs={"progress_bar": False})
posterior
```

The posterior gives $m_t = 33.1 \pm 1.6$, against the true 35:

```{code-cell} python
ai.corner_plot([posterior.theta.Lambda, truth], labels=["posterior", "true value"])
```

Each line is $\eta(m_1)$ for one of 50 posterior samples:

```{code-cell} python
m_t = posterior.stack_samples().theta.Lambda.m_t
fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
ax.plot(m_grid, dynamical_fraction(m_grid[:, None], m_t[:50]), color="#418FC5",
        alpha=0.15)
ax.plot(m_grid, dynamical_fraction(m_grid, truth.m_t), color="#E0A348", lw=2,
        ls="--", label="true fraction")
ax.set(xlabel="primary mass $m_1$", ylabel=r"$\eta(m_1)$",
       title="Inferred fraction of isotropic spins")
ax.legend(fontsize=8);
```

[Distributions over parameter types](user-guide/distributions.md) covers mixtures and
conditional fields, and [NumPyro models](user-guide/numpyro-models.md) covers `ai.sample` and
`ai.infer`.

:::{dropdown} Imports for this example
```{literalinclude} snippets/spin_population.py
:start-after: --- imports
:end-before: --- theta
:language: python
```
:::

::::::

::::::{tab-item} Template

```{code-cell} python
:tags: [remove-cell]

run_snippet("template")
```

A template to copy for your own problem. Every field takes a `name` and a LaTeX symbol for the
displays, an `index` if it is an array, and a `support` if its values are restricted. The two
methods of the measurement process work on one $\theta$ and one $d$, with no batch axes, and the
type hints say what goes in and out.

:::::{div}
:class: rail

::::{div}
:class: rail-gut

:::{div}
:class: dag-node dag-theta

$\theta$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Parameters $\theta$
:::

The parameters of one object. `x` is a positive scalar, and `ys` is a vector along an axis
named `component` with values between 0 and 1.

```{literalinclude} snippets/template.py
:start-after: --- theta
:end-before: --- data
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-process

$\mathcal{L}(d\mid\theta)$
:::

:::{div}
:class: rail-stem rail-arrow
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Measurement process $\mathcal{L}(d\mid\theta)$
:::

Settings of the instrument are dataclass fields. `sample_single` simulates one data set, and
`logpdf_single` returns $\log\mathcal{L}(d\mid\theta)$ for one data set. Fill in the two bodies.

```{literalinclude} snippets/template.py
:start-after: --- measurement
:end-before: --- end
:language: python
```

::::

::::{div}
:class: rail-gut

:::{div}
:class: rail-stem
:::

:::{div}
:class: dag-node

$d$
:::

::::

::::{div}
:class: rail-body

:::{div}
:class: rail-label

Data $d$
:::

The data of one object, one value per reading.

```{literalinclude} snippets/template.py
:start-after: --- data
:end-before: --- measurement
:language: python
```

::::

:::::

The names and symbols appear in the displays:

```{code-cell} python
MyParameters(x=1.0, ys=jnp.array([0.2, 0.5, 0.9]))
```

```{code-cell} python
MyMeasurement()
```

Once the two methods are filled in, the rest works as in the other examples:

```python
measurement = MyMeasurement(n_readings=100, noise=0.1)
theta = MyParameters(x=1.0, ys=jnp.array([0.2, 0.5, 0.9]))

d = measurement.sample(theta, N=1000, axis="dataset", key=0)  # 1000 data sets along "dataset"
measurement.logpdf(d, theta)          # log L(d | theta), one value per data set
ai.corner_plot(theta)                 # theta as one point; pass posteriors to compare
```

:::{dropdown} Imports for this example
```{literalinclude} snippets/template.py
:start-after: --- imports
:end-before: --- theta
:language: python
```
:::

::::::

:::::::

## Beyond one object

The same measurement process is the starting point for population inference. A population
model $\pi(\theta\mid\Lambda)$ describes how $\theta$ is spread over many objects. Each object's
likelihood of $\Lambda$ is an integral over the population, which `ai.discretize`,
`ai.log_integrate` and `ai.marginalize` compute, and a selection term is another integral when
only some objects are detected. The posteriors of single objects can be kept in a `Catalog`,
which saves them to disk and exports them as measures along an `event` axis for a population
analysis.

## Where to go next

::::{grid} 1 1 2 2

:::{card} Getting started
:link: getting-started.md
The coin flip example step by step, with outputs.
:::

:::{card} Examples
:link: examples.md
Ten worked problems, from a coin flip to selection effects and custom catalog
representations.
:::

:::{card} User guide
:link: user-guide/terminology.md
Parameter types, measurement processes, population models, population inference and
catalogs, one page each.
:::

:::{card} API reference
:link: api.md
Every public class and function.
:::

::::
