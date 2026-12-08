import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import jax

    jax.config.update("jax_enable_x64", True)

    from dataclasses import dataclass

    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import numpyro
    import numpyro.distributions as dist
    from jax.scipy.stats import truncnorm

    import astroinfer as ai
    from astroinfer import MeasurementProcess, parameter, parameter_dataclass
    from astroinfer.generative import GenerativeModel, TruncatedNormal

    import _style as style

    style.apply()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 6. Auditing the mint

    A regulator buys $E = 40$ coins from the mint of notebook 5 and flips each one 30 times. What
    can the regulator learn from those flips about the mint itself, that is, about its
    hyperparameters $\Lambda$?

    This is *hierarchical inference*. Every coin has its own unknown $p_i$, drawn from
    $\pi(p\mid\Lambda)$, and we want to infer $\Lambda$ without pinning down any single $p_i$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.image(src=mo.notebook_dir() / "images" / "06_auditing_the_mint.svg",
             alt="A regulator flipping coins bought from the mint",
             width=640)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The classes below are copied from notebooks 1 and 5. Each coin is a `Coin`, each experiment is
    a `Flips` vector, and `FlipMany` is the measurement process. The mint stamps coins with
    $p\sim\mathcal{TN}(\mu,\sigma)_{[0,1]}$.
    """)
    return


@app.class_definition
@parameter_dataclass(name="Coin", latex=r"\mathrm{coin}")
class Coin:
    p: float = parameter(name="Probability of heads", latex="p")


@app.class_definition
@parameter_dataclass(name="Flips", latex=r"\hat{h}")
class Flips:
    heads: bool = parameter(name="Landed heads", latex=r"\hat{h}",
                            index=("flip",), index_latex=("k",))


@app.class_definition
@dataclass
class FlipMany(MeasurementProcess):
    n_flips: int = 20

    display_name = "Flip a coin n times"
    parameter_type = Coin
    data_type = Flips

    def sample_single(self, theta, key):
        return Flips(heads=jax.random.bernoulli(key, theta.p, shape=(self.n_flips,)))

    def logpdf_single(self, d, theta):
        per_flip = jnp.where(d.heads, jnp.log(theta.p), jnp.log1p(-theta.p))
        return jnp.sum(per_flip, axis=-1)


@app.cell
def _():
    mint = GenerativeModel(TruncatedNormal("p", mu="mu", sigma="sigma", a=0.0, b=1.0), order=["p"])
    Lambda_true = dict(mu=0.6, sigma=0.12)
    E, N_FLIPS = 40, 30
    return E, Lambda_true, N_FLIPS, mint


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Simulating the audit

    The simulation takes two lines, both from earlier notebooks. We stamp $E$ coins from the mint
    and then flip each one. The data are a single `Flips` object with one entry per coin, each a
    sequence of 30 flips:
    """)
    return


@app.cell
def _(E, Lambda_true, N_FLIPS, mint):
    true_coins = Coin.from_dict(mint.sample(Lambda_true, key=jax.random.key(0), shape=(E,)))
    flipper = FlipMany(n_flips=N_FLIPS)
    data = flipper.sample(true_coins, key=1)
    data
    return data, flipper, true_coins


@app.cell
def _(N_FLIPS, data, true_coins):
    _frac = np.asarray(data.heads.mean(axis=-1))
    _order = np.argsort(np.asarray(true_coins.p))
    _fig, _ax = plt.subplots(figsize=(6.4, 3.0))
    _ax.scatter(np.arange(len(_order)), _frac[_order], s=30, color=style.DATA,
                label=f"observed fraction of heads ({N_FLIPS} flips)", zorder=3)
    _ax.scatter(np.arange(len(_order)), np.asarray(true_coins.p)[_order], s=30, marker="_",
                color=style.TRUTH, linewidths=2, label="true $p_i$", zorder=4)
    _ax.set(xlabel="coin (sorted by true $p$)", ylabel="$p$", ylim=(0, 1),
            title="Observed fraction of heads and true $p$ for each coin")
    _ax.legend(loc="upper left")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The population likelihood

    The coins are independent, so the likelihood of $\Lambda$ is a product over coins. Each factor
    is that coin's *evidence* under the population, with its own $p_i$ integrated out:

    $$
    \mathcal{L}(\Lambda) = \prod_{i=1}^{E} Z_i(\Lambda),\qquad
    Z_i(\Lambda) = \int \mathcal{L}(d_i\mid\theta)\,\pi(\theta\mid\Lambda)\,d\theta .
    $$

    astroinfer estimates each integral by Monte Carlo, drawing $N$ coins from the population:

    $$
    \hat Z_i(\Lambda) = \frac{1}{N}\sum_{j=1}^{N} \mathcal{L}(d_i\mid\theta_{ij}),\qquad
    \theta_{ij} = F^{-1}(u_{ij};\Lambda).
    $$

    The uniforms $u_{ij}$ are drawn once and then kept fixed (the common random numbers of
    notebook 5), which makes $\hat Z_i(\Lambda)$ a smooth function of $\Lambda$ that NUTS can
    differentiate.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **What you implement**

    Nothing new. `ai.PopulationLikelihood` is built from pieces you have already written:

    | argument | description |
    |---|---|
    | `measurement` | your `MeasurementProcess`; its `logpdf` gives $\mathcal{L}(d_i\mid\theta_{ij})$ |
    | `data` | all observations, one `data_type` object with one batch axis of length $E$ |
    | `pop_model` | a `GenerativeModel` that draws every field of `parameter_type` |
    | `N`, `seed` | Monte Carlo draws per event, and the seed of the fixed uniforms |

    The variable names in the population model must match the field names of your parameters.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    At given hyperparameters, `log_likelihood_draws` returns the array of
    $\log\mathcal{L}(d_i\mid\theta_{ij})$, one row per coin and one column per draw, here
    $40\times 1000$. `event_logpdf_and_neff` gives $\log\hat Z_i$ and an effective sample size
    for every coin:
    """)
    return


@app.cell
def _(Lambda_true, data, flipper, mint):
    likelihood = ai.PopulationLikelihood(flipper, data, mint, N=1000, seed=0)
    L_true = {k: jnp.asarray(v) for k, v in Lambda_true.items()}
    log_Z, n_eff = likelihood.event_logpdf_and_neff(L_true)
    return L_true, likelihood, n_eff


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Effective sample size

    Each draw is weighted by $w_{ij} = \mathcal{L}(d_i\mid\theta_{ij})$. If a few draws carry all the weight,
    the estimate is noisy. The effective sample size
    $N_\mathrm{eff} = (\sum_j w_{ij})^2 / \sum_j w_{ij}^2$ counts how many draws contribute. Coins
    whose data sit far from the bulk of the population get the fewest useful draws:
    """)
    return


@app.cell
def _(Lambda_true, data, likelihood, n_eff):
    _frac = np.asarray(data.heads.mean(axis=-1))
    _fig, _ax = plt.subplots(figsize=(6.4, 3.0))
    _ax.scatter(_frac, np.asarray(n_eff), s=30, color=style.POSTERIOR, zorder=3)
    _ax.axvline(Lambda_true["mu"], color=style.MUTED, linewidth=1, label=r"population mean $\mu$")
    _ax.axhline(likelihood.N, color=style.INK_2, linestyle=":", linewidth=1, label=f"N = {likelihood.N}")
    _ax.set(xlabel="observed fraction of heads", ylabel=r"$N_\mathrm{eff}$", yscale="log",
            title=r"$N_\mathrm{eff}$ per coin at the true $\Lambda$")
    _ax.legend(loc="lower center")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Gradients and diagnostics

    `likelihood.logpdf(Lambda)` returns the scalar $\log\hat{\mathcal L}$. It is differentiable, so
    `jax.value_and_grad` works on it, and it is worth comparing the gradient with finite
    differences before sampling. Each call also stores a `diagnostics` dict, which the sampler
    records for every draw:
    """)
    return


@app.cell
def _(L_true, likelihood):
    _value, _grad = jax.value_and_grad(likelihood.logpdf)(L_true)
    _eps = 1e-6
    _fd = {k: (likelihood.logpdf({**L_true, k: L_true[k] + _eps})
               - likelihood.logpdf({**L_true, k: L_true[k] - _eps})) / (2 * _eps) for k in L_true}
    likelihood.logpdf(L_true)                     # a plain call refreshes .diagnostics
    _diag = {k: float(v) for k, v in likelihood.diagnostics.items()}
    _symbol = {"mu": r"\mu", "sigma": r"\sigma"}
    mo.md(
        f"$\\log\\hat{{\\mathcal L}}(\\Lambda_\\mathrm{{true}})$ = {float(_value):.3f}\n\n"
        "| | `jax.grad` | finite difference |\n|---|---|---|\n"
        + "\n".join(f"| $\\partial/\\partial{_symbol[k]}$ | "
                    f"{float(_grad[k]):+.4f} | {float(_fd[k]):+.4f} |" for k in L_true)
        + "\n\n`likelihood.diagnostics` = `"
        + ", ".join(f"{k}: {v:.3g}" for k, v in _diag.items()) + "`"
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## An exact answer to check against

    This problem is small enough to solve exactly. Each $Z_i$ is a one-dimensional integral over
    $p$, so we can compute it by quadrature on a fine grid for every $(\mu,\sigma)$ on a second
    grid. With flat hyperpriors this gives the exact hyperposterior, which we use as the reference
    below.
    """)
    return


@app.cell
def _(N_FLIPS, data):
    def exact_log_likelihood(mus, sigmas, n_grid=2000):
        """log L(mu, sigma) on a grid by quadrature over p; shape (len(sigmas), len(mus))."""
        heads = data.heads.sum(axis=-1)[:, None]                          # (E, 1)
        p = jnp.linspace(1e-4, 1 - 1e-4, n_grid)
        log_like = heads * jnp.log(p) + (N_FLIPS - heads) * jnp.log1p(-p)   # (E, P)
        shift = log_like.max(axis=1, keepdims=True)
        MU, SG = jnp.meshgrid(mus, sigmas)
        a, b = (0.0 - MU.ravel()) / SG.ravel(), (1.0 - MU.ravel()) / SG.ravel()
        prior = truncnorm.pdf(p[:, None], a, b, loc=MU.ravel(), scale=SG.ravel())  # (P, G)
        Z = jnp.exp(log_like - shift) @ prior * (p[1] - p[0])                # (E, G)
        return (jnp.log(Z) + shift).sum(axis=0).reshape(MU.shape)

    mu_grid = jnp.linspace(0.4, 0.8, 160)
    sigma_grid = jnp.linspace(0.01, 0.35, 160)
    exact_grid = exact_log_likelihood(mu_grid, sigma_grid)
    return exact_grid, exact_log_likelihood, mu_grid, sigma_grid


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Choosing $N$

    The plots show slices of $\log\hat{\mathcal L}$ for three values of $N$, together with the
    exact curve. All of the estimates are smooth because the uniforms are fixed, but a smooth curve
    can still be wrong. With $N=10$ the curve is shifted down and also pulled sideways, because
    $\log\hat Z$ is biased low when $N_\mathrm{eff}$ is small and the size of the bias depends on
    $\Lambda$. A sampler run on this likelihood would converge to the wrong place.
    """)
    return


@app.cell
def _(Lambda_true, data, exact_log_likelihood, flipper, mint, mu_grid, sigma_grid):
    _sig0, _mu0 = jnp.asarray([Lambda_true["sigma"]]), jnp.asarray([Lambda_true["mu"]])
    _exact_mu = exact_log_likelihood(mu_grid, _sig0)[0]
    _exact_sig = exact_log_likelihood(_mu0, sigma_grid)[:, 0]

    _fig, _axes = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True, layout="constrained")
    for _N, _color in zip([10, 100, 1000], [style.EXTRA, style.PRIOR, style.POSTERIOR]):
        _lik = ai.PopulationLikelihood(flipper, data, mint, N=_N, seed=0)
        _f = jax.jit(jax.vmap(lambda m, s: _lik.logpdf(dict(mu=m, sigma=s))))
        _axes[0].plot(mu_grid, _f(mu_grid, jnp.full_like(mu_grid, Lambda_true["sigma"])),
                      color=_color, label=f"N = {_N}")
        _axes[1].plot(sigma_grid, _f(jnp.full_like(sigma_grid, Lambda_true["mu"]), sigma_grid),
                      color=_color)
    _axes[0].plot(mu_grid, _exact_mu, color=style.INK, linestyle="--", linewidth=1.4, label="exact")
    _axes[1].plot(sigma_grid, _exact_sig, color=style.INK, linestyle="--", linewidth=1.4)
    _top = float(_exact_mu.max())
    _axes[0].set(xlabel=r"$\mu$  (at true $\sigma$)", ylabel=r"$\log\hat{\mathcal{L}}$", ylim=(_top - 25, _top + 2))
    _axes[1].set(xlabel=r"$\sigma$  (at true $\mu$)")
    _axes[0].legend(loc="lower center")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sampling the hyperposterior

    To sample, give the hyperparameters priors (numpyro distributions again) and call
    `measurement.population_inference`, which builds the `PopulationLikelihood` and runs NUTS. It
    returns a `PosteriorData` whose `theta` holds the $\Lambda$ draws, with the diagnostics
    recorded at every draw among its sample statistics:
    """)
    return


@app.cell
def _(data, flipper, mint):
    hyper_priors = dict(mu=dist.Uniform(0.0, 1.0), sigma=dist.Uniform(0.01, 0.5))

    posterior = flipper.population_inference(data, mint, hyper_priors, N=1000, seed=0,
                                             num_warmup=300, num_samples=1500)
    hyperposterior = posterior.to_dataframe()
    posterior
    return hyper_priors, hyperposterior, posterior


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    `population_inference` is a convenience wrapper. The explicit version is
    `ai.run_sampler(ai.PopulationLikelihood(...), hyper_priors, ...)`, which you will need once you
    start subclassing the likelihood. We use it here to run the same analysis with $N=10$. The
    sampler returns its draws as a DataFrame, which a parameter type for the hyperparameters turns
    into parameter objects for plotting:
    """)
    return


@app.class_definition
@parameter_dataclass(name="Mint", latex=r"\Lambda")
class Mint:
    mu: float = parameter(name="Mean bias", latex=r"\mu")
    sigma: float = parameter(name="Spread of biases", latex=r"\sigma")


@app.cell
def _(data, flipper, hyper_priors, mint):
    _too_few = ai.PopulationLikelihood(flipper, data, mint, N=10, seed=0)
    hyperposterior_n10 = ai.run_sampler(_too_few, hyper_priors, seed=0, num_warmup=300,
                                        num_samples=1500, summary=False).samples
    return (hyperposterior_n10,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The corner plot compares the two hyperposteriors with the true $\Lambda$, and adds the exact
    50% and 90% regions from the grid to the $(\mu, \sigma)$ panel:
    """)
    return


@app.cell
def _(Lambda_true, exact_grid, hyperposterior_n10, mu_grid, posterior, sigma_grid):
    def _hpd_levels(log_l, fractions=(0.9, 0.5)):
        w = np.exp(np.asarray(log_l) - np.max(log_l)).ravel()
        s = np.sort(w)[::-1]
        c = np.cumsum(s) / s.sum()
        return [s[np.searchsorted(c, f)] for f in fractions], w.reshape(np.shape(log_l))

    _n10 = Mint.from_dict(hyperposterior_n10[["mu", "sigma"]])
    _fig = ai.corner_plot([Mint(**Lambda_true), posterior.theta, _n10],
                          labels=["truth", "N = 1000", "N = 10"], fields=["mu", "sigma"],
                          colors=[style.TRUTH, style.POSTERIOR, style.EXTRA], size=2.8)
    _levels, _w = _hpd_levels(exact_grid)
    _fig.axes[2].contour(np.asarray(mu_grid), np.asarray(sigma_grid), _w, levels=_levels,
                         colors=[style.INK_2], linewidths=[1.0, 1.6])
    _legend = _fig.legends[0]
    _labels = [t.get_text() for t in _legend.get_texts()] + ["exact (50%, 90%)"]
    _handles = list(_legend.legend_handles) + [plt.Line2D([], [], color=style.INK_2)]
    _legend.remove()
    _fig.legend(_handles, _labels, loc="upper right", frameon=False, bbox_to_anchor=(0.98, 0.98))
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The $N=1000$ hyperposterior (blue) agrees with the exact contours. The $N=10$ hyperposterior is
    in the wrong place, with a mean $\sigma$ of 0.086 against 0.108 for $N=1000$. It prefers too
    narrow a population, because too few draws land near the outlying coins.

    Always look at the recorded diagnostics. If the smallest per-coin $N_\mathrm{eff}$ along the
    chain gets close to 1, increase $N$, or better, draw from a distribution closer to each coin's
    likelihood (notebook 8):
    """)
    return


@app.cell
def _(hyperposterior, hyperposterior_n10):
    mo.md("| run | median `N_eff_min` | lowest `N_eff_min` |\n|---|---|---|\n"
          + "\n".join(f"| {name} | {h['N_eff_min'].median():.1f} | {h['N_eff_min'].min():.1f} |"
                      for name, h in [("N = 1000", hyperposterior), ("N = 10", hyperposterior_n10)]))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The population likelihood with integration rules

    Notebook 5 ended by writing the mint as a structured distribution and computing integrals over
    it with `ai.integrate`. The population likelihood is built from the same pieces. Here is the
    mint as a function that takes one value of the `Mint` hyperparameters and returns the
    distribution of `Coin`; the display is the population at the true $\Lambda$:
    """)
    return


@app.cell
def _(Lambda_true):
    def structured_mint(L):
        """The coins stamped at one value L of the hyperparameters."""
        return Coin.distribution(p=dist.TruncatedNormal(L.mu, L.sigma, low=0.0, high=1.0))

    structured_mint(Mint(**Lambda_true))
    return (structured_mint,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For one value of $\Lambda$, `ai.discretize` turns the population into weighted coins. With a
    Sobol rule and a fixed key these are the same 1024 points pushed through the inverse CDF at
    every $\Lambda$, the role the fixed uniforms played for `PopulationLikelihood`. The points
    come with a batch axis named `node`.

    Every coin's flips must be evaluated at every point, a $40\times 1024$ table. The data were
    built from plain arrays, so their batch axis has the positional name `__batch0` (shown as
    `#0`). That name differs from `node`, so `flipper.logpdf` would already cross the two axes, but
    a positional name says nothing about what the axis means and would pair with any other unnamed
    axis of length 40. Naming the data's axis `coin` with `ai.with_axes` records that it runs over
    coins, and lets us sum over it by name below. `log_integrate` sums over `node`, leaving one
    $\log\hat Z_i$ per coin:
    """)
    return


@app.cell
def _(Lambda_true, data, flipper, structured_mint):
    coin_data = ai.with_axes(data, ("coin",))

    def coin_log_evidence(L, data, rule=ai.Sobol(N=1024)):
        """log Z_i for every coin in data, at ONE value of the hyperparameters."""
        nodes = ai.discretize(structured_mint(L), rule=rule, key=0)
        return nodes.log_integrate(log_values=flipper.logpdf(data, nodes.points))

    log_Z_sobol = coin_log_evidence(Mint(**Lambda_true), coin_data)
    log_Z_sobol
    return coin_data, coin_log_evidence


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The result is a `NamedArray` with the `coin` axis. Summing it over `coin` gives
    $\log\hat{\mathcal L}(\Lambda_\mathrm{true})$. The rule is an argument, so the same function
    also runs with 256 Gauss-Legendre nodes, and the table compares both with the
    `PopulationLikelihood` estimate and the exact value from the grid:
    """)
    return


@app.cell
def _(L_true, Lambda_true, coin_data, coin_log_evidence, exact_log_likelihood, likelihood):
    _L = Mint(**Lambda_true)
    _rows = {
        "`PopulationLikelihood`, $N = 1000$": likelihood.logpdf(L_true),
        "`ai.Sobol(N=1024)`": coin_log_evidence(_L, coin_data).sum(),
        "`ai.Quadrature(nodes=256)`": coin_log_evidence(
            _L, coin_data, rule=ai.Quadrature(nodes=256)).sum(),
        "exact (grid)": exact_log_likelihood(jnp.asarray([Lambda_true["mu"]]),
                                             jnp.asarray([Lambda_true["sigma"]]))[0, 0],
    }
    mo.md("| estimate | $\\log\\hat{\\mathcal L}(\\Lambda_\\mathrm{true})$ |\n|---|---|\n"
          + "\n".join(f"| {k} | {float(v):.3f} |" for k, v in _rows.items()))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    All four agree to within 0.08. In a NumPyro model, `ai.factor` adds the summed log evidences
    to the log density, and `ai.infer` samples the hyperparameters with NUTS. The priors are the
    ones used above:
    """)
    return


@app.cell
def _(coin_data, coin_log_evidence):
    def audit_model(data):
        mu = numpyro.sample("mu", dist.Uniform(0.0, 1.0))
        sigma = numpyro.sample("sigma", dist.Uniform(0.01, 0.5))
        ai.factor("coins", coin_log_evidence(Mint(mu=mu, sigma=sigma), data).sum(axis="coin"))

    structured_posterior = ai.infer(audit_model, coin_data, seed=0, num_warmup=300, num_samples=1500,
                                    summary=False)
    structured_posterior
    return (structured_posterior,)


@app.cell
def _(Lambda_true, posterior, structured_posterior):
    ai.corner_plot([Mint(**Lambda_true), posterior.theta, structured_posterior.theta],
                   labels=["truth", "PopulationLikelihood", "ai.infer with Sobol"],
                   fields=["mu", "sigma"],
                   colors=[style.TRUTH, style.POSTERIOR, style.PRIOR], size=2.8)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The two hyperposteriors agree. The posterior mean of $\mu$ is 0.623 and that of $\sigma$ is
    0.108 from both `ai.infer` and `population_inference`, with standard deviations of about
    0.02. `PopulationLikelihood` and `population_inference` remain available; the version
    with `ai.infer` lets you change the rule, or add other terms to the model, without
    subclassing the likelihood.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Summary

    * The population likelihood is $\prod_i Z_i(\Lambda)$ with
      $Z_i=\int \mathcal{L}(d_i\mid\theta)\,\pi(\theta\mid\Lambda)\,d\theta$. Each $Z_i$ is estimated by
      Monte Carlo with fixed uniforms, so the estimate is differentiable in $\Lambda$.
    * `ai.PopulationLikelihood(measurement, data, pop_model, N=, seed=)` takes your measurement
      process, a batch of data with one entry per event, and a `GenerativeModel`.
    * Before sampling, check $N_\mathrm{eff}$ for every event with `event_logpdf_and_neff`, and
      check the gradient. Sample with `measurement.population_inference(...)` or
      `ai.run_sampler(likelihood, priors, ...)`.
    * The same likelihood can be written in an `ai.infer` model: `ai.discretize` the population
      with a rule and a fixed key, `log_integrate` each coin's likelihood over the points, and add
      `log_Z.sum(axis="coin")` with `ai.factor`.

    `population_inference` has two more options that come up later. `conditioned_on={...}` passes
    fixed values to a population with `external` variables, and `likelihood_cls=` replaces the
    likelihood with your own subclass of `PopulationLikelihood`. Notebook 7 needs a subclass for a
    survey that only detects bright stars.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercise: which press made these?

    Use the two-press mint from notebook 5. The fair press stamps $p\sim\mathcal{TN}(0.5, 0.02)$,
    the worn press stamps $p\sim\mathcal{TN}(\mu_\mathrm{worn}, 0.08)$ (this time
    $\sigma_\mathrm{worn}$ is held fixed), and a fraction $f_\mathrm{fair}$ of the coins come from
    the fair press.

    1. Simulate 60 coins at $f_\mathrm{fair}=0.5$, $\mu_\mathrm{worn}=0.75$, and flip each 50 times.
    2. Infer $(f_\mathrm{fair}, \mu_\mathrm{worn})$ and make a corner plot with the truth.
    3. Check `N_eff_min` along the chain. Is $N=500$ enough?
    """)
    return


@app.cell
def _():
    # your code here
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({"Show a solution": mo.md(r"""
    ```python
    from astroinfer.generative import mixture

    two_press = GenerativeModel(
        mixture([TruncatedNormal("p", 0.5, 0.02, 0.0, 1.0),
                 TruncatedNormal("p", "mu_worn", 0.08, 0.0, 1.0)], weights=["f_fair"]),
        order=["p"],
    )
    L_two = dict(f_fair=0.5, mu_worn=0.75)
    coins = Coin.from_dict(two_press.sample(L_two, key=jax.random.key(0), shape=(60,)))
    flipper50 = FlipMany(n_flips=50)
    d = flipper50.sample(coins, key=1)

    post = flipper50.population_inference(
        d, two_press,
        dict(f_fair=dist.Uniform(0, 1), mu_worn=dist.Uniform(0.5, 1.0)),
        N=500, seed=0, num_warmup=300, num_samples=1000,
    )

    @parameter_dataclass
    class TwoPress:
        f_fair: float
        mu_worn: float

    ai.corner_plot([post.theta, TwoPress(**L_two)], labels=["posterior", "truth"],
                   fields=["f_fair", "mu_worn"])
    post.to_dataframe()["N_eff_min"].describe()
    ```
    """)})
    return


if __name__ == "__main__":
    app.run()
