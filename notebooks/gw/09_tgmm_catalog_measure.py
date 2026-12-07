import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import jax

    jax.config.update("jax_enable_x64", True)

    import time

    import astroinfer as ai
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import numpyro.distributions as dist
    from astroinfer import Catalog, PosteriorData, RawSamples, parameter_dataclass
    from scipy.stats import truncnorm

    from astroinfer_tgmm import TGMMConfig, TGMMFitter, TruncatedGaussian, TruncatedGaussianOverlap

    # The colors of tutorials/_style.py: TGMM in the posterior blue, raw
    # samples in the prior orange, and the truth.
    TGMM_COLOR, RAW_COLOR, TRUTH = "#418FC5", "#eb6834", "#17243D"

    FIT_KWARGS = dict(method="hybrid", backend="jax", progress=False)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 9. TGMM fits as catalog measures

    Notebook 2 compressed each event's posterior into a truncated Gaussian mixture (TGMM) and
    exported the fits as arrays with `catalog.dataproduct`. This notebook uses the fits as
    measures instead. `catalog.measure(representation="tgmm", target="likelihood")` returns one
    measure per event, and a population likelihood is an integral over them with
    `log_integrate`. The spin integral inside each event is done in closed form by
    `log_overlap`, so only the mass is integrated over draws.

    The catalog is simulated here, with a known population, so that we can check the result.
    It has two parameters per event, a mass $m$ and a spin magnitude $\chi$, and there are no
    selection effects.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A mock catalog

    The population draws the mass from a normal distribution truncated to $[5, 60]$, and the
    spin from a normal distribution truncated to $[0, 1]$ whose mean depends on the mass:

    $$m \sim \mathcal{N}_{[5,60]}(30, 10^2), \qquad
      \chi \mid m \sim \mathcal{N}_{[0,1]}\!\left(a + b\,\frac{m - 30}{30},\ 0.08^2\right).$$

    The hyperparameters are $a$, the mean spin at $m = 30$, and $b$, the change in the mean
    spin from $m = 30$ to $m = 60$. We infer them; the mass distribution is held fixed.

    Each event is measured with Gaussian errors of 3 in mass and 0.1 in spin, and parameter
    estimation (PE) uses uniform priors on $[5, 60]$ and $[0, 1]$. The PE posterior is then a
    pair of truncated normals centred on the observed values, which we sample directly. The
    `log_prior[...]` entries record the PE prior of each parameter, which the likelihood
    divides out.
    """)
    return


@app.cell
def _():
    @parameter_dataclass
    class Binary:
        m: float
        chi: float

    @parameter_dataclass
    class Mass:
        m: float

    M_LO, M_HI, SPIN_WIDTH = 5.0, 60.0, 0.08
    TRUE_A, TRUE_B = 0.3, 0.25
    mass_law = dist.TruncatedNormal(30.0, 10.0, low=M_LO, high=M_HI)

    def spin_law(m, a, b):
        """The population's spin law at mass m: one coordinate, truncated to [0, 1]."""
        return TruncatedGaussian(jnp.atleast_1d(a + b * (m - 30.0) / 30.0), jnp.array([SPIN_WIDTH]),
                                 jnp.zeros(1), jnp.ones(1))

    return Binary, M_HI, M_LO, Mass, SPIN_WIDTH, TRUE_A, TRUE_B, mass_law, spin_law


@app.cell
def _(Binary, M_HI, M_LO, SPIN_WIDTH, TRUE_A, TRUE_B, mass_law):
    n_events, n_draws = 60, 3000
    sigma_m, sigma_chi = 3.0, 0.1
    _rng = np.random.default_rng(0)

    def _truncated_normal(loc, scale, lo, hi, size=None):
        return truncnorm.rvs((lo - loc) / scale, (hi - loc) / scale, loc=loc, scale=scale, size=size,
                             random_state=_rng)

    true_m = np.asarray(mass_law.sample(jax.random.key(0), (n_events,)))
    true_chi = _truncated_normal(TRUE_A + TRUE_B * (true_m - 30) / 30, SPIN_WIDTH, 0.0, 1.0)

    _posteriors = {}
    for _i in range(n_events):
        _m_obs = _rng.normal(true_m[_i], sigma_m)
        _chi_obs = _rng.normal(true_chi[_i], sigma_chi)
        _posteriors[f"ev{_i:02d}"] = PosteriorData(
            theta=Binary(m=_truncated_normal(_m_obs, sigma_m, M_LO, M_HI, n_draws),
                         chi=_truncated_normal(_chi_obs, sigma_chi, 0.0, 1.0, n_draws)),
            sample_stats={"log_prior[m]": np.full(n_draws, -np.log(M_HI - M_LO)),
                          "log_prior[chi]": np.zeros(n_draws),
                          "prior": np.full(n_draws, 1 / (M_HI - M_LO))},
        )
    catalog = Catalog(_posteriors, raw=RawSamples(["m", "chi"], N=n_draws))
    catalog
    return catalog, n_draws, n_events


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Fitting the TGMMs

    The configuration fits $m$ and $\chi$ with $K = 3$ components. Two settings decide what the
    measure can do with the spin:

    - `block_structure=[0, 1]` puts $\chi$ in its own covariance block, so within each component
      $\chi$ is independent of $m$. Each component's spin factor is then a one-dimensional
      truncated Gaussian, which `TruncatedGaussianOverlap` integrates in closed form.
    - `analytic_columns=["chi"]` and `sampled_columns=["m"]` say how each component is exported:
      the spin as its Gaussian kernel, and the mass as `N = 500` posterior draws assigned to the
      component.

    The fits start Julia the first time they run.
    """)
    return


@app.cell
def _(M_HI, M_LO, catalog):
    config = TGMMConfig(
        columns=["m", "chi"], K=3, cov="full", block_structure=[0, 1],
        limits={"m": (M_LO, M_HI), "chi": (0.0, 1.0)},
        analytic_columns=["chi"], sampled_columns=["m"], N=500,
        fit_kwargs=FIT_KWARGS,
    )
    catalog.register_representation("tgmm", TGMMFitter(config), overwrite=True)
    _t0 = time.perf_counter()
    catalog.fit("tgmm")
    fit_seconds = time.perf_counter() - _t0
    config
    return (fit_seconds,)


@app.cell
def _(catalog, fit_seconds, n_events):
    mo.md(f"The {n_events} fits took {fit_seconds:.0f} s. The fit of the first event:")
    return


@app.cell
def _(catalog, fit_seconds):
    fit_seconds
    catalog.get_fit("ev00", "tgmm")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The event measures

    `catalog.measure` builds one measure per event and stacks them along the `event` axis.
    `sampled_type=Mass` is the parameter type of the sampled columns; the posterior's own type,
    `Binary`, also has the spin, which is not sampled.
    """)
    return


@app.cell
def _(Mass, catalog, fit_seconds):
    fit_seconds
    events = catalog.measure(representation="tgmm", target="likelihood", sampled_type=Mass)
    events
    return (events,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each event's measure is a sum over components $k$ and draws $i$. A point of the measure is a
    `TGMMNode` with two fields: `node.sampled`, the mass draw $m_{ki}$, and `node.analytic`, the
    spin kernel $\mathcal{N}_{[0,1]}(\chi \mid \mu_k, \sigma_k^2)$ of component $k$. For the
    likelihood target the weights divide the PE prior out once:

    $$\int f(m, \chi)\, \mathcal{L}(m, \chi)\, dm\, d\chi \;\approx\;
      \sum_{k,i} \frac{w_k}{N\, \pi(m_{ki})}
      \int f(m_{ki}, \chi)\, \mathcal{N}_{[0,1]}(\chi \mid \mu_k, \sigma_k^2)\, d\chi .$$

    This needs a PE prior that is constant in $\chi$, which the export checks on the posterior
    draws. The likelihood is relative: it is known up to each event's evidence, which does not
    depend on the hyperparameters.

    The spin kernels of all events form one `TruncatedGaussian` with batch axes `event` and
    `component`:
    """)
    return


@app.cell
def _(events):
    events.points.analytic
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    As a check on one fit, the posterior target of the same export integrates the kernel
    densities against the weights $w_k / N$, which gives the TGMM's spin density
    $\sum_k w_k\, \mathcal{N}_{[0,1]}(\chi \mid \mu_k, \sigma_k^2)$. It should follow the
    histogram of the PE draws.
    """)
    return


@app.cell
def _(Mass, catalog):
    _fit = catalog.get_fit("ev00", "tgmm")
    _posterior = _fit.measure_single(catalog["ev00"], target="posterior", sampled_type=Mass)
    _grid = jnp.linspace(0.0, 1.0, 201)
    _chi = ai.with_axes(_grid[:, None], ("chi_grid",))
    _density = _posterior.integrate(lambda node: jnp.exp(node.analytic.logpdf(_chi)))

    _fig, _ax = plt.subplots(figsize=(6.5, 3.2))
    _ax.hist(np.asarray(catalog["ev00"].theta.chi), bins=60, range=(0, 1), density=True,
             color=RAW_COLOR, alpha=0.45, label="PE draws")
    _ax.plot(_grid, np.asarray(_density), color=TGMM_COLOR, lw=2, label="TGMM")
    _ax.set_xlabel(r"$\chi$")
    _ax.set_ylabel("density")
    _ax.set_title(r"Spin posterior of ev00: PE draws and the TGMM fit")
    _ax.legend(frameon=False)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The population likelihood

    For one event the likelihood of the hyperparameters is the integral of the population
    density against the event's measure. The integrand gets one node: it evaluates the mass
    density at the node's draw, and adds the closed-form overlap of the node's spin kernel with
    the population's spin law at that mass,

    $$\log \int \mathcal{N}_{[0,1]}(\chi \mid \mu_k, \sigma_k^2)\,
      p(\chi \mid m_{ki}, a, b)\, d\chi .$$

    `log_integrate` maps the integrand over the `event`, `component` and `pe_node` axes and
    sums in the log domain, so the result has one value per event.
    """)
    return


@app.cell
def _(events, mass_law, spin_law):
    _rule = TruncatedGaussianOverlap()

    @jax.jit
    def log_like_tgmm(a, b):
        def log_inner(node):
            m = node.sampled.m
            return mass_law.log_prob(m) + ai.log_overlap(node.analytic, spin_law(m, a, b), rule=_rule)

        return events.log_integrate(log_inner)

    return (log_like_tgmm,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For comparison, the raw representation gives the usual Monte Carlo estimate over all 3000
    PE draws of each event, with the population density evaluated at each draw:
    """)
    return


@app.cell
def _(catalog, mass_law, n_draws, spin_law):
    raw_events = catalog.measure(target="likelihood", N=n_draws)

    @jax.jit
    def log_like_raw(a, b):
        return raw_events.log_integrate(
            lambda p: mass_law.log_prob(p.m) + spin_law(p.m, a, b).logpdf(jnp.atleast_1d(p.chi)))

    return (log_like_raw,)


@app.cell
def _(TRUE_A, TRUE_B, log_like_raw, log_like_tgmm):
    tgmm_at_truth = log_like_tgmm(TRUE_A, TRUE_B)
    raw_at_truth = log_like_raw(TRUE_A, TRUE_B)
    tgmm_at_truth
    return raw_at_truth, tgmm_at_truth


@app.cell
def _(raw_at_truth, tgmm_at_truth):
    _diff = np.abs(np.asarray(tgmm_at_truth.values - raw_at_truth.values))
    mo.md(f"""
    At the true hyperparameters the two estimates of the per-event log likelihood differ by
    {np.median(_diff):.3f} in the median and {_diff.max():.3f} at most. Summed over the
    catalog they are {float(tgmm_at_truth.sum()):.2f} (TGMM) and
    {float(raw_at_truth.sum()):.2f} (raw).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The curves below vary one hyperparameter at a time, with the other at its true value. Each
    curve is the catalog's log likelihood relative to its maximum.
    """)
    return


@app.cell
def _(TRUE_A, TRUE_B, log_like_raw, log_like_tgmm):
    _a_grid = jnp.linspace(0.2, 0.4, 81)
    _b_grid = jnp.linspace(-0.1, 0.6, 81)

    def _profile(fn, grid, which):
        if which == "a":
            values = jax.vmap(lambda a: fn(a, TRUE_B).values.sum())(grid)
        else:
            values = jax.vmap(lambda b: fn(TRUE_A, b).values.sum())(grid)
        return np.asarray(values - values.max())

    _fig, _axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for _ax, _grid, _which, _truth, _label in ((_axes[0], _a_grid, "a", TRUE_A, "$a$"),
                                               (_axes[1], _b_grid, "b", TRUE_B, "$b$")):
        _ax.plot(_grid, _profile(log_like_tgmm, _grid, _which), color=TGMM_COLOR, lw=2, label="TGMM")
        _ax.plot(_grid, _profile(log_like_raw, _grid, _which), color=RAW_COLOR, lw=2, ls="--",
                 label="raw samples")
        _ax.axvline(_truth, color=TRUTH, lw=1, ls=":")
        _ax.set_xlabel(_label)
        _ax.set_ylim(-12, 0.5)
    _axes[0].set_ylabel(r"$\Delta \log \mathcal{L}$")
    _axes[0].legend(frameon=False)
    _fig.suptitle("Catalog log likelihood along each hyperparameter, the other at its true value")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sampling the hyperparameters

    The likelihood is a JAX function of $a$ and $b$, so it goes into a NumPyro model as a
    factor and `ai.infer` samples it with NUTS. The priors are uniform.
    """)
    return


@app.cell
def _(log_like_tgmm):
    def model():
        a = ai.sample("a", dist.Uniform(0.0, 1.0))
        b = ai.sample("b", dist.Uniform(-1.0, 1.0))
        ai.factor("events", log_like_tgmm(a, b).sum())

    _t0 = time.perf_counter()
    hyper = ai.infer(model, seed=0, num_warmup=500, num_samples=2000, summary=False)
    nuts_seconds = time.perf_counter() - _t0
    return hyper, nuts_seconds


@app.cell
def _(TRUE_A, TRUE_B, hyper, nuts_seconds):
    _a, _b = np.asarray(hyper.theta.a), np.asarray(hyper.theta.b)
    mo.md(f"""
    NUTS took {nuts_seconds:.0f} s for 2500 iterations. The posterior is
    $a = {_a.mean():.3f} \\pm {_a.std():.3f}$ (true value {TRUE_A}) and
    $b = {_b.mean():.2f} \\pm {_b.std():.2f}$ (true value {TRUE_B}).
    """)
    return


@app.cell
def _(TRUE_A, TRUE_B, hyper):
    _fig, _ax = plt.subplots(figsize=(5.0, 4.0))
    _ax.scatter(np.asarray(hyper.theta.a), np.asarray(hyper.theta.b), s=4, alpha=0.3,
                color=TGMM_COLOR, edgecolors="none")
    _ax.plot([TRUE_A], [TRUE_B], marker="+", ms=14, mew=2, color=TRUTH)
    _ax.annotate("truth", (TRUE_A, TRUE_B), xytext=(8, 8), textcoords="offset points", color=TRUTH)
    _ax.set_xlabel("$a$")
    _ax.set_ylabel("$b$")
    _ax.set_title("Posterior draws of the hyperparameters")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Limits of the analytic export

    The export refuses a configuration where the closed-form spin integral would be wrong, and
    the error says what to change:

    - An analytic column must be alone in its covariance block (`cov="diag"`, or its own label
      in `block_structure`), because `TruncatedGaussian` has independent coordinates.
    - Analytic columns cannot be transformed or quantile-mapped before fitting; the kernels would
      then be in the transformed coordinates, not the population's.
    - Every fitted column must be either analytic or sampled.
    - For the likelihood target, the PE prior must be constant in the analytic columns.

    A column that fails one of these can be exported as sampled instead.
    """)
    return


if __name__ == "__main__":
    app.run()
