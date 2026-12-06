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
    import numpyro.distributions as dist
    import pandas as pd
    from jax.scipy.special import ndtr
    from numpyro.distributions import constraints
    from scipy.special import expit

    import astroinfer as ai
    from astroinfer import MeasurementProcess, parameter, parameter_dataclass
    from astroinfer.generative import (
        Distribution,
        GenerativeModel,
        TruncatedNormal,
        product,
        truncnorm_pdf,
    )

    import _style as style

    style.apply()

    R_MIN, R_MAX = 0.5, 2.0   # the survey volume: a shell from 0.5 to 2 kpc
    N_SIM = 5_000             # stars simulated in the volume
    N_EVENTS = 150            # detected stars used in the analysis
    N_DRAWS = 2_000           # Monte Carlo draws per star in the population likelihood
    N_INJ = 50_000


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 7. A flux-limited survey

    A telescope surveys a shell of stars between 0.5 and 2 kpc. For each star it measures a flux
    and a parallax, but it only catalogs stars whose measured flux is above a limit, so faint stars
    far away are never included.

    We want the population of stellar luminosities, $p(\log_{10}L\mid\Lambda)$. Since the catalog
    is biased towards bright stars, feeding it into the hierarchical analysis of notebook 6 as if it
    were a fair sample gives the wrong answer. This is *Malmquist bias*, and it is corrected with a
    *selection term*.

    This notebook adds the last piece of the forward model,

    $$
    \theta\;\xrightarrow{\;\mathcal{L}(d\mid\theta)\;}\;d\;\xrightarrow{\;P(\mathrm{det}\mid d)\;}\;\text{in the catalog or not},
    $$

    a *detection trigger*, and shows how to correct the population likelihood for it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.image(src=mo.notebook_dir() / "images" / "07_flux_limited_survey.svg",
             alt="A telescope that detects only the stars bright enough to pass a flux limit",
             width=640)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The model

    The model uses only pieces from earlier notebooks. The parameters $\theta$ are the log
    luminosity $\log_{10}L$ and the distance $r$ in kpc. The data $d$ are the measured log flux and
    the measured parallax in mas. The flux falls off as $1/r^2$, so
    $\log_{10}F = \log_{10}L - 2\log_{10}r$, and the parallax is $1/r$. The population is
    $\log_{10}L\sim\mathcal{TN}(\mu_L,\sigma_L)$, with stars uniform in volume,
    $p(r)\propto r^2$, using the `PowerLaw` leaf from notebook 5:
    """)
    return


@app.class_definition
class PowerLaw(Distribution):
    """p(x) ∝ x**index on [lo, hi]. index: a number or a hyperparameter name."""
    def __init__(self, var, index, lo, hi):
        self.var_names, self.var = [var], var
        self.index, self.lo, self.hi = index, lo, hi

    def _k(self, L):
        k = (L[self.index] if isinstance(self.index, str) else self.index) + 1.0
        return jnp.where(jnp.abs(k) < 1e-6, 1e-6, k)

    def cond_pdf(self, var, val, x, L):
        k = self._k(L)
        p = k * val ** (k - 1.0) / (self.hi ** k - self.lo ** k)
        return jnp.where((val >= self.lo) & (val <= self.hi), p, 0.0)

    def cond_cdf(self, var, val, x, L):
        k = self._k(L)
        v = jnp.clip(val, self.lo, self.hi)
        return (v ** k - self.lo ** k) / (self.hi ** k - self.lo ** k)

    def cond_ppf(self, var, u, x, L):
        k = self._k(L)
        return (self.lo ** k + u * (self.hi ** k - self.lo ** k)) ** (1.0 / k)

    def bounds(self, var):
        return self.lo, self.hi


@app.class_definition
@parameter_dataclass(name="Star", latex=r"\theta")
class Star:
    log_L: float = parameter(name="Log luminosity", latex=r"\log_{10}L")
    distance: float = parameter(name="Distance [kpc]", latex="r", support=constraints.positive)


@app.class_definition
@parameter_dataclass(name="Star observation", latex="d")
class StarObservation:
    log_flux: float = parameter(name="Measured log flux", latex=r"\log_{10}\hat F")
    parallax: float = parameter(name="Measured parallax [mas]", latex=r"\hat\varpi")


@app.class_definition
@parameter_dataclass(name="Hyperparameters", latex=r"\Lambda")
class Hyper:
    mu_L: float = parameter(name="Mean log luminosity", latex=r"\mu_L")
    sigma_L: float = parameter(name="Spread of log luminosity", latex=r"\sigma_L",
                               support=constraints.positive)


@app.class_definition
@dataclass
class Telescope(MeasurementProcess):
    sigma_log_flux: float = 0.2
    sigma_parallax: float = 0.3

    display_name = "Telescope"
    parameter_type = Star
    data_type = StarObservation

    def sample_single(self, theta, key):
        kf, kp = jax.random.split(key)
        return StarObservation(
            log_flux=theta.log_L - 2 * jnp.log10(theta.distance) + self.sigma_log_flux * jax.random.normal(kf),
            parallax=1.0 / theta.distance + self.sigma_parallax * jax.random.normal(kp))

    def logpdf_single(self, d, theta):
        return (dist.Normal(theta.log_L - 2 * jnp.log10(theta.distance), self.sigma_log_flux).log_prob(d.log_flux)
                + dist.Normal(1.0 / theta.distance, self.sigma_parallax).log_prob(d.parallax))

    def _display_equations(self):
        return [
            r"\log_{10}\hat F \sim \mathcal{N}\!\left(\log_{10}L - 2\log_{10}r,\ \sigma_F\right)",
            r"\hat\varpi \sim \mathcal{N}\!\left(1/r,\ \sigma_\varpi\right)",
        ]


@app.cell
def _():
    telescope = Telescope()
    pop_model = GenerativeModel(product([
        TruncatedNormal("log_L", "mu_L", "sigma_L", -3.0, 5.0),
        PowerLaw("distance", 2.0, R_MIN, R_MAX)]), order=["log_L", "distance"])
    Lambda_true = dict(mu_L=0.0, sigma_L=0.7)
    telescope
    return Lambda_true, pop_model, telescope


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Detection triggers

    A detection trigger gives the probability that a star ends up in the catalog, given its data
    $d$. It depends on the data rather than on $\theta$, because the telescope only knows what it
    measured. Noise can push a star over the limit or under it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **What you implement in a `DetectionTrigger`**

    | method | description |
    |---|---|
    | `detection_probability(self, d)` | $P(\mathrm{det}\mid d)\in[0,1]$, vectorised over a batch of data |
    | `selection_statistic(self, d)` *(optional)* | the number detection is based on (an SNR, a flux), recorded with injections |
    | `_display_rule()`, `_display_config()` *(optional)* | LaTeX lines and settings for the rich display |

    Unlike a measurement process, a trigger works on a whole batch at once. Plain NumPy is fine
    here, since detection is never differentiated. `d` can arrive as your data class, a dict or a
    DataFrame, and `d["log_flux"]` works for all three. The base class provides `.detect(d, rng)`
    and `.injections(measurement, draws, rng)`.

    The built-in `ai.detection.ThresholdTrigger(threshold, statistic=...)` is a hard cut on one
    field of the data.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Our survey uses a hard cut, `ThresholdTrigger(-0.3, statistic="log_flux")`. Real surveys are
    rarely that sharp, so we also write a trigger of our own, a soft flux limit, where the detection
    probability rises smoothly over a width $w$ around the limit:
    """)
    return


@app.class_definition
class SoftFluxLimit(ai.detection.DetectionTrigger):
    """P(det | d) = sigmoid((log_flux - threshold) / width)."""

    display_name = "Soft flux limit"

    def __init__(self, threshold=-0.3, width=0.1):
        self.threshold, self.width = threshold, width

    def selection_statistic(self, d):
        return np.asarray(d["log_flux"], dtype=np.float64)

    def detection_probability(self, d):
        return expit((self.selection_statistic(d) - self.threshold) / self.width)

    def _display_rule(self):
        return [r"P(\mathrm{det}\mid d) = \mathrm{sigmoid}\!\left("
                r"\frac{\log_{10}\hat F - F_\mathrm{lim}}{w}\right)"]

    def _display_config(self):
        return {"threshold F_lim": self.threshold, "width w": self.width}


@app.cell
def _():
    trigger = ai.detection.ThresholdTrigger(threshold=-0.3, statistic="log_flux")
    soft = SoftFluxLimit(threshold=-0.3, width=0.1)

    _grid = jnp.linspace(-1.0, 0.5, 400)
    _d = StarObservation(log_flux=_grid, parallax=jnp.ones_like(_grid))

    _fig, _ax = plt.subplots(figsize=(6.4, 2.8))
    _ax.plot(_grid, trigger.detection_probability(_d), color=style.INK_2, label="ThresholdTrigger")
    _ax.plot(_grid, soft.detection_probability(_d), color=style.POSTERIOR, label="SoftFluxLimit")
    _ax.set(xlabel=r"measured $\log_{10}\hat F$", ylabel=r"$P(\mathrm{det}\mid d)$",
            title="Two detection triggers")
    _ax.legend(loc="upper left")
    mo.vstack([mo.hstack([trigger, soft], justify="start", gap=2), _fig])
    return (trigger,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Simulating the survey

    There is no simulator object. The survey takes three lines: draw true stars from the
    population, observe every one of them, and ask the trigger which are detected.
    `trigger.detect(d, rng)` returns a boolean mask, which can be used to index a batched
    `Parameters` object:
    """)
    return


@app.cell
def _(Lambda_true, pop_model, telescope, trigger):
    truths = Star.from_dict(pop_model.sample(Lambda_true, key=jax.random.key(0), shape=(N_SIM,)))
    observed = telescope.sample(truths, key=1)
    detected = trigger.detect(observed, np.random.default_rng(2))

    keep = np.flatnonzero(detected)[:N_EVENTS]
    data, detected_truths = observed[keep], truths[keep]
    data
    return data, detected, detected_truths, truths


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Of the 5,000 simulated stars, 2,376 are detected (48%), and the analysis keeps the first 150.
    The detected and missed stars, with the flux limit:
    """)
    return


@app.cell
def _(detected, truths):
    _r = np.asarray(truths.distance)
    _logL = np.asarray(truths.log_L)
    _rr = np.linspace(R_MIN, R_MAX, 200)

    _fig, (_ax, _ax_h) = plt.subplots(1, 2, figsize=(9.6, 3.6), width_ratios=[1.6, 1],
                                      layout="constrained")
    _ax.scatter(_r[~detected], _logL[~detected], s=3, color=style.PRIOR, alpha=0.35,
                linewidths=0, label="missed", rasterized=True)
    _ax.scatter(_r[detected], _logL[detected], s=3, color=style.DATA, alpha=0.6,
                linewidths=0, label="detected", rasterized=True)
    _ax.plot(_rr, -0.3 + 2 * np.log10(_rr), color=style.INK, linewidth=1.4,
             label="flux limit")
    _ax.set(xlabel="distance $r$ [kpc]", ylabel=r"$\log_{10}L$", ylim=(-2.5, 2.5),
            title="Detected and missed stars")
    _ax.legend(loc="lower right", markerscale=3)

    _bins = np.linspace(-2.5, 2.5, 50)
    style.density(_ax_h, _logL, bins=_bins, color=style.PRIOR, label="all stars")
    style.density(_ax_h, _logL[detected], bins=_bins, color=style.DATA, label="detected")
    _ax_h.set(xlabel=r"$\log_{10}L$", ylabel="density", title="Luminosities")
    _ax_h.legend(loc="upper left")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    At large distances only bright stars are detected. A few detected stars sit just below the
    line, because noise pushed their measured flux over the limit. Overall the detected stars are
    about half a dex brighter than the population they came from.

    ## The naive analysis

    First we ignore selection and repeat the analysis of notebook 6, with hyperpriors on
    $\Lambda=(\mu_L,\sigma_L)$ and `telescope.population_inference`. As before, we start by
    checking the Monte Carlo integrals at the true $\Lambda$:
    """)
    return


@app.cell
def _(Lambda_true, data, pop_model, telescope):
    hyper_priors = dict(mu_L=dist.Uniform(-2.0, 2.0), sigma_L=dist.Uniform(0.1, 2.0))

    _check = ai.PopulationLikelihood(telescope, data, pop_model, N=N_DRAWS, seed=3)
    _, _neff = jax.jit(_check.event_logpdf_and_neff)(Lambda_true)
    mo.md(f"Per-star $N_\\mathrm{{eff}}$ out of {N_DRAWS:,} draws: median "
          f"{float(jnp.median(_neff)):.0f}, minimum {float(_neff.min()):.0f}, which is plenty.")
    return (hyper_priors,)


@app.cell
def _(data, hyper_priors, pop_model, telescope):
    naive = telescope.population_inference(
        data, pop_model, hyper_priors, N=N_DRAWS, seed=3, num_warmup=300, num_samples=1000,
    ).to_dataframe()
    naive[["mu_L", "sigma_L"]].describe().loc[["mean", "std"]]
    return (naive,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The truth is $\mu_L=0$, $\sigma_L=0.7$. The naive analysis is confident and wrong, because it
    recovers the population of detected stars, which is brighter and narrower.

    ## The selection term

    The likelihood of notebook 6 multiplies together the probability of each star's data. Our
    catalog only contains detected stars, though, so each factor should be the probability of the
    data given that the star was detected. That means dividing each factor by the probability of
    detection:

    $$
    \mathcal L(\Lambda)=\prod_{i=1}^{E}\frac{Z_i(\Lambda)}{\alpha(\Lambda)},
    \qquad
    \alpha(\Lambda)=\iint P(\mathrm{det}\mid d)\,\mathcal{L}(d\mid\theta)\,p(\theta\mid\Lambda)\;\mathrm d d\,\mathrm d\theta .
    $$

    $\alpha(\Lambda)$ is the fraction of the population that the survey can see. A population full of
    faint stars has a small $\alpha$. The naive analysis left this factor out, so it was never
    penalised for proposing populations in which detection would have been likely.

    ### Estimating $\alpha(\Lambda)$ with injections

    Draw $\theta_j$ from a broad, fixed population $g(\theta)$, simulate each one through the
    telescope once, and trigger. Then by importance sampling

    $$
    \hat\alpha(\Lambda)=\frac{1}{N_\mathrm{inj}}\sum_{j\ \in\ \text{found}}\frac{p(\theta_j\mid\Lambda)}{g(\theta_j)} .
    $$

    `trigger.injections(measurement, draws, rng)` does the simulation and detection. It takes a
    DataFrame of draws, with the density of $g$ in a `prior` column, and returns the injection
    table:
    """)
    return


@app.cell
def _(pop_model, telescope, trigger):
    Lambda_g = dict(mu_L=0.5, sigma_L=1.5)          # broader and brighter than any population we expect
    _g_draws = pop_model.sample(Lambda_g, key=jax.random.key(5), shape=(N_INJ,))
    g_table = pd.DataFrame({k: np.asarray(v) for k, v in _g_draws.items()})
    g_table["prior"] = np.exp(np.asarray(pop_model.log_prob(_g_draws, Lambda_g)))

    injections = trigger.injections(telescope, g_table, np.random.default_rng(6))
    injections.head()
    return (injections,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The sum in $\hat\alpha(\Lambda)$ is an integral of $p(\theta\mid\Lambda)$ against a *discrete
    measure*: a point at each found injection, with weight $1/(g(\theta_j)\,N_\mathrm{inj})$. The
    weights divide by the number of injections generated, not the number found, because each missed
    injection contributes a zero to the sum. In astroinfer this is an `ai.DiscreteMeasure` with log
    weights $-\log g(\theta_j) - \log N_\mathrm{inj}$. A measure has to know which axis of its
    points to sum over, so we name the axis of the found injections `injection` and declare it as
    the integration axis:
    """)
    return


@app.cell
def _(injections):
    found = injections[injections.detected]
    injections_found = {k: jnp.asarray(found[k].to_numpy()) for k in ["log_L", "distance"]}
    log_g = jnp.log(jnp.asarray(found["prior"].to_numpy()))
    found_injections = ai.DiscreteMeasure(
        Star(**injections_found, batch_axes=("injection",)),
        log_weights=-log_g - jnp.log(len(injections)),
        integration_axes=("injection",),
    )
    found_injections
    return found_injections, injections_found, log_g


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The display lists 31,363 found injections out of the 50,000 generated. Given the population
    density at each found injection as log values, `found_injections.log_integrate` returns
    $\log\hat\alpha(\Lambda)$.

    ### Subclassing the population likelihood

    `PopulationLikelihood.logpdf(Lambda)` returns $\sum_i\log\hat Z_i(\Lambda)$. To add terms to
    the likelihood, subclass it, override `logpdf`, call `super().logpdf(Lambda)` and add the extra
    terms, here $-E\log\hat\alpha$. The injections are passed in as extra `__init__` arguments.
    Everything stays a JAX function of $\Lambda$, so NUTS still gets gradients.
    """)
    return


@app.class_definition
class SelectedLikelihood(ai.PopulationLikelihood):
    """Population likelihood with the selection term -E log alpha(Lambda) from found injections."""

    def __init__(self, *a, injections, log_g, n_injections, **kw):
        super().__init__(*a, **kw)
        self.injections, self.log_g, self.n_injections = injections, log_g, n_injections

    def log_alpha(self, Lambda):
        log_r = self.pop_model.log_prob(self.injections, Lambda) - self.log_g
        return jax.scipy.special.logsumexp(log_r) - jnp.log(self.n_injections)

    def logpdf(self, Lambda):
        return super().logpdf(Lambda) - self.E * self.log_alpha(Lambda)

    def selection_neff(self, Lambda):
        """Effective number of injections behind alpha-hat (want >> 4 E)."""
        log_r = self.pop_model.log_prob(self.injections, Lambda) - self.log_g
        return jnp.exp(2 * jax.scipy.special.logsumexp(log_r)
                       - jax.scipy.special.logsumexp(2 * log_r))


@app.cell
def _(
    Lambda_true,
    data,
    found_injections,
    injections_found,
    log_g,
    pop_model,
    telescope,
):
    selected_likelihood = SelectedLikelihood(
        telescope, data, pop_model, N=N_DRAWS, seed=3,
        injections=injections_found, log_g=log_g, n_injections=N_INJ,
    )
    _log_alpha = float(selected_likelihood.log_alpha(Lambda_true))
    _log_p = ai.NamedArray(pop_model.log_prob(injections_found, Lambda_true), axes=("injection",))
    _from_measure = float(found_injections.log_integrate(log_values=_log_p))
    _neff = float(selected_likelihood.selection_neff(Lambda_true))
    mo.md(f"At the true $\\Lambda$, $\\hat\\alpha$ = {np.exp(_log_alpha):.3f} (compare the detected "
          f"fraction of the simulation above), and the selection estimate rests on "
          f"$N_\\mathrm{{eff}}$ = {_neff:,.0f} injections. This should be well above $4E$ = "
          f"{4 * N_EVENTS}. The discrete measure gives the same value: $\\log\\hat\\alpha$ is "
          f"{_from_measure:.6f} from `found_injections` and {_log_alpha:.6f} from "
          f"`SelectedLikelihood`.")
    return (selected_likelihood,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    `telescope.population_inference` always builds a plain `PopulationLikelihood`. To use a
    likelihood object of your own, call the sampler directly with
    `ai.run_sampler(likelihood, priors, ...)`:
    """)
    return


@app.cell
def _(hyper_priors, selected_likelihood):
    corrected = ai.run_sampler(selected_likelihood, hyper_priors, seed=1,
                               num_warmup=300, num_samples=1000, summary=False).samples
    corrected[["mu_L", "sigma_L"]].describe().loc[["mean", "std"]]
    return (corrected,)


@app.cell
def _(Lambda_true, corrected, naive):
    ai.corner_plot(
        [Hyper.from_dict(naive[["mu_L", "sigma_L"]]),
         Hyper.from_dict(corrected[["mu_L", "sigma_L"]]),
         Hyper(**Lambda_true)],
        labels=["without selection", "with selection", "truth"],
        colors=[style.EXTRA, style.POSTERIOR, style.TRUTH],
        size=2.6,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With the selection term the truth is back inside the posterior. The posterior also has a long
    diagonal ridge, along which a lower mean with a wider spread fits almost as well. To see where
    the ridge comes from, we plot the inferred luminosity functions:
    """)
    return


@app.cell
def _(Lambda_true, corrected, detected_truths, naive):
    _x = np.linspace(-2.5, 2.5, 300)
    _fig, _ax = plt.subplots(figsize=(6.4, 3.4))
    for _samples, _color, _name in [(naive, style.EXTRA, "without selection"),
                                    (corrected, style.POSTERIOR, "with selection")]:
        _draws = _samples.sample(60, random_state=0)
        for _j, (_mu, _sig) in enumerate(zip(_draws.mu_L, _draws.sigma_L)):
            _ax.plot(_x, truncnorm_pdf(_x, _mu, _sig, -3.0, 5.0), color=_color, alpha=0.12,
                     linewidth=1, label=_name if _j == 0 else None)
    _ax.plot(_x, truncnorm_pdf(_x, Lambda_true["mu_L"], Lambda_true["sigma_L"], -3.0, 5.0),
             color=style.TRUTH, linestyle="--", linewidth=1.6, label="true population")
    _ax.hist(np.asarray(detected_truths.log_L), bins=20, density=True, histtype="step",
             color=style.DATA, linewidth=1.4, label="detected stars")
    _ax.set(xlabel=r"$\log_{10}L$", ylabel=r"$p(\log_{10}L\mid\Lambda)$", ylim=(0, 1.3),
            title="Inferred luminosity functions")
    _leg = _ax.legend(loc="upper left")
    for _h in _leg.legend_handles:
        _h.set_alpha(1)
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The corrected curves agree on the bright side, where the survey sees stars, and fan out on the
    faint side, where it sees almost nothing. Correcting for selection can remove a bias, but it
    cannot recover information about stars that were never detected. The faint tail is constrained
    only through the number of stars the survey did not see, via $\alpha(\Lambda)$.

    ## The selection fraction as an integral

    The injections estimate $\alpha(\Lambda)$ by simulation. The same quantity can be written as an
    integral over the population of the probability that a star with parameters $\theta$ is
    detected,

    $$
    \alpha(\Lambda)=\int P(\mathrm{det}\mid\theta)\,p(\theta\mid\Lambda)\,\mathrm d\theta,
    \qquad
    P(\mathrm{det}\mid\theta)=\int P(\mathrm{det}\mid d)\,\mathcal{L}(d\mid\theta)\,\mathrm d d .
    $$

    For the hard cut, the inner integral has a closed form. The measured log flux is normal around
    $\log_{10}L-2\log_{10}r$ with width $\sigma_F$, so
    $P(\mathrm{det}\mid\theta)=\Phi\big((\log_{10}L-2\log_{10}r-F_\mathrm{lim})/\sigma_F\big)$.
    The integration functions of astroinfer take a function written for ONE value. Here is
    $P(\mathrm{det}\mid\theta)$ for one star, at 1.2 kpc with $\log_{10}L = 0$, from the closed form
    and from the flux cut averaged over 20,000 simulated measurements of `telescope.condition(star)`:
    """)
    return


@app.cell
def _(telescope, trigger):
    def detection_probability(star):
        """P(det | theta) for ONE star: the flux cut integrated over the measurement noise."""
        margin = star.log_L - 2 * jnp.log10(star.distance) - trigger.threshold
        return ndtr(margin / telescope.sigma_log_flux)

    _star = Star(log_L=jnp.asarray(0.0), distance=jnp.asarray(1.2))
    _simulated = ai.integrate(
        lambda d: (d.log_flux > trigger.threshold).astype(float),
        over=telescope.condition(_star), rule=ai.MonteCarlo(N=20_000), key=0,
    )
    float(detection_probability(_star)), float(_simulated)
    return (detection_probability,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The closed form gives 0.761 and the simulation 0.758.

    The outer integral needs the population as a distribution over `Star`. `GenerativeModel` is
    not a distribution that `ai.integrate` accepts, so we write the same population with
    `Star.distribution`: NumPyro's truncated normal for the luminosity, and a small NumPyro
    distribution for the distance. Its inverse CDF,
    $r = \big(r_\mathrm{min}^3 + u\,(r_\mathrm{max}^3 - r_\mathrm{min}^3)\big)^{1/3}$, lets a Sobol
    rule map its points from the unit square:
    """)
    return


@app.class_definition
class UniformInVolume(dist.Distribution):
    """p(r) = 3 r^2 / (r_max^3 - r_min^3) on [R_MIN, R_MAX]."""

    arg_constraints = {}
    support = constraints.interval(R_MIN, R_MAX)

    def __init__(self):
        super().__init__(batch_shape=(), event_shape=())

    def icdf(self, u):
        return (R_MIN**3 + u * (R_MAX**3 - R_MIN**3)) ** (1 / 3)

    def sample(self, key, sample_shape=()):
        return self.icdf(jax.random.uniform(key, tuple(sample_shape) + self.batch_shape))

    def log_prob(self, r):
        return jnp.log(3 * r**2 / (R_MAX**3 - R_MIN**3))


@app.cell
def _(Lambda_true, detection_probability):
    def population(Lambda):
        """The population of stars at ONE set of hyperparameters."""
        return Star.distribution(
            log_L=dist.TruncatedNormal(Lambda["mu_L"], Lambda["sigma_L"], low=-3.0, high=5.0),
            distance=UniformInVolume(),
        )

    alpha_true = ai.integrate(detection_probability, over=population(Lambda_true),
                              rule=ai.Sobol(N=4096), key=0)
    alpha_true
    return (population,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With 4,096 Sobol points, $\alpha$ at the true $\Lambda$ is 0.480. The simulated survey detected
    47.5% of its 5,000 stars, within the binomial scatter of 0.7%, and the injections gave
    $\hat\alpha = 0.477$.

    The found injections can also be weighted towards a population. `reweight` multiplies the
    weight of each found injection by $p(\theta_j\mid\Lambda)$, which gives the population of
    *detected* stars as a discrete measure, with total mass $\hat\alpha(\Lambda)$:
    """)
    return


@app.cell
def _(Lambda_true, found_injections, population):
    detected_population = found_injections.reweight(
        log_values=population(Lambda_true).logpdf(found_injections.points))

    _log_w = detected_population.log_weights.values
    _ess = jnp.exp(2 * jax.scipy.special.logsumexp(_log_w)
                   - jax.scipy.special.logsumexp(2 * _log_w))
    mo.vstack([
        detected_population,
        mo.md(f"`detected_population.log_mass` = {float(detected_population.log_mass):.3f}; "
              f"effective sample size of the weights: {float(_ess):,.0f}."),
    ])
    return (detected_population,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The log mass is $-0.740$, the $\log\hat\alpha$ found above, and the effective sample size of
    the weights, $(\sum_j w_j)^2/\sum_j w_j^2$, is 15,708, the selection $N_\mathrm{eff}$. Resampled in
    proportion to their weights, these points should look like the detected stars of the
    simulated survey:
    """)
    return


@app.cell
def _(detected_population, detected_truths):
    ai.corner_plot(
        [detected_population.sample(key=0, N=4000), detected_truths],
        labels=["found injections, weighted to the population", "detected stars"],
        colors=[style.POSTERIOR, style.DATA],
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The two agree within the scatter of 150 stars. With a fixed key, the Sobol estimate is a
    smooth function of $\Lambda$, so its gradient exists and it could replace $\hat\alpha$ inside a
    likelihood. The log of $\alpha$ and its gradient at the true $\Lambda$:
    """)
    return


@app.cell
def _(Lambda_true, detection_probability, population):
    @jax.jit
    def log_alpha_sobol(Lambda):
        alpha = ai.integrate(detection_probability, over=population(Lambda),
                             rule=ai.Sobol(N=4096), key=0)
        return jnp.log(alpha)

    _Lambda = {k: jnp.asarray(v) for k, v in Lambda_true.items()}
    log_alpha_sobol(_Lambda), jax.grad(log_alpha_sobol)(_Lambda)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    $\log\alpha = -0.733$. Its derivative with respect to $\mu_L$ is 1.08, because a brighter
    population is easier to detect, and its derivative with respect to $\sigma_L$ is 0.063.

    ## Summary

    * A `DetectionTrigger` implements `detection_probability(d)`, vectorised and in plain NumPy,
      and optionally `selection_statistic(d)`. `ThresholdTrigger` is the built-in hard cut.
    * A simulated survey is `pop_model.sample`, then `measurement.sample`, then `trigger.detect`,
      followed by indexing the data with the mask.
    * `trigger.injections(measurement, draws, rng)` simulates and detects draws from a broad $g$;
      the found injections give $\hat\alpha(\Lambda)$.
    * Extra likelihood terms go in a subclass of `PopulationLikelihood` that overrides `logpdf`,
      run with `ai.run_sampler`. Check both the per-event and the selection $N_\mathrm{eff}$.
    * The found injections form an `ai.DiscreteMeasure` with log weights
      $-\log g - \log N_\mathrm{inj}$, where $N_\mathrm{inj}$ counts every injection generated.
      `log_integrate` against it gives $\log\hat\alpha(\Lambda)$.
    * $\alpha(\Lambda)$ is also the integral of $P(\mathrm{det}\mid\theta)$ over the population,
      which `ai.integrate` computes with a rule such as `ai.Sobol` and a fixed key.

    In notebook 8 the telescope gets much sharper. We write the analysis as a NumPyro model, which
    needs no integrals over population draws, and see why those integrals stop working in
    `PopulationLikelihood` until we add a `Proposal`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercise: a softer survey

    Redo the analysis with `SoftFluxLimit(threshold=-0.3, width=0.1)` in place of the hard cut.

    1. Re-detect the same `observed` stars with the soft trigger and keep the first 150.
    2. Rebuild the injection table with the soft trigger.
    3. Run the selection-corrected inference. Which lines of code changed?
    4. What goes wrong if you use the soft trigger for the catalog but the hard trigger for the
       injections?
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
    soft = SoftFluxLimit(threshold=-0.3, width=0.1)

    soft_detected = soft.detect(observed, np.random.default_rng(12))
    soft_data = observed[np.flatnonzero(soft_detected)[:150]]

    soft_inj = soft.injections(telescope, g_table, np.random.default_rng(13))
    soft_found = soft_inj[soft_inj.detected]

    soft_likelihood = SelectedLikelihood(
        telescope, soft_data, pop_model, N=2000, seed=3,
        injections={k: jnp.asarray(soft_found[k].to_numpy()) for k in ["log_L", "distance"]},
        log_g=jnp.log(jnp.asarray(soft_found["prior"].to_numpy())),
        n_injections=len(soft_inj),
    )
    soft_samples = ai.run_sampler(soft_likelihood, hyper_priors, seed=1,
                                  num_warmup=300, num_samples=1000, summary=False).samples
    ```

    Only the trigger changed, because the likelihood never looks inside it. With mismatched
    triggers (question 4), $\hat\alpha$ describes a different survey from the one that made the
    catalog, and the bias comes back. The injections have to go through the same detection process
    as the data.
    """)})
    return


if __name__ == "__main__":
    app.run()
