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
    from jax.scipy.stats import norm
    from numpyro.distributions import constraints

    import astroinfer as ai
    from astroinfer import MeasurementProcess, parameter, parameter_dataclass

    import _style as style

    style.apply()

    N_STARS = 300      # stars in the survey
    N_MASS = 64        # quadrature nodes in mass
    N_ROT = 16         # quadrature nodes in rotation, per mixture component
    SIGMA_M = 0.25     # spread of the mass population [M_sun]
    WIDTH = 0.05       # width of the transition at the Kraft break [M_sun]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 11. Rotation across the Kraft break

    Stars cooler than about 6200 K have deep convective envelopes. Their magnetized winds carry
    away angular momentum, so these stars spin down as they age and rotate at a few km/s.
    Hotter stars have thin envelopes, lose little angular momentum, and keep rotating at tens of
    km/s. The change happens over a narrow range of mass, the *Kraft break*, near
    $1.3\,M_\odot$ on the main sequence.

    A spectroscopic survey measures the mass and the rotation speed of 300 stars. We want the mass
    $M_K$ of the break, and the mean mass $\mu_M$ of the population. The rotation distribution
    is a mixture of slow and fast rotators, and both the fraction of fast rotators and their
    speeds depend on mass. Each star's mass and rotation are integrated out with a numerical
    product of discrete measures, as in notebook 6, but now the inner measure depends on the outer
    value.

    This notebook uses `ai.map` with functions that build distributions, mixtures inside
    discretization rules, numerical products with `ai.product`, shared base randomness with
    `share_over`, and the rules by which named axes pair or cross.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The model

    The parameters of a star are its mass $M$ (in solar masses) and its log rotation speed
    $\log_{10}v$ (with $v$ in km/s; we ignore the inclination of the rotation axis to keep the
    model small). The population is

    $$
    \begin{aligned}
    M &\sim \mathcal N(\mu_M,\, 0.25),\\
    \log_{10}v \mid M &\sim \bigl(1-\eta(M)\bigr)\,\mathcal N(0.5,\, 0.15)
        + \eta(M)\,\mathcal N\bigl(\mu_{\rm fast}(M),\, 0.15\bigr),
    \end{aligned}
    $$

    with the fraction of fast rotators $\eta(M) = \operatorname{sigmoid}\bigl((M-M_K)/0.05\bigr)$
    and the mean speed of fast rotators $\mu_{\rm fast}(M) = 1.2 + 1.5\,(M - 1.3)$, which grows
    with mass. Slow rotators have $v\approx 3$ km/s; fast rotators have $v\approx 16$ km/s at
    $1.3\,M_\odot$ and $v\approx 45$ km/s at $1.6\,M_\odot$. The hyperparameters are
    $\Lambda = (\mu_M, M_K)$.

    A star nests its mass and its rotation, so that each can have its own distribution:
    """)
    return


@app.class_definition
@parameter_dataclass(name="Mass", latex="M")
class Mass:
    m: float = parameter(name="Mass [M_sun]", latex="M", support=constraints.positive)


@app.class_definition
@parameter_dataclass(name="Rotation", latex="v")
class Rotation:
    log_v: float = parameter(name="Log rotation speed", latex=r"\log_{10}v")


@app.class_definition
@parameter_dataclass(name="Star", latex=r"\theta")
class Star:
    mass: Mass
    rotation: Rotation


@app.class_definition
@parameter_dataclass(name="Hyperparameters", latex=r"\Lambda")
class Hyper:
    mu_M: float = parameter(name="Mean mass", latex=r"\mu_M")
    M_K: float = parameter(name="Kraft break mass", latex="M_K")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The population is two functions of the hyperparameters. `rotation_given_mass` takes ONE mass
    and returns ONE distribution of rotation, a mixture of two structured distributions whose
    weights and fast component depend on that mass:
    """)
    return


@app.cell
def _():
    def mass_population(L):
        return Mass.distribution(m=dist.Normal(L.mu_M, SIGMA_M))

    def rotation_given_mass(mass, L):
        eta = jax.nn.sigmoid((mass.m - L.M_K) / WIDTH)
        slow = Rotation.distribution(log_v=dist.Normal(0.5, 0.15))
        fast = Rotation.distribution(log_v=dist.Normal(1.2 + 1.5 * (mass.m - 1.3), 0.15))
        return ai.mixture([slow, fast], weights=jnp.stack([1 - eta, eta]))

    truth = Hyper(mu_M=1.25, M_K=1.3)
    rotation_given_mass(Mass(m=1.32), truth)
    return mass_population, rotation_given_mass, truth


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The display shows the mixture density and, in the collapsed sections, its two components. At
    $1.32\,M_\odot$, just above the break, the weight of the fast component is
    $\operatorname{sigmoid}(0.4)\approx 0.6$.

    The spectrograph measures the mass with an error of $0.05\,M_\odot$ and the log speed with an
    error of 0.1 dex. It returns a `Star` of measured values:
    """)
    return


@app.class_definition
@dataclass
class Spectrograph(MeasurementProcess):
    """ONE measured star from ONE true star, with Gaussian errors."""

    sigma_M: float = 0.05
    sigma_v: float = 0.1
    parameter_type = Star
    data_type = Star

    def sample_single(self, star, key):
        k_m, k_v = jax.random.split(key)
        return Star(
            mass=Mass(m=star.mass.m + self.sigma_M * jax.random.normal(k_m)),
            rotation=Rotation(log_v=star.rotation.log_v + self.sigma_v * jax.random.normal(k_v)),
        )

    def logpdf_single(self, data, star):
        return (norm.logpdf(data.mass.m, star.mass.m, self.sigma_M)
                + norm.logpdf(data.rotation.log_v, star.rotation.log_v, self.sigma_v))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Simulating the survey

    The masses come from the mass population. Each star's rotation distribution depends on its
    own mass, so we build one distribution per mass with `ai.map`, which calls
    `rotation_given_mass` once per element of `masses`:
    """)
    return


@app.cell
def _(mass_population, rotation_given_mass, truth):
    masses = mass_population(truth).sample(key=0, N=N_STARS)
    rotation_populations = ai.map(lambda mass: rotation_given_mass(mass, truth), masses)
    rotation_populations
    return masses, rotation_populations


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The result is one mixture with a batch axis `draw` of 300 entries, the axis that `sample`
    gave the masses. Inside `ai.map` the masses are traced arrays, and the NumPyro distributions
    built from them, as well as the mixture weights, become arrays of the batch. Sampling it
    without `N` draws one rotation per star:
    """)
    return


@app.cell
def _(masses, rotation_populations):
    rotations = rotation_populations.sample(key=1)
    stars = Star(mass=masses, rotation=rotations)
    spectrograph = Spectrograph()
    observed = spectrograph.sample(stars, key=2)
    observed
    return observed, spectrograph, stars


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Every object made from the masses carries the same `draw` axis, so the likelihood of the
    observations given the stars pairs the $i$th observation with the $i$th star, and has one
    value per star:
    """)
    return


@app.cell
def _(observed, spectrograph, stars):
    paired = spectrograph.logpdf(observed, stars)
    paired.shape
    return (paired,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Different axis names give every combination. Renaming the axis of the observations to `star`
    compares each observation with each true star, and the diagonal of the result is the paired
    likelihood:
    """)
    return


@app.cell
def _(observed, paired, spectrograph, stars):
    data = observed.rename_axes(draw="star")
    every_pair = spectrograph.logpdf(data, stars)
    every_pair.axes, every_pair.shape, bool(jnp.allclose(jnp.diagonal(every_pair), paired))
    return (data,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    From here on the data have the axis `star`. The measured masses and speeds show the break:
    """)
    return


@app.cell
def _(data, truth):
    _fig, _ax = plt.subplots(figsize=(6.4, 3.4))
    _ax.scatter(data.mass.m, data.rotation.log_v, s=12, color=style.DATA, label="measured stars")
    _ax.axvline(truth.M_K, color=style.TRUTH, linestyle="--", linewidth=1.2,
                label=r"true $M_K$")
    _ax.set(xlabel=r"measured mass [$M_\odot$]", ylabel=r"measured $\log_{10}v$",
            title="Measured mass and rotation speed of 300 stars")
    _ax.legend(loc="upper left")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A numerical product over mass and rotation

    The evidence of star $i$ is a double integral,

    $$
    Z_i(\Lambda) = \int p(M\mid\Lambda) \int p(\log_{10}v\mid M,\Lambda)\,
        \mathcal L(d_i\mid M, v)\, d\log_{10}v\, dM .
    $$

    We replace the outer integral with Gauss-Legendre nodes in mass, placed in the unit interval
    and mapped through the inverse CDF of the mass distribution, and the inner integral, for each
    mass node, with Gauss-Hermite nodes matched to each normal component of that node's rotation
    distribution (`family="matched"`). The mass nodes come from `ai.discretize`, with an axis
    name of our choosing. Quadrature is deterministic, so it needs no key:
    """)
    return


@app.cell
def _(mass_population, truth):
    mass_nodes = ai.discretize(mass_population(truth),
                               rule=ai.Quadrature(nodes=N_MASS, axes="mass_node"))
    mass_nodes
    return (mass_nodes,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    `ai.product(outer, kernel, combine=Star, rule=...)` calls the kernel once per mass node,
    discretizes each rotation distribution with the rule, and combines each mass with the
    rotation points made for it into a `Star`:
    """)
    return


@app.cell
def _(mass_nodes, rotation_given_mass, truth):
    nu = ai.product(mass_nodes, lambda mass: rotation_given_mass(mass, truth), combine=Star,
                    rule=ai.Stratified(ai.Quadrature(nodes=N_ROT, family="matched")))
    nu
    return (nu,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The measure has three integration axes: `mass_node` (64), `component` (2) and `node` (16).
    `ai.Stratified(rule)` applies the rule to each component of a mixture separately: each
    component gets its own 16 nodes, and the mixture weight of the component goes into the
    weights of its nodes. Every mass node therefore has 16 nodes from the slow component and 16
    from the fast one, however rare either is at that mass. `ai.Sobol` and `ai.MonteCarlo` split
    a mixture in the same way without being asked, sharing their total number of points among
    the components.
    Summing the weights over the nodes of each component recovers the fraction of fast rotators
    at each mass:
    """)
    return


@app.cell
def _(nu, truth):
    _w = jnp.exp(nu.log_weights.transpose("mass_node", "component", "node").values).sum(axis=2)
    _frac = _w[:, 1] / _w.sum(axis=1)
    _m = nu.points.mass.m                       # stored once per mass node
    _order = jnp.argsort(_m)
    _grid = jnp.linspace(0.6, 1.9, 200)
    _fig, _ax = plt.subplots(figsize=(6.4, 3.0))
    _ax.plot(_grid, jax.nn.sigmoid((_grid - truth.M_K) / WIDTH), color=style.TRUTH,
             linestyle="--", label=r"$\eta(M)$")
    _ax.scatter(_m[_order], _frac[_order], s=14, color=style.POSTERIOR, zorder=3,
                label="fast-component weight at each mass node")
    _ax.set(xlabel=r"mass [$M_\odot$]", ylabel="fraction of fast rotators",
            title="Fraction of fast rotators at the 64 mass nodes")
    _ax.legend(loc="upper left")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The log evidence of every star integrates the likelihood over the measure. The likelihood of
    the data (axis `star`) at the points (axes `mass_node`, `component`, `node`) has every
    combination of the four axes, and `log_integrate` reduces the three integration axes:
    """)
    return


@app.cell
def _(mass_population, rotation_given_mass, spectrograph):
    def star_log_evidence(data, L, mass_rule=ai.Quadrature(nodes=N_MASS, axes="mass_node"),
                          rotation_rule=ai.Stratified(ai.Quadrature(nodes=N_ROT, family="matched")),
                          share_over=()):
        """log Z_i(L) for every star i."""
        mass_nodes = ai.discretize(mass_population(L), rule=mass_rule, key=0)
        nu = ai.product(mass_nodes, lambda mass: rotation_given_mass(mass, L), combine=Star,
                        rule=rotation_rule, key=1, share_over=share_over)
        return nu.log_integrate(log_values=spectrograph.logpdf(data, nu.points))
    return (star_log_evidence,)


@app.cell
def _(data, star_log_evidence, truth):
    log_z = star_log_evidence(data, truth)
    log_z
    return (log_z,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For this model the inner integral has a closed form, since a Gaussian likelihood times a
    Gaussian component integrates to a Gaussian with the variances added. A fine grid in mass
    then gives an accurate reference for every star:
    """)
    return


@app.cell
def _(data, log_z, spectrograph, truth):
    def reference_log_evidence(star, L, grid=jnp.linspace(0.0, 2.5, 20001)):
        eta = jax.nn.sigmoid((grid - L.M_K) / WIDTH)
        sd = jnp.hypot(0.15, spectrograph.sigma_v)
        p_v = ((1 - eta) * norm.pdf(star.rotation.log_v, 0.5, sd)
               + eta * norm.pdf(star.rotation.log_v, 1.2 + 1.5 * (grid - 1.3), sd))
        f = (norm.pdf(grid, L.mu_M, SIGMA_M) * norm.pdf(star.mass.m, grid, spectrograph.sigma_M)
             * p_v)
        return jnp.log(jnp.trapezoid(f, grid))

    reference = jax.vmap(lambda m, v: reference_log_evidence(
        Star(mass=Mass(m=m), rotation=Rotation(log_v=v)), truth))(data.mass.m, data.rotation.log_v)
    error = log_z - reference
    float(jnp.abs(error).max()), float(error.sum())
    return (reference,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The largest error over the 300 stars is 0.087, and the errors add up to −0.077 in the log
    likelihood of the whole survey, using 64 × 2 × 16 = 2048 points per star.

    ## Where the nodes are

    The choice of quadrature in mass matters. The 64 Gauss nodes span masses from 0.40 to
    $2.10\,M_\odot$, while 64 Sobol points from the same population span 0.69 to
    $1.93\,M_\odot$. A star measured far in the tail of the population, with a mass error of
    0.05, then lies several measurement errors from every Sobol node:
    """)
    return


@app.cell
def _(data, reference, star_log_evidence, truth):
    sobol_error = star_log_evidence(
        data, truth, mass_rule=ai.Sobol(N=N_MASS, axis="mass_node")) - reference
    _worst = int(jnp.argmax(jnp.abs(sobol_error)))
    float(sobol_error[_worst]), float(data.mass.m[_worst])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With Sobol nodes in mass, the log evidence of the star measured at $0.47\,M_\odot$ is too
    low by 7.1. The Gauss nodes reach further into the tails, where their weights are small,
    so they integrate this star as accurately as the others.

    ## Sharing the base randomness

    A random rule, such as `ai.Sobol` with its random shift, gets a different key at every mass
    node, so each node's rotation points come from different base coordinates.
    `share_over="mass_node"` gives every mass node the same base coordinates instead. The physical
    points still differ wherever the rotation distribution does: here the slow component is the
    same at every mass, while the mean of the fast component moves with mass. The plot shows the
    fast component's points at each mass node, with and without sharing:
    """)
    return


@app.cell
def _(mass_nodes, rotation_given_mass, truth):
    _fig, _axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True, layout="constrained")
    _fig.suptitle("Points of the fast component at mass nodes from 1.0 to 1.6")
    for _ax, _share, _title in zip(_axes, [(), "mass_node"],
                                   ["independent keys", 'share_over="mass_node"']):
        _nu = ai.product(mass_nodes, lambda mass: rotation_given_mass(mass, truth),
                         combine=Star, rule=ai.Sobol(N=32), key=1, share_over=_share)
        _v = _nu.points.rotation.field("log_v").transpose("mass_node", "component", "node").values[:, 1, :]
        _m = jnp.broadcast_to(_nu.points.mass.m[:, None], _v.shape)
        _keep = (_m[:, 0] > 1.0) & (_m[:, 0] < 1.6)
        _ax.plot(_m[_keep], _v[_keep], ".", color=style.POSTERIOR, markersize=3)
        _ax.set(xlabel=r"mass [$M_\odot$]", title=_title)
    _axes[0].set(ylabel=r"$\log_{10}v$")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With shared coordinates the points form straight lines that follow $\mu_{
m fast}(M)$, so
    the inner estimate changes smoothly with mass. Use `share_over` when you need the inner
    estimate as a smooth function of the outer value, for example to plot or differentiate it
    along mass. It costs accuracy in the total, because the inner errors at different mass nodes
    are then the same and no longer average out:
    """)
    return


@app.cell
def _(data, reference, star_log_evidence, truth):
    def rms_error(share_over):
        _error = star_log_evidence(data, truth, rotation_rule=ai.Sobol(N=128),
                                   share_over=share_over) - reference
        return float(jnp.sqrt(jnp.mean(_error ** 2)))

    rms_error(()), rms_error("mass_node")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With 64 Sobol points per component, the RMS error of the log evidences is 0.018 with
    independent keys and 0.043 with shared coordinates. The rest of this notebook uses
    quadrature for both integrals, which needs no randomness at all.

    ## Every combination of hyperparameters and stars

    The log evidences are a function of $\Lambda$. To look at them along a grid of break masses,
    we make a batch of hyperparameters with its own axis name, and map `star_log_evidence` over
    it:
    """)
    return


@app.cell
def _(data, star_log_evidence):
    grid = Hyper(mu_M=jnp.full(41, 1.25), M_K=jnp.linspace(1.1, 1.5, 41), batch_axes=("grid",))
    log_z_grid = ai.map(lambda L: star_log_evidence(data, L), grid)
    log_z_grid.axes, log_z_grid.shape
    return grid, log_z_grid


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The grid and the data have different axis names, `grid` and `star`, so the result has every
    combination, of shape (41, 300). Summing over `star` gives the log likelihood of the survey
    along the grid:
    """)
    return


@app.cell
def _(grid, log_z_grid, truth):
    _log_l = log_z_grid.sum("star")
    _fig, _ax = plt.subplots(figsize=(6.4, 3.0))
    _ax.plot(grid.M_K, _log_l - _log_l.max(), color=style.POSTERIOR)
    _ax.axvline(truth.M_K, color=style.TRUTH, linestyle="--", linewidth=1.2, label=r"true $M_K$")
    _ax.set(xlabel=r"$M_K$ [$M_\odot$]", ylabel="log likelihood (shifted)", ylim=(-60, 5),
            title=r"Log likelihood of the survey along $M_K$ at $\mu_M = 1.25$")
    _ax.legend(loc="lower left")
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Inference

    The NumPyro model samples $\Lambda$ and adds the log evidences of all stars with
    `ai.factor`. The quadrature nodes move with $\Lambda$, so the log likelihood is a smooth
    function of $\Lambda$ that NUTS can differentiate:
    """)
    return


@app.cell
def _(data, star_log_evidence):
    def model(data):
        L = ai.sample("Lambda", Hyper.distribution(mu_M=dist.Uniform(0.8, 1.8),
                                                   M_K=dist.Uniform(1.0, 1.6)))
        ai.factor("stars", star_log_evidence(data, L).sum())

    posterior = ai.infer(model, data, seed=0, num_warmup=500, num_samples=1000, summary=False)
    posterior.named_theta.Lambda
    return (posterior,)


@app.cell
def _(posterior, truth):
    ai.corner_plot([posterior.named_theta.Lambda, truth], labels=["posterior", "truth"])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The posterior medians are $\mu_M = 1.256$ and $M_K = 1.294$, with 90% intervals from 1.231
    to 1.281 and from 1.275 to 1.315. The true values are 1.25 and 1.3.

    ## Summary

    * A function that takes ONE value and returns ONE distribution, such as
      `rotation_given_mass`, can build mixtures and structured distributions from that value.
      `ai.map` turns it into a batch of distributions along the value's axes.
    * `ai.product(outer, kernel, combine=..., rule=...)` discretizes the kernel's distribution at
      every outer node and combines the values into one type. Its integration axes are the outer
      axes followed by the inner ones.
    * `ai.Stratified(rule)`, and `ai.Sobol` and `ai.MonteCarlo` on their own, split a mixture
      into its components, with the mixture weights in the weights of the points, which adds a
      `component` axis.
    * Where the outer nodes lie matters for stars in the tails of the population; Gauss nodes
      reach further than Sobol points with the same count.
    * `share_over` gives the inner rule the same base randomness along an outer axis. The inner
      estimate is then smooth along that axis, and its errors no longer average out across it.
    * Matching axis names pair values, and different names give every combination; renaming an
      axis switches between the two.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercise: the width of the break

    The width of the transition, 0.05 here, was fixed. Make it a third hyperparameter $w$ with a
    uniform prior from 0.01 to 0.2, and infer it together with $\mu_M$ and $M_K$. How well do
    300 stars measure it?

    Hint: `rotation_given_mass` and `star_log_evidence` read `WIDTH`; give them the width as part
    of $\Lambda$ instead.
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
    @parameter_dataclass(name="Hyperparameters", latex=r"\Lambda")
    class HyperW:
        mu_M: float = parameter(name="Mean mass", latex=r"\mu_M")
        M_K: float = parameter(name="Kraft break mass", latex="M_K")
        w: float = parameter(name="Width of the break", latex="w")

    def rotation_given_mass_w(mass, L):
        eta = jax.nn.sigmoid((mass.m - L.M_K) / L.w)
        slow = Rotation.distribution(log_v=dist.Normal(0.5, 0.15))
        fast = Rotation.distribution(log_v=dist.Normal(1.2 + 1.5 * (mass.m - 1.3), 0.15))
        return ai.mixture([slow, fast], weights=jnp.stack([1 - eta, eta]))

    def log_evidence_w(data, L):
        nodes = ai.discretize(mass_population(L),
                              rule=ai.Quadrature(nodes=N_MASS, axes="mass_node"))
        nu = ai.product(nodes, lambda mass: rotation_given_mass_w(mass, L), combine=Star,
                        rule=ai.Stratified(ai.Quadrature(nodes=N_ROT, family="matched")))
        return nu.log_integrate(log_values=spectrograph.logpdf(data, nu.points))

    def model_w(data):
        L = ai.sample("Lambda", HyperW.distribution(mu_M=dist.Uniform(0.8, 1.8),
                                                    M_K=dist.Uniform(1.0, 1.6),
                                                    w=dist.Uniform(0.01, 0.2)))
        ai.factor("stars", log_evidence_w(data, L).sum())

    posterior_w = ai.infer(model_w, data, seed=0, num_warmup=500, num_samples=1000,
                           summary=False)
    ai.corner_plot([posterior_w.named_theta.Lambda, HyperW(mu_M=1.25, M_K=1.3, w=0.05)],
                   labels=["posterior", "truth"])
    # The posterior of w has a median of 0.077 and a 90% interval from 0.059 to 0.099;
    # the true width, 0.05, lies just below it.
    ```
    """)})
    return


if __name__ == "__main__":
    app.run()
