"""Likelihood objects in the ``.logpdf(params)`` form ``gravpop.Sampler`` expects.

    FixedDataLikelihood        L(d | theta) for fixed d, a function of theta  single-event PE
    PopulationLikelihood       L(Lambda) = prod_i  E_{theta~p(.|Lambda)} L(d_i | theta)
    JointPopulationLikelihood  prod_i L(d_i | theta_i) p(theta_i | Lambda), a function
                               of Lambda and every theta_i

With a Proposal q_Lambda(theta | d), the per-event integral is estimated by
importance sampling instead:

    Z_i(Lambda) ~= (1/N) sum_j  L(d_i | theta_ij) p(theta_ij | Lambda)
                                / q_Lambda(theta_ij | d_i),
    theta_ij ~ q_Lambda(. | d_i)

The observations carry the batch axis ``observation`` and the Monte Carlo
draws the axis ``draw``; whatever the data's own axis is called, it is
renamed to ``observation`` here.
"""
import jax
import jax.numpy as jnp

from ..axes import NamedArray, with_axes
from ..measurement import coerce, plain
from ..population import as_population_model

#: Batch axis of the observations inside the likelihoods.
OBSERVATION = "observation"
#: Batch axis of the Monte Carlo draws per observation.
DRAW = "draw"


def observations(data, data_type):
    """``data`` as ``data_type`` with its one batch axis named ``observation``."""
    data = coerce(data, data_type)
    if len(data.batch_shape) != 1:
        raise ValueError(f"Expected data.batch_shape == (E,), got {data.batch_shape}")
    if data.batch_axes != (OBSERVATION,):
        data = with_axes(data, (OBSERVATION,))
    return data


class FixedDataLikelihood:
    """L(d | theta) as a function of theta, for fixed data d, in the form gp.Sampler expects."""

    def __init__(self, measurement, d):
        self.measurement = measurement
        self.d = d

    def logpdf(self, params):
        return self.measurement.logpdf(self.d, params)


class PopulationLikelihood:
    """
    Population-marginalized likelihood for independent observations,
    L(Lambda) = prod_i Z_i(Lambda) with Z_i = E_{theta ~ p(.|Lambda)} L(d_i | theta).

    L(d | theta) is provided by a MeasurementProcess and p(theta | Lambda)
    by a PopulationModel. A GenerativeModel is wrapped with
    ``PopulationModel.from_generative`` (using ``conditioned_on`` for its
    external variables) and a core law with ``DistributionPopulation``.
    ``self.pop_model`` is the object passed in; ``self.population`` is the
    PopulationModel used.

    Draws from p (or from the proposal) use a fixed key, so they are the same
    function of Lambda on every call (common random numbers).

    proposal:
        Optional Proposal q_Lambda(theta | d). Draws then come from q and are
        importance-weighted by p / q.

    ``log_weights(Lambda)``, with axes (observation, draw), is the single
    override point for a custom weight.
    """

    # gravpop records `self.diagnostics` as deterministic sites.
    return_diagnostics = True

    def __init__(self, measurement, data, pop_model, *, N=2000, seed=42,
                 conditioned_on=None, proposal=None):
        self.measurement = measurement
        self.pop_model = pop_model
        self.proposal = proposal
        self.N = int(N)
        if self.N <= 0:
            raise ValueError("N must be positive")
        if measurement.parameter_type is None or measurement.data_type is None:
            raise TypeError("MeasurementProcess must define parameter_type and data_type")

        self.data = observations(data, measurement.data_type)
        self.E = self.data.batch_shape[0]
        if self.E == 0:
            raise ValueError("No observations provided")

        self.conditioned_on = dict(conditioned_on or {})
        self.population = as_population_model(
            pop_model, measurement.parameter_type, self.conditioned_on
        )
        if self.population.parameter_type is not measurement.parameter_type:
            raise TypeError(
                "pop_model.parameter_type must be the measurement's "
                f"parameter_type ({measurement.parameter_type.__name__}), "
                f"got {getattr(self.population.parameter_type, '__name__', None)}."
            )
        if proposal is None and not self.population.differentiable_sample:
            raise ValueError(
                f"{type(self.population).__name__} does not draw samples that are "
                "differentiable in Lambda (differentiable_sample = False), so it "
                "needs a proposal."
            )
        if proposal is not None and (
            proposal.parameter_type is not measurement.data_type
            or proposal.data_type is not measurement.parameter_type
        ):
            raise TypeError(
                "Proposal types must mirror the measurement process: "
                "proposal.parameter_type is measurement.data_type and "
                "proposal.data_type is measurement.parameter_type."
            )

        # One fixed key: it drives either the proposal or the population.
        self.key = jax.random.key(int(seed))

    def population_draws(self, Lambda):
        """theta_ij ~ p(theta | Lambda) from the fixed key, axes (observation, draw)."""
        return self.population.sample(
            Lambda, key=self.key, N=(self.E, self.N), axis=(OBSERVATION, DRAW)
        )

    def proposal_draws(self, Lambda):
        """theta_ij ~ q_Lambda(theta | d_i) from the fixed key, axes (observation, draw)."""
        if self.proposal is None:
            raise ValueError("No proposal was given to this likelihood.")
        return self.proposal.sample(self.data, key=self.key, N=self.N, axis=DRAW, Lambda=Lambda)

    def log_likelihood_at(self, theta):
        """log L(d_i | theta_ij) for draws theta with axes (observation, draw)."""
        return self.measurement.logpdf(self.data, theta)

    def log_likelihood_draws(self, Lambda):
        """log L(d_i | theta_ij) at population draws."""
        return self.log_likelihood_at(self.population_draws(Lambda))

    def log_weights(self, Lambda):
        """
        Log importance weights with axes (observation, draw); Z_i is their mean.

        Default:
            no proposal : log L(d_i | theta_ij),                theta ~ p
            proposal    : log L + log p(theta | Lambda) - log q, theta ~ q

        Override in a subclass for a custom weight. Example: q draws masses
        from an event-informed q(m, z | d) and spins from the population's
        own p(s | m, z, Lambda); that conditional then cancels, leaving
        log L + log p(m, z | Lambda) - log q(m, z | d).
        """
        if self.proposal is None:
            return self.log_likelihood_draws(Lambda)
        theta = self.proposal_draws(Lambda)
        log_q = self.proposal.logpdf(theta, self.data, Lambda=Lambda)
        log_p = self.population.logpdf(theta, Lambda)
        return self.log_likelihood_at(theta) + log_p - log_q

    def _weight_grid(self, Lambda):
        log_w = self.log_weights(Lambda)
        if isinstance(log_w, NamedArray):
            missing = {OBSERVATION, DRAW} - set(log_w.axes)
            if missing or len(log_w.axes) != 2:
                raise ValueError(
                    f"log_weights must have the axes ({OBSERVATION}, {DRAW}), got {log_w.axes}"
                )
            return plain(log_w, (OBSERVATION, DRAW))
        log_w = jnp.asarray(log_w)
        if log_w.shape != (self.E, self.N):
            raise ValueError(f"log_weights must have shape ({self.E}, {self.N}), got {log_w.shape}")
        return log_w

    def event_logpdf_and_neff(self, Lambda):
        """``(log Z_i, effective sample size_i)``, each of shape (E,)."""
        log_w = self._weight_grid(Lambda)
        log_sum_w = jax.scipy.special.logsumexp(log_w, axis=-1)
        logp_events = log_sum_w - jnp.log(self.N)
        # N_eff = (sum w)^2 / sum w^2
        log_neff = 2 * log_sum_w - jax.scipy.special.logsumexp(2 * log_w, axis=-1)
        # An event with all zero weights has zero ESS.
        neff_events = jnp.where(jnp.isneginf(log_sum_w), 0.0, jnp.exp(log_neff))
        return logp_events, neff_events

    def event_logpdf(self, Lambda):
        """Log marginal likelihood for each observation, shape (E,)."""
        return self.event_logpdf_and_neff(Lambda)[0]

    def logpdf(self, Lambda):
        """Scalar population log likelihood expected by gravpop."""
        logp_events, neff_events = self.event_logpdf_and_neff(Lambda)
        # gravpop reads this dictionary after logpdf().
        self.diagnostics = {
            "N_eff_min": jnp.min(neff_events),
            "N_eff_mean": jnp.mean(neff_events),
            "N_eff_min_fraction": jnp.min(neff_events) / self.N,
        }
        return jnp.sum(logp_events)


class JointPopulationLikelihood:
    """
    log of prod_i L(d_i | theta_i) p(theta_i | Lambda), for joint sampling.

    gravpop passes one dict holding the hyperparameters and, under names
    ``prefix + field``, each field of the theta_i with batch shape (E,)
    (nested fields by dotted path, ``prefix + "masses.m1"``).
    Together with the hyperprior this is the joint posterior
    p(Lambda, {theta_i} | {d_i}).
    """

    def __init__(self, measurement, data, population, *, prefix="theta."):
        self.measurement = measurement
        self.population = population
        self.data = observations(data, measurement.data_type)
        self.parameter_type = measurement.parameter_type
        self.prefix = prefix
        self.field_names = list(self.parameter_type.flat_field_specs())

    def split(self, x):
        """``(Lambda dict, theta_i)`` from gravpop's variable dict."""
        Lambda = {k: v for k, v in x.items() if not k.startswith(self.prefix)}
        theta = self.parameter_type.from_dict(
            {k: x[self.prefix + k] for k in self.field_names}, batch_axes=(OBSERVATION,)
        )
        return Lambda, theta

    def logpdf(self, x):
        Lambda, theta = self.split(x)
        return (jnp.sum(plain(self.measurement.logpdf(self.data, theta)))
                + jnp.sum(plain(self.population.logpdf(theta, Lambda))))
