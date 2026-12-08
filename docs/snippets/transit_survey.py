# Definitions for the transit survey example on the landing page (docs/index.md). The page shows
# them piece by piece between the "# --- name" markers and runs the whole file in a hidden cell.
# --- imports
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm
from numpyro.distributions import constraints
from numpyro.infer import init_to_value

import astroinfer as ai
from astroinfer import MeasurementProcess, parameter, parameter_dataclass
from astroinfer.detection import ThresholdTrigger

jax.config.update("jax_enable_x64", True)
# --- theta
@parameter_dataclass(name="Star", latex=r"\star")
class Star:
    radius: float = parameter(name="Stellar radius [solar radii]", latex="R_\\star",
                              support=constraints.positive)
    noise: float = parameter(name="Photometric noise", latex=r"\sigma_\star",
                             support=constraints.positive)

@parameter_dataclass(name="Planet", latex="p")
class Planet:
    period: float = parameter(name="Orbital period [days]", latex="P",
                              support=constraints.positive)
    t0: float = parameter(name="Time of first transit [days]", latex="T_0",
                          support=constraints.positive)
    radius: float = parameter(name="Planet radius [Earth radii]", latex="R_p",
                              support=constraints.positive)

@parameter_dataclass(name="System", latex=r"\theta")
class System:
    star: Star
    planet: Planet
# --- hyper
@parameter_dataclass(name="Hyperparameters", latex=r"\Lambda")
class Hyper:
    mu_R: float = parameter(name="Mean planet radius", latex=r"\mu_R")
    sigma_R: float = parameter(name="Width of planet radii", latex=r"\sigma_R",
                               support=constraints.positive)
# --- population
@dataclass
class PlanetPopulation(ai.Distribution):
    """Planets with uniform periods, a first transit uniform within the first
    period, and truncated normal radii."""
    mu_R: float
    sigma_R: float

    output_type = Planet
    unit_dim = 3
    support = {"period": constraints.interval(1.0, 30.0),
               "radius": constraints.interval(0.5, 6.0)}

    def radius_law(self):
        return dist.TruncatedNormal(self.mu_R, self.sigma_R, low=0.5, high=6.0)

    def from_unit_single(self, u: jax.Array) -> Planet:
        period = 1.0 + 29.0 * u[0]               # uniform in [1, 30] days
        return Planet(period=period, t0=period * u[1],
                      radius=self.radius_law().icdf(u[2]))

    def sample_single(self, key: jax.Array) -> Planet:
        return self.from_unit_single(jax.random.uniform(key, (3,)))

    def logpdf_single(self, planet: Planet) -> jax.Array:
        return (dist.Uniform(1.0, 30.0).log_prob(planet.period)
                + dist.Uniform(0.0, planet.period).log_prob(planet.t0)
                + self.radius_law().log_prob(planet.radius))


def system_population(L: Hyper):
    """The distribution of ONE system for ONE set of hyperparameters."""
    return System.distribution(
        star=Star.distribution(
            radius=1.0,                              # fixed: Sun-like stars
            noise=dist.Uniform(2e-4, 1e-3),
        ),
        planet=PlanetPopulation(L.mu_R, L.sigma_R),
    )


population = ai.conditional(system_population, input_type=Hyper,
                            output_type=System)
# --- data
@parameter_dataclass(name="Detection", latex="d")
class Detection:
    snr: float = parameter(name="Transit SNR", latex=r"\hat\rho")
    period: float = parameter(name="Measured period [days]", latex=r"\hat P")
    t0: float = parameter(name="Measured first transit [days]", latex=r"\hat T_0")
    noise: float = parameter(name="Measured noise", latex=r"\hat\sigma_\star")
# --- measurement
@dataclass
class TransitSurvey(MeasurementProcess):
    days: float = 90.0         # length of the survey
    cadence: float = 1 / 48    # one exposure every 30 minutes
    duration: float = 0.2      # transit duration [days]

    parameter_type = System    # theta is a System
    data_type = Detection      # d is a Detection

    def snr(self, system: System) -> jax.Array:
        """Expected SNR of all transits: depth over the noise of the mean in-transit flux."""
        depth = (0.009158 * system.planet.radius / system.star.radius) ** 2
        n_in = self.days / system.planet.period * self.duration / self.cadence
        return depth * jnp.sqrt(n_in) / system.star.noise

    def _errors(self, system):
        return (1.0, 1e-3 * system.planet.period, 0.01, 0.05 * system.star.noise)

    def sample_single(self, system: System, key: jax.Array) -> Detection:
        mean = (self.snr(system), system.planet.period, system.planet.t0,
                system.star.noise)
        eps = jax.random.normal(key, (4,))
        return Detection(*(m + s * e for m, s, e in
                           zip(mean, self._errors(system), eps)))

    def logpdf_single(self, d: Detection, system: System) -> jax.Array:
        mean = (self.snr(system), system.planet.period, system.planet.t0,
                system.star.noise)
        values = (d.snr, d.period, d.t0, d.noise)
        return sum(dist.Normal(m, s).log_prob(v) for m, s, v in
                   zip(mean, self._errors(system), values))
# --- trigger
trigger = ThresholdTrigger(7.0, statistic="snr")
# --- model
hyperprior = Hyper.distribution(mu_R=dist.Uniform(0.5, 5.0),
                                sigma_R=dist.Uniform(0.1, 3.0))


def log_p_det(system):
    """Given ONE system, the log probability that the survey detects it."""
    return log_ndtr(TransitSurvey().snr(system) - trigger.threshold)


def survey_model(data, survey, selection=False):
    L = ai.sample("Lambda", hyperprior)
    with numpyro.plate("planet", data.batch_shape[0]):
        system = ai.sample("system", population, L)
        ai.sample("d", survey, system, obs=data)
    if selection:
        # log alpha(Lambda), integrated over the population at fixed Sobol points
        log_alpha = ai.log_integrate(log_p_det, over=population.condition(L),
                                     rule=ai.Sobol(N=4096), key=5)
        ai.factor("selection", -data.batch_shape[0] * log_alpha)
# --- end
