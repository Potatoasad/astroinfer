# Class definitions for the star population example on the landing page (docs/index.md). The page
# shows them piece by piece between the "# --- name" markers and runs the whole file in a hidden
# cell.
# --- imports
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.distributions import constraints

import astroinfer as ai
from astroinfer import MeasurementProcess, parameter, parameter_dataclass

jax.config.update("jax_enable_x64", True)
# --- theta
@parameter_dataclass(name="Star", latex=r"\theta")
class Star:
    log_L: float = parameter(name="Log luminosity",
                             latex=r"\log_{10}L")
    distance: float = parameter(name="Distance [kpc]", latex="r",
                                support=constraints.positive)
# --- data
@parameter_dataclass(name="Star observation", latex="d")
class StarObservation:
    log_flux: float = parameter(name="Measured log flux",
                                latex=r"\log_{10}\hat F")
    parallax: float = parameter(name="Measured parallax [mas]",
                                latex=r"\hat\varpi")
# --- population
@parameter_dataclass(name="Hyperparameters", latex=r"\Lambda")
class Hyper:
    mu_L: float = parameter(name="Mean log luminosity", latex=r"\mu_L")
    sigma_L: float = parameter(name="Spread of log luminosity",
                               latex=r"\sigma_L")


def star_population(L: Hyper):
    """The distribution of ONE star for ONE set of hyperparameters."""
    return Star.distribution(
        log_L=dist.TruncatedNormal(L.mu_L, L.sigma_L, low=-3.0, high=5.0),
        distance=dist.Uniform(0.5, 2.0),
    )


population = ai.conditional(star_population, input_type=Hyper,
                            output_type=Star)
# --- measurement
@dataclass
class Telescope(MeasurementProcess):
    sigma_log_flux: float = 0.2
    sigma_parallax: float = 0.3

    parameter_type = Star        # theta is a Star
    data_type = StarObservation  # d is a StarObservation

    def sample_single(self, theta: Star,
                      key: jax.Array) -> StarObservation:
        k_flux, k_parallax = jax.random.split(key)
        log_flux = theta.log_L - 2 * jnp.log10(theta.distance)
        parallax = 1 / theta.distance
        noise_flux = self.sigma_log_flux * jax.random.normal(k_flux)
        noise_parallax = self.sigma_parallax * jax.random.normal(k_parallax)
        return StarObservation(log_flux=log_flux + noise_flux,
                               parallax=parallax + noise_parallax)

    def logpdf_single(self, d: StarObservation,
                      theta: Star) -> jax.Array:
        log_flux = theta.log_L - 2 * jnp.log10(theta.distance)
        parallax = 1 / theta.distance
        flux_dist = dist.Normal(log_flux, self.sigma_log_flux)
        parallax_dist = dist.Normal(parallax, self.sigma_parallax)
        return (flux_dist.log_prob(d.log_flux)
                + parallax_dist.log_prob(d.parallax))
# --- end
