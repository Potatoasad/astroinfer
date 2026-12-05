"""NumPyro distributions as astroinfer distributions.

``as_distribution(d)`` wraps a NumPyro distribution so that it can be a
mixture component, a product factor or an outer measure. The wrapped
distribution describes ONE value: any batch dimensions of the NumPyro
distribution belong to that value, and ``logpdf_single`` sums the log
density over them, as ``.to_event()`` would.

Transport (``from_unit_single``) is available when NumPyro gives an inverse
CDF for a univariate distribution (``Normal``, ``Uniform``, ...), for an
``Independent`` wrapper of one, and for a ``MultivariateNormal``. Other
distributions support sampling and density evaluation only.
"""
from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.scipy.special import ndtri

from .base import ConditionalDistribution, Distribution


def _has_icdf(d):
    return type(d).icdf is not dist.Distribution.icdf


def _transport_kind(d):
    """``"icdf"``, ``"independent"``, ``"mvn"`` or None."""
    if isinstance(d, dist.MultivariateNormal) and not d.batch_shape:
        return "mvn"
    if isinstance(d, dist.Independent) and not d.base_dist.event_shape and _has_icdf(d.base_dist):
        return "independent"
    if not d.event_shape and _has_icdf(d):
        return "icdf"
    return None


@dataclass(eq=False)
class NumPyroDistribution(Distribution):
    """
    ONE value drawn from a NumPyro distribution.

    distribution:
        The NumPyro distribution. Its batch and event dimensions together
        are the shape of ONE value.
    """

    _category = "NumPyro distribution"

    distribution: Any = None
    data_type = Any

    def sample_single(self, key):
        """Given ONE key, return ONE draw."""
        return self.distribution.sample(key)

    def logpdf_single(self, value):
        """Given ONE value, return its log density, summed over its dimensions."""
        return jnp.sum(self.distribution.log_prob(value))

    @property
    def unit_dim(self):
        d = self.distribution
        kind = _transport_kind(d)
        if kind == "mvn":
            return d.event_shape[-1]
        if kind == "independent":
            return max(1, prod(d.base_dist.batch_shape))
        if kind == "icdf":
            return max(1, prod(d.batch_shape))
        return None

    def from_unit_single(self, u):
        """Given ONE point of the unit hypercube, return ONE value."""
        d = self.distribution
        kind = _transport_kind(d)
        if kind == "mvn":
            return d.loc + d.scale_tril @ ndtri(u)
        if kind == "independent":
            base = d.base_dist
            return base.icdf(jnp.reshape(u, base.batch_shape))
        return d.icdf(jnp.reshape(u, d.batch_shape))

    def _own_capabilities(self):
        caps = {"sample", "logpdf"}
        if _transport_kind(self.distribution) is not None:
            caps.add("transport")
        return caps

    def _capability_reason(self, capability):
        if capability == "transport":
            return "has no inverse CDF in NumPyro, so it has no transport."
        return None

    def _display_title(self):
        return type(self.distribution).__name__


def as_distribution(d, what="value"):
    """``d`` as an astroinfer distribution: NumPyro distributions are wrapped."""
    if isinstance(d, ConditionalDistribution):
        return d
    if isinstance(d, dist.Distribution):
        return NumPyroDistribution(distribution=d)
    raise TypeError(
        f"{what} must be a distribution (astroinfer or NumPyro), got {type(d).__name__}"
    )
