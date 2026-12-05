"""Conditional distributions from distribution-valued functions.

    def population(L: Hyper) -> Distribution[Binary]:
        '''Given ONE hyperparameter configuration, return ONE distribution.'''
        ...

    p = ai.conditional_distribution(population, given=Hyper, returns=Binary)

The adapter's single methods call the function for ONE set of conditions and
use the sampling and density of the distribution it returns, so the user does
not write them again. The returned distribution may be an astroinfer
distribution with no free conditions (including a fully bound one) or a
NumPyro distribution.

The function is static configuration of the adapter: it should not capture
batched, event-specific arrays. Pass such values as conditions instead, so
that they are batched and aligned like any other input.
"""
from dataclasses import dataclass
from typing import Any, Callable

from numpyro.distributions import Distribution as NumPyroDistribution

from .base import ConditionalDistribution, call_sample_single
from .schema import Schema


def sample_one(d, key):
    """ONE draw from a distribution with no free conditions."""
    if isinstance(d, NumPyroDistribution):
        return d.sample(key)
    if isinstance(d, ConditionalDistribution):
        schema = d._condition_schema()
        if schema.kind != "none":
            raise TypeError(
                f"The returned {type(d).__name__} still has free conditions "
                f"{schema.labels()}; bind them with .condition(...)"
            )
        return call_sample_single(d.sample_single, schema, (), key)
    raise TypeError(
        f"Expected a distribution, got {type(d).__name__}"
    )


def logpdf_one(d, value):
    """ONE log density from a distribution with no free conditions."""
    if isinstance(d, NumPyroDistribution):
        return d.log_prob(value)
    if isinstance(d, ConditionalDistribution):
        if d._condition_schema().kind != "none":
            raise TypeError(
                f"The returned {type(d).__name__} still has free conditions; "
                "bind them with .condition(...)"
            )
        return d.logpdf_single(value)
    raise TypeError(f"Expected a distribution, got {type(value).__name__}")


@dataclass(eq=False)
class DistributionFunction(ConditionalDistribution):
    """
    p(x | c) given by a function that returns ONE distribution for ONE c.

    fn:
        ``fn(*conditions) -> distribution``, called with the conditions as
        the condition schema gives them (keywords for a mapping).
    parameter_type, data_type:
        The condition and output types; the output is one type.
    """

    _category = "Distribution-valued function"

    fn: Callable = None
    parameter_type: Any = None
    data_type: Any = None

    def __post_init__(self):
        if not callable(self.fn):
            raise TypeError("conditional_distribution needs a callable")
        if Schema.from_type(self.data_type).kind not in ("single", "none"):
            raise TypeError("returns must be one type")

    def distribution_at(self, *args, **kwargs):
        """The distribution the function returns for ONE set of conditions."""
        return self.fn(*args, **kwargs)

    def sample_single(self, *args, key, **kwargs):
        """Given ONE set of conditions and ONE key, return ONE draw."""
        return sample_one(self.fn(*args, **kwargs), key)

    def logpdf_single(self, value, *args, **kwargs):
        """Given ONE value and ONE set of conditions, return ONE log density."""
        return logpdf_one(self.fn(*args, **kwargs), value)

    def _display_title(self):
        return getattr(self.fn, "__name__", "DistributionFunction")

    def _display_config(self):
        doc = (getattr(self.fn, "__doc__", None) or "").strip()
        return {"Function": getattr(self.fn, "__qualname__", repr(self.fn)),
                **({"Docstring": doc} if doc else {})}


def conditional_distribution(fn, *, given=None, returns=None):
    """
    A conditional distribution from a function returning ONE distribution.

    ``given`` is the condition type (a type, tuple or mapping, as for any
    ``ConditionalDistribution``) and ``returns`` the output type. Sampling
    and density come from the returned distribution.
    """
    return DistributionFunction(fn=fn, parameter_type=given, data_type=returns)
