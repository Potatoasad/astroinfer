"""Conditional distributions over typed objects.

    schema      Schema: how a declared type maps onto call arguments
    base        ConditionalDistribution, BoundConditionalDistribution
    structured  StructuredDistribution and Parameters.distribution(...)
    adapters    NumPyro distributions as astroinfer distributions
    algebra     products, product measures and mixtures of distributions
    functional  conditional distributions from distribution-valued functions
"""
from .adapters import NumPyroDistribution, as_distribution
from .algebra import (
    MixtureDistribution,
    ProductDistribution,
    ProductMeasure,
    mixture,
    product,
)
from .base import (
    CAPABILITIES,
    BoundConditionalDistribution,
    CapabilityError,
    ConditionalDistribution,
    Distribution,
    Measure,
)
from .functional import DistributionFunction, conditional_distribution
from .schema import Schema
from .structured import StructuredDistribution, conditional, format_distribution

__all__ = [
    "CAPABILITIES",
    "CapabilityError",
    "Distribution",
    "Measure",
    "NumPyroDistribution",
    "ProductMeasure",
    "as_distribution",
    "DistributionFunction",
    "conditional_distribution",
    "BoundConditionalDistribution",
    "ConditionalDistribution",
    "MixtureDistribution",
    "ProductDistribution",
    "Schema",
    "StructuredDistribution",
    "conditional",
    "format_distribution",
    "mixture",
    "product",
]
