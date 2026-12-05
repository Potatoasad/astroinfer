"""Numerical integration: discrete measures, rules and integration.

    measure     DiscreteMeasure: weighted physical points
    rules       DiscretizationRule and the built-in rules; SeedBank
    integrate   integrate and log_integrate
    marginal    MarginalizationRule, Marginal, marginalize, overlaps
    gaussian    Gaussian, gaussian_affine, TruncatedGaussian
    contract    contract and log_contract over named axes
"""
from .contract import contract, log_contract
from .gaussian import (
    Gaussian,
    GaussianAffine,
    TruncatedGaussian,
    gaussian_affine,
    truncated_gaussian_product,
)
from .integrate import integrate, log_integrate
from .marginal import (
    GaussianQuadratic,
    LogDensity,
    Marginal,
    MarginalizationRule,
    MixtureOverlap,
    TruncatedGaussianOverlap,
    log_density,
    log_overlap,
    marginalize,
)
from .measure import DiscreteMeasure
from .rules import (
    DiscretizationRule,
    Importance,
    MonteCarlo,
    Quadrature,
    SeedBank,
    Sobol,
    Stratified,
    discretize,
    numerical_product,
)

__all__ = [
    "Gaussian",
    "GaussianAffine",
    "GaussianQuadratic",
    "LogDensity",
    "Marginal",
    "MarginalizationRule",
    "MixtureOverlap",
    "TruncatedGaussian",
    "TruncatedGaussianOverlap",
    "contract",
    "gaussian_affine",
    "log_contract",
    "log_density",
    "log_overlap",
    "marginalize",
    "truncated_gaussian_product",
    "DiscreteMeasure",
    "DiscretizationRule",
    "Importance",
    "MonteCarlo",
    "Quadrature",
    "SeedBank",
    "Sobol",
    "Stratified",
    "discretize",
    "integrate",
    "log_integrate",
    "numerical_product",
]
