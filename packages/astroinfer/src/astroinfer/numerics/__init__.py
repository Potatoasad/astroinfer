"""Numerical integration: discrete measures, rules and integration.

    measure     DiscreteMeasure: weighted physical points
    rules       DiscretizationRule and the built-in rules; SeedBank
    integrate   integrate and log_integrate
    marginal    MarginalizationRule, Marginal and marginalize
"""
from .integrate import integrate, log_integrate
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
