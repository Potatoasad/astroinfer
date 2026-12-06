"""Numerical measures, rules and integration: re-exported from ``astroinfer_core``."""
from astroinfer_core import (  # noqa: F401
    DiscreteMeasure,
    DiscretizationRule,
    Gaussian,
    GaussianFactor,
    GaussianQuadratic,
    Importance,
    LogDensity,
    Marginal,
    MarginalizationRule,
    MixtureOverlap,
    MonteCarlo,
    Quadrature,
    Sobol,
    Stratified,
    contract,
    discretize,
    integrate,
    log_contract,
    log_density,
    log_integrate,
    log_overlap,
    marginalize,
)
from ..distributions import numerical_product  # noqa: F401


def __getattr__(name):
    """The truncated-Gaussian classes moved to ``astroinfer_tgmm``."""
    if name in ("TruncatedGaussian", "TruncatedGaussianOverlap", "truncated_gaussian_product"):
        import astroinfer_tgmm

        return getattr(astroinfer_tgmm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
