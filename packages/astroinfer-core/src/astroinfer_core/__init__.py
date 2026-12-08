"""astroinfer-core: named batches, typed parameters, probability laws, numerical
measures, integration, marginalization and Gaussian elimination.

Every function and method takes or describes ONE object; batches are named
axes, and the library maps single-object code over them."""
from .axes import AxisLayout, NamedArray, batched, batched_method, concatenate, map, stack, with_axes
from .parameters import ParameterSpec, Parameters, VectorLayout, parameter, parameter_dataclass
from .distributions import (
    ConditionalDistribution,
    Distribution,
    DistributionLike,
    as_distribution,
    conditional,
)
from .algebra import MixtureDistribution, mixture, product
from .iid import IIDConditionalDistribution, IIDDistribution, iid
from .measures import DiscreteMeasure, Measure
from .discretization import (
    DiscretizationRule,
    Importance,
    MonteCarlo,
    Quadrature,
    Sobol,
    Stratified,
    discretize,
)
from .integration import contract, integrate, log_contract, log_integrate
from .marginalization import (
    LogDensity,
    Marginal,
    MarginalizationRule,
    MixtureOverlap,
    log_density,
    log_overlap,
    marginalize,
)
from .display import ObjectDescription, RichDisplay

try:
    from .gaussian import (
        CholeskyCovariance,
        Covariance,
        DiagonalCovariance,
        Gaussian,
        GaussianFactor,
        GaussianQuadratic,
        LowRankCovariance,
    )
except ImportError:  # pragma: no cover - while gaussian.py is written
    pass

__all__ = [
    "AxisLayout", "NamedArray", "with_axes", "map", "batched", "batched_method", "stack",
    "concatenate",
    "ParameterSpec", "Parameters", "VectorLayout", "parameter", "parameter_dataclass",
    "Distribution", "ConditionalDistribution", "DistributionLike", "conditional",
    "as_distribution",
    "MixtureDistribution", "mixture", "product",
    "IIDDistribution", "IIDConditionalDistribution", "iid",
    "Measure", "DiscreteMeasure",
    "DiscretizationRule", "MonteCarlo", "Sobol", "Quadrature", "Importance", "Stratified",
    "discretize",
    "integrate", "log_integrate", "contract", "log_contract",
    "Marginal", "MarginalizationRule", "MixtureOverlap", "LogDensity", "log_density",
    "log_overlap", "marginalize",
    "Covariance", "DiagonalCovariance", "CholeskyCovariance", "LowRankCovariance", "Gaussian",
    "GaussianFactor", "GaussianQuadratic",
    "RichDisplay", "ObjectDescription",
]
