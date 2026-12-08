"""astroinfer: typed forward models and hierarchical inference in JAX.

Layout (each layer only imports the ones above it):

    display       HTML / LaTeX rendering for notebooks (RichDisplay)
    axes          named batch axes: AxisLayout, NamedArray, alignment, map
    parameters    @parameter_dataclass: batched JAX pytrees for theta and d
    latent        LatentSpace: per-field bijections to the real line
    distributions ConditionalDistribution: p(x | c) from unbatched sample/logpdf
    posterior     PosteriorData: posterior draws + sample stats + metadata
    generative    differentiable population models p(theta | Lambda)
    population    PopulationModel: the ConditionalDistribution p(theta | Lambda)
    inference     likelihoods and gravpop-backed PE / population sampling
    modeling      sample / factor / infer: typed distributions inside NumPyro models
    marginal      integrating values out in closed form: families and pair rules
    measurement   MeasurementProcess: the ConditionalDistribution L(d | theta)
    representations  Fit/Fitter protocol, registry, the built-in raw representation
    catalog       Catalog of per-event posteriors and their representations
    detection     detection triggers P(detected | d) and injection tables
    plotting      corner_plot of parameter objects (needs matplotlib)
    numerics      DiscreteMeasure, discretization rules, integrate, log_integrate
"""
import astroinfer_core as core  # noqa: F401
from astroinfer_core import (  # noqa: F401
    AxisLayout,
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
    NamedArray,
    ParameterSpec,
    Parameters,
    Quadrature,
    Sobol,
    Stratified,
    VectorLayout,
    batched,
    batched_method,
    concatenate,
    contract,
    discretize,
    integrate,
    log_contract,
    log_density,
    log_integrate,
    log_overlap,
    map,
    marginalize,
    parameter,
    parameter_dataclass,
    stack,
    with_axes,
)
from astroinfer_core.gaussian import (  # noqa: F401
    CholeskyCovariance,
    Covariance,
    DiagonalCovariance,
    LowRankCovariance,
)
from .axes import Axis, AxisError
from .display import RichDisplay
from .distributions import (
    BoundConditionalDistribution,
    CapabilityError,
    ConditionalDistribution,
    Distribution,
    IIDConditionalDistribution,
    IIDDistribution,
    Measure,
    MixtureDistribution,
    ProductDistribution,
    ProductMeasure,
    StructuredDistribution,
    as_distribution,
    conditional,
    iid,
    mixture,
    numerical_product,
    product,
)
from .parameters import coerce

from . import detection
from . import generative
from . import marginal
from . import representations
from .catalog import Catalog
from .latent import LatentSpace
from .inference import (
    FixedDataLikelihood,
    JointPopulationLikelihood,
    PopulationLikelihood,
    joint_population_inference,
    parameter_estimation,
    population_inference,
    run_sampler,
)
from .measurement import MeasurementProcess, Proposal
from .modeling import factor, infer, reconstruct, sample
from .plotting import corner_plot
from .population import PopulationModel
from .posterior import PosteriorData
from .representations import BaseFit, BaseFitter, RawFit, RawSamples, register
from .graph import Graph, model_graph

__all__ = [
    "Axis",
    "AxisError",
    "AxisLayout",
    "NamedArray",
    "concatenate",
    "map",
    "stack",
    "with_axes",
    "corner_plot",
    "factor",
    "infer",
    "reconstruct",
    "sample",
    "CapabilityError",
    "Gaussian",
    "Graph",
    "model_graph",
    "GaussianFactor",
    "VectorLayout",
    "batched",
    "numerical_product",
    "Covariance",
    "DiagonalCovariance",
    "CholeskyCovariance",
    "LowRankCovariance",
    "GaussianQuadratic",
    "LogDensity",
    "Marginal",
    "MarginalizationRule",
    "MixtureOverlap",
    "contract",
    "log_contract",
    "log_density",
    "log_overlap",
    "marginalize",
    "DiscreteMeasure",
    "DiscretizationRule",
    "Importance",
    "MonteCarlo",
    "Quadrature",
    "Sobol",
    "Stratified",
    "discretize",
    "integrate",
    "log_integrate",
    "Distribution",
    "Measure",
    "IIDConditionalDistribution",
    "IIDDistribution",
    "MixtureDistribution",
    "ProductDistribution",
    "ProductMeasure",
    "as_distribution",
    "StructuredDistribution",
    "conditional",
    "iid",
    "mixture",
    "product",
    "BoundConditionalDistribution",
    "Catalog",
    "ConditionalDistribution",
    "FixedDataLikelihood",
    "JointPopulationLikelihood",
    "LatentSpace",
    "MeasurementProcess",
    "ParameterSpec",
    "Parameters",
    "PopulationLikelihood",
    "PopulationModel",
    "PosteriorData",
    "Proposal",
    "BaseFit",
    "BaseFitter",
    "RawFit",
    "RawSamples",
    "RichDisplay",
    "batched_method",
    "coerce",
    "detection",
    "generative",
    "joint_population_inference",
    "parameter",
    "parameter_dataclass",
    "parameter_estimation",
    "register",
    "representations",
    "population_inference",
    "run_sampler",
]
