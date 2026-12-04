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
from . import detection, generative, marginal, representations
from .axes import Axis, AxisError, AxisLayout, NamedArray, concatenate, map, stack, with_axes
from .catalog import Catalog
from .display import RichDisplay
from .graph import Graph, model_graph
from .distributions import (
    BoundConditionalDistribution,
    CapabilityError,
    ConditionalDistribution,
    Distribution,
    Measure,
    MixtureDistribution,
    ProductDistribution,
    ProductMeasure,
    as_distribution,
    StructuredDistribution,
    conditional,
    conditional_distribution,
    mixture,
    product,
)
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
from .parameters import (
    Parameters,
    ParameterSpec,
    batched_method,
    coerce,
    parameter,
    parameter_dataclass,
)
from .numerics import (
    Gaussian,
    GaussianQuadratic,
    LogDensity,
    Marginal,
    MarginalizationRule,
    MixtureOverlap,
    contract,
    gaussian_affine,
    log_contract,
    log_density,
    log_overlap,
    marginalize,
    DiscreteMeasure,
    DiscretizationRule,
    Importance,
    MonteCarlo,
    Quadrature,
    SeedBank,
    Sobol,
    Stratified,
    discretize,
    integrate,
    log_integrate,
)
from .plotting import corner_plot
from .population import PopulationModel
from .posterior import PosteriorData
from .representations import BaseFit, BaseFitter, RawFit, RawSamples, register

__all__ = [
    "Axis",
    "AxisError",
    "AxisLayout",
    "NamedArray",
    "concatenate",
    "map",
    "stack",
    "with_axes",
    "Graph",
    "corner_plot",
    "model_graph",
    "factor",
    "infer",
    "reconstruct",
    "sample",
    "CapabilityError",
    "Gaussian",
    "GaussianQuadratic",
    "LogDensity",
    "Marginal",
    "MarginalizationRule",
    "MixtureOverlap",
    "contract",
    "gaussian_affine",
    "log_contract",
    "log_density",
    "log_overlap",
    "marginalize",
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
    "Distribution",
    "Measure",
    "MixtureDistribution",
    "ProductDistribution",
    "ProductMeasure",
    "as_distribution",
    "StructuredDistribution",
    "conditional",
    "conditional_distribution",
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
