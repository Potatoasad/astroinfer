"""The measurement model L(d | theta).

Users subclass ``MeasurementProcess`` and write the physics for ONE object:
``sample_single(theta, key)`` and ``logpdf_single(d, theta)``. It is a core
``ConditionalDistribution`` with input ``parameter_type`` (theta) and output
``data_type`` (d), so batching over named axes, keys and ``.condition`` come
from ``astroinfer_core``. This module adds parameter estimation, population
inference and posterior predictive checks as convenience methods
(implemented in :mod:`astroinfer.inference`).
"""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import numpy as np
import pandas as pd
from astroinfer_core._random import as_key

from .axes import NamedArray, free_name, map
from .display import kv_table, math_block, method_row
from .distributions import ConditionalDistribution
from .parameters import Parameters
from .parameters import coerce as _core_coerce

# ============================================================
# Shared helpers of the scientific laws (measurement, proposal, population)
# ============================================================

def resolve_key(key):
    """A key for core sampling: int seeds and JAX keys pass through, a NumPy
    ``Generator`` gives one integer seed. ``None`` is an error."""
    if key is None:
        raise TypeError(
            "sample needs an explicit key: pass key=0 (an int seed) or a jax.random.key"
        )
    if isinstance(key, np.random.Generator):
        return jax.random.key(int(key.integers(0, 2**31)))
    return key


def coerce(value, cls):
    """``value`` as a ``cls``. Mappings and DataFrames keep only the columns
    that are fields of ``cls`` (dotted paths for nested fields)."""
    if cls is None or isinstance(value, cls):
        return value
    if isinstance(value, pd.DataFrame) or (
        isinstance(value, Mapping) and isinstance(cls, type) and issubclass(cls, Parameters)
    ):
        heads = set(cls.field_specs())
        keys = value.columns if isinstance(value, pd.DataFrame) else value.keys()
        kept = {k: value[k] for k in keys if str(k).split(".")[0] in heads}
        if isinstance(value, pd.DataFrame):
            kept = {k: v.to_numpy() for k, v in kept.items()}
        return cls.from_dict(kept)
    return _core_coerce(value, cls)


def draw_axes(N, axis, taken):
    """``(sizes, names)`` of new draw axes: ``N`` is None, an int or a tuple."""
    if N is None:
        if axis is not None:
            raise TypeError("axis= needs N")
        return (), ()
    sizes = (int(N),) if np.ndim(N) == 0 else tuple(int(n) for n in N)
    if any(n < 0 for n in sizes):
        raise ValueError(f"N must be nonnegative, got {N}")
    if axis is None:
        names, used = [], set(taken)
        for _ in sizes:
            names.append(free_name("draw", used))
            used.add(names[-1])
        names = tuple(names)
    else:
        names = (axis,) if isinstance(axis, str) else tuple(axis)
    if len(names) != len(sizes):
        raise ValueError(f"{len(sizes)} draw axes {sizes} need {len(sizes)} names, got {names}")
    clash = set(names) & set(taken)
    if clash:
        raise ValueError(f"The new axes {sorted(clash)} already exist")
    return sizes, names


def plain(x, order=()):
    """A NamedArray as its plain array, with the axes in ``order`` first."""
    if not isinstance(x, NamedArray):
        return x
    first = [a for a in order if a in x.axes]
    axes = tuple(first) + tuple(a for a in x.axes if a not in first)
    return (x.transpose(*axes) if axes != x.axes else x).values


def _type_tex(t, default):
    return getattr(t, "_latex", None) or default


class _ScienceDisplay:
    """The notebook display shared by measurements, proposals and populations:
    a density in the summary line, then Model, Methods and Configuration.

    Subclasses may set ``display_name`` and override ``_display_equations``,
    ``_display_config``, ``_display_density`` and ``_display_methods``.
    """

    density_latex = "p"
    _output_symbol = "x"
    _condition_symbol = r"\theta"

    def _display_tex(self):
        """``(condition LaTeX, output LaTeX)``."""
        return (_type_tex(self.input_type, self._condition_symbol),
                _type_tex(self.output_type, self._output_symbol))

    def _display_equations(self) -> list[str]:
        return []

    def _display_model(self) -> str:
        eqs = self._display_equations()
        return math_block(eqs) if eqs else ""

    def _display_config(self) -> dict:
        return {}

    def _display_density(self, cond_tex, out_tex) -> str:
        return self.density_latex + r"\!\left(" + out_tex + r"\mid " + cond_tex + r"\right)"

    def _display_methods(self, cond_tex, out_tex) -> list[tuple[str, str, str]]:
        return [
            (".sample", rf"({cond_tex})\longrightarrow {out_tex}", "Draw samples"),
            (".logpdf", rf"({out_tex},\,{cond_tex})\longrightarrow \mathrm{{jax.Array}}",
             "Compute the log density"),
            (".condition", rf"({cond_tex})\longrightarrow "
             + self.density_latex + rf"\!\left({out_tex}\right)", "Fix the condition"),
        ]

    def _display_title(self) -> str:
        return getattr(self, "display_name", type(self).__name__)

    def _display_math(self) -> str:
        return self._display_density(*self._display_tex())

    def _display_body(self) -> str:
        cond_tex, out_tex = self._display_tex()
        parts = []
        model = self._display_model()
        if model:
            parts.append('<div style="font-weight:600;margin-bottom:0.35em">Model</div>' + model)
        parts.append('<div style="font-weight:600;margin:0.5em 0 0.35em 0">Methods</div>')
        parts.extend(method_row(*row) for row in self._display_methods(cond_tex, out_tex))
        config = self._display_config()
        if config:
            parts.append(
                '<div style="border-top:1px solid #8884;padding-top:0.45em;margin-top:0.5em">'
                "<strong>Configuration</strong></div>" + kv_table(config)
            )
        return "".join(parts)


def _alias_types(cls, input_name, output_name):
    """Let a subclass declare core's ``input_type``/``output_type`` instead
    of the user-facing names."""
    if "input_type" in cls.__dict__ and input_name not in cls.__dict__:
        setattr(cls, input_name, cls.__dict__["input_type"])
    if "output_type" in cls.__dict__ and output_name not in cls.__dict__:
        setattr(cls, output_name, cls.__dict__["output_type"])


# ============================================================
# MeasurementProcess
# ============================================================

@dataclass(eq=False)
class MeasurementProcess(_ScienceDisplay, ConditionalDistribution):
    """
    Measurement model L(d | theta) for ONE object.

    Subclasses define:
        parameter_type                  the input theta (core: input_type)
        data_type                       the output d (core: output_type)
        sample_single(theta, key)       -> one d ~ L(. | theta)
        logpdf_single(d, theta)         -> log L(d | theta), a scalar

    Optionally:
        derived_parameters_single(theta) -> dict of quantities of one theta

    Batched ``sample(theta, key, N=, axis=)`` and ``logpdf(d, theta)`` map
    over the named batch axes of their arguments: matching names pair,
    different names form every combination.
    """

    _category = "Measurement process"
    _contract_methods = ("sample_single", "logpdf_single", "from_unit_single",
                         "derived_parameters_single")

    parameter_type: ClassVar[Any] = None
    data_type: ClassVar[Any] = None
    parameters: ClassVar[tuple] = ()

    density_latex = r"\mathcal{L}"
    _output_symbol = "d"
    _condition_symbol = r"\theta"

    sampler_kwargs: ClassVar[dict[str, Any]] = {
        "num_warmup": 500,
        "num_samples": 8_000,
        "summary": False,
    }

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _alias_types(cls, "parameter_type", "data_type")

    @property
    def input_type(self):
        return self.parameter_type

    @property
    def output_type(self):
        return self.data_type

    # ========================================================
    # Parameter metadata and conversion
    # ========================================================

    @property
    def parameter_names(self):
        """Field names of theta, dotted paths for nested fields."""
        if self.parameters:
            return tuple(self.parameters)
        if self.parameter_type is None:
            return ()
        return tuple(self.parameter_type.flat_field_specs())

    # ========================================================
    # Batched API
    # ========================================================

    def sample(self, theta, key=None, *, N=None, axis=None):
        """
        Observations d ~ L(d | theta), one per theta (``N=None``) or ``N``
        per theta along a new axis ``axis`` (default ``draw``) after theta's
        batch axes. ``key`` is required: an int seed, a JAX key or a NumPy
        ``Generator``. Dicts and DataFrames are converted to ``parameter_type``.
        """
        theta = coerce(theta, self.parameter_type)
        return super().sample(theta, key=resolve_key(key), N=N, axis=axis)

    def logpdf(self, d, theta):
        """log L(d | theta), aligned by axis name."""
        return super().logpdf(coerce(d, self.data_type), coerce(theta, self.parameter_type))

    def condition(self, theta):
        """The law of d at ``theta`` (batched over theta's axes)."""
        return super().condition(coerce(theta, self.parameter_type))

    def derived_parameters_single(self, theta):
        """Quantities of one theta; none by default."""
        return {}

    def derived_parameters(self, theta):
        """``derived_parameters_single`` mapped over theta's batch axes."""
        if type(self).derived_parameters_single is MeasurementProcess.derived_parameters_single:
            return {}
        theta = coerce(theta, self.parameter_type)
        return map(lambda m, t: m.derived_parameters_single(t), self, theta)

    # ========================================================
    # Truths, injections and derived parameters (DataFrames)
    # ========================================================

    def check(self, df):
        """``df`` as a DataFrame, checked to hold every parameter."""
        out = pd.DataFrame(df).reset_index(drop=True).copy()
        missing = [k for k in self.parameter_names if k not in out.columns]
        if missing:
            raise KeyError(f"Missing parameters {missing}")
        return out

    def theta(self, df):
        """``{parameter: float64 array}`` from the columns of ``df``."""
        df = pd.DataFrame(df)
        return {k: df[k].to_numpy(dtype=np.float64) for k in self.parameter_names}

    def with_derived(self, df):
        """``df`` with the derived parameters added as columns."""
        out = pd.DataFrame(df).copy()
        theta = {
            k: out[k].to_numpy(dtype=np.float64)
            for k in self.parameter_names if k in out.columns
        }
        if self.parameter_type is not None and len(theta) == len(self.parameter_names):
            theta = self.parameter_type.from_dict(theta)
        for k, v in self.derived_parameters(theta).items():
            if k not in out.columns:
                out[k] = np.asarray(v, dtype=np.float64)
        return out

    # ========================================================
    # Inference (see astroinfer.inference)
    # ========================================================

    def PE(self, d, pe_priors, seed=None, *, as_posterior=False, **sampler_kwargs):
        """Posterior samples of theta given one observation d.

        See :func:`astroinfer.inference.parameter_estimation`.
        """
        from .inference.sampling import parameter_estimation

        return parameter_estimation(self, d, pe_priors, seed,
                                    as_posterior=as_posterior, **sampler_kwargs)

    def population_inference(self, data, pop_model, pop_priors, **kwargs):
        """Infer population hyperparameters Lambda from a batch of observations.

        See :func:`astroinfer.inference.population_inference`.
        """
        from .inference.sampling import population_inference

        return population_inference(self, data, pop_model, pop_priors, **kwargs)

    def joint_population_inference(self, data, pop_model, pop_priors, **kwargs):
        """Sample Lambda and every observation's theta_i together.

        See :func:`astroinfer.inference.joint_population_inference`.
        """
        from .inference.sampling import joint_population_inference

        return joint_population_inference(self, data, pop_model, pop_priors, **kwargs)

    def posterior_predictive(self, posterior, *, draws=None, key=None):
        """
        Replicated data d_rep ~ L(d | theta), one per posterior draw.

        Uses ``posterior.local`` (the theta_i of a joint population
        posterior) when present, otherwise ``posterior.theta``; either must
        be this measurement's ``parameter_type``.

        draws:
            None: every draw; the result keeps the posterior's sample axes
            (and the observation axis of ``local``). An int: that many draws
            picked at random without replacement after stacking the sample
            axes.
        """
        theta = posterior.local if posterior.local is not None else posterior.theta
        if type(theta) is not self.parameter_type:
            raise TypeError(
                f"The posterior holds {type(theta).__name__}, but this "
                f"measurement takes {getattr(self.parameter_type, '__name__', None)}."
            )
        rng = as_key(resolve_key(key))
        if draws is not None:
            pick, rng = jax.random.split(rng)
            flat = posterior.stack_samples()
            n = flat.batch_shape[0]
            if not 0 < int(draws) <= n:
                raise ValueError(f"draws must be between 1 and {n}")
            idx = np.asarray(jax.random.choice(pick, n, (int(draws),), replace=False))
            theta = flat.local if flat.local is not None else flat.theta
            theta = theta.isel(**{theta.batch_axes[0]: idx})
        return self.sample(theta, rng)

    # ========================================================
    # Display
    # ========================================================

    def _display_methods(self, theta_tex, data_tex):
        return [
            (".sample", rf"({theta_tex})\longrightarrow {data_tex}",
             "Generate one or more noisy observations"),
            (".logpdf", (rf"({data_tex},\,{theta_tex})"
                         r"\longrightarrow \mathrm{float}\;|\;\mathrm{jax.Array}"),
             "Compute log likelihood"),
            (".condition", rf"({theta_tex})\longrightarrow \mathcal{{L}}\!\left({data_tex}\right)",
             "Fix theta"),
            (".PE", (rf"({data_tex},\,\pi_{{\mathrm{{PE}}}})"
                     r"\longrightarrow \mathrm{DataFrame}\;|\;\mathrm{PosteriorData}"),
             "Infer posterior samples of the physical parameters"),
            (".posterior_predictive", rf"(\mathrm{{PosteriorData}})\longrightarrow {data_tex}",
             "Replicate data from posterior draws"),
        ]


# ============================================================
# Proposal
# ============================================================

@dataclass(eq=False)
class Proposal(_ScienceDisplay, ConditionalDistribution):
    """
    Importance-sampling proposal q_Lambda(theta | d) for ONE event: a
    measurement process run backwards.

    The roles of the two types swap relative to the measurement process it
    serves:

        parameter_type = the measurement's data_type        (what q reads, d)
        data_type      = the measurement's parameter_type   (what q draws, theta)

    Subclasses define:
        sample_single(d, key, Lambda)       -> one theta ~ q_Lambda(. | d)
        logpdf_single(theta, d, Lambda)     -> log q_Lambda(theta | d)

    Lambda, the population hyperparameters, is shared by every element; a
    Lambda-independent proposal ignores it. ``at(Lambda)`` is the core
    conditional law q_Lambda(theta | d).

    For common random numbers across Lambda, ``sample_single`` must be a
    smooth function of (key, Lambda): location-scale transforms or inverse
    CDFs of uniforms, not rejection sampling.
    """

    _category = "Proposal"
    parameter_type: ClassVar[Any] = None
    data_type: ClassVar[Any] = None

    density_latex = r"q_{\Lambda}"
    _output_symbol = r"\theta"
    _condition_symbol = "d"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _alias_types(cls, "parameter_type", "data_type")

    @property
    def input_type(self):
        return self.parameter_type

    @property
    def output_type(self):
        return self.data_type

    def sample_single(self, d, key, Lambda=None):
        raise NotImplementedError(f"{type(self).__name__} does not implement sample_single")

    def logpdf_single(self, theta, d, Lambda=None):
        raise NotImplementedError(f"{type(self).__name__} does not implement logpdf_single")

    def at(self, Lambda):
        """q_Lambda(theta | d) at fixed ``Lambda``, a core conditional law of d."""
        return _ProposalAt(self, Lambda)

    def sample(self, d, key=None, *, N=None, axis=None, Lambda=None):
        """theta ~ q_Lambda(theta | d): one per d, or ``N`` per d along ``axis``."""
        d = coerce(d, self.parameter_type)
        return self.at(Lambda).sample(d, key=resolve_key(key), N=N, axis=axis)

    def logpdf(self, theta, d, *, Lambda=None):
        """log q_Lambda(theta | d), aligned by axis name."""
        return self.at(Lambda).logpdf(coerce(theta, self.data_type),
                                      coerce(d, self.parameter_type))

    def condition(self, d, *, Lambda=None):
        return self.at(Lambda).condition(coerce(d, self.parameter_type))

    def PE(self, *args, **kwargs):
        raise TypeError("A Proposal is not a measurement model; PE does not apply.")

    def population_inference(self, *args, **kwargs):
        raise TypeError(
            "A Proposal is not a measurement model; pass it as "
            "MeasurementProcess.population_inference(..., proposal=...)."
        )

    def joint_population_inference(self, *args, **kwargs):
        raise TypeError(
            "A Proposal is not a measurement model; pass it as "
            "MeasurementProcess.joint_population_inference(..., init=...)."
        )

    def posterior_predictive(self, *args, **kwargs):
        raise TypeError("A Proposal is not a measurement model.")

    def _display_density(self, d_tex, theta_tex) -> str:
        return r"q_{\Lambda}\!\left(" + theta_tex + r"\mid " + d_tex + r"\right)"

    def _display_methods(self, d_tex, theta_tex):
        return [
            (".sample", rf"({d_tex},\,\Lambda)\longrightarrow {theta_tex}",
             "Draw proposal samples (N= per event)"),
            (".logpdf", rf"({theta_tex},\,{d_tex},\,\Lambda)\longrightarrow \mathrm{{jax.Array}}",
             "Log proposal density"),
        ]


class _ProposalAt(ConditionalDistribution):
    """q_Lambda(theta | d) with Lambda fixed: input d, output theta."""

    _category = "Proposal at fixed hyperparameters"

    def __init__(self, proposal, Lambda):
        self.proposal = proposal
        self.Lambda = Lambda

    @property
    def input_type(self):
        return self.proposal.parameter_type

    @property
    def output_type(self):
        return self.proposal.data_type

    def sample_single(self, d, key):
        return self.proposal.sample_single(d, key=key, Lambda=self.Lambda)

    def logpdf_single(self, theta, d):
        return self.proposal.logpdf_single(theta, d, Lambda=self.Lambda)

    def _display_title(self):
        return self.proposal._display_title()


__all__ = ["MeasurementProcess", "Proposal"]
