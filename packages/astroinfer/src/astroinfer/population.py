"""The population model p(theta | Lambda).

Users subclass ``PopulationModel`` and write the model for ONE object:
``sample_single(Lambda, key)`` and ``logpdf_single(theta, Lambda)``. It is a
core ``ConditionalDistribution`` with input Lambda (``hyperparameter_type``)
and output theta (``parameter_type``), so batching over named axes, keys and
``.condition`` come from ``astroinfer_core``.

Lambda reaches the ``*_single`` methods as a dict of floats, or as a
``hyperparameter_type`` object when one is declared. A dict Lambda is one
point shared by every element; a typed Lambda with batch axes is mapped over.

A ``GenerativeModel`` (the dict-based machinery of :mod:`astroinfer.generative`)
is adapted with ``PopulationModel.from_generative`` and a core law with
``DistributionPopulation``; ``as_population_model`` picks the adapter.
"""
import inspect
from dataclasses import dataclass
from functools import wraps
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from astroinfer_core._batch import discover
from astroinfer_core._random import as_key, keys_for

from .axes import AxisLayout, map
from .distributions import ConditionalDistribution, Distribution
from .generative import GenerativeModel
from .measurement import _alias_types, _ScienceDisplay, coerce, draw_axes, resolve_key
from .parameters import Parameters

# Seeds for GenerativeModel draws stay strictly inside (0, 1), so the
# inverse CDF never lands on a support edge.
_SEED_EPS = 1e-7


def uniform_seeds(order, key, shape):
    """``{name: uniforms in (eps, 1 - eps)}``, one key per name in ``order``."""
    keys = jax.random.split(key, len(order))
    return {
        name: jax.random.uniform(k, shape=shape, minval=_SEED_EPS, maxval=1.0 - _SEED_EPS)
        for name, k in zip(order, keys)
    }


def _is_generative(model):
    """GenerativeModel, or an object with its interface (duck typing)."""
    if isinstance(model, GenerativeModel):
        return True
    return all(hasattr(model, a) for a in ("order", "sample", "log_prob"))


# Position of Lambda among the arguments (after self) of each single method.
_LAMBDA_ARGUMENT = {
    "sample_single": 0,
    "logpdf_single": 1,
    "from_unit_single": 1,
    "derived_parameters_single": 1,
}


def _typed_lambda(fn, position):
    """``fn`` with its Lambda argument converted by ``self._user_lambda``."""
    if getattr(fn, "_typed_lambda", False):
        return fn
    try:
        names = list(inspect.signature(fn).parameters)[1:]
    except (TypeError, ValueError):
        names = []
    keyword = names[position] if position < len(names) else None

    @wraps(fn)
    def method(self, *args, **kwargs):
        if len(args) > position:
            args = list(args)
            args[position] = self._user_lambda(args[position])
        elif keyword in kwargs:
            kwargs[keyword] = self._user_lambda(kwargs[keyword])
        return fn(self, *args, **kwargs)

    method._typed_lambda = True
    return method


@dataclass(eq=False)
class PopulationModel(_ScienceDisplay, ConditionalDistribution):
    """
    Population model p(theta | Lambda) for ONE object.

    Subclasses define:
        parameter_type                      the theta type (core: output_type)
        sample_single(Lambda, key)          -> one theta ~ p(. | Lambda)
        logpdf_single(theta, Lambda)        -> log p(theta | Lambda), a scalar

    Optionally:
        hyperparameter_type                 a parameter dataclass for Lambda
                                            (core: input_type)
        derived_parameters_single(theta, Lambda)
                                            -> dict of quantities of one theta
                                               under one Lambda

    ``sample(Lambda, key, N=, axis=)`` puts the draw axes after Lambda's
    batch axes; ``N`` may be a tuple, with one name per entry in ``axis``.

    The population likelihood without a proposal differentiates through
    draws made with a fixed key. That needs ``sample_single`` to be a smooth
    function of (key, Lambda): location-scale transforms or inverse CDFs of
    uniforms. Otherwise set ``differentiable_sample = False``; the likelihood
    then asks for a proposal.

    ``logpdf_single`` should return -inf outside the support without an
    infinite derivative: evaluate at a safe point and mask with
    ``jnp.where``, otherwise out-of-support draws give NaN gradients.
    """

    _category = "Population model"
    _contract_methods = ("sample_single", "logpdf_single", "from_unit_single",
                         "derived_parameters_single")

    parameter_type: ClassVar[Any] = None
    hyperparameter_type: ClassVar[Any] = None
    differentiable_sample: ClassVar[bool] = True

    density_latex = r"\pi"
    _output_symbol = r"\theta"
    _condition_symbol = r"\Lambda"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _alias_types(cls, "hyperparameter_type", "parameter_type")
        for name, position in _LAMBDA_ARGUMENT.items():
            if name in cls.__dict__:
                setattr(cls, name, _typed_lambda(cls.__dict__[name], position))

    @property
    def input_type(self):
        return self.hyperparameter_type

    @property
    def output_type(self):
        return self.parameter_type

    @property
    def data_type(self):
        """The output type, theta; the same as ``parameter_type``."""
        return self.parameter_type

    def _user_lambda(self, Lambda):
        """Lambda as the user's code expects it: typed if declared, else a dict."""
        cls = self.hyperparameter_type
        if cls is None:
            return Lambda.to_flat_dict() if isinstance(Lambda, Parameters) else Lambda
        if isinstance(Lambda, cls):
            return Lambda
        if isinstance(Lambda, Parameters):
            Lambda = Lambda.to_flat_dict()
        return cls.from_dict(Lambda)

    # ========================================================
    # Unbatched model: implemented by the user
    # ========================================================

    def sample_single(self, Lambda, key):
        raise NotImplementedError(f"{type(self).__name__} does not implement sample_single")

    def logpdf_single(self, theta, Lambda):
        raise NotImplementedError(f"{type(self).__name__} does not implement logpdf_single")

    def derived_parameters_single(self, theta, Lambda):
        """Quantities of one theta under one Lambda; none by default."""
        return {}

    # ========================================================
    # Batched API
    # ========================================================

    def _draw_keys(self, Lambda, key, N, axis):
        lay = AxisLayout.union(self.batch_layout, discover(Lambda), what="sample")
        sizes, names = draw_axes(N, axis, lay.names)
        full = AxisLayout(lay.names + names, lay.shape + sizes)
        return keys_for(as_key(resolve_key(key)), full)

    def sample(self, Lambda, key=None, *, N=None, axis=None):
        """
        theta ~ p(theta | Lambda): one per Lambda, or ``N`` per Lambda along
        new axes ``axis`` (default ``draw``) after Lambda's batch axes. ``N``
        may be a tuple of sizes with a tuple of names.
        """
        keys = self._draw_keys(Lambda, key, N, axis)
        return map(lambda p, L, k: p.sample_single(L, key=k), self, Lambda, keys)

    def logpdf(self, theta, Lambda):
        """log p(theta | Lambda), aligned by axis name."""
        return super().logpdf(coerce(theta, self.parameter_type), Lambda)

    def derived_parameters(self, theta, Lambda):
        """``derived_parameters_single`` mapped over theta's and Lambda's axes."""
        if (getattr(type(self).derived_parameters_single, "__wrapped__", None)
                or type(self).derived_parameters_single) is _BASE_DERIVED:
            return {}
        theta = coerce(theta, self.parameter_type)
        return map(lambda p, t, L: p.derived_parameters_single(t, L), self, theta, Lambda)

    # ========================================================
    # Adapters
    # ========================================================

    @staticmethod
    def from_generative(model, parameter_type, *, conditioned_on=None):
        """A ``GenerativeModel`` as a population model over ``parameter_type``."""
        return GenerativePopulation(model, parameter_type, conditioned_on=conditioned_on)

    # ========================================================
    # Display
    # ========================================================

    def _display_methods(self, cond_tex, out_tex):
        text = {
            ".sample": "Draw from the population" + (
                "" if self.differentiable_sample
                else " (not differentiable in Lambda; use a proposal)"
            ),
            ".logpdf": "Log population density",
        }
        return [(name, sig, text.get(name, desc))
                for name, sig, desc in super()._display_methods(cond_tex, out_tex)]


_BASE_DERIVED = PopulationModel.derived_parameters_single


class GenerativePopulation(PopulationModel):
    """
    A ``GenerativeModel`` as a ``PopulationModel``.

    ``sample`` turns the key into one uniform seed array per variable in the
    model's order and runs ``GenerativeModel.sample``, so draws are
    differentiable in Lambda and fixed for a fixed key. External variables
    are supplied once, through ``conditioned_on``.
    """

    def __init__(self, model, parameter_type, *, conditioned_on=None):
        if not _is_generative(model):
            raise TypeError(
                "Expected a GenerativeModel or an object with its interface "
                f"(order, sample, log_prob), got {type(model).__name__}"
            )
        if not model.order:
            raise ValueError("Population model must draw at least one variable")

        self.model = model
        self.external = set(getattr(model, "external", ()))
        self.parameter_type = parameter_type
        self.conditioned_on = dict(conditioned_on or {})

        missing_ext = self.external - set(self.conditioned_on)
        if missing_ext:
            raise ValueError(
                f"The model conditions on external variables {sorted(missing_ext)}; "
                "supply them in conditioned_on."
            )
        required = set(parameter_type.flat_field_specs())
        missing = required - set(model.order) - set(self.conditioned_on)
        if missing:
            raise ValueError(f"Population model is missing parameters {sorted(missing)}")

    def _draw(self, Lambda, key, sizes, names):
        seeds = uniform_seeds(self.model.order, key, sizes)
        drawn = self.model.sample(self._user_lambda(Lambda), seeds=seeds,
                                  conditioned_on=self.conditioned_on)
        values = {k: jnp.broadcast_to(drawn[k], sizes)
                  for k in self.parameter_type.flat_field_specs()}
        return self.parameter_type.from_dict(values, batch_axes=names or None)

    def sample_single(self, Lambda, key):
        return self._draw(Lambda, key, (), ())

    def sample(self, Lambda, key=None, *, N=None, axis=None):
        """Draws from one seed bank per Lambda: the same uniforms for every
        Lambda given the same key."""
        lay = discover(Lambda)
        sizes, names = draw_axes(N, axis, lay.names)
        key = as_key(resolve_key(key))
        if not lay.ndim:
            return self._draw(Lambda, key, sizes, names)
        keys = keys_for(key, lay)
        return map(lambda L, k: self._draw(L, k, sizes, names), Lambda, keys)

    def logpdf_single(self, theta, Lambda):
        return self.model.log_prob(theta.to_flat_dict(), Lambda)

    def logpdf(self, theta, Lambda):
        if self.external:
            raise ValueError(
                "logpdf needs p(theta | Lambda) for every parameter, but the model "
                f"conditions on external variables {sorted(self.external)}, so it only "
                "has the conditional density. Override log_weights, or write a "
                "PopulationModel with the full density."
            )
        return super().logpdf(theta, Lambda)

    def _display_config(self):
        config = {"Order": ", ".join(self.model.order)}
        if self.conditioned_on:
            config["Conditioned on"] = ", ".join(self.conditioned_on)
        return config


class DistributionPopulation(PopulationModel):
    """
    A core law over theta, conditioned on Lambda (a ``ConditionalDistribution``)
    or on nothing (a ``Distribution``), as a ``PopulationModel``.

    Draws count as differentiable in Lambda when the law declares a
    transport from uniforms (``unit_dim``); sampling then goes through
    ``from_unit_single``. Otherwise ``differentiable_sample`` is False and
    the population likelihood asks for a proposal.
    """

    def __init__(self, distribution, parameter_type=None):
        out = distribution.output_type
        if parameter_type is not None and out is not parameter_type:
            raise TypeError(
                f"The distribution's output type is {getattr(out, '__name__', out)}, "
                f"not the parameter type {getattr(parameter_type, '__name__', parameter_type)}"
            )
        if not isinstance(distribution, (Distribution, ConditionalDistribution)):
            raise TypeError(f"Expected a core law, got {type(distribution).__name__}")
        self.distribution = distribution
        self.parameter_type = out if out is not None else parameter_type
        self._unconditioned = isinstance(distribution, Distribution)
        cond = None if self._unconditioned else distribution.input_type
        self.hyperparameter_type = (
            cond if isinstance(cond, type) and issubclass(cond, Parameters) else None
        )
        try:
            unit = distribution.unit_dim
        except Exception:  # noqa: BLE001 - a conditional may not know it
            unit = None
        self.unit = unit
        self.differentiable_sample = unit is not None

    def sample_single(self, Lambda, key):
        law = self.distribution
        if self.unit is not None:
            u = jax.random.uniform(key, (self.unit,), minval=_SEED_EPS, maxval=1.0 - _SEED_EPS)
            return (law.from_unit_single(u) if self._unconditioned
                    else law.from_unit_single(u, Lambda))
        return law.sample_single(key=key) if self._unconditioned else law.sample_single(Lambda, key=key)

    def logpdf_single(self, theta, Lambda):
        law = self.distribution
        return law.logpdf_single(theta) if self._unconditioned else law.logpdf_single(theta, Lambda)

    def _display_title(self):
        return f"{type(self).__name__}[{self.distribution._display_title()}]"


def as_population_model(pop_model, parameter_type, conditioned_on=None):
    """
    A ``PopulationModel`` for ``pop_model``.

    A PopulationModel passes through. Any other core law over
    ``parameter_type`` (unconditional, or conditional on Lambda) is wrapped
    in ``DistributionPopulation``. A GenerativeModel (or duck type) is
    wrapped in ``GenerativePopulation``.
    """
    if isinstance(pop_model, (ConditionalDistribution, Distribution)):
        if conditioned_on:
            raise TypeError(
                "conditioned_on applies only to a GenerativeModel; a "
                "PopulationModel handles its own conditioning."
            )
        if isinstance(pop_model, PopulationModel):
            return pop_model
        return DistributionPopulation(pop_model, parameter_type)
    if _is_generative(pop_model):
        return PopulationModel.from_generative(
            pop_model, parameter_type, conditioned_on=conditioned_on
        )
    raise TypeError(
        "pop_model must be a PopulationModel, a core distribution, or a "
        "GenerativeModel (or an object with its order/sample/log_prob "
        f"interface), got {type(pop_model).__name__}"
    )


__all__ = [
    "DistributionPopulation",
    "GenerativePopulation",
    "PopulationModel",
    "as_population_model",
    "uniform_seeds",
]
