"""
Probability laws: the core classes, and conveniences of the main package.

The canonical classes come from ``astroinfer_core``. This module adds:

    mixture(..., weights=fn)      a mixture whose weights are a function of
                                  ONE input: a conditional law
    product(outer, kernel, ...)   the conditional product μ(dx) K(dy | x),
                                  as a law, or as a discrete measure when
                                  ``outer`` is one (with ``rule=``)

and the old names ``StructuredDistribution``, ``BoundConditionalDistribution``,
``ProductDistribution`` and ``CapabilityError`` as aliases.
"""
from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp

import astroinfer_core as _core
from astroinfer_core import (  # noqa: F401
    ConditionalDistribution,
    DiscreteMeasure,
    Distribution,
    IIDConditionalDistribution,
    IIDDistribution,
    Measure,
    MixtureDistribution,
    as_distribution,
    iid,
)
from astroinfer_core.algebra import _ProductDistribution as ProductDistribution
from astroinfer_core.axes import NamedArray, map
from astroinfer_core.distributions import _BoundDistribution as BoundConditionalDistribution
from astroinfer_core.distributions import _StructuredDistribution as StructuredDistribution
from astroinfer_core.parameters import Parameters

#: Raised when a law lacks a capability (sampling, density, transport).
CapabilityError = NotImplementedError


def conditional(factory=None, *, input_type=None, output_type=None, on=None):
    """``conditional(factory, input_type=..., output_type=...)``: a
    conditional law from a function of ONE input that returns ONE law."""
    if on is not None:
        raise TypeError(
            "ai.conditional(fn, on=...) fields were removed. Write the dependence as a "
            "conditional product, ai.product(outer_law, lambda x: law_given(x), combine=Type), "
            "or as a Distribution subclass with sample_single and logpdf_single"
        )
    return _core.conditional(factory, input_type=input_type, output_type=output_type)


# ============================================================
# Mixtures with weights that depend on an input
# ============================================================

class ConditionalMixture(ConditionalDistribution):
    """``p(x | c) = Σ_k w_k(c) p_k(x | c)``: weights from a function of ONE input."""

    _category = "Mixture (conditional weights)"

    def __init__(self, components, weight_fn, logits, axis, input_type):
        self.components = tuple(components)
        self.weight_fn = weight_fn
        self.logits = logits
        self.axis = axis
        self.input_type = input_type

    @property
    def output_type(self):
        return self.components[0].output_type

    def _at(self, inputs):
        comps = [c.condition(inputs) if isinstance(c, ConditionalDistribution) else c
                 for c in self.components]
        w = self.weight_fn(inputs)
        kw = {"logits": w} if self.logits else {"weights": w}
        return _core.mixture(comps, axis=self.axis, **kw)

    def sample_single(self, inputs, key):
        return self._at(inputs).sample_single(key=key)

    def logpdf_single(self, value, inputs):
        return self._at(inputs).logpdf_single(value)

    def condition(self, inputs):
        from astroinfer_core._batch import discover

        if not discover(inputs).ndim:
            return self._at(inputs)
        return map(self._at, inputs)


def mixture(components, *, weights=None, logits=None, axis="component", input_type=None,
            parameter_type=None):
    """
    ``mixture(components, weights=w)``: a mixture of a sequence of laws, or of
    ONE law batched over the axis ``axis``. ``weights`` (or ``logits``) may be
    a function of ONE input, which makes a conditional law of that input.
    """
    fn = weights if weights is not None else logits
    if callable(fn) and not isinstance(fn, NamedArray):
        comps = components if isinstance(components, (list, tuple)) else [components]
        comps = [c if isinstance(c, ConditionalDistribution) else as_distribution(c) for c in comps]
        return ConditionalMixture(comps, fn, logits is not None, axis,
                                  input_type or parameter_type)
    return _core.mixture(components, weights=weights, logits=logits, axis=axis)


# ============================================================
# Conditional products
# ============================================================

def _kernel_law(kernel, x):
    if isinstance(kernel, ConditionalDistribution):
        return kernel.condition(x)
    return as_distribution(kernel(x))


def _combine(combine, x, y):
    if combine is None:
        return (x, y)
    return combine(x, y)


def _split(combine, value):
    if combine is None:
        return value
    if isinstance(combine, type) and issubclass(combine, Parameters):
        from dataclasses import fields

        names = [f.name for f in fields(combine)]
        if len(names) != 2:
            raise TypeError(f"{combine.__name__} must have two fields to split a product value")
        return getattr(value, names[0]), getattr(value, names[1])
    raise NotImplementedError(
        "The density of a conditional product needs combine= to be a parameter type with "
        "two fields (outer, inner), so that a value can be split"
    )


class KernelProduct(Distribution):
    """``x ~ outer``, ``y ~ kernel(x)``, value ``combine(x, y)``."""

    _category = "Distribution (conditional product)"

    def __init__(self, outer, kernel, combine):
        self.outer = outer
        self.kernel = kernel
        self.combine = combine

    @property
    def output_type(self):
        return self.combine if isinstance(self.combine, type) else None

    @property
    def unit_dim(self):
        n = self.outer.unit_dim
        if n is None:
            return None
        x = self.outer.from_unit_single(jnp.full((n,), 0.5))
        m = _kernel_law(self.kernel, x).unit_dim
        return None if m is None else n + m

    def sample_single(self, key):
        k1, k2 = jax.random.split(key)
        x = self.outer.sample_single(key=k1)
        return _combine(self.combine, x, _kernel_law(self.kernel, x).sample_single(key=k2))

    def logpdf_single(self, value):
        x, y = _split(self.combine, value)
        return self.outer.logpdf_single(x) + _kernel_law(self.kernel, x).logpdf_single(y)

    def from_unit_single(self, u):
        n = self.outer.unit_dim
        x = self.outer.from_unit_single(u[:n])
        return _combine(self.combine, x, _kernel_law(self.kernel, x).from_unit_single(u[n:]))

    def _display_title(self):
        return "Conditional product"


def numerical_product(outer, kernel, *, combine=None, rule, key=None, share_over=()):
    """
    The discrete measure of ``μ(dx) K(dy | x)``: the kernel's law at every
    point of the discrete measure ``outer``, discretized with ``rule``.
    ``share_over`` names outer axes along which the kernel's base random
    numbers are shared.
    """
    laws = map(lambda x: _kernel_law(kernel, x), outer.points)
    inner = _core.discretize(laws, rule=rule, key=key, share_over=share_over)
    if isinstance(combine, type) and issubclass(combine, Parameters):
        points = combine(outer.points, inner.points)
    elif combine is None:
        points = (outer.points, inner.points)
    else:
        points = map(combine, outer.points, inner.points)
    return DiscreteMeasure(points, tuple(outer.factors) + tuple(inner.factors),
                           tuple(outer.integration_axes) + tuple(inner.integration_axes),
                           normalized=outer.normalized and inner.normalized)


def product(*factors, combine=None, rule=None, key=None, share_over=(), **named):
    """
    ``product(a, b, ...)``: the independent product (tuples, or a dict with
    keywords). ``product(outer, kernel, combine=T)``: the conditional
    product, a law; with ``outer`` a discrete measure and ``rule=``, its
    discrete measure.
    """
    import numpyro.distributions as npd

    second = factors[1] if len(factors) == 2 else None
    is_kernel = isinstance(second, ConditionalDistribution) or (
        callable(second) and not isinstance(second, (Distribution, npd.Distribution)))
    if is_kernel:
        outer, kernel = factors
        if isinstance(outer, DiscreteMeasure):
            if rule is None:
                raise TypeError("A conditional product over a discrete measure needs rule=")
            return numerical_product(outer, kernel, combine=combine, rule=rule, key=key,
                                     share_over=share_over)
        return KernelProduct(as_distribution(outer), kernel, combine)
    if named:
        if factors:
            raise TypeError("Pass the factors either by position or by name, not both")
        names = tuple(named)
        law = _core.product(*named.values())
        return _NamedProduct(law, names)
    return _core.product(*factors)


class _NamedProduct(Distribution):
    """An independent product whose draws are dicts."""

    def __init__(self, law, names):
        self.law = law
        self.names = names

    @property
    def unit_dim(self):
        return self.law.unit_dim

    def sample_single(self, key):
        return dict(zip(self.names, self.law.sample_single(key=key)))

    def logpdf_single(self, value):
        return self.law.logpdf_single(tuple(value[n] for n in self.names))

    def from_unit_single(self, u):
        return dict(zip(self.names, self.law.from_unit_single(u)))


ProductMeasure = DiscreteMeasure

__all__ = [
    "BoundConditionalDistribution", "CapabilityError", "ConditionalDistribution",
    "ConditionalMixture", "Distribution", "IIDConditionalDistribution", "IIDDistribution",
    "KernelProduct", "Measure", "MixtureDistribution",
    "ProductDistribution", "ProductMeasure", "StructuredDistribution", "as_distribution",
    "conditional", "iid", "mixture", "numerical_product", "product",
]
