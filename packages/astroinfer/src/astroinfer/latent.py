"""Unconstrained coordinates for a parameter type.

Each field of a ``@parameter_dataclass`` may declare its domain as a NumPyro
constraint, ``parameter(..., support=constraints.interval(0, 1))``. A
``LatentSpace`` maps every leaf to the real line with
``numpyro.distributions.transforms.biject_to(support)`` and back. Supports can
also be given (or overridden) when building the space, as constraints or as
NumPyro distributions (whose ``.support`` is used).

The latent point is stored in the same parameter type, with the same axes, so
``jax.grad`` and batching work on it unchanged::

    space = LatentSpace.default(type(d))
    z = space.from_parameter(d)
    step = jax.grad(lambda z: f(space.to_parameter(z)))(z)
    z = jax.tree_util.tree_map(lambda a, g: a + lr * g, z, step)
"""
from functools import cache
from html import escape

import jax
import jax.numpy as jnp

from .axes import NamedArray
from .display import RichDisplay, html_table, inline_math, latex_name
from .parameters import coerce


def _as_constraint(value, name):
    from numpyro.distributions import Distribution, constraints

    if value is None:
        return constraints.real
    if isinstance(value, constraints.Constraint):
        return value
    if isinstance(value, Distribution):
        return value.support
    raise TypeError(
        f"{name}: support must be a numpyro constraint or distribution, "
        f"got {type(value).__name__}"
    )


class LatentSpace(RichDisplay):
    """Bijection ``z = T⁻¹(d)`` between ONE value of a parameter type and real coordinates,
    leaf by leaf.

    LatentSpace(GWMockCatData)                         # declared supports
    LatentSpace(GWMockCatData, {"snr": constraints.positive,
                                "chi_eff": dist.Uniform(-1, 1)})

    ``supports`` overrides the declared support of the leaves it names, by dotted path
    (``"masses.m1"``). ``children`` holds the space of each nested field.
    """

    _category = "Latent space"

    def __init__(self, parameter_type, supports=None):
        from numpyro.distributions.transforms import biject_to

        specs = parameter_type.flat_field_specs()
        supports = dict(supports or {})
        unknown = set(supports) - set(specs)
        if unknown:
            raise KeyError(f"{parameter_type.__name__} has no fields {sorted(unknown)}")
        self.parameter_type = parameter_type
        self.ranks = {k: len(spec.index) for k, spec in specs.items()}
        self.supports = {k: _as_constraint(supports.get(k, spec.support), k)
                         for k, spec in specs.items()}
        self.transforms = {k: biject_to(c) for k, c in self.supports.items()}
        self.children = {
            name: LatentSpace(child, {k[len(name) + 1:]: c for k, c in self.supports.items()
                                      if k.startswith(name + ".")})
            for name, child in parameter_type.nested_types().items()
        }

    @staticmethod
    @cache
    def default(parameter_type):
        """The space from the type's declared supports (cached per type)."""
        return LatentSpace(parameter_type)

    def _coerce(self, obj):
        obj = coerce(obj, self.parameter_type)
        if type(obj) is not self.parameter_type:
            raise TypeError(f"Expected {self.parameter_type.__name__}, got {type(obj).__name__}")
        return obj

    def _map(self, obj, fn):
        """``obj`` with ``fn(transform, leaf)`` applied to every stored leaf (axes kept)."""
        obj = self._coerce(obj)
        leaves, treedef = jax.tree_util.tree_flatten(obj)
        paths = list(obj.to_flat_dict())
        if len(paths) != len(leaves):
            raise ValueError(f"{type(obj).__name__} has fields without values")
        new = [fn(self.transforms[p], jnp.asarray(v)) for p, v in zip(paths, leaves)]
        return jax.tree_util.tree_unflatten(treedef, new)

    def from_parameter(self, d):
        """Physical point d -> latent point z (same type, real-valued)."""
        return self._map(d, lambda t, v: t.inv(v))

    def to_parameter(self, z):
        """Latent point z -> physical point d inside the supports."""
        return self._map(z, lambda t, v: t(v))

    def log_abs_det_jacobian(self, z):
        """``log |det ∂T(z)/∂z|`` of ONE value, summed over leaves and intrinsic dimensions;
        a NamedArray over z's batch axes for a batch.

        Not needed for optimization; add it to a log density when sampling, or when moving
        a density into latent space.
        """
        z = self._coerce(z)
        total = 0.0
        for path in z.to_flat_dict():
            x = z.field(path)
            v, t = jnp.asarray(x.values), self.transforms[path]
            ladj = jnp.broadcast_to(t.log_abs_det_jacobian(v, t(v)), v.shape)
            n = self.ranks[path]
            ladj = ladj.sum(axis=tuple(range(-n, 0))) if n else ladj
            total = total + (NamedArray(ladj, x.axes) if x.axes else ladj)
        return total

    # ========================================================
    # Display
    # ========================================================

    def __repr__(self):
        inner = ", ".join(f"{k}={c!r}" for k, c in self.supports.items())
        return f"LatentSpace({self.parameter_type.__name__}: {inner})"

    def _display_title(self):
        return "Latent space"

    def _display_math(self):
        root = getattr(self.parameter_type, "_latex", self.parameter_type.__name__)
        return r"z = T^{-1}(" + root + r")\in\mathbb{R}^n"

    def _display_body(self):
        specs = self.parameter_type.flat_field_specs()
        rows = [
            [
                inline_math(specs[k].latex or latex_name(k))
                # Nested fields also show their path.
                + (" <code>" + escape(k) + "</code>" if "." in k else ""),
                "<code>" + escape(repr(c)) + "</code>",
                "<code>" + escape(type(self.transforms[k]).__name__) + "</code>",
            ]
            for k, c in self.supports.items()
        ]
        return html_table(["Field", "Support", "Transform"], rows)
