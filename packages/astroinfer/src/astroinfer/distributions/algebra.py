"""Products and mixtures of conditional distributions.

    product(a, b)                   p(x, y | c) = p_a(x | c) p_b(y | c), tuple output
    product(masses=a, spins=b)      the same with a mapping output
    mixture([a, b], weights=w)      p(x | c) = sum_k w_k p_k(x | c)

Both are ``ConditionalDistribution`` objects, so they batch, bind
conditions and display like any other. They run their components' single
methods (``sample_single`` and ``logpdf_single``) inside their own, so a
component has to implement those; a bound component is resolved to its
parent with the bound values, which must then be unbatched.

The condition schema of a product or mixture is the union of the
components' schemas. Mapping schemas merge by name and shared names must
have the same type (an untyped name agrees with any type); single and
tuple schemas must be equal; unconditional components accept anything; a
mapping schema cannot be joined with a single or tuple one. Each component
receives only the conditions its own schema names, and every component
receives the extra keywords (context) of the call.
"""
import dataclasses
import functools
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from .. import axes as _axes
from ..display import math_block, section
from ..parameters import Parameters
from .adapters import as_distribution
from .base import (
    BoundConditionalDistribution,
    ConditionalDistribution,
    _check_names,
    call_sample_single,
)
from .schema import Schema, is_parameter_type


# ============================================================
# Schemas
# ============================================================

def _type_name(t):
    if isinstance(t, tuple):
        return "(" + ", ".join(map(_type_name, t)) + ")"
    return getattr(t, "__name__", repr(t))


def _union(schemas):
    """
    The condition type joining ``[(label, Schema), ...]``.

    Returns None, a type, a tuple of types or a dict, following the rules in
    the module docstring.
    """
    named, positional = {}, None
    for label, s in schemas:
        if s.kind == "none":
            continue
        if s.kind == "mapping":
            for n, t in zip(s.names, s.types):
                old = named.get(n)
                if n in named and is_parameter_type(old) and is_parameter_type(t) and old is not t:
                    raise TypeError(
                        f"Condition {n!r} is {_type_name(old)} in one component "
                        f"and {_type_name(t)} in {label}"
                    )
                if n not in named or not is_parameter_type(old):
                    named[n] = t
            continue
        if positional is not None and positional[1].types != s.types:
            raise TypeError(
                f"Positional conditions must be equal: {positional[0]} takes "
                f"{_type_name(positional[1].types)}, {label} takes "
                f"{_type_name(s.types)}"
            )
        positional = positional or (label, s)
    if named and positional:
        raise TypeError(
            "Cannot join a mapping condition schema with a single or tuple "
            f"one ({positional[0]} takes positional conditions)"
        )
    if named:
        return named
    if positional:
        s = positional[1]
        return s.types[0] if s.kind == "single" else s.types
    return None


def _component_conditions(c, conds):
    """The part of ``conds`` (a dict or tuple) that component ``c`` names."""
    s = c._condition_schema()
    if s.kind == "none":
        return ()
    if s.kind == "mapping":
        return tuple(conds[n] for n in s.names)
    return conds


def _split_conditions(schema, args, kwargs):
    """``(conditions, context)`` of one single call; a dict for mappings."""
    if schema.kind == "mapping":
        if args:
            raise TypeError("Mapping conditions must be keywords")
        conds = {n: kwargs.pop(n) for n in schema.names}
        return conds, kwargs
    if len(args) != schema.positional_arity:
        raise TypeError(
            f"Expected {schema.positional_arity} condition(s), got {len(args)}"
        )
    return tuple(args), kwargs


def _split_data(schema, args, kwargs):
    """``(data, args, kwargs)`` of one ``logpdf_single`` call."""
    if schema.kind == "mapping":
        return tuple(kwargs.pop(n) for n in schema.names), args, kwargs
    n = schema.positional_arity
    return tuple(args[:n]), args[n:], kwargs


# ============================================================
# Running a component's single methods
# ============================================================

def _resolve(c, values, context):
    """The distribution whose single methods run, its conditions and context."""
    while isinstance(c, BoundConditionalDistribution):
        if isinstance(c.bound, dict):
            given = {**c.bound, **dict(zip(c._condition_schema().names, values))}
            values = tuple(given[n] for n in c.parent._condition_schema().names)
        else:
            values = c.bound
        context = {**c.context, **context}
        c = c.parent
    return c, c._single_conditions(c._coerce_conditions(values)), context


def _sample_component(c, values, key, context):
    c, values, context = _resolve(c, values, context)
    return call_sample_single(c.sample_single, c._condition_schema(), values, key, **context)


def _logpdf_component(c, data, values, context):
    c, values, context = _resolve(c, values, context)
    d_args, d_kwargs = c._output_schema().arguments(data)
    c_args, c_kwargs = c._condition_schema().arguments(values)
    return c.logpdf_single(*d_args, *c_args, **d_kwargs, **c_kwargs, **context)


def _check_component(label, c):
    if not isinstance(c, ConditionalDistribution):
        raise TypeError(
            f"{label} must be a ConditionalDistribution, got {type(c).__name__}"
        )
    while isinstance(c, BoundConditionalDistribution):
        bound = c.bound.values() if isinstance(c.bound, dict) else c.bound
        if any(
            isinstance(v, Parameters) and v.batch_shape and v.batch_layout is None
            for v in bound
        ):
            raise ValueError(
                f"{label} is bound to conditions with unnamed batch axes; inside "
                "a product or mixture, name them (batch_axes=...) or bind one "
                "object each"
            )
        c = c.parent


def _dummy_conditions(c):
    """Placeholder conditions for ``jax.eval_shape``; None if not possible."""
    values = []
    for t in c._condition_schema().types:
        specs = t.flat_field_specs() if is_parameter_type(t) else None
        if specs is None or any(s.index for s in specs.values()):
            return None
        values.append(t.from_dict({p: jnp.zeros(()) for p in specs}))
    return tuple(values)


# ============================================================
# Supports
# ============================================================

_BOUNDS = ("lower_bound", "upper_bound", "base_constraint", "reinterpreted_batch_ndims")


def _canonical(c):
    """Constraint class with named singletons (``positive``) mapped to their parent."""
    from numpyro.distributions.constraints import _SingletonConstraint

    mro = type(c).__mro__
    return mro[1] if _SingletonConstraint in mro and mro[1] is not _SingletonConstraint else mro[0]


def _same_constraint(a, b):
    """Whether two NumPyro constraints have the same type and bounds."""
    if a is b:
        return True
    if _canonical(a) is not _canonical(b):
        return False
    for name in _BOUNDS:
        x, y = getattr(a, name, None), getattr(b, name, None)
        if isinstance(x, jax.core.Tracer) or isinstance(y, jax.core.Tracer):
            if x is not y:  # traced bounds compare equal only to themselves
                return False
        elif hasattr(x, "check") or hasattr(y, "check"):
            if x is None or y is None or not _same_constraint(x, y):
                return False
        elif (x is None) != (y is None) or (
            x is not None
            and (np.shape(x) != np.shape(y) or not np.all(np.asarray(x) == np.asarray(y)))
        ):
            return False
    return True


def _supports_of(c):
    """``c.leaf_supports()`` if it gives a dict, else None. Bound wrappers are skipped."""
    while isinstance(c, BoundConditionalDistribution):
        c = c.parent
    fn = getattr(c, "leaf_supports", None)
    out = fn() if callable(fn) else None
    return dict(out) if isinstance(out, dict) else None


def _bounds(c):
    """``(lower, upper)`` of a scalar real constraint with concrete bounds, else None."""
    from numpyro.distributions import constraints as C

    kinds = (C._Real, C._GreaterThan, C._GreaterThanEq, C._LessThan, C._Interval)
    if getattr(c, "event_dim", 0) != 0 or not isinstance(c, kinds):
        return None
    if isinstance(c, (C._IntegerInterval, C._IntegerGreaterThan)):
        return None
    lo = getattr(c, "lower_bound", -np.inf)
    hi = getattr(c, "upper_bound", np.inf)
    try:
        return float(lo), float(hi)
    except (TypeError, jax.errors.ConcretizationTypeError):
        return None


def _hull(constraints):
    """The smallest interval constraint containing every scalar constraint
    in ``constraints``, or None if some are not intervals of the real line."""
    from numpyro.distributions import constraints as C

    bounds = [_bounds(c) for c in constraints]
    if any(b is None for b in bounds):
        return None
    lo, hi = min(b[0] for b in bounds), max(b[1] for b in bounds)
    if np.isinf(lo) and np.isinf(hi):
        return C.real
    if np.isinf(hi):
        return C.positive if lo == 0 else C.greater_than(lo)
    if np.isinf(lo):
        return C.less_than(hi)
    return C.unit_interval if (lo, hi) == (0.0, 1.0) else C.interval(lo, hi)


def _union_supports(supports):
    """``{path: constraint}`` of a mixture: the common support where the
    components agree, else the smallest interval containing theirs (the
    mixture density is zero in any gap). Raises when the components have
    different leaves, or supports that are not intervals of the real line."""
    first = supports[0]
    out = dict(first)
    for k, other in enumerate(supports[1:], start=1):
        for path in sorted(set(first) | set(other)):
            if path not in first or path not in other:
                raise ValueError(
                    f"Mixture components have different leaves: {path!r} is "
                    f"missing from component {k if path in first else 0}"
                )
    for path in first:
        cs = [s[path] for s in supports]
        if all(_same_constraint(cs[0], c) for c in cs[1:]):
            continue
        hull = _hull(cs)
        if hull is None:
            raise ValueError(
                f"Mixture components have different supports at {path!r} "
                f"({', '.join(map(str, cs))}) that astroinfer cannot combine. "
                "Pass support= to the mixture to set one."
            )
        out[path] = hull
    return out


# ============================================================
# Display
# ============================================================

def _component_sections(items, equations=()):
    """The "Model" block: equations, then one collapsible section per component."""
    return math_block(equations) + "".join(
        section(f"Component {label}: {c._display_title()}", c._repr_html_())
        for label, c in items
    )


def _factor_tex(c):
    # Only the left-hand side: a mixture's density carries its own "= \\sum ...".
    return c._display_density(*c._display_tex()).partition(" = ")[0]


def _fn_name(fn):
    return getattr(fn, "__name__", type(fn).__name__)


# ============================================================
# Product
# ============================================================

@dataclass(eq=False)
class ProductDistribution(ConditionalDistribution):
    """
    Independent product p(x_1, ..., x_n | c) = prod_i p_i(x_i | c).

    ``components`` is a tuple (tuple-valued output, in component order) or
    a dict (mapping-valued output, keyed by name). Each component must have
    a single output type; for several outputs, use a parameter type, since
    nested tuples or mappings would not be batched. The log density is the
    sum of the components' log densities. Component ``i`` samples with
    ``jax.random.fold_in(key, i)``.
    """

    _category = "Independent product"

    components: Any

    display_name = "Product"

    def graph(self):
        """The DAG of the product: conditions -> each component."""
        from ..graph import product_graph
        return product_graph(self)

    def __post_init__(self):
        named = isinstance(self.components, Mapping)
        self.components = dict(self.components) if named else tuple(self.components)
        if not self.components:
            raise ValueError("A product needs at least one component")
        for label, c in self._items():
            _check_component(f"Component {label}", c)
            if c._output_schema().kind != "single":
                raise TypeError(
                    f"Component {label} has output type "
                    f"{_type_name(c._output_type())}; product components need "
                    "a single output type (use a parameter type to group several)"
                )
        self._conditions = _union(
            [(f"component {label}", c._condition_schema()) for label, c in self._items()]
        )
        _check_names(self._output_schema(), self._condition_schema())

    def _items(self):
        if isinstance(self.components, dict):
            return list(self.components.items())
        return list(enumerate(self.components))

    def _output_type(self):
        if isinstance(self.components, dict):
            return {n: c._output_type() for n, c in self.components.items()}
        return tuple(c._output_type() for c in self.components)

    def _condition_type(self):
        return self._conditions

    def sample_single(self, *args, key, **kwargs):
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        draws = [
            _sample_component(
                c, _component_conditions(c, conds), jax.random.fold_in(key, i), context
            )
            for i, (_, c) in enumerate(self._items())
        ]
        if isinstance(self.components, dict):
            return dict(zip(self.components, draws))
        return tuple(draws)

    def logpdf_single(self, *args, **kwargs):
        data, args, kwargs = _split_data(self._output_schema(), args, kwargs)
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        return sum(
            _logpdf_component(c, (x,), _component_conditions(c, conds), context)
            for x, (_, c) in zip(data, self._items())
        )

    def leaf_supports(self):
        """
        ``{path: constraint}`` with every component's leaf supports under the
        component's index or name (``"0.chi"``, ``"spins.chi"``), or None if
        some component does not give them.
        """
        out = {}
        for label, c in self._items():
            supports = _supports_of(c)
            if supports is None:
                return None
            out.update({f"{label}.{path}": v for path, v in supports.items()})
        return out

    def _display_density(self, cond_tex, out_tex):
        lhs = super()._display_density(cond_tex, out_tex)
        return lhs + " = " + r"\, ".join(_factor_tex(c) for _, c in self._items())

    def _display_model(self):
        return _component_sections(self._items())

    def _display_config(self):
        return {"components": len(self.components)}


def product(*components, combine=None, split=None, on=None, rule=None, key=None,
            share_over=(), **named_components):
    """
    A product of distributions.

    ``product(outer, kernel, combine=Binary)`` is the product measure
    nu(dx, dy) = mu(dx) K(dy | x): ``kernel`` is a distribution (independent
    of x), a conditional distribution taking x as a condition, or a function
    of ONE x returning ONE distribution, and ``combine(x, y)`` assembles ONE
    combined value. See :class:`ProductMeasure`. ``rule`` and ``key``
    discretize the kernel at every point of a discrete outer measure;
    ``share_over`` names outer axes along which the kernel's base randomness
    is shared (see ``ai.discretize``).

    ``product(a, b)`` (tuple output) and ``product(masses=a, spins=b)``
    (mapping output) are the older independent products of
    :class:`ProductDistribution`, which share their conditions.
    """
    if combine is not None:
        if named_components or len(components) != 2:
            raise TypeError("product(outer, kernel, combine=...) takes two factors")
        measure = ProductMeasure(components[0], components[1], combine=combine,
                                 split=split, on=on)
        if rule is None:
            if key is not None:
                raise TypeError("key is used only with rule=")
            return measure
        from ..numerics import numerical_product
        return numerical_product(measure, rule, key, share_over=share_over)
    if split is not None or on is not None or rule is not None or key is not None or share_over:
        raise TypeError("split, on, rule and key need combine=")
    if components and named_components:
        raise TypeError("Give the components either positionally or as keywords")
    return ProductDistribution(named_components or components)


# ============================================================
# Product measure
# ============================================================

@functools.lru_cache(maxsize=None)
def _field_split(cls):
    """``split`` for a two-field parameter type used as ``combine``, or None."""
    names = [f.name for f in dataclasses.fields(cls)]
    if len(names) != 2:
        return None
    a, b = names
    split = lambda v: (getattr(v, a), getattr(v, b))  # noqa: E731
    split.__name__ = f"split_{cls.__name__}"
    return split


def _from_unit_component(c, values, u, context):
    c, values, context = _resolve(c, values, context)
    c_args, c_kwargs = c._condition_schema().arguments(values)
    return c.from_unit_single(u, *c_args, **c_kwargs, **context)


@dataclass(eq=False)
class ProductMeasure(ConditionalDistribution):
    """
    The product nu(dx, dy) = mu(dx) K(dy | x), assembled into ONE value.

    outer:
        The measure mu over X (a distribution or a NumPyro distribution;
        it may have conditions).
    kernel:
        K over Y: a distribution that does not depend on x (an independent
        product), a conditional distribution whose condition receives x, or
        a function ``kernel(x)`` returning ONE distribution for ONE x.
        A conditional kernel with a mapping schema receives x under the name
        ``on``; by default this is the one name whose type is the outer
        measure's output type. Its other conditions become conditions of the
        product, joined with the outer measure's by name.
    combine:
        ``combine(x, y)`` returns ONE combined value; usually a parameter
        type such as ``Binary``, which is then the output type.
    split:
        ``split(value) -> (x, y)``, the inverse of ``combine``. It is derived
        for a parameter type with two fields. Without it the product samples
        but has no density.

    The structure is kept: nothing is discretized. The log density is
    ``log mu(x) + log K(y | x)``, which assumes that ``combine`` only
    assembles coordinates (no Jacobian). Transport concatenates the uniform
    coordinates of the outer measure and the kernel, when both have one and
    the kernel is a distribution. The product is normalized when both
    factors are.
    """

    _category = "Product measure"

    outer: Any
    kernel: Any
    combine: Any = None
    split: Any = None
    on: Any = None

    display_name = "Product"

    def __post_init__(self):
        if not callable(self.combine):
            raise TypeError("combine must be a callable or a parameter type")
        from ..numerics.measure import DiscreteMeasure

        if isinstance(self.outer, DiscreteMeasure):
            self._discrete_outer = True
            outer_type = type(self.outer.points)
        else:
            self._discrete_outer = False
            self.outer = as_distribution(self.outer, "The outer measure")
            _check_component("The outer measure", self.outer)
            outer_type = self.outer._output_type()
        kernel = self.kernel
        remaining = None
        if isinstance(kernel, ConditionalDistribution) or not callable(kernel):
            kernel = as_distribution(kernel, "The kernel")
            _check_component("The kernel", kernel)
            ks = kernel._condition_schema()
            if ks.kind == "none":
                mode = "independent"
            elif ks.kind == "single":
                mode = "single"
            elif ks.kind == "mapping":
                mode = "mapping"
                types = dict(zip(ks.names, ks.types))
                if self.on is None:
                    hits = [n for n, t in types.items() if t is outer_type and t is not None]
                    if len(hits) != 1:
                        raise TypeError(
                            f"Cannot tell which condition of the kernel ({list(types)}) "
                            "receives the outer value; pass on='name'"
                        )
                    self.on = hits[0]
                if self.on not in types:
                    raise TypeError(f"The kernel has no condition {self.on!r}")
                remaining = {n: t for n, t in types.items() if n != self.on} or None
            else:
                raise TypeError(
                    "A kernel with several positional conditions is ambiguous; "
                    "give it a mapping condition schema"
                )
        else:
            mode = "function"
        self.kernel = kernel
        self._mode = mode
        if self.split is None and is_parameter_type(self.combine):
            self.split = _field_split(self.combine)
        outer_schema = Schema("none") if self._discrete_outer else self.outer._condition_schema()
        self._conditions = _union([
            ("the outer measure", outer_schema),
            ("the kernel", Schema.from_type(remaining)),
        ])
        self._kernel_conditions = remaining
        _check_names(self._output_schema(), self._condition_schema())

    def _output_type(self):
        return self.combine if is_parameter_type(self.combine) else Any

    def _condition_type(self):
        return self._conditions

    # --------------------------------------------------------
    # The kernel at ONE outer value
    # --------------------------------------------------------

    def kernel_at(self, x, *args, **kwargs):
        """The distribution K(. | x) for ONE outer value and ONE set of conditions."""
        conds, context = _split_conditions(self._condition_schema(), args, dict(kwargs))
        d, values = self._kernel_at(x, conds)
        if not values:
            return d
        c_args, c_kwargs = d._condition_schema().arguments(values)
        return d.condition(*c_args, **c_kwargs)

    def _kernel_at(self, x, conds):
        """``(distribution, its condition values)`` at ONE x."""
        mode = self._mode
        if mode == "independent":
            return self.kernel, ()
        if mode == "single":
            return self.kernel, (x,)
        if mode == "mapping":
            given = dict(conds) if isinstance(conds, dict) else {}
            given[self.on] = x
            return self.kernel, tuple(given[n] for n in self.kernel._condition_schema().names)
        return as_distribution(self.kernel(x), "The kernel's result"), ()

    # --------------------------------------------------------
    # Single methods
    # --------------------------------------------------------

    def sample_single(self, *args, key, **kwargs):
        """Given ONE set of conditions and ONE key, draw x from the outer
        measure, then y from the kernel at x, and return combine(x, y)."""
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        k_outer, k_kernel = jax.random.split(key)
        x = _sample_component(
            self.outer, _component_conditions(self.outer, conds), k_outer, context
        )
        d, values = self._kernel_at(x, conds)
        y = _sample_component(d, values, k_kernel, context)
        return self.combine(x, y)

    def logpdf_single(self, *args, **kwargs):
        """Given ONE value and ONE set of conditions, return
        log mu(x) + log K(y | x) with (x, y) = split(value)."""
        data, args, kwargs = _split_data(self._output_schema(), args, kwargs)
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        x, y = self.split(data[0])
        lp = _logpdf_component(
            self.outer, (x,), _component_conditions(self.outer, conds), context
        )
        d, values = self._kernel_at(x, conds)
        return lp + _logpdf_component(d, (y,), values, context)

    @property
    def unit_dim(self):
        if self._mode == "function" or self._discrete_outer:
            return None
        a, b = self.outer.unit_dim, self.kernel.unit_dim
        return None if a is None or b is None else a + b

    def from_unit_single(self, u, *args, **kwargs):
        """Given ONE unit-cube point, map its first coordinates through the
        outer measure and the rest through the kernel at that x."""
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        n = self.outer.unit_dim
        x = _from_unit_component(
            self.outer, _component_conditions(self.outer, conds), u[:n], context
        )
        d, values = self._kernel_at(x, conds)
        return self.combine(x, _from_unit_component(d, values, u[n:], context))

    # --------------------------------------------------------
    # Capabilities
    # --------------------------------------------------------

    @property
    def normalized(self):
        k = True if self._mode == "function" else self.kernel.normalized
        return bool(self.outer.normalized and k)

    def _factors(self):
        out = [(f"Outer: {self.outer._display_title()}", self.outer)]
        if self._mode != "function":
            out.append((f"Kernel: {self.kernel._display_title()}", self.kernel))
        return out

    def _kernel_label(self):
        return _fn_name(self.kernel) if self._mode == "function" else self.kernel._display_title()

    def _own_capabilities(self):
        if self._discrete_outer:
            return set()
        caps = {"sample", "logpdf", "transport"}
        for _, c in self._factors():
            caps &= set(c.capabilities)
        if self.split is None:
            caps.discard("logpdf")
        if self._mode == "function":
            caps.discard("transport")
        return caps

    def _capability_children(self, capability):
        return [] if self._discrete_outer else self._factors()

    def _capability_reason(self, capability):
        if self._discrete_outer:
            return (
                "has a discrete outer measure; integrate it with ai.integrate or "
                "ai.product(..., rule=...), which discretizes the kernel at every point."
            )
        if capability == "logpdf" and self.split is None:
            return (
                "assembles its value with a function that has no inverse; "
                "pass split= (value -> (x, y)) to evaluate densities."
            )
        if capability == "transport" and self._mode == "function":
            return (
                "has a kernel given as a function, so the number of uniform "
                "coordinates of the kernel is unknown; give the kernel as a "
                "conditional distribution."
            )
        return None

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    def _kernel_tex(self):
        if self._mode == "function":
            return r"K(y \mid x)"
        return _factor_tex(self.kernel)

    def _display_density(self, cond_tex, out_tex):
        lhs = super()._display_density(cond_tex, out_tex)
        outer = r"\mu(x)" if self._discrete_outer else _factor_tex(self.outer)
        return lhs + " = " + outer + r"\, " + self._kernel_tex()

    def _display_model(self):
        items = [("outer measure", self.outer)]
        if self._mode != "function":
            items.append(("kernel", self.kernel))
        return "".join(
            section(f"The {label}: {c._display_title()}", c._repr_html_())
            for label, c in items
        )

    def _sector(self, label, m):
        kind = getattr(m, "_sector_kind", lambda: "continuous")()
        return f"{m._display_title()} ({kind})"

    def _internal_layouts(self):
        out = {"outer measure": self._sector("outer", self.outer)}
        if self._mode == "function":
            out["kernel"] = f"{_fn_name(self.kernel)} (a function of x)"
        else:
            out["kernel"] = self._sector("kernel", self.kernel)
        return out

    def _construction(self):
        k = _fn_name(self.kernel) if self._mode == "function" else self.kernel._display_title()
        return (f"Product of {self.outer._display_title()} and {k}, "
                f"combined by {_fn_name(self.combine)}",)

    def _display_config(self):
        out = {
            "combine": _fn_name(self.combine),
            "split": _fn_name(self.split) if self.split is not None else "none (no density)",
        }
        if self._mode == "function":
            out["kernel"] = _fn_name(self.kernel)
        if self._mode == "mapping":
            out["kernel receives x as"] = self.on
        return out


# ============================================================
# Mixture
# ============================================================

def _signature(fn):
    """``(required argument names, takes **kwargs)``; None if unreadable."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return None
    kinds = inspect.Parameter
    names = tuple(
        p.name for p in params
        if p.default is p.empty
        and p.kind in (kinds.POSITIONAL_ONLY, kinds.POSITIONAL_OR_KEYWORD, kinds.KEYWORD_ONLY)
    )
    return names, any(p.kind is kinds.VAR_KEYWORD for p in params)


def _is_concrete(x):
    return not isinstance(x, jax.core.Tracer)


def _component_view(mix):
    """
    ``(leaves, treedef, positions)`` for ONE mixture's batch of components.

    ``positions[i]`` is the index of the component axis in leaf ``i``, or
    None for a leaf shared by every component. Inside a mapped call the
    components arrive stripped of their names; the mixture recorded the
    remaining axes of each leaf when it was stripped.
    """
    names = mix.__dict__.get("_ai_component_names")
    comps = mix.components
    if names is None:
        lay = comps._ai_layout()
        extra = [n for n in lay.names if n != mix.axis]
        if extra:
            raise _axes.AxisError(
                f"The mixture's components have batch axes {extra} besides "
                f"{mix.axis!r}; use the mixture's batched methods (sample, "
                "logpdf), which map over them"
            )
        comps, names = comps._ai_strip(lay.names)
    leaves, treedef = jax.tree_util.tree_flatten(comps)
    positions = [n.index(mix.axis) if mix.axis in n else None for n in names]
    return leaves, treedef, positions


def _select_component(mix, k):
    """ONE component (index ``k``, possibly traced) of a homogeneous mixture."""
    leaves, treedef, positions = _component_view(mix)
    return treedef.unflatten([
        x if p is None else jnp.take(x, k, axis=p) for x, p in zip(leaves, positions)
    ])


def _over_components(mix, fn):
    """``fn(component)`` for every component of a homogeneous mixture, stacked."""
    leaves, treedef, positions = _component_view(mix)
    mapped = [i for i, p in enumerate(positions) if p is not None]
    if not mapped:
        one = fn(treedef.unflatten(leaves))
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (mix.n_components,) + jnp.shape(x)), one)

    def body(*values):
        current = list(leaves)
        for i, v in zip(mapped, values):
            current[i] = v
        return fn(treedef.unflatten(current))

    in_axes = tuple(positions[i] for i in mapped)
    return jax.vmap(body, in_axes=in_axes)(*[leaves[i] for i in mapped])


def _component_batch(mix, name=None):
    """The components of ONE homogeneous mixture as a distribution batched
    along the named axis ``name`` (default: the mixture's own axis)."""
    leaves, treedef, positions = _component_view(mix)
    K = mix._K
    new = []
    for x, p in zip(leaves, positions):
        if p is not None:
            x = jnp.moveaxis(x, p, 0)
        elif isinstance(x, (jax.Array, np.ndarray, np.generic, float, int)):
            x = jnp.broadcast_to(x, (K,) + jnp.shape(x))
        new.append(x)
    return treedef.unflatten(new)._ai_restore(
        _axes.AxisLayout((name or mix.axis,), (K,))
    )


@dataclass(eq=False)
class MixtureDistribution(ConditionalDistribution):
    """
    Mixture p(x | c) = sum_k w_k(c) p_k(x | c) over one output type.

    The mixture consumes its component axis ``axis``: the result describes
    ONE value, whatever the number of components.

    components:
        Either a sequence or a mapping of distributions (heterogeneous
        components; NumPyro distributions are wrapped), or ONE batched
        distribution with the named axis ``axis`` (homogeneous components,
        for example made by ``ai.map`` or ``ai.stack``). A mapping's keys
        label the components in displays and errors. Homogeneous components
        may carry further named axes, such as ``event``; the mixture then
        has those axes.
    weights:
        Probabilities: an array of shape (K,), a ``NamedArray`` with the
        axis ``axis`` (and possibly other axes, which become axes of the
        mixture), a mapping keyed like the components, or a callable of the
        conditions returning one of these for ONE object. A fixed array is
        checked to be finite, nonnegative and normalized (within 1e-6); a
        callable's result is used as returned.
    logits:
        Unnormalized log weights in the same forms, turned into weights by a
        softmax. Exactly one of ``weights`` and ``logits`` is given.
    parameter_type:
        The condition type. By default it is the union of the components'
        condition types; when that is a mapping or empty, the required
        argument names of a weight or logit callable are added as untyped
        conditions. A callable is called with the conditions it names
        (positionally for single and tuple schemas).
    axis:
        Name of the component axis (default ``"component"``).
    support:
        ``{path: constraint}`` returned by ``leaf_supports``. By default the
        components' own leaf supports are used when they all give them; they
        must then be equal.

    Every component must have the same output type and draw objects of the
    same pytree structure and leaf shapes. Sampling draws one label per
    object and returns that component's complete draw, so every field of
    one draw comes from the same component. Heterogeneous components are
    all sampled (component k with ``fold_in``); a homogeneous batch samples
    only the selected component. The log density marginalizes the label
    with ``logsumexp``, so it is differentiable with respect to the
    weights, the logits and the conditions. A mixture has no transport.
    """

    _category = "Mixture"

    components: Any
    weights: Any = None
    logits: Any = None
    parameter_type: Any = None
    support: Any = None
    axis: Any = None

    display_name = "Mixture"

    def graph(self):
        """The DAG of the mixture: conditions -> weights, components -> output."""
        from ..graph import mixture_graph
        return mixture_graph(self)

    def __post_init__(self):
        comps = self.components
        self._labels = None
        weights = self.weights if self.logits is None else self.logits
        if isinstance(comps, ConditionalDistribution):
            layout = comps._ai_layout()
            if self.axis is None and layout is not None:
                # The component axis: the only axis, or the one called "component".
                if layout.ndim == 1:
                    self.axis = layout.names[0]
                elif "component" in layout:
                    self.axis = layout.key("component")
        elif self.axis is None:
            if isinstance(weights, _axes.NamedArray) and len(weights.axes) == 1:
                self.axis = weights.axes[0]
            else:
                self.axis = _axes.Axis.auto("component")
        if isinstance(comps, ConditionalDistribution):
            if layout is not None and self.axis is not None and self.axis in layout:
                self.axis = layout.key(self.axis)
            self._homogeneous = True
            if layout is None or self.axis is None or self.axis not in layout:
                raise _axes.AxisError(
                    f"A single distribution as mixture components needs a named "
                    f"component axis ({_axes.axis_name(self.axis) if self.axis else 'axis='}); it has "
                    f"{None if layout is None else layout.names}. Give a "
                    "sequence of components, or name the axis with axis=..."
                )
            self._K = layout.size(self.axis)
            _check_component("The components", comps)
        else:
            self._homogeneous = False
            if isinstance(comps, Mapping):
                self._labels = tuple(comps)
                comps = tuple(comps.values())
            comps = tuple(
                as_distribution(c, f"Component {k}") for k, c in enumerate(comps)
            )
            self.components = comps
            self._K = len(comps)
            if not self._K:
                raise ValueError("A mixture needs at least one component")
            for k, c in enumerate(comps):
                _check_component(f"Component {k}", c)
                if k and c._output_type() != comps[0]._output_type():
                    raise TypeError(
                        f"Mixture components must have the same output type: "
                        f"component 0 has {_type_name(comps[0]._output_type())}, "
                        f"component {k} has {_type_name(c._output_type())}"
                    )
        if (self.weights is None) == (self.logits is None):
            raise ValueError("Give exactly one of weights and logits")
        name = "weights" if self.logits is None else "logits"
        fn = self._checked_weights(name, self.weights if self.logits is None else self.logits)
        setattr(self, name, fn)
        self._fn_signature = (
            _signature(fn) if callable(fn) and not _axes.is_unit(fn) else None
        )
        self._conditions = self._join_conditions(fn)
        _check_names(self._output_schema(), self._condition_schema())
        if self.support is not None:
            self._supports = dict(self.support)
        elif self._homogeneous:
            self._supports = None
        else:
            supports = [_supports_of(c) for c in self.components]
            self._supports = (
                None if any(s is None for s in supports) else _union_supports(supports)
            )
        if not self._homogeneous:
            self._check_shapes_now()

    @property
    def n_components(self):
        """The number of components K."""
        return self._K

    def _items(self):
        """``[(label, component)]``; one entry for a homogeneous batch."""
        if self._homogeneous:
            return [(self.axis, self.components)]
        labels = self._labels or tuple(range(1, self._K + 1))
        return list(zip(labels, self.components))

    def _checked_weights(self, name, fn):
        K = self._K
        if isinstance(fn, Mapping):
            if self._labels is None or set(fn) != set(self._labels):
                raise ValueError(
                    f"{name} given as a mapping must have the components' labels "
                    f"{self._labels}"
                )
            fn = jnp.stack([jnp.asarray(fn[n]) for n in self._labels])
        if isinstance(fn, _axes.NamedArray):
            if self.axis not in fn.axes:
                raise _axes.AxisError(
                    f"{name} has axes {fn.axes} but not the component axis {self.axis!r}"
                )
            if fn.layout.size(self.axis) != K:
                raise _axes.AxisError(
                    f"{name} has {fn.layout.size(self.axis)} entries along {_axes.axis_name(self.axis)!r} "
                    f"for {K} components"
                )
            if fn.core_shape:
                raise ValueError(
                    f"{name} must have only named axes, got trailing shape {fn.core_shape}"
                )
            if name == "weights" and _is_concrete(fn.values):
                w = np.moveaxis(np.asarray(fn.values), fn.layout.index(self.axis), -1)
                self._check_probabilities(w)
            return fn
        if callable(fn):
            return fn
        fn = jnp.asarray(fn)
        if fn.shape != (K,):
            raise ValueError(
                f"{name} must have shape ({K},) for {K} components, got "
                f"{fn.shape}; pass a NamedArray or a callable for weights that vary"
            )
        if name == "weights" and _is_concrete(fn):
            self._check_probabilities(np.asarray(fn))
        return fn

    @staticmethod
    def _check_probabilities(w):
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError(f"weights must be finite and nonnegative, got {w}")
        if np.any(np.abs(w.sum(-1) - 1) > 1e-6):
            raise ValueError(f"weights must sum to one, got {w.sum(-1)}")

    # --------------------------------------------------------
    # Named axes: the component axis is consumed
    # --------------------------------------------------------

    def _ai_layout(self):
        layout = super()._ai_layout()
        return layout.drop(self.axis) if self.axis in layout else layout

    def _ai_strip(self, names):
        stripped, leaf_names = super()._ai_strip(names)
        if self._homogeneous:
            lay = self.components._ai_layout()
            _, comp_names = self.components._ai_strip(lay.names)
            mine = set(self._ai_layout().names)
            stripped.__dict__["_ai_component_names"] = tuple(
                tuple(n for n in ln if n not in mine) for ln in comp_names
            )
        return stripped, leaf_names

    # --------------------------------------------------------
    # Conditions and weights
    # --------------------------------------------------------

    def _component_schemas(self):
        return [(f"component {label}", c._condition_schema()) for label, c in self._items()]

    def _join_conditions(self, fn):
        parts = self._component_schemas()
        joined = _union(parts)
        sig = self._fn_signature
        if self.parameter_type is not None:
            given = Schema.from_type(self.parameter_type)
            merged = Schema.from_type(_union([("parameter_type", given), *parts]))
            if merged.names != given.names or merged.positional_arity != given.positional_arity:
                raise TypeError(
                    "parameter_type must name every condition of the components"
                )
            joined = self.parameter_type
        elif sig is not None and Schema.from_type(joined).kind in ("none", "mapping"):
            extra = {n: Any for n in sig[0] if n not in (joined or {})}
            joined = {**(joined or {}), **extra} or None
        schema = Schema.from_type(joined)
        if sig is not None:
            names = sig[0]
            if schema.kind == "mapping":
                missing = [n for n in names if n not in schema.names]
            else:
                missing = list(names[schema.positional_arity:])
            if missing:
                raise TypeError(
                    f"The weight function needs {missing}, which are not "
                    "conditions of the mixture"
                )
        return joined

    def _condition_type(self):
        return self._conditions

    def _output_type(self):
        c = self.components if self._homogeneous else self.components[0]
        return c._output_type()

    def _call_fn(self, fn, conds):
        if not isinstance(conds, dict):
            return fn(*conds)
        sig = self._fn_signature
        if sig is None or sig[1]:
            return fn(**conds)
        return fn(**{n: conds[n] for n in sig[0]})

    def _log_weights(self, conds):
        """``(log weights, weights or None)`` for one object."""
        K = self._K
        fn = self.weights if self.logits is None else self.logits
        v = self._call_fn(fn, conds) if callable(fn) and not _axes.is_unit(fn) else fn
        if isinstance(v, Mapping) and self._labels is not None:
            v = jnp.stack([jnp.asarray(v[n]) for n in self._labels])
        if isinstance(v, _axes.NamedArray):
            extra = [n for n in v.axes if n != self.axis]
            if extra:
                raise _axes.AxisError(
                    f"The mixture weights for one object have axes {extra}; "
                    f"only {self.axis!r} is allowed"
                )
            v = v.values
        v = jnp.asarray(v)
        if v.shape != (K,):
            raise ValueError(
                f"The mixture weights for one object must have shape ({K},), got {v.shape}"
            )
        if self.logits is not None:
            return jax.nn.log_softmax(v), None
        return jnp.log(v), v

    # --------------------------------------------------------
    # Draw shapes
    # --------------------------------------------------------

    @staticmethod
    def _check_draws(draws):
        def describe(d):
            leaves, tree = jax.tree.flatten(d)
            return tree, [tuple(getattr(x, "shape", np.shape(x))) for x in leaves]

        first = describe(draws[0])
        for k, d in enumerate(draws[1:], start=1):
            this = describe(d)
            if this != first:
                raise TypeError(
                    "Mixture components must draw objects with the same "
                    f"structure and leaf shapes: component 0 draws {first[0]} "
                    f"with shapes {first[1]}, component {k} draws {this[0]} "
                    f"with shapes {this[1]}"
                )

    def _check_shapes_now(self):
        """Compare the draws with ``jax.eval_shape`` when the conditions allow."""
        shapes = []
        for c in self.components:
            if "sample" not in c.capabilities:
                return
            dummies = _dummy_conditions(c)
            if dummies is None:
                return
            try:
                shapes.append(jax.eval_shape(
                    lambda k, c=c, d=dummies: _sample_component(c, d, k, {}),
                    jax.random.key(0),
                ))
            except Exception:  # needs context or other inputs: checked when sampling
                return
        self._check_draws(shapes)

    # --------------------------------------------------------
    # Single methods
    # --------------------------------------------------------

    def sample_single(self, *args, key, **kwargs):
        """Given ONE set of conditions and ONE key, pick ONE component by
        the weights and return its draw."""
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        k_label, k_draw = jax.random.split(key)
        label = jax.random.categorical(k_label, self._log_weights(conds)[0])
        if self._homogeneous:
            c = _select_component(self, label)
            return _sample_component(c, _component_conditions(c, conds), k_draw, context)
        draws = [
            _sample_component(
                c, _component_conditions(c, conds), jax.random.fold_in(k_draw, k), context
            )
            for k, c in enumerate(self.components)
        ]
        self._check_draws(draws)
        return jax.tree.map(lambda *xs: jnp.stack(xs)[label], *draws)

    def logpdf_single(self, *args, **kwargs):
        """Given ONE value and ONE set of conditions, return ONE log density,
        log sum_k w_k p_k(x)."""
        data, args, kwargs = _split_data(self._output_schema(), args, kwargs)
        conds, context = _split_conditions(self._condition_schema(), args, kwargs)
        if self._homogeneous:
            lp = _over_components(
                self,
                lambda c: _logpdf_component(c, data, _component_conditions(c, conds), context),
            )
        else:
            lp = jnp.stack([
                _logpdf_component(c, data, _component_conditions(c, conds), context)
                for c in self.components
            ])
        log_w, w = self._log_weights(conds)
        # With weights, b=w keeps the gradient finite at a zero weight.
        return logsumexp(lp, b=w) if w is not None else logsumexp(lp + log_w)

    # --------------------------------------------------------
    # Capabilities
    # --------------------------------------------------------

    def _own_capabilities(self):
        caps = {"sample", "logpdf"}
        for _, c in self._items():
            caps &= set(c.capabilities)
        return caps

    def _capability_children(self, capability):
        if capability == "transport":
            return []
        return [(_component_label(label), c) for label, c in self._items()]

    def _capability_reason(self, capability):
        if capability == "transport":
            return (
                "has no transport: choosing a component is a discontinuous "
                "function of the uniform coordinates. Integrate over the "
                "components explicitly with ai.Stratified(rule=...) instead."
            )
        return None

    def as_generative(self, hyperparameter_type=None, external=(), *,
                      conditioned_on=None):
        """
        A mixture of structured distributions over the same fields, drawn by
        fixed-bank transport. See :mod:`astroinfer.distributions.transport`.
        """
        from .transport import as_generative

        return as_generative(self, hyperparameter_type, external,
                             conditioned_on=conditioned_on)

    def leaf_supports(self):
        """
        ``{path: constraint}`` shared by every component, or None.

        This is ``support`` if given; otherwise the components' common leaf
        supports when every component has a ``leaf_supports`` method giving a
        dict (checked to be equal at construction); otherwise None.
        """
        return None if self._supports is None else dict(self._supports)

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    def _weight_fn(self):
        return self.weights if self.logits is None else self.logits

    def _display_density(self, cond_tex, out_tex):
        lhs = super()._display_density(cond_tex, out_tex)
        given = r"\mid " + cond_tex if cond_tex else ""
        fn = self._weight_fn()
        varying = callable(fn) and not _axes.is_unit(fn)
        w = r"w_k(" + cond_tex + ")" if cond_tex and varying else "w_k"
        return (
            lhs + rf" = \sum_{{k=1}}^{{{self._K}}} {w}\, "
            r"p_k\!\left(" + out_tex + given + r"\right)"
        )

    def _display_equations(self):
        fn = self._weight_fn()
        if isinstance(fn, _axes.NamedArray):
            others = [n for n in fn.axes if n != self.axis]
            value = r"w_k \text{ along } \mathtt{" + self.axis.replace("_", r"\_") + "}"
            if others:
                value += r", \text{ batched over } " + ", ".join(
                    r"\mathtt{" + n.replace("_", r"\_") + "}" for n in others
                )
            return [value]
        if callable(fn):
            name = _fn_name(fn)
            value = "f" if name == "<lambda>" else r"\mathtt{" + name.replace("_", r"\_") + "}"
            value += "(" + self._display_tex()[0] + ")"
            if fn is self.logits:
                value = r"\mathrm{softmax}(" + value + ")"
            return [r"w = " + value]
        try:
            values = ", ".join(f"{v:.4g}" for v in np.asarray(fn))
        except Exception:  # noqa: BLE001 - traced values
            return [r"w = (\ldots)"]
        if fn is self.logits:
            return [r"w = \mathrm{softmax}(" + values + ")"]
        return [r"w = (" + values + ")"]

    def _display_model(self):
        if self._homogeneous:
            c = self.components
            return math_block(self._display_equations()) + section(
                f"Components along {self.axis} ({self._K}): {c._display_title()}",
                c._repr_html_(),
            )
        return _component_sections(self._items(), self._display_equations())

    def _internal_layouts(self):
        kind = "one batched distribution" if self._homogeneous else "listed components"
        return {
            "component axis": f"{self.axis} = {self._K}, consumed by the mixture ({kind})"
        }

    def _construction(self):
        return (f"Mixture of {self._K} components along {self.axis!r}",)

    def _display_config(self):
        fn = self._weight_fn()
        name = "weights" if self.logits is None else "logits"
        if isinstance(fn, _axes.NamedArray):
            shown = f"NamedArray{fn.sizes}"
        elif callable(fn):
            shown = _fn_name(fn)
        else:
            try:
                shown = np.asarray(fn)
            except Exception:  # noqa: BLE001 - traced values
                shown = "traced"
        out = {"components": self._K, "component axis": self.axis, name: shown}
        if self.support is not None:
            out["support"] = ", ".join(f"{p}: {v}" for p, v in self.support.items())
        return out


def _component_label(label):
    return f"Component {label}" if isinstance(label, int) else str(label)


def mixture(components, weights=None, logits=None, parameter_type=None, *,
            axis=None, support=None):
    """
    The mixture sum_k w_k p_k(x | c), which consumes the component axis.

    ``components`` is a sequence or mapping of distributions, or ONE
    distribution batched along the named axis ``axis``. Give exactly one of
    ``weights`` (probabilities) and ``logits``: an array of shape (K,), a
    ``NamedArray`` with the axis ``axis``, or a callable of the conditions.
    See :class:`MixtureDistribution`.
    """
    return MixtureDistribution(
        components, weights=weights, logits=logits,
        parameter_type=parameter_type, support=support, axis=axis,
    )
