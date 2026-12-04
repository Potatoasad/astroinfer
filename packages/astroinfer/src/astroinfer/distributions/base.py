"""Conditional distributions p(x | c) written from unbatched methods.

Users subclass ``ConditionalDistribution``, declare ``data_type`` (the
output x) and ``parameter_type`` (the conditions c), and write the
unbatched law:

    sample_single(*conditions, key=key, **context)  -> one x
    logpdf_single(*data, *conditions, **context)    -> one scalar

where the arguments follow the schema of each type (see
:mod:`astroinfer.distributions.schema`); mapping parts arrive as keywords.
The base class batches them through ``ai.map``, binds conditions
(``.condition``) and draws the notebook display. Randomness is always
explicit: ``sample`` takes a key, and nothing stores one.

Distributions are immutable JAX pytrees. Fields holding arrays, parameter
dataclasses, NamedArrays, other distributions or NumPyro distributions are
dynamic leaves; every other field (numbers, strings, callables, types) is
static configuration. Pass ``jnp`` arrays for values that should be traced.

Batching rule with named axes: same names pair, different names cross,
missing axes are shared (see :mod:`astroinfer.axes`). A distribution may
itself carry batch axes (for example one returned by ``ai.map``); its
methods then map over them too.

Batching rule without names: an argument is batched if it is a ``Parameters`` instance
(dicts and DataFrames are first coerced for arguments declared with a
parameter type). Every other argument, such as a float, a plain array or a
dict of hyperparameters, reaches every single call whole. Conditions
broadcast among themselves as in NumPy. A condition with fewer batch axes
than the data is padded with trailing length-1 axes, so its axes line up
with the leading data axes, and the result then broadcasts with the data.
``sample`` appends its sample axes ``N`` after the condition batch axes, so
``d.logpdf(d.sample(c, N=n), c)`` always lines up.
"""
import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from html import escape
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..display import (
    MethodDescription,
    ObjectDescription,
    RichDisplay,
    dataclass_configuration,
    describe_value,
    details_open,
    first_paragraph,
    html_value,
    implemented_methods,
    inline_math,
    kv_table,
    math_block,
    method_row,
)
from .. import _closures
from .. import axes as _axes
from ..parameters import Parameters
from .schema import Schema, batch_shape


def _vmapped(fn, batch_shape, in_axes=0):
    for _ in batch_shape:
        fn = jax.vmap(fn, in_axes=in_axes)
    return fn


# ============================================================
# Batching helpers (shared by every distribution)
# ============================================================

def call_sample_single(fn, schema, values, key, **context):
    """``fn(*conditions, key=key, **context)`` for one element.

    The key goes by keyword when ``fn`` has a parameter named ``key`` (or the
    conditions are keywords). Otherwise it goes positionally after the
    conditions, so subclasses written as ``sample_single(self, theta, rng)``
    keep working.
    """
    args, kwargs = schema.arguments(values)
    try:
        by_name = "key" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        by_name = True
    if by_name or kwargs:
        return fn(*args, **kwargs, key=key, **context)
    return fn(*args, key, **context)


def sample_shape(N):
    """The sample axes for ``N``: None -> (), int -> (N,), tuple as given."""
    if N is None:
        return ()
    shape = (N,) if isinstance(N, (int, np.integer)) else tuple(N)
    if not all(isinstance(n, (int, np.integer)) and n >= 1 for n in shape):
        raise ValueError("N must be a positive integer or a tuple of them")
    return tuple(int(n) for n in shape)


def broadcast_batch(values):
    """Broadcast batch shape of the batched values; () if there are none."""
    shapes = [s for s in map(batch_shape, values) if s is not None]
    return np.broadcast_shapes(*shapes) if shapes else ()


def broadcast_values(values, shape):
    """Broadcast every batched value to ``shape``; others are unchanged."""
    return tuple(
        v.broadcast(shape) if isinstance(v, Parameters) else v for v in values
    )


def _reshape_values(values, own, shape):
    return tuple(
        v.broadcast(own).reshape_batch(shape) if isinstance(v, Parameters) else v
        for v in values
    )


def combine_batches(data, conditions, *, outer=False):
    """
    Align data and condition values under the batching rule.

    Returns ``(data, conditions, shape)`` with every batched value
    broadcast to ``shape``. With ``outer=True`` every data element is
    paired with every condition element, condition axes first.
    """
    ds, cs = broadcast_batch(data), broadcast_batch(conditions)
    if outer:
        data = _reshape_values(data, ds, (1,) * len(cs) + ds)
        conditions = _reshape_values(conditions, cs, cs + (1,) * len(ds))
    elif len(cs) < len(ds):
        conditions = _reshape_values(
            conditions, cs, cs + (1,) * (len(ds) - len(cs))
        )
    try:
        shape = np.broadcast_shapes(
            broadcast_batch(data), broadcast_batch(conditions)
        )
    except ValueError:
        raise ValueError(
            f"The data batch shape {ds} must start with the condition batch "
            f"shape {cs}, up to broadcasting"
        ) from None
    return (
        broadcast_values(data, shape),
        broadcast_values(conditions, shape),
        shape,
    )


def over_batch(fn, values, shape, keys=None, sample_axes=()):
    """
    Call ``fn(values, key)`` once per batch element.

    Batched values must have batch shape ``shape``; they are mapped over
    and the others are closed over, so ``jax.vmap`` only ever sees
    positional arguments. ``keys`` (if given) has shape
    ``shape + sample_axes``; the trailing sample axes map over the keys
    only.
    """
    idx = [i for i, v in enumerate(values) if isinstance(v, Parameters)]

    def one(batched, key):
        vals = list(values)
        for i, v in zip(idx, batched):
            vals[i] = v
        return fn(tuple(vals), key)

    f = _vmapped(one, sample_axes, in_axes=(None, 0))
    return _vmapped(f, shape)(tuple(values[i] for i in idx), keys)


# ============================================================
# Distributions as pytrees
# ============================================================

class _Static:
    """A static field value, compared by equality when possible, else identity."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return _stable_hash(self.value)

    def __eq__(self, other):
        if not isinstance(other, _Static):
            return NotImplemented
        if self.value is other.value:
            return True
        try:
            return bool(self.value == other.value)
        except Exception:  # noqa: BLE001 - arrays, unhashables
            return False


def _stable_hash(value, depth=0):
    """A hash consistent with equality for nested static configuration:
    containers hash by content, so equal configurations of two instances
    hash alike (and jit does not recompile)."""
    try:
        return hash(value)
    except TypeError:
        pass
    if depth > 8:
        return hash(type(value).__name__)
    if isinstance(value, dict):
        return hash(tuple(sorted(
            (repr(k), _stable_hash(v, depth + 1)) for k, v in value.items()
        )))
    if isinstance(value, (list, tuple)):
        return hash(tuple(_stable_hash(v, depth + 1) for v in value))
    return hash(type(value).__name__)


def _is_dynamic(value):
    """True for values that hold numbers a JAX transformation should see."""
    from numpyro.distributions import Distribution as _NumPyroDistribution

    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        return True
    if _axes.is_unit(value) or isinstance(value, _NumPyroDistribution):
        return True
    if isinstance(value, (tuple, list, dict)):
        leaves = jax.tree_util.tree_leaves(value, is_leaf=_axes.is_unit)
        return any(_is_dynamic(v) for v in leaves)
    return False


def _refers_to(value, obj, depth=0):
    """True if ``value`` contains ``obj`` itself (a cache pointing back)."""
    if value is obj:
        return True
    if depth > 6:
        return False
    if _closures.is_function(value):
        return any(_refers_to(v, obj, depth + 1) for v in _closures._cells(value))
    if isinstance(value, (tuple, list)):
        return any(_refers_to(v, obj, depth + 1) for v in value)
    if isinstance(value, dict):
        return any(_refers_to(v, obj, depth + 1) for v in value.values())
    return False


def _flatten_distribution(obj):
    """
    Dynamic fields become children; the rest are static. Attributes that
    contain the object itself (derived caches such as a structured
    distribution's unit records) are static too.
    """
    d = obj.__dict__
    names = sorted(d)
    dyn = tuple(
        n for n in names
        if (_is_dynamic(d[n]) or _closures.is_function(d[n])) and not _refers_to(d[n], obj)
    )
    static = tuple((n, _Static(d[n])) for n in names if n not in dyn)
    return tuple(_closures.wrap(d[n]) for n in dyn), (dyn, static)


def _unflatten_distribution(cls, aux, children):
    dyn, static = aux
    obj = object.__new__(cls)
    for n, v in static:
        obj.__dict__[n] = v.value
    for n, v in zip(dyn, children):
        obj.__dict__[n] = _closures.unwrap(v)
    return obj


def _register(cls):
    jax.tree_util.register_pytree_node(
        cls,
        _flatten_distribution,
        lambda aux, children: _unflatten_distribution(cls, aux, children),
    )


def _is_array(x):
    return isinstance(x, (jax.Array, np.ndarray, np.generic))


def _any_named(values):
    """True if any value has named batch axes."""
    return any(
        _axes.is_unit(v) and (_axes.layout_of(v) or _axes.AxisLayout()).ndim
        for v in values
    )


def _split_context(context):
    """``(shared, named)``: context values with named batch axes are aligned."""
    named = {k: v for k, v in context.items() if _any_named((v,))}
    shared = {k: v for k, v in context.items() if k not in named}
    return shared, named


def _named_union(values, what):
    """Union of the named layouts of ``values``; unnamed batched values raise."""
    layouts = []
    for v in values:
        lay = _axes.layout_of(v)
        if lay is None:
            raise _axes.AxisError(
                f"Cannot {what} with both named and unnamed batched inputs; "
                "name the unnamed axes with ai.with_axes"
            )
        layouts.append(lay)
    return _axes.AxisLayout.union(*layouts, what=what)


def _any_unnamed_batched(values):
    """True if any value has batch axes without names."""
    return any(_axes.is_unit(v) and _axes.layout_of(v) is None for v in values)


def _strip(v):
    if _axes.is_unit(v):
        lay = _axes.layout_of(v)
        if lay is not None and lay.ndim:
            return _axes.with_axes(v, None)
    return v


def _positional_if_mixed(me, values, named_ctx):
    """With both named and unnamed batched inputs, give the unnamed ones the
    named axis when that is unambiguous (one named axis of the same length);
    otherwise raise and ask for names. Names are never dropped."""
    inputs = (me,) + tuple(values) + tuple(named_ctx.values())
    if not (_any_named(inputs) and _any_unnamed_batched(inputs)):
        return me, tuple(values), named_ctx
    layout = _axes.AxisLayout.union(*(
        _axes.layout_of(v) for v in inputs
        if _axes.is_unit(v) and _axes.layout_of(v) is not None
    ))

    def fix(v):
        if _axes.is_unit(v) and _axes.layout_of(v) is None:
            return _axes.name_like(v, layout)
        return v

    return fix(me), tuple(fix(v) for v in values), {k: fix(v) for k, v in named_ctx.items()}


def _positional_names(shape, prefix="__pos"):
    return tuple(f"{prefix}{k}" for k in range(len(shape)))


def _name_positional(values, names):
    """Give batched Parameters (already broadcast to ``names``) private names."""
    return tuple(
        v._with_names(names) if isinstance(v, Parameters) and v.batch_shape else v
        for v in values
    )


def _named_keys(rng, layout):
    """One independent key per element of ``layout``, as a NamedArray."""
    if not layout.ndim:
        return rng
    keys = jax.random.split(rng, prod(layout.shape)).reshape(layout.shape + rng.shape)
    return _axes.NamedArray(keys, layout.names)


def _check_names(out, cond):
    if out.kind == cond.kind == "mapping":
        shared = sorted(set(out.names) & set(cond.names))
        if shared:
            raise TypeError(
                f"Output and condition types share the names {shared}; both "
                "reach logpdf_single as keywords, so they must differ."
            )


# ============================================================
# Measures and capabilities
# ============================================================

CAPABILITIES = ("sample", "logpdf", "transport")

_CAPABILITY_WORDS = {
    "sample": "sampling",
    "logpdf": "density evaluation",
    "transport": "transport",
}

_CAPABILITY_NEEDS = {
    "sample": "sampling",
    "logpdf": "density evaluation",
    "transport": "a unit-cube transport",
}

_CAPABILITY_HINTS = {
    "sample": "Implement sample_single.",
    "logpdf": "Implement logpdf_single.",
    "transport": "Choose a compatible rule or implement from_unit_single.",
}


class CapabilityError(NotImplementedError):
    """An operation needs a capability (sampling, density, transport) that
    some object in a composition does not have. The message gives the path
    from the outermost object to the one lacking it."""


def _capability_path(obj, capability):
    """``[(label, obj), ...]`` from ``obj`` to the innermost object lacking
    ``capability`` (the last entry is the one to blame)."""
    path = [(obj._display_title(), obj)]
    while True:
        cur = path[-1][1]
        nxt = None
        for label, child in cur._capability_children(capability):
            if capability not in child.capabilities:
                nxt = (label, child)
                break
        if nxt is None:
            return path
        path.append(nxt)


def capability_error(obj, capability, purpose):
    """A ``CapabilityError`` for ``purpose`` naming the object to blame."""
    path = _capability_path(obj, capability)
    lines = [f"{purpose} requires {_CAPABILITY_NEEDS[capability]}.", ""]
    for depth, (label, _) in enumerate(path):
        lines.append("    " + "  " * depth + ("\u2192 " if depth else "") + label)
    culprit_label, culprit = path[-1]
    name = culprit._display_title()
    has = [_CAPABILITY_WORDS[c] for c in CAPABILITIES if c in culprit.capabilities]
    reason = culprit._capability_reason(capability)
    lines.append("")
    if reason:
        lines.append(f"{name} {reason}")
    elif has:
        lines.append(
            f"{name} supports {' and '.join(has)}, but does not implement "
            f"{_CAPABILITY_WORDS[capability]}."
        )
    else:
        lines.append(f"{name} does not implement {_CAPABILITY_WORDS[capability]}.")
    lines += ["", _CAPABILITY_HINTS[capability]]
    return CapabilityError("\n".join(lines))


class AxisPytree:
    """
    Mixin making instances immutable JAX pytrees that take part in named
    alignment (see :mod:`astroinfer.axes`).

    Fields holding arrays, parameter objects, NamedArrays, other such
    objects or NumPyro distributions are dynamic; every other field is
    static configuration. The batch axes are the union of the explicit axes
    (set by ``ai.map``, ``ai.stack`` or ``ai.with_axes``) and the named axes
    of the objects held. Distributions and numerical rules use it.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _register(cls)

    # ========================================================
    # Batch axes
    # ========================================================

    @property
    def batch_layout(self):
        """``AxisLayout`` of this object's batch axes (empty for ONE distribution)."""
        return self._ai_layout()

    @property
    def batch_axes(self):
        return self._ai_layout().names

    @property
    def batch_shape(self):
        return self._ai_layout().shape

    @property
    def batch_sizes(self):
        return self._ai_layout().sizes

    def _explicit_layout(self):
        return self.__dict__.get("_axes") or _axes.AxisLayout()

    def _dynamic_units(self):
        children, _ = _flatten_distribution(self)
        flat = jax.tree_util.tree_leaves(children, is_leaf=_axes.is_unit)
        return [x for x in flat if _axes.is_unit(x)]

    def _ai_layout(self):
        layouts = [self._explicit_layout()]
        for u in self._dynamic_units():
            lay = u._ai_layout()
            if lay is not None:
                layouts.append(lay)
        return _axes.AxisLayout.union(*layouts, what=type(self).__name__)

    def _ai_batch_shape(self):
        return self._ai_layout().shape

    def _rebuild_children(self, fn_unit, fn_leaf, explicit):
        """A copy with each dynamic unit and raw array leaf replaced, and
        explicit axes ``explicit`` (None removes them)."""
        children, (dyn, static) = _flatten_distribution(self)
        new = []
        for child in children:
            flat, td = jax.tree_util.tree_flatten(child, is_leaf=_axes.is_unit)
            new.append(td.unflatten([
                fn_unit(x) if _axes.is_unit(x) else fn_leaf(x) for x in flat
            ]))
        # "_axes" is replaced below; "_ai_*" entries describe one particular
        # stripped layout and are stale on any rebuilt copy.
        static = tuple(
            (n, v) for n, v in static if n != "_axes" and not n.startswith("_ai_")
        )
        if explicit is not None and explicit.ndim:
            static = static + (("_axes", _Static(explicit)),)
        return _unflatten_distribution(type(self), (dyn, static), new)

    def _ai_strip(self, names):
        explicit = self._explicit_layout().names
        leaf_names = []

        def unit(x):
            lay = x._ai_layout()
            if lay is None or not lay.ndim:
                leaf_names.extend([()] * len(jax.tree_util.tree_leaves(x)))
                return x
            stripped, ln = x._ai_strip(lay.names)
            leaf_names.extend(ln)
            return stripped

        def leaf(x):
            ok = _is_array(x) and np.ndim(x) >= len(explicit)
            leaf_names.append(explicit if ok else ())
            return x

        return self._rebuild_children(unit, leaf, None), leaf_names

    def _ai_restore(self, outer):
        own = self._explicit_layout()
        overlap = set(own.names) & set(outer.names)
        if overlap:
            raise _axes.AxisError(
                f"A mapped function returned a distribution with axes "
                f"{sorted(map(str, overlap))} that are also mapped axes; rename them"
            )
        explicit = _axes.AxisLayout(outer.names + own.names, outer.shape + own.shape)
        return self._rebuild_children(
            lambda x: x._ai_restore(outer), lambda x: x, explicit
        )

    def _ai_with_axes(self, axes):
        if axes is None:
            return self._rebuild_children(
                lambda x: _axes.with_axes(x, None), lambda x: x, None
            )
        if self._dynamic_units() and any(
            (u._ai_layout() or _axes.AxisLayout()).ndim for u in self._dynamic_units()
        ):
            raise _axes.AxisError(
                f"{type(self).__name__} holds objects with named axes; rename "
                "those objects instead"
            )
        leaves = [x for x in jax.tree_util.tree_leaves(self) if _is_array(x)]
        if not leaves:
            raise _axes.AxisError(f"{type(self).__name__} has no arrays to batch")
        shape = tuple(np.shape(leaves[0])[:len(axes)])
        for x in leaves:
            if tuple(np.shape(x)[:len(axes)]) != shape or len(shape) != len(axes):
                raise _axes.AxisError(
                    f"Every array of {type(self).__name__} must lead with the "
                    f"batch axes {axes}; got shapes "
                    f"{[np.shape(v) for v in leaves]}"
                )
        return self._rebuild_children(
            lambda x: x, lambda x: x, _axes.AxisLayout(axes, shape)
        )

    @classmethod
    def _ai_stack(cls, objects, axis):
        layouts = [o._ai_layout() for o in objects]
        _axes.AxisLayout.union(*layouts, what="stack")
        if axis in layouts[0]:
            raise _axes.AxisError(f"stack: axis {axis!r} already exists")
        stacked = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(jnp.broadcast_arrays(*xs)), *objects
        )
        return stacked._ai_restore(_axes.AxisLayout((axis,), (len(objects),)))



class Measure(RichDisplay):
    """
    A measure over values of ``data_type``: the common interface of
    distributions, discrete measures and products.

    ``normalized`` says whether the total mass is one. ``capabilities`` is
    the set of computations the object supports, among ``"sample"``,
    ``"logpdf"`` and ``"transport"`` (a map from the unit hypercube). Users
    rarely subclass ``Measure`` directly; subclass ``Distribution`` or
    ``ConditionalDistribution`` instead.
    """

    normalized = True

    def _own_capabilities(self):
        return set()

    def _capability_children(self, capability):
        """``[(label, child)]`` whose ``capability`` this object needs."""
        return []

    def _capability_reason(self, capability):
        """A sentence explaining why ``capability`` is missing, or None."""
        return None

    @property
    def capabilities(self):
        """frozenset of the supported computations."""
        return frozenset(self._own_capabilities())

    def _require(self, capability, purpose):
        if capability not in self.capabilities:
            raise capability_error(self, capability, purpose)


@dataclass(eq=False)
class ConditionalDistribution(Measure, AxisPytree):
    """
    Conditional distribution p(x | c).

    Subclasses define:
        data_type                   the output x (None, type, tuple or mapping)
        parameter_type              the conditions c (None for no conditions)
        sample_single(*conditions, key=key)  -> one x
        logpdf_single(*data, *conditions)    -> log p(x | c), a scalar

    Optionally:
        derived_parameters_single(*conditions)
                                    -> dict of quantities computed from one
                                       set of conditions

    The base class provides the batched ``sample``, ``logpdf`` (also
    ``log_prob``), ``derived_parameters`` and ``condition``, and draws the
    notebook display. Extra keyword arguments that are not schema names are
    forwarded to the single methods as context: shared by every element,
    unless they have named batch axes, in which case they are aligned like
    the conditions.

    Instances are immutable JAX pytrees (see the module docstring); do not
    assign to their attributes after construction. ``sample`` always takes
    an explicit key.
    """

    data_type = None
    parameter_type = None

    density_latex = "p"
    _output_symbol = "x"
    _condition_symbol = r"\theta"

    def graph(self):
        """The DAG of this distribution: its conditions and outputs (see astroinfer.graph)."""
        from ..graph import distribution_graph
        return distribution_graph(self)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        try:
            out, cond = cls._output_type(cls), cls._condition_type(cls)
        except AttributeError:  # types that live on the instance
            return
        _check_names(Schema.from_type(out), Schema.from_type(cond))

    # ========================================================
    # Types and schemas
    # ========================================================

    def _output_type(self):
        return self.data_type

    def _condition_type(self):
        return self.parameter_type

    def _output_schema(self):
        return Schema.from_type(self._output_type())

    def _condition_schema(self):
        return Schema.from_type(self._condition_type())

    def _coerce_conditions(self, values):
        """Conditions as the batching code sees them."""
        return self._condition_schema().coerce(values)

    def _single_conditions(self, values):
        """One element's conditions as the single methods receive them."""
        return values

    # ========================================================
    # Unbatched law: implemented by the user
    # ========================================================

    def sample_single(self, *conditions, key, **context):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement sample_single"
        )

    def logpdf_single(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement logpdf_single"
        )

    def derived_parameters_single(self, *conditions, **context):
        """Quantities computed from one set of conditions; none by default."""
        return {}

    # Optional transport: a map from the unit hypercube. ``unit_dim`` is the
    # number of uniform coordinates ONE value needs.
    unit_dim = None

    def from_unit_single(self, u, *conditions, **context):
        """Given ONE point ``u`` of the unit hypercube (shape ``(unit_dim,)``)
        and ONE set of conditions, return ONE value, such that uniform ``u``
        gives this distribution."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement from_unit_single"
        )

    # ========================================================
    # Capabilities
    # ========================================================

    def _own_capabilities(self):
        cls, base = type(self), ConditionalDistribution
        caps = set()
        if cls.sample_single is not base.sample_single or cls.sample is not base.sample:
            caps.add("sample")
        if cls.logpdf_single is not base.logpdf_single or cls.logpdf is not base.logpdf:
            caps.add("logpdf")
        if cls.from_unit_single is not base.from_unit_single:
            caps.add("transport")
        return caps

    # ========================================================
    # Keys
    # ========================================================

    @staticmethod
    def _resolve_key(key):
        if key is None:
            raise TypeError(
                "sample needs an explicit key: pass key=0 (an int seed) or a "
                "jax.random.key"
            )
        if isinstance(key, np.random.Generator):
            return jax.random.key(int(key.integers(0, 2**31)))
        if isinstance(key, (int, np.integer)):
            return jax.random.key(int(key))
        return key

    @staticmethod
    def _split_key(rest, key):
        if len(rest) > 1 or (rest and key is not None):
            raise TypeError(
                "Expected at most one positional argument (the key) after "
                "the conditions"
            )
        return rest[0] if rest else key

    # ========================================================
    # Batched API
    # ========================================================

    def sample(self, *args, N=None, **kwargs):
        """
        Draw x ~ p(x | c).

        Conditions follow the condition schema: positionally for a single
        type or a tuple, as keywords (or one dict) for a mapping. A
        positional argument after them is the key.

        key:
            Required: a JAX key, an int seed or an ``np.random.Generator``.
            Every batch element gets its own key, derived deterministically
            from this one.

        N:
            None, an int or a tuple of ints. The output batch shape is the
            broadcast batch shape of the conditions followed by ``N``.

        axis:
            Name of the sample axis made by ``N`` (an int). When given, or
            when any condition has named batch axes, conditions align by
            name and the output has their axes followed by ``axis``. Every
            element of the output gets its own key.
        """
        self._require("sample", f"{self._display_title()}.sample")
        key = kwargs.pop("key", None)
        axis = kwargs.pop("axis", None)
        conds, context, rest = self._condition_schema().bind(args, kwargs)
        return self._sample(conds, self._split_key(rest, key), N, context, axis)

    def _sample(self, conds, key, N, context, axis=None):
        rng = self._resolve_key(key)
        schema = self._condition_schema()
        conds = tuple(self._coerce_conditions(conds))
        shared, named_ctx = _split_context(context)

        def one(me, k, values, ctx):
            return call_sample_single(
                me.sample_single, schema, me._single_conditions(values),
                k, **shared, **ctx,
            )

        me, conds, named_ctx = _positional_if_mixed(self, conds, named_ctx)
        inputs = (me,) + conds + tuple(named_ctx.values())
        if (axis is None and isinstance(N, (int, np.integer))
                and not _any_unnamed_batched(inputs)):
            # One draw axis, named automatically: data simulated from these
            # draws inherit it and pair with them.
            taken = _named_union(inputs, "sample").labels
            axis = _axes.Axis.auto(_axes.free_name("draw", taken))
        if axis is not None or _any_named(inputs):
            layout = _named_union(inputs, "sample")
            if N is not None:
                if axis is None or not isinstance(N, (int, np.integer)) or N < 1:
                    raise ValueError(
                        "With named inputs, N must be a positive integer (one sample axis)"
                    )
                if axis in layout:
                    raise _axes.AxisError(
                        f"Sample axis {_axes.axis_name(axis)!r} is already an axis of the inputs"
                    )
                layout = _axes.AxisLayout(
                    layout.names + (axis,), layout.shape + (int(N),)
                )
            elif axis is not None:
                raise ValueError("axis names the sample axis made by N; give N too")
            keys = _named_keys(rng, layout)
            return _axes.map(one, me, keys, conds, named_ctx)

        # Without names: conditions broadcast as in NumPy, and the sample
        # axes N follow them. Private axis names carry this through ai.map.
        shape, extra = broadcast_batch(conds), sample_shape(N)
        full = shape + extra
        if not full:
            return one(self, rng, conds, {})
        names = _positional_names(full)
        conds = _name_positional(broadcast_values(conds, shape), names[:len(shape)])
        keys = _named_keys(rng, _axes.AxisLayout(names, full))
        return _axes._map(one, (self, keys, conds, {}), {}, positional_output=True)

    def logpdf(self, *args, outer=False, **kwargs):
        """
        log p(x | c), broadcast over the batch shapes.

        Inputs with named batch axes align by name (same names pair, different
        names cross); the result is then a NamedArray.

        Data come first, then the conditions, each following its schema.
        Accepts parameter objects or dictionaries for typed arguments.

        outer=True: evaluate every data-condition combination, with the
        condition axes first.
        """
        self._require("logpdf", f"{self._display_title()}.logpdf")
        data, kwargs, args = self._output_schema().bind(args, kwargs)
        conds, context, rest = self._condition_schema().bind(args, kwargs)
        if rest:
            raise TypeError(
                f"logpdf got {len(rest)} unexpected positional argument(s)"
            )
        return self._evaluate("logpdf_single", data, conds, context, outer=outer)

    def log_prob(self, *args, **kwargs):
        """Another name for ``logpdf``."""
        return self.logpdf(*args, **kwargs)

    def from_unit(self, u, *args, **kwargs):
        """
        Values from points ``u`` of the unit hypercube, via ``from_unit_single``.

        ``u`` has a trailing axis of length ``unit_dim``. A ``NamedArray``
        aligns by name with the conditions; a raw array's leading axes
        broadcast with the conditions' batch axes as in NumPy.
        """
        self._require("transport", f"{self._display_title()}.from_unit")
        if type(u).__name__ == "SeedBank":
            if u.kind != "unit":
                raise TypeError("from_unit needs a SeedBank of unit-cube points")
            u = u.values
        schema = self._condition_schema()
        conds, context, rest = schema.bind(args, kwargs)
        if rest:
            raise TypeError(f"from_unit got {len(rest)} unexpected positional argument(s)")
        conds = tuple(self._coerce_conditions(conds))
        shared, named_ctx = _split_context(context)

        def one(me, point, values, ctx):
            c_args, c_kwargs = schema.arguments(me._single_conditions(values))
            return me.from_unit_single(point, *c_args, **c_kwargs, **shared, **ctx)

        if _any_named((self, u) + conds + tuple(named_ctx.values())):
            if not _axes.is_unit(u) and jnp.ndim(u) > 1:
                raise _axes.AxisError(
                    "The conditions have named axes; pass u as a NamedArray"
                )
            _named_union((self, u) + conds + tuple(named_ctx.values()), "from_unit")
            return _axes.map(one, self, u, conds, named_ctx)
        u = jnp.asarray(u)
        shape = np.broadcast_shapes(u.shape[:-1], broadcast_batch(conds))
        if not shape:
            return one(self, u, conds, {})
        names = _positional_names(shape)
        u = _axes.NamedArray(jnp.broadcast_to(u, shape + u.shape[-1:]), names)
        conds = _name_positional(broadcast_values(conds, shape), names)
        return _axes._map(one, (self, u, conds, {}), {}, positional_output=True)

    def _evaluate(self, fn, data, conds, context, *, outer=False):
        """``fn(*data, *conds, **context)`` over the combined batch axes.

        ``fn`` is a method name or an unbound method; it is called on each
        element of a batched distribution.
        """
        out, cond = self._output_schema(), self._condition_schema()
        data = tuple(out.coerce(data))
        conds = tuple(self._coerce_conditions(conds))
        shared, named_ctx = _split_context(context)
        name = fn if isinstance(fn, str) else fn.__name__
        n = len(data)

        def one(me, values, ctx):
            d_args, d_kwargs = out.arguments(values[:n])
            c_args, c_kwargs = cond.arguments(me._single_conditions(values[n:]))
            return getattr(me, name)(
                *d_args, *c_args, **d_kwargs, **c_kwargs, **shared, **ctx
            )

        me, values, named_ctx = _positional_if_mixed(self, data + conds, named_ctx)
        data, conds = values[:n], values[n:]
        inputs = (me,) + data + conds + tuple(named_ctx.values())
        if _any_named(inputs):
            if outer:
                raise _axes.AxisError(
                    "outer=True is for unnamed batches; with named axes, "
                    "different names already give every combination"
                )
            _named_union(inputs, "evaluate")
            return _axes.map(one, me, data + conds, named_ctx)

        data, conds, shape = combine_batches(data, conds, outer=outer)
        if not shape:
            return one(me, data + conds, {})
        names = _positional_names(shape)
        values = _name_positional(data + conds, names)
        return _axes._map(one, (me, values, {}), {}, positional_output=True)

    def derived_parameters(self, *args, **kwargs):
        """
        ``{name: array}`` of derived quantities, with the conditions' batch
        shape.

        By default this vmaps ``derived_parameters_single`` over every batch
        axis. Override it instead when your code is already batched; it
        receives typed conditions.
        """
        if (
            type(self).derived_parameters_single
            is ConditionalDistribution.derived_parameters_single
        ):
            return {}
        conds, context, rest = self._condition_schema().bind(args, kwargs)
        if rest:
            raise TypeError(
                f"derived_parameters got {len(rest)} unexpected positional "
                "argument(s)"
            )
        return self._evaluate("derived_parameters_single", (), conds, context)

    def condition(self, *args, **kwargs):
        """
        p(x | c) with some or all conditions fixed.

        Takes the conditions as ``sample`` does. A mapping schema may be
        bound partially; the result is then conditional on the remaining
        names. Other keywords are kept as context. Conditioning only records
        the values: it samples nothing, evaluates nothing and uses no
        randomness, like ``functools.partial``.
        """
        values, context, rest = self._condition_schema().bind(
            args, kwargs, partial=True
        )
        if rest:
            raise TypeError("condition takes only the conditions")
        return BoundConditionalDistribution(self, values, context)

    # ========================================================
    # Rich notebook display
    # ========================================================

    def _display_tex(self):
        """``(condition LaTeX, output LaTeX)`` from the schemas."""
        return (
            self._condition_schema().latex(self._condition_symbol),
            self._output_schema().latex(self._output_symbol),
        )

    def _display_equations(self) -> list[str]:
        """LaTeX lines describing the distribution, shown under "Model"."""
        return []

    def _display_model(self) -> str:
        """HTML shown under "Model"; by default the ``_display_equations``."""
        equations = self._display_equations()
        return math_block(equations) if equations else ""

    def _display_config(self) -> dict:
        """``{name: value}`` shown under "Configuration"."""
        return {}

    def _display_density(self, cond_tex, out_tex) -> str:
        """LaTeX for the density, shown in the summary line."""
        given = r"\mid " + cond_tex if cond_tex else ""
        return self.density_latex + r"\!\left(" + out_tex + given + r"\right)"

    def _display_methods(self, cond_tex, out_tex) -> list[tuple[str, str, str]]:
        """``(name, LaTeX signature, description)`` rows under "Methods"."""
        both = out_tex + (r",\," + cond_tex if cond_tex else "")
        rows = [
            (
                ".sample",
                rf"({cond_tex})\longrightarrow {out_tex}",
                "Draw samples",
            ),
            (
                ".logpdf",
                rf"({both})\longrightarrow \mathrm{{jax.Array}}",
                "Compute the log density",
            ),
        ]
        if cond_tex:
            rows.append((
                ".condition",
                rf"({cond_tex})\longrightarrow "
                + self.density_latex + rf"\!\left({out_tex}\right)",
                "Fix the conditions",
            ))
        return rows

    def _display_title(self) -> str:
        return getattr(self, "display_name", type(self).__name__)

    def _display_math(self) -> str:
        return self._display_density(*self._display_tex())

    # ========================================================
    # Description
    # ========================================================

    _contract_methods = (
        "sample_single", "logpdf_single", "from_unit_single", "derived_parameters_single",
    )

    def _display_category(self):
        cat = super()._display_category()
        if cat:
            return cat
        if self._condition_schema().kind == "none":
            return "Distribution"
        return "Conditional distribution"

    def _construction(self):
        """Construction steps (strings), first to last; none by default."""
        return ()

    def _internal_layouts(self):
        """``{label: text}`` for axes this object owns."""
        return {}

    def _describe_types(self):
        out_t = self._output_type()
        free = {}
        schema = self._condition_schema()
        for label, t in zip(schema.labels(), schema.types):
            free[label] = _type_text(t)
        return {"output": _type_text(out_t), "free": free, "bound": {}}

    def _describe_doc(self):
        cls = type(self)
        if cls.__module__.split(".")[0] == "astroinfer" or not cls.__doc__:
            return None
        if cls.__doc__.startswith(cls.__name__ + "("):  # a dataclass's generated doc
            return None
        return first_paragraph(cls.__doc__) or None

    def _describe_configuration(self):
        config = self._display_config()
        if not config:
            config = dataclass_configuration(self, skip=("parameter_type", "data_type"))
        return config

    def _describe_implementation(self):
        return implemented_methods(self, self._contract_methods, ConditionalDistribution)

    def describe(self) -> ObjectDescription:
        """What this distribution is: types, conditions, capabilities, axes."""
        cond_tex, out_tex = self._display_tex()
        try:
            layout = self._ai_layout()
        except _axes.AxisError:
            layout = None
        caps = self.capabilities
        return ObjectDescription(
            title=self._display_title(),
            category=self._display_category(),
            math=self._display_density(cond_tex, out_tex),
            doc=self._describe_doc(),
            model_html=self._display_model(),
            configuration=self._describe_configuration(),
            capabilities=tuple(c for c in CAPABILITIES if c in caps),
            missing=tuple(c for c in CAPABILITIES if c not in caps),
            methods=tuple(
                MethodDescription(*row) for row in self._display_methods(cond_tex, out_tex)
            ),
            implementation=self._describe_implementation(),
            batch_layout=layout,
            internal_layouts=self._internal_layouts(),
            dependencies=self._describe_types(),
            construction=self._construction(),
        )

    def _repr_html_(self):
        cond_tex, out_tex = self._display_tex()

        lines = [
            '<details' + details_open() + ' style="font-family:inherit;line-height:1.6">',
            '<summary style="cursor:pointer;padding:0.25em 0">',
            (
                '<span style="display:inline-flex;'
                'align-items:center;gap:0.45em">'
            ),
            '<strong>' + escape(self._display_title()) + ':</strong>',
            inline_math(self._display_density(cond_tex, out_tex)),
            '</span></summary>',
            '<div style="padding:0.45em 0 0.5em 1.3em">',
        ]

        model = self._display_model()
        if model:
            lines.append(
                '<div style="font-weight:600;margin-bottom:0.35em">Model</div>'
                + model
            )

        lines.append(
            '<div style="font-weight:600;margin:0.5em 0 0.35em 0">Methods</div>'
        )
        lines.extend(
            method_row(*row) for row in self._display_methods(cond_tex, out_tex)
        )

        heading = (
            '<div style="border-top:1px solid #8884;'
            'padding-top:0.45em;margin-top:0.5em">'
            '<strong>Configuration</strong></div>'
        )
        config = self._display_config()
        if config:
            lines.append(heading + kv_table(config))
        elif shown := [f for f in fields(self)]:
            lines.append(heading)
            for f in shown:
                lines.append(
                    '<div style="margin:0.15em 0"><code>'
                    + escape(f.name) + " = " + escape(repr(getattr(self, f.name)))
                    + '</code></div>'
                )

        lines.append("</div></details>")
        return "".join(lines)


def _type_text(t):
    if t is None:
        return "none"
    if isinstance(t, tuple):
        return "(" + ", ".join(map(_type_text, t)) + ")"
    if isinstance(t, Mapping):
        return "{" + ", ".join(f"{k}: {_type_text(v)}" for k, v in t.items()) + "}"
    if t is Any:
        return "any"
    return getattr(t, "__name__", repr(t))




@dataclass(eq=False)
class BoundConditionalDistribution(ConditionalDistribution):
    """
    A conditional distribution with some or all of its conditions fixed.

    Made by ``ConditionalDistribution.condition``. ``bound`` holds the
    fixed values as given: a tuple for positional schemas, a dict of names
    for a mapping schema. The remaining names of a partially bound mapping
    schema are the conditions of this distribution. Calls go through the
    parent's public methods, so overrides of its batched methods apply.
    """

    parent: Any
    bound: Any = ()
    context: dict = field(default_factory=dict)

    def graph(self):
        """The parent's DAG, with the bound conditions marked as given."""
        from ..graph import bound_graph
        return bound_graph(self)

    def __post_init__(self):
        if isinstance(self.bound, dict):
            self.bound = dict(self.bound)
        else:
            self.bound = tuple(self.bound)

    def _output_type(self):
        return self.parent._output_type()

    def _condition_type(self):
        schema = self.parent._condition_schema()
        if schema.kind != "mapping":
            return None
        types = dict(zip(schema.names, schema.types))
        return {n: t for n, t in types.items() if n not in self.bound} or None

    def _parent_arguments(self, conds):
        """``(args, kwargs)`` of the parent's conditions."""
        if isinstance(self.bound, dict):
            names = self._condition_schema().names
            return (), {**self.bound, **dict(zip(names, conds))}
        return self.bound, {}

    def sample(self, *args, N=None, **kwargs):
        key = kwargs.pop("key", None)
        extra = {"axis": kwargs.pop("axis")} if "axis" in kwargs else {}
        conds, context, rest = self._condition_schema().bind(args, kwargs)
        rng = self._resolve_key(self._split_key(rest, key))
        c_args, c_kwargs = self._parent_arguments(conds)
        return self.parent.sample(
            *c_args, rng, N=N, **extra, **c_kwargs, **self.context, **context
        )

    def logpdf(self, *args, outer=False, **kwargs):
        out = self._output_schema()
        data, kwargs, args = out.bind(args, kwargs)
        conds, context, rest = self._condition_schema().bind(args, kwargs)
        if rest:
            raise TypeError(
                f"logpdf got {len(rest)} unexpected positional argument(s)"
            )
        d_args, d_kwargs = out.arguments(data)
        c_args, c_kwargs = self._parent_arguments(conds)
        # Only pass outer when asked: PopulationModel.logpdf has no outer.
        extra = {"outer": True} if outer else {}
        return self.parent.logpdf(
            *d_args, *c_args, **extra,
            **d_kwargs, **c_kwargs, **self.context, **context,
        )

    def _parent_values(self, free):
        """The parent's condition values for one element, in its schema order."""
        schema = self.parent._condition_schema()
        if isinstance(self.bound, dict):
            names = self._condition_schema().names
            merged = {**self.bound, **dict(zip(names, free))}
            return tuple(merged[n] for n in schema.names)
        return tuple(self.bound)

    def sample_single(self, *args, key, **kwargs):
        """ONE draw from the parent with the bound values (which must be ONE each)."""
        free, context, rest = self._condition_schema().bind(args, kwargs)
        if rest:
            raise TypeError("sample_single takes the free conditions and key=")
        parent = self.parent
        values = parent._single_conditions(
            tuple(parent._coerce_conditions(self._parent_values(free)))
        )
        return call_sample_single(
            parent.sample_single, parent._condition_schema(), values, key,
            **self.context, **context,
        )

    def logpdf_single(self, *args, **kwargs):
        """ONE log density from the parent with the bound values."""
        out = self._output_schema()
        data, kwargs, args = out.bind(args, kwargs)
        free, context, rest = self._condition_schema().bind(args, kwargs)
        parent = self.parent
        values = parent._single_conditions(
            tuple(parent._coerce_conditions(self._parent_values(free)))
        )
        d_args, d_kwargs = out.arguments(data)
        c_args, c_kwargs = parent._condition_schema().arguments(values)
        return parent.logpdf_single(
            *d_args, *c_args, **d_kwargs, **c_kwargs, **self.context, **context
        )

    def derived_parameters(self, *args, **kwargs):
        raise TypeError(
            "Call derived_parameters on the parent distribution."
        )

    def from_unit(self, u, *args, **kwargs):
        conds, context, rest = self._condition_schema().bind(args, kwargs)
        if rest:
            raise TypeError(f"from_unit got {len(rest)} unexpected positional argument(s)")
        c_args, c_kwargs = self._parent_arguments(conds)
        return self.parent.from_unit(u, *c_args, **c_kwargs, **self.context, **context)

    def from_unit_single(self, u, *args, **kwargs):
        """ONE value from ONE unit-cube point, with the bound values."""
        free, context, rest = self._condition_schema().bind(args, kwargs)
        parent = self.parent
        values = parent._single_conditions(
            tuple(parent._coerce_conditions(self._parent_values(free)))
        )
        c_args, c_kwargs = parent._condition_schema().arguments(values)
        return parent.from_unit_single(u, *c_args, **c_kwargs, **self.context, **context)

    @property
    def unit_dim(self):
        return self.parent.unit_dim

    @property
    def normalized(self):
        return self.parent.normalized

    def _own_capabilities(self):
        return set(self.parent.capabilities)

    def _capability_children(self, capability):
        return self.parent._capability_children(capability)

    def _capability_reason(self, capability):
        return self.parent._capability_reason(capability)

    def _display_title(self):
        return self.parent._display_title()

    def _display_density(self, cond_tex, out_tex):
        return self.parent._display_density(*self.parent._display_tex())

    def _display_equations(self):
        return self.parent._display_equations()

    def _display_model(self):
        return self.parent._display_model()

    def _display_config(self):
        if isinstance(self.bound, dict):
            given = self.bound
        else:
            labels = self.parent._condition_schema().labels()
            given = dict(zip(labels, self.bound))
        shown = {
            f"{name} (bound)": (
                html_value(v._repr_html_()) if hasattr(v, "_repr_html_") else v
            )
            for name, v in given.items()
        }
        return {**shown, **self.context, **self.parent._display_config()}

    def _describe_doc(self):
        return self.parent._describe_doc()

    def _describe_configuration(self):
        return {**self.context, **self.parent._describe_configuration()}

    def _describe_implementation(self):
        return self.parent._describe_implementation()

    def _display_category(self):
        return f"{self.parent._display_category()}, conditioned"

    def _bound_items(self):
        if isinstance(self.bound, dict):
            return dict(self.bound)
        labels = self.parent._condition_schema().labels()
        return dict(zip(labels, self.bound))

    def _describe_types(self):
        out = self.parent._describe_types()
        bound = self._bound_items()
        out["free"] = {n: t for n, t in out["free"].items() if n not in bound}
        out["bound"] = {
            n: html_value(v._repr_html_()) if hasattr(v, "_repr_html_") else describe_value(v)
            for n, v in bound.items()
        }
        return out

    def _internal_layouts(self):
        return self.parent._internal_layouts()

    def _construction(self):
        names = ", ".join(self._bound_items())
        return self.parent._construction() + (
            f"{self.parent._display_title()} with {names} bound (condition)",
        )


@dataclass(eq=False)
class Distribution(ConditionalDistribution):
    """
    A probability distribution with no conditions.

    Subclasses declare ``data_type`` and implement the capabilities they
    have, each for ONE value:

        sample_single(key)          -> one value
        logpdf_single(value)        -> one scalar log density
        from_unit_single(u)         -> one value from a point of the unit
                                       hypercube (set ``unit_dim`` too)

    A sampling-only or density-only distribution is valid; operations that
    need a missing capability raise ``CapabilityError``.
    """

    _category = "Distribution"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("parameter_type") is not None:
            raise TypeError(
                f"{cls.__name__} is a Distribution, which has no conditions; "
                "subclass ConditionalDistribution to declare parameter_type"
            )
