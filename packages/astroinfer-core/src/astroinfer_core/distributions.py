"""
Probability laws.

A ``Distribution[T]`` is a normalized probability law over values of type
``T``. A subclass implements the single-object capabilities it has:

    sample_single(key) -> T           ONE draw from ONE law
    logpdf_single(value) -> scalar    ONE log density of ONE value
    from_unit_single(u) -> T          ONE draw from ONE vector of uniforms

and gets the batched ``sample``, ``logpdf`` and ``from_unit``, which map over
the law's named batch axes. A ``ConditionalDistribution[C, T]`` does the same
with one structured input.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from . import _tree
from ._batch import discover, map_over
from ._random import as_key, keys_for
from .axes import AxisError, AxisLayout, NamedArray, auto_names, check_axes, free_name, map
from .display import RichDisplay


def _missing(obj, op):
    return NotImplementedError(f"{type(obj).__name__} does not implement {op}")


def _children(obj):
    return _tree.flatten_object(obj)[0]


class _LawBase(RichDisplay):
    """Shared machinery of unconditional and conditional laws."""

    _ai_pytree = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _tree.register(cls)

    def _ai_batch_layout(self) -> AxisLayout:
        return discover(_children(self), what=type(self).__name__)

    @property
    def batch_layout(self) -> AxisLayout:
        return self._ai_batch_layout()

    @property
    def batch_axes(self) -> tuple[str, ...]:
        return self.batch_layout.names

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.batch_layout.shape

    @property
    def unit_dim(self) -> int | None:
        return None

    def _event_rank(self):
        """Intrinsic rank of an array-valued output, or None for typed output."""
        return None

    def _as_value(self, value):
        """A raw array value with more dimensions than one event gets
        automatic positional names, as NumPy would broadcast it."""
        rank = self._event_rank()
        if rank is None or isinstance(value, NamedArray) or not hasattr(value, "shape"):
            return value
        extra = jnp.ndim(value) - rank
        if extra > 0:
            return NamedArray(value, auto_names(extra))
        return value

    def _draw_layout(self, lay, N, axis):
        if N is None:
            if axis is not None:
                raise TypeError("axis= needs N")
            return lay
        if axis is None:
            axis = free_name("draw", lay.names)
        else:
            axis = check_axes(axis)[0]
            if axis in lay:
                raise AxisError(f"The new axis {axis!r} already exists in {lay}")
        if int(N) < 0:
            raise ValueError(f"N must be nonnegative, got {N}")
        return AxisLayout(lay.names + (axis,), lay.shape + (int(N),))

    def _display_title(self):
        return getattr(type(self), "_display_name", type(self).__name__)


class Distribution[T](_LawBase):
    """A normalized probability law over values of ``output_type``."""

    output_type: ClassVar[Any] = None
    _category = "Distribution"
    _contract_methods = ("sample_single", "logpdf_single", "from_unit_single")

    def sample_single(self, key) -> T:
        raise _missing(self, "sample_single")

    def logpdf_single(self, value):
        raise _missing(self, "logpdf_single")

    def from_unit_single(self, u):
        raise _missing(self, "from_unit_single")

    def sample(self, *, key, N=None, axis=None):
        """One draw per law (``N=None``) or ``N`` draws per law along a new
        axis after the law's batch axes (default name ``draw``)."""
        lay = self._draw_layout(self.batch_layout, N, axis)
        keys = keys_for(as_key(key), lay)
        return map(lambda d, k: d.sample_single(key=k), self, keys)

    def logpdf(self, value):
        """The log density of ``value``, aligned with the law by axis name."""
        return map(lambda d, v: d.logpdf_single(v), self, self._as_value(value))

    def from_unit(self, u):
        """Transport uniform coordinates; the last dimension is ``unit_dim``
        and any leading dimensions must be named."""
        if self.unit_dim is None:
            raise _missing(self, "a transport from uniforms (unit_dim is None)")
        if not isinstance(u, NamedArray):
            u = jnp.asarray(u)
            if u.ndim != 1:
                raise AxisError(
                    f"from_unit got an unnamed array of shape {u.shape}; name its leading "
                    "dimensions with with_axes"
                )
        if u.shape[-1] != self.unit_dim:
            raise ValueError(f"from_unit needs a last dimension of {self.unit_dim}, got {u.shape}")
        return map(lambda d, x: d.from_unit_single(x), self, u)


class ConditionalDistribution[C, T](_LawBase):
    """A probability law over ``output_type`` given ONE structured input."""

    input_type: ClassVar[Any] = None
    output_type: ClassVar[Any] = None
    _category = "Conditional distribution"
    _contract_methods = ("sample_single", "logpdf_single", "from_unit_single")

    def sample_single(self, inputs, key):
        raise _missing(self, "sample_single")

    def logpdf_single(self, value, inputs):
        raise _missing(self, "logpdf_single")

    def from_unit_single(self, u, inputs):
        raise _missing(self, "from_unit_single")

    def sample(self, inputs, *, key, N=None, axis=None):
        lay = AxisLayout.union(self.batch_layout, discover(inputs), what="sample")
        lay = self._draw_layout(lay, N, axis)
        keys = keys_for(as_key(key), lay)
        return map(lambda d, i, k: d.sample_single(i, key=k), self, inputs, keys)

    def logpdf(self, value, inputs):
        return map(lambda d, v, i: d.logpdf_single(v, i), self, self._as_value(value), inputs)

    def from_unit(self, u, inputs):
        if not isinstance(u, NamedArray) and jnp.ndim(u) != 1:
            raise AxisError("from_unit needs named leading dimensions; use with_axes")
        return map(lambda d, x, i: d.from_unit_single(x, i), self, u, inputs)

    def condition(self, inputs) -> Distribution:
        """The unconditional law at ``inputs`` (batched over their axes)."""
        return _BoundDistribution(self, inputs)


class _BoundDistribution(Distribution):
    """A conditional law with its input bound."""

    _category = "Distribution (conditioned)"

    def __init__(self, kernel, inputs):
        self.kernel = kernel
        self.inputs = inputs

    @property
    def output_type(self):
        return self.kernel.output_type

    @property
    def unit_dim(self):
        return self.kernel.unit_dim

    def sample_single(self, key):
        return self.kernel.sample_single(self.inputs, key=key)

    def logpdf_single(self, value):
        return self.kernel.logpdf_single(value, self.inputs)

    def from_unit_single(self, u):
        return self.kernel.from_unit_single(u, self.inputs)

    def _display_title(self):
        return f"{self.kernel._display_title()} | inputs"


class _FactoryConditional(ConditionalDistribution):
    """A conditional law from a function that returns ONE law for ONE input."""

    def __init__(self, factory, input_type, output_type):
        self.factory = factory
        self.input_type = input_type
        self.output_type = output_type

    def _law(self, inputs):
        return as_distribution(self.factory(inputs))

    def sample_single(self, inputs, key):
        return self._law(inputs).sample_single(key=key)

    def logpdf_single(self, value, inputs):
        return self._law(inputs).logpdf_single(value)

    def from_unit_single(self, u, inputs):
        return self._law(inputs).from_unit_single(u)

    def condition(self, inputs):
        if not discover(inputs).ndim:
            return self._law(inputs)
        try:
            return map(self._law, inputs)
        except Exception:  # noqa: BLE001 - laws that cannot be stacked keep the bound form
            return _BoundDistribution(self, inputs)

    def _display_title(self):
        name = getattr(self.factory, "__name__", "factory")
        return f"conditional({name})"


def conditional(factory, *, input_type, output_type) -> ConditionalDistribution:
    """Wrap ``factory(inputs) -> law`` (ONE input, ONE law) as a conditional law."""
    return _FactoryConditional(factory, input_type, output_type)


type DistributionLike = Distribution


def as_distribution(value) -> Distribution:
    """A core law: core laws pass through, NumPyro distributions are adapted
    (keeping their batch and event shapes; batch dimensions get automatic
    positional names)."""
    if isinstance(value, Distribution):
        return value
    import numpyro.distributions as npd

    if isinstance(value, npd.Distribution):
        from .adapters.numpyro import from_numpyro

        return from_numpyro(value)
    raise TypeError(
        f"Expected a distribution (astroinfer or NumPyro), got {type(value).__name__}"
    )


# ============================================================
# Typed laws with one law per field
# ============================================================

class _StructuredDistribution(Distribution):
    """A law over a parameter type with independent field laws and fixed
    (deterministic) fields."""

    _category = "Distribution (independent fields)"

    def __init__(self, output_type, laws, fixed, order):
        self.output_type = output_type
        self.laws = laws
        self.fixed = fixed
        self.order = order

    @classmethod
    def build(cls, ptype, fields_, batch_axes):
        from dataclasses import MISSING, fields

        import numpyro.distributions as npd

        from .adapters.numpyro import from_numpyro, reinterpret
        from .parameters import Parameters

        specs = ptype.field_specs()
        nested = ptype.nested_types()
        names = [f.name for f in fields(ptype)]
        unknown = set(fields_) - set(names)
        if unknown:
            raise TypeError(f"{ptype.__name__} has no fields {sorted(unknown)}")
        explicit = None if batch_axes is None else check_axes(batch_axes)
        laws, fixed = {}, {}
        for f in fields(ptype):
            spec = specs[f.name]
            where = f"{ptype.__name__}.{f.name}"
            if f.name not in fields_:
                if f.default is not MISSING:
                    fixed[f.name] = f.default
                elif f.default_factory is not MISSING:
                    fixed[f.name] = f.default_factory()
                else:
                    raise TypeError(f"{where} has no law and no default")
                continue
            v = fields_[f.name]
            if f.name in nested:
                sub = nested[f.name]
                if isinstance(v, Mapping):
                    v = sub.distribution(batch_axes=batch_axes, **v)
                if isinstance(v, Parameters):
                    fixed[f.name] = v
                    continue
                v = as_distribution(v)
                if spec.rank:
                    v = _IndependentNested(v, spec.rank, spec.index)
                laws[f.name] = v
                continue
            if isinstance(v, npd.Distribution):
                laws[f.name] = reinterpret(v, spec.rank, explicit, where)
            elif isinstance(v, Distribution):
                rank = v._event_rank()
                if rank is not None and rank != spec.rank:
                    raise AxisError(
                        f"{where} has intrinsic rank {spec.rank}; the law has event rank {rank}. "
                        "Pass the NumPyro distribution itself to reinterpret batch dimensions"
                    )
                laws[f.name] = v
            elif callable(v):
                raise TypeError(
                    f"{where}: a function is not a law; for a law that depends on other "
                    "fields write a Distribution subclass or a conditional"
                )
            else:
                arr = v
                if not isinstance(v, NamedArray):
                    arr = jnp.asarray(v)
                    extra = arr.ndim - spec.rank
                    if extra < 0:
                        raise AxisError(f"{where} needs at least {spec.rank} dimensions")
                    if extra:
                        arr = NamedArray(arr, explicit if explicit and len(explicit) == extra
                                         else auto_names(extra))
                fixed[f.name] = arr
        return cls(ptype, laws, fixed, tuple(names))

    @property
    def unit_dim(self):
        dims = [law.unit_dim for law in self.laws.values()]
        return None if any(d is None for d in dims) else int(sum(dims))

    def _build(self, values):
        return self.output_type(**values)

    def sample(self, *, key, N=None, axis=None):
        out = super().sample(key=key, N=N, axis=axis)
        return self._compact_fixed(out)

    def _compact_fixed(self, out):
        """Fixed fields keep their stored (unbatched) values in samples."""
        from .parameters import Parameters

        if not self.fixed or not isinstance(out, Parameters):
            return out
        obj = object.__new__(type(out))
        obj.__dict__.update(out.__dict__)
        leaf_axes = dict(out._leaf_axes)
        for name, v in self.fixed.items():
            if isinstance(v, NamedArray):
                obj.__dict__[name] = v.values
                leaf_axes[name] = v.axes
            else:
                obj.__dict__[name] = v
                leaf_axes.pop(name, None)
        obj.__dict__["_leaf_axes"] = leaf_axes
        return obj

    def sample_single(self, key):
        keys = jax.random.split(key, max(len(self.laws), 1))
        values = dict(self.fixed)
        for k, (name, law) in zip(keys, self.laws.items()):
            values[name] = law.sample_single(key=k)
        return self._build(values)

    def logpdf_single(self, value):
        from .parameters import Parameters

        total = jnp.zeros(())
        for name, law in self.laws.items():
            total = total + law.logpdf_single(getattr(value, name))
        for name, fixed in self.fixed.items():
            got = getattr(value, name)
            if isinstance(fixed, Parameters):
                same = jnp.all(jnp.stack([jnp.all(jnp.asarray(a) == jnp.asarray(b)) for a, b in
                                          zip(fixed.to_flat_dict().values(), got.to_flat_dict().values())]))
            else:
                same = jnp.all(jnp.asarray(got) == jnp.asarray(fixed))
            total = jnp.where(same, total, -jnp.inf)
        return total

    def from_unit_single(self, u):
        if self.unit_dim is None:
            raise _missing(self, "a transport (a field law has none)")
        values, i = dict(self.fixed), 0
        for name, law in self.laws.items():
            n = law.unit_dim
            values[name] = law.from_unit_single(u[i:i + n])
            i += n
        return self._build(values)

    def leaf_supports(self):
        return self.output_type.leaf_supports()

    def matched_quadrature(self, nodes):
        """The tensor product of the fields' matched rules: each field keeps
        its own node axis (compact storage)."""
        from .axes import rename_axes
        from .measures import DiscreteMeasure

        values, factors, axes = dict(self.fixed), [], []
        for name, law in self.laws.items():
            fn = getattr(law, "matched_quadrature", None)
            if fn is None:
                raise NotImplementedError(f"No matched quadrature for the field {name!r}")
            m = fn(nodes)
            mapping = {a: f"{a}_{name}" for a in m.integration_axes}
            m = rename_axes(m, mapping)
            values[name] = m.points
            factors += list(m.log_weight_factors)
            axes += [mapping[a] for a in mapping]
        return DiscreteMeasure(self._build(values), tuple(factors), tuple(axes), normalized=True)

    def _display_title(self):
        return f"Distribution over {self.output_type.__name__}"


class _IndependentNested(Distribution):
    """Independent copies of a nested law along a parent field's intrinsic index."""

    def __init__(self, law, rank, index):
        lay = law.batch_layout
        if lay.ndim < rank:
            raise AxisError(
                f"A nested field with intrinsic index {index} needs a law batched over "
                f"{rank} trailing axes; got {lay}"
            )
        self.law = law
        self.inner = lay.names[lay.ndim - rank:]
        self.index = tuple(index)

    def _ai_batch_layout(self):
        return self.law.batch_layout.drop(*self.inner)

    @property
    def output_type(self):
        return self.law.output_type

    def sample_single(self, key):
        lay = self.law.batch_layout.select(self.inner)
        keys = keys_for(key, lay)
        draws = map(lambda d, k: d.sample_single(key=k), self.law, keys)
        return draws._consume(len(self.inner), self.index, "nested field")

    def logpdf_single(self, value):
        # The parent's intrinsic dimensions become the law's inner axes again.
        inner = self.inner
        lifted = value._map_leaves(lambda v, a, r: (v, tuple(a) + inner),
                                   outer_delta=-value._outer_rank)
        return map(lambda d, x: d.logpdf_single(x), self.law, lifted).sum()
