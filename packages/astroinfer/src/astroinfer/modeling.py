"""NumPyro sample sites for astroinfer laws, and ``infer``.

Inside a NumPyro model, ``sample(name, law, inputs)`` creates the sample sites
of one typed object (or of a batch of them) and returns the object:

    NumPyro distribution        one ordinary site, ``name``
    Type.distribution(...)      one site per stochastic field, ``name.path``,
                                with the field's NumPyro law; fixed fields are
                                deterministic sites ``name.path``
    any other core law          one site per leaf, ``name.path`` (``name`` for
                                an array), flat on the leaf's support, and the
                                factor ``name.logpdf`` with the law's log density

A ``ConditionalDistribution`` is first bound to its ``inputs``. Named batch
axes of the law become ``numpyro.plate``s. Inside plates, an automatic axis is
the plate at its position (``__batch0`` is dim -1, as NumPy aligns arrays), so
unnamed batches line up with plates. An observed site (``obs=``) is one factor
with the law's log density at ``obs``.

Broadcasting is permissive and conditioning is strict. Elsewhere, axes with
different names form every combination; an observed site instead requires
``obs`` to have the named batch axes of the site (the law's, its inputs' and
the active plates'), so that data never meet the wrong objects silently.

``factor`` adds a log density term. ``infer`` runs NUTS (or nested sampling)
and returns a ``PosteriorData`` whose theta has one field per root: a nested
field of the root's type for a typed object, an array field otherwise.

Every site made here carries ``site["infer"]["astroinfer"]`` with ``root``
(the name given to ``sample``), ``path`` (dotted path within the root, ``""``
for the whole value, None for a plain site), ``kind`` and ``type`` (the
root's output type). Leaf, fixed and marginalized sites also record ``axes``,
the names of their batch dimensions (None for a size-one gap).

With ``marginalize=True``, ``sample`` creates no site; the value is integrated
out at the observed site that uses it (see ``astroinfer.marginal``), and
``infer`` draws it back after sampling.
"""
import inspect
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, fields
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as npd
from astroinfer_core._batch import discover, is_named
from astroinfer_core._random import keys_for
from astroinfer_core.adapters.numpyro import _is_array, _NumPyroDistribution
from astroinfer_core.distributions import _StructuredDistribution
from astroinfer_core.iid import _IID
from numpyro import handlers
from numpyro.distributions import constraints
from numpyro.primitives import _PYRO_STACK, apply_stack

from . import marginal as _marginal
from .axes import AUTO_PREFIX, AxisError, AxisLayout, NamedArray, is_auto, map, rename_axes
from .distributions import ConditionalDistribution, Distribution
from .latent import _as_constraint
from .parameters import Parameters
from .posterior import PosteriorData, _is_sample_stat

META = "astroinfer"


def _meta(root, kind, type_=None, path=None, axes=None):
    out = {"root": root, "path": path, "kind": kind, "type": type_}
    if axes is not None:
        out["axes"] = tuple(axes)
    return {META: out}


def _join(*parts):
    return ".".join(p for p in parts if p)


# ============================================================
# Plates and site dimensions
# ============================================================

def _plates():
    """``{name: (dim, size)}`` of the NumPyro plates around the current site."""
    return {h.name: (h.dim, h.subsample_size) for h in _PYRO_STACK
            if isinstance(h, numpyro.plate) and h.dim is not None}


def _auto_dim(axis):
    return -1 - int(axis[len(AUTO_PREFIX):])


def _to_plates(obj, plates):
    """``obj`` with each automatic axis renamed to the plate at its position."""
    if obj is None or not plates:
        return obj
    lay = discover(obj)
    at = {d: (n, s) for n, (d, s) in plates.items()}
    mapping = {}
    for a, size in zip(lay.names, lay.shape):
        if a in plates and size not in (1, plates[a][1]):
            raise AxisError(f"Axis {a!r} has size {size} but the plate {a!r} has size {plates[a][1]}")
        if is_auto(a) and _auto_dim(a) in at:
            p, s = at[_auto_dim(a)]
            if size not in (1, s):
                raise AxisError(
                    f"An unnamed batch dimension of size {size} lines up with the plate {p!r} "
                    f"of size {s}; name the batch axes with with_axes"
                )
            mapping[a] = p
    return rename_axes(obj, mapping) if mapping else obj


def _slots(lay, plates):
    """``(names, sizes, new plates)``: one entry per site dimension, dim ``-n`` to ``-1``.

    A name is an active plate, an automatic axis without a plate (positional) or
    None (a size-one gap). Explicitly named axes without a plate get new plates
    to the left of the others, in the layout's order.
    """
    at = {d: (n, s) for n, (d, s) in plates.items()}
    new = []
    for a, size in zip(lay.names, lay.shape):
        if a in plates:
            continue
        if is_auto(a):
            if _auto_dim(a) in at:
                raise AxisError(f"The unnamed batch axis {a!r} collides with plate {at[_auto_dim(a)][0]!r}")
            at[_auto_dim(a)] = (a, size)
        else:
            new.append((a, size))
    left = min(at, default=0)
    opened = []
    for i, (a, size) in enumerate(reversed(new)):
        at[left - 1 - i] = (a, size)
        opened.append((a, size, left - 1 - i))
    n = -min(at, default=0)
    names = tuple(at.get(d, (None, 1))[0] for d in range(-n, 0))
    sizes = tuple(at.get(d, (None, 1))[1] for d in range(-n, 0))
    return names, sizes, opened


def _open(stack, opened):
    for a, size, dim in opened:
        stack.enter_context(numpyro.plate(a, size, dim=dim))


def _arrange(x, names, sizes, full=True):
    """The values of ``x`` with its named axes at the positions of ``names`` (size one,
    or broadcast with ``full``, elsewhere), followed by its core dimensions."""
    v, axes = (x.values, x.axes) if isinstance(x, NamedArray) else (jnp.asarray(x), ())
    unknown = [a for a in axes if a not in names]
    if unknown:
        raise AxisError(f"Axes {unknown} are not among the site dimensions {names}")
    present = [a for a in names if a in axes]
    v = jnp.transpose(v, [axes.index(a) for a in present] + list(range(len(axes), v.ndim)))
    core = v.shape[len(axes):]
    size = dict(zip(present, v.shape))
    v = v.reshape(tuple(size.get(a, 1) if a is not None else 1 for a in names) + core)
    return jnp.broadcast_to(v, tuple(sizes) + core) if full else v


def _named(v, names):
    """A site value of dimensions ``names`` as a NamedArray (gaps squeezed)."""
    drop = tuple(i for i, a in enumerate(names) if a is None)
    v = jnp.squeeze(v, drop) if drop else v
    kept = tuple(a for a in names if a is not None)
    return NamedArray(v, kept) if kept else v


def _site_axes(root, names):
    """Theta axis names of the site dimensions ``names``."""
    return tuple(a if a and not is_auto(a) else f"{root}_dim_{i}" for i, a in enumerate(names))


def _rebatch(d, k, lead):
    """``d`` with the first ``k`` dimensions of every stored batch shape replaced by ``lead``."""
    if isinstance(d, npd.Distribution):
        d._batch_shape = tuple(lead) + tuple(d._batch_shape)[k:]
        for v in list(vars(d).values()):
            if isinstance(v, npd.Distribution):
                _rebatch(v, k, lead)
    return d


def _site_numpyro(law, names, sizes):
    """The NumPyro object of an adapted law, batched over the site dimensions."""
    leaves = [_arrange(x, names, sizes) if isinstance(x, NamedArray) or _is_array(x) else x
              for x in law.leaves]
    return _rebatch(jax.tree_util.tree_unflatten(law.treedef, leaves), law.tree_ext, sizes)


def _first(law):
    """ONE element of a batched law, for shapes. Only the law's batch axes
    are indexed; inner axes (a mixture's components, say) are kept."""
    batch = set(law.batch_axes)

    def one(x):
        if isinstance(x, NamedArray):
            sel = {a: 0 for a in x.axes if a in batch}
            return x.isel(**sel) if sel else x
        return x

    return jax.tree_util.tree_map(one, law, is_leaf=is_named)


def _template(law, name):
    """Shapes and dtypes of ONE draw of ``law``."""
    one = _first(law)
    try:
        return jax.eval_shape(lambda k: one.sample_single(key=k), jax.random.key(0))
    except NotImplementedError as e:
        raise TypeError(
            f"{name}: a latent {type(law).__name__} needs sample_single, which gives the "
            "shapes of its leaves; pass obs= for observed data"
        ) from e


def _leaf_paths(tree, prefix=""):
    """Dotted path of every leaf, in ``jax.tree_util.tree_leaves`` order."""
    if isinstance(tree, Parameters):
        return [p for f in fields(tree) for p in _leaf_paths(getattr(tree, f.name), _join(prefix, f.name))]
    if isinstance(tree, Mapping):
        return [p for k in sorted(tree) for p in _leaf_paths(tree[k], _join(prefix, str(k)))]
    if isinstance(tree, (tuple, list)):
        return [p for i, v in enumerate(tree) for p in _leaf_paths(v, _join(prefix, str(i)))]
    return [] if tree is None else [prefix]


def _supports(law, paths, out_type, name):
    """``{path: constraint}``: the law's ``support`` attribute, then ``leaf_supports()``
    (also of a bound law's kernel), then the declared field supports, else the real line."""
    given = {}
    for obj in (getattr(law, "kernel", None), law):
        fn = getattr(obj, "leaf_supports", None)
        found = fn() if callable(fn) else None
        if isinstance(found, Mapping):
            given.update({k: v for k, v in found.items() if v is not None})
        s = getattr(obj, "support", None)
        if isinstance(s, Mapping):
            given.update(s)
        elif isinstance(s, (constraints.Constraint, npd.Distribution)):
            given.update(dict.fromkeys(paths, s))
    declared = out_type.leaf_supports() if isinstance(out_type, type) and issubclass(out_type, Parameters) else {}
    unknown = set(given) - set(paths) - {""}
    if unknown and paths != [""]:
        raise KeyError(f"{name}: supports given for unknown leaves {sorted(unknown)}")
    out = {}
    for p in paths:
        c = given.get(p, given.get("") if paths == [""] else None) or declared.get(p)
        out[p] = _as_constraint(c, p or name)
    return out


# ============================================================
# Leaves of a general law
# ============================================================

class _Leaf(npd.Distribution):
    """One leaf of a general law: density one on ``support`` (the law's log density is
    a separate factor). A draw comes from ``draw(key)``, one joint draw of the law."""

    def __init__(self, support, batch_shape, event_shape, draw):
        if support.event_dim > len(event_shape) or support.is_discrete:
            raise TypeError(f"A latent leaf needs a continuous support, got {support}")
        extra = len(event_shape) - support.event_dim
        self._support = constraints.independent(support, extra) if extra else support
        self._draw = draw
        super().__init__(batch_shape=tuple(batch_shape), event_shape=tuple(event_shape))

    @property
    def support(self):
        return self._support

    def sample(self, key, sample_shape=()):
        return self._draw(key, tuple(sample_shape))

    def log_prob(self, value):
        return jnp.zeros(jnp.shape(value)[: jnp.ndim(value) - len(self.event_shape)])


class _Draw:
    """ONE joint draw of a law over the site dimensions, made on first use."""

    def __init__(self, law, names, sizes):
        self.law, self.names, self.sizes = law, names, sizes
        self.cache = {}

    def _joint(self, key):
        kept = [(a, s) for a, s in zip(self.names, self.sizes) if a is not None]
        lay = AxisLayout(tuple(a for a, _ in kept), tuple(s for _, s in kept))
        x = map(lambda d, k: d.sample_single(key=k), self.law, keys_for(key, lay))
        return [_arrange(v, self.names, self.sizes)
                for v in jax.tree_util.tree_leaves(x, is_leaf=is_named)]

    def leaf(self, i):
        """The i-th leaf of one joint draw (or ``sample_shape`` joint draws,
        as NumPyro's init strategies ask); every leaf of the site shares them."""
        def draw(key, sample_shape=()):
            if sample_shape not in self.cache:
                if not sample_shape:
                    self.cache[sample_shape] = self._joint(key)
                else:
                    n = int(np.prod(sample_shape))
                    many = jax.vmap(self._joint)(jax.random.split(key, n))
                    self.cache[sample_shape] = [v.reshape(sample_shape + v.shape[1:]) for v in many]
            return self.cache[sample_shape][i]
        return draw


def _general_sites(root, law, prefix, names, sizes, root_type):
    """Leaf sites of ``law`` flat on their supports, and a factor with its log density."""
    template = _template(law, root)
    leaves, treedef = jax.tree_util.tree_flatten(template)
    paths = _leaf_paths(template)
    if len(paths) != len(leaves):
        raise TypeError(f"{root}: cannot name the leaves of a {type(template).__name__} value")
    out_type = type(template) if isinstance(template, Parameters) else None
    supports = _supports(law, paths, out_type, root)
    draws = _Draw(law, names, sizes)
    # An iid law at the root: its member dimensions lead each field's own in the posterior.
    members = tuple(law._inner()) if not prefix and isinstance(law, _IID) else ()
    values = []
    for i, (path, leaf) in enumerate(zip(paths, leaves)):
        full = _join(prefix, path)
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            raise TypeError(
                f"{root}: leaf {full or 'value'!r} has dtype {leaf.dtype}; a latent site needs "
                "continuous leaves (pass obs= for discrete data)"
            )
        fn = _Leaf(supports[path], sizes, leaf.shape, draws.leaf(i))
        v = numpyro.sample(_join(root, full), fn,
                           infer=_meta(root, "leaf", root_type, full, tuple(names) + members))
        values.append(_named(v, names))
    value = jax.tree_util.tree_unflatten(treedef, values)
    _factor_site(_join(root, prefix, "logpdf"), law.logpdf(value), _plates(),
                 {"is_auxiliary": True, **_meta(root, "logpdf", root_type, prefix)})
    return value


def _deterministic(name, value, meta):
    apply_stack({"type": "deterministic", "name": name, "value": value,
                 "cond_indep_stack": [], "infer": meta})


def _fixed_sites(root, path, value, names, sizes, root_type):
    """Deterministic sites holding a fixed field, broadcast to the site dimensions."""
    parts = ({_join(path, p): value.field(p) for p in value.to_flat_dict()}
             if isinstance(value, Parameters) else {path: value})
    for p, v in parts.items():
        _deterministic(_join(root, p), _arrange(v, names, sizes),
                       _meta(root, "fixed", root_type, p, names))


def _structured_sites(root, law, prefix, names, sizes, root_type):
    """One site per stochastic field of ``Type.distribution(...)``."""
    values = {}
    for field in law.order:
        path = _join(prefix, field)
        if field in law.fixed:
            values[field] = law.fixed[field]
            _fixed_sites(root, path, values[field], names, sizes, root_type)
            continue
        values[field] = _law_sites(root, law.laws[field], path, names, sizes, root_type)
    return law.output_type(**values)


def _law_sites(root, law, path, names, sizes, root_type):
    """The sites of ONE latent law at ``path`` of the root, by kind of law."""
    if isinstance(law, _NumPyroDistribution):
        v = numpyro.sample(_join(root, path) or root, _site_numpyro(law, names, sizes),
                           infer=_meta(root, "leaf", root_type, path, names))
        return _named(v, names)
    if isinstance(law, _StructuredDistribution):
        return _structured_sites(root, law, path, names, sizes, root_type)
    if _is_kernel_product(law):
        return _product_sites(root, law, path, root_type)
    return _general_sites(root, law, path, names, sizes, root_type)


def _check_observed(name, expected, observed):
    """Raise unless an observed site's data has the batch axes the site expects.

    ``expected`` and ``observed`` are ``{axis: size}``: the axes of the law, of
    its inputs and of the active plates, and the axes of the data. Elsewhere
    named axes that differ broadcast to an outer product; an observation that
    did so would enter the likelihood in silently wrong combinations, so here
    every axis (of size above one) must be on both sides. One unbatched law
    may still be observed at a batch of i.i.d. data.
    """
    expected = {a: s for a, s in expected.items() if s != 1}
    observed = {a: s for a, s in observed.items() if s != 1}
    extra = [a for a in observed if a not in expected]
    missing = [a for a in expected if a not in observed]
    if extra and expected:
        union = {**expected, **observed}
        raise AxisError(
            f"Observed site {name!r} would create an implicit Cartesian product.\n\n"
            f"Expected batch axes: {tuple(expected)}\n"
            f"Observed batch axes: {tuple(observed)}\n\n"
            f"This would evaluate {prod(union.values()):,} likelihood terms instead of "
            f"{prod(observed.values()):,}.\n\n"
            "Rename the observation axis or explicitly declare an independent observation "
            "plate. Equal sizes are not matched: name the axes so that they agree."
        )
    if missing:
        raise AxisError(
            f"Observed site {name!r} would reuse one observation across the batch axes "
            f"{tuple(missing)}.\n\n"
            f"Expected batch axes: {tuple(expected)}\n"
            f"Observed batch axes: {tuple(observed)}\n\n"
            f"The same observed value would enter the likelihood "
            f"{prod(expected[a] for a in missing):,} times. Give the observation the axes "
            f"{tuple(missing)}, or observe it outside the plate."
        )


def _factor_site(name, lp, plates, meta):
    """An observed site adding ``lp`` (named axes on plates, new plates opened)."""
    lay = discover(lp)
    names, sizes, opened = _slots(lay, plates)
    with ExitStack() as stack:
        _open(stack, opened)
        unit = npd.distribution.Unit(_arrange(lp, names, sizes, full=False))
        numpyro.sample(name, unit, obs=unit.sample(None), infer=meta)


# ============================================================
# sample, factor and reconstruct
# ============================================================

def _coerce_obs(law, obs):
    t = getattr(law, "output_type", None)
    if isinstance(obs, Mapping) and isinstance(t, type) and issubclass(t, Parameters):
        return t.from_dict(obs)
    return obs


def sample(name, law, inputs=None, *, obs=None, marginalize=False):
    """
    Create the NumPyro site(s) of ``law`` and return the value (``obs`` when observed).

    law:
        A NumPyro distribution, a core ``Distribution`` or a ``ConditionalDistribution``,
        which is bound to ``inputs`` (one structured input).
    obs:
        Observed value: one observed site whose log density is the law's ``logpdf``.
    marginalize:
        Integrate the value out in closed form instead of sampling it. The returned
        stand-in (NaN) goes to the observed site whose likelihood is conjugate to this
        prior (see ``astroinfer.marginal``); ``infer`` draws the value after sampling.
    """
    if marginalize:
        if obs is not None:
            raise TypeError(f"{name}: an observed site cannot be marginalized")
        return _marginal.begin(name, law, inputs)
    if isinstance(law, npd.Distribution):
        if inputs is not None:
            raise TypeError(f"{name}: a NumPyro distribution takes no inputs")
        _marginal.check_unused(name, law)
        if isinstance(obs, NamedArray):
            plates = _plates()
            obs = _to_plates(obs, plates)
            # A NumPyro law's batch dimensions are positional; only plates are named.
            _check_observed(name, {p: s for p, (_, s) in plates.items()},
                            {a: s for a, s in obs.layout.sizes.items() if not is_auto(a)})
            obs = _arrange(obs, *_slots(obs.layout, plates)[:2], full=False)
        value = numpyro.sample(name, law, obs=obs, infer=_meta(name, "numpyro"))
        return _name_array_by_plates(value) if obs is None else value
    if isinstance(law, ConditionalDistribution):
        if inputs is None:
            raise TypeError(f"{name}: {type(law).__name__} is conditional; pass its inputs")
    elif isinstance(law, Distribution):
        if inputs is not None:
            raise TypeError(f"{name}: {type(law).__name__} takes no inputs")
    else:
        raise TypeError(
            f"{name}: expected a NumPyro distribution or an astroinfer law, got {type(law).__name__}"
        )
    if _marginal.stand_ins((law, inputs)):
        return _marginal.consume(name, law, inputs, obs)
    plates = _plates()
    if obs is not None:
        obs = _coerce_obs(law, obs)
        x = _to_plates(law._as_value(obs), plates)
        bound = _to_plates(law, plates)
        given = _to_plates(inputs, plates)
        expected = {n: s for n, (_, s) in plates.items()}
        expected.update(discover(bound).sizes)
        if given is not None:
            expected.update(discover(given).sizes)
        _check_observed(name, expected, discover(x).sizes)
        lp = bound.logpdf(x, given) if inputs is not None else bound.logpdf(x)
        _factor_site(name, lp, plates, _meta(name, "observed", law.output_type))
        return obs
    if inputs is not None:
        law = law.condition(_to_plates(inputs, plates))
    law = _to_plates(law, plates)
    names, sizes, opened = _slots(law.batch_layout, plates)
    with ExitStack() as stack:
        _open(stack, opened)
        return _law_sites(name, law, "", names, sizes, getattr(law, "output_type", None))


def _is_kernel_product(law):
    from .distributions import KernelProduct

    return isinstance(law, KernelProduct)


def _product_sites(root, law, path, root_type):
    """``x ~ outer`` and ``y ~ kernel(x)`` as their own sites, so that a
    support that depends on x (``q ~ Uniform(5 / m1, 1)``) is NumPyro's to
    transform; the value is ``combine(x, y)``."""
    from dataclasses import fields as dc_fields

    from .distributions import _combine, _kernel_law

    combine = law.combine
    if isinstance(combine, type) and issubclass(combine, Parameters) and len(dc_fields(combine)) == 2:
        outer_name, inner_name = (f.name for f in dc_fields(combine))
    else:
        outer_name, inner_name = "outer", "inner"
    if root_type is None and isinstance(combine, type) and issubclass(combine, Parameters):
        root_type = combine
    parts = []
    for part, make in ((outer_name, lambda: law.outer),
                       (inner_name, lambda: map(lambda xx: _kernel_law(law.kernel, xx), parts[0]))):
        sub = make()
        names, sizes, opened = _slots(sub.batch_layout, _plates())
        with ExitStack() as stack:
            _open(stack, opened)
            parts.append(_law_sites(root, sub, _join(path, part), names, sizes, root_type))
    return _combine(combine, *parts)


def _name_array_by_plates(value):
    """A plain site's value with its plate axes named, when every batch axis is a plate."""
    plates = _plates()
    if not plates or not hasattr(value, "shape"):
        return value
    by_dim = {d: (n, s) for n, (d, s) in plates.items()}
    n = max(-d for d in by_dim)
    shape = jnp.shape(value)
    if len(shape) != n:
        return value
    names = []
    for i in range(n):
        p = by_dim.get(i - n)
        if p is None or p[1] != shape[i]:
            return value
        names.append(p[0])
    return NamedArray(value, tuple(names))


def factor(name, value):
    """
    Add ``value`` to the model's log density, through ``numpyro.factor``.

    A ``NamedArray`` must either have no named axes left (reduce them first, for
    example ``log_Z.sum("event")``) or have only axes named after the plates around
    the site, which then line up with those plates.
    """
    if isinstance(value, NamedArray):
        if value.core_shape:
            raise AxisError(f"{name}: a factor is a scalar per element; got core shape {value.core_shape}")
        plates = _plates()
        value = _to_plates(value, plates)
        missing = [a for a in value.axes if a not in plates]
        if missing:
            raise AxisError(
                f"{name}: the factor has named axes {missing} that are not plates around it. "
                "Reduce them first (x.sum(axis=...)) or open plates with those names; "
                "astroinfer does not sum them silently."
            )
        names, sizes, _ = _slots(value.layout, plates)
        value = _arrange(value, names, sizes, full=False)
    return numpyro.factor(name, value)


def _record(root, value, type_, names, sizes):
    """Deterministic sites holding a drawn value, one per leaf, marked as a root."""
    leaves = jax.tree_util.tree_leaves(value, is_leaf=is_named)
    for path, leaf in zip(_leaf_paths(value), leaves):
        _deterministic(_join(root, path), _arrange(leaf, names, sizes),
                       _meta(root, "marginalized", type_, path, names))


def reconstruct(name, distribution):
    """
    Register the normalized conditional law of ONE marginalized variable, so that
    ``infer`` draws it at every retained posterior draw: an analytic law (such as a
    ``Marginal``'s Gaussian) is sampled exactly, a ``DiscreteMeasure`` is resampled by
    its weights. During sampling this does nothing; the value becomes a field of theta.
    """
    if not _marginal._DRAWING.get():
        return None
    key = numpyro.prng_key()
    if key is None:
        return None
    if not hasattr(distribution, "sample"):
        raise TypeError(f"reconstruct needs a law or a DiscreteMeasure, got {type(distribution).__name__}")
    value = distribution.sample(key=key)
    lay = discover(value)
    type_ = type(value) if isinstance(value, Parameters) else None
    _record(name, value, type_, lay.names, lay.shape)
    return value


# ============================================================
# Reading roots back from samples
# ============================================================

@dataclass
class _Root:
    """One root of a model: a typed object or an array."""

    name: str
    type: Any                # output type; None for an array
    axes: tuple              # theta names of the dimensions between sample and core axes
    parts: dict              # {path: site name}; path "" for an array root
    marginalized: bool = False


def _plain_axes(name, site):
    shape = jnp.shape(site["value"])
    batch = tuple(site["fn"].batch_shape)
    by_dim = {f.dim: f.name for f in site.get("cond_indep_stack", ()) if f.dim is not None}
    n = len(batch)
    axes = tuple(by_dim.get(i - n, f"{name}_dim_{i}") for i in range(n))
    return axes + tuple(f"{name}_dim_{i}" for i in range(n, len(shape)))


def _trace(model, args, kwargs):
    # Drawing mode, so that marginalized values appear as roots of the trace.
    from numpyro.infer import init_to_uniform

    with _marginal.drawing():
        seeded = handlers.substitute(handlers.seed(model, rng_seed=0), substitute_fn=init_to_uniform)
        return handlers.trace(seeded).get_trace(*args, **kwargs)


def _roots(trace):
    """``(roots, deterministic site names)`` of a model trace, in trace order."""
    roots, deterministic = {}, []
    for name, site in trace.items():
        meta = (site.get("infer") or {}).get(META)
        if site["type"] == "deterministic":
            if meta is None or meta["kind"] not in ("fixed", "marginalized"):
                deterministic.append(name)
                continue
        elif site["type"] != "sample" or site["is_observed"]:
            continue
        elif meta is None or meta["kind"] == "numpyro":
            roots[name] = _Root(name, None, _plain_axes(name, site), {"": name})
            continue
        elif meta["kind"] != "leaf":
            continue
        r = meta["root"]
        if r not in roots:
            roots[r] = _Root(r, meta["type"], _site_axes(r, meta["axes"]), {},
                             meta["kind"] == "marginalized")
        roots[r].parts[meta["path"]] = name
    return roots, deterministic


def _is_type(t):
    return isinstance(t, type) and issubclass(t, Parameters)


def _root_value(root, sites, cls=None):
    if _is_type(root.type):
        return (cls or root.type).from_dict({p: sites[s] for p, s in root.parts.items()})
    if list(root.parts) == [""]:
        return jnp.asarray(sites[root.parts[""]])
    return {p: jnp.asarray(sites[s]) for p, s in root.parts.items()}


def unpack(model, samples, *args, **kwargs):
    """
    ``{root: value}`` from a dict of site samples of ``model`` (what
    ``numpyro.infer.Predictive`` or ``MCMC.get_samples`` return). Typed roots come
    back as their objects with every leading axis unnamed; arrays as arrays.
    ``args`` and ``kwargs`` are the model's arguments, used to trace it once.
    """
    roots, _ = _roots(_trace(model, args, kwargs))
    return {name: _root_value(r, samples) for name, r in roots.items()
            if all(s in samples for s in r.parts.values())}


# ============================================================
# infer
# ============================================================

def _run_settings():
    from .inference.runner import run_mcmc

    return frozenset(inspect.signature(run_mcmc).parameters) - {
        "model", "args", "method", "seed", "model_kwargs"}


def _theta_field(root, sites, n):
    """``(field value, core dims or None)`` of one root in the posterior's theta."""
    from .inference.sampling import _type_from_arrays, _with_leading_axes

    if _is_type(root.type):
        return _root_value(root, sites, _with_leading_axes(root.type, root.axes)), None
    value = _root_value(root, sites)
    if isinstance(value, dict):
        arrays = {p.replace(".", "_"): v for p, v in value.items()}
        dims = {k: root.axes + tuple(f"{k}_dim_{i}" for i in range(len(root.axes), np.ndim(v) - n))
                for k, v in arrays.items()}
        cls = _type_from_arrays(root.name.title().replace("_", ""), arrays, n, dims=dims)
        return cls(**arrays), None
    extra = np.ndim(value) - n - len(root.axes)
    return value, root.axes + tuple(
        f"{root.name}_dim_{i}" for i in range(len(root.axes), len(root.axes) + extra))


def _draw_marginalized(model, args, kwargs, result, roots):
    """``result.sites`` with a draw of every marginalized value per posterior draw."""
    from numpyro.infer import Predictive

    n = len(result.sample_dims)
    lead = next(iter(result.sites.values())).shape[:n]
    names = [s for r in roots for s in r.parts.values()]
    key = jax.random.PRNGKey((result.seed or 0) + 1)
    with _marginal.drawing():
        drawn = Predictive(model, posterior_samples=result.get_samples(),
                           return_sites=names)(key, *args, **kwargs)
    sites = dict(result.sites)
    for s in names:
        sites[s] = jnp.reshape(drawn[s], lead + jnp.shape(drawn[s])[1:])
    return sites


def infer(model, *args, method="nuts", seed=None, **kwargs):
    """
    Sample the posterior of a NumPyro model written with ``sample``.

    Keywords that are ``run_mcmc`` settings (``num_warmup``, ``num_samples``,
    ``num_chains``, ``target_accept_prob``, ``max_tree_depth``, ``summary``,
    ``sampler_kwargs``, ``mcmc_kwargs``) go to the runner; all other arguments go to
    the model.

    Returns a ``PosteriorData`` whose theta has one field per latent root, in model
    order: a nested field of the root's type for a typed object, an array field for an
    array. Dimensions a root has beyond the sample axes (plates, batch axes) become
    leading core axes of its fields, named after them. Deterministic sites go to
    ``extras`` (or ``sample_stats`` for sampler statistics such as ``log_likelihood``).
    A value sampled with ``marginalize=True`` or registered with ``reconstruct`` is
    drawn after the run, once per posterior draw. The ``RunResult`` is kept as
    ``posterior.metadata["run"]``.
    """
    from .inference.runner import run_mcmc
    from .inference.sampling import _type_from_arrays

    allowed = _run_settings()
    settings = {k: kwargs.pop(k) for k in list(kwargs) if k in allowed}
    roots, deterministic = _roots(_trace(model, args, kwargs))
    if not roots:
        raise ValueError("The model has no latent sample sites")
    for name in roots:
        if not name.isidentifier():
            raise ValueError(f"Site name {name!r} is not an identifier, so it cannot be a field of theta")

    result = run_mcmc(model, *args, method=method, seed=seed, **settings, **kwargs)
    n = len(result.sample_dims)
    marginalized = [r for r in roots.values() if r.marginalized]
    sites = (_draw_marginalized(model, args, kwargs, result, marginalized) if marginalized
             else result.sites)
    values, dims = {}, {}
    for name, root in roots.items():
        values[name], d = _theta_field(root, sites, n)
        if d is not None:
            dims[name] = d
    cls = _type_from_arrays("Theta", values, n, latex=r"\theta", dims=dims)
    cls._ai_roots = True
    theta = cls(**values)

    used = {s for r in roots.values() for s in r.parts.values()}
    stats, extras = dict(result.sample_stats), {}
    for name in deterministic:
        if name not in used and name in result.sites:
            (stats if _is_sample_stat(name) else extras)[name] = result.sites[name]

    return PosteriorData(
        theta=theta,
        sample_stats=stats,
        extras=extras,
        metadata={
            "inference": "infer",
            "sampler": "numpyro",
            "method": result.method,
            "seed": result.seed,
            "num_samples": int(prod(theta.batch_shape)),
            "marginalized": tuple(r.name for r in marginalized),
            "run": result,
        },
        sample_dims=result.sample_dims,
    )
