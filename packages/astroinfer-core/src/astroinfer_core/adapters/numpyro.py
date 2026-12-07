"""
NumPyro distributions as core laws.

A NumPyro distribution with batch shape ``B`` is stored in a canonical form:
every array leaf is broadcast to the full batch shape, and its batch
dimensions become named leading axes (automatic positional names unless
given). The single law is rebuilt from the leaves only when every batch axis
has been mapped away, with its stored batch shape trimmed accordingly.
"""
from __future__ import annotations

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as npd
from jax.scipy.special import ndtri

from ..axes import AxisError, NamedArray, auto_names, check_axes, display_name
from ..distributions import Distribution

_BATCH = "_batch_shape"


def _is_array(x):
    return isinstance(x, (jax.Array, np.ndarray, np.generic, float, int, bool))


def _with_batch(d, batch):
    """A copy of ``d`` with its stored batch shape replaced."""
    leaves, td = jax.tree_util.tree_flatten(d)
    new = jax.tree_util.tree_unflatten(td, leaves)
    new._batch_shape = tuple(batch)
    return new


def _canonical(d):
    """``d`` with every array leaf broadcast to the full batch shape."""
    if isinstance(d, npd.Independent):
        base = _canonical(d.base_dist)
        return npd.Independent(base, d.reinterpreted_batch_ndims)
    if isinstance(d, npd.ExpandedDistribution):
        base = d.base_dist
        target = tuple(d.batch_shape)
        b = len(base.batch_shape)
        leaves, td = jax.tree_util.tree_flatten(_canonical(base))
        new = []
        for leaf in leaves:
            if not _is_array(leaf):
                new.append(leaf)
                continue
            arr = jnp.asarray(leaf)
            event = arr.shape[b:]
            arr = arr.reshape((1,) * (len(target) - b) + arr.shape)
            new.append(jnp.broadcast_to(arr, target + event))
        out = jax.tree_util.tree_unflatten(td, new)
        out._batch_shape = target
        return _with_batch(out, target)
    B = tuple(d.batch_shape)
    b = len(B)
    if not b:
        return d
    leaves, td = jax.tree_util.tree_flatten(d)
    new = []
    for leaf in leaves:
        if not _is_array(leaf):
            new.append(leaf)
            continue
        arr = jnp.asarray(leaf)
        if arr.ndim >= b:
            lead = arr.shape[:b]
            try:
                np.broadcast_shapes(lead, B)
            except ValueError:
                raise AxisError(
                    f"Cannot adapt {type(d).__name__}: a parameter of shape {arr.shape} does "
                    f"not broadcast against its batch shape {B}"
                ) from None
            new.append(jnp.broadcast_to(arr, B + arr.shape[b:]))
        else:
            new.append(jnp.broadcast_to(arr, B + arr.shape))
    return jax.tree_util.tree_unflatten(td, new)


def _trim(d, k):
    """Drop the first ``k`` dimensions of every stored batch shape in ``d``."""
    if k and isinstance(d, npd.Distribution):
        d._batch_shape = tuple(d._batch_shape)[k:]
        for v in list(vars(d).values()):
            if isinstance(v, npd.Distribution):
                _trim(v, k)
    return d


def _base(d):
    return d.base_dist if isinstance(d, npd.Independent) else d


def _closed_form_icdf(d) -> bool:
    """Whether NumPyro's ``icdf`` of ``d`` is a differentiable closed form
    (Beta and Gamma are not: theirs needs tensorflow_probability)."""
    from numpyro.distributions.truncated import (
        LeftTruncatedDistribution,
        RightTruncatedDistribution,
        TwoSidedTruncatedDistribution,
    )

    plain = (npd.Uniform, npd.Normal, npd.LogNormal, npd.Exponential, npd.Cauchy,
             npd.Logistic, npd.HalfNormal, npd.HalfCauchy, npd.Laplace, npd.Gumbel)
    truncated = (TwoSidedTruncatedDistribution, LeftTruncatedDistribution,
                 RightTruncatedDistribution)
    if isinstance(d, truncated):
        return isinstance(d.base_dist, (npd.Normal, npd.Cauchy, npd.Logistic))
    if type(d) in plain:
        return True
    # A subclass written outside NumPyro that defines its own icdf is trusted.
    owner = next((k for k in type(d).__mro__ if "icdf" in k.__dict__), None)
    return owner is not None and not owner.__module__.startswith("numpyro")


def _bounds(d):
    """Concrete finite support bounds of a scalar law, else None."""
    s = d.support
    lo, hi = getattr(s, "lower_bound", None), getattr(s, "upper_bound", None)
    try:
        lo, hi = float(np.asarray(lo).reshape(-1)[0]), float(np.asarray(hi).reshape(-1)[0])
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError, IndexError):
        return None
    if not (np.all(np.asarray(d.support.lower_bound) == lo)
            and np.all(np.asarray(d.support.upper_bound) == hi)):
        return None
    return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) else None


def _transport(d):
    """``(kind, bounds)``: how ONE draw is made from uniforms, if at all."""
    if isinstance(d, npd.MultivariateNormal):
        return "mvn", None
    base = _base(d)
    if isinstance(base, (npd.MultivariateNormal, npd.Independent)) or base.is_discrete:
        return None, None
    if _closed_form_icdf(base):
        return "icdf", None
    try:
        bounds = _bounds(base)
    except Exception:  # noqa: BLE001 - supports without bounds
        bounds = None
    if bounds is not None and type(base).cdf is not npd.Distribution.cdf:
        return "bisect", bounds
    return None, None


def _unit_dim(d):
    kind, _ = _transport(d)
    if kind is None:
        return None
    if kind == "mvn":
        return int(d.event_shape[0])
    return int(prod(d.event_shape)) if d.event_shape else 1


class _NumPyroDistribution(Distribution):
    """A NumPyro distribution used as a core law."""

    _category = "Distribution (NumPyro)"

    def __init__(self, treedef, leaves, tree_ext, event_shape, unit_dim, name, transport=(None, None)):
        self.treedef = treedef
        self.leaves = tuple(leaves)
        self.tree_ext = tree_ext
        self.event_shape = tuple(event_shape)
        self._unit = unit_dim
        self.name = name
        self.transport = transport

    # The treedef and sizes are static configuration.
    @property
    def unit_dim(self):
        return self._unit

    def _event_rank(self):
        return len(self.event_shape)

    def numpyro(self):
        """The NumPyro object for ONE law (all batch axes mapped away)."""
        if any(isinstance(x, NamedArray) for x in self.leaves):
            names = sorted({a for x in self.leaves if isinstance(x, NamedArray) for a in x.axes})
            raise AxisError(
                f"{self.name} still has batch axes {[display_name(a) for a in names]}; "
                "use the batched methods, or ai.map"
            )
        d = jax.tree_util.tree_unflatten(self.treedef, list(self.leaves))
        return _trim(d, self.tree_ext)

    def batched_numpyro(self):
        """The NumPyro object over every batch axis, for inspection."""
        vals = [x.values if isinstance(x, NamedArray) else x for x in self.leaves]
        return jax.tree_util.tree_unflatten(self.treedef, vals)

    @property
    def support(self):
        return self.batched_numpyro().support

    def leaf_supports(self):
        return {"": self.support}

    def sample_single(self, key):
        return self.numpyro().sample(key)

    def logpdf_single(self, value):
        """``log p(value)``, and -inf outside the support (NumPyro does not
        check the support unless asked to validate)."""
        d = self.numpyro()
        value = jnp.asarray(value)
        support = d.support
        try:
            ok = jnp.all(support.check(value))
            safe = jnp.where(ok, value, support.feasible_like(value))
        except (NotImplementedError, AttributeError):
            return d.log_prob(value)
        return jnp.where(ok, d.log_prob(safe), -jnp.inf)

    def from_unit_single(self, u):
        d = self.numpyro()
        if self._unit is None:
            raise NotImplementedError(f"{self.name} has no transport from uniforms")
        if isinstance(d, npd.MultivariateNormal):
            return d.loc + d.scale_tril @ ndtri(u)
        base = _base(d)
        v = jnp.reshape(u, d.event_shape) if d.event_shape else u[0]
        kind, bounds = self.transport
        if kind == "bisect":
            from .._inversion import bisection_ppf

            leaves, td = jax.tree_util.tree_flatten(base)
            cdf = lambda x, params: jax.tree_util.tree_unflatten(td, params).cdf(x)  # noqa: E731
            return bisection_ppf(cdf, leaves, v, *bounds)
        return base.icdf(v)

    def matched_quadrature(self, nodes):
        """Gauss-Hermite (Normal, MVN) or Gauss-Legendre (Uniform) nodes for
        ONE law, along one axis ``node``; weights sum to one."""
        from ..measures import DiscreteMeasure

        if not isinstance(nodes, (int, np.integer)):
            raise NotImplementedError("matched quadrature takes one node count per dimension")
        n = int(nodes)
        d = self.numpyro()
        base = _base(d)
        event = tuple(d.event_shape)
        if isinstance(d, npd.MultivariateNormal):
            dim = event[0]
            z, w = _tensor(_hermite(n), dim)
            x = d.loc + z @ d.scale_tril.T
        elif isinstance(base, (npd.Normal, npd.Uniform)):
            E = int(prod(event)) if event else 1
            one = _hermite(n) if isinstance(base, npd.Normal) else _legendre(n)
            t, w = _tensor(one, E)
            t = t.reshape((-1,) + event) if event else t[:, 0]
            if isinstance(base, npd.Normal):
                x = base.loc + base.scale * t
            else:
                x = base.low + (base.high - base.low) * t
        else:
            raise NotImplementedError(f"No matched quadrature for {self.name}")
        return DiscreteMeasure(NamedArray(x, ("node",)), NamedArray(jnp.log(w), ("node",)),
                               ("node",), normalized=True)

    def _display_title(self):
        return f"NumPyro {self.name}"

    def _display_math(self):
        from .._law_display import numpyro_tex

        try:
            return r"x \sim " + numpyro_tex(self.batched_numpyro())
        except Exception:  # noqa: BLE001
            return r"x \sim \mathrm{" + self.name + "}"


def _hermite(n):
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / np.sqrt(2 * np.pi)


def _legendre(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def _tensor(rule, dim):
    """Tensor-product nodes (n**dim, dim) and weights (n**dim,)."""
    x, w = rule
    grids = np.meshgrid(*([x] * dim), indexing="ij")
    wg = np.meshgrid(*([w] * dim), indexing="ij")
    pts = np.stack([g.reshape(-1) for g in grids], axis=-1)
    weights = np.prod(np.stack([g.reshape(-1) for g in wg]), axis=0)
    return jnp.asarray(pts), jnp.asarray(weights)


def _float_parameters(d):
    """A continuous law with integer parameters (``high=100``) gets float ones:
    an integer has no derivative, and NumPyro's hand-written derivatives (of
    ``DoublyTruncatedPowerLaw``, say) fail on one."""
    if _base(d).is_discrete:
        return d
    leaves, td = jax.tree_util.tree_flatten(d)
    if not any(isinstance(x, (int, np.integer)) and not isinstance(x, bool)
               or (hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.integer)) for x in leaves):
        return d
    dtype = jnp.result_type(float)
    new = [jnp.asarray(x, dtype) if (isinstance(x, (int, np.integer)) and not isinstance(x, bool))
           or (hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.integer)) else x
           for x in leaves]
    return jax.tree_util.tree_unflatten(td, new)


def from_numpyro(d, axes=None):
    """Adapt a NumPyro distribution; its batch dimensions get ``axes`` (or
    automatic positional names)."""
    c = _canonical(_float_parameters(d))
    B = tuple(c.batch_shape)
    names = auto_names(len(B)) if axes is None else check_axes(axes)
    if len(names) != len(B):
        raise AxisError(f"{len(names)} axis names {names} for batch shape {B}")
    leaves, td = jax.tree_util.tree_flatten(c)
    wrapped = []
    for leaf in leaves:
        if B and _is_array(leaf) and jnp.ndim(leaf) >= len(B):
            wrapped.append(NamedArray(jnp.asarray(leaf), names))
        elif isinstance(leaf, (float, int, np.generic, np.ndarray)) and not isinstance(leaf, bool):
            # Python and NumPy numbers become arrays, so that a law behaves the
            # same under jit and ai.map however its parameters were written.
            wrapped.append(jnp.asarray(leaf))
        else:
            wrapped.append(leaf)
    name = type(d).__name__
    if isinstance(d, npd.Independent):
        name = type(d.base_dist).__name__
    return _NumPyroDistribution(td, wrapped, len(B), tuple(c.event_shape), _unit_dim(c), name,
                                _transport(c))


def reinterpret(d, rank, batch_axes, where):
    """A typed field's law: the rightmost ``rank - len(event_shape)`` batch
    dimensions of ``d`` become event dimensions; the rest are external."""
    b, e = len(d.batch_shape), len(d.event_shape)
    if e > rank:
        raise AxisError(
            f"{where} has intrinsic rank {rank} but the law's event shape is {d.event_shape}"
        )
    if b < rank - e:
        raise AxisError(
            f"{where} needs {rank - e} more intrinsic dimension(s) from the law's batch shape "
            f"{d.batch_shape}; give a law with batch shape ending in the field's shape"
        )
    if rank - e:
        d = d.to_event(rank - e)
    rest = len(d.batch_shape)
    if not rest:
        axes = ()
    elif batch_axes is not None:
        if len(batch_axes) != rest:
            raise AxisError(
                f"{where}: the law has {rest} batch dimensions {d.batch_shape} but "
                f"batch_axes={batch_axes}"
            )
        axes = batch_axes
    else:
        axes = None
    return from_numpyro(d, axes)
