"""Gaussian distributions in affine form, and truncated Gaussians.

``gaussian_affine(p)`` exposes a Gaussian distribution as x = m + F z with
z ~ N(0, I): its packed mean m, a square root F of its covariance, and the
packing between flat vectors and typed values. It works for NumPyro normal
and multivariate normal distributions, structured distributions whose random
fields are such distributions (including joint blocks), ``Gaussian`` itself,
and any class that defines ``gaussian_affine()``. Analytic rules such as
``GaussianQuadratic`` use it; it is an optional capability, not a method
every distribution needs.
"""
from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.scipy.linalg import block_diag, solve_triangular
from jax.scipy.special import log_ndtr, ndtr, ndtri

from ..distributions.adapters import NumPyroDistribution
from ..distributions.base import BoundConditionalDistribution, Distribution
from ..distributions.schema import is_parameter_type

_LOG_2PI = float(np.log(2 * np.pi))


# ============================================================
# Packing
# ============================================================

@dataclass(frozen=True)
class Packing:
    """How a flat vector maps onto ONE value: ``(path, shape)`` per piece.

    ``data_type`` None means the value is the single raw array of shape
    ``shapes[0]``.
    """

    data_type: Any
    paths: tuple
    shapes: tuple

    @property
    def size(self):
        return sum(prod(s) for s in self.shapes)

    def pack(self, value):
        if self.data_type is None:
            return jnp.reshape(jnp.asarray(value), (-1,))
        flat = value.to_flat_dict()
        return jnp.concatenate([jnp.reshape(jnp.asarray(flat[p]), (-1,)) for p in self.paths])

    def unpack(self, vector, fixed=None):
        if self.data_type is None:
            return jnp.reshape(vector, self.shapes[0])
        out, k = dict(fixed or {}), 0
        for p, s in zip(self.paths, self.shapes):
            n = prod(s)
            out[p] = jnp.reshape(vector[k:k + n], s)
            k += n
        return _assemble(self.data_type, out)


def _assemble(data_type, flat):
    """A ``data_type`` object from ``{dotted path: value}`` (nested objects allowed)."""
    leaves = {}
    for path, v in flat.items():
        if hasattr(v, "to_flat_dict"):
            leaves.update({f"{path}.{q}": w for q, w in v.to_flat_dict().items()})
        else:
            leaves[path] = v
    return data_type.from_dict({p: leaves[p] for p in data_type.flat_field_specs()})


# ============================================================
# Affine form
# ============================================================

@dataclass(eq=False)
class GaussianAffine:
    """x = mean + factor @ z with z ~ N(0, I), for ONE Gaussian distribution.

    mean:
        The packed mean, shape (n,).
    factor:
        A square root of the covariance, shape (n, m): factor @ factor.T is
        the covariance. It need not be triangular.
    packing:
        The map between packed vectors and typed values.
    fixed:
        ``{path: value}`` of fields that are not random, added when unpacking.
    """

    mean: Any
    factor: Any
    packing: Packing
    fixed: Any = None

    @property
    def dimension(self):
        """The number of standard normal coordinates z."""
        return self.factor.shape[-1]

    def transform(self, z):
        """The typed value at standard normal coordinates z."""
        return self.packing.unpack(self.mean + self.factor @ z, self.fixed)

    def pack(self, value):
        return self.packing.pack(value)

    def unpack(self, vector):
        return self.packing.unpack(vector, self.fixed)

    def gaussian(self, mean_z, factor_z):
        """The Gaussian of x when z ~ N(mean_z, factor_z factor_z^T)."""
        return Gaussian(
            mean=self.mean + self.factor @ mean_z,
            factor=self.factor @ factor_z,
            packing=self.packing,
            fixed=self.fixed,
        )


def _numpyro_affine(d, data_type=None, path=None):
    """``(mean, factor, shape)`` of a NumPyro Gaussian, or None."""
    if isinstance(d, dist.Independent):
        inner = _numpyro_affine(d.base_dist)
        if inner is None:
            return None
        return inner
    if isinstance(d, dist.Normal):
        loc, scale = jnp.broadcast_arrays(d.loc, d.scale)
        shape = tuple(d.batch_shape) + tuple(d.event_shape)
        loc = jnp.broadcast_to(loc, shape).reshape(-1)
        scale = jnp.broadcast_to(scale, shape).reshape(-1)
        return loc, jnp.diag(scale), shape
    if isinstance(d, dist.MultivariateNormal) and not d.batch_shape:
        return d.loc, d.scale_tril, tuple(d.event_shape)
    return None


def _not_gaussian(p, why=""):
    title = p._display_title() if hasattr(p, "_display_title") else type(p).__name__
    return TypeError(
        f"{title} has no Gaussian affine form{': ' + why if why else ''}. "
        "GaussianQuadratic needs a Gaussian measure (NumPyro Normal or "
        "MultivariateNormal fields, ai.Gaussian, or a class defining gaussian_affine())"
    )


def gaussian_affine(p):
    """
    The affine form x = m + F z of ONE Gaussian distribution.

    Raises ``TypeError`` when ``p`` is not one of the supported Gaussian
    forms. A structured distribution qualifies when every random field is a
    NumPyro ``Normal`` or ``MultivariateNormal`` (possibly a function of the
    conditions, which must then be bound) or a joint block of one; fields
    that depend on other fields do not.
    """
    if hasattr(p, "gaussian_affine") and callable(p.gaussian_affine):
        return p.gaussian_affine()
    if isinstance(p, dist.Distribution):
        p = NumPyroDistribution(distribution=p)
    if isinstance(p, NumPyroDistribution):
        got = _numpyro_affine(p.distribution)
        if got is None:
            raise _not_gaussian(p)
        mean, factor, shape = got
        return GaussianAffine(mean, factor, Packing(None, ("",), (shape,)))
    from ..distributions.structured import StructuredDistribution

    if isinstance(p, BoundConditionalDistribution) and isinstance(p.parent, StructuredDistribution):
        sd = p.parent
        conds = tuple(sd._coerce_conditions(p._parent_values(())))
        if p._condition_schema().kind != "none":
            raise _not_gaussian(p, "bind every condition first")
        return _structured_affine(sd, conds)
    if isinstance(p, StructuredDistribution):
        if p._condition_schema().kind != "none":
            raise _not_gaussian(p, "bind its conditions first")
        return _structured_affine(p, ())
    raise _not_gaussian(p)


def _structured_affine(sd, conds):
    from ..distributions.structured import Block, ConditionalLeaf, Joint

    means, factors, paths, shapes = [], [], [], []
    x = dict(sd.fixed_values())
    for path in sd.random_paths():
        rec = sd.field_at(path)
        if isinstance(rec, ConditionalLeaf):
            raise _not_gaussian(sd, f"the field {path!r} depends on other fields")
        if isinstance(rec, Joint):
            jf = rec.distribution
            if isinstance(jf.source, dist.Distribution):
                src = jf.source
            elif callable(jf.source) and not hasattr(jf.source, "sample_single"):
                src = jf._numpyro(tuple(sd._block_conditions(sd._units[path], conds)))
            else:
                src = None
            got = _numpyro_affine(src) if src is not None else None
            if got is None:
                raise _not_gaussian(sd, f"the joint block {path!r} is not Gaussian")
            head = path[: len(path) - len(rec.label)]
            means.append(got[0])
            factors.append(got[1])
            for n in rec.names:
                paths.append(head + n)
                shapes.append(())
            continue
        if isinstance(rec, Block):
            raise _not_gaussian(sd, f"the field {path!r} is a block")
        d = sd.leaf_distribution(path, x, conds)
        got = _numpyro_affine(d)
        if got is None:
            raise _not_gaussian(sd, f"the field {path!r} is {type(d).__name__}")
        means.append(got[0])
        factors.append(got[1])
        paths.append(path)
        shapes.append(got[2])
    fixed = {p: v for p, v in sd.fixed_values().items()}
    return GaussianAffine(
        jnp.concatenate(means), block_diag(*factors),
        Packing(sd.data_type, tuple(paths), tuple(shapes)), fixed,
    )


# ============================================================
# Gaussian distribution
# ============================================================

@dataclass(eq=False)
class Gaussian(Distribution):
    """
    ONE Gaussian value x = mean + factor @ z, z ~ N(0, I), in packed form.

    mean:
        The packed mean, shape (n,).
    factor:
        A square root of the covariance, shape (n, n).
    packing:
        A ``Packing`` between vectors and typed values; None for a raw vector.
    fixed:
        Values of fields that are not random, added to every typed value.
    """

    mean: Any = None
    factor: Any = None
    packing: Any = None
    fixed: Any = None

    _category = "Gaussian distribution"

    def __post_init__(self):
        if self.packing is None:
            n = jnp.shape(self.mean)[-1]
            self.packing = Packing(None, ("",), ((n,),))

    @classmethod
    def from_affine(cls, mean, scale_tril_or_factor, parameter_type=None):
        """A Gaussian with a typed (or raw) mean and a covariance square root.

        Every field of ``parameter_type`` is random, in flat field order.
        """
        if parameter_type is None:
            return cls(mean=jnp.asarray(mean), factor=scale_tril_or_factor)
        flat = mean.to_flat_dict()
        paths = tuple(parameter_type.flat_field_specs())
        shapes = tuple(jnp.shape(flat[p]) for p in paths)
        packing = Packing(parameter_type, paths, shapes)
        return cls(mean=packing.pack(mean), factor=scale_tril_or_factor, packing=packing)

    def _output_type(self):
        return self.packing.data_type if self.packing.data_type is not None else Any

    @property
    def dimension(self):
        return jnp.shape(self.mean)[-1]

    @property
    def unit_dim(self):
        return self.factor.shape[-1]

    @property
    def covariance(self):
        return self.factor @ self.factor.T

    def gaussian_affine(self):
        return GaussianAffine(self.mean, self.factor, self.packing, self.fixed)

    def sample_single(self, key):
        """Given ONE key, return ONE value mean + factor @ z."""
        z = jax.random.normal(key, (self.factor.shape[-1],))
        return self.packing.unpack(self.mean + self.factor @ z, self.fixed)

    def logpdf_single(self, value):
        """Given ONE value, return its Gaussian log density."""
        r = self.packing.pack(value) - self.mean
        n = r.shape[0]
        z = jnp.linalg.solve(self.factor, r)
        _, logdet = jnp.linalg.slogdet(self.factor)
        return -0.5 * jnp.dot(z, z) - 0.5 * n * _LOG_2PI - logdet

    def from_unit_single(self, u):
        """Given ONE point of the unit cube, return mean + factor @ ndtri(u)."""
        return self.packing.unpack(self.mean + self.factor @ ndtri(u), self.fixed)

    def _display_config(self):
        from ..display import html_value
        out = {"type": getattr(self.packing.data_type, "__name__", "vector")}
        try:
            mean = self.packing.unpack(self.mean, self.fixed) if jnp.ndim(self.mean) == 1 else None
            if mean is not None and hasattr(mean, "_repr_html_"):
                out["mean"] = html_value(mean._repr_html_())
            else:
                out["mean"] = np.asarray(self.mean)
            out["covariance"] = np.round(np.asarray(self.covariance), 6) \
                if jnp.ndim(self.factor) == 2 else f"batched, shape {jnp.shape(self.factor)}"
        except Exception:  # noqa: BLE001 - traced values
            pass
        return out


# ============================================================
# Truncated Gaussian with independent coordinates
# ============================================================

def _log_mass(mu, sigma, lower, upper):
    """log P(lower < X < upper) for X ~ N(mu, sigma^2), per coordinate."""
    a, b = (lower - mu) / sigma, (upper - mu) / sigma
    # log(Phi(b) - Phi(a)), stable on both tails.
    upper_tail = a > 0
    hi = jnp.where(upper_tail, log_ndtr(-a), log_ndtr(b))
    lo = jnp.where(upper_tail, log_ndtr(-b), log_ndtr(a))
    diff = jnp.where(hi > lo, hi + jnp.log1p(-jnp.exp(jnp.minimum(lo - hi, 0.0))), -jnp.inf)
    return jnp.where(b > a, diff, -jnp.inf)


@dataclass(eq=False)
class TruncatedGaussian(Distribution):
    """
    ONE value with independent Gaussian coordinates truncated to a box.

    mean, scale, lower, upper:
        Packed arrays of shape (n,): the untruncated means and standard
        deviations, and the box bounds (``-inf`` / ``inf`` for none).
    packing:
        A ``Packing`` between vectors and typed values; None for a raw vector.
    """

    mean: Any = None
    scale: Any = None
    lower: Any = None
    upper: Any = None
    packing: Any = None

    _category = "Truncated Gaussian distribution"

    def __post_init__(self):
        n = jnp.shape(self.mean)[-1]
        if self.lower is None:
            self.lower = jnp.full((n,), -jnp.inf)
        if self.upper is None:
            self.upper = jnp.full((n,), jnp.inf)
        if self.packing is None:
            self.packing = Packing(None, ("",), ((n,),))

    def _output_type(self):
        return self.packing.data_type if self.packing.data_type is not None else Any

    def _display_config(self):
        try:
            return {"mean": np.asarray(self.mean), "scale": np.asarray(self.scale),
                    "lower": np.asarray(self.lower), "upper": np.asarray(self.upper)}
        except Exception:  # noqa: BLE001 - traced values
            return {}

    @property
    def unit_dim(self):
        return jnp.shape(self.mean)[-1]

    def log_normalizer(self):
        """log of the Gaussian mass inside the box (the C of the overlap formula)."""
        return jnp.sum(_log_mass(self.mean, self.scale, self.lower, self.upper))

    def from_unit_single(self, u):
        """Given ONE point of the unit cube, return ONE value (inverse CDF per coordinate)."""
        a = ndtr((self.lower - self.mean) / self.scale)
        b = ndtr((self.upper - self.mean) / self.scale)
        p = jnp.clip(a + u * (b - a), 1e-12, 1 - 1e-12)
        x = self.mean + self.scale * ndtri(p)
        return self.packing.unpack(jnp.clip(x, self.lower, self.upper))

    def sample_single(self, key):
        """Given ONE key, return ONE value."""
        u = jax.random.uniform(key, jnp.shape(self.mean))
        return self.from_unit_single(u)

    def logpdf_single(self, value):
        """Given ONE value, return its log density (``-inf`` outside the box)."""
        x = self.packing.pack(value)
        inside = jnp.all((x >= self.lower) & (x <= self.upper))
        lp = jnp.sum(-0.5 * ((x - self.mean) / self.scale) ** 2 - jnp.log(self.scale)
                     - 0.5 * _LOG_2PI)
        return jnp.where(inside, lp - self.log_normalizer(), -jnp.inf)


def truncated_gaussian_product(p, q):
    """
    ``(log overlap, normalized product)`` of two truncated Gaussians with
    independent coordinates:

        int p(x) q(x) dx = N(mu_1; mu_2, s_1^2 + s_2^2) C_* / (C_1 C_2)

    per coordinate, where C_* is the mass of the product Gaussian on the
    intersection of the boxes. Disjoint boxes give ``-inf``; the product is
    then not a distribution and its parameters are NaN.
    """
    v1, v2 = p.scale ** 2, q.scale ** 2
    v = 1.0 / (1.0 / v1 + 1.0 / v2)
    mu = v * (p.mean / v1 + q.mean / v2)
    lower = jnp.maximum(p.lower, q.lower)
    upper = jnp.minimum(p.upper, q.upper)
    s = jnp.sqrt(v)
    gauss = -0.5 * (p.mean - q.mean) ** 2 / (v1 + v2) - 0.5 * jnp.log(v1 + v2) - 0.5 * _LOG_2PI
    log_c = _log_mass(mu, s, lower, upper)
    log_z = (jnp.sum(gauss) + jnp.sum(log_c) - p.log_normalizer() - q.log_normalizer())
    ok = jnp.all(upper > lower)
    log_z = jnp.where(ok, log_z, -jnp.inf)
    nan = jnp.where(ok, 0.0, jnp.nan)
    post = TruncatedGaussian(mean=mu + nan, scale=s + nan, lower=lower, upper=upper,
                             packing=p.packing)
    return log_z, post
