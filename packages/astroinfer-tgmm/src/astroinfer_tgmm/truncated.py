"""
Truncated Gaussian laws with independent coordinates, and the closed-form
overlap of two of them.

    TruncatedGaussian         ONE value whose coordinates are independent
                              Gaussians truncated to a box
    truncated_gaussian_product  log ∫ p q dx and the normalized product p q / Z
    TruncatedGaussianOverlap  the overlap as a core marginalization rule; inside
                              ``MixtureOverlap`` it integrates TGMM mixtures

The overlap needs independent coordinates: the mass of a correlated Gaussian
in a box is not a product of one-dimensional probabilities.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from astroinfer import (
    Distribution,
    LogDensity,
    Marginal,
    MarginalizationRule,
    NamedArray,
    Parameters,
    VectorLayout,
)
from jax.scipy.special import log_ndtr, ndtr, ndtri

__all__ = ["TruncatedGaussian", "TruncatedGaussianOverlap", "truncated_gaussian_product"]

_LOG_2PI = math.log(2.0 * math.pi)
_LN2 = math.log(2.0)

# Infinite bounds become this many standard deviations, so that no gradient
# meets an infinity; the mass beyond it is below exp(-5e5).
_BIG = 1e3


# ============================================================
# One-dimensional pieces (elementwise)
# ============================================================

def _raw(x):
    return x.values if isinstance(x, NamedArray) else x


def _core_shape(x):
    return tuple(x.core_shape) if isinstance(x, NamedArray) else tuple(jnp.shape(x))


def _float(x):
    """``x`` as a floating array, keeping NamedArray and typed values."""
    if isinstance(x, (NamedArray, Parameters)):
        return x
    x = jnp.asarray(x)
    if not jnp.issubdtype(x.dtype, jnp.floating):
        x = x.astype(jnp.result_type(float))
    return x


def _standardized(x, m, s, fill):
    """``(x - m) / s``, with ``fill`` where ``x`` is infinite."""
    finite = jnp.isfinite(x)
    return jnp.where(finite, (jnp.where(finite, x, m) - m) / s, fill)


def _log1mexp(x):
    """``log(1 - e^x)`` for ``x <= 0``, stable near 0 and for large ``|x|``."""
    x = jnp.minimum(x, -jnp.finfo(jnp.result_type(x)).tiny)
    near = x > -_LN2
    return jnp.where(near, jnp.log(-jnp.expm1(jnp.where(near, x, -1.0))),
                     jnp.log1p(-jnp.exp(jnp.where(near, -1.0, x))))


def _log_mass(a, b):
    """``log(Φ(b) - Φ(a))`` per coordinate for standardized bounds; ``-inf``
    for an empty interval. Both tails are accurate and gradients are finite."""
    empty = ~(b > a)
    b = jnp.where(empty, a + 1.0, b)
    upper = a > 0
    hi = jnp.where(upper, log_ndtr(-a), log_ndtr(b))
    lo = jnp.where(upper, log_ndtr(-b), log_ndtr(a))
    return jnp.where(empty, -jnp.inf, hi + _log1mexp(lo - hi))


def _log_box_mass(m, s, lower, upper):
    """``log P(lower ≤ X ≤ upper)`` per coordinate for ``X ~ N(m, s²)``."""
    return _log_mass(_standardized(lower, m, s, -_BIG), _standardized(upper, m, s, _BIG))


# ============================================================
# The law
# ============================================================

def _typed_size(mean: Parameters) -> int:
    return int(sum(math.prod(jnp.shape(v)[len(axes):]) for _, v, axes in mean._leaves()))


class TruncatedGaussian(Distribution):
    r"""
    ONE value whose coordinates are independent Gaussians truncated to a box:

    .. math::

        p(x) = \prod_j \frac{\mathcal{N}(x_j \mid m_j, s_j^2)\,
               \mathbb{1}[a_j \le x_j \le b_j]}{\Phi(\beta_j) - \Phi(\alpha_j)},
        \qquad \alpha_j = \frac{a_j - m_j}{s_j},\ \beta_j = \frac{b_j - m_j}{s_j}.

    ``mean`` is a scalar, an array (one event of that shape) or a typed value.
    ``scale``, ``lower`` and ``upper`` broadcast against one event (a typed
    mean takes values of its type or arrays over its packed coordinates);
    infinite bounds mean no truncation. Named axes on any of them are batch
    axes and align by name.
    """

    _category = "Distribution (truncated Gaussian)"

    def __init__(self, mean, scale, lower=-jnp.inf, upper=jnp.inf) -> None:
        mean = _float(mean)
        if isinstance(mean, Parameters):
            self.output_type = type(mean)
            event_shape = None
            size = _typed_size(mean)
            want = (size,)
        else:
            event_shape = _core_shape(mean)
            size = math.prod(event_shape)
            want = event_shape
        values = {"scale": _float(scale), "lower": _float(lower), "upper": _float(upper)}
        for name, v in values.items():
            if isinstance(v, Parameters):
                if event_shape is not None or type(v) is not type(mean):
                    raise TypeError(f"{name} is a {type(v).__name__}; the mean is not")
                continue
            got = _core_shape(v)
            try:
                ok = np.broadcast_shapes(got, want) == tuple(want)
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(
                    f"{name} has core shape {got}, which does not broadcast to one event {want}; "
                    "name batch dimensions with with_axes"
                )
        self.mean = mean
        self.scale = values["scale"]
        self.lower = values["lower"]
        self.upper = values["upper"]
        self._event_shape = event_shape
        self._k = int(size)

    @property
    def dimension(self) -> int:
        return self._k

    @property
    def unit_dim(self) -> int:
        return self._k

    def _event_rank(self):
        return None if self._event_shape is None else len(self._event_shape)

    # --- packing ONE value into its coordinate vector

    def _pack(self, value):
        if self._event_shape is None:
            return VectorLayout.from_template(self.mean).pack(value)
        v = jnp.asarray(_raw(value))
        if v.shape != self._event_shape:
            raise ValueError(f"Expected a value of shape {self._event_shape}, got {v.shape}")
        return jnp.ravel(v)

    def _unpack(self, vector):
        if self._event_shape is None:
            return VectorLayout.from_template(self.mean).unpack(vector)
        return jnp.reshape(vector, self._event_shape)

    def _vector(self, x):
        if isinstance(x, Parameters):
            return self._pack(x)
        x = jnp.asarray(_raw(x))
        if self._event_shape is None:
            return jnp.broadcast_to(x, (self._k,))
        return jnp.ravel(jnp.broadcast_to(x, self._event_shape))

    def _vectors(self):
        """``(m, s, a, b)`` of ONE law as vectors of length ``dimension``."""
        m = self._pack(self.mean)
        s, a, b = (self._vector(x).astype(m.dtype) for x in (self.scale, self.lower, self.upper))
        return m, s, a, b

    # --- single-object capabilities

    def log_normalizer(self):
        """``log Π_j (Φ(β_j) - Φ(α_j))``, the Gaussian mass inside the box."""
        m, s, a, b = self._vectors()
        return jnp.sum(_log_box_mass(m, s, a, b))

    def logpdf_single(self, value):
        m, s, a, b = self._vectors()
        x = self._pack(value)
        inside = jnp.all((x >= a) & (x <= b))
        z = (x - m) / s
        lp = jnp.sum(-0.5 * z * z - jnp.log(s)) - 0.5 * self._k * _LOG_2PI
        return jnp.where(inside, lp - jnp.sum(_log_box_mass(m, s, a, b)), -jnp.inf)

    def from_unit_single(self, u):
        """Inverse CDF per coordinate, on the tail side of the mean where the
        CDF keeps its relative precision; increasing in every ``u_j``."""
        m, s, a, b = self._vectors()
        alpha = _standardized(a, m, s, -_BIG)
        beta = _standardized(b, m, s, _BIG)
        flip = alpha > 0
        lo = jnp.where(flip, ndtr(-alpha), ndtr(alpha))
        hi = jnp.where(flip, ndtr(-beta), ndtr(beta))
        p = lo + u * (hi - lo)
        eps = jnp.finfo(p.dtype).eps
        p = jnp.clip(p, jnp.finfo(p.dtype).tiny, 1.0 - eps)
        z = jnp.where(flip, -ndtri(p), ndtri(p))
        return self._unpack(m + s * jnp.clip(z, alpha, beta))

    def sample_single(self, key):
        m = self._pack(self.mean)
        return self.from_unit_single(jax.random.uniform(key, (self._k,), dtype=m.dtype))

    def _display_math(self):
        return r"\prod_j \mathcal{N}_{[a_j,b_j]}(x_j\mid m_j,\,s_j^2)"


# ============================================================
# The overlap
# ============================================================

def _check_pair(p, q):
    for side, d in (("density", p), ("measure", q)):
        if not isinstance(d, TruncatedGaussian):
            raise TypeError(
                f"TruncatedGaussianOverlap: the {side} is {type(d).__name__}, not a TruncatedGaussian"
            )
    if p.dimension != q.dimension or p._event_shape != q._event_shape or (
            p._event_shape is None and VectorLayout.from_template(p.mean)
            != VectorLayout.from_template(q.mean)):
        raise ValueError("The two truncated Gaussians are over different coordinates")


def _product(p, q, posterior):
    _check_pair(p, q)
    m1, s1, a1, b1 = p._vectors()
    m2, s2, a2, b2 = q._vectors()
    v1, v2 = s1 * s1, s2 * s2
    v = v1 + v2
    gauss = -0.5 * (m1 - m2) ** 2 / v - 0.5 * jnp.log(v) - 0.5 * _LOG_2PI
    mu = (m1 * v2 + m2 * v1) / v
    s = s1 * s2 / jnp.sqrt(v)
    lower, upper = jnp.maximum(a1, a2), jnp.minimum(b1, b2)
    log_z = (jnp.sum(gauss) + jnp.sum(_log_box_mass(mu, s, lower, upper))
             - jnp.sum(_log_box_mass(m1, s1, a1, b1)) - jnp.sum(_log_box_mass(m2, s2, a2, b2)))
    if not posterior:
        return log_z, None
    valid = jnp.isfinite(log_z)
    nan = jnp.where(valid, 0.0, jnp.nan)
    if p._event_shape is None:
        post = TruncatedGaussian(p._unpack(mu + nan), s + nan, lower, upper)
    else:
        shape = p._event_shape
        post = TruncatedGaussian(jnp.reshape(mu + nan, shape), jnp.reshape(s + nan, shape),
                                 jnp.reshape(lower, shape), jnp.reshape(upper, shape))
    return log_z, post


def truncated_gaussian_product(p: TruncatedGaussian, q: TruncatedGaussian):
    r"""
    ``(log Z, p q / Z)`` for ONE pair of truncated Gaussians over the same
    coordinates, with

    .. math::

        Z = \int p(x)\,q(x)\,dx = \prod_j \mathcal{N}(m_{1j} \mid m_{2j},\, s_{1j}^2 + s_{2j}^2)
            \,\frac{C_{*j}}{C_{1j}\,C_{2j}},

    where ``C_1``, ``C_2`` are the masses of the two Gaussians in their boxes
    and ``C_*`` that of the product Gaussian in the intersection. Disjoint
    boxes give ``log Z = -inf`` and a product with NaN parameters.
    """
    return _product(p, q, posterior=True)


@dataclass(frozen=True)
class TruncatedGaussianOverlap(MarginalizationRule):
    """
    The exact ``log ∫ p(x) q(x) dx`` of ONE truncated Gaussian density
    ``p`` (given as ``log_density(p)``) against ONE truncated Gaussian law
    ``q``, and the normalized product ``p q / Z`` as the conditional law
    (see ``truncated_gaussian_product``). Disjoint boxes give ``-inf`` and
    ``valid = False``. Use ``MixtureOverlap(TruncatedGaussianOverlap())``
    for mixtures of them.
    """

    @property
    def stochastic(self) -> bool:
        return False

    @staticmethod
    def _density(log_fn):
        if not isinstance(log_fn, LogDensity):
            raise TypeError("TruncatedGaussianOverlap needs log_fn=log_density(p)")
        return log_fn.distribution

    def marginalize_single(self, log_fn, measure, *, key=None) -> Marginal:
        log_z, post = _product(self._density(log_fn), measure, posterior=True)
        return Marginal(log_z, post, jnp.isfinite(log_z))

    def log_integral_single(self, log_fn, measure, *, key=None):
        return _product(self._density(log_fn), measure, posterior=False)[0]
