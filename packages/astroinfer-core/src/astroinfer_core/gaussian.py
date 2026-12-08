"""
Gaussian mathematics: covariance operators, the Gaussian law, linear-Gaussian
factors and the analytic quadratic marginalization rule.

Every routine here works on ONE object (one covariance, one law, one factor)
with real arrays; batch with ``map``. Linear algebra uses triangular solves,
Cholesky and QR factorizations; no covariance or normal-equation matrix is
inverted explicitly.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import ndtri

from .axes import AxisError, NamedArray
from .display import RichDisplay
from .distributions import Distribution
from .marginalization import LogDensity, Marginal, MarginalizationRule
from .parameters import Parameters, VectorLayout

_LOG_2PI = math.log(2.0 * math.pi)

#: A column of a QR factor counts as rank deficient when its diagonal entry is
#: at most this multiple of ``max(n, k) * eps`` times the column norm.
_RANK_RTOL = 100.0


# ============================================================
# Small helpers
# ============================================================

def _traced(*values) -> bool:
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(values))


def _core_shape(x) -> tuple[int, ...]:
    return tuple(x.core_shape) if isinstance(x, NamedArray) else tuple(jnp.shape(x))


def _real(x, what):
    """``x`` as a real floating array (NamedArray metadata kept)."""
    if isinstance(x, NamedArray):
        return NamedArray(_real(x.values, what), x.axes)
    x = jnp.asarray(x)
    if jnp.iscomplexobj(x):
        raise TypeError(
            f"{what} must be real; whiten complex data into a real representation with "
            "the proper normalization first"
        )
    if not jnp.issubdtype(x.dtype, jnp.floating):
        x = x.astype(jnp.result_type(float))
    return x


def _raw(x):
    return x.values if isinstance(x, NamedArray) else x


def _check_positive(x, what):
    if not _traced(x) and not np.all(np.asarray(_raw(x)) > 0):
        raise ValueError(f"{what} must be strictly positive")


def _check_lower(L, what):
    """Eagerly check a lower-triangular factor with a positive diagonal."""
    if _traced(L):
        return
    v = np.asarray(_raw(L))
    if np.any(np.triu(v, 1) != 0):
        raise ValueError(f"{what} must be lower triangular")
    if not np.all(np.diagonal(v, axis1=-2, axis2=-1) > 0):
        raise ValueError(f"{what} must have a strictly positive diagonal")


def _operand(x, n, what="x"):
    x = _real(x, what)
    if x.ndim not in (1, 2) or x.shape[0] != n:
        raise ValueError(f"{what} must have shape ({n},) or ({n}, k), got {x.shape}")
    return x


def _column(v, x):
    """``v`` of shape (n,) shaped to broadcast against ``x`` of shape (n,) or (n, k)."""
    return v if x.ndim == 1 else v[:, None]


def _register(cls, names):
    """Register a frozen dataclass as a pytree whose leaves are ``names``.
    Unflattening bypasses ``__init__`` so that transformations can rebuild it
    from tracers or placeholders."""

    def flatten(obj):
        return tuple(getattr(obj, n) for n in names), None

    def unflatten(_, children):
        obj = object.__new__(cls)
        for n, c in zip(names, children):
            object.__setattr__(obj, n, c)
        return obj

    jax.tree_util.register_pytree_node(cls, flatten, unflatten)
    return cls


def _indices(indices, dimension, what) -> tuple[int, ...]:
    """Unique valid nonnegative integer positions in ``range(dimension)``."""
    try:
        idx = tuple(operator.index(i) for i in indices)
    except TypeError:
        raise TypeError(f"{what} needs a sequence of Python integers, got {indices!r}") from None
    if len(set(idx)) != len(idx):
        raise ValueError(f"{what}: repeated indices {idx}")
    bad = [i for i in idx if not 0 <= i < dimension]
    if bad:
        raise ValueError(f"{what}: indices {bad} are outside range({dimension})")
    return idx


def _full_rank(R, A) -> jax.Array:
    """Whether the QR factor ``R`` of ``A`` (n, k) shows full column rank,
    judged column by column relative to the column norms of ``A`` (the
    same test as a QR of the column-equilibrated matrix)."""
    n, k = A.shape
    norms = jax.lax.stop_gradient(jnp.sqrt(jnp.sum(A * A, axis=0)))
    diag = jax.lax.stop_gradient(jnp.abs(jnp.diagonal(R)))
    tol = _RANK_RTOL * max(n, k) * jnp.finfo(A.dtype).eps
    return jnp.all(diag > tol * norms)


def _lower_scale(R, left=None):
    """The lower-triangular ``S`` (positive diagonal) with
    ``S Sᵀ = B R⁻¹ R⁻ᵀ Bᵀ`` for an upper-triangular ``R`` and ``B = left``
    (identity if None), from a QR of ``(B R⁻¹)ᵀ``."""
    k = R.shape[0]
    rhs = jnp.eye(k, dtype=R.dtype) if left is None else left.T
    mt = solve_triangular(R, rhs, trans="T", lower=False)
    _, r2 = jnp.linalg.qr(mt)
    sign = jnp.where(jnp.diagonal(r2) < 0, -1.0, 1.0).astype(R.dtype)
    return r2.T * sign[None, :]


@jax.custom_jvp
def _design_guard(x, design, bad):
    """``x`` unchanged; its tangent is NaN when ``bad`` and the design has a
    nonzero tangent, so derivatives that JAX's QR rule gets wrong at rank
    deficiency are reported instead of hidden."""
    return x


def _design_guard_jvp(primals, tangents):
    from jax.custom_derivatives import SymbolicZero

    x, _, bad = primals
    dx, ddesign, _ = tangents
    if isinstance(dx, SymbolicZero):
        dx = jnp.zeros_like(x)
    if isinstance(ddesign, SymbolicZero):
        return x, dx
    return x, dx + jnp.where(bad, jnp.nan, 0.0).astype(x.dtype) * jnp.sum(ddesign)


_design_guard.defjvp(_design_guard_jvp, symbolic_zeros=True)


def _nan_like(x):
    return jnp.full(jnp.shape(x), jnp.nan, dtype=jnp.result_type(x))


# ============================================================
# Covariance operators
# ============================================================

@runtime_checkable
class Covariance(Protocol):
    """One covariance ``C`` of dimension ``n``. ``whiten`` applies a ``W``
    with ``WᵀW = C⁻¹``, ``color`` applies ``W⁻¹`` and ``logdet`` is
    ``log det C``. Operands have shape ``(n,)`` or ``(n, k)``."""

    @property
    def dimension(self) -> int: ...

    def whiten(self, x: jax.Array) -> jax.Array: ...

    def color(self, x: jax.Array) -> jax.Array: ...

    def logdet(self) -> jax.Array: ...


@dataclass(frozen=True, eq=False)
class DiagonalCovariance:
    """``C = diag(D)``: ``whiten(x) = D^(-1/2) x``, ``color(x) = D^(1/2) x``,
    ``log det C = Σ log D``. ``D`` must be strictly positive."""

    variance: jax.Array

    def __post_init__(self):
        v = _real(self.variance, "variance")
        if len(_core_shape(v)) != 1:
            raise ValueError(f"variance must have shape (n,), got {_core_shape(v)}")
        _check_positive(v, "variance")
        object.__setattr__(self, "variance", v)

    @property
    def dimension(self) -> int:
        return _core_shape(self.variance)[0]

    def whiten(self, x):
        x = _operand(x, self.dimension)
        return x / _column(jnp.sqrt(self.variance), x)

    def color(self, x):
        x = _operand(x, self.dimension)
        return x * _column(jnp.sqrt(self.variance), x)

    def logdet(self):
        return jnp.sum(jnp.log(self.variance))


@dataclass(frozen=True, eq=False)
class CholeskyCovariance:
    """``C = L Lᵀ`` with ``L`` lower triangular with a positive diagonal:
    ``whiten(x) = L⁻¹ x`` (triangular solve), ``color(x) = L x``,
    ``log det C = 2 Σ log L_jj``."""

    scale_tril: jax.Array

    def __post_init__(self):
        L = _real(self.scale_tril, "scale_tril")
        s = _core_shape(L)
        if len(s) != 2 or s[0] != s[1]:
            raise ValueError(f"scale_tril must have shape (n, n), got {s}")
        _check_lower(L, "scale_tril")
        object.__setattr__(self, "scale_tril", L)

    @property
    def dimension(self) -> int:
        return _core_shape(self.scale_tril)[0]

    def whiten(self, x):
        x = _operand(x, self.dimension)
        return solve_triangular(self.scale_tril, x, lower=True)

    def color(self, x):
        x = _operand(x, self.dimension)
        return self.scale_tril @ x

    def logdet(self):
        return 2.0 * jnp.sum(jnp.log(jnp.diagonal(self.scale_tril)))


@dataclass(frozen=True, eq=False)
class LowRankCovariance:
    """
    ``C = D + U Uᵀ`` with ``D`` (n,) strictly positive and ``U`` (n, r).

    With ``V = D^(-1/2) U`` and the r×r Cholesky factor ``K Kᵀ = I + VᵀV``,
    ``color(x) = D^(1/2) (I + V (I + K)⁻¹ Vᵀ) x`` and
    ``whiten(x) = (I - V (I + Kᵀ)⁻¹ K⁻¹ Vᵀ) D^(-1/2) x`` (its inverse, by
    Woodbury), so ``color colorᵀ = C``. ``log det C = Σ log D + 2 Σ log K_jj``.
    Only r×r matrices are factorized; no n×n matrix is formed. ``I + VᵀV`` has
    eigenvalues at least 1, so derivatives stay finite at ``U = 0``, at rank
    changes and at repeated singular values (no eigenvectors are used).
    """

    diagonal: jax.Array
    factor: jax.Array

    def __post_init__(self):
        d = _real(self.diagonal, "diagonal")
        u = _real(self.factor, "factor")
        ds, us = _core_shape(d), _core_shape(u)
        if len(ds) != 1:
            raise ValueError(f"diagonal must have shape (n,), got {ds}")
        if len(us) != 2 or us[0] != ds[0]:
            raise ValueError(f"factor must have shape ({ds[0]}, r), got {us}")
        _check_positive(d, "diagonal")
        object.__setattr__(self, "diagonal", d)
        object.__setattr__(self, "factor", u)

    @property
    def dimension(self) -> int:
        return _core_shape(self.diagonal)[0]

    @property
    def rank(self) -> int:
        return _core_shape(self.factor)[1]

    def _small(self):
        s = jnp.sqrt(self.diagonal)
        v = self.factor / s[:, None]
        r = v.shape[1]
        k = jnp.linalg.cholesky(jnp.eye(r, dtype=v.dtype) + v.T @ v)
        return s, v, k

    def whiten(self, x):
        x = _operand(x, self.dimension)
        s, v, k = self._small()
        y = x / _column(s, x)
        if not self.rank:
            return y
        t = solve_triangular(k, v.T @ y, lower=True)
        t = solve_triangular(k.T + jnp.eye(self.rank, dtype=k.dtype), t, lower=False)
        return y - v @ t

    def color(self, x):
        x = _operand(x, self.dimension)
        s, v, k = self._small()
        if self.rank:
            t = solve_triangular(k + jnp.eye(self.rank, dtype=k.dtype), v.T @ x, lower=True)
            x = x + v @ t
        return x * _column(s, x)

    def logdet(self):
        out = jnp.sum(jnp.log(self.diagonal))
        if not self.rank:
            return out
        _, _, k = self._small()
        return out + 2.0 * jnp.sum(jnp.log(jnp.diagonal(k)))


_register(DiagonalCovariance, ("variance",))
_register(CholeskyCovariance, ("scale_tril",))
_register(LowRankCovariance, ("diagonal", "factor"))


# ============================================================
# The Gaussian law
# ============================================================

def _real_support(c) -> bool:
    from numpyro.distributions import constraints

    if c is None:
        return True
    while hasattr(c, "base_constraint"):
        c = c.base_constraint
    return type(c) is type(constraints.real)


def _typed_size(mean: Parameters) -> int:
    """The number of numeric coordinates of ONE value of ``mean``'s type."""
    specs = type(mean).flat_field_specs()
    supports = type(mean).leaf_supports()
    size = 0
    for path, values, _ in mean._leaves():
        values = values.values if isinstance(values, NamedArray) else jnp.asarray(values)
        if not _real_support(supports.get(path)):
            raise ValueError(
                f"{type(mean).__name__}.{path} has support {supports[path]}; a Gaussian is "
                "a law on all real coordinates and is not truncated automatically"
            )
        if values.dtype == jnp.bool_:
            raise TypeError(f"{type(mean).__name__}.{path} is Boolean, not a real coordinate")
        rank = specs[path].rank
        size += math.prod(values.shape[values.ndim - rank:])
    return size


class Gaussian[T](Distribution[T]):
    """
    A proper Gaussian over all real coordinates of ONE value:
    ``log p(x) = -½‖L⁻¹(x - m)‖² - Σ log L_jj - (k/2) log 2π``, with ``x`` and
    ``m`` packed into vectors of length ``k``.

    ``mean`` is a scalar, an array (one event of that shape) or a typed value;
    ``scale_tril`` is the lower-triangular ``(k, k)`` factor ``L``. Named axes
    on either are batch axes and align by name.
    """

    _category = "Distribution (Gaussian)"

    def __init__(self, mean: T, scale_tril) -> None:
        if isinstance(mean, Parameters):
            size = _typed_size(mean)
            event_shape = None
            self.output_type = type(mean)
        else:
            mean = _real(mean, "mean")
            event_shape = _core_shape(mean)
            size = math.prod(event_shape)
        scale_tril = _real(scale_tril, "scale_tril")
        s = _core_shape(scale_tril)
        if len(s) != 2 or s[0] != s[1]:
            hint = ("; name batch dimensions with with_axes" if len(s) > 2 else "")
            raise AxisError(f"scale_tril must have core shape (k, k), got {s}{hint}")
        if s[0] != size:
            raise ValueError(f"The mean has {size} coordinates but scale_tril is {s}")
        self._mean = mean
        self._scale_tril = scale_tril
        self._event_shape = event_shape
        self._k = int(size)

    @property
    def mean(self) -> T:
        return self._mean

    @property
    def scale_tril(self):
        return self._scale_tril

    @property
    def covariance(self):
        """``L Lᵀ``, materialized for inspection and interoperability."""
        L = _raw(self._scale_tril)
        C = L @ jnp.swapaxes(L, -1, -2)
        return NamedArray(C, self._scale_tril.axes) if isinstance(self._scale_tril, NamedArray) else C

    @property
    def dimension(self) -> int:
        return self._k

    @property
    def unit_dim(self) -> int:
        return self._k

    def _event_rank(self):
        return None if self._event_shape is None else len(self._event_shape)

    # --- packing ONE value into the coordinate vector

    def _layout(self) -> VectorLayout:
        return VectorLayout.from_template(self._mean)

    def _pack(self, value):
        if self._event_shape is None:
            return self._layout().pack(value)
        v = _real(value, "value")
        if v.shape != self._event_shape:
            raise ValueError(f"Expected a value of shape {self._event_shape}, got {v.shape}")
        return jnp.ravel(v)

    def _unpack(self, vector):
        if self._event_shape is None:
            return self._layout().unpack(vector)
        return jnp.reshape(vector, self._event_shape)

    def _mean_vector(self):
        return self._pack(self._mean)

    # --- single-object capabilities

    def sample_single(self, key) -> T:
        L = self._scale_tril
        z = jax.random.normal(key, (self._k,), dtype=L.dtype)
        return self._unpack(self._mean_vector() + L @ z)

    def logpdf_single(self, value):
        L = self._scale_tril
        z = solve_triangular(L, self._pack(value) - self._mean_vector(), lower=True)
        return (-0.5 * jnp.sum(z * z) - jnp.sum(jnp.log(jnp.abs(jnp.diagonal(L))))
                - 0.5 * self._k * _LOG_2PI)

    def from_unit_single(self, u) -> T:
        return self._unpack(self._mean_vector() + self._scale_tril @ ndtri(u))

    def _display_math(self):
        return r"\mathcal{N}(x\mid m,\,LL^\top)"


# ============================================================
# Linear-Gaussian factors
# ============================================================

@dataclass(frozen=True, eq=False)
class GaussianFactor(RichDisplay):
    """
    ``f(β) = c - ½‖y - Aβ‖²`` for ONE real coefficient vector ``β`` of
    length ``k``, with ``design`` A (n, k), ``target`` y (n,) and scalar
    ``log_constant`` c. A factor need not have full column rank.
    """

    design: jax.Array
    target: jax.Array
    log_constant: jax.Array

    _category = "Gaussian factor"

    def __post_init__(self):
        A = _real(self.design, "design")
        y = _real(self.target, "target")
        c = _real(self.log_constant, "log_constant")
        a, t, cs = _core_shape(A), _core_shape(y), _core_shape(c)
        if len(a) != 2:
            raise ValueError(f"design must have shape (n, k), got {a}")
        if t != (a[0],):
            raise ValueError(f"target must have shape ({a[0]},), got {t}")
        if cs != ():
            raise ValueError(f"log_constant must be a scalar, got shape {cs}")
        object.__setattr__(self, "design", A)
        object.__setattr__(self, "target", y)
        object.__setattr__(self, "log_constant", c)

    @property
    def dimension(self) -> int:
        return _core_shape(self.design)[1]

    def _display_math(self):
        return r"f(\beta)=c-\tfrac12\|y-A\beta\|^2"

    # --- construction

    @classmethod
    def from_observation(cls, data, design, covariance: Covariance, *, offset=0.0) -> GaussianFactor:
        """The likelihood ``N(data; design β + offset, C)`` as a factor:
        ``A = W design``, ``y = W (data - offset)``, ``c = -½(n log 2π + log det C)``."""
        data = _real(data, "data")
        design = _real(design, "design")
        if data.ndim != 1:
            raise ValueError(f"data must have shape (n,), got {data.shape}")
        n = data.shape[0]
        if design.ndim != 2 or design.shape[0] != n:
            raise ValueError(f"design must have shape ({n}, k), got {design.shape}")
        if covariance.dimension != n:
            raise ValueError(f"The covariance has dimension {covariance.dimension}, the data {n}")
        offset = _real(offset, "offset")
        if offset.shape not in ((), (n,)):
            raise ValueError(f"offset must be a scalar or have shape ({n},), got {offset.shape}")
        const = -0.5 * (n * _LOG_2PI + covariance.logdet())
        return cls(covariance.whiten(design), covariance.whiten(data - offset), const)

    @classmethod
    def from_prior(cls, prior: Gaussian) -> GaussianFactor:
        """The normalized log density of ONE Gaussian ``N(m, L Lᵀ)`` on ``β``:
        ``A = L⁻¹``, ``y = L⁻¹ m``, ``c = -(k/2) log 2π - Σ log L_jj``."""
        m, L = _prior_parts(prior)
        k = m.shape[0]
        design = solve_triangular(L, jnp.eye(k, dtype=L.dtype), lower=True)
        target = solve_triangular(L, m, lower=True)
        const = -0.5 * k * _LOG_2PI - jnp.sum(jnp.log(jnp.abs(jnp.diagonal(L))))
        return cls(design, target, const)

    @classmethod
    def combine(cls, *factors: GaussianFactor) -> GaussianFactor:
        """The product of factors of the same coefficient vector (stacked rows,
        summed constants). Valid for conditionally independent observations or
        blocks that are already jointly whitened."""
        if not factors:
            raise ValueError("combine needs at least one factor")
        k = factors[0].dimension
        dims = [f.dimension for f in factors]
        if any(d != k for d in dims):
            raise ValueError(f"combine needs factors of one coefficient dimension, got {dims}")
        return cls(jnp.concatenate([f.design for f in factors], axis=0),
                   jnp.concatenate([f.target for f in factors]),
                   sum((f.log_constant for f in factors), start=jnp.zeros(())))

    # --- coordinates

    def embed(self, indices: Sequence[int], dimension: int) -> GaussianFactor:
        """This factor as a function of a longer vector ``γ`` with
        ``β = γ[indices]``; other coordinates of ``γ`` do not enter."""
        idx = _indices(indices, dimension, "embed")
        if len(idx) != self.dimension:
            raise ValueError(f"embed needs {self.dimension} indices, got {len(idx)}")
        A = self.design
        design = jnp.zeros((A.shape[0], dimension), A.dtype).at[:, np.array(idx, dtype=int)].set(A)
        return GaussianFactor(design, self.target, self.log_constant)

    def condition(self, indices: Sequence[int], values) -> GaussianFactor:
        """The factor of the remaining coefficients (in their original order)
        with ``β[indices] = values``: ``y ← y - A[:, indices] values``."""
        k = self.dimension
        idx = _indices(indices, k, "condition")
        values = _real(values, "values")
        if values.shape != (len(idx),):
            raise ValueError(f"values must have shape ({len(idx)},), got {values.shape}")
        keep = np.array([j for j in range(k) if j not in set(idx)], dtype=int)
        A = self.design
        target = self.target - A[:, np.array(idx, dtype=int)] @ values
        return GaussianFactor(A[:, keep], target, self.log_constant)

    def compress(self) -> GaussianFactor:
        """
        The same function with at most ``min(n, k)`` rows: with the reduced
        QR ``A = QR``, ``y' = Qᵀy`` and ``c' = c - ½‖y - Qy'‖²``. A factor
        with ``n ≤ k`` is returned unchanged. Values are exact for any rank.
        Derivatives with respect to the target are exact for any rank;
        derivatives with respect to the design use JAX's QR rule, which needs
        full column rank, and are NaN for a rank-deficient design (compress
        only full-rank blocks that you differentiate).
        """
        A, y = self.design, self.target
        n, k = A.shape
        if n <= k:
            return self
        q, r = jnp.linalg.qr(A)
        y1 = q.T @ y
        e = y - q @ y1
        c1 = self.log_constant - 0.5 * jnp.sum(e * e)
        bad = ~_full_rank(r, A)
        return GaussianFactor(*(_design_guard(x, A, bad) for x in (r, y1, c1)))

    # --- evaluation

    def __call__(self, coefficients) -> jax.Array:
        b = _real(coefficients, "coefficients")
        if b.shape != (self.dimension,):
            raise ValueError(f"coefficients must have shape ({self.dimension},), got {b.shape}")
        r = self.target - self.design @ b
        return self.log_constant - 0.5 * jnp.sum(r * r)

    def fit(self) -> tuple[jax.Array, jax.Array]:
        """The maximizer ``β̂ = R⁻¹Qᵀy`` and its local covariance ``R⁻¹R⁻ᵀ``
        (not a Bayesian posterior). A design without full column rank raises
        eagerly; under a transformation it gives NaN."""
        A, y = self.design, self.target
        n, k = A.shape
        nan_beta = jnp.full((k,), jnp.nan, A.dtype)
        nan_cov = jnp.full((k, k), jnp.nan, A.dtype)
        if n < k:
            ok, beta, cov = jnp.asarray(False), nan_beta, nan_cov
        else:
            q, r = jnp.linalg.qr(A)
            ok = _full_rank(r, A)
            beta = solve_triangular(r, q.T @ y, lower=False)
            rinv = solve_triangular(r, jnp.eye(k, dtype=A.dtype), lower=False)
            cov = rinv @ rinv.T
        if not _traced(ok) and not bool(ok):
            raise np.linalg.LinAlgError("fit needs a design with full column rank")
        return jnp.where(ok, beta, nan_beta), jnp.where(ok, cov, nan_cov)

    def marginalize(self, *, prior: Gaussian | None) -> Marginal:
        """
        ``Z = ∫ f(β) p(β) dβ`` and the Gaussian conditional law of ``β``.

        With a proper ``prior`` ``N(m, L Lᵀ)`` the integral is in standardized
        coordinates ``β = m + Lz`` (the prior Jacobian cancels): a QR of
        ``[A L; I]`` and ``[y - A m; 0]``. ``prior=None`` integrates against
        Lebesgue measure on ``β``; this needs full column rank, and the
        result depends on the coefficient coordinates. With ``A = QR``,
        ``log Z = c - ½‖y - Aβ̂‖² - Σ log|R_jj| + (k/2) log 2π``. A rank
        deficient flat integral diverges: ``log_value = +inf``, ``valid = False``
        and NaN posterior parameters.
        """
        A, y, c = self.design, self.target, self.log_constant
        if prior is None:
            log_z, mean, scale, valid = _flat_marginal(A, y, c)
            return Marginal(log_z, Gaussian(mean, scale), valid)
        if not isinstance(prior, Gaussian):
            raise TypeError(f"prior must be a Gaussian or None, got {type(prior).__name__}")
        m, L = _prior_parts(prior)
        if m.shape[0] != self.dimension:
            raise ValueError(f"The prior has dimension {m.shape[0]}, the factor {self.dimension}")
        log_z, mean, scale, valid = _proper_marginal(A, y, c, m, L)
        return Marginal(log_z, Gaussian(prior._unpack(mean), scale), valid)


_register(GaussianFactor, ("design", "target", "log_constant"))


def _prior_parts(prior):
    """The mean vector and raw scale factor of ONE unbatched Gaussian."""
    if not isinstance(prior, Gaussian):
        raise TypeError(f"Expected a Gaussian, got {type(prior).__name__}")
    if prior.batch_layout.ndim:
        raise AxisError(f"Expected ONE Gaussian, got a batch {prior.batch_layout}; use map")
    return prior._mean_vector(), _raw(prior.scale_tril)


def _flat_marginal(A, y, c):
    n, k = A.shape
    dtype = A.dtype
    if k == 0:
        log_z = c - 0.5 * jnp.sum(y * y)
        return log_z, jnp.zeros((0,), dtype), jnp.zeros((0, 0), dtype), jnp.isfinite(log_z)
    nan_mean = jnp.full((k,), jnp.nan, dtype)
    nan_scale = jnp.full((k, k), jnp.nan, dtype)
    if n < k:
        return jnp.asarray(jnp.inf, dtype), nan_mean, nan_scale, jnp.asarray(False)
    q, r = jnp.linalg.qr(A)
    ok = _full_rank(r, A)
    t = q.T @ y
    beta = solve_triangular(r, t, lower=False)
    e = y - q @ t
    log_z = (c - 0.5 * jnp.sum(e * e) - jnp.sum(jnp.log(jnp.abs(jnp.diagonal(r))))
             + 0.5 * k * _LOG_2PI)
    scale = _lower_scale(r)
    valid = ok & jnp.isfinite(log_z) & jnp.all(jnp.isfinite(beta))
    log_z = jnp.where(ok, log_z, jnp.inf)
    return (log_z, jnp.where(valid, beta, nan_mean), jnp.where(valid, scale, nan_scale), valid)


def _proper_marginal(A, y, c, m, L):
    k = A.shape[1]
    dtype = A.dtype
    if k == 0:
        log_z = c - 0.5 * jnp.sum(y * y)
        return log_z, jnp.zeros((0,), dtype), jnp.zeros((0, 0), dtype), jnp.isfinite(log_z)
    # f(m + Lz) N(z; 0, I): append the identity block once.
    design = jnp.concatenate([A @ L, jnp.eye(k, dtype=dtype)], axis=0)
    target = jnp.concatenate([y - A @ m, jnp.zeros((k,), dtype)])
    q, r = jnp.linalg.qr(design)
    t = q.T @ target
    z = solve_triangular(r, t, lower=False)
    e = target - q @ t
    # The (k/2) log 2π of the integral cancels the identity prior's normalization.
    log_z = c - 0.5 * jnp.sum(e * e) - jnp.sum(jnp.log(jnp.abs(jnp.diagonal(r))))
    mean = m + L @ z
    scale = _lower_scale(r, left=L)
    valid = jnp.isfinite(log_z) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(scale))
    return (log_z, jnp.where(valid, mean, _nan_like(mean)),
            jnp.where(valid, scale, _nan_like(scale)), valid)


# ============================================================
# The analytic quadratic rule
# ============================================================

def _as_gaussian(measure) -> Gaussian:
    """ONE Gaussian law from a core Gaussian, an adapted NumPyro Normal/MVN, or
    a structured law (``Type.distribution(...)``) whose fields are all such
    laws: a Gaussian over the type, with one block of the Cholesky factor per
    field, in the order in which the type's coordinates are packed."""
    if isinstance(measure, Gaussian):
        return measure
    from .adapters.numpyro import _NumPyroDistribution
    from .distributions import _StructuredDistribution

    if isinstance(measure, _StructuredDistribution):
        t = measure.output_type
        if measure.fixed:
            raise TypeError(
                f"GaussianQuadratic integrates against a Gaussian over {t.__name__}, whose "
                f"fields {sorted(measure.fixed)} are fixed; give every field a Gaussian law"
            )
        parts = {}
        for name, law in measure.laws.items():
            try:
                parts[name] = _as_gaussian(law)
            except TypeError as e:
                raise TypeError(
                    f"GaussianQuadratic integrates against a Gaussian over {t.__name__}; the "
                    f"field {name!r} has the law {type(law).__name__}, not a Gaussian"
                ) from e
        order = [f for f in t.field_specs() if f in parts]
        mean = t(**{f: parts[f].mean for f in order})
        L = jax.scipy.linalg.block_diag(*(_raw(parts[f].scale_tril) for f in order))
        return Gaussian(mean, L)

    if isinstance(measure, _NumPyroDistribution):
        import numpyro.distributions as npd

        d = measure.numpyro()
        if isinstance(d, npd.MultivariateNormal):
            k = d.event_shape[0]
            return Gaussian(jnp.broadcast_to(d.loc, (k,)), jnp.broadcast_to(d.scale_tril, (k, k)))
        if isinstance(d, npd.Normal) and d.event_shape == ():
            return Gaussian(jnp.asarray(d.loc), jnp.reshape(d.scale, (1, 1)))
        if (isinstance(d, npd.Independent) and isinstance(d.base_dist, npd.Normal)
                and len(d.event_shape) == 1):
            k = d.event_shape[0]
            base = d.base_dist
            return Gaussian(jnp.broadcast_to(base.loc, (k,)),
                            jnp.diag(jnp.broadcast_to(base.scale, (k,))))
    raise TypeError(
        f"GaussianQuadratic integrates against a Gaussian law, got {type(measure).__name__}"
    )


def _known_factor(log_fn, g: Gaussian):
    """A GaussianFactor equal to ``log_fn`` on ``g``'s coordinate vector, when
    the structure is known (a factor, or the log density of a Gaussian with
    the same coordinates), else None."""
    if isinstance(log_fn, GaussianFactor):
        if g._event_shape == (log_fn.dimension,):
            return log_fn
        return None
    if isinstance(log_fn, LogDensity) and isinstance(log_fn.distribution, Gaussian):
        p = log_fn.distribution
        if p.batch_layout.ndim or p.dimension != g.dimension:
            return None
        if p._event_shape is None and g._event_shape is None:
            if p._layout() != g._layout():
                return None
        elif p._event_shape != g._event_shape:
            return None
        return GaussianFactor.from_prior(p)
    return None


@dataclass(frozen=True)
class GaussianQuadratic(MarginalizationRule):
    """
    Exact integral of ``exp(log_fn)`` against ONE Gaussian law when
    ``log_fn`` is quadratic in the law's real coordinates. In standardized
    coordinates ``x = m + Lz`` with ``log_fn = c + bᵀz + ½zᵀHz`` and
    ``P = I - H`` positive definite,
    ``log Z = c + ½bᵀP⁻¹b - ½ log det P`` and the conditional law of ``z``
    is ``N(P⁻¹b, P⁻¹)``.

    Selecting this rule declares that ``log_fn`` is quadratic. With
    ``check_points > 0`` the quadratic is compared with ``log_fn`` at that many
    fixed standardized points (relative ``tolerance``); a mismatch raises
    eagerly and gives an invalid result under a transformation. A
    ``GaussianFactor`` or the ``LogDensity`` of another Gaussian uses the
    factor algebra directly, without the Hessian.
    """

    check_points: int = 0
    tolerance: float = 1e-6

    @property
    def stochastic(self) -> bool:
        return False

    def _parts(self, log_fn, g: Gaussian):
        """``(log Z, ẑ, Cholesky of P, valid)`` by automatic differentiation."""
        k = g.dimension
        m = g._mean_vector()
        L = _raw(g.scale_tril)
        dtype = L.dtype

        def h(z):
            out = jnp.asarray(log_fn(g._unpack(m + L @ z)))
            if out.shape != ():
                raise ValueError(f"log_fn must return a scalar for ONE value, got shape {out.shape}")
            return out.astype(dtype)

        z0 = jnp.zeros((k,), dtype)
        c = h(z0)
        b = jax.grad(h)(z0)
        H = jax.hessian(h)(z0)
        H = 0.5 * (H + H.T)
        finite = jnp.isfinite(c) & jnp.all(jnp.isfinite(b)) & jnp.all(jnp.isfinite(H))
        quadratic = jnp.asarray(True)
        if self.check_points and k:
            zs = jax.random.normal(jax.random.key(0), (self.check_points, k), dtype)
            exact = jax.vmap(h)(zs)
            model = c + zs @ b + 0.5 * jnp.einsum("pi,ij,pj->p", zs, H, zs)
            quadratic = jnp.all(jnp.abs(exact - model) <= self.tolerance * (1 + jnp.abs(model)))
            if not _traced(quadratic) and not bool(quadratic):
                raise ValueError(
                    "log_fn is not quadratic in the Gaussian's coordinates (debug check); "
                    "use a numerical integration rule"
                )
        lp = jnp.linalg.cholesky(jnp.eye(k, dtype=dtype) - H)
        pd = jnp.all(jnp.isfinite(lp))
        w = solve_triangular(lp, b, lower=True)
        z = solve_triangular(lp.T, w, lower=False)
        log_z = c + 0.5 * jnp.sum(w * w) - jnp.sum(jnp.log(jnp.diagonal(lp)))
        valid = finite & quadratic & pd & jnp.isfinite(log_z)
        # Non-PD P with finite inputs: the integral diverges.
        bad = jnp.where(finite & quadratic & ~pd, jnp.inf, jnp.nan)
        log_z = jnp.where(c == -jnp.inf, -jnp.inf, jnp.where(valid, log_z, bad))
        return log_z, z, lp, valid

    def marginalize_single(self, log_fn, measure, *, key=None) -> Marginal:
        g = _as_gaussian(measure)
        factor = _known_factor(log_fn, g)
        if factor is not None:
            return factor.marginalize(prior=g)
        log_z, z, lp, valid = self._parts(log_fn, g)
        L = _raw(g.scale_tril)
        mean = g._mean_vector() + L @ z
        scale = _lower_scale(lp.T, left=L)
        mean = jnp.where(valid, mean, jnp.nan)
        scale = jnp.where(valid, scale, jnp.nan)
        return Marginal(log_z, Gaussian(g._unpack(mean), scale), valid)

    def log_integral_single(self, log_fn, measure, *, key=None):
        g = _as_gaussian(measure)
        factor = _known_factor(log_fn, g)
        if factor is not None:
            return factor.marginalize(prior=g).log_value
        return self._parts(log_fn, g)[0]


__all__ = [
    "CholeskyCovariance",
    "Covariance",
    "DiagonalCovariance",
    "Gaussian",
    "GaussianFactor",
    "GaussianQuadratic",
    "LowRankCovariance",
]
