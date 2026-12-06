"""Differentiable inverse CDFs by bisection.

The forward solve is a fixed number of bisection steps (no gradient flows
through the comparisons); the gradient comes from the implicit-function
theorem: if F(x; θ) = u then dx = (du - ∂F/∂θ dθ) / (∂F/∂x).
"""
from functools import partial

import jax
import jax.numpy as jnp


def _root(cdf, u, a, b, n_iter=60):
    a = jnp.broadcast_to(jnp.asarray(a, u.dtype), u.shape)
    b = jnp.broadcast_to(jnp.asarray(b, u.dtype), u.shape)

    def body(_, carry):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        high = cdf(mid) > u
        return jnp.where(high, lo, mid), jnp.where(high, mid, hi)

    lo, hi = jax.lax.stop_gradient(jax.lax.fori_loop(0, n_iter, body, (a, b)))
    return 0.5 * (lo + hi)


@partial(jax.custom_vjp, nondiff_argnums=(0, 3, 4))
def bisection_ppf(cdf_fn, params, u, a, b):
    """The x in [a, b] with ``cdf_fn(x, params) = u``; differentiable in
    ``params`` and ``u``."""
    return _root(lambda x: cdf_fn(x, params), u, a, b)


def _fwd(cdf_fn, params, u, a, b):
    x = bisection_ppf(cdf_fn, params, u, a, b)
    return x, (params, x)


def _bwd(cdf_fn, a, b, res, g):
    params, x = res
    _, vjp_x = jax.vjp(lambda xx: cdf_fn(xx, params), x)
    (dfdx,) = vjp_x(jnp.ones_like(x))
    c = g / dfdx
    _, vjp_p = jax.vjp(lambda p: cdf_fn(x, p), params)
    (dp,) = vjp_p(c)
    return jax.tree_util.tree_map(lambda t: -t, dp), c


bisection_ppf.defvjp(_fwd, _bwd)
