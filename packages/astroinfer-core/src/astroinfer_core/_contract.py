"""Named contractions: multiply factors and sum out named axes, in the linear
or the log domain, one axis at a time with a size-based elimination order."""
from __future__ import annotations

from math import prod

import jax
import jax.numpy as jnp

from .axes import AxisError, AxisLayout, NamedArray, _aligned, check_axes, display_name


def _as_factor(x):
    if isinstance(x, NamedArray):
        if x.core_shape:
            raise AxisError(
                f"Contraction factors are one number per named index; this one has core "
                f"shape {x.core_shape}"
            )
        return x
    arr = jnp.asarray(x)
    if arr.ndim:
        raise AxisError(f"A plain array of shape {arr.shape} has no axis names; use with_axes")
    return NamedArray(arr)


def _dense(fs, layout):
    return [jnp.broadcast_to(_aligned(f, layout, 0), layout.shape) for f in fs]


def safe_logsumexp(x, axis):
    """``log Σ exp(x)`` along ``axis``: -inf (with zero gradient) where every
    term is -inf, stable when the terms differ by many orders of magnitude."""
    if x.shape[axis] == 0:
        return jnp.full(x.shape[:axis] + x.shape[axis + 1:], -jnp.inf, x.dtype)
    m = jax.lax.stop_gradient(jnp.max(x, axis=axis, keepdims=True))
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    s = jnp.sum(jnp.exp(x - m), axis=axis)
    m = jnp.squeeze(m, axis)
    ok = s > 0
    return jnp.where(ok, jnp.log(jnp.where(ok, s, 1.0)) + m, -jnp.inf)


def _plan(factors, over):
    """An elimination order: next the axis whose intermediate is smallest."""
    remaining = list(over)
    order = []
    fs = [set(f.axes) for f in factors]
    sizes = {}
    for f in factors:
        sizes.update(f.sizes)
    while remaining:
        def cost(a):
            involved = set().union(*(s for s in fs if a in s))
            return prod(sizes[x] for x in involved)
        best = min(remaining, key=cost)
        order.append(best)
        involved = [s for s in fs if best in s]
        merged = set().union(*involved) - {best}
        fs = [s for s in fs if best not in s] + [merged]
        remaining.remove(best)
    return order


def _run(factors, over, log):
    over = check_axes(over)
    if not factors:
        raise ValueError("contract needs at least one factor")
    fs = [_as_factor(f) for f in factors]
    total = AxisLayout.union(*(f.layout for f in fs), what="contract")
    for a in over:
        if a not in total:
            raise AxisError(f"Cannot contract {display_name(a)!r}: no factor has it ({total})")
    combine = jnp.add if log else jnp.multiply
    for a in _plan(fs, over):
        involved = [f for f in fs if a in f.axes]
        rest = [f for f in fs if a not in f.axes]
        lay = AxisLayout.union(*(f.layout for f in involved))
        arrays = _dense(involved, lay)
        acc = arrays[0]
        for x in arrays[1:]:
            acc = combine(acc, x)
        pos = lay.names.index(a)
        red = safe_logsumexp(acc, pos) if log else jnp.sum(acc, axis=pos)
        fs = rest + [NamedArray(red, lay.drop(a).names) if lay.ndim > 1 else NamedArray(red)]
    keep = tuple(n for n in total.names if n not in over)
    lay = total.select(keep)
    arrays = _dense(fs, lay)
    acc = arrays[0]
    for x in arrays[1:]:
        acc = combine(acc, x)
    return NamedArray(acc, keep) if keep else acc


def contract(*factors, over):
    """``Σ_{over} Π factors`` with factors aligned by axis name."""
    return _run(factors, over, log=False)


def log_contract(*log_factors, over):
    """``log Σ_{over} exp(Σ log_factors)``, computed stably."""
    return _run(log_factors, over, log=True)
