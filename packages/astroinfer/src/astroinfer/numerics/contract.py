"""Named tensor contractions.

    contract(A, B, over="component")       sum_k A[..k..] B[..k..]
    log_contract(lA, lB, over="component") log sum_k exp(lA[..k..] + lB[..k..])

Axes align by name; every axis other than ``over`` is kept. Both use einsum,
so the aligned product of the two arrays is never formed in full.
"""
import string

import jax.numpy as jnp

from .. import axes as _axes


def _check(*arrays):
    for a in arrays:
        if not isinstance(a, _axes.NamedArray):
            raise TypeError("contract takes NamedArrays")
        if a.core_shape:
            raise _axes.AxisError(
                "contract needs arrays with only named axes; got trailing shape "
                f"{a.core_shape}"
            )


def _subscripts(A, B, over):
    over = _axes.check_names(over)
    union = _axes.AxisLayout.union(A.layout, B.layout, what="contract")
    for n in over:
        if n not in union:
            raise _axes.AxisError(f"Neither array has the axis {n!r}")
    letters = dict(zip(union.names, string.ascii_letters))
    keep = tuple(n for n in union.names if n not in over)
    spec = (
        "".join(letters[n] for n in A.axes) + ","
        + "".join(letters[n] for n in B.axes) + "->"
        + "".join(letters[n] for n in keep)
    )
    return spec, keep, over


def contract(A, B, over):
    """
    sum over the named axes ``over`` of A * B, aligned by name.

    Axes with the same name pair, other axes are kept; an axis in ``over``
    that only one array has is summed in that array.
    """
    _check(A, B)
    spec, keep, _ = _subscripts(A, B, over)
    return _axes.NamedArray(jnp.einsum(spec, A.values, B.values), keep)


def log_contract(log_A, log_B, over):
    """
    log sum over ``over`` of exp(log_A + log_B), aligned by name and stable.

    Each array is shifted by its maximum along ``over`` before
    exponentiating, so large and very negative log values are safe. An
    all ``-inf`` slice gives ``-inf``.
    """
    _check(log_A, log_B)
    spec, keep, over = _subscripts(log_A, log_B, over)

    def shift(x):
        axes = tuple(i for i, n in enumerate(x.axes) if n in over)
        if not axes:
            return x.values, jnp.zeros(())
        m = jnp.max(x.values, axis=axes, keepdims=True)
        m = jnp.where(jnp.isfinite(m), m, 0.0)
        return x.values - m, m

    a, ma = shift(log_A)
    b, mb = shift(log_B)
    total = jnp.einsum(spec, jnp.exp(a), jnp.exp(b))
    # The shifts, as arrays over the kept axes.
    def squeeze(m, x):
        if m.ndim == 0:
            return _axes.NamedArray(m, ())
        names = tuple(n for n in x.axes if n not in over)
        axes = tuple(i for i, n in enumerate(x.axes) if n in over)
        return _axes.NamedArray(jnp.squeeze(m, axis=axes), names)

    offset = squeeze(ma, log_A) + squeeze(mb, log_B)
    out = _axes.NamedArray(jnp.log(total), keep) + offset
    return out.transpose(*keep) if keep else out
