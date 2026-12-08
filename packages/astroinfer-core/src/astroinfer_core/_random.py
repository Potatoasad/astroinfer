"""Keys: conversion and deterministic splitting along named axes."""
from __future__ import annotations

from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from .axes import AxisError, AxisLayout, NamedArray, check_axes, display_name


def as_key(key):
    """A typed JAX key from an int seed, a typed key or a legacy uint32 key."""
    if key is None:
        raise TypeError("A key is required: pass key=0 (an int seed) or a jax.random.key")
    if isinstance(key, NamedArray):
        return key
    if isinstance(key, (int, np.integer)):
        return jax.random.key(int(key))
    if isinstance(key, jax.Array) and jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return key
    arr = jnp.asarray(key)
    if arr.dtype == jnp.uint32 and arr.shape[-1:] == (2,):
        return jax.random.wrap_key_data(arr)
    if arr.ndim == 0 and jnp.issubdtype(arr.dtype, jnp.integer):
        return jax.random.key(arr)
    raise TypeError(f"Not a key: {type(key).__name__} {getattr(arr, 'shape', '')}")


def keys_for(key, layout: AxisLayout, share_over=()) -> NamedArray | jax.Array:
    """
    One key per element of ``layout``, except along ``share_over``, whose
    elements share one key. Depends only on the key and the names and sizes
    of the layout.
    """
    key = as_key(key)
    if isinstance(key, NamedArray):
        raise TypeError("keys_for needs one key, not a batch of keys")
    shared = check_axes(share_over)
    for a in shared:
        if a not in layout:
            raise AxisError(
                f"share_over names {display_name(a)!r}, which is not a batch axis {layout}"
            )
    own = layout.drop(*shared) if shared else layout
    if not own.ndim:
        return key
    keys = jax.random.split(key, int(prod(own.shape)))
    return NamedArray(keys.reshape(own.shape), own.names)


def split(key, n: int):
    return jax.random.split(as_key(key), n)
