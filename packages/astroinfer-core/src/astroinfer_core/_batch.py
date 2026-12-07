"""The batching engine shared by every core object.

Structural objects (typed values, distributions, measures) are pytrees whose
batched leaves are ``NamedArray``s. ``map_over`` finds the named batch axes of
its arguments, strips them one at a time with ``jax.vmap`` and calls the
single-object function with plain arrays; numeric outputs get the mapped axes
back in front of their own.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .axes import AxisError, AxisLayout, NamedArray, _aligned, display_name, layout_of


def is_named(x) -> bool:
    return isinstance(x, NamedArray)


def is_struct(x) -> bool:
    return hasattr(type(x), "_ai_batch_layout")


def struct_leaves(tree):
    return [x for x in jax.tree_util.tree_leaves(tree, is_leaf=is_struct) if is_struct(x)]


def discover(tree, what=None) -> AxisLayout:
    """The union of the batch layouts of every structural object in ``tree``."""
    return AxisLayout.union(*(layout_of(x) for x in struct_leaves(tree)), what=what)


def leaf_axes(tree) -> set[str]:
    """Every axis name carried by a NamedArray leaf of ``tree``."""
    out = set()
    for x in jax.tree_util.tree_leaves(tree, is_leaf=is_named):
        if isinstance(x, NamedArray):
            out.update(x.axes)
    return out


def unname(x):
    """A NamedArray without names becomes its plain array."""
    return x.values if isinstance(x, NamedArray) and not x.axes else x


def _check_inner(structs, union):
    names = set(union.names)
    for s in structs:
        if isinstance(s, NamedArray):
            continue
        inner = leaf_axes(s) - set(layout_of(s).names)
        clash = inner & names
        if clash:
            raise AxisError(
                f"{type(s).__name__} owns the inner axes {sorted(map(display_name, clash))}, "
                "which are also batch axes of another argument; rename one of them"
            )


def map_over(fn, args, kwargs):
    tree = (tuple(args), dict(kwargs))
    structs = struct_leaves(tree)
    union = AxisLayout.union(*(layout_of(s) for s in structs), what="map")
    if not union.ndim:
        args2, kwargs2 = jax.tree_util.tree_map(unname, tree, is_leaf=is_named)
        return fn(*args2, **kwargs2)
    _check_inner(structs, union)
    names = union.names
    leaves, treedef = jax.tree_util.tree_flatten(tree, is_leaf=is_named)

    mapped, values, positions, remaining = [], [], [], []
    for i, leaf in enumerate(leaves):
        if not isinstance(leaf, NamedArray) or not set(leaf.axes) & set(names):
            continue
        v, axes = leaf.values, list(leaf.axes)
        # A size-1 axis broadcasts: drop it and share the leaf along it.
        for a in list(axes):
            if a in union and v.shape[axes.index(a)] == 1 and union.size(a) != 1:
                v = jnp.squeeze(v, axes.index(a))
                axes.remove(a)
        cur, pos = list(axes), []
        for a in names:
            if a in cur:
                pos.append(cur.index(a))
                cur.remove(a)
            else:
                pos.append(None)
        mapped.append(i)
        values.append(v)
        positions.append(pos)
        remaining.append(tuple(cur))

    def run(level, vals):
        if level == len(names):
            rebuilt = list(leaves)
            for j, i in enumerate(mapped):
                rebuilt[i] = NamedArray(vals[j], remaining[j]) if remaining[j] else vals[j]
            a2, k2 = jax.tree_util.tree_unflatten(treedef, rebuilt)
            a2, k2 = jax.tree_util.tree_map(unname, (a2, k2), is_leaf=is_named)
            return fn(*a2, **k2)
        in_axes = tuple(p[level] for p in positions)
        return jax.vmap(lambda *vs: run(level + 1, list(vs)), in_axes=in_axes,
                        axis_size=union.shape[level])(*vals)

    out = run(0, values)
    return attach(out, names)


def attach(out, names):
    """Put the mapped axes ``names`` in front of every numeric output leaf."""

    def fix(x):
        if isinstance(x, NamedArray):
            clash = set(x.axes) & set(names)
            if clash:
                raise AxisError(
                    f"The mapped function returned inner axes {sorted(map(display_name, clash))} "
                    "that are also mapped axes; rename them"
                )
            return NamedArray(x.values, tuple(names) + x.axes)
        if isinstance(x, jax.Array):
            return NamedArray(x, tuple(names))
        return x

    return jax.tree_util.tree_map(fix, out, is_leaf=is_named)


def broadcast_named(x: NamedArray, layout: AxisLayout) -> NamedArray:
    """``x`` with every axis of ``layout`` (in that order) followed by any of
    its own axes not in ``layout``, broadcast to full size."""
    extra = tuple(a for a in x.axes if a not in layout)
    full = AxisLayout.union(layout, x.layout.select(extra))
    v = _aligned(x, full, len(x.core_shape))
    return NamedArray(jnp.broadcast_to(v, full.shape + x.core_shape), full.names)


def _same(values) -> bool:
    first = values[0]
    return all(v is first for v in values[1:])


def stack_objects(objects, axis):
    if not objects:
        raise ValueError("stack needs at least one object")
    flat = [jax.tree_util.tree_flatten(o, is_leaf=is_named) for o in objects]
    treedef = flat[0][1]
    for _, td in flat[1:]:
        if td != treedef:
            raise TypeError("stack needs objects with the same structure and static configuration")
    for o in objects:
        lay = layout_of(o)
        if (lay is not None and axis in lay) or axis in leaf_axes(o):
            raise AxisError(f"Axis {axis!r} already exists in {type(o).__name__}")
    out = []
    for parts in zip(*(f[0] for f in flat)):
        if all(isinstance(p, NamedArray) for p in parts) or any(isinstance(p, NamedArray) for p in parts):
            named = [p if isinstance(p, NamedArray) else NamedArray(jnp.asarray(p)) for p in parts]
            lay = AxisLayout.union(*(p.layout for p in named))
            rows = [broadcast_named(p, lay).values for p in named]
            out.append(NamedArray(jnp.stack(rows), (axis,) + lay.names))
        elif hasattr(parts[0], "shape") or isinstance(parts[0], (int, float, complex)):
            # Always stacked, even when every object holds the same array: the
            # new axis must exist in the result.
            out.append(NamedArray(jnp.stack([jnp.asarray(p) for p in parts]), (axis,)))
        else:
            out.append(parts[0])
    return jax.tree_util.tree_unflatten(treedef, out)


def concatenate_objects(objects, axis):
    if not objects:
        raise ValueError("concatenate needs at least one object")
    flat = [jax.tree_util.tree_flatten(o, is_leaf=is_named) for o in objects]
    treedef = flat[0][1]
    for _, td in flat[1:]:
        if td != treedef:
            raise TypeError("concatenate needs objects with the same structure")
    out = []
    for parts in zip(*(f[0] for f in flat)):
        has = [isinstance(p, NamedArray) and axis in p.axes for p in parts]
        if any(has):
            if not all(has):
                raise AxisError(f"Some objects do not depend on axis {axis!r}; broadcast them first")
            order = parts[0].axes
            rows = [p.transpose(*order).values if p.axes != order else p.values for p in parts]
            out.append(NamedArray(jnp.concatenate(rows, axis=order.index(axis)), order))
        else:
            if not _same(parts):
                raise AxisError(
                    f"concatenate along {axis!r} found leaves that differ but do not depend on it"
                )
            out.append(parts[0])
    return jax.tree_util.tree_unflatten(treedef, out)
