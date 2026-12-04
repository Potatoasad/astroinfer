"""Corner plots of parameter objects.

``corner_plot(theta)`` draws every array field of a parameter object against
every other. An object with batch axes is flattened into points (whatever its
axes, named or not); an object with no batch axes is ONE point, drawn as a
marker and, on the diagonal, as a vertical line. A list of objects of one
type is drawn in different colours, so draws, posteriors and true values can
be compared on one figure. Needs matplotlib.
"""
from collections.abc import Sequence

import numpy as np

from .parameters import Parameters


def _columns(obj, fields):
    """``[(label, values of shape (n,))]`` for one parameter object."""
    from .axes import with_axes

    lay = obj._ai_layout()
    if lay is not None and lay.ndim:
        obj = with_axes(obj, None)
    flat = obj.broadcast().to_flat_dict()
    specs = type(obj).flat_field_specs()
    nb = len(obj.batch_shape)
    paths = list(specs) if fields is None else list(fields)
    out = []
    for path in paths:
        if path not in specs:
            raise KeyError(f"{type(obj).__name__} has no field {path!r}; it has {list(specs)}")
        spec = specs[path]
        v = np.asarray(flat[path], dtype=float)
        n = int(np.prod(v.shape[:nb])) if nb else 1
        v = v.reshape((n,) + v.shape[nb:])
        symbol = spec.latex or path
        if v.ndim == 1:
            out.append((path, f"${symbol}$" if spec.latex else path, v))
            continue
        core = v.shape[1:]
        for idx in np.ndindex(*core):
            sub = ",".join(map(str, idx))
            label = f"${symbol}_{{{sub}}}$" if spec.latex else f"{path}[{sub}]"
            out.append((f"{path}[{sub}]", label, v[(slice(None),) + idx]))
    return out


def corner_plot(objects, labels=None, *, fields=None, colors=None, bins=30,
                max_points=4000, size=1.9, seed=0):
    """
    A corner plot of one or several parameter objects of the same type.

    objects:
        A parameter object, or a list of them (of one type, or of types with
        the plotted fields, with any batch shapes). Batch axes are flattened into points. An object with
        no batch axes is ONE point: a marker off the diagonal and a vertical
        line on it.
    labels:
        One legend label per object.
    fields:
        Dotted paths of the fields to plot; by default every array field. A
        field with core axes gives one column per element.
    colors:
        One matplotlib colour per object; by default the colour cycle.
    bins:
        Histogram bins on the diagonal.
    max_points:
        At most this many points per object are drawn in each scatter panel
        (chosen at random with ``seed``); the histograms use every point.
    size:
        Width of one panel, in inches.

    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    single = isinstance(objects, Parameters)
    objects = [objects] if single else list(objects)
    if not objects:
        raise ValueError("corner_plot needs at least one parameter object")
    for o in objects:
        if not isinstance(o, Parameters):
            raise TypeError(f"corner_plot takes parameter objects, got {type(o).__name__}")
        if type(o) is not type(objects[0]):
            # Types built at run time (posteriors) may differ but share fields.
            have = set(type(o).flat_field_specs())
            need = set(fields) if fields is not None else set(type(objects[0]).flat_field_specs())
            if not need <= have or (fields is None and have != need):
                raise TypeError(
                    f"corner_plot compares objects of one type, got "
                    f"{type(objects[0]).__name__} and {type(o).__name__}; pass fields= to "
                    "compare the fields they share"
                )
    if labels is not None:
        if isinstance(labels, str):
            labels = [labels]
        if len(labels) != len(objects):
            raise ValueError(f"{len(labels)} labels for {len(objects)} objects")
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2"])
    colors = list(colors) if colors is not None else [cycle[i % len(cycle)] for i in range(len(objects))]

    columns = [_columns(o, fields) for o in objects]
    names = [c[1] for c in columns[0]]
    d = len(names)
    if d == 0:
        raise ValueError("No fields to plot")

    lows, highs = [], []
    for j in range(d):
        vals = np.concatenate([c[j][2][np.isfinite(c[j][2])] for c in columns])
        lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)
        pad = 0.05 * (hi - lo) if hi > lo else (abs(lo) * 0.1 or 1.0)
        lows.append(lo - pad)
        highs.append(hi + pad)

    fig, axes = plt.subplots(d, d, figsize=(size * d + 0.6, size * d + 0.6), squeeze=False)
    rng = np.random.default_rng(seed)
    handles = []
    for k, (cols, color) in enumerate(zip(columns, colors)):
        n = cols[0][2].shape[0]
        is_point = n == 1
        keep = np.arange(n) if n <= max_points else np.sort(rng.choice(n, max_points, replace=False))
        alpha = float(np.clip(300.0 / max(len(keep), 1), 0.08, 0.8))
        for i in range(d):
            for j in range(d):
                ax = axes[i, j]
                if j > i:
                    ax.set_visible(False)
                    continue
                x = cols[j][2]
                if i == j:
                    if is_point:
                        ax.axvline(x[0], color=color, lw=1.5)
                    else:
                        ax.hist(x[np.isfinite(x)], bins=bins, range=(lows[j], highs[j]),
                                density=True, histtype="step", color=color, lw=1.3)
                    continue
                y = cols[i][2]
                if is_point:
                    ax.plot(x[0], y[0], marker="*", ms=11, color=color, mec="k", mew=0.5,
                            ls="none", zorder=5)
                else:
                    ax.scatter(x[keep], y[keep], s=3, color=color, alpha=alpha,
                               linewidths=0, rasterized=True)
        label = labels[k] if labels is not None else None
        if label is not None:
            handles.append(plt.Line2D([], [], color=color, marker="*" if is_point else "o",
                                      ls="none" if is_point else "-", ms=8 if is_point else 5,
                                      label=label))

    for i in range(d):
        for j in range(i + 1):
            ax = axes[i, j]
            ax.set_xlim(lows[j], highs[j])
            if i != j:
                ax.set_ylim(lows[i], highs[i])
            else:
                ax.set_yticks([])
            if i == d - 1:
                ax.set_xlabel(names[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i != 0:
                ax.set_ylabel(names[i])
            elif j != 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=8)
    if handles:
        if d == 1:
            # One panel: keep the legend beside it, not on top of it.
            fig.legend(handles=handles, loc="upper left", frameon=False,
                       bbox_to_anchor=(0.92, 0.9))
        else:
            fig.legend(handles=handles, loc="upper right", frameon=False,
                       bbox_to_anchor=(0.98, 0.98))
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    plt.close(fig)
    return fig


def _is_sequence(x):
    return isinstance(x, Sequence) and not isinstance(x, str)
