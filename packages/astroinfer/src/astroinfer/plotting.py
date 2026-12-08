"""Corner plots of parameter objects and discrete measures.

``corner_plot(theta)`` draws every array field of a parameter object against
every other. An object with batch axes is flattened into points (whatever its
axes, named or automatic); an object with no batch axes is ONE point, drawn as
a marker and, on the diagonal, as a vertical line. A ``DiscreteMeasure`` is
drawn as its weighted points. A list of objects of one type is drawn in
different colours, so draws, posteriors and true values can be compared on
one figure. Needs matplotlib.
"""
import numpy as np

from .axes import AxisLayout, NamedArray
from .numerics import DiscreteMeasure
from .parameters import Parameters


def _expand(x: NamedArray, layout: AxisLayout):
    """``x.values`` broadcast to ``layout`` (in that order) then its core shape."""
    from astroinfer_core._batch import broadcast_named

    full = broadcast_named(x, AxisLayout.union(layout, x.layout))
    return np.asarray(full.transpose(*layout.names).values if layout.ndim else full.values)


def _point_columns(obj, fields, layout):
    """``[(path, label, values of shape (n,))]`` for the fields of ``obj``
    with every batch axis of ``layout`` flattened into ``n`` points."""
    specs = type(obj).flat_field_specs()
    paths = list(specs) if fields is None else list(fields)
    n = int(np.prod(layout.shape)) if layout.ndim else 1
    out = []
    for path in paths:
        if path not in specs:
            raise KeyError(f"{type(obj).__name__} has no field {path!r}; it has {list(specs)}")
        spec = specs[path]
        v = _expand(obj.field(path), layout).astype(float)
        v = v.reshape((n,) + v.shape[layout.ndim:])
        symbol = spec.latex or path
        if v.ndim == 1:
            out.append((path, f"${symbol}$" if spec.latex else path, v))
            continue
        for idx in np.ndindex(*v.shape[1:]):
            sub = ",".join(map(str, idx))
            label = f"${symbol}_{{{sub}}}$" if spec.latex else f"{path}[{sub}]"
            out.append((f"{path}[{sub}]", label, v[(slice(None),) + idx]))
    return out


def _columns(obj, fields):
    """``(columns, weights)`` for one object: its points as columns and a
    weight per point (None for equal weights)."""
    if isinstance(obj, DiscreteMeasure):
        # Each batch element is normalized, then the batch is pooled with
        # equal mass per element.
        layout = AxisLayout.union(obj.batch_layout, obj.integration_layout)
        log_w = obj.log_weights - obj.log_mass
        log_w = _expand(log_w if isinstance(log_w, NamedArray) else NamedArray(log_w), layout)
        w = np.exp(log_w.reshape(-1))
        w = np.where(np.isfinite(w), w, 0.0)
        return _point_columns(obj.points, fields, layout), w / w.sum()
    return _point_columns(obj, fields, obj.batch_layout), None


def _type_of(obj):
    return type(obj.points) if isinstance(obj, DiscreteMeasure) else type(obj)


def corner_plot(objects, labels=None, *, fields=None, colors=None, bins=30,
                max_points=4000, size=1.9, seed=0):
    """
    A corner plot of one or several parameter objects of the same type.

    objects:
        A parameter object or discrete measure, or a list of them (of one
        type, or of types with the plotted fields, with any batch shapes).
        Batch axes, named or automatic, are flattened into points. An object
        with no batch axes is ONE point: a marker off the diagonal and a
        vertical line on it. A ``DiscreteMeasure`` over parameter objects is
        drawn with its weights: each batch element is normalized, the batch
        is pooled with equal mass per element, the histograms are weighted
        and the scatter shows a weighted resample. Zero-weight points (such
        as padding) are not drawn.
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

    single = isinstance(objects, (Parameters, DiscreteMeasure))
    objects = [objects] if single else list(objects)
    if not objects:
        raise ValueError("corner_plot needs at least one parameter object")
    for o in objects:
        if not isinstance(o, (Parameters, DiscreteMeasure)):
            raise TypeError(
                f"corner_plot takes parameter objects and discrete measures, got "
                f"{type(o).__name__}")
        if not issubclass(_type_of(o), Parameters):
            raise TypeError(
                "corner_plot draws discrete measures whose points are parameter objects, "
                f"got points of type {_type_of(o).__name__}")
        first = _type_of(objects[0])
        if _type_of(o) is not first:
            # Types built at run time (posteriors) may differ but share fields.
            have = set(_type_of(o).flat_field_specs())
            need = set(fields) if fields is not None else set(first.flat_field_specs())
            if not need <= have or (fields is None and have != need):
                raise TypeError(
                    f"corner_plot compares objects of one type, got "
                    f"{first.__name__} and {_type_of(o).__name__}; pass fields= to "
                    "compare the fields they share"
                )
    if labels is not None:
        if isinstance(labels, str):
            labels = [labels]
        if len(labels) != len(objects):
            raise ValueError(f"{len(labels)} labels for {len(objects)} objects")
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2"])
    colors = list(colors) if colors is not None else [cycle[i % len(cycle)] for i in range(len(objects))]

    extracted = [_columns(o, fields) for o in objects]
    columns = [c for c, _ in extracted]
    weights = [w for _, w in extracted]
    names = [c[1] for c in columns[0]]
    d = len(names)
    if d == 0:
        raise ValueError("No fields to plot")

    def shown(c, w):
        """Points that are drawn: finite, and with positive weight."""
        ok = np.isfinite(c)
        return ok if w is None else ok & (w > 0)

    lows, highs = [], []
    for j in range(d):
        vals = np.concatenate([c[j][2][shown(c[j][2], w)] for c, w in zip(columns, weights)])
        lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)
        pad = 0.05 * (hi - lo) if hi > lo else (abs(lo) * 0.1 or 1.0)
        lows.append(lo - pad)
        highs.append(hi + pad)

    fig, axes = plt.subplots(d, d, figsize=(size * d + 0.6, size * d + 0.6), squeeze=False)
    rng = np.random.default_rng(seed)
    handles = []
    for k, (cols, w, color) in enumerate(zip(columns, weights, colors)):
        n = cols[0][2].shape[0]
        is_point = n == 1
        if w is not None and not is_point:
            # Weighted points are shown by a weighted resample.
            m = min(max_points, int(np.count_nonzero(w)))
            keep = np.sort(rng.choice(n, m, replace=True, p=w))
        elif n <= max_points:
            keep = np.arange(n)
        else:
            keep = np.sort(rng.choice(n, max_points, replace=False))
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
                        ok = shown(x, w)
                        ax.hist(x[ok], bins=bins, range=(lows[j], highs[j]),
                                weights=None if w is None else w[ok],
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
