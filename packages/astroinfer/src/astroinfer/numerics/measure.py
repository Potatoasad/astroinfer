"""Finite weighted measures: mu(dx) = sum_i w_i delta_{x_i}(dx).

A ``DiscreteMeasure`` holds weighted physical points. Its points carry two
kinds of named axes: external batch axes (one measure per event, say) and
integration axes, which the measure owns and which integration reduces.
Weights are stored as log weights; a zero weight is ``-inf``. Nothing here
normalizes, resamples or changes points unless asked to.
"""
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from .. import axes as _axes
from ..display import (
    ObjectDescription, array_node, describe_value, format_layout, html_value, section,
)
from ..distributions.base import Measure, _named_keys


def _layout(x, what):
    lay = _axes.layout_of(x)
    if lay is None:
        raise _axes.AxisError(
            f"The {what} of a DiscreteMeasure need named axes; name them with "
            "ai.with_axes or batch_axes=..."
        )
    return lay


def _transpose(x, order):
    """``x`` with its named axes in ``order`` (names it lacks are skipped)."""
    lay = _axes.layout_of(x)
    names = tuple(n for n in order if n in lay)
    if names == lay.names:
        return x
    if isinstance(x, _axes.NamedArray):
        return x.transpose(*names)
    return x.transpose_axes(*names)


def _safe_add(log_w, g):
    """log_w + g, exactly -inf where log_w is -inf (whatever g is there)."""
    return _axes.map(lambda a, b: jnp.where(a == -jnp.inf, -jnp.inf, a + b), log_w, g)


def unify_integration_axes(measures):
    """
    The measures with the integration axes of the first one.

    Measures made independently (one per event, say) have their own
    automatic integration axes; stacking them along a new axis pairs those
    axes by position. Their display names must agree.
    """
    measures = list(measures)
    first = measures[0].integration_axes
    labels = [_axes.axis_name(a) for a in first]
    out = [measures[0]]
    for m in measures[1:]:
        own = m.integration_axes
        if [_axes.axis_name(a) for a in own] != labels:
            raise ValueError(
                "Cannot stack measures with integration axes "
                f"{labels} and {[_axes.axis_name(a) for a in own]}"
            )
        if all(_axes.same_axis(a, b) for a, b in zip(own, first)):
            out.append(m)
            continue
        mapping = {a: b for a, b in zip(own, first) if not _axes.same_axis(a, b)}
        pts, lw = m._named()
        out.append(type(m)(pts.rename_axes(mapping), lw.rename_axes(mapping), first,
                           normalized=m.normalized, history=m.history, info=m.info))
    return out


class DiscreteMeasure(Measure):
    """
    A finite weighted measure mu(dx) = sum_i w_i delta_{x_i}(dx).

    Given ONE collection of physical points and ONE corresponding collection
    of log integration weights, construct ONE finite weighted measure over
    that physical space.

    points:
        A parameter object or NamedArray whose named batch axes include the
        integration axes; its other axes are external batch axes.
    log_weights:
        A NamedArray of log weights (``-inf`` for a zero weight) aligned with
        the points by name, or a raw array whose axes are the integration
        axes in order. Its axes may include further external axes, such as
        hyperparameter configurations after a reweighting.
    integration_axes:
        The axes this measure integrates over.
    normalized:
        Whether the total mass is known to be one. It is not checked.

    Weights are never normalized automatically. ``history`` lists the
    construction steps, for display only.
    """

    _describe_display = True

    _category = "Discrete measure"

    def __init__(self, points, log_weights, integration_axes, *, normalized=False,
                 history=(), info=None):
        integration_axes = _axes.check_names(integration_axes, "integration axes")
        if not integration_axes:
            raise ValueError("A DiscreteMeasure needs at least one integration axis")
        lay = _layout(points, "points")
        missing = [a for a in integration_axes if a not in lay]
        if missing:
            raise _axes.AxisError(
                f"The points have axes {lay.names}, which lack the integration "
                f"axes {missing}"
            )
        if not isinstance(log_weights, _axes.NamedArray):
            lw = jnp.asarray(log_weights)
            sizes = tuple(lay.size(a) for a in integration_axes)
            if lw.ndim == 0:
                lw = jnp.broadcast_to(lw, sizes)
            if lw.shape != sizes:
                raise _axes.AxisError(
                    f"Raw log weights must have the shape {sizes} of the integration "
                    f"axes {integration_axes}, got {lw.shape}; pass a NamedArray "
                    "for weights with other axes"
                )
            log_weights = _axes.NamedArray(lw, integration_axes)
        if log_weights.core_shape:
            raise _axes.AxisError(
                f"Log weights must have only named axes, got trailing shape "
                f"{log_weights.core_shape}"
            )
        full = _axes.AxisLayout.union(lay, log_weights.layout, what="DiscreteMeasure")
        # Every integration axis appears in the weights.
        absent = [a for a in integration_axes if a not in log_weights.layout]
        if absent:
            zeros = _axes.NamedArray(
                jnp.zeros(tuple(full.size(a) for a in absent)), tuple(absent)
            )
            log_weights = log_weights + zeros
        batch = tuple(n for n in full.names if n not in integration_axes)
        order = batch + integration_axes
        self._points = _transpose(points, order)
        self._log_weights = _transpose(log_weights, order)
        self.integration_axes = integration_axes
        self._normalized = bool(normalized)
        self.history = tuple(history)
        self._info = tuple(sorted((info or {}).items()))
        self._pending = None

    @property
    def info(self):
        """Export metadata (target, normalization, representation, events), if any."""
        return dict(self._info)

    # --------------------------------------------------------
    # Pytree and alignment
    # --------------------------------------------------------

    def tree_flatten(self):
        aux = (self.integration_axes, self._normalized, self.history, self._pending, self._info)
        return (self._points, self._log_weights), aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._points, obj._log_weights = children
        obj.integration_axes, obj._normalized, obj.history, obj._pending, obj._info = aux
        return obj

    def _named(self, extra=()):
        """``(points, log_weights)`` with names, re-attaching stripped ones."""
        if self._pending is None:
            return self._points, self._log_weights
        pts_batch, lw_batch = self._pending
        pts = _axes.with_axes(
            self._points, tuple(n for n in extra if n in pts_batch) + self.integration_axes
        )
        raw = self._log_weights
        raw = raw.values if isinstance(raw, _axes.NamedArray) else raw
        lw = _axes.NamedArray(
            raw, tuple(n for n in extra if n in lw_batch) + self.integration_axes
        )
        return pts, lw

    @property
    def points(self):
        """The weighted points, with external and integration axes."""
        return self._named()[0]

    @property
    def log_weights(self):
        """The log weights as a NamedArray (``-inf`` for zero weights)."""
        return self._named()[1]

    def _ai_layout(self):
        pts, lw = self._named()
        full = _axes.AxisLayout.union(_layout(pts, "points"), lw.layout)
        return full.drop(*self.integration_axes)

    def _ai_batch_shape(self):
        return self._ai_layout().shape

    def _ai_strip(self, names):
        pts, lw = self._named()
        pl, wl = _layout(pts, "points"), lw.layout
        ps, pln = pts._ai_strip(pl.names)
        ws, wln = lw._ai_strip(wl.names)
        out = object.__new__(type(self))
        out._points, out._log_weights = ps, ws
        out.integration_axes, out._normalized, out.history, out._info = (
            self.integration_axes, self._normalized, self.history, self._info,
        )
        out._pending = (
            tuple(n for n in pl.names if n not in self.integration_axes),
            tuple(n for n in wl.names if n not in self.integration_axes),
        )
        return out, list(pln) + list(wln)

    def _ai_with_axes(self, axes):
        if self._pending is None:
            raise _axes.AxisError(
                "Rename the axes of a DiscreteMeasure's points instead"
            )
        pts, lw = self._named(tuple(axes or ()))
        return self._replace(pts, lw)

    def _ai_restore(self, outer):
        if self._pending is not None:
            pts_batch, lw_batch = self._pending
            pts = _axes.with_axes(self._points, outer.names + self.integration_axes)
            raw = self._log_weights
            raw = raw.values if isinstance(raw, _axes.NamedArray) else raw
            lw = _axes.NamedArray(raw, outer.names + self.integration_axes)
            del pts_batch, lw_batch
        else:
            pts = self._points._ai_restore(outer)
            lw = self._log_weights._ai_restore(outer)
        return self._replace(pts, lw)

    @classmethod
    def _ai_stack(cls, objects, axis):
        objects = unify_integration_axes(objects)
        first = objects[0]
        pts = _axes.stack([o.points for o in objects], axis)
        lw = _axes.stack([o.log_weights for o in objects], axis)
        return cls(pts, lw, first.integration_axes,
                   normalized=all(o._normalized for o in objects),
                   history=first.history + (f"Stacked along {axis!r}",), info=first.info)

    @classmethod
    def _ai_concatenate(cls, objects, axis):
        objects = unify_integration_axes(objects)
        first = objects[0]
        pts = _axes.concatenate([o.points for o in objects], axis)
        lw = _axes.concatenate([o.log_weights for o in objects], axis)
        joined = axis in first.integration_axes
        return cls(pts, lw, first.integration_axes,
                   normalized=False if joined else all(o._normalized for o in objects),
                   history=first.history + (f"Concatenated along {axis!r}",))

    def _replace(self, points=None, log_weights=None, *, normalized=None, step=None):
        out = object.__new__(type(self))
        out._points = self.points if points is None else points
        out._log_weights = self.log_weights if log_weights is None else log_weights
        out.integration_axes = self.integration_axes
        out._normalized = self._normalized if normalized is None else normalized
        out.history = self.history + ((step,) if step else ())
        out._info = self._info
        out._pending = None
        return out

    # --------------------------------------------------------
    # Layouts
    # --------------------------------------------------------

    @property
    def batch_layout(self):
        """The external batch axes (the integration axes left out)."""
        return self._ai_layout()

    @property
    def batch_axes(self):
        return self._ai_layout().names

    @property
    def batch_sizes(self):
        return self._ai_layout().sizes

    @property
    def integration_layout(self):
        pts, lw = self._named()
        full = _axes.AxisLayout.union(_layout(pts, "points"), lw.layout)
        return full.select(self.integration_axes)

    @property
    def n_points(self):
        """The number of points per measure: the product of the integration sizes."""
        return prod(self.integration_layout.shape)

    @property
    def normalized(self):
        return self._normalized

    def _own_capabilities(self):
        return {"sample"}

    # --------------------------------------------------------
    # Constructors
    # --------------------------------------------------------

    @classmethod
    def from_samples(cls, points, integration_axes, *, history=()):
        """
        Equal weights 1/N for N points, where N is the product of the sizes
        of the integration axes. Use only for unweighted draws (or draws
        that were resampled).
        """
        integration_axes = _axes.check_names(integration_axes, "integration axes")
        lay = _layout(points, "points")
        sizes = tuple(lay.size(a) for a in integration_axes)
        lw = jnp.full(sizes, -np.log(prod(sizes)))
        return cls(points, lw, integration_axes, normalized=True,
                   history=tuple(history) or (f"Equal weights over {prod(sizes)} points",))

    # --------------------------------------------------------
    # Weights
    # --------------------------------------------------------

    def _full_log_weights(self):
        """The log weights with every axis of the points and weights."""
        pts, lw = self._named()
        full = _axes.AxisLayout.union(_layout(pts, "points"), lw.layout)
        missing = [n for n in full.names if n not in lw.layout]
        if missing:
            lw = lw + _axes.NamedArray(jnp.zeros(tuple(full.size(n) for n in missing)),
                                       tuple(missing))
        return lw

    @property
    def log_mass(self):
        """log of the total weight, reducing the integration axes only."""
        return self._full_log_weights().logsumexp(self.integration_axes)

    def reweight(self, log_factor=None, *, log_values=None):
        """
        Multiply the weights by exp(g): log w_i' = log w_i + g(x_i).

        Give exactly one of ``log_factor``, a function of ONE point returning
        ONE scalar, and ``log_values``, already evaluated values aligned with
        the points by name. Named values may add external axes (one weighting
        per hyperparameter configuration, say). Points do not change, nothing
        is normalized, and a zero weight stays exactly zero.
        """
        if (log_factor is None) == (log_values is None):
            raise TypeError("Give exactly one of log_factor and log_values")
        pts, lw = self._named()
        if log_factor is not None:
            values = _axes.map(lambda fn, x: fn(x), log_factor, pts)
            what = getattr(log_factor, "__name__", "a function")
        else:
            values = self._positional(log_values)
            what = "supplied log values"
        if not isinstance(values, _axes.NamedArray):
            values = _axes.NamedArray(jnp.asarray(values), ())
        if values.core_shape:
            raise ValueError(
                f"The log factor must be a scalar per point, got trailing shape "
                f"{values.core_shape}"
            )
        new = _safe_add(lw, values)
        return self._rebuilt(pts, new, f"Reweighted by {what}")

    def _rebuilt(self, pts, lw, step, normalized=False):
        return type(self)(pts, lw, self.integration_axes, normalized=normalized,
                          history=self.history + (step,), info=self.info)

    def normalize(self, *, on_invalid="raise"):
        """
        The measure divided by its total mass.

        A measure with zero, infinite or NaN total mass has no normalized
        form. ``on_invalid="raise"`` raises for such a measure when the
        values are known (outside ``jit``); under ``jit``, and with
        ``on_invalid="nan"``, the weights of an invalid measure become NaN.
        """
        if on_invalid not in ("raise", "nan"):
            raise ValueError("on_invalid must be 'raise' or 'nan'")
        log_mass = self.log_mass
        ok = jnp.isfinite(jnp.asarray(log_mass))
        if on_invalid == "raise" and not isinstance(ok, jax.core.Tracer):
            if not bool(np.all(np.asarray(ok))):
                raise ValueError(
                    "Cannot normalize a measure whose total mass is zero, infinite "
                    "or NaN"
                )
        pts, lw = self._named()
        new = _axes.map(
            lambda a, m: jnp.where(
                jnp.isfinite(m), jnp.where(a == -jnp.inf, -jnp.inf, a - m), jnp.nan
            ),
            lw, log_mass,
        )
        return self._rebuilt(pts, new, "Normalized", normalized=True)

    # --------------------------------------------------------
    # Integration
    # --------------------------------------------------------

    def _values(self, f, values, what):
        if (f is None) == (values is None):
            raise TypeError(f"Give exactly one of the function and {what}")
        if f is not None:
            return _axes.map(lambda fn, x: fn(x), f, self.points)
        return jax.tree_util.tree_map(
            self._positional, values, is_leaf=lambda x: isinstance(x, _axes.NamedArray)
        )

    def _positional(self, x):
        """A plain array lined up by position with the measure's axes (batch axes,
        then integration axes), right-aligned as in NumPy; NamedArrays pass."""
        if isinstance(x, _axes.NamedArray) or jnp.ndim(x) == 0:
            return x
        full = _axes.AxisLayout.union(_layout(self._named()[0], "points"),
                                      self._named()[1].layout)
        names = tuple(n for n in full.names if n not in self.integration_axes) + tuple(
            self.integration_layout.names)
        n = jnp.ndim(x)
        if n > len(names):
            raise _axes.AxisError(
                f"An array of shape {jnp.shape(x)} has more axes than the measure ({full})"
            )
        return _axes.NamedArray(x, names[len(names) - n:])

    def integrate(self, f=None, *, values=None):
        """sum_i w_i f(x_i), reducing the integration axes.

        ``f`` maps ONE point to ONE value (a scalar, an array or a pytree of
        them); ``values`` gives them already evaluated, aligned by name. A
        zero weight contributes exactly zero, whatever the value there.
        """
        vals = self._values(f, values, "values")
        lw = self._full_log_weights()

        def one(v):
            if not isinstance(v, _axes.NamedArray):
                v = _axes.NamedArray(jnp.asarray(v), ())
            core = v.core_shape
            w = lw

            def term(a, b):
                a = a.reshape(a.shape + (1,) * len(core))
                return jnp.where(a == -jnp.inf, 0.0, jnp.exp(a) * jnp.where(a == -jnp.inf, 0.0, b))

            prod_ = _axes.map(term, w, v)
            return prod_.sum(self.integration_axes)

        return jax.tree_util.tree_map(
            one, vals, is_leaf=lambda x: isinstance(x, _axes.NamedArray)
        )

    def log_integrate(self, log_f=None, *, log_values=None):
        """log sum_i w_i exp(g(x_i)), computed stably; not the integral of a log.

        A zero weight contributes nothing even where g is NaN or infinite. With
        every weight zero, the result is ``-inf``.
        """
        g = self._values(log_f, log_values, "log_values")
        g = self._positional(g)
        if not isinstance(g, _axes.NamedArray):
            g = _axes.NamedArray(jnp.asarray(g), ())
        if g.core_shape:
            raise ValueError("The log integrand must be a scalar per point")
        return _safe_add(self._full_log_weights(), g).logsumexp(self.integration_axes)

    # --------------------------------------------------------
    # Resampling and diagnostics
    # --------------------------------------------------------

    def sample(self, key, N, axis=None):
        """
        Resample the points with probabilities proportional to their weights:
        ``N`` draws per measure along the new axis ``axis`` (an automatic
        ``draw`` axis by default). This draws from the weighted points
        themselves; it is not a continuous density.
        """
        from ..distributions.base import ConditionalDistribution, _key_seed
        rng = ConditionalDistribution._resolve_key(key)
        if axis is None:
            axis = _axes.Axis.auto(_axes.free_name("draw", self.batch_layout.names),
                                   seed=_key_seed(rng, ("resample", int(N))))
        pts, _ = self._named()
        lw = self._full_log_weights()
        batch = self.batch_layout
        keys = _named_keys(rng, batch)
        integ = self.integration_axes
        flat = "__flat_points"

        def one(k, p, w):
            p = p.stack_axes(integ, flat) if len(integ) > 1 else p.rename_axes({integ[0]: flat})
            w = w.transpose(*integ).values.reshape(-1)
            idx = jax.random.categorical(k, w, shape=(int(N),))
            return p.isel(**{flat: idx}).rename_axes({flat: axis})

        return _axes._map(one, (keys, pts, lw), {}, only=batch.names)

    def diagnostics(self):
        """
        ``{name: NamedArray}`` over the external batch axes:

            log_mass       log of the total weight
            n_points       number of points
            n_nonzero      number of points with nonzero weight
            ess            (sum w)^2 / sum w^2, the effective sample size of the weights
            max_weight     the largest normalized weight
            n_invalid      log weights that are NaN or +inf

        The effective sample size describes the weights only; it is not an
        error estimate of an integral.
        """
        lw = self._full_log_weights()
        ax = self.integration_axes
        log_mass = lw.logsumexp(ax)
        norm = _safe_add(lw, -log_mass)
        w = norm.exp()
        return {
            "log_mass": log_mass,
            "n_points": self.n_points,
            "n_nonzero": _axes.map(lambda a: (a > -jnp.inf).astype(jnp.int32), lw).sum(ax),
            "ess": 1.0 / (w * w).sum(ax),
            "max_weight": w.max(ax),
            "n_invalid": _axes.map(
                lambda a: (jnp.isnan(a) | (a == jnp.inf)).astype(jnp.int32), lw
            ).sum(ax),
        }

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    def _sector_kind(self):
        try:
            return f"discrete: {self.n_points} points along {', '.join(self.integration_axes)}"
        except Exception:  # noqa: BLE001
            return "discrete"

    def _display_title(self):
        pts = self._points
        name = type(pts).__name__ if not isinstance(pts, _axes.NamedArray) else "NamedArray"
        return f"DiscreteMeasure[{name}]"

    def _display_math(self):
        return r"\mu(dx) = \sum_i w_i\, \delta_{x_i}(dx)"

    def _equation(self, batch, integ):
        """The governing equation, with conventional index symbols."""
        symbols = _axes.index_symbols(tuple(batch.names) + tuple(integ.names))
        b, i = symbols[:batch.ndim], symbols[batch.ndim:]
        theta = getattr(type(self._points), "_latex", None) or r"x"
        sub = "".join(symbols)
        mu = r"\mu" + (f"_{{{''.join(b)}}}" if b else "")
        return (rf"\int (\cdot)\,d{mu} = \sum_{{{','.join(i)}}} w_{{{sub}}}\,"
                rf"(\cdot)\left({theta}_{{{sub}}}\right)"), symbols

    def describe(self):
        from ..display import html_table, math_block

        model, extra, equation = "", {}, self._display_math()
        try:
            batch, integ = self.batch_layout, self.integration_layout
            equation, symbols = self._equation(batch, integ)
            rows = []
            for k, (name, size) in enumerate(zip(tuple(batch.names) + tuple(integ.names),
                                                 batch.shape + integ.shape)):
                kept = "retained" if k < batch.ndim else "reduced"
                rows.append([_axes.axis_name(name), f"\\({symbols[k]}\\)", str(size), kept])
            table = html_table(["axis", "index", "size", "integration"], rows)
            model = math_block([equation]) + table
        except _axes.AxisError:
            pass
        if self._pending is None:
            pts, lw = self._named()
            try:
                model += (section("Points", pts._repr_html_())
                          + section("Log weights", array_node(lw)))
                extra["log mass"] = html_value(array_node(self.log_mass))
            except Exception:  # noqa: BLE001 - traced values inside a transformation
                pass
        return ObjectDescription(
            title=self._display_title(),
            category=self._display_category(),
            math=equation,
            model_html=model,
            configuration={
                **extra,
                "point type": describe_value(type(self._points)),
                "normalized": "yes" if self._normalized else "not known",
                "diagnostics": "diagnostics(): log_mass, n_nonzero, ess, max_weight, n_invalid",
                **{k: describe_value(v) for k, v in self._info},
            },
            capabilities=("sample",),
            missing=("logpdf", "transport"),
            construction=self.history,
        )

    def __repr__(self):
        try:
            return (f"DiscreteMeasure(batch_axes={self.batch_sizes}, "
                    f"integration_axes={self.integration_layout.sizes})")
        except Exception:  # noqa: BLE001 - inside a transformation
            return "DiscreteMeasure(...)"


jax.tree_util.register_pytree_node_class(DiscreteMeasure)
