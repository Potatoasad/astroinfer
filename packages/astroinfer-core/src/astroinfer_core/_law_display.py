"""LaTeX for laws in notebook displays."""
from html import escape

import numpy as np


def fmt(v) -> str:
    """A short LaTeX rendering of a number or a small array."""
    from .axes import NamedArray

    if isinstance(v, NamedArray):
        v = v.values
    try:
        a = np.asarray(v)
    except Exception:  # noqa: BLE001 - traced values
        return r"\cdot"
    if a.dtype == object:
        return r"\cdot"
    if a.size == 1:
        a = a.reshape(())
    if a.ndim == 0:
        if a.dtype.kind in "biu":
            return str(int(a))
        x = float(a)
        if np.isinf(x):
            return r"\infty" if x > 0 else r"-\infty"
        s = f"{x:.4g}"
        if "e" in s:
            m, e = s.split("e")
            s = rf"{m} \times 10^{{{int(e)}}}"
        return s
    if a.size <= 4:
        return "[" + ", ".join(fmt(e) for e in a.reshape(-1)) + "]"
    return r"\mathrm{array}" + escape(str(a.shape))


_ARGS = {
    "Uniform": ("low", "high"), "Normal": ("loc", "scale"), "LogNormal": ("loc", "scale"),
    "Beta": ("concentration1", "concentration0"), "Exponential": ("rate",),
    "Gamma": ("concentration", "rate"), "HalfNormal": ("scale",), "Poisson": ("rate",),
    "Cauchy": ("loc", "scale"), "Laplace": ("loc", "scale"), "StudentT": ("df", "loc", "scale"),
    "MultivariateNormal": ("loc",), "Bernoulli": ("probs",), "Binomial": ("total_count", "probs"),
}


def numpyro_tex(d) -> str:
    r"""LaTeX for a NumPyro distribution, e.g. ``\mathrm{Uniform}(5, 100)``."""
    import numpyro.distributions as npd

    while isinstance(d, (npd.Independent, npd.ExpandedDistribution)):
        d = d.base_dist
    name = type(d).__name__
    if name in _ARGS:
        try:
            args = [fmt(getattr(d, a)) for a in _ARGS[name]]
        except Exception:  # noqa: BLE001 - lazily computed attributes
            return rf"\mathrm{{{name}}}"
        return rf"\mathrm{{{name}}}(" + ", ".join(args) + ")"
    if "Truncated" in name and hasattr(d, "base_dist"):
        base = d.base_dist
        low, high = fmt(getattr(d, "low", -np.inf)), fmt(getattr(d, "high", np.inf))
        if type(base).__name__ == "Normal":
            return (r"\mathrm{TruncatedNormal}(" + ", ".join([fmt(base.loc), fmt(base.scale), low, high])
                    + ")")
        return numpyro_tex(base) + rf"\big|_{{[{low},\,{high}]}}"
    return rf"\mathrm{{{name}}}"


def type_tex(t, default="x") -> str:
    """The LaTeX symbol of a parameter type, or ``default``."""
    latex = getattr(t, "_latex", None) if isinstance(t, type) else None
    return "{" + latex + "}" if latex else default
