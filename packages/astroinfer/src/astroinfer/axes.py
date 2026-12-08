"""Named batch axes: re-exported from ``astroinfer_core.axes``.

``Axis`` is kept for compatibility: an axis is now its name (a string), and
``Axis(name, latex=...)`` is a string that also carries an index symbol for
displays.
"""
from astroinfer_core._batch import is_struct as is_unit
from astroinfer_core.axes import (  # noqa: F401
    AUTO_PREFIX,
    AxisError,
    AxisLayout,
    NamedArray,
    align,
    auto_names,
    batched,
    batched_method,
    check_axes,
    concatenate,
    display_name,
    free_name,
    index_symbols,
    is_auto,
    layout_of,
    map,
    rename_axes,
    stack,
    with_axes,
)


class Axis(str):
    """An axis name with an optional LaTeX index symbol (compatibility)."""

    def __new__(cls, name, latex=None, automatic=False):
        obj = super().__new__(cls, str(name))
        obj.latex = latex
        return obj

    @property
    def name(self):
        return str(self)

    def __repr__(self):
        return f"Axis({str(self)!r})"
