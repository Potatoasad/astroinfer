"""Rich HTML / Markdown rendering shared by every displayable object.

Nothing here knows about JAX, parameters or inference: it only turns
LaTeX strings and arrays into notebook-friendly HTML. Works in Marimo,
with a MathJax fallback for Jupyter.
"""
import dataclasses
import inspect
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from html import escape
from math import prod
from typing import Any

import numpy as np

# ============================================================
# Options
# ============================================================

_OPTIONS = {"expanded": False}


def set_options(*, expanded: bool | None = None) -> None:
    """Set how objects are displayed in notebooks.

    expanded:
        If True, the display of every object starts open, showing its contents,
        instead of as a single line that has to be clicked. The documentation
        uses this. Sections inside a display keep their own defaults.
    """
    if expanded is not None:
        _OPTIONS["expanded"] = bool(expanded)


def details_open() -> str:
    """The attribute that opens an object's top-level <details>, if requested."""
    return " open" if _OPTIONS["expanded"] else ""


# ============================================================
# Shared rendering utilities
# ============================================================

def inline_math(latex: str) -> str:
    """Render inline LaTeX in Marimo, with a Jupyter (MathJax) fallback.

    Uses marimo only when actually running inside a marimo notebook, so
    Jupyter output is the same whether or not marimo is installed.
    """
    mo = sys.modules.get("marimo")
    if mo is None or not mo.running_in_notebook():
        return (
            '<span class="math">'
            + r'\(' + escape(latex) + r'\)'
            + '</span>'
        )

    rendered = mo.md(f"${latex}$").text.strip()

    # Marimo Markdown may wrap inline math in a paragraph.
    if rendered.startswith("<p>") and rendered.endswith("</p>"):
        rendered = rendered[3:-4]

    return f'<span style="display:inline">{rendered}</span>'


def inline_row(*parts: str, separated: bool = False) -> str:
    """One flex row, wrapping only when necessary."""
    border = (
        "border-top:1px solid #8884;padding-top:0.4em;"
        if separated else ""
    )

    return (
        '<div style="display:flex;align-items:baseline;'
        'flex-wrap:wrap;gap:0.4em;margin:0.3em 0;'
        + border + '">'
        + "".join(parts)
        + "</div>"
    )


def preview_text(value, edge=3, full_up_to=20):
    """A short text preview of an array: every element when there are at most
    ``full_up_to``, else the first and last ``edge`` along each dimension with
    ``...`` between them. Only those elements are copied to the host."""
    try:
        shape = tuple(int(n) for n in np.shape(value))
    except Exception:  # noqa: BLE001 - not an array
        return repr(value)
    if type(value).__name__ in ("DynamicJaxprTracer", "BatchTracer", "JVPTracer") or \
            "Tracer" in type(value).__name__:
        return f"traced {getattr(value, 'dtype', '')}{list(shape)}"
    if not shape:
        return np.array2string(np.asarray(value), precision=4)
    cut = prod(shape) > full_up_to
    picks = []
    for n in shape:
        if cut and n > 2 * edge:
            picks.append(np.r_[0:edge, n - edge:n])
        else:
            picks.append(np.arange(n))
    try:
        small = np.asarray(value[np.ix_(*picks)]) if len(shape) > 1 else np.asarray(value[picks[0]])
    except Exception:  # noqa: BLE001 - arrays without fancy indexing
        small = np.asarray(value)[np.ix_(*picks)]

    def fmt(x):
        return np.array2string(np.asarray(x), precision=4, separator=", ").strip("[]") \
            if np.ndim(x) else np.array2string(np.asarray(x), precision=4)

    def nested(x, axis):
        n = shape[axis]
        items = [fmt(e) if axis == len(shape) - 1 else nested(e, axis + 1) for e in x]
        if cut and n > 2 * edge:
            items = items[:edge] + ["..."] + items[edge:]
        sep = ", " if axis == len(shape) - 1 else ",\n" + " " * (axis + 1)
        return "[" + sep.join(items) + "]"

    return nested(small, 0)


def array_preview(value, max_full=8, max_last=3):
    """A one-line preview of an array for displays."""
    return " ".join(preview_text(value, edge=max_last, full_up_to=max_full).split())


def array_node(value) -> str:
    """A one-line preview that opens to a longer (still truncated) preview."""
    preview = escape(array_preview(value))
    try:
        longer = escape(preview_text(value, edge=6, full_up_to=200))
    except Exception:  # noqa: BLE001 - best-effort preview of arbitrary objects
        longer = "&lt;unavailable&gt;"
    return (
        '<details style="display:inline-block;max-width:100%;vertical-align:middle">'
        '<summary style="cursor:pointer"><code>' + preview + '</code></summary>'
        '<pre style="margin:0.4em 0;padding:0.5em;max-height:250px;max-width:80ch;'
        'overflow:auto;white-space:pre;background:rgba(128,128,128,0.07);'
        'border-radius:5px;font-size:0.85em">' + longer + '</pre></details>'
    )


def shape_badge(value) -> str:
    return (
        '<span style="opacity:0.7;font-size:0.9em">'
        'shape=<code>'
        + escape(str(np.shape(value))) +
        '</code></span>'
    )


def parameter_row(name: str, latex: str, value) -> str:
    """Display a named parameter and its collapsible array."""
    return inline_row(
        '<strong>' + escape(name) + ':</strong>',
        inline_math(latex + " ="),
        array_node(value),
        shape_badge(value),
    )


def latex_name(name: str) -> str:
    r"""Axis or field name as upright LaTeX, e.g. ``\mathrm{n\_flips}``."""
    return r"\mathrm{" + name.replace("_", r"\_") + "}"


# ============================================================
# Building blocks for class displays
# ============================================================

_CELL = "padding:0.15em 0.7em 0.15em 0;text-align:left;vertical-align:top"


def code(value) -> str:
    return "<code>" + escape(str(value)) + "</code>"


def section(title: str, body: str, *, opened: bool = False, count=None) -> str:
    """A collapsible sub-section."""
    badge = (f' <span style="opacity:0.65">({escape(str(count))})</span>'
             if count is not None else "")
    return (
        "<details" + (" open" if opened else "") + ' style="margin:0.4em 0">'
        '<summary style="cursor:pointer"><strong>' + escape(title) + "</strong>"
        + badge + "</summary>"
        '<div style="padding:0.3em 0 0.3em 1.2em">' + body + "</div></details>"
    )


def kv_table(rows) -> str:
    """Two-column table of ``{name: value}``. Values are shown as code
    (strings as-is, others by repr); wrap ready-made HTML in ``html_value``."""
    out = []
    for name, value in dict(rows).items():
        cell = value.html if isinstance(value, HTMLValue) else code(
            value if isinstance(value, str) else repr(value))
        out.append(f'<tr><td style="{_CELL};opacity:0.8">{escape(str(name))}</td>'
                   f'<td style="{_CELL}">{cell}</td></tr>')
    return '<table style="border-collapse:collapse;margin:0.2em 0">' + "".join(out) + "</table>"


def html_table(header, rows) -> str:
    """A small table; cells are HTML strings."""
    head = "".join(f'<th style="{_CELL};border-bottom:1px solid #8886">{h}</th>' for h in header)
    body = "".join("<tr>" + "".join(f'<td style="{_CELL}">{c}</td>' for c in row) + "</tr>"
                   for row in rows)
    return ('<table style="border-collapse:collapse;margin:0.3em 0;font-size:0.95em">'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")


_BADGE_COLORS = {"ok": "46,160,67", "warn": "210,140,20", "bad": "210,60,60", "none": "128,128,128"}


def badge(text: str, kind: str = "none") -> str:
    rgb = _BADGE_COLORS[kind]
    return (f'<span style="background:rgba({rgb},0.16);color:rgb({rgb});border-radius:4px;'
            f'padding:0 0.4em;font-size:0.85em;white-space:nowrap">{escape(text)}</span>')


def method_row(name: str, signature_latex: str, description: str) -> str:
    return (
        '<div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.45em;margin:0.25em 0">'
        + code(name) + inline_math(signature_latex)
        + '<span style="opacity:0.7;font-size:0.9em">' + escape(description) + "</span></div>"
    )


def math_block(lines) -> str:
    """One equation per line, left aligned."""
    return "".join(f'<div style="margin:0.15em 0">{inline_math(line)}</div>' for line in lines)


class HTMLValue:
    """Wrap an HTML string so ``kv_table`` shows it unescaped."""

    def __init__(self, html: str):
        self.html = html


def html_value(html: str) -> HTMLValue:
    return HTMLValue(html)


# ============================================================
# Object descriptions
# ============================================================

@dataclass(frozen=True)
class MethodDescription:
    """One method in a description.

    ``signature`` is LaTeX when ``latex`` is True (the batched API rows),
    else a Python signature (implemented methods).
    """

    name: str
    signature: str = ""
    summary: str = ""
    latex: bool = True
    owner: str | None = None


@dataclass(frozen=True)
class ObjectDescription:
    """
    What an object is, as data: the layer between a mathematical object and
    its HTML or Markdown display.

    title, category:
        The object's display name and its mathematical kind
        ("Conditional distribution", "Mixture", "Discretization rule").
    equation:
        One LaTeX line for the summary (a density, a measure).
    fields:
        ``{name: value}``: the object's data; values are strings or ``HTMLValue``.
    methods:
        The public API rows (``MethodDescription``).
    doc:
        The first paragraph of the class docstring.
    equations, model_html:
        LaTeX lines and HTML shown under "Model".
    capabilities, missing:
        Supported and unsupported computations (None: not applicable).
    implementation:
        The methods the concrete class implements, with their docstrings.
    batch_layout:
        An ``AxisLayout``, None for unnamed batch axes, or ``False`` when
        the object has no batch axes in the sense of ``ai.map``.
    internal_layouts:
        ``{label: text}`` for axes the object owns (a mixture's component
        axis, the integration axes of a discrete measure).
    dependencies:
        ``{"output": text, "free": {name: text}, "bound": {name: text or
        HTMLValue}}``: the output type and the free and bound conditions.
    construction:
        Construction steps, first to last.
    body:
        HTML from a legacy ``_display_body`` hook, shown as is.
    """

    title: str
    category: str | None = None
    equation: str | None = None
    fields: Mapping = field(default_factory=dict)
    methods: tuple = ()
    doc: str | None = None
    equations: tuple = ()
    model_html: str = ""
    capabilities: tuple | None = None
    missing: tuple = ()
    implementation: tuple = ()
    batch_layout: Any = False
    internal_layouts: Mapping = field(default_factory=dict)
    dependencies: Mapping = field(default_factory=dict)
    construction: tuple = ()
    body: str | None = None

    def _repr_html_(self) -> str:
        return render_html(self)

    def _repr_markdown_(self) -> str:
        return render_markdown(self)

    def __repr__(self) -> str:
        text = self.title
        if self.category and self.category != self.title:
            text += f" ({self.category})"
        if self.equation:
            text += f": {self.equation}"
        for k, v in dict(self.fields).items():
            if not isinstance(v, HTMLValue):
                text += f"\n  {k}: {v}"
        return text


_CAPABILITY_TEXT = {
    "sample": "sampling",
    "logpdf": "density evaluation",
    "transport": "transport",
}


def first_paragraph(doc) -> str:
    """The first paragraph of a docstring, on one line."""
    if not doc:
        return ""
    text = inspect.cleandoc(doc).split("\n\n")[0]
    return " ".join(text.split())


def describe_value(value):
    """A short display of a configuration value. Never calls a callback."""
    if isinstance(value, HTMLValue) or isinstance(value, str):
        return value
    if hasattr(type(value), "_ai_batch_layout") and hasattr(value, "_display_title"):
        try:
            layout = value._ai_batch_layout()
        except Exception:  # noqa: BLE001 - stale names inside a transformation
            layout = None
        title = value._display_title()
        if layout is None:
            return f"{title} (unnamed batch axes)"
        if layout.ndim:
            return f"{title} ({format_layout(layout)})"
        return title
    if isinstance(value, type):
        return value.__name__
    if callable(value):
        name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        return name or type(value).__name__
    shape = getattr(value, "shape", None)
    if shape is not None and not isinstance(value, (int, float, bool)):
        axes = getattr(value, "axes", None)
        values = getattr(value, "values", value)
        text = array_preview(values)
        if axes:
            text += "  (" + ", ".join(f"{a}={n}" for a, n in zip(axes, shape)) + ")"
        elif tuple(shape):
            text += f"  shape {tuple(shape)}"
        return text
    return repr(value)


def format_layout(layout) -> str:
    """``event = 4, hyper = 3``; automatic names show as ``#0``."""
    def show(n):
        return f"#{n[7:]}" if n.startswith("__batch") else n
    return ", ".join(f"{show(n)} = {k}" for n, k in zip(layout.names, layout.shape))


def implemented_methods(obj, names, base):
    """``MethodDescription`` for each of ``names`` that ``type(obj)``
    overrides relative to ``base``, and for public methods defined in user
    code (outside astroinfer)."""
    cls = type(obj)
    out, seen = [], set()

    def add(name, fn, owner):
        if name in seen:
            return
        seen.add(name)
        try:
            sig = str(inspect.signature(fn)).replace("(self, ", "(").replace("(self)", "()")
        except (TypeError, ValueError):
            sig = "(...)"
        out.append(MethodDescription(name, sig, first_paragraph(fn.__doc__), False, owner))

    for name in names:
        fn = getattr(cls, name, None)
        if fn is None or base is None or fn is getattr(base, name, None):
            continue
        owner = next((k.__name__ for k in cls.__mro__ if name in k.__dict__), None)
        add(name, fn, owner)
    for klass in cls.__mro__:
        if klass.__module__.split(".")[0] in ("astroinfer", "astroinfer_core") or klass is object:
            continue
        for name, fn in klass.__dict__.items():
            if name.startswith("_") or not inspect.isfunction(fn):
                continue
            add(name, fn, klass.__name__)
    return tuple(out)


def dataclass_configuration(obj, skip=()):
    """``{field: short value}`` for a dataclass instance's fields."""
    if not dataclasses.is_dataclass(obj):
        return {}
    out = {}
    for f in dataclasses.fields(obj):
        if f.name in skip or f.name.startswith("_"):
            continue
        out[f.name] = describe_value(getattr(obj, f.name, None))
    return out


def _capabilities_html(desc):
    parts = [badge(_CAPABILITY_TEXT.get(c, c), "ok") for c in desc.capabilities]
    parts += [badge("no " + _CAPABILITY_TEXT.get(c, c), "none") for c in desc.missing]
    return '<div style="display:flex;gap:0.4em;flex-wrap:wrap">' + "".join(parts) + "</div>"


def _heading(text, first=False):
    rule = "" if first else "border-top:1px solid #8884;padding-top:0.45em;"
    return (f'<div style="{rule}margin:0.5em 0 0.35em 0"><strong>'
            + escape(text) + "</strong></div>")


def render_html(desc: ObjectDescription) -> str:
    """The collapsible notebook display of a description."""
    header = "<strong>" + escape(desc.title) + ":</strong>"
    if desc.equation:
        header += inline_math(desc.equation)
    out = [
        "<details" + details_open() + ' style="font-family:inherit;line-height:1.6">',
        '<summary style="cursor:pointer;padding:0.25em 0">',
        '<span style="display:inline-flex;align-items:center;gap:0.45em">',
        header, "</span></summary>",
        '<div style="padding:0.45em 0 0.5em 1.3em">',
    ]
    if desc.body is not None:
        out.append(desc.body)
        out.append("</div></details>")
        return "".join(out)
    if desc.category or desc.doc:
        line = escape(desc.category or "")
        if desc.doc:
            line += (". " if line else "") + escape(desc.doc)
        out.append(f'<div style="opacity:0.8;margin-bottom:0.35em">{line}</div>')
    model = desc.model_html or (math_block(desc.equations) if desc.equations else "")
    if model:
        out.append('<div style="font-weight:600;margin-bottom:0.35em">Model</div>' + model)
    if desc.capabilities is not None:
        out.append(_heading("Capabilities", first=not model) + _capabilities_html(desc))
    rows = {}
    if desc.batch_layout is not False:
        if desc.batch_layout is None:
            rows["batch axes"] = "unnamed"
        elif desc.batch_layout.ndim:
            rows["batch axes"] = format_layout(desc.batch_layout)
        else:
            rows["batch axes"] = "none (one object)"
    rows.update(desc.internal_layouts)
    if rows:
        out.append(_heading("Axes") + kv_table(rows))
    deps = desc.dependencies
    if deps:
        table = {"output": deps["output"]} if deps.get("output") else {}
        table.update({f"{n} (free condition)": v for n, v in deps.get("free", {}).items()})
        table.update({f"{n} (bound condition)": v for n, v in deps.get("bound", {}).items()})
        if not deps.get("free") and not deps.get("bound"):
            table["conditions"] = "none"
        out.append(_heading("Types") + kv_table(table))
    if desc.methods:
        out.append(_heading("Methods"))
        out.extend(method_row(m.name, m.signature, m.summary) for m in desc.methods)
    if desc.implementation:
        out.append(_heading("Implementation"))
        for m in desc.implementation:
            owner = f' <span style="opacity:0.6">({escape(m.owner)})</span>' if m.owner else ""
            summary = (f'<div style="opacity:0.75;font-size:0.92em;padding-left:1.2em">'
                       f"{escape(m.summary)}</div>") if m.summary else ""
            out.append(f'<div style="margin:0.2em 0">{code(m.name + m.signature)}{owner}'
                       f"{summary}</div>")
    if desc.fields:
        out.append(_heading("Configuration") + kv_table(desc.fields))
    if desc.construction:
        steps = "".join(
            ('<div style="opacity:0.6;padding-left:0.6em">\u2193</div>' if k else "")
            + f"<div>{escape(step)}</div>"
            for k, step in enumerate(desc.construction)
        )
        out.append(_heading("Construction") + steps)
    out.append("</div></details>")
    return "".join(out)


def render_markdown(desc: ObjectDescription) -> str:
    """A short Markdown summary of a description."""
    head = f"**{desc.title}**"
    if desc.category:
        head += f" ({desc.category})"
    if desc.equation:
        head += f": ${desc.equation}$"
    lines = [head]
    if desc.capabilities is not None:
        caps = ", ".join(_CAPABILITY_TEXT.get(c, c) for c in desc.capabilities) or "none"
        lines.append(f"capabilities: {caps}")
    if desc.batch_layout is not False:
        lay = desc.batch_layout
        lines.append("batch axes: " + (
            "unnamed" if lay is None else format_layout(lay) if lay.ndim else "none"
        ))
    return "\n\n".join(lines)


# ============================================================
# Shared rich display base class
# ============================================================

class RichDisplay:
    """
    Base class of every object with a notebook display.

    ``describe()`` returns an ``ObjectDescription`` and the HTML and Markdown
    displays render it. Without any display code a subclass shows its
    title, category, class docstring, dataclass configuration and the
    methods it implements. Subclasses may specialize:

        _display_title() -> str
        _display_math()  -> str | None
        _display_body()  -> str (HTML; replaces the automatic sections)
        describe()       -> ObjectDescription
    """

    #: The mathematical kind shown under the title; subclasses set it.
    _category = None
    #: Methods a user implements in subclasses (shown with their docstrings).
    _contract_methods = ()

    def _display_title(self) -> str:
        return getattr(
            type(self),
            "_display_name",
            type(self).__name__,
        )

    def _display_math(self) -> str | None:
        return None

    def _display_body(self) -> str:
        return ""

    def _display_category(self):
        for klass in type(self).__mro__:
            cat = klass.__dict__.get("_category")
            if cat:
                return cat
        return None

    def _contract_base(self):
        """The class whose ``_contract_methods`` a subclass overrides."""
        for klass in type(self).__mro__:
            if "_contract_methods" in klass.__dict__ and klass.__dict__["_contract_methods"]:
                return klass
        return None

    def describe(self) -> ObjectDescription:
        """What this object is, as an ``ObjectDescription``."""
        if type(self)._display_body is not RichDisplay._display_body:
            return ObjectDescription(
                title=self._display_title(), equation=self._display_math(),
                body=self._display_body(),
            )
        base = self._contract_base()
        doc = type(self).__doc__ if type(self).__module__.split(".")[0] not in ("astroinfer", "astroinfer_core") else None
        return ObjectDescription(
            title=self._display_title(),
            category=self._display_category(),
            equation=self._display_math(),
            doc=first_paragraph(doc) or None,
            fields=dataclass_configuration(self),
            implementation=implemented_methods(self, self._contract_methods, base),
        )

    #: Whether the display is rendered from ``describe()``. The numerical
    #: classes (discrete measures, rules, marginals) use it; the other
    #: classes keep their own displays.
    _describe_display = False

    def _repr_html_(self) -> str:
        if self._describe_display:
            return render_html(self.describe())
        latex = self._display_math()

        header = (
            "<strong>"
            + escape(self._display_title())
            + ":</strong>"
        )

        if latex:
            header += inline_math(latex)

        return (
            '<details' + details_open() + ' style="font-family:inherit;line-height:1.5">'

            '<summary style="cursor:pointer;padding:0.25em 0">'
            '<span style="display:inline-flex;'
            'align-items:baseline;gap:0.4em">'
            + header +
            '</span></summary>'

            '<div style="padding:0.4em 0 0.4em 1.2em">'
            + self._display_body() +
            '</div>'

            '</details>'
        )

    def __repr__(self) -> str:
        title = self._display_title()
        lay = getattr(type(self), "_ai_batch_layout", None)
        if lay is not None:
            try:
                layout = lay(self)
                if layout.ndim:
                    return f"{title}(batch: {format_layout(layout)})"
            except Exception:  # noqa: BLE001 - inside a transformation
                pass
        return f"{title}()"

    def _repr_markdown_(self) -> str:
        if self._describe_display:
            return render_markdown(self.describe())
        latex = self._display_math()
        title = self._display_title()

        if latex:
            return f"**{title}:** ${latex}$"

        return f"**{title}**"
