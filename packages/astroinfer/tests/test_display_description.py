"""The display layer: descriptions and displays derived from the objects themselves."""
import re
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

import astroinfer as ai
from astroinfer import Catalog, PosteriorData, RawSamples, parameter_dataclass
from astroinfer.display import ObjectDescription, RichDisplay


def text(html):
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


@parameter_dataclass
class Mass:
    m: float


@parameter_dataclass
class Spin:
    chi: float


class Untouchable(ai.ConditionalDistribution):
    """A spin model written for ONE mass."""

    input_type = Mass
    output_type = Spin

    def sample_single(self, inputs, key):
        """Given ONE mass and ONE key, draw ONE spin."""
        raise RuntimeError("display called sample_single")

    def law(self, mass):
        """The law of ONE spin."""
        raise RuntimeError("display called law")


@dataclass(eq=False)
class Gauss(ai.Distribution):
    mu: jax.Array = None
    output_type = Spin

    def sample_single(self, key):
        return Spin(chi=self.mu + jax.random.normal(key))

    def logpdf_single(self, s):
        return jax.scipy.stats.norm.logpdf(s.chi, self.mu, 1.0)


def test_user_subclass_gets_a_description_without_display_code():
    d = Untouchable()
    desc = d.describe()
    assert isinstance(desc, ObjectDescription)
    assert desc.title == "Untouchable"
    assert desc.category == "Conditional distribution"
    assert desc.doc == "A spin model written for ONE mass."
    impl = {m.name: m for m in desc.implementation}
    assert impl["sample_single"].summary.startswith("Given ONE mass")
    assert impl["law"].owner == "Untouchable"
    assert "Untouchable" in d._repr_html_()
    assert "Untouchable" in d._repr_markdown_()


def test_conditioning_shows_the_batch_axes_of_the_inputs():
    masses = Mass(m=jnp.array([0.0, 1.0, 2.0]), batch_axes=("event",))
    b = Untouchable().condition(masses)
    desc = b.describe()
    assert desc.title == "Untouchable | inputs"
    assert desc.category == "Distribution (conditioned)"
    assert b.batch_layout.sizes == {"event": 3}
    assert "event = 3" in repr(b)
    assert "Untouchable" in text(b._repr_html_())


def test_named_and_automatic_layouts_are_displayed():
    comps = ai.map(lambda m: Gauss(mu=m), ai.NamedArray(jnp.array([[0.0, 1.0], [2.0, 3.0]]),
                                                       ("event", "component")))
    assert comps.batch_layout.sizes == {"event": 2, "component": 2}
    assert "axes: (event=2, component=2)" in repr(comps)
    mix = ai.mixture(comps, weights=jnp.array([0.5, 0.5]))
    desc = mix.describe()
    assert desc.category == "Mixture"
    assert desc.title == "Mixture of 2 components"
    assert mix.batch_layout.sizes == {"event": 2}
    assert repr(mix) == "Mixture of 2 components(batch: event = 2)"
    # A raw array inside a law is a shared parameter, not a batch axis.
    assert Gauss(mu=jnp.zeros(3)).batch_layout.ndim == 0
    # Unnamed batch dimensions of a parameter object get automatic names,
    # shown by position.
    auto = Mass(m=jnp.zeros(3))
    assert auto.batch_axes == ("__batch0",)
    assert "#0=3" in repr(auto)
    assert "event" in Mass(m=jnp.zeros(3), batch_axes=("event",))._repr_html_()


def test_measure_description_shows_batch_and_integration_axes():
    rng = np.random.default_rng(0)
    posteriors = {
        f"ev{i}": PosteriorData(theta=Mass(m=rng.normal(size=40)),
                                sample_stats={"prior": np.full(40, 0.5)})
        for i in range(2)
    }
    events = Catalog(posteriors, raw=RawSamples(["m"], N=20)).measure(target="likelihood")
    desc = events.describe()
    assert desc.title == "Discrete measure"
    assert desc.fields["batch axes"] == "event = 2"
    assert desc.fields["integration axes"] == "pe_node = 20"
    assert desc.fields["normalized"] == "no"
    assert r"\delta" in desc.equation
    html = text(events._repr_html_())
    assert "integrated" in html and "kept" in html
    assert repr(events) == ("DiscreteMeasure(batch=(event = 2), integration=(pe_node = 20), "
                            "normalized=False)")


def test_display_does_not_call_scientific_callbacks():
    calls = []

    def factory(mass):
        calls.append("factory")
        return Gauss(mu=mass.m)

    kernel = ai.conditional(factory, input_type=Mass, output_type=Spin)
    mix = ai.mixture([Gauss(mu=0.0), Gauss(mu=1.0)], weights=jnp.array([0.5, 0.5]))
    structured = Mass.distribution(m=dist.Normal(0.0, 1.0))
    bound = Untouchable().condition(Mass(m=0.0))
    for obj in (kernel, mix, structured, bound, Untouchable()):
        obj._repr_html_()
        obj._repr_markdown_()
        obj.describe()
        repr(obj)
    assert calls == []


def test_plain_rich_display_subclass_describes_itself():
    class Rule(RichDisplay):
        _category = "Example rule"
        _describe_display = True
        _contract_methods = ("apply_single",)

        def apply_single(self, x):
            raise NotImplementedError

    @dataclass
    class Midpoint(Rule):
        """Midpoint quadrature on the unit interval."""

        N: int
        axis: str = "quadrature"

        def apply_single(self, x):
            """Given ONE distribution, return ONE set of weighted points."""
            raise RuntimeError("display called apply_single")

    r = Midpoint(N=8)
    desc = r.describe()
    assert desc.category == "Example rule"
    assert desc.doc == "Midpoint quadrature on the unit interval."
    assert desc.fields == {"N": "8", "axis": "quadrature"}
    assert desc.implementation[0].name == "apply_single"
    assert "Given ONE distribution" in text(r._repr_html_())
    assert r._repr_markdown_() == "**Midpoint** (Example rule)"


def test_independent_field_law_display():
    @parameter_dataclass
    class XY:
        x: float
        y: float

    p = XY.distribution(x=dist.Normal(0.0, 1.0), y=dist.Normal(0.0, 1.0))
    desc = p.describe()
    assert desc.category == "Distribution (independent fields)"
    assert desc.title == "Distribution over XY"
    assert "XY" in p._repr_html_()


def test_legacy_display_body_is_kept():
    class Old(RichDisplay):
        def _display_body(self):
            return "<p>custom body</p>"

    assert "custom body" in Old()._repr_html_()
    assert Old().describe().body == "<p>custom body</p>"
