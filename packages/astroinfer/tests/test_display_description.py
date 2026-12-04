"""Phase 4: descriptions and displays derived from the objects themselves."""
import re
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpyro.distributions as dist

import astroinfer as ai
from astroinfer import parameter, parameter_dataclass
from astroinfer.display import ObjectDescription, RichDisplay


def text(html):
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


@parameter_dataclass
class Mass:
    m: float


@parameter_dataclass
class Spin:
    chi: float


@parameter_dataclass
class Hyper:
    mu: float


@parameter_dataclass
class Binary:
    mass: Mass
    spin: Spin


class Untouchable(ai.ConditionalDistribution):
    """A spin model written for ONE mass and ONE hyperparameter."""

    parameter_type = {"mass": Mass, "L": Hyper}
    data_type = Spin

    def sample_single(self, *, mass, L, key):
        """Given ONE mass, ONE hyperparameter and ONE key, draw ONE spin."""
        raise RuntimeError("display called sample_single")

    def law(self, mass):
        """The law of ONE spin."""
        raise RuntimeError("display called law")


def test_user_subclass_gets_a_description_without_display_code():
    d = Untouchable()
    desc = d.describe()
    assert isinstance(desc, ObjectDescription)
    assert desc.title == "Untouchable"
    assert desc.category == "Conditional distribution"
    assert desc.doc == "A spin model written for ONE mass and ONE hyperparameter."
    assert desc.capabilities == ("sample",)
    assert desc.missing == ("logpdf", "transport")
    names = [m.name for m in desc.methods]
    assert ".sample" in names and ".logpdf" not in names and ".from_unit" not in names
    impl = {m.name: m for m in desc.implementation}
    assert impl["sample_single"].summary.startswith("Given ONE mass")
    assert impl["law"].owner == "Untouchable"
    assert desc.dependencies["output"] == "Spin"
    assert desc.dependencies["free"] == {"mass": "Mass", "L": "Hyper"}
    html = text(d._repr_html_())
    assert "Capabilities" in html and "no density evaluation" in html
    assert "Given ONE mass, ONE hyperparameter and ONE key, draw ONE spin." in html
    assert "Untouchable" in d._repr_markdown_()


def test_conditioning_shows_bound_and_free_conditions():
    L = Hyper(mu=jnp.array([0.0, 1.0, 2.0]), batch_axes=("hyper",))
    b = Untouchable().condition(L=L)
    desc = b.describe()
    assert desc.category == "Conditional distribution, conditioned"
    assert desc.dependencies["free"] == {"mass": "Mass"}
    assert set(desc.dependencies["bound"]) == {"L"}
    assert desc.batch_layout.sizes == {"hyper": 3}
    assert desc.construction[-1] == "Untouchable with L bound (condition)"
    assert [m.name for m in desc.implementation][0] == "sample_single"
    html = text(b._repr_html_())
    assert "L (bound condition)" in html and "mass (free condition)" in html
    assert "hyper = 3" in html


@dataclass(eq=False)
class Gauss(ai.Distribution):
    mu: jax.Array = None
    data_type = Spin

    def sample_single(self, key):
        return Spin(chi=self.mu + jax.random.normal(key))

    def logpdf_single(self, s):
        return jax.scipy.stats.norm.logpdf(s.chi, self.mu, 1.0)


def test_named_layouts_are_displayed():
    comps = ai.map(lambda m: Gauss(mu=m), ai.NamedArray(jnp.array([[0.0, 1.0], [2.0, 3.0]]),
                                                       ("event", "component")))
    assert comps.describe().batch_layout.sizes == {"event": 2, "component": 2}
    mix = ai.mixture(comps, weights=jnp.array([0.5, 0.5]))
    desc = mix.describe()
    assert desc.category == "Mixture"
    assert desc.batch_layout.sizes == {"event": 2}
    assert "component = 2, consumed by the mixture" in desc.internal_layouts["component axis"]
    html = text(mix._repr_html_())
    assert "event = 2" in html and "no transport" in html
    unnamed = Gauss(mu=jnp.zeros(3))
    assert unnamed.describe().batch_layout.ndim == 0


def test_capability_information_is_accurate():
    @dataclass(eq=False)
    class MassPop(ai.Distribution):
        data_type = Mass

        def sample_single(self, key):
            return Mass(m=jax.random.uniform(key))

        def logpdf_single(self, x):
            return jnp.zeros(())

    p = ai.product(MassPop(), Gauss(mu=0.0), combine=Binary)
    assert p.describe().capabilities == ("sample", "logpdf")
    q = ai.product(MassPop(), Gauss(mu=0.0), combine=lambda x, y: y)
    assert q.describe().capabilities == ("sample",)
    assert ".logpdf" not in [m.name for m in q.describe().methods]
    n = ai.as_distribution(dist.Normal(0.0, 1.0))
    assert n.describe().capabilities == ("sample", "logpdf", "transport")
    assert ".from_unit" in [m.name for m in n.describe().methods]
    assert p.describe().category == "Product measure"
    assert "Outer" not in p.describe().internal_layouts  # labels are lower case
    assert "continuous" in p.describe().internal_layouts["outer measure"]


def test_display_does_not_call_scientific_callbacks():
    calls = []

    def weights(L):
        calls.append("weights")
        return jnp.array([0.5, 0.5])

    def kernel(mass):
        calls.append("kernel")
        return Gauss(mu=mass.m)

    def field(L):
        calls.append("field")
        return dist.Normal(L.mu, 1.0)

    mix = ai.mixture([Gauss(mu=0.0), Gauss(mu=1.0)], weights=weights, parameter_type=Hyper)
    prod = ai.product(ai.as_distribution(dist.Normal(0.0, 1.0)), kernel,
                      combine=lambda x, y: y)
    structured = Mass.distribution(m=field).given(Hyper)
    bound = structured.condition(Hyper(mu=1.0))
    for obj in (mix, prod, structured, bound, Untouchable(), Untouchable().condition(L=Hyper(mu=0.0))):
        obj._repr_html_()
        obj._repr_markdown_()
        obj.describe()
    assert calls == []


def test_plain_rich_display_subclass_describes_itself():
    class Rule(RichDisplay):
        _category = "Example rule"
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
    assert desc.configuration == {"N": "8", "axis": "quadrature"}
    assert desc.implementation[0].name == "apply_single"
    assert "Given ONE distribution" in text(r._repr_html_())


def test_structured_display_shows_joint_blocks():
    @parameter_dataclass
    class XY:
        x: float
        y: float

    p = XY.distribution({("x", "y"): dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2))})
    desc = p.describe()
    assert desc.category == "Structured distribution"
    assert desc.capabilities == ("sample", "logpdf", "transport")
    assert r"\left(x, y\right) \sim \mathrm{MultivariateNormal}" in desc.model_html


def test_legacy_display_body_is_kept():
    class Old(RichDisplay):
        def _display_body(self):
            return "<p>custom body</p>"

    assert "custom body" in Old()._repr_html_()
    assert Old().describe().body == "<p>custom body</p>"
