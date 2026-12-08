"""Integrating latent values out of a model in closed form.

In a model, ``ai.sample(name, prior, inputs, marginalize=True)`` creates no sample site.
It returns a *stand-in* for the value, an object of the right type and batch axes filled
with NaN, and records the prior. The observed ``ai.sample`` site that receives the stand-in
in its inputs replaces the prior and its own likelihood by their integral over the value,
computed in closed form by a *rule*, and adds it to the model as one factor per element of
the value's batch. The sampler never sees the value. After sampling, ``ai.infer`` draws the
value from its law given the data, once per posterior draw.

A rule comes from one of two places, tried in this order.

Pair rule
    A class registered with ``@pair(PriorClass, LikelihoodClass)``, with the methods::

        log_marginal(self, prior, likelihood, data, prior_inputs, likelihood_inputs)
        draw(self, key, prior, likelihood, data, prior_inputs, likelihood_inputs)

    ``prior`` and ``likelihood`` are the law objects; the other arguments are for ONE element
    of the value's batch (``prior_inputs`` is None for an unconditional prior). The stand-in
    inside ``likelihood_inputs`` must not be read. ``draw`` returns one value, in its type.

Conjugate family
    A ``ConjugateFamily`` named by the classes. The likelihood class declares
    ``conjugate_likelihood = {path: Family}`` and implements
    ``conjugate_likelihood_single(path, data, inputs)``, which describes ONE measurement as a
    function of the value at ``path`` in its inputs (dotted fields, ``""`` for the whole
    input). The prior is a NumPyro distribution that ``Family.from_numpyro`` understands, or
    a law that declares ``conjugate_prior = Family`` and implements
    ``conjugate_prior_single(inputs)`` (``conjugate_prior_single()`` for an unconditional
    law). Each family documents what the two methods return.

The Gaussian families use the core Gaussian algebra (``GaussianFactor``); this module only
adapts sites to it. Limits: the value must be used by exactly one observed site; the prior
cannot be a ``Type.distribution(...)`` law; anything else that reads the value sees NaN.
"""
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from astroinfer_core._batch import attach, discover, is_named
from astroinfer_core._random import keys_for
from astroinfer_core.distributions import _StructuredDistribution
from astroinfer_core.gaussian import CholeskyCovariance
from jax.flatten_util import ravel_pytree
from jax.scipy.special import gammaln

from .axes import AxisLayout, NamedArray, map
from .distributions import ConditionalDistribution, Distribution, as_distribution
from .numerics import Gaussian, GaussianFactor
from .parameters import Parameters, VectorLayout

__all__ = [
    "ConjugateFamily",
    "GammaPoisson",
    "LinearGaussian",
    "NormalNormal",
    "drawing",
    "pair",
]


# ============================================================
# Conjugate families
# ============================================================

class ConjugateFamily:
    """
    A family of priors and the likelihoods it is conjugate to.

    Subclasses implement ``log_marginal`` and ``draw``, and ``from_numpyro`` if a NumPyro
    distribution can be the prior. All three work on ONE element of the value's batch. The
    likelihood may carry extra leading axes when the value is shared by several elements of
    the likelihood's batch (a value outside a plate observed inside it); every element of
    those axes is an independent measurement of the same value.
    """

    def from_numpyro(self, distribution):
        """The prior's description, from ONE NumPyro distribution."""
        raise TypeError(
            f"{type(self).__name__} does not take a NumPyro {type(distribution).__name__} "
            "as the prior"
        )

    def log_marginal(self, prior, likelihood):
        """``log ∫ prior(x) likelihood(x) dx``."""
        raise NotImplementedError

    def draw(self, key, prior, likelihood):
        """One draw of x given the likelihood, as a flat array (``ravel_pytree`` order)."""
        raise NotImplementedError


def _normal_pair(p):
    if isinstance(p, dist.Normal):
        return p.loc, p.scale
    loc, scale = p
    return loc, scale


class NormalNormal(ConjugateFamily):
    """
    A scalar x with prior ``Normal(loc, scale)``, measured as ``y ~ Normal(x, error)``.

    Prior: ``(loc, scale)`` or ``dist.Normal(loc, scale)``. Likelihood: ``(observed, error)``
    or ``dist.Normal(observed, error)``, a density in x; every array element is one
    measurement of x.
    """

    def from_numpyro(self, distribution):
        if not isinstance(distribution, dist.Normal):
            return super().from_numpyro(distribution)
        return distribution.loc, distribution.scale

    @staticmethod
    def _sums(prior, likelihood):
        # The exponent of prior x likelihood is -(P x^2 - 2 h x + Q) / 2.
        loc, scale = _normal_pair(prior)
        y, e = _normal_pair(likelihood)
        P = 1 / scale**2 + jnp.sum(1 / e**2 * jnp.ones_like(y))
        h = loc / scale**2 + jnp.sum(y / e**2)
        Q = loc**2 / scale**2 + jnp.sum(y**2 / e**2)
        n = jnp.size(jnp.broadcast_to(y, jnp.broadcast_shapes(jnp.shape(y), jnp.shape(e))))
        log_e = jnp.sum(jnp.log(e) * jnp.ones_like(y))
        return P, h, Q, n, log_e, scale

    def log_marginal(self, prior, likelihood):
        P, h, Q, n, log_e, scale = self._sums(prior, likelihood)
        return (-0.5 * (Q - h**2 / P) - 0.5 * jnp.log(P) - jnp.log(scale) - log_e
                - 0.5 * n * jnp.log(2 * jnp.pi))

    def draw(self, key, prior, likelihood):
        P, h, *_ = self._sums(prior, likelihood)
        return jnp.reshape(h / P + jax.random.normal(key) / jnp.sqrt(P), (1,))


class GammaPoisson(ConjugateFamily):
    """
    A rate r with prior ``Gamma(concentration, rate)``, measured as
    ``counts ~ Poisson(r * exposure)``.

    Prior: ``(concentration, rate)`` or ``dist.Gamma``. Likelihood: ``(counts, exposure)``;
    every array element is one count.
    """

    def from_numpyro(self, distribution):
        if not isinstance(distribution, dist.Gamma):
            return super().from_numpyro(distribution)
        return distribution.concentration, distribution.rate

    @staticmethod
    def _prior(prior):
        if isinstance(prior, dist.Gamma):
            return prior.concentration, prior.rate
        return prior

    def log_marginal(self, prior, likelihood):
        a, b = self._prior(prior)
        k, t = jnp.broadcast_arrays(*likelihood)
        K, T = jnp.sum(k), jnp.sum(t)
        const = jnp.sum(k * jnp.log(t) - gammaln(k + 1))
        return const + gammaln(a + K) - gammaln(a) + a * jnp.log(b) - (a + K) * jnp.log(b + T)

    def draw(self, key, prior, likelihood):
        a, b = self._prior(prior)
        k, t = jnp.broadcast_arrays(*likelihood)
        return jnp.reshape(jax.random.gamma(key, a + jnp.sum(k)) / (b + jnp.sum(t)), (1,))


def _pack(value):
    """ONE value as its vector of coordinates (``VectorLayout`` order)."""
    if isinstance(value, Parameters):
        return VectorLayout.from_template(value).pack(value)
    return jnp.reshape(jnp.asarray(value), (-1,))


def _pack_rows(design):
    """``S + (n, K)`` from a design given as an array or as a batch of typed rows."""
    if not isinstance(design, Parameters):
        return jnp.asarray(design)
    specs = type(design).flat_field_specs()
    leaves = design.broadcast().to_flat_dict()
    cols = []
    for path, v in leaves.items():
        v = jnp.asarray(v)
        rank = len(specs[path].index)
        cols.append(v.reshape(v.shape[: v.ndim - rank] + (-1,)))
    return jnp.concatenate(cols, axis=-1)


class LinearGaussian(ConjugateFamily):
    """
    A value a (K coordinates in ``VectorLayout`` order) with prior ``N(mean, L Lᵀ)``,
    observed as ``y ~ N(design a + offset, C)``.

    Prior: ``(mean, scale_tril)``, with ``mean`` a vector or a value of a's type and
    ``scale_tril`` a (K, K) Cholesky factor or a value of a's type holding standard
    deviations; from NumPyro: ``MultivariateNormal``, ``Normal`` or ``Normal(...).to_event(n)``.

    Likelihood: a dict with

        observed          S + (n,)
        design            S + (n, K), or a value of a's type with batch shape S + (n,)
        noise_cov         S + (n, n), or
        noise_scale_tril  S + (n, n): independent between the blocks along S
        offset            optional, S + (n,)
        mask              optional, S + (n,); rows with 0 are left out (needs noise_cov)

    Every block is one ``GaussianFactor``; the integral is ``GaussianFactor.marginalize``.
    """

    def from_numpyro(self, distribution):
        d = distribution
        if isinstance(d, dist.MultivariateNormal):
            return d.loc, d.scale_tril
        if isinstance(d, dist.Independent):
            d = d.base_dist
        if isinstance(d, dist.Normal):
            scale = jnp.reshape(jnp.broadcast_to(d.scale, d.batch_shape), (-1,))
            loc = jnp.reshape(jnp.broadcast_to(d.loc, d.batch_shape), (-1,))
            return loc, jnp.diag(scale)
        return super().from_numpyro(distribution)

    @staticmethod
    def _prior(prior):
        mean, scale = prior
        mean = _pack(mean)
        scale = jnp.diag(_pack(scale)) if isinstance(scale, Parameters) else jnp.asarray(scale)
        return Gaussian(mean, jnp.broadcast_to(scale, mean.shape * 2))

    @staticmethod
    def factor(likelihood, K):
        """The likelihood as ONE ``GaussianFactor`` of the K coefficients."""
        y = jnp.asarray(likelihood["observed"])
        n = y.shape[-1]
        M = jnp.broadcast_to(_pack_rows(likelihood["design"]), y.shape + (K,))
        offset = jnp.broadcast_to(likelihood.get("offset", 0.0), y.shape)
        mask = likelihood.get("mask")
        if "noise_cov" in likelihood:
            C = jnp.broadcast_to(likelihood["noise_cov"], y.shape + (n,))
            m = jnp.ones_like(y) if mask is None else jnp.broadcast_to(mask, y.shape).astype(y.dtype)
            # A masked row has unit variance and zero data and design: it adds only its
            # normalization, which is removed below.
            C = C * m[..., :, None] * m[..., None, :] + (1 - m)[..., :, None] * jnp.eye(n)
            L = jnp.linalg.cholesky(C)
            y, M, offset = y * m, M * m[..., None], offset * m
            dropped = jnp.sum(1 - m)
        else:
            if mask is not None:
                raise ValueError("LinearGaussian: a mask needs noise_cov, not noise_scale_tril")
            L = jnp.broadcast_to(likelihood["noise_scale_tril"], y.shape + (n,))
            dropped = 0.0

        def block(yb, Mb, Lb, ob):
            f = GaussianFactor.from_observation(yb, Mb, CholeskyCovariance(Lb), offset=ob)
            return f.design, f.target, f.log_constant

        A, t, c = jax.vmap(block)(y.reshape(-1, n), M.reshape(-1, n, K),
                                  L.reshape(-1, n, n), offset.reshape(-1, n))
        const = jnp.sum(c) + 0.5 * dropped * jnp.log(2 * jnp.pi)
        return GaussianFactor(A.reshape(-1, K), t.reshape(-1), const)

    def _marginal(self, prior, likelihood):
        g = self._prior(prior)
        return self.factor(likelihood, g.dimension).marginalize(prior=g)

    def log_marginal(self, prior, likelihood):
        return self._marginal(prior, likelihood).log_value

    def draw(self, key, prior, likelihood):
        return self._marginal(prior, likelihood).posterior.sample_single(key=key)


# ============================================================
# Pair rules
# ============================================================

_PAIRS: dict[tuple[type, type], Any] = {}


def pair(prior_type, likelihood_type, *, overwrite=False):
    """Register a rule for one prior class and one likelihood class (a class decorator).

    The rule is used for the classes and their subclasses, in preference to any conjugate
    family the classes declare.
    """
    def deco(cls):
        key = (prior_type, likelihood_type)
        if key in _PAIRS and not overwrite and type(_PAIRS[key]).__qualname__ != cls.__qualname__:
            raise ValueError(
                f"A rule for ({prior_type.__name__}, {likelihood_type.__name__}) is already "
                f"registered: {type(_PAIRS[key]).__name__}. Pass overwrite=True to replace it."
            )
        _PAIRS[key] = cls()
        return cls
    return deco


def _pair_rule(prior, likelihood):
    for p in type(prior).__mro__:
        for q in type(likelihood).__mro__:
            if (p, q) in _PAIRS:
                return _PAIRS[(p, q)]
    return None


# ============================================================
# Stand-ins
# ============================================================

@dataclass(eq=False)
class _Pending:
    """A marginalized value waiting for the observed site that uses it."""

    name: str
    prior: Any             # the law given to ai.sample
    kind: str              # "numpyro", "conditional" or "law"
    law: Any               # the core law (bound to its inputs), axes renamed to plates
    inputs: Any            # the prior's inputs, axes renamed to plates
    template: Any          # shapes of ONE value
    names: tuple           # site dimensions of the value (see modeling._slots)
    sizes: tuple
    out_type: Any = None
    used_by: str | None = None
    leaves: list = field(default_factory=list)

    @property
    def axes(self):
        return tuple(a for a in self.names if a is not None)

    @property
    def layout(self):
        return AxisLayout(self.axes, tuple(s for a, s in zip(self.names, self.sizes) if a))


# id of a stand-in leaf -> (leaf, record). Bounded, so that old traces do not accumulate.
_STAND_INS: "OrderedDict[int, tuple]" = OrderedDict()
_MAX_STAND_INS = 4096

_DRAWING: ContextVar[bool] = ContextVar("astroinfer_marginal_drawing", default=False)


@contextmanager
def drawing():
    """Within this block, observed sites also draw the marginalized values they integrate."""
    token = _DRAWING.set(True)
    try:
        yield
    finally:
        _DRAWING.reset(token)


def begin(name, prior, inputs):
    """The stand-in that ``ai.sample(name, prior, inputs, marginalize=True)`` returns."""
    from .modeling import _named, _plates, _slots, _template, _to_plates

    plates = _plates()
    if isinstance(prior, dist.Distribution):
        if inputs is not None:
            raise TypeError(f"{name}: a NumPyro distribution takes no inputs")
        law, kind, out_type = as_distribution(prior), "numpyro", None
    elif isinstance(prior, _StructuredDistribution):
        raise NotImplementedError(
            f"{name}: marginalize=True does not take a Type.distribution(...) prior yet. Use a "
            "NumPyro distribution, or a law with conjugate_prior_single or a pair rule."
        )
    elif isinstance(prior, ConditionalDistribution):
        if inputs is None:
            raise TypeError(f"{name}: {type(prior).__name__} is conditional; pass its inputs")
        inputs = _to_plates(inputs, plates)
        law, kind, out_type = prior.condition(inputs), "conditional", prior.output_type
    elif isinstance(prior, Distribution):
        if inputs is not None:
            raise TypeError(f"{name}: {type(prior).__name__} takes no inputs")
        law, kind, out_type = prior, "law", prior.output_type
    else:
        raise TypeError(f"{name}: expected a NumPyro distribution or an astroinfer law, got "
                        f"{type(prior).__name__}")
    law = _to_plates(law, plates)
    names, sizes, _ = _slots(law.batch_layout, plates)
    template = _template(law, name)
    leaves, treedef = jax.tree_util.tree_flatten(template)
    value = jax.tree_util.tree_unflatten(treedef, [
        _named(jnp.full(tuple(sizes) + t.shape, jnp.nan, t.dtype), names) for t in leaves])
    record = _Pending(name, prior, kind, law, inputs, template, names, sizes, out_type)
    record.leaves = jax.tree_util.tree_leaves(value)
    for leaf in record.leaves:
        _STAND_INS[id(leaf)] = (leaf, record)
    while len(_STAND_INS) > _MAX_STAND_INS:
        _STAND_INS.popitem(last=False)
    return value


def stand_ins(tree):
    """The records of the stand-ins among the leaves of ``tree``, in order, without repeats."""
    found = []
    for leaf in jax.tree_util.tree_leaves(tree):
        entry = _STAND_INS.get(id(leaf))
        if entry is not None and entry[0] is leaf and entry[1] not in found:
            found.append(entry[1])
    return found


def check_unused(name, tree):
    """Raise if ``tree`` (e.g. a NumPyro distribution) reads a marginalized value."""
    found = stand_ins(tree)
    if found:
        raise TypeError(
            f"{name}: uses the marginalized value {found[0].name!r}. A marginalized value can "
            "only be passed to an observed ai.sample site whose law has a pair rule or "
            "declares conjugate_likelihood."
        )


# ============================================================
# The observed site
# ============================================================

def _at_path(obj, path):
    for p in path.split(".") if path else []:
        if isinstance(obj, Mapping):
            obj = obj[p]
        elif isinstance(obj, (tuple, list)):
            obj = obj[int(p)]
        else:
            obj = getattr(obj, p)
    return obj


def _same_leaves(obj, record):
    ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(obj)}
    return bool(ids) and ids == {id(leaf) for leaf in record.leaves}


def _map_axes(fn, layout, *args):
    """``fn`` over the axes of ``layout`` only; other named axes stay on the arguments.
    Outputs get the axes of ``layout`` in front."""
    names = layout.names
    leaves, td = jax.tree_util.tree_flatten(args, is_leaf=is_named)
    idx, vals, pos, rest = [], [], [], []
    for j, x in enumerate(leaves):
        if not (isinstance(x, NamedArray) and set(x.axes) & set(names)):
            continue
        v, axes, p = x.values, list(x.axes), []
        for a in names:
            if a not in axes:
                p.append(None)
                continue
            k = axes.index(a)
            axes.pop(k)
            if v.shape[k] == 1 and layout.size(a) != 1:
                v, k = jnp.squeeze(v, k), None
            p.append(k)
        idx.append(j)
        vals.append(v)
        pos.append(p)
        rest.append(tuple(axes))

    def run(level, vs):
        if level == len(names):
            new = list(leaves)
            for j, v, r in zip(idx, vs, rest):
                new[j] = NamedArray(v, r) if r else v
            return fn(*jax.tree_util.tree_unflatten(td, new))
        return jax.vmap(lambda *u: run(level + 1, list(u)), in_axes=tuple(p[level] for p in pos),
                        axis_size=layout.shape[level])(*vs)

    return attach(run(0, vals), names) if names else run(0, vals)


def _inner(tree, layout):
    """Named leaves as arrays with the axes of ``layout`` leading (size one where absent)."""
    from .modeling import _arrange

    def one(x):
        return _arrange(x, layout.names, layout.shape, full=False) if isinstance(x, NamedArray) else x

    return jax.tree_util.tree_map(one, tree, is_leaf=is_named)


def consume(name, likelihood, inputs, obs):
    """The observed site of a likelihood whose inputs hold a marginalized value."""
    from .modeling import _arrange, _coerce_obs, _factor_site, _meta, _plates, _record, _to_plates

    records = stand_ins((likelihood, inputs))
    if len(records) > 1:
        raise NotImplementedError(
            f"{name}: uses {len(records)} marginalized values; an observed site can integrate "
            "out one value in this version"
        )
    record = records[0]
    if obs is None:
        raise TypeError(
            f"{name}: uses the marginalized value {record.name!r}, so it must be an observed "
            "site (pass obs=)"
        )
    if record.used_by is not None:
        raise NotImplementedError(
            f"{name}: the marginalized value {record.name!r} is already used by the site "
            f"{record.used_by!r}; a value can be used by one observed site in this version"
        )
    record.used_by = name

    rule = _pair_rule(record.prior, likelihood) if record.kind != "numpyro" else None
    path = family = None
    if rule is None:
        declared = getattr(likelihood, "conjugate_likelihood", None) or {}
        path = next((p for p in declared if _same_leaves(_at_path(inputs, p), record)), None)
        if path is None:
            rule_text = (f"no pair rule with {type(record.prior).__name__} and "
                         if record.kind != "numpyro" else "")
            raise TypeError(
                f"{name}: {type(likelihood).__name__} uses the marginalized value "
                f"{record.name!r} but has {rule_text}no conjugate_likelihood entry whose path "
                f"holds it (declared paths: {sorted(declared)})"
            )
        family = declared[path]()
        if record.kind != "numpyro":
            prior_family = getattr(record.prior, "conjugate_prior", None)
            if prior_family is None or not isinstance(family, prior_family):
                raise TypeError(
                    f"{name}: the prior of {record.name!r}, {type(record.prior).__name__}, "
                    f"declares conjugate_prior = {getattr(prior_family, '__name__', None)}, "
                    f"but {type(likelihood).__name__} declares {type(family).__name__} for "
                    f"{path!r}"
                )

    plates = _plates()
    data = _to_plates(likelihood._as_value(_coerce_obs(likelihood, obs)), plates)
    lik_inputs = _to_plates(inputs, plates)
    value_lay = record.layout
    extra = discover((data, lik_inputs)).drop(*[a for a in value_lay.names
                                                if a in discover((data, lik_inputs))])
    prior_part = record.inputs if record.kind == "conditional" else record.law
    _, unravel = ravel_pytree(jax.tree_util.tree_map(lambda t: jnp.zeros(t.shape, t.dtype),
                                                     record.template))

    def element(p, d, i, key=None):
        if rule is not None:
            args = (record.prior, likelihood, d, p if record.kind == "conditional" else None, i)
            return rule.log_marginal(*args) if key is None else rule.draw(key, *args)
        if record.kind == "numpyro":
            low = family.from_numpyro(p.numpyro())
        elif record.kind == "conditional":
            low = record.prior.conjugate_prior_single(p)
        else:
            low = p.conjugate_prior_single()
        lik = _inner(map(lambda dd, ii: likelihood.conjugate_likelihood_single(path, dd, ii),
                         d, i), extra)
        if key is None:
            return family.log_marginal(low, lik)
        return unravel(jnp.reshape(family.draw(key, low, lik), (-1,)))

    log_m = _map_axes(element, value_lay, prior_part, data, lik_inputs)
    if extra.ndim:
        # Inside the plates of a shared value, count the integral once.
        vals = _arrange(log_m, value_lay.names, value_lay.shape) if value_lay.ndim \
            else jnp.asarray(log_m)
        full = jnp.zeros(vals.shape + extra.shape, vals.dtype)
        full = full.at[(...,) + (0,) * extra.ndim].set(vals)
        log_m = NamedArray(full, value_lay.names + extra.names)
    _factor_site(name, log_m, plates, {"is_auxiliary": True,
                                        **_meta(name, "marginal", None, None)})

    if _DRAWING.get():
        keys = keys_for(numpyro.prng_key(), value_lay)
        value = _map_axes(lambda p, d, i, k: element(p, d, i, k), value_lay,
                          prior_part, data, lik_inputs, keys)
        _record(record.name, value, record.out_type, record.names, record.sizes)
    return obs
