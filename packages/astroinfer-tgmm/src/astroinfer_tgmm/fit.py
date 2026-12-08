"""One event's TGMM fit: the astroinfer ``Fit`` for the ``tgmm`` kind."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from astroinfer import DiscreteMeasure, NamedArray
from astroinfer.display import html_table, kv_table, section
from astroinfer.io import read_json, write_json
from astroinfer.representations import BaseFit, LoadContext, stack_products

from ._tgm import tgm
from .config import TGMMConfig
from .truncated import TruncatedGaussian


class TGMMNode(NamedTuple):
    """One point of a TGMM event measure (see ``TGMMFit.measure_single``).

    ``sampled`` is the value of the sampled columns at this point (a typed
    value), ``analytic`` the point's component as a ``TruncatedGaussian``
    over the analytic columns. Either is None when there are no such columns.
    """

    sampled: Any
    analytic: Any


def pad_components(product: Mapping[str, Any], K: int) -> dict[str, np.ndarray]:
    """Pad a TGMM data product (every array has a leading component axis) to ``K``.

    Padded components get ``weights = 0``; every other array copies the
    heaviest component, so kernels and samples stay finite and in the box.
    (Zero-filling would give sigma = 0, and 0 * NaN = NaN poisons the
    likelihood and its gradient.)
    """
    weights = np.asarray(product["weights"])
    k = weights.shape[0]
    if k > K:
        raise ValueError(f"cannot pad {k} components down to {K}")
    out = {}
    for key, value in product.items():
        arr = np.asarray(value)
        if arr.ndim == 0 or arr.shape[0] != k:
            raise ValueError(f"{key!r} has shape {arr.shape}; expected a leading component axis of {k}")
        out[key] = arr
    if k == K:
        return out
    j = int(np.argmax(weights))
    for key, arr in out.items():
        if key == "weights":
            fill = np.zeros((K - k,) + arr.shape[1:], dtype=arr.dtype)
        else:
            fill = np.repeat(arr[j:j + 1], K - k, axis=0)
        out[key] = np.concatenate([arr, fill], axis=0)
    return out


class TGMMFit(BaseFit):
    """A fitted ``tgm.TGMM`` with the config it was fit with.

    ``dataproduct`` arrays all have a leading component axis K:
    ``weights (K,)``, ``<col>_mu_kernel / _sigma_kernel / _rho_kernel (K,)``
    for analytic columns (in the fitted, image space), and for sampled
    columns ``<col> (K, N)`` plus the carried ``prior (K, N)``.
    """

    def __init__(self, gmm, config: TGMMConfig, *, fit_key: str, diagnostics: dict | None = None):
        self.gmm = gmm
        self.config = config
        self._fit_key = fit_key
        self.diagnostics = dict(diagnostics or {})
        self._cache: dict[tuple, dict] = {}

    def __repr__(self):
        return (f"TGMMFit(K={self.K}, columns={list(self.config.columns)}, "
                f"image_columns={self.image_columns}, seed={self.diagnostics.get('seed')})")

    @property
    def fit_key(self) -> str:
        return self._fit_key

    @property
    def K(self) -> int:
        return int(np.asarray(self.gmm.weights).shape[0])

    @property
    def image_columns(self) -> list[str]:
        return list(self.gmm.image_cols)

    @property
    def domain_columns(self) -> list[str]:
        return list(self.gmm.domain_cols)

    # ========================================================
    # RichDisplay
    # ========================================================

    def _display_title(self):
        return "TGMM fit"

    def _display_math(self):
        return (rf"p(x)\approx\sum_{{k=1}}^{{{self.K}}} w_k\,"
                r"\mathcal{N}_{[a,b]}\!\left(T(x)\mid\mu_k,\Sigma_k\right)")

    def _display_body(self, max_components: int = 20):
        diag = self.diagnostics
        summary = kv_table({
            "K": self.K,
            "columns": ", ".join(self.domain_columns),
            "fitted as": ", ".join(self.image_columns),
            "seed used": diag.get("seed"),
            "attempts": diag.get("attempts"),
            "converged": diag.get("converged"),
            "iterations": diag.get("n_iterations"),
            "mean log-likelihood": diag.get("final_average_loglikelihood"),
            "draws fit": diag.get("n_draws"),
            "fit time (s)": diag.get("fit_seconds"),
        })
        weights = np.asarray(self.gmm.weights)
        means = np.asarray(self.gmm.means)
        sigmas = np.asarray(self.gmm.std_deviations)
        order = np.argsort(-weights)[:max_components]
        rows = [[str(k + 1), f"{weights[k]:.3f}"]
                + [f"{means[k, j]:.3g} ± {sigmas[k, j]:.2g}" for j in range(means.shape[1])]
                for k in order]
        header = ["k", "weight"] + [f"<code>{c}</code>  μ ± σ" for c in self.image_columns]
        components = html_table(header, rows)
        if self.K > max_components:
            components += f"<div>... {self.K - max_components} lighter components</div>"
        box = kv_table({c: f"[{lo:g}, {hi:g}]" for c, lo, hi in
                        zip(self.image_columns, np.asarray(self.gmm.lower), np.asarray(self.gmm.upper))})
        failed = diag.get("failed_attempts") or []
        parts = [summary,
                 section("Components (by weight)", components, opened=True, count=self.K),
                 section("Truncation box", box)]
        if failed:
            parts.append(section("Rejected attempts", kv_table(
                {f"seed {f['seed']}": f["problems"] for f in failed}), count=len(failed)))
        parts.append(section("Config", self.config._repr_html_()))
        return "".join(parts)

    # ========================================================
    # Data product and sampling
    # ========================================================

    def dataproduct(
        self,
        *,
        N: int,
        seed: int,
        analytic_columns: Sequence[str] = (),
        sampled_columns: Sequence[str] = (),
    ) -> dict[str, np.ndarray]:
        key = (int(N), int(seed), tuple(analytic_columns), tuple(sampled_columns))
        if key not in self._cache:
            dp = self.gmm.data_product(analytic_columns=list(analytic_columns),
                                       sampled_columns=list(sampled_columns),
                                       N=int(N), seed=int(seed))
            self._cache[key] = {k: np.asarray(v) for k, v in dp.items()}
        return dict(self._cache[key])

    def sample(self, N: int = 1000, seed: int | None = None):
        """``N`` draws from the fit in the original columns (a DataFrame)."""
        return self.gmm.sample(N, seed=seed)

    # ========================================================
    # Mathematical export
    # ========================================================

    targets = ("posterior", "likelihood")

    def measure_single(self, source=None, *, target, N=None, seed=0, analytic_columns=None,
                       sampled_columns=None, sampled_type=None, analytic_type=None, axis="pe_node",
                       component_axis="component", evidence=False):
        r"""
        ONE event's fit as a ``DiscreteMeasure`` over ``component_axis`` and,
        with sampled columns, ``axis``. Its points are ``TGMMNode`` values.

        The fit approximates the posterior as

        .. math::

            p(a, s \mid d) \approx \sum_k w_k\, \mathcal{N}_{[l,u]}(a \mid m_k, \sigma_k)\,
            \frac{1}{N} \sum_i \delta(s - s_{ki}),

        with ``a`` the analytic columns (each component a ``TruncatedGaussian``
        with independent coordinates) and ``s`` the sampled columns
        (``N`` posterior draws assigned to component ``k``). A point ``(k, i)``
        carries ``sampled = s_{ki}`` and ``analytic`` = component ``k``, so the
        integrand does the integral over ``a``, usually with ``log_overlap``:

            log_integrate(lambda node: log_p(node.sampled)
                          + log_overlap(node.analytic, law(node.sampled), rule=...), over=mu)

        ``"posterior"`` weights the points by ``w_k / N``. ``"likelihood"``
        divides by the PE prior once, ``w_k / (N π(a, s_{ki}))``, which needs
        a PE prior that is constant in the analytic columns (checked on the
        posterior draws). As for the raw representation, the normalization
        is relative unless ``evidence=True``.

        The columns and ``N`` default to the fit's config. Every fitted
        column must be analytic or sampled. Analytic columns
        need their own covariance blocks (``cov="diag"``, or a
        ``block_structure`` label to themselves) and no transformation or
        quantile map, so that the kernels live in the posterior's
        coordinates. ``sampled_type`` is the parameter type of the sampled
        columns (by default the posterior's type); ``analytic_type``, if
        given, makes the kernels laws over that type instead of arrays over
        ``analytic_columns`` in order.
        """
        if target not in self.targets:
            return super().measure_single(source, target=target, N=N, seed=seed)
        cfg = self.config
        analytic = list(cfg.analytic_columns if analytic_columns is None else analytic_columns)
        sampled = list(cfg.sampled_columns if sampled_columns is None else sampled_columns)
        self._check_export(analytic, sampled)
        posterior = source
        if posterior is None and (target == "likelihood" or sampled_type is None and sampled):
            raise ValueError("measure_single needs the event's PosteriorData as its source")
        N = cfg.N if N is None else int(N)
        weights = np.asarray(self.gmm.weights, dtype=np.float64)
        with np.errstate(divide="ignore"):
            factors = [NamedArray(jnp.log(jnp.asarray(weights)), (component_axis,))]
        integ = (component_axis,)

        kernel = None
        if analytic:
            kernel = self._kernels(analytic, analytic_type, component_axis)

        values = None
        if sampled:
            point_type = sampled_type or posterior.parameter_type
            missing = [c for c in point_type.flat_field_specs() if c not in sampled]
            if missing:
                raise ValueError(
                    f"The sampled columns {sampled} do not cover {point_type.__name__} (missing "
                    f"{missing}); pass sampled_type= for the type the sampled columns describe"
                )
            dp = self.dataproduct(N=N, seed=seed, analytic_columns=analytic, sampled_columns=sampled)
            values = point_type.from_dict({c: jnp.asarray(dp[c]) for c in sampled},
                                          batch_axes=(component_axis, axis))
            integ = (component_axis, axis)
            if target == "likelihood":
                log_w = -np.log(N) - np.log(np.asarray(dp["prior"], dtype=np.float64))
            else:
                log_w = np.full(np.shape(dp["prior"]), -np.log(N))
            factors.append(NamedArray(jnp.asarray(log_w), integ))

        info = {"representation": "tgmm", "target": target, "columns": tuple(analytic + sampled),
                "analytic_columns": tuple(analytic), "normalization": "absolute"}
        if target == "likelihood":
            log_prior_a = self._constant_log_prior(posterior, analytic) if analytic else 0.0
            if not sampled:
                factors.append(jnp.asarray(-log_prior_a))
            log_z = posterior.metadata.get("log_evidence")
            if evidence:
                if log_z is None:
                    raise ValueError("evidence=True needs metadata['log_evidence'] in the posterior")
                factors.append(jnp.asarray(float(log_z)))
            else:
                info["normalization"] = "relative"
        mu = DiscreteMeasure(TGMMNode(values, kernel), tuple(factors), integ,
                             normalized=target == "posterior")
        mu.info = info
        return mu

    def _check_export(self, analytic, sampled):
        cfg = self.config
        if not analytic and not sampled:
            raise ValueError("Export at least one analytic or sampled column")
        both = set(analytic) & set(sampled)
        if both:
            raise ValueError(f"The columns {sorted(both)} are both analytic and sampled")
        unknown = [c for c in analytic + sampled if c not in cfg.columns]
        if unknown:
            raise ValueError(f"{unknown} are not fitted columns {list(cfg.columns)}")
        left = [c for c in cfg.columns if c not in analytic and c not in sampled]
        if left:
            raise ValueError(
                f"The fitted columns {left} are neither analytic nor sampled; a measure needs "
                "every fitted column (add them to sampled_columns)"
            )
        if not analytic:
            return
        if cfg.transformation is not None:
            raise ValueError(
                "Analytic columns need a fit without a transformation: the kernels would be "
                "in the transformed coordinates. Make these columns sampled instead"
            )
        quantiled = [c for c in analytic if c in cfg.quantiled_columns]
        if quantiled:
            raise ValueError(f"The analytic columns {quantiled} are quantile-mapped; make them sampled")
        if cfg.cov == "full":
            labels = dict(zip(cfg.columns, cfg.block_structure or (0,) * len(cfg.columns)))
            for a in analytic:
                shared = [c for c in cfg.columns if c != a and labels[c] == labels[a]]
                if shared:
                    raise ValueError(
                        f"The analytic column {a!r} shares a covariance block with {shared}; a "
                        "TruncatedGaussian kernel needs independent coordinates. Give it its own "
                        "label in block_structure, or fit with cov='diag'"
                    )

    def _kernels(self, analytic, analytic_type, component_axis):
        if analytic_type is not None:
            order = list(analytic_type.flat_field_specs())
            if sorted(order) != sorted(analytic):
                raise ValueError(
                    f"analytic_type {analytic_type.__name__} has the fields {order}, "
                    f"not the analytic columns {analytic}"
                )
            analytic = order
        idx = [self.domain_columns.index(c) for c in analytic]
        means = jnp.asarray(np.asarray(self.gmm.means, dtype=np.float64)[:, idx])
        scales = jnp.asarray(np.asarray(self.gmm.std_deviations, dtype=np.float64)[:, idx])
        lower = jnp.asarray(np.asarray(self.gmm.lower, dtype=np.float64)[idx])
        upper = jnp.asarray(np.asarray(self.gmm.upper, dtype=np.float64)[idx])
        if analytic_type is None:
            mean = NamedArray(means, (component_axis,))
        else:
            mean = analytic_type.from_dict({c: means[:, j] for j, c in enumerate(analytic)},
                                           batch_axes=(component_axis,))
        return TruncatedGaussian(mean, NamedArray(scales, (component_axis,)), lower, upper)

    @staticmethod
    def _constant_log_prior(posterior, analytic):
        prior = np.asarray(posterior.marginal_prior(analytic), dtype=np.float64)
        if not np.allclose(prior, prior.flat[0], rtol=1e-6, atol=0.0):
            raise ValueError(
                f"The PE prior of the analytic columns {analytic} varies across the posterior "
                "draws; dividing it out needs a prior that is constant in these columns. "
                "Make them sampled instead"
            )
        return float(np.log(prior.flat[0]))

    @classmethod
    def stack(cls, products):
        products = list(products)
        if not products:
            return {}
        K = max(np.asarray(p["weights"]).shape[0] for p in products)
        return stack_products([pad_components(p, K) for p in products])

    # ========================================================
    # Saving
    # ========================================================

    def save(self, directory: Path) -> None:
        self.gmm.save(str(directory / "gmm.h5"))
        write_json(directory / "tgmm.json", {
            "config": self.config.to_dict(),
            "fit_key": self._fit_key,
            "diagnostics": self.diagnostics,
        })

    @classmethod
    def load(cls, directory: Path, ctx: LoadContext) -> "TGMMFit":
        info = read_json(directory / "tgmm.json")
        gmm = tgm().TGMM.load(str(directory / "gmm.h5"))
        return cls(gmm, TGMMConfig.from_dict(info["config"]),
                   fit_key=info["fit_key"], diagnostics=info.get("diagnostics"))
