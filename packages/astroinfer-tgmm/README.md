# astroinfer-tgmm

Truncated Gaussian mixture (TGMM) representations for `astroinfer` catalogs.
This is an extension package: `astroinfer` itself does not depend on
`truncatedgaussianmixtures` or Julia.

```python
from astroinfer import Catalog, RawSamples
from astroinfer_tgmm import TGMMConfig, TGMMFitter

catalog = Catalog(posteriors, raw=RawSamples(columns=["mass_1_source", "mass_ratio", "redshift"]))
catalog.register_representation("tgmm", TGMMFitter(TGMMConfig(
    columns=["mass_1_source", "mass_ratio", "redshift"], K=8, cov="full", block_structure=[0, 0, 1],
    limits={"mass_1_source": (2, 120), "mass_ratio": (0.05, 1), "redshift": (0, 1.5)},
    analytic_columns=["mass_1_source", "mass_ratio"], sampled_columns=["redshift"],
)))
catalog.fit("tgmm")                                   # missing or stale events only
catalog.fitter("tgmm").update_event_config("event_7", K=12)
catalog.fit("tgmm")                                   # refits just event_7
dp = catalog.dataproduct(representation="tgmm")       # components padded to max K (weight 0)
catalog.save("my_catalog")                            # incremental on re-save
catalog = Catalog.load("my_catalog")                  # finds 'tgmm' via the entry point
```

`astroinfer_tgmm.truncated` has the truncated-Gaussian law with independent coordinates and
its closed-form overlap, a core marginalization rule. `MixtureOverlap` lifts it to the overlap
of two mixtures, for example an event's TGMM against a population's spin mixture:

```python
import astroinfer as ai
import jax.numpy as jnp
from astroinfer_tgmm import TruncatedGaussian, TruncatedGaussianOverlap

box = dict(lower=jnp.array([-1.0, 0.0]), upper=jnp.array([1.0, 1.0]))
event = ai.mixture(TruncatedGaussian(ai.NamedArray(jnp.array([[0.1, 0.3], [0.4, 0.6]]), ("component",)),
                                     jnp.array([0.2, 0.25]), **box), weights=jnp.array([0.6, 0.4]))
population = TruncatedGaussian(jnp.array([0.0, 0.2]), jnp.array([0.3, 0.3]), **box)
ai.log_overlap(event, population, rule=ai.MixtureOverlap(TruncatedGaussianOverlap()))
```

The overlap of correlated truncated Gaussians is not a product of one-dimensional box
probabilities, so the rule takes independent coordinates only.

Tests: `uv run pytest -m "not julia"` (fast) or `uv run pytest` (fits real TGMMs).
