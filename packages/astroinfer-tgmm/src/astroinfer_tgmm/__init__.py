"""TGMM (truncated Gaussian mixture) representations for astroinfer catalogs.

    >>> from astroinfer import Catalog, RawSamples
    >>> from astroinfer_tgmm import TGMMConfig, TGMMFitter
    >>> catalog.register_representation("tgmm", TGMMFitter(TGMMConfig(columns=[...], K=8, limits={...})))
    >>> catalog.fit("tgmm")
    >>> catalog.dataproduct(representation="tgmm")
    >>> catalog.measure(representation="tgmm", target="likelihood")

``TruncatedGaussian`` and ``TruncatedGaussianOverlap`` (in ``truncated``) are the
truncated-Gaussian law and its closed-form overlap rule; inside
``MixtureOverlap`` the rule integrates one TGMM against another.

Importing this package does not start Julia; fitting or loading a fit does.
The ``tgmm`` kind is registered on import and advertised through the
``astroinfer.representations`` entry point, so ``Catalog.load`` finds it.
"""
from ._tgm import LOGTP_CUTOFF
from .config import DATAPRODUCT_FIELDS, TGMMConfig, TransformationSpec
from .fit import TGMMFit, TGMMNode, pad_components
from .fitter import TGMMFitError, TGMMFitter
from .truncated import TruncatedGaussian, TruncatedGaussianOverlap, truncated_gaussian_product

__all__ = [
    "DATAPRODUCT_FIELDS",
    "LOGTP_CUTOFF",
    "TGMMConfig",
    "TGMMFit",
    "TGMMFitError",
    "TGMMFitter",
    "TGMMNode",
    "TransformationSpec",
    "TruncatedGaussian",
    "TruncatedGaussianOverlap",
    "pad_components",
    "truncated_gaussian_product",
]
