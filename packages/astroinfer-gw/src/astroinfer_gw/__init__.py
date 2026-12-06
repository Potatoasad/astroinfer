"""Gravitational-wave models for astroinfer.

    gwmockcat   GWMockCat-style mock catalogs: GWParams, GWMockCatData, GWMockCatMeasurement,
                ToyOptimalSNR, pe_priors
    physics     mass and spin conversions, d_L(z), projection factor
    populations distributions for GW populations: PowerLaw, PowerLawRedshift,
                ProjectionFactor (NumPyro), and PairedPopulation (a core law)

Submodules are imported on first use, so ``astroinfer_gw.populations`` does
not import the measurement process or gravpop.
"""
import importlib

__all__ = ["gwmockcat", "physics", "populations"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
