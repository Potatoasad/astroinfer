"""GWMockCat-style mock gravitational-wave catalogs (Farah et al. 2023, App. A).

    GWParams, GWMockCatData     typed theta and d
    GWMockCatMeasurement        L(d | theta): SNR, chirp mass, eta, projection factor, chi_eff, chi_p
    ToyOptimalSNR               the toy optimal-SNR model the measurement uses by default
    pe_priors                   PE priors flat in detector-frame masses, and uniform in comoving
                                volume (pe_prior_comoving) or luminosity distance (pe_prior_luminosity)

The measurement module (which needs ``astroinfer.MeasurementProcess``) is
imported when one of its names is first used.
"""
from . import pe_priors
from .snr import ToyOptimalSNR

__all__ = ["GWMockCatData", "GWMockCatMeasurement", "GWParams", "ToyOptimalSNR", "pe_priors"]

_MEASUREMENT_NAMES = ("GWMockCatData", "GWMockCatMeasurement", "GWParams")


def __getattr__(name):
    if name in _MEASUREMENT_NAMES:
        from . import measurement

        return getattr(measurement, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
