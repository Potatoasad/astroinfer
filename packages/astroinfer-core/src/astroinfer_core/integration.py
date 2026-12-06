"""
Integration of functions against measures and laws.

For a discrete measure with points x_i and weights w_i:

    I = Σ_i w_i f(x_i),        log I = logsumexp_i(log w_i + log f(x_i))

A law needs an explicit rule: a discretization rule, or (for log integrals)
an analytic marginalization rule.
"""
from __future__ import annotations

from ._contract import contract, log_contract
from .marginalization import MarginalizationRule, _map_rule


def _measure(over, rule, key):
    from .discretization import DiscretizationRule, discretize
    from .distributions import as_distribution
    from .measures import DiscreteMeasure

    if isinstance(over, DiscreteMeasure):
        if rule is not None:
            raise TypeError("A discrete measure is already discretized; pass no rule")
        return over
    law = as_distribution(over)
    if not isinstance(rule, DiscretizationRule):
        raise TypeError("Integrating over a law needs rule= (a discretization rule)")
    return discretize(law, rule=rule, key=key)


def integrate(fn, *, over, rule=None, key=None):
    """``Σ_i w_i fn(x_i)``; ``fn`` takes ONE point. On a normalized measure
    this is an expectation."""
    return _measure(over, rule, key).integrate(fn)


def log_integrate(log_fn, *, over, rule=None, key=None):
    """``log ∫ exp(log_fn(x)) μ(dx)`` for each batch element of ``over``."""
    if isinstance(rule, MarginalizationRule):
        from .distributions import as_distribution

        return _map_rule("log_integral_single", rule, log_fn, as_distribution(over), key)
    return _measure(over, rule, key).log_integrate(log_fn)


__all__ = ["integrate", "log_integrate", "contract", "log_contract"]
