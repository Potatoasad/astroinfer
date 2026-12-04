"""Integration against measures: the one numerical operation.

    integrate(f, over=mu)          sum_i w_i f(x_i)
    log_integrate(g, over=mu)      log sum_i w_i exp(g(x_i))

A continuous distribution is first discretized by an explicit ``rule``; a
discrete measure is used as it is. Integration reduces the measure's
integration axes and keeps every external axis (``event``, ``hyper``).
"""
from .measure import DiscreteMeasure
from .rules import DiscretizationRule, discretize, numerical_product


def _discrete(over, rule, key):
    from ..distributions.algebra import ProductMeasure

    if isinstance(over, DiscreteMeasure):
        if rule is not None:
            raise TypeError(
                "The measure is already discrete; integrate over its points "
                "without a rule (it is not resampled)"
            )
        return over
    if rule is None:
        raise TypeError(
            f"Integrating over {over._display_title()} needs rule=...; no "
            "numerical rule is chosen for a continuous measure silently"
        )
    if not isinstance(rule, DiscretizationRule):
        raise TypeError(f"rule must be a DiscretizationRule, got {type(rule).__name__}")
    if isinstance(over, ProductMeasure) and isinstance(over.outer, DiscreteMeasure):
        return numerical_product(over, rule, key)
    return discretize(over, rule=rule, key=key)


def integrate(f=None, *, values=None, over, rule=None, key=None):
    """
    Given ONE function evaluated on ONE physical value at a time, and ONE
    integration measure, compute the integral sum_i w_i f(x_i).

    Give exactly one of ``f`` and ``values`` (already evaluated, aligned with
    the measure's points by name). ``over`` is a ``DiscreteMeasure``, or a
    distribution together with a ``rule`` (and ``key`` for a random rule).
    The integrand may return a scalar, an array or a pytree of them. The
    result keeps the measure's external axes.
    """
    return _discrete(over, rule, key).integrate(f, values=values)


def log_integrate(log_f=None, *, log_values=None, over, rule=None, key=None):
    """
    Given ONE scalar log integrand and ONE integration measure, return
    log integral exp(g(x)) mu(dx), computed stably.

    This is not the integral of the log; for that use ``integrate(log_f, ...)``.
    ``rule`` may also be a marginalization rule, which receives the integrand.
    """
    from .marginal import MarginalizationRule, marginalize

    if isinstance(rule, MarginalizationRule):
        if log_values is not None:
            raise TypeError("A marginalization rule needs the log integrand as a function")
        return marginalize(log_f, over=over, rule=rule).log_integral
    return _discrete(over, rule, key).log_integrate(log_f, log_values=log_values)
