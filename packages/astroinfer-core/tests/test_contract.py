import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import astroinfer_core as ac
from astroinfer_core.axes import AxisError

jax.config.update("jax_enable_x64", True)


def _factors(seed=0):
    rng = np.random.default_rng(seed)
    log_r = ac.with_axes(rng.normal(size=(5, 7, 3)), ("event", "mass", "event_component"))
    log_O = ac.with_axes(rng.normal(size=(5, 3, 4)), ("event", "event_component", "population_component"))
    log_f = ac.with_axes(rng.normal(size=(7, 4)), ("mass", "population_component"))
    return log_r, log_O, log_f


def _dense(log_r, log_O, log_f):
    t = (log_r.values[:, :, :, None] + log_O.values[:, None, :, :] + log_f.values[None, :, None, :])
    return jax.scipy.special.logsumexp(t, axis=(2, 3))


def test_log_contract_matches_dense_for_any_order():
    fs = _factors()
    ref = _dense(*fs)
    for perm in itertools.permutations(fs):
        out = ac.log_contract(*perm, over=("event_component", "population_component"))
        assert set(out.axes) == {"event", "mass"}
        np.testing.assert_allclose(out.transpose("event", "mass").values, ref, rtol=1e-12)


def test_contract_matches_einsum():
    rng = np.random.default_rng(1)
    a = ac.with_axes(rng.normal(size=(3, 4)), ("i", "j"))
    b = ac.with_axes(rng.normal(size=(4, 5)), ("j", "k"))
    c = ac.with_axes(rng.normal(size=(5,)), ("k",))
    out = ac.contract(a, b, c, over=("j", "k"))
    np.testing.assert_allclose(out.values, np.einsum("ij,jk,k->i", a.values, b.values, c.values))
    np.testing.assert_allclose(ac.contract(a, b, over=()).values,
                               a.values[:, :, None] * b.values[None])


def test_log_contract_disjoint_peaks_is_stable():
    x = jnp.linspace(-1, 1, 201)
    a = ac.with_axes(-((x + 0.9) ** 2) * 2000.0, ("x",))
    b = ac.with_axes(-((x - 0.9) ** 2) * 2000.0, ("x",))
    out = ac.log_contract(a, b, over="x")
    ref = jax.scipy.special.logsumexp(a.values + b.values)
    assert np.isfinite(out) and np.isclose(out, ref)


def test_log_contract_all_zero_slices():
    a = ac.with_axes(jnp.full((2, 3), -jnp.inf).at[0, 1].set(0.0), ("e", "x"))
    out = ac.log_contract(a, over="x")
    assert out.values[1] == -jnp.inf and np.isclose(out.values[0], 0.0)
    g = jax.grad(lambda s: ac.log_contract(ac.with_axes(a.values + s, ("e", "x")), over="x").values[0])(0.0)
    assert np.isfinite(g)
    g1 = jax.grad(lambda s: ac.log_contract(ac.with_axes(jnp.full(3, -jnp.inf) + s, ("x",)), over="x"))(0.0)
    assert g1 == 0.0


def test_contract_errors():
    a = ac.with_axes(jnp.ones(3), ("x",))
    with pytest.raises(AxisError, match="no factor"):
        ac.contract(a, over="y")
    with pytest.raises(AxisError, match="core shape"):
        ac.contract(ac.with_axes(jnp.ones((3, 2)), ("x",)), over="x")
    with pytest.raises(ValueError):
        ac.contract(over="x")
