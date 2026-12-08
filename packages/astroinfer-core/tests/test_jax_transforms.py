import subprocess
import sys
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax import Array

import astroinfer_core as ac

jax.config.update("jax_enable_x64", True)


@ac.parameter_dataclass
class XY:
    x: float
    y: float


def law_at(m):
    """A typed law whose NumPyro parameters depend on m."""
    return XY.distribution(x=dist.Normal(m, 1.0), y=dist.Normal(2.0 * m, 0.5))


def test_laws_built_inside_map_and_jit():
    ms = ac.with_axes(jnp.array([0.0, 5.0, 10.0]), ("component",))
    batch = ac.map(law_at, ms)
    assert batch.batch_axes == ("component",)
    draws = batch.sample(key=0, N=2000)
    np.testing.assert_allclose(draws.field("x").mean("draw").values, [0.0, 5.0, 10.0], atol=0.1)
    v = XY(x=1.0, y=2.0)
    np.testing.assert_allclose(batch.logpdf(v).values, [law_at(m).logpdf(v) for m in (0.0, 5.0, 10.0)])
    traces = []

    @jax.jit
    def lp(d):
        traces.append(1)
        return d.logpdf(v)

    for m in (0.0, 1.0, 2.0):
        lp(law_at(jnp.asarray(m)))
    assert len(traces) == 1


def test_grad_through_sampling_transport_and_logpdf():
    def f(m):
        mu = ac.discretize(law_at(m), rule=ac.Sobol(256), key=0)
        return ac.integrate(lambda p: p.x * p.y, over=mu)

    eps = 1e-6
    np.testing.assert_allclose(jax.grad(f)(0.3), (f(0.3 + eps) - f(0.3 - eps)) / (2 * eps), rtol=1e-6)
    g = jax.grad(lambda m: law_at(m).logpdf(XY(x=1.0, y=1.0)))(0.5)
    assert np.isfinite(g)


def test_no_recompile_for_new_samples():
    law = law_at(jnp.asarray(1.0))
    traces = []

    @jax.jit
    def mean(mu):
        traces.append(1)
        return mu.integrate(lambda p: p.x)

    for k in range(3):
        mean(ac.discretize(law, rule=ac.MonteCarlo(100), key=k))
    assert len(traces) == 1


def test_vmap_of_core_calls():
    out = jax.vmap(lambda m: law_at(m).logpdf(XY(x=0.0, y=0.0)))(jnp.arange(3.0))
    assert out.shape == (3,)


def test_import_isolation():
    code = ("import sys, astroinfer_core; bad = [m for m in ('astroinfer', 'astropy', 'gravpop', "
            "'pandas', 'matplotlib', 'h5py', 'juliacall') if m in sys.modules]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_x64_not_enabled_on_import():
    code = "import jax, astroinfer_core; print(jax.config.jax_enable_x64)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_jacrev_of_a_measure_and_integer_parameters():
    @ac.parameter_dataclass
    class Alpha:
        a: float

    def measure(p):
        law = XY.distribution(x=dist.DoublyTruncatedPowerLaw(alpha=2.0 * p.a, low=10.0, high=100),
                              y=dist.Uniform(0.0, 1))
        return ac.discretize(law, rule=ac.MonteCarlo(50), key=0)

    jac = jax.jacrev(measure)(Alpha(a=0.5))           # a measure of Alphas
    assert jac.points.x.a.shape == (50,)
    g = jax.grad(lambda p: measure(p).integrate(lambda v: v.x))(Alpha(a=0.5))
    eps = 1e-5
    fd = (measure(Alpha(a=0.5 + eps)).integrate(lambda v: v.x)
          - measure(Alpha(a=0.5 - eps)).integrate(lambda v: v.x)) / (2 * eps)
    np.testing.assert_allclose(g.a, fd, rtol=1e-5)
