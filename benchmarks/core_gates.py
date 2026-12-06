"""Performance gates of the core specification (section 15.2).

    uv run python benchmarks/core_gates.py

prints, for each gate, the shapes, compile and execution times, stored sizes
and numerical errors, with the device, dtype and package versions. Peak
memory is the process's maximum resident set size after each gate.
"""
import platform
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

jax.config.update("jax_enable_x64", True)

import astroinfer_core as ac  # noqa: E402


def timed(fn, *args, repeats=5):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = jax.block_until_ready(fn(*args))
    return first, (time.perf_counter() - t0) / repeats, out


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if platform.system() == "Darwin" else r / 1e3


def gate1():
    @ac.parameter_dataclass
    class Mixed:
        a: float
        v: jax.Array = ac.parameter(index=("i",))
        M: jax.Array = ac.parameter(index=("i", "j"))

    n = 10_000
    p = Mixed(a=jnp.ones(n), v=jnp.ones((n, 3)), M=jnp.ones((n, 3, 3)), batch_axes=("e",))
    f_named = jax.jit(lambda q: ac.map(lambda x: x.a * x.v @ x.M @ x.v, q).sum())
    f_native = jax.jit(lambda a, v, M: jax.vmap(lambda a, v, M: a * v @ M @ v)(a, v, M).sum())
    c1, t1, r1 = timed(f_named, p)
    c2, t2, r2 = timed(f_native, p.a, p.v, p.M)
    traces = []
    g = jax.jit(lambda q: (traces.append(1), q.field("a").sum())[1])
    for k in range(3):
        g(Mixed(a=jnp.full(n, float(k)), v=jnp.ones((n, 3)), M=jnp.ones((n, 3, 3)), batch_axes=("e",)))
    return {"batch": n, "named map: compile+run s": c1, "named map: run s": t1,
            "native vmap: compile+run s": c2, "native vmap: run s": t2,
            "abs difference": float(abs(r1 - r2)), "compilations for 3 new objects": len(traces)}


def gate3():
    rng = np.random.default_rng(0)
    E, M, A, B = 50, 200, 16, 20
    log_r = ac.with_axes(rng.normal(size=(E, M, A)) * 300, ("event", "mass", "event_component"))
    log_O = ac.with_axes(rng.normal(size=(E, A, B)) * 300, ("event", "event_component", "population_component"))
    log_f = ac.with_axes(rng.normal(size=(M, B)) * 300, ("mass", "population_component"))
    staged = jax.jit(lambda a, b, c: ac.log_contract(a, b, c, over=("event_component", "population_component")))

    def dense(a, b, c):
        t = a.values[:, :, :, None] + b.values[:, None] + c.values[None, :, None]
        return jax.scipy.special.logsumexp(t, axis=(2, 3))

    c1, t1, r1 = timed(staged, log_r, log_O, log_f)
    c2, t2, r2 = timed(jax.jit(dense), log_r, log_O, log_f)
    return {"shapes (E, M, A, B)": (E, M, A, B), "log scale": "factors span ~1e3 in log",
            "staged: compile+run s": c1, "staged: run s": t1, "dense: compile+run s": c2,
            "dense: run s": t2,
            "max abs difference": float(jnp.max(jnp.abs(r1.transpose("event", "mass").values - r2))),
            "finite": bool(jnp.all(jnp.isfinite(r1.values)))}


def gate4():
    rng = np.random.default_rng(1)
    n, k = 4000, 15
    A = rng.normal(size=(n, k))
    y = A @ rng.normal(size=k) + 0.1 * rng.normal(size=n)
    cov = ac.DiagonalCovariance(jnp.full(n, 0.01))
    prior = ac.Gaussian(jnp.zeros(k), jnp.eye(k) * 2.0)

    def direct(A, y):
        return ac.GaussianFactor.from_observation(y, A, cov).marginalize(prior=prior).log_value

    def compressed(A, y):
        return ac.GaussianFactor.from_observation(y, A, cov).compress().marginalize(prior=prior).log_value

    c1, t1, r1 = timed(jax.jit(direct), A, y)
    c2, t2, r2 = timed(jax.jit(compressed), A, y)
    S = A @ (4.0 * np.eye(k)) @ A.T + 0.01 * np.eye(n)
    ref = jax.scipy.stats.multivariate_normal.logpdf(y, np.zeros(n), S)
    return {"observations": n, "coefficients": k, "direct: compile+run s": c1, "direct: run s": t1,
            "compressed: compile+run s": c2, "compressed: run s": t2,
            "direct relative error": float(abs(r1 - ref) / abs(ref)),
            "compressed relative error": float(abs(r2 - ref) / abs(ref))}


def gate5():
    n, r = 1_000_000, 8
    rng = np.random.default_rng(2)
    x = jnp.asarray(rng.normal(size=n))
    diag = ac.DiagonalCovariance(jnp.full(n, 2.0))
    low = ac.LowRankCovariance(jnp.full(n, 2.0), jnp.asarray(rng.normal(size=(n, r)) * 0.01))
    f_d = jax.jit(lambda c, v: jnp.sum(c.whiten(v) ** 2) + c.logdet())
    f_l = jax.jit(lambda c, v: jnp.sum(c.whiten(v) ** 2) + c.logdet())
    c1, t1, _ = timed(f_d, diag, x)
    c2, t2, _ = timed(f_l, low, x)
    return {"n": n, "rank": r, "diagonal: compile+run s": c1, "diagonal: run s": t1,
            "low rank: compile+run s": c2, "low rank: run s": t2}


def main():
    print(f"device: {jax.devices()[0]}, dtype: float64, jax {jax.__version__}, "
          f"numpyro {numpyro.__version__}, numpy {np.__version__}, python {platform.python_version()}")
    for name, gate in [("1 parameter batches", gate1), ("3 log contractions", gate3),
                       ("4 Gaussian elimination", gate4), ("5 large diagonal and low-rank noise", gate5)]:
        out = gate()
        print(f"\ngate {name}  (peak RSS {rss_mb():.0f} MB)")
        for k, v in out.items():
            print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
    print("\ngate 2 (compact quadrature) is a unit test: "
          "packages/astroinfer-core/tests/test_discretization.py::test_performance_gate_compact_quadrature")


if __name__ == "__main__":
    main()
