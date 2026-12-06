# Core performance gates

Output of `uv run python benchmarks/core_gates.py` on 2026-12-06 (CPU, float64). The peak
memory of gate 4 includes the dense 4000 x 4000 reference covariance built by the script, not
by the library. On these shapes the staged log contraction is slower than the dense one
(1.1 ms against 0.7 ms) and agrees with it to 2e-13; staging pays off when the dense
tensor does not fit in memory.

```text
device: cpu:0, dtype: float64, jax 0.12.0.1, numpyro 0.22.0, numpy 2.5.4, python 3.12.11

gate 1 parameter batches  (peak RSS 219 MB)
  batch: 10000
  named map: compile+run s: 0.01617
  named map: run s: 8.96e-05
  native vmap: compile+run s: 0.01352
  native vmap: run s: 6.98e-05
  abs difference: 0
  compilations for 3 new objects: 1

gate 3 log contractions  (peak RSS 282 MB)
  shapes (E, M, A, B): (50, 200, 16, 20)
  log scale: factors span ~1e3 in log
  staged: compile+run s: 0.04107
  staged: run s: 0.001171
  dense: compile+run s: 0.03187
  dense: run s: 0.0007859
  max abs difference: 2.274e-13
  finite: True

gate 4 Gaussian elimination  (peak RSS 1093 MB)
  observations: 4000
  coefficients: 15
  direct: compile+run s: 0.07598
  direct: run s: 0.0005195
  compressed: compile+run s: 0.07174
  compressed: run s: 0.0004754
  direct relative error: 1.638e-13
  compressed relative error: 1.64e-13

gate 5 large diagonal and low-rank noise  (peak RSS 1313 MB)
  n: 1000000
  rank: 8
  diagonal: compile+run s: 0.01007
  diagonal: run s: 0.0003236
  low rank: compile+run s: 0.04832
  low rank: run s: 0.005469

gate 2 (compact quadrature) is a unit test: packages/astroinfer-core/tests/test_discretization.py::test_performance_gate_compact_quadrature
```
