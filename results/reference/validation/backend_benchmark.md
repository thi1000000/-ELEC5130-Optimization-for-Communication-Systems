# ADMM x-update backend benchmark: sparse Cholesky (CHOLMOD) vs sparse LU (SuperLU)

Batches: the four of Table 6 (lawnmower, calm water, seed 0, hw noise, MC draw 0, one full-length batch).
Median of 5 runs after one warm-up, one thread (OMP/OPENBLAS/MKL_NUM_THREADS=1). Times in seconds. Produced by `python -m scripts.backend_benchmark --causal`.

## Environment

- Python 3.11.18 (conda-forge), numpy 2.4.6, scipy 1.17.1, cvxpy 1.9.3, clarabel 0.11.1, scikit-sparse 0.5.1 (SuiteSparse/CHOLMOD from conda-forge), BLAS: OpenBLAS (conda-forge libblas)
- CPU: Intel(R) Core(TM) Ultra 9 275HX, Windows 10
- **This environment differs from the one that produced the 90-simulation results** (pip-installed Python 3.11 venv, see `configs/environment.json`). All times below (both backends and CVXPY) come from this one environment; do not compare them with times from the other one.

## Per batch (Table 6)

| Variant | variables | backend | factorization | ADMM total | iterations | CVXPY (Clarabel) | speed-up vs CVXPY | max \|x_chol − x_LU\| [m] |
|---|---|---|---|---|---|---|---|---|
| Stage 1, 1 m | 2250 | cholmod | 0.0002 | 0.019 | 239 | 0.03 | 1.5× | 1.8e-14 |
| Stage 1, 1 m | 2250 | superlu | 0.0007 | 0.025 | 239 | 0.03 | 1.1× | 1.8e-14 |
| Stage 1, 2 m | 1200 | cholmod | 0.0001 | 0.010 | 204 | 0.01 | 1.4× | 2.0e-14 |
| Stage 1, 2 m | 1200 | superlu | 0.0004 | 0.016 | 204 | 0.01 | 1.0× | 2.0e-14 |
| Stage 2, 1 m | 13509 | cholmod | 0.0066 | 0.125 | 208 | 5.24 | 42.1× | 8.6e-13 |
| Stage 2, 1 m | 13509 | superlu | 0.0227 | 0.230 | 208 | 5.24 | 22.8× | 8.6e-13 |
| Stage 2, 2 m | 7209 | cholmod | 0.0025 | 0.084 | 345 | 0.33 | 3.9× | 3.4e-12 |
| Stage 2, 2 m | 7209 | superlu | 0.0093 | 0.139 | 345 | 0.33 | 2.4× | 3.4e-12 |

ADMM total = one call of `wls.solve_soc_admm` (factorization + QP warm start + iterations). Factorization = the K factorization alone. Speed-up = CVXPY time / ADMM total.

Table 6 row "Time ADMM / CVXPY (s)" (CHOLMOD):

| | Stage 1, 1 m | Stage 1, 2 m | Stage 2, 1 m | Stage 2, 2 m |
|---|---|---|---|---|
| Time ADMM / CVXPY (s) | 0.02 / 0.03 | 0.01 / 0.01 | 0.12 / 5.24 | 0.08 / 0.33 |

## Causal (real-time) estimator, whole mission

lawnmower, calm water, seed 0, one Monte-Carlo draw (MC 0), stage 2 re-solved every 1 s on the window ending now (`experiments.study_extras.optimize_causal`). Single run per backend. The full 90-simulation study was not re-run.

| Variant | backend | wall time [s] | horizontal RMSE [m] |
|---|---|---|---|
| Stage 2, 1 m | cholmod | 53.5 | 0.3295 |
| Stage 2, 1 m | superlu | 101.4 | 0.3295 |
| Stage 2, 2 m | cholmod | 35.4 | 1.2319 |
| Stage 2, 2 m | superlu | 45.9 | 1.2319 |
