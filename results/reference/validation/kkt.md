# Solver validation (lawn_u0.0, seed 0, hw noise, one full-length batch)

ADMM x-update factorization backend: **cholmod** (sparse Cholesky, CHOLMOD), once per batch.

| Variant | variables | cones | active | ADMM iters | ADMM time [s] | f* | relative duality gap | max violation [m] | Σλ·\|g\| / f* | stationarity (rel.) | max λ on inactive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 1, 1 m | 2250 | 750 | 280 | 239 | 0.03 | 472.3 | -3.2e-07 | 1.1e-06 | 4.6e-07 | 1.4e-10 | 0.0e+00 |
| Stage 1, 2 m | 1200 | 400 | 138 | 204 | 0.02 | 7021 | -8.4e-09 | 1.2e-06 | 2.4e-08 | 1.3e-10 | 0.0e+00 |
| Stage 2, 1 m | 13509 | 4500 | 1777 | 208 | 0.14 | 4.575e+05 | -6.6e-09 | 1.1e-06 | 1.1e-07 | 7.9e-09 | 8.0e-13 |
| Stage 2, 2 m | 7209 | 2400 | 771 | 345 | 0.12 | 8.362e+05 | 5.4e-09 | 1.6e-07 | 6.0e-09 | 2.6e-07 | 1.4e-12 |

| Variant | CVXPY solver | status | iters | time [s] | (f_ADMM − f_CVXPY)/f | max \|λ_ADMM − λ_CVXPY\| | max \|x_ADMM − x_CVXPY\| [m] |
|---|---|---|---|---|---|---|---|
| Stage 1, 1 m | CLARABEL | optimal | 11 | 0.04 | -3.2e-07 | 1.2e-02 | 7.5e-06 |
| Stage 1, 2 m | CLARABEL | optimal | 10 | 0.02 | -9.2e-09 | 2.5e-02 | 5.6e-05 |
| Stage 2, 1 m | CLARABEL | optimal | 16 | 5.35 | -9.3e-09 | 9.0e-01 | 1.0e-05 |
| Stage 2, 2 m | CLARABEL | optimal | 15 | 0.52 | 4.8e-09 | 8.0e-01 | 4.2e-05 |

Slater: a configuration with every segment strictly shorter than L_i is strictly feasible, so strong duality holds and KKT is necessary and sufficient; f(x) − g(ν) ≥ 0 bounds the suboptimality. A slightly negative gap means x violates the cones by an amount of the order of the ADMM tolerance (1e-6 m), i.e. gap = 0 to solver accuracy.