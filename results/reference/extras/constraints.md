# Inextensibility constraints ||p_j - p_(j-1)|| <= L_j (SOCP)

All 30 free-cable logs, Monte-Carlo draw 0. QP = same problem without the cones.

| Variant | QP: segments stretched (>1 mm) | QP: max stretch [m] | QP: batches needing CVXPY | SOCP: active cones | SOCP: max violation [m] | RMSE QP [m] | RMSE SOCP [m] | change |
|---|---|---|---|---|---|---|---|---|
| Optimize stage 1, 1 m | 28.8 % | 0.084 | 733/733 (100 %) | 32.6 % | 6.4e-09 | 0.288 | 0.276 | -4.1 % |
| Optimize stage 1, 2 m | 22.4 % | 0.283 | 732/733 (100 %) | 22.5 % | 2.2e-07 | 0.697 | 0.681 | -2.2 % |
| Optimize stage 2, 1 m | 39.2 % | 0.692 | 135/135 (100 %) | 33.2 % | 8.9e-09 | 0.237 | 0.224 | -5.8 % |
| Optimize stage 2, 2 m | 35.2 % | 1.122 | 135/135 (100 %) | 28.0 % | 3.3e-08 | 0.569 | 0.568 | -0.2 % |

Per condition, RMSE QP -> SOCP [m]:

| Variant | lawn_u0.0 | lawn_u0.1 | lawn_u0.2 | f8_u0.0 | f8_u0.1 | f8_u0.2 |
|---|---|---|---|---|---|---|
| Optimize stage 1, 1 m | 0.487 → 0.483 | 0.168 → 0.161 | 0.208 → 0.188 | 0.415 → 0.414 | 0.223 → 0.211 | 0.227 → 0.200 |
| Optimize stage 1, 2 m | 1.373 → 1.371 | 0.362 → 0.351 | 0.391 → 0.363 | 1.181 → 1.181 | 0.440 → 0.422 | 0.435 → 0.398 |
| Optimize stage 2, 1 m | 0.397 → 0.356 | 0.160 → 0.158 | 0.152 → 0.147 | 0.335 → 0.310 | 0.224 → 0.222 | 0.157 → 0.149 |
| Optimize stage 2, 2 m | 1.257 → 1.222 | 0.318 → 0.311 | 0.297 → 0.288 | 0.864 → 0.925 | 0.372 → 0.364 | 0.309 → 0.298 |

# Problem size and solve time per batch

| Variant | batch [s] | variables | weighted residual rows | nnz(A) | SOC cones | QP sparse solve [ms] | SOCP CVXPY [ms] |
|---|---|---|---|---|---|---|---|
| Optimize stage 1, 1 m | 10 | 2250 | 3147 | 5394 | 750 | 0.9 | 29 |
| Optimize stage 1, 2 m | 10 | 1200 | 1747 | 2944 | 400 | 0.5 | 17 |
| Optimize stage 2, 1 m | 60 | 13509 | 44013 | 108633 | 4500 | 28.6 | 5480 |
| Optimize stage 2, 2 m | 60 | 7209 | 23055 | 56259 | 2400 | 12.4 | 403 |

Medians over all batches (full-length batches dominate). Times on the laptop used for the study (QP: scipy spsolve on A^T A; SOCP: CVXPY default solver), single process.
