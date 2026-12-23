"""ADMM x-update backend benchmark: sparse Cholesky (CHOLMOD) vs sparse LU (SuperLU), plus CVXPY.

    python -m scripts.backend_benchmark [--runs 5] [--causal]

Same four batches as Table 6 (experiments.convergence.build_batch: lawn_u0.0, seed 0, hw noise, MC draw 0,
stages 1/2 x 1 m/2 m). Median of --runs runs per backend. With --causal, also the wall time of the causal
(real-time) stage-2 estimator over the whole mission (one MC draw), as in experiments.study_extras.
Set OMP/OPENBLAS/MKL_NUM_THREADS=1 before running (the script refuses otherwise).
Writes results/validation/backend_benchmark.md.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from importlib import metadata

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from estimation import wls
from experiments.convergence import LABEL, OUT, build_batch, cvxpy_compare
from experiments.study import OPT

_auto = wls.factor_spd


def use_backend(name):
    """Force the factorization used by wls.solve_soc_admm."""
    def superlu(K):
        return spla.factorized(sp.csc_matrix(K)), "superlu"
    wls.factor_spd = superlu if name == "superlu" else _auto


def admm_once(A, b, F, n, L, anchor):
    D, _ = wls.segment_operator(F, n, np.asarray(anchor, float))
    m = D.shape[0]
    G = sp.hstack([D, sp.csr_matrix((m, A.shape[1] - m))]).tocsr()
    AtA = (A.T @ A).tocsc()
    rho = 0.2 * float(np.median(AtA.diagonal()[:m]))
    K = 2.0 * AtA + rho * (G.T @ G)
    t0 = time.perf_counter()
    _, backend = wls.factor_spd(K)
    t_fact = time.perf_counter() - t0
    info = {}
    t0 = time.perf_counter()
    x = wls.solve_soc_admm(A, b, F, n, L, anchor, info=info)   # factorization + QP warm start + iterations
    t_tot = time.perf_counter() - t0
    assert info["backend"] == backend
    return dict(fact=t_fact, total=t_tot, iters=info["iters"], backend=backend, x=x)


def cpu_name():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--causal", action="store_true")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(v) != "1":
            sys.exit(f"set {v}=1 (one thread)")
    if wls.factor_spd(sp.eye(3, format="csc"))[1] != "cholmod":
        sys.exit("scikit-sparse (CHOLMOD) is not available in this environment")

    rows = []
    for st, spc in OPT:
        A, b, F, n, L, anchor = build_batch("lawn_u0.0", 0, st, spc)
        r = dict(variant=f"{LABEL[st]}, {spc} m", n_var=A.shape[1])
        xs = {}
        for be in ("cholmod", "superlu"):
            use_backend(be)
            admm_once(A, b, F, n, L, anchor)                              # warm-up
            runs = [admm_once(A, b, F, n, L, anchor) for _ in range(a.runs)]
            assert all(q["backend"] == be for q in runs)
            r[be] = dict(fact=np.median([q["fact"] for q in runs]), total=np.median([q["total"] for q in runs]),
                         iters=sorted({q["iters"] for q in runs}))
            xs[be] = runs[0]["x"]
        use_backend("cholmod")
        cv = [cvxpy_compare(A, b, F, n, L, anchor) for _ in range(a.runs)]
        r["cvx"] = dict(wall=np.median([c["wall"] for c in cv]), solver=cv[0]["solver"], iters=cv[0]["iters"])
        r["dx_backends"] = float(np.abs(xs["cholmod"] - xs["superlu"]).max())
        r["dx_cvx"] = float(np.abs(xs["cholmod"] - cv[0]["x"]).max())
        rows.append(r)
        print(r["variant"], {k: r[k] for k in ("cholmod", "superlu", "cvx", "dx_backends", "dx_cvx")}, flush=True)

    causal = []
    if a.causal:
        from drupt.compare import _prep
        from estimation.noise import PRESETS, TIMING
        from experiments.measurements import measure
        from experiments.study import errors, log_path
        from experiments.study_extras import optimize_causal
        full, run, rdr, rf = _prep(log_path("lawn_u0.0", 0))
        port = np.asarray(full.config["rov"]["tether_port"], float)
        m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([0, 0]), rf, TIMING["hw"])
        for spc in (1, 2):
            c = dict(variant=f"Stage 2, {spc} m")
            for be in ("cholmod", "superlu"):
                use_backend(be)
                t0 = time.perf_counter()
                p = optimize_causal(run, m, port, "stage2", spc, 1.0)
                c[be] = dict(wall=time.perf_counter() - t0, rmse=errors(run, p)[0])
                print(c["variant"], be, c[be], flush=True)
            use_backend("cholmod")
            causal.append(c)

    v = lambda p: metadata.version(p)
    L_ = ["# ADMM x-update backend benchmark: sparse Cholesky (CHOLMOD) vs sparse LU (SuperLU)", "",
          "Batches: the four of Table 6 (lawnmower, calm water, seed 0, hw noise, MC draw 0, one full-length batch).",
          f"Median of {a.runs} runs after one warm-up, one thread (OMP/OPENBLAS/MKL_NUM_THREADS=1). "
          "Times in seconds. Produced by `python -m scripts.backend_benchmark --causal`.", "",
          "## Environment", "",
          f"- Python {platform.python_version()} (conda-forge), numpy {v('numpy')}, scipy {v('scipy')}, "
          f"cvxpy {v('cvxpy')}, clarabel {v('clarabel')}, scikit-sparse {v('scikit-sparse')} "
          f"(SuiteSparse/CHOLMOD from conda-forge), BLAS: OpenBLAS (conda-forge libblas)",
          f"- CPU: {cpu_name()}, {platform.system()} {platform.release()}",
          "- **This environment differs from the one that produced the 90-simulation results** "
          "(pip-installed Python 3.11 venv, see `configs/environment.json`). All times below (both backends "
          "and CVXPY) come from this one environment; do not compare them with times from the other one.", "",
          "## Per batch (Table 6)", "",
          "| Variant | variables | backend | factorization | ADMM total | iterations | CVXPY (Clarabel) | "
          "speed-up vs CVXPY | max \\|x_chol − x_LU\\| [m] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for be in ("cholmod", "superlu"):
            q = r[be]
            L_.append(f"| {r['variant']} | {r['n_var']} | {be} | {q['fact']:.4f} | {q['total']:.3f} | "
                      f"{', '.join(map(str, q['iters']))} | {r['cvx']['wall']:.2f} | "
                      f"{r['cvx']['wall'] / q['total']:.1f}× | {r['dx_backends']:.1e} |")
    L_ += ["", "ADMM total = one call of `wls.solve_soc_admm` (factorization + QP warm start + iterations). "
           "Factorization = the K factorization alone. Speed-up = CVXPY time / ADMM total.", "",
           "Table 6 row \"Time ADMM / CVXPY (s)\" (CHOLMOD):", "",
           "| | " + " | ".join(r["variant"] for r in rows) + " |", "|---|" + "---|" * len(rows),
           "| Time ADMM / CVXPY (s) | " + " | ".join(f"{r['cholmod']['total']:.2f} / {r['cvx']['wall']:.2f}"
                                                  for r in rows) + " |"]
    if causal:
        L_ += ["", "## Causal (real-time) estimator, whole mission", "",
               "lawnmower, calm water, seed 0, one Monte-Carlo draw (MC 0), stage 2 re-solved every 1 s on the "
               "window ending now (`experiments.study_extras.optimize_causal`). Single run per backend. "
               "The full 90-simulation study was not re-run.", "",
               "| Variant | backend | wall time [s] | horizontal RMSE [m] |", "|---|---|---|---|"]
        for c in causal:
            for be in ("cholmod", "superlu"):
                L_.append(f"| {c['variant']} | {be} | {c[be]['wall']:.1f} | {c[be]['rmse']:.4f} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "backend_benchmark.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("wrote", OUT / "backend_benchmark.md")


if __name__ == "__main__":
    main()
