"""Solver validation of the SOCP: ADMM convergence + KKT / duality-gap check.

    python -m experiments.convergence                       # default: lawnmower calm, seed 0, all 4 variants
    python -m experiments.convergence --cond lawn_u0.2 --seed 1 --variants stage2:1
    python -m experiments.convergence --cvxpy               # also compare with CVXPY (objective, duals, time)

For one full-length batch of each estimator variant (same batch the study uses), this script

  1. runs the scaled-form ADMM of `estimation.wls.solve_soc_admm` (re-implemented here with the
     SAME updates, rho and stopping rule, only adding a per-iteration history) and records the
     primal residual ||Gx - c - z||_inf, the dual residual ||z - z_prev||_inf and the objective;
  2. checks the KKT conditions at the ADMM solution, with the multiplier of cone i
     lambda_i = rho * ||y_i|| and the cone multiplier vector nu = rho * y:
       - primal feasibility   max_i (||G_i x - c_i|| - L_i)            (<= 0)
       - dual feasibility     lambda_i >= 0                             (by construction)
       - complementarity      max_i lambda_i * | ||G_i x - c_i|| - L_i |
       - stationarity         ||2 A^T (A x - b) + G^T nu||_inf / ||2 A^T b||_inf
  3. computes the Lagrange dual function at nu (closed form, one sparse solve):
       g(nu) = min_x ||Ax - b||^2 + nu^T (G x - c) - sum_i L_i ||nu_i||
     and the duality gap f(x) - g(nu) >= 0. Slater holds (any configuration with all segments
     strictly shorter than L_i is strictly feasible), so strong duality gives gap -> 0 at the optimum.

Outputs results/validation/: convergence.png, kkt.md, kkt.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from experiments.study import OPT, RES, log_path, node_idx

OUT = RES / "validation"
LABEL = {"stage1": "Stage 1", "stage2": "Stage 2"}


def build_batch(cond, seed, stage, spacing, which="longest"):
    """A, b and SOC data of one batch, exactly as in experiments.study.optimize (hw noise, MC draw 0)."""
    from experiments.measurements import measure
    from drupt.compare import _prep
    from estimation import wls
    from estimation.noise import PRESETS, TIMING
    full, run, rdr, rf = _prep(log_path(cond, seed))
    port = np.asarray(full.config["rov"]["tether_port"], float)
    m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([seed, 0]), rf, TIMING["hw"])
    idx = node_idx(run.node_pos.shape[1], spacing)
    dt = float(np.median(np.diff(run.t)))
    w = wls.WLSWeights(sigma_depth=0.01)
    if stage == "stage2":
        w = replace(w, **wls.CURRENT_AWARE, **wls.SPLINE)
    w = replace(w, sigma_dr_step=w.sigma_dr_rate * dt)
    tip_dr = wls.tip_from_rov(m.dr_pos, m.R_hat, port)
    W = max(2, int(round(w.window_s / dt)))
    steps = max(1, int(round(w.current_window_s / dt))) if w.current_window_s else None
    F = len(run.t)
    f0 = 0 if which == "first" else min(W, max(0, F - W))   # a full-length batch, not the first transient
    f1 = min(F, f0 + W)
    sl = slice(f0, f1)
    anchor = run.node_pos[0, 0]
    A, b, n = wls.build_system(m.tangent[sl][:, idx], m.depth[sl][:, idx], run.s[idx], anchor,
                               "bisector_chord", w, np.diff(tip_dr[sl], axis=0), None, None,
                               current_steps=steps, dt=dt)
    return A, b, f1 - f0, n, np.diff(run.s[idx]), anchor


def admm_history(A, b, F, n, L, anchor, rho=None, tol=1e-6, max_iter=5000):
    """Same algorithm as wls.solve_soc_admm, plus per-iteration history."""
    from estimation import wls
    D, c = wls.segment_operator(F, n, np.asarray(anchor, float))
    m = D.shape[0]
    G = sp.hstack([D, sp.csr_matrix((m, A.shape[1] - m))]).tocsr()
    AtA = (A.T @ A).tocsc()
    if rho is None:
        rho = 0.2 * float(np.median(AtA.diagonal()[:m]))
    tf = time.perf_counter()
    solve_k, backend = wls.factor_spd(2.0 * AtA + rho * (G.T @ G))
    t_fact = time.perf_counter() - tf
    Atb2 = 2.0 * (A.T @ b)
    Lr = np.tile(np.asarray(L, float), F)
    x = spla.spsolve(AtA, A.T @ b)
    f_qp = float(np.sum((A @ x - b) ** 2))
    z = (G @ x - c).reshape(-1, 3)
    z *= np.minimum(1.0, Lr / np.maximum(np.linalg.norm(z, axis=1), 1e-12))[:, None]
    z = z.ravel()
    y = np.zeros(m)
    hist = dict(primal=[], dual=[], obj=[], viol=[])
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        x = solve_k(Atb2 + rho * (G.T @ (c + z - y)))
        v = (G @ x - c + y).reshape(-1, 3)
        z_old = z
        z = (v * np.minimum(1.0, Lr / np.maximum(np.linalg.norm(v, axis=1), 1e-12))[:, None]).ravel()
        r = G @ x - c - z
        y += r
        seg = np.linalg.norm((G @ x - c).reshape(-1, 3), axis=1)
        hist["primal"].append(float(np.abs(r).max()))
        hist["dual"].append(float(np.abs(z - z_old).max()))
        hist["obj"].append(float(np.sum((A @ x - b) ** 2)))
        hist["viol"].append(float(max(0.0, (seg - Lr).max())))
        if hist["primal"][-1] < tol and hist["dual"][-1] < tol:
            break
    wall = time.perf_counter() - t0
    return dict(x=x, y=y, rho=rho, G=G, c=c, Lr=Lr, AtA=AtA, f_qp=f_qp, iters=it, wall=wall, backend=backend, fact_s=t_fact,
                hist={k: np.asarray(v) for k, v in hist.items()})


def kkt_check(A, b, res):
    x, y, rho, G, c, Lr, AtA = (res[k] for k in ("x", "y", "rho", "G", "c", "Lr", "AtA"))
    nu = rho * y                                   # multiplier of G x - c = z
    nu3 = nu.reshape(-1, 3)
    lam = np.linalg.norm(nu3, axis=1)              # multiplier of ||z_i|| <= L_i
    gseg = np.linalg.norm((G @ x - c).reshape(-1, 3), axis=1) - Lr
    f = float(np.sum((A @ x - b) ** 2))
    grad = 2.0 * (A.T @ (A @ x - b)) + G.T @ nu
    stat = float(np.abs(grad).max() / max(1e-12, np.abs(2.0 * (A.T @ b)).max()))
    # dual function g(nu): x_hat = argmin ||Ax-b||^2 + nu^T G x  ->  2 A^T A x = 2 A^T b - G^T nu
    xh = spla.spsolve(AtA, A.T @ b - 0.5 * (G.T @ nu))
    g = float(np.sum((A @ xh - b) ** 2) + nu @ (G @ xh - c) - np.sum(Lr * lam))
    active = gseg > -1e-4
    return dict(f=f, g=g, gap=f - g, rel_gap=(f - g) / max(1e-12, abs(f)), primal_viol=float(max(0.0, gseg.max())),
                compl=float(np.max(lam * np.abs(gseg))), compl_rel=float(np.sum(lam * np.abs(gseg)) / max(1e-12, abs(f))), stat=stat, n_cone=len(Lr), n_active=int(active.sum()),
                lam_max=float(lam.max()), lam_inactive_max=float(lam[~active].max()) if (~active).any() else 0.0,
                f_qp=res["f_qp"])


def cvxpy_compare(A, b, F, n, L, anchor):
    import cvxpy as cp
    from estimation import wls
    D, c = wls.segment_operator(F, n, np.asarray(anchor, float))
    mm = F * n * 3
    xv = cp.Variable(A.shape[1])
    seg = cp.reshape(D @ xv[:mm] - c, (F * n, 3), order="C")
    con = cp.norm(seg, 2, axis=1) <= np.tile(np.asarray(L, float), F)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ xv - b)), [con])
    t0 = time.perf_counter()
    prob.solve()
    wall = time.perf_counter() - t0
    st = prob.solver_stats
    return dict(f=float(prob.value), lam=np.asarray(con.dual_value, float), wall=wall, status=prob.status,
                solver=st.solver_name, iters=st.num_iters, x=np.asarray(xv.value))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", default="lawn_u0.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="*", default=None, help="e.g. stage1:1 stage2:2 (default: all four)")
    ap.add_argument("--cvxpy", action="store_true", help="also solve with CVXPY and compare")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):      # redirected output on Windows defaults to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    variants = OPT if not a.variants else [(v.split(":")[0], int(v.split(":")[1])) for v in a.variants]
    OUT.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {("stage1", 1): "#17becf", ("stage1", 2): "#9edae5", ("stage2", 1): "#2ca02c", ("stage2", 2): "#98df8a"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rows = []
    for st, spc in variants:
        A, b, F, n, L, anchor = build_batch(a.cond, a.seed, st, spc)
        res = admm_history(A, b, F, n, L, anchor, tol=a.tol)
        k = kkt_check(A, b, res)
        row = dict(variant=f"{LABEL[st]}, {spc} m", n_var=A.shape[1], iters=res["iters"],
                   admm_s=res["wall"], rho=res["rho"], backend=res["backend"], fact_s=res["fact_s"], **{kk: v for kk, v in k.items()})
        if a.cvxpy:
            cv = cvxpy_compare(A, b, F, n, L, anchor)
            lam_admm = np.linalg.norm((res["rho"] * res["y"]).reshape(-1, 3), axis=1)
            row.update(cvx_f=cv["f"], cvx_s=cv["wall"], cvx_status=cv["status"], cvx_solver=cv["solver"],
                       cvx_iters=cv["iters"], obj_rel_diff=(k["f"] - cv["f"]) / abs(cv["f"]),
                       lam_max_abs_diff=float(np.abs(lam_admm - cv["lam"]).max()),
                       x_max_abs_diff=float(np.abs(res["x"] - cv["x"]).max()))
        rows.append(row)
        h = res["hist"]
        it = np.arange(1, len(h["primal"]) + 1)
        col = colors.get((st, spc), None)
        ax[0].semilogy(it, np.maximum(h["primal"], 1e-16), color=col, label=f"{LABEL[st]}, {spc} m: primal")
        ax[0].semilogy(it, np.maximum(h["dual"], 1e-16), color=col, ls="--", label=f"{LABEL[st]}, {spc} m: dual")
        ax[1].semilogy(it, np.maximum(np.abs(h["obj"] - k["g"]) / abs(k["f"]), 1e-16), color=col,
                       label=f"{LABEL[st]}, {spc} m")
        print(f"{row['variant']} [{res['backend']}]: {res['iters']} it, {res['wall']:.2f} s, rel. gap {k['rel_gap']:.1e}, "
              f"viol {k['primal_viol']:.1e} m, compl {k['compl']:.1e}, stat {k['stat']:.1e}, "
              f"active {k['n_active']}/{k['n_cone']}", flush=True)
    ax[0].axhline(a.tol, color="k", lw=0.8, ls=":")
    ax[0].set(xlabel="ADMM iteration", ylabel="residual [m] (max abs)", title="ADMM residuals")
    ax[0].legend(fontsize=7)
    ax[1].set(xlabel="ADMM iteration", ylabel="|f(x_k) - g(ν*)| / f*", title="Objective vs. dual bound")
    ax[1].legend(fontsize=7)
    for x_ in ax:
        x_.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=150)

    keys = list(rows[0].keys())
    with open(OUT / "kkt.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    md = [f"# Solver validation ({a.cond}, seed {a.seed}, hw noise, one full-length batch)", "",
          f"ADMM x-update factorization backend: **{rows[0]['backend']}** "
          f"({'sparse Cholesky, CHOLMOD' if rows[0]['backend'] == 'cholmod' else 'sparse LU, SuperLU fallback'}), once per batch.", "",
          "| Variant | variables | cones | active | ADMM iters | ADMM time [s] | f* | relative duality gap | "
          "max violation [m] | Σλ·\\|g\\| / f* | stationarity (rel.) | max λ on inactive |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['n_var']} | {r['n_cone']} | {r['n_active']} | {r['iters']} | "
                  f"{r['admm_s']:.2f} | {r['f']:.4g} | {r['rel_gap']:.1e} | {r['primal_viol']:.1e} | "
                  f"{r['compl_rel']:.1e} | {r['stat']:.1e} | {r['lam_inactive_max']:.1e} |")
    if a.cvxpy:
        md += ["", "| Variant | CVXPY solver | status | iters | time [s] | (f_ADMM − f_CVXPY)/f | max \\|λ_ADMM − λ_CVXPY\\| | "
               "max \\|x_ADMM − x_CVXPY\\| [m] |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            md.append(f"| {r['variant']} | {r['cvx_solver']} | {r['cvx_status']} | {r['cvx_iters']} | "
                      f"{r['cvx_s']:.2f} | {r['obj_rel_diff']:.1e} | {r['lam_max_abs_diff']:.1e} | "
                      f"{r['x_max_abs_diff']:.1e} |")
    md += ["", "Slater: a configuration with every segment strictly shorter than L_i is strictly feasible, so "
           "strong duality holds and KKT is necessary and sufficient; f(x) − g(ν) ≥ 0 bounds the suboptimality. A slightly negative gap means x violates the cones by an amount of the order of the ADMM tolerance (1e-6 m), i.e. gap = 0 to solver accuracy."]
    (OUT / "kkt.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
