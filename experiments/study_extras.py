"""Extra analyses on the study logs (data/v2):

    python -m experiments.study_extras --stage causal        # real-time (causal) Optimize + Drupt -> results/extras/
    python -m experiments.study_extras --stage constraints   # SOC constraint check, duals, problem size, solve times
    python -m experiments.study_extras --stage report        # tables + figures from results/extras/*.pkl

causal: the study's Optimize is an offline smoother (batches of 10 s / 60 s use the whole batch).
  Here the estimator is re-solved every `--update-s` seconds on the window that ENDS at that time
  (only past data), the estimate of the last frame is kept, and between two solves the tip is
  propagated with the dead-reckoning increments (+ the estimated current for stage 2) - what a
  real-time system on the vessel laptop would do. Drupt causal = trailing (not centred) average.
constraints: per batch, the unconstrained QP vs the SOCP (||p_j - p_j-1|| <= L_j): violations of
  the QP, active cones and duals of the SOCP, RMSE with / without, sizes and solve times.
"""

from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from experiments.study import CONDITIONS, DRUPT_FILTERS, DRUPT_PAIRS, MASSES, OPT, RES, SEEDS, log_path, node_idx

OUT = RES / "extras"
LABEL = {"stage1": "Optimize stage 1", "stage2": "Optimize stage 2"}


def setup(run, meas, port, stage, spacing):
    from estimation import wls
    idx = node_idx(run.node_pos.shape[1], spacing)
    dt = float(np.median(np.diff(run.t)))
    w = wls.WLSWeights(sigma_depth=0.01)
    if stage == "stage2":
        w = replace(w, **wls.CURRENT_AWARE, **wls.SPLINE)
    w = replace(w, sigma_dr_step=w.sigma_dr_rate * dt)
    tip_dr = wls.tip_from_rov(meas.dr_pos, meas.R_hat, port)
    return idx, dt, w, tip_dr, max(2, int(round(w.window_s / dt)))


# --------------------------------------------------------------------------- causal
def optimize_causal(run, meas, port, stage, spacing, update_s):
    from estimation import wls
    idx, dt, w, tip_dr, W = setup(run, meas, port, stage, spacing)
    F = len(run.t)
    every = max(1, int(round(update_s / dt)))
    tip = np.empty((F, 3))
    last, u_last, k_last = None, np.zeros(3), 0
    for k in range(F):
        if k % every == 0 or k == F - 1:
            f0 = max(0, k + 1 - W)
            sl = slice(f0, k + 1)
            res = wls.estimate(meas.tangent[sl][:, idx], meas.depth[sl][:, idx], run.s[idx], run.node_pos[0, 0],
                               "bisector_chord", w, dr_delta=np.diff(tip_dr[sl], axis=0) if k > f0 else None,
                               window=None, first_method=None, last_method=None, inextensible=True, dt=dt, soc_solver="admm",
                               return_current=True)
            nodes, cur = res
            last, k_last = nodes[-1, -1], k
            u_last = np.nan_to_num(cur[-1]) if stage == "stage2" else np.zeros(3)
            tip[k] = last
        else:  # between solves: dead reckoning from the last solution (+ estimated current)
            tip[k] = last + tip_dr[k] - tip_dr[k_last] + u_last * (run.t[k] - run.t[k_last])
    return wls.rov_from_tip(tip, meas.R_hat, port)


def trailing(p, t, window_s):
    n = max(1, int(round(window_s / float(np.median(np.diff(t))))))
    if n <= 1:
        return p
    c = np.cumsum(np.vstack([np.zeros((1, p.shape[1])), p]), axis=0)
    out = np.empty_like(p)
    for i in range(len(p)):
        a = max(0, i + 1 - n)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def causal_free(job):
    cond, seed, mc, update_s, only = job
    from experiments.measurements import measure
    from experiments.study import errors, optimize
    from drupt.compare import _prep
    from estimation.noise import PRESETS, TIMING
    full, run, rdr, rf = _prep(log_path(cond, seed))
    port = np.asarray(full.config["rov"]["tether_port"], float)
    rows = []
    for k in range(mc):
        m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([seed, k]), rf, TIMING["hw"])
        for st, sp in [o for o in OPT if only is None or o[0] == only]:
            for mode, fn in (("batch", lambda: optimize(run, m, port, st, sp)),
                             ("causal", lambda: optimize_causal(run, m, port, st, sp,
                                                                 0.0 if st == "stage1" else update_s))):
                t0 = time.perf_counter()
                p = fn()
                rows.append(dict(cond=cond, seed=seed, mc=k, method=f"opt_{st}_{sp}m", mode=mode,
                                 rmse=errors(run, p)[0], wall_s=time.perf_counter() - t0))
    return rows


def causal_ballast(job):
    cond, seed, mass, mc = job
    from experiments.measurements import measure
    from experiments.study import drupt, errors
    from drupt.compare import _prep
    from estimation.noise import PRESETS, TIMING
    full, run, rdr, rf = _prep(log_path(cond, seed, mass))
    port = np.asarray(full.config["rov"]["tether_port"], float)
    rows = []
    for k in range(mc):
        m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([seed, k]), rf, TIMING["hw"])
        for pr in DRUPT_PAIRS:
            raw = drupt(run, m, port, pr, 0.0)
            for f in DRUPT_FILTERS:
                for mode, p in (("batch", drupt(run, m, port, pr, f)), ("causal", trailing(raw, run.t, f))):
                    rows.append(dict(cond=cond, seed=seed, mc=k, method=f"drupt_m{mass:.1f}", cfg=f"{pr}_{f:g}",
                                     mode=mode, rmse=errors(run, p)[0]))
    return rows


# --------------------------------------------------------------------------- constraints
def constraint_case(job):
    cond, seed, keep_duals = job
    import cvxpy as cp
    import scipy.sparse.linalg as spla
    from experiments.measurements import measure
    from experiments.study import errors
    from drupt.compare import _prep
    from estimation import wls
    from estimation.noise import PRESETS, TIMING
    full, run, rdr, rf = _prep(log_path(cond, seed))
    port = np.asarray(full.config["rov"]["tether_port"], float)
    m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([seed, 0]), rf, TIMING["hw"])
    anchor = run.node_pos[0, 0]
    out = []
    for st, sp in OPT:
        idx, dt, w, tip_dr, W = setup(run, m, port, st, sp)
        steps = max(1, int(round(w.current_window_s / dt))) if w.current_window_s else None
        F = len(run.t)
        L = np.diff(run.s[idx])
        tip_qp, tip_soc = np.empty((F, 3)), np.empty((F, 3))
        rec = dict(cond=cond, seed=seed, method=f"opt_{st}_{sp}m", n_batches=0, n_cvxpy=0, t_qp=[], t_soc=[],
                   n_var=[], n_res=[], nnz=[], n_cone=[], stretch=[], viol_soc=[], active=[], duals=None)
        duals = []
        for f0 in range(0, F, W):
            f1 = min(F, f0 + W)
            sl = slice(f0, f1)
            A, b, n = wls.build_system(m.tangent[sl][:, idx], m.depth[sl][:, idx], run.s[idx], anchor,
                                       "bisector_chord", w, np.diff(tip_dr[sl], axis=0), None, None,
                                       current_steps=steps, dt=dt)
            nf = f1 - f0
            mm = nf * n * 3
            t0 = time.perf_counter()
            x = spla.spsolve((A.T @ A).tocsc(), A.T @ b)
            rec["t_qp"].append(time.perf_counter() - t0)
            P = np.concatenate([np.broadcast_to(anchor, (nf, 1, 3)), x[:mm].reshape(nf, n, 3)], axis=1)
            seg = np.linalg.norm(np.diff(P, axis=1), axis=2)            # (nf, n)
            rec["stretch"].append((seg - L).ravel())
            tip_qp[sl] = P[:, -1]
            # SOCP (always solved here, to measure it; the study only calls CVXPY when the QP stretches)
            D, c = wls.segment_operator(nf, n, anchor)
            xv = cp.Variable(A.shape[1])
            segv = cp.reshape(D @ xv[:mm] - c, (nf * n, 3), order="C")
            con = cp.norm(segv, 2, axis=1) <= np.tile(L, nf)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ xv - b)), [con])
            t0 = time.perf_counter()
            prob.solve()
            rec["t_soc"].append(time.perf_counter() - t0)
            xs = np.asarray(xv.value)
            Ps = np.concatenate([np.broadcast_to(anchor, (nf, 1, 3)), xs[:mm].reshape(nf, n, 3)], axis=1)
            segs = np.linalg.norm(np.diff(Ps, axis=1), axis=2)
            rec["viol_soc"].append(float((segs - L).max()))
            rec["active"].append((segs > L - 1e-4).ravel())
            if keep_duals:
                duals.append(np.asarray(con.dual_value, float).reshape(nf, n))
            tip_soc[sl] = Ps[:, -1]
            rec["n_batches"] += 1
            rec["n_cvxpy"] += int((seg - L).max() > 1e-6)
            rec["n_var"].append(A.shape[1]); rec["n_res"].append(A.shape[0]); rec["nnz"].append(A.nnz)
            rec["n_cone"].append(nf * n)
        rec["stretch"] = np.concatenate(rec["stretch"]).astype(np.float32)
        rec["active"] = np.concatenate(rec["active"])
        rec["rmse_qp"] = errors(run, wls.rov_from_tip(tip_qp, m.R_hat, port))[0]
        rec["rmse_soc"] = errors(run, wls.rov_from_tip(tip_soc, m.R_hat, port))[0]
        if keep_duals:
            rec["duals"] = np.concatenate(duals).astype(np.float32)
            rec["t"] = run.t - run.t[0]
            rec["s"] = run.s[idx]
        out.append(rec)
    return out


# --------------------------------------------------------------------------- report
def report_causal():
    import csv
    with open(OUT / "causal.pkl", "rb") as f:
        rows = pickle.load(f)
    conds = [c for c, *_ in CONDITIONS]
    labs = {c: l for c, _, _, l in CONDITIONS}

    def table(method, mode):
        res = {}
        for c in conds:
            g = [r for r in rows if r["method"] == method and r["mode"] == mode and r["cond"] == c]
            if not g:
                continue
            if "cfg" in g[0]:   # Drupt: best configuration per condition (as in the study)
                cfgs = sorted({r["cfg"] for r in g})
                per = {cf: [np.mean([r["rmse"] for r in g if r["cfg"] == cf and r["seed"] == s]) for s in SEEDS]
                       for cf in cfgs}
                best = min(per, key=lambda cf: np.mean(per[cf]))
                v = per[best]
            else:
                v = [np.mean([r["rmse"] for r in g if r["seed"] == s]) for s in SEEDS]
            res[c] = (float(np.mean(v)), float(np.std(v)))
        return res
    names = [(f"drupt_m{m:.1f}", f"Drupt {m:.1f} kg (best config)") for m in MASSES] + \
            [(f"opt_{st}_{sp}m", f"{LABEL[st]}, IMU every {sp} m") for st, sp in OPT]
    L = ["# Batch (offline smoothing) vs causal (real-time)", "",
         "Horizontal RMSE [m], mean ± std over seeds. Causal Optimize: re-solved every "
         f"{UPDATE_S:g} s (stage 2) or at every 0.2 s frame (stage 1) on the window ending now, DR (+ estimated "
         "current) in between. Causal Drupt: trailing average.", "",
         "| Method | Mode | " + " | ".join(labs[c] for c in conds) + " |",
         "|---|---|" + "---|" * len(conds)]
    flat = []
    for key, name in names:
        for mode in ("batch", "causal"):
            t = table(key, mode)
            if not t:
                continue
            L.append(f"| {name} | {mode} | " + " | ".join(f"{t[c][0]:.2f} ± {t[c][1]:.2f}" for c in conds) + " |")
            flat += [dict(method=name, mode=mode, cond=c, rmse=t[c][0], std=t[c][1]) for c in conds]
        L.append("|  |  |" + " |" * len(conds))
    walls = {}
    for key, name in names[len(MASSES):]:
        for mode in ("batch", "causal"):
            g = [r["wall_s"] for r in rows if r["method"] == key and r["mode"] == mode]
            walls[(name, mode)] = np.mean(g)
    L += ["", "Mean wall time per run (one Monte-Carlo draw, whole mission) [s]:"]
    L += [f"- {n} / {m}: {v:.1f}" for (n, m), v in walls.items()]
    (OUT / "causal.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(OUT / "causal.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(flat[0]))
        wr.writeheader()
        wr.writerows(flat)
    print("\n".join(L))
    plot_causal(flat, names, conds, labs)


def plot_causal(flat, names, conds, labs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.study_report import COL as COLORS
    from experiments.plotting import save, style
    keys = [n for _, n in names]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = np.arange(len(conds))
    bw = 0.8 / len(keys)
    for i, (key, n) in enumerate(names):
        col = COLORS.get(key, "#888888")
        for mode, hatch, alpha in (("batch", None, 1.0), ("causal", "///", 0.45)):
            v = [next((r["rmse"] for r in flat if r["method"] == n and r["mode"] == mode and r["cond"] == c), np.nan)
                 for c in conds]
            xi = x + (i - (len(keys) - 1) / 2) * bw + (-0.22 if mode == "batch" else 0.22) * bw
            ax.bar(xi, v, bw * 0.44, color=col, alpha=alpha, hatch=hatch, edgecolor=col,
                   label=f"{n} ({mode})")
    ax.set_yscale("log")
    ax.set_xticks(x, [labs[c].replace(", ", "\n") for c in conds])
    style(ax, "Batch (solid, offline) vs causal (hatched, real-time): horizontal RMSE [m]")
    ax.legend(fontsize=7, frameon=False, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    save(fig, OUT / "fig_causal.png", dpi=150, bbox_inches="tight")


def report_constraints():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.plotting import save, style
    with open(OUT / "constraints.pkl", "rb") as f:
        recs = [r for o in pickle.load(f) for r in o]
    names = {f"opt_{st}_{sp}m": f"{LABEL[st]}, {sp} m" for st, sp in OPT}
    L = ["# Inextensibility constraints ||p_j - p_(j-1)|| <= L_j (SOCP)", "",
         "All 30 free-cable logs, Monte-Carlo draw 0. QP = same problem without the cones.", "",
         "| Variant | QP: segments stretched (>1 mm) | QP: max stretch [m] | QP: batches needing CVXPY | "
         "SOCP: active cones | SOCP: max violation [m] | RMSE QP [m] | RMSE SOCP [m] | change |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, n in names.items():
        g = [r for r in recs if r["method"] == key]
        st = np.concatenate([r["stretch"] for r in g])
        ac = np.concatenate([r["active"] for r in g])
        rq, rs = np.mean([r["rmse_qp"] for r in g]), np.mean([r["rmse_soc"] for r in g])
        nb, nc = sum(r["n_batches"] for r in g), sum(r["n_cvxpy"] for r in g)
        L.append(f"| {n} | {100 * np.mean(st > 1e-3):.1f} % | {st.max():.3f} | {nc}/{nb} ({100 * nc / nb:.0f} %) | "
                 f"{100 * ac.mean():.1f} % | {max(max(r['viol_soc']) for r in g):.1e} | {rq:.3f} | {rs:.3f} | "
                 f"{100 * (rs - rq) / rq:+.1f} % |")
    L += ["", "Per condition, RMSE QP -> SOCP [m]:", ""]
    conds = [c for c, *_ in CONDITIONS]
    L += ["| Variant | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for key, n in names.items():
        cells = []
        for c in conds:
            g = [r for r in recs if r["method"] == key and r["cond"] == c]
            cells.append(f"{np.mean([r['rmse_qp'] for r in g]):.3f} → {np.mean([r['rmse_soc'] for r in g]):.3f}")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "# Problem size and solve time per batch", "",
          "| Variant | batch [s] | variables | weighted residual rows | nnz(A) | SOC cones | "
          "QP sparse solve [ms] | SOCP CVXPY [ms] |", "|---|---|---|---|---|---|---|---|"]
    for key, n in names.items():
        g = [r for r in recs if r["method"] == key]
        f = lambda k: np.median(np.concatenate([np.asarray(r[k], float) for r in g]))
        win = "60" if "stage2" in key else "10"
        L.append(f"| {n} | {win} | {f('n_var'):.0f} | {f('n_res'):.0f} | {f('nnz'):.0f} | {f('n_cone'):.0f} | "
                 f"{1e3 * f('t_qp'):.1f} | {1e3 * f('t_soc'):.0f} |")
    L += ["", "Medians over all batches (full-length batches dominate). Times on the laptop used for the study "
          "(QP: scipy spsolve on A^T A; SOCP: CVXPY default solver), single process."]
    (OUT / "constraints.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # figures: QP stretch distribution, duals over time for one log
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    cols = {"opt_stage1_1m": "#17becf", "opt_stage1_2m": "#eda100", "opt_stage2_1m": "#0b6e3f", "opt_stage2_2m": "#e34948"}
    for key, n in names.items():
        st = np.concatenate([r["stretch"] for r in recs if r["method"] == key])
        axs[0].hist(st, bins=np.linspace(-1.5, 1.2, 136), histtype="step", lw=1.6, color=cols[key], label=n)
    axs[0].axvline(0, color="#52514e", lw=1, ls="--")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("||p_j - p_(j-1)|| - L_j of the unconstrained QP [m]  (> 0 = cable stretched)")
    style(axs[0], "Without the cones the QP stretches the cable")
    axs[0].legend(fontsize=8, frameon=False)
    d = next(r for r in recs if r["duals"] is not None and r["method"] == "opt_stage1_2m")
    im = axs[1].imshow(d["duals"].T, aspect="auto", origin="lower", cmap="magma_r", interpolation="nearest",
                       extent=(d["t"][0], d["t"][-1], 0.5, d["duals"].shape[1] + 0.5))
    axs[1].set_xlabel("time [s]")
    axs[1].set_ylabel("segment j (anchor -> ROV)")
    fig.colorbar(im, ax=axs[1], label="dual λ_j of ||p_j - p_(j-1)|| <= L_j")
    style(axs[1], f"SOCP duals λ_j(t): {names[d['method']]}, {d['cond']} seed {d['seed']}")
    fig.tight_layout()
    save(fig, OUT / "fig_constraints.png", dpi=150, bbox_inches="tight")


UPDATE_S = 1.0
STAGE1_EVERY_FRAME = True   # stage 1 (QP ~1 ms per batch) is re-solved at every frame; stage 2 every UPDATE_S


def main():
    global UPDATE_S
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("causal", "constraints", "report", "all"), default="all")
    ap.add_argument("--mc", type=int, default=3)
    ap.add_argument("--update-s", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--only", choices=("stage1", "stage2"), default=None,
                    help="causal: recompute only this Optimize stage and merge into causal.pkl")
    a = ap.parse_args()
    UPDATE_S = a.update_s
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("causal", "all"):
        free = [(c, s, a.mc, a.update_s, a.only) for c, *_ in CONDITIONS for s in a.seeds]
        ball = [(c, s, m, a.mc) for c, *_ in CONDITIONS for s in a.seeds for m in MASSES]
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = [r for o in ex.map(causal_free, free) for r in o]
            if a.only is None:
                rows += [r for o in ex.map(causal_ballast, ball) for r in o]
        if a.only is not None:
            with open(OUT / "causal.pkl", "rb") as f:
                old = pickle.load(f)
            rows = [r for r in old if not r["method"].startswith(f"opt_{a.only}_")] + rows
        with open(OUT / "causal.pkl", "wb") as f:
            pickle.dump(rows, f)
    if a.stage in ("constraints", "all") and a.only is None:
        jobs = [(c, s, s == 0) for c, *_ in CONDITIONS for s in a.seeds]
        with ProcessPoolExecutor(a.jobs) as ex:
            out = list(ex.map(constraint_case, jobs))
        with open(OUT / "constraints.pkl", "wb") as f:
            pickle.dump(out, f)
    if a.stage in ("report", "all"):
        if (OUT / "causal.pkl").exists():
            report_causal()
        if (OUT / "constraints.pkl").exists():
            report_constraints()


if __name__ == "__main__":
    main()
