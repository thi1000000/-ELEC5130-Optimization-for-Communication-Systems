"""Tables and figures for experiments/study.py (from results/cache.pkl).

results/
  dead_reckoning/   report.txt, table.csv, fig_rmse.png, fig_xy.png, fig_error_vs_time.png
  drupt/            report.txt, table.csv, fig_rmse.png, fig_xy_m0.2.png, fig_xy_m1.0.png, fig_cable_shape.png
  optimize/         report.txt, table.csv, fig_rmse.png, fig_xy_<variant>.png, fig_error_vs_time.png
  compare/          table.md, table.csv, fig_rmse.png, fig_power.png, fig_accuracy_vs_power.png,
                    fig_xy_grid.png, fig_error_vs_time.png
"""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.study import CONDITIONS, MASSES, OPT, RES  # noqa: E402
from experiments.plotting import save, style  # noqa: E402

INK, INK2 = "#0b0b0b", "#52514e"
COL = {"dr": "#2a78d6", "drupt_m0.2": "#eb6834", "drupt_m1.0": "#6250d6",
       "opt_stage1_1m": "#17becf", "opt_stage1_2m": "#eda100", "opt_stage2_1m": "#008300", "opt_stage2_2m": "#e34948"}
LAB = {"dr": "Dead reckoning (thrust + AHRS)",
       "drupt_m0.2": "Drupt, 2 IMUs + 0.2 kg ballast (best config)",
       "drupt_m1.0": "Drupt, 2 IMUs + 1.0 kg ballast (best config)",
       "opt_stage1_1m": "Optimize stage 1, IMU every 1 m (16)",
       "opt_stage1_2m": "Optimize stage 1, IMU every 2 m (9)",
       "opt_stage2_1m": "Optimize stage 2, IMU every 1 m (16)",
       "opt_stage2_2m": "Optimize stage 2, IMU every 2 m (9)"}
OPT_KEYS = [f"opt_{st}_{sp}m" for st, sp in OPT]
CONDS = [c for c, *_ in CONDITIONS]
CLAB = {c: lab for c, _, _, lab in CONDITIONS}


# --------------------------------------------------------------------------- data access
class Data:
    def __init__(self, cache):
        self.rows, self.energy = cache["rows"], cache["energy"]
        self.sf, self.sb = cache["samples_free"], cache["samples_ball"]
        self.seeds = sorted({r["seed"] for r in self.rows})
        # Drupt: best configuration (IMU pair x filter) per condition and mass, by mean RMSE over seeds
        self.best = {}
        for c in CONDS:
            for m in MASSES:
                names = {r["method"] for r in self.rows if r["cond"] == c and r["mass"] == m}
                self.best[(c, m)] = min(names, key=lambda n: np.mean(self.vals(n, c, m)))

    def vals(self, method, cond, mass=0.0, key="rmse"):
        return [r[key] for r in self.rows if r["method"] == method and r["cond"] == cond and r["mass"] == mass]

    def stat(self, k, cond, key="rmse"):
        """k: 'dr' | 'opt_...' | 'drupt_m0.2' | 'drupt_m1.0' | 'drupt_paper_m..' -> (mean, std)."""
        if k.startswith("drupt_paper"):
            m = float(k.split("_m")[1])
            v = self.vals("drupt_1-14_f0", cond, m, key)
        elif k.startswith("drupt"):
            m = float(k.split("_m")[1])
            v = self.vals(self.best[(cond, m)], cond, m, key)
        else:
            v = self.vals(k, cond, 0.0, key)
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    def power(self, cond, mass=0.0, key="mean_power_W"):
        return float(np.mean([e[key] for e in self.energy if e["cond"] == cond and e["mass"] == mass]))

    def track(self, k, cond):
        """(t, truth, wp, estimate, eh) of seed 0 for method key k."""
        if k.startswith("drupt"):
            m = float(k.split("_m")[1])
            s = self.sb[(cond, m)]
            name = self.best[(cond, m)]
            pr, f = name[6:].split("_f")
            pair = tuple(int(x) for x in pr.split("-"))
            p, eh = s["est"][(pair, float(f))]
        else:
            s = self.sf[cond]
            p, eh = s["est"][k]
        return s["t"], s["truth"], s["wp"], p, eh


# --------------------------------------------------------------------------- helpers
def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table_rows(D, keys):
    out = []
    for k in keys:
        row = dict(method=LAB.get(k, k))
        for c in CONDS:
            m, s = D.stat(k, c)
            row[f"{c}_rmse"] = round(m, 3)
            row[f"{c}_std"] = round(s, 3)
            row[f"{c}_power_W"] = round(D.power(c, float(k.split("_m")[1]) if k.startswith("drupt") else 0.0), 2)
        out.append(row)
    return out


def text_table(D, keys, title):
    L = [title, "", f"{'method':48s} " + " ".join(f"{CLAB[c]:>20s}" for c in CONDS)]
    for k in keys:
        L.append(f"{LAB.get(k, k):48s} " + " ".join(
            f"{D.stat(k, c)[0]:9.3f} +- {D.stat(k, c)[1]:5.3f}  " for c in CONDS))
    return L


def bars(D, keys, path, title, log=True):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(CONDS))
    bw = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ms = [D.stat(k, c) for c in CONDS]
        ax.bar(x + (i - (len(keys) - 1) / 2) * bw, [m for m, _ in ms], bw * 0.92, yerr=[s for _, s in ms],
               color=COL.get(k, INK2), label=LAB.get(k, k), capsize=2, error_kw=dict(lw=0.8, ecolor=INK2))
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x, [CLAB[c].replace(", ", "\n") for c in CONDS])
    ax.set_ylabel("horizontal RMSE of the ROV [m]" + (" (log)" if log else ""))
    style(ax, title)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def xy_grid(D, keys, path, title):
    fig, axs = plt.subplots(len(CONDS), len(keys), figsize=(3.0 * len(keys) + 0.6, 3.1 * len(CONDS)),
                            squeeze=False)
    for r, c in enumerate(CONDS):
        for j, k in enumerate(keys):
            ax = axs[r, j]
            t, truth, wp, p, eh = D.track(k, c)
            ax.plot(wp[:, 0], wp[:, 1], ":", color=INK2, lw=0.8)
            ax.plot(truth[:, 0], truth[:, 1], color=INK, lw=1.5)
            ax.plot(p[:, 0], p[:, 1], color=COL.get(k, INK2), lw=1.0)
            ax.set_aspect("equal")
            pad = 1.5 if not k == "dr" else None
            if pad:
                ax.set_xlim(wp[:, 0].min() - pad, wp[:, 0].max() + pad)
                ax.set_ylim(wp[:, 1].min() - pad, wp[:, 1].max() + pad)
            rm = float(np.sqrt(np.mean(eh.astype(float) ** 2)))
            ax.set_title((LAB.get(k, k) if r == 0 else "") + ("\n" if r == 0 else "") + f"RMSE {rm:.2f} m",
                         fontsize=7.5, loc="left")
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(CLAB[c] + "\ny [m]", fontsize=8)
    fig.suptitle(title + "   (black = ground truth, dotted = planned path, colour = estimate; seed 0)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def error_time(D, keys, path, title):
    fig, axs = plt.subplots(2, 3, figsize=(15, 7), squeeze=False, sharey=True)
    for ax, c in zip(axs.ravel(), CONDS):
        for k in keys:
            t, _, _, _, eh = D.track(k, c)
            ax.plot(t, eh, color=COL.get(k, INK2), lw=1.0, label=LAB.get(k, k))
        ax.set_yscale("log")
        style(ax, CLAB[c])
        ax.set_xlabel("time [s]")
    axs[0, 0].set_ylabel("horizontal error [m] (log)")
    axs[1, 0].set_ylabel("horizontal error [m] (log)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.suptitle(title + " (seed 0, MC sample 0)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=min(4, len(keys)))
    save(fig, path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- sections
def dead_reckoning(D):
    out = RES / "dead_reckoning"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "table.csv", table_rows(D, ["dr"]))
    L = text_table(D, ["dr"], "Dead reckoning (thrust model + AHRS + pressure), horizontal RMSE [m], mean +- std over "
                              f"seeds {D.seeds}")
    L += ["", "Final error [m]: " + "  ".join(f"{CLAB[c]}: {D.stat('dr', c, 'end')[0]:.1f}" for c in CONDS),
          "Mean thruster power [W]: " + "  ".join(f"{CLAB[c]}: {D.power(c):.1f}" for c in CONDS)]
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    bars(D, ["dr"], out / "fig_rmse.png", "Dead reckoning: horizontal RMSE per condition")
    xy_grid(D, ["dr"], out / "fig_xy.png", "Dead reckoning")
    error_time(D, ["dr"], out / "fig_error_vs_time.png", "Dead reckoning: horizontal error vs time")


def drupt_section(D):
    out = RES / "drupt"
    out.mkdir(parents=True, exist_ok=True)
    keys = [f"drupt_m{m}" for m in MASSES]
    paper = [f"drupt_paper_m{m}" for m in MASSES]
    LAB.update({f"drupt_paper_m{m}": f"Drupt as in the paper (IMUs at nodes 1/14, no filter), {m} kg" for m in MASSES})
    write_csv(out / "table.csv", table_rows(D, keys + paper))
    L = text_table(D, keys + paper, f"Drupt et al. (2024) baseline, horizontal RMSE [m], mean +- std over seeds {D.seeds}")
    L += ["", "Best configuration per condition (IMU nodes, filter window):"]
    for m in MASSES:
        L.append(f"  {m} kg: " + "; ".join(f"{CLAB[c]} -> {D.best[(c, m)]}" for c in CONDS))
    L += ["", "Mean thruster power [W] (no ballast -> ballast):"]
    for c in CONDS:
        L.append(f"  {CLAB[c]:22s} " + "  ".join(f"{m:3.1f} kg: {D.power(c, m):5.1f} ({100 * (D.power(c, m) / D.power(c) - 1):+.0f} %)"
                                               for m in [0.0] + list(MASSES)))
    L += ["", "Mean max deviation of the true cable from Drupt's two straight lines [m]:"]
    for c in CONDS:
        L.append(f"  {CLAB[c]:22s} " + "  ".join(f"{m} kg: {D.power(c, m, 'cable_dev_m'):.2f}" for m in MASSES))
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    bars(D, keys + paper, out / "fig_rmse.png", "Drupt baseline: horizontal RMSE per condition")
    for k in keys:
        xy_grid(D, [k], out / f"fig_xy_{k.split('_')[1]}.png", LAB[k])
    error_time(D, keys, out / "fig_error_vs_time.png", "Drupt: horizontal error vs time")
    # cable side view, seed 0, middle of the mission
    from drupt import model as Mo
    fig, axs = plt.subplots(len(MASSES), len(CONDS), figsize=(3.4 * len(CONDS), 3.0 * len(MASSES)), squeeze=False)
    for i, m in enumerate(MASSES):
        for j, c in enumerate(CONDS):
            ax = axs[i, j]
            s = D.sb[(c, m)]
            A, E = s["nodes"][0], s["nodes"][-1]
            hz = (E[:2] - A[:2]) / np.linalg.norm(E[:2] - A[:2])
            h = lambda P: (P[..., :2] - A[:2]) @ hz                               # noqa: E731
            ax.plot(h(s["cable"]), s["cable"][:, 2], color=INK, lw=1.8, label="true cable")
            ax.plot(h(s["ballast"]), s["ballast"][2], "v", color=COL[f"drupt_m{m}"], ms=9, label="ballast")
            t = s["tan"]
            Eh, l12 = Mo.estimate(t[None, 1], t[None, 14], np.array([E[2]]), A, 15.0)
            Bh = A + l12[0, 0] * t[1] / np.linalg.norm(t[1])
            pts = np.array([A, Bh, Eh[0]])
            ax.plot(h(pts), pts[:, 2], "--", color=COL[f"drupt_m{m}"], lw=1.3, label="Drupt model")
            style(ax, f"{m} kg, {CLAB[c]}")
            ax.title.set_fontsize(8)
            ax.tick_params(labelsize=7)
    axs[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("True cable vs Drupt's two straight branches (side view, seed 0, mid-mission, true IMU angles)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "fig_cable_shape.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def optimize_section(D):
    out = RES / "optimize"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "table.csv", table_rows(D, OPT_KEYS))
    L = text_table(D, OPT_KEYS, f"Optimize, horizontal RMSE [m], mean +- std over seeds {D.seeds}")
    L += ["", "stage 1 = IMUs (both cable ends) + pressure + DR + inextensible cable (SOCP)",
          "stage 2 = stage 1 + water current as unknown + spline along the cable + constant-velocity prior",
          "", "Stage 2 vs stage 1 (change of RMSE):"]
    for sp in (1, 2):
        L.append(f"  IMU every {sp} m: " + "  ".join(
            f"{CLAB[c]}: {100 * (D.stat(f'opt_stage2_{sp}m', c)[0] / D.stat(f'opt_stage1_{sp}m', c)[0] - 1):+.0f} %"
            for c in CONDS))
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    bars(D, OPT_KEYS, out / "fig_rmse.png", "Optimize: stage 1 vs stage 2, IMU every 1 m vs 2 m", log=False)
    for k in OPT_KEYS:
        xy_grid(D, [k], out / f"fig_xy_{k[4:]}.png", LAB[k])
    error_time(D, OPT_KEYS, out / "fig_error_vs_time.png", "Optimize: horizontal error vs time")


def compare_section(D):
    out = RES / "compare"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["dr", "drupt_m0.2", "drupt_m1.0"] + OPT_KEYS
    write_csv(out / "table.csv", table_rows(D, keys))
    # markdown table
    md = ["# Comparison: dead reckoning vs Drupt vs Optimize", "",
          f"Area A, seeds {D.seeds}, hw noise, real sensor sampling. Horizontal RMSE of the ROV (m, mean ± std over "
          "seeds) and mean thruster power (W). Drupt: best IMU position × filter per condition.", "",
          "| Method | " + " | ".join(CLAB[c] for c in CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for k in keys:
        mass = float(k.split("_m")[1]) if k.startswith("drupt") else 0.0
        md.append(f"| {LAB[k]} | " + " | ".join(
            f"{D.stat(k, c)[0]:.2f} ± {D.stat(k, c)[1]:.2f} m · {D.power(c, mass):.1f} W" for c in CONDS) + " |")
    md += ["", "Ratio Drupt (best config) / Optimize stage 2 (1 m):", "",
           "| Ballast | " + " | ".join(CLAB[c] for c in CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for m in MASSES:
        md.append(f"| {m} kg | " + " | ".join(
            f"{D.stat(f'drupt_m{m}', c)[0] / D.stat('opt_stage2_1m', c)[0]:.1f}×" for c in CONDS) + " |")
    (out / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    bars(D, keys, out / "fig_rmse.png", "All methods: horizontal RMSE per condition (mean +- std over seeds)")
    # power
    fig, ax = plt.subplots(figsize=(11, 4.2))
    cats = [(0.0, "no ballast (DR, Optimize)", COL["opt_stage2_1m"])] + \
           [(m, f"{m} kg ballast (Drupt)", COL[f"drupt_m{m}"]) for m in MASSES]
    x = np.arange(len(CONDS))
    bw = 0.8 / len(cats)
    for i, (m, lab, col) in enumerate(cats):
        xi = x + (i - (len(cats) - 1) / 2) * bw
        pv = [D.power(c, m, "P_thr_fl_W") + D.power(c, m, "P_thr_fr_W") + D.power(c, m, "P_thr_tail_W") for c in CONDS]
        ph = [D.power(c, m, "P_thr_sl_W") + D.power(c, m, "P_thr_sr_W") for c in CONDS]
        ax.bar(xi, ph, bw * 0.92, color=col, label=lab + ": horizontal thrusters")
        ax.bar(xi, pv, bw * 0.92, bottom=ph, color=col, hatch="///", edgecolor="white", lw=0,
               label=lab + ": vertical thrusters")
    ax.set_xticks(x, [CLAB[c].replace(", ", "\n") for c in CONDS])
    ax.set_ylabel("mean electrical power of the thrusters [W]")
    style(ax, "Thruster power (motor + prop model)")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, out / "fig_power.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # accuracy vs power
    fig, ax = plt.subplots(figsize=(8, 5))
    mk = dict(zip(CONDS, ("o", "s", "^", "P", "D", "v")))
    for k in keys:
        mass = float(k.split("_m")[1]) if k.startswith("drupt") else 0.0
        for c in CONDS:
            ax.scatter(D.power(c, mass), D.stat(k, c)[0], color=COL[k], marker=mk[c], s=45, zorder=3)
    for c in CONDS:
        ax.scatter([], [], color=INK2, marker=mk[c], label=CLAB[c])
    for k in keys:
        ax.scatter([], [], color=COL[k], marker="s", label=LAB[k])
    ax.set_yscale("log")
    ax.set_xlabel("mean thruster power [W]")
    ax.set_ylabel("horizontal RMSE [m] (log)")
    style(ax, "Accuracy vs thruster power (lower-left is better)")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, out / "fig_accuracy_vs_power.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    xy_grid(D, ["dr", "drupt_m0.2", "drupt_m1.0", "opt_stage1_1m", "opt_stage2_1m", "opt_stage2_2m"],
            out / "fig_xy_grid.png", "Trajectories")
    error_time(D, ["dr", "drupt_m0.2", "drupt_m1.0", "opt_stage1_1m", "opt_stage2_1m", "opt_stage2_2m"],
               out / "fig_error_vs_time.png", "Horizontal error vs time")
    print("\n".join(md))


def report(args):
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK2, "text.color": INK})
    with open(RES / "cache.pkl", "rb") as f:
        D = Data(pickle.load(f))
    dead_reckoning(D)
    drupt_section(D)
    optimize_section(D)
    compare_section(D)
    print(f"report written to {RES}")
