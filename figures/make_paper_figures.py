"""Figures of the report -> results/figures/

    python -m figures.make_paper_figures            # all figures
    python -m figures.make_paper_figures --only residuals segment

Style: no titles inside figures (the caption carries them), panel labels (a), (b), ...,
math notation via mathtext, one font family, sizes chosen for a 6.5 in wide figure (single-column
report page) so that 8-9 pt text stays readable when inserted at full text width.

Inputs (no re-simulation): results/cache.pkl (study), results/extras/constraints.pkl and causal.pkl
(study_extras), data/v2/free/lawn_u0.0_s0.npz (ADMM convergence), figures/assets/
concept_sketch.png (concept sketch). Reference number [8] in the labels is Drupt et al. in the report.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
W = 6.5                                   # figure width [in] = text width
INK, INK2, GRID = "#111111", "#555555", "#e3e3e3"
COL = {"dr": "#2a78d6", "drupt_m0.2": "#eb6834", "drupt_m1.0": "#6250d6",
       "opt_stage1_1m": "#17becf", "opt_stage1_2m": "#eda100", "opt_stage2_1m": "#008300", "opt_stage2_2m": "#e34948"}
LAB = {"dr": "Dead reckoning",
       "drupt_m0.2": "Drupt, 0.2 kg ballast",
       "drupt_m1.0": "Drupt, 1.0 kg ballast",
       "opt_stage1_1m": "Stage 1, 1 m (16 IMUs)",
       "opt_stage1_2m": "Stage 1, 2 m (9 IMUs)",
       "opt_stage2_1m": "Stage 2, 1 m (16 IMUs)",
       "opt_stage2_2m": "Stage 2, 2 m (9 IMUs)"}
KEYS = ["dr", "drupt_m0.2", "drupt_m1.0", "opt_stage1_1m", "opt_stage1_2m", "opt_stage2_1m", "opt_stage2_2m"]
CLAB_SHORT = {"lawn_u0.0": "Lawnmower\ncalm", "lawn_u0.1": "Lawnmower\n0.1 m/s", "lawn_u0.2": "Lawnmower\n0.2 m/s",
              "f8_u0.0": "Figure-8\ncalm", "f8_u0.1": "Figure-8\n0.1 m/s", "f8_u0.2": "Figure-8\n0.2 m/s"}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "mathtext.fontset": "dejavusans",
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "lines.linewidth": 1.2})


def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, name, tight=True):
    OUT.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.savefig(OUT / name)
    else:
        from matplotlib.transforms import Bbox
        w, h = fig.get_size_inches()
        fig.savefig(OUT / name, bbox_inches=Bbox([[0, 0], [w, h]]))
    plt.close(fig)
    print("->", OUT / name)


# ----------------------------------------------------------------------------------------- 1 concept
def fig_concept():
    from PIL import Image
    img = np.asarray(Image.open(ROOT / "figures" / "assets" / "concept_sketch.png").convert("RGB"))
    h, w, _ = img.shape
    cut = int(0.5 * w)                                   # the two sketches sit side by side
    left, right = img[:, :cut], img[:, cut:]
    fig, axs = plt.subplots(1, 2, figsize=(W, W / 2 * h / cut + 0.35), gridspec_kw=dict(wspace=0.04))
    for ax, im, lab in ((axs[0], left, "(a) Sliding ballast, two IMUs [8]"),
                        (axs[1], right, "(b) Free tether with sensor nodes (ours)")):
        ax.imshow(im)
        ax.set_axis_off()
        ax.text(0.5, -0.04, lab, transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
    save(fig, "fig01_concept.png")


# ----------------------------------------------------------------------------------------- segment models
def fig_segment():
    from estimation.tether_model import segment_vectors
    R, L = 2.0, 2.4
    th = L / R
    phi = np.linspace(0, th, 200)
    arc = np.c_[R * np.sin(phi), -R * (1 - np.cos(phi))]
    ta = np.array([1.0, 0.0, 0.0])
    tb = np.array([np.cos(th), 0.0, -np.sin(th)])
    pa, pb = arc[0], arc[-1]
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.9))
    ax.plot(arc[:, 0], arc[:, 1], color=INK, lw=2.2, label="true cable (circular arc, length $L$)", zorder=2)
    items = (("start", "#e8602c", r"straight, as in [8]: $L\,\mathbf{t}_a$"),
             ("bisector", "#1baf7a", r"bisector: $L\,\mathbf{b}$"),
             ("bisector_chord", "#d99a00", r"bisector-chord: $L\,\mathrm{sinc}(\theta/2)\,\mathbf{b}$"))
    for m, col, lab in items:
        d = segment_vectors(ta[None], tb[None], np.array([L]), m)[0]
        ax.annotate("", xy=(pa[0] + d[0], pa[1] + d[2]), xytext=pa,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0,
                                    mutation_scale=9), zorder=3)
        ax.plot([], [], color=col, lw=1.6, label=lab)
    for p, t, name, off in ((pa, ta, r"$\mathbf{t}_a$", (0.0, 0.10)), (pb, tb, r"$\mathbf{t}_b$", (0.12, -0.02))):
        tip = (p[0] + 0.55 * t[0], p[1] + 0.55 * t[2])
        ax.annotate("", xy=tip, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#c2185b", lw=1.2,
                                                           shrinkA=0, shrinkB=0, mutation_scale=8), zorder=4)
        ax.text(tip[0] + off[0], tip[1] + off[1], name, color="#c2185b", fontsize=9, ha="center", va="center")
    ax.plot(*pa, "o", color=INK, ms=5, zorder=5)
    ax.plot(*pb, "o", color=INK, ms=5, zorder=5)
    ax.text(pa[0] - 0.08, pa[1] - 0.02, "node $a$", ha="right", va="center", fontsize=8)
    ax.text(pb[0] - 0.12, pb[1] - 0.02, "node $b$", ha="right", va="center", fontsize=8)
    ax.text(1.55, -0.55, rf"$\theta = {np.degrees(th):.0f}^\circ$", fontsize=8, color=INK2)
    ax.set(xlim=(-0.55, 2.7), ylim=(-2.0, 0.35), xlabel="$x$ [m]", ylabel="$z$ [m]")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.6)
    save(fig, "fig_segment_models.png")


# ----------------------------------------------------------------------------------------- residual diagram
def fig_residuals():
    from matplotlib.patches import FancyArrowPatch, Rectangle
    C_SEG, C_SPL, C_DEP, C_DR, C_TIME, C_IMU = "#d99a00", "#6250d6", "#2a78d6", "#d62728", "#1b9e77", "#2e7d32"
    fig = plt.figure(figsize=(W, 3.8))
    ax = fig.add_axes([0.02, 0.37, 0.96, 0.62])
    ax2 = fig.add_axes([0.02, 0.0, 0.96, 0.32])
    for a in (ax, ax2):
        a.set_axis_off()

    # ---- (a) one time step
    n = 16
    s = np.linspace(0, 1, n)
    x = 0.8 + 13.0 * s
    z = -3.4 * np.sin(np.pi * s * 0.88) - 0.5 * s
    ax.axhline(0, color="#9ec5f4", lw=1.6, zorder=1)
    ax.text(16.3, 0.1, "water surface", color=C_DEP, fontsize=7.5, ha="right", va="bottom")
    ax.add_patch(Rectangle((0.15, 0.0), 1.3, 0.32, color="#555555", zorder=2))
    ax.text(0.8, 0.42, r"vessel (GPS): anchor $\mathbf{p}_0$ known", fontsize=7.5, ha="left", va="bottom")
    ax.plot(x, z, color=INK, lw=1.8, zorder=2)
    for j in range(n):
        ax.plot(x[j], z[j], "o", color=C_IMU, ms=5.5, zorder=5)
        dx = np.gradient(x)[j]
        dz = np.gradient(z)[j]
        t = np.array([dx, dz]) / np.hypot(dx, dz)
        ax.annotate("", xy=(x[j] + 0.5 * t[0], z[j] + 0.5 * t[1]), xytext=(x[j], z[j]),
                    arrowprops=dict(arrowstyle="-|>", color=C_IMU, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0),
                    zorder=4)
        nrm = np.array([t[1], -t[0]])                        # outward normal (below the sag)
        if j == n - 1:
            nrm = np.array([-0.55, -1.0])                     # last node: label below-left, clear of the ROV box
        ax.text(x[j] + 0.4 * nrm[0], z[j] + 0.4 * nrm[1], f"{j}", fontsize=6.5, color=INK2,
                ha="center", va="center")
    ax.add_patch(Rectangle((x[-1] - 0.02, z[-1] - 0.22), 1.0, 0.42, color="#bdbdb0", zorder=3))
    ax.text(x[-1] + 0.2, z[-1] - 0.32, "ROV\n(AHRS, pressure)", fontsize=7.5, ha="left", va="top")
    ax.plot(7.4, -0.6, "o", color=C_IMU, ms=5.5)
    ax.annotate("", xy=(7.9, -0.6), xytext=(7.4, -0.6),
                arrowprops=dict(arrowstyle="-|>", color=C_IMU, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text(8.05, -0.6, r"node $j$ (IMU + pressure), tangent $\mathbf{t}_j$ = data", fontsize=7.5,
            color=C_IMU, va="center")

    # (3) depth: dotted line from surface to node 3, label to the right of the line
    jd = 3
    ax.plot([x[jd], x[jd]], [0, z[jd]], ls=":", color=C_DEP, lw=1.2, zorder=1)
    ax.text(x[jd] + 0.15, z[jd] / 2 + 0.1, "(3) depth: $z_j$ = pressure\n      at every node", fontsize=7.5,
            color=C_DEP, va="center")
    # (1) segment between nodes 6 and 7: chord arrow + label below
    j1 = 7
    ax.add_patch(FancyArrowPatch((x[j1 - 1], z[j1 - 1]), (x[j1], z[j1]), arrowstyle="<->", mutation_scale=8,
                                 color=C_SEG, lw=2.2, zorder=6))
    xm, zm = (x[j1 - 1] + x[j1]) / 2, (z[j1 - 1] + z[j1]) / 2
    ax.plot([xm, xm], [zm - 0.15, -4.2], color=C_SEG, lw=0.8)
    ax.text(xm + 0.3, -4.45, r"(1) segment: $\mathbf{p}_j-\mathbf{p}_{j-1} = L_j\,\mathrm{sinc}(\theta_j/2)\,\mathbf{b}_j$",
            fontsize=7.5, color=C_SEG, va="center", ha="right")
    # (2) spline on the triple 10-11-12: shaded band + label below right
    js = 11
    sl = slice(js - 1, js + 2)
    ax.plot(x[sl], z[sl], color=C_SPL, lw=6, alpha=0.3, solid_capstyle="round", zorder=1)
    xm2, zm2 = (x[js - 1] + x[js]) / 2, (z[js - 1] + z[js]) / 2
    ax.plot([xm2, xm2], [zm2 - 0.25, -4.05], color=C_SPL, lw=0.8)
    ax.text(xm2 - 0.3, -4.45, "(2) $C^2$ spline on nodes $j-1, j, j+1$\n      (soft penalty, $j = 2,\\dots,n-1$)",
            fontsize=7.5, color=C_SPL, va="center", ha="left")
    ax.set_xlim(-0.2, 16.4)
    ax.set_ylim(-4.85, 0.8)
    ax.set_aspect("equal")
    ax.text(-0.2, 0.8, "(a)", fontsize=9, fontweight="bold", va="top")

    # ---- (b) across time steps
    ks = np.arange(5)
    rows = [(2.0, "tip node $n$"), (1.0, "node $j$")]
    for yv, lab in rows:
        ax2.plot(ks, [yv] * 5, color="#999999", lw=0.8, zorder=1)
        ax2.plot(ks, [yv] * 5, "o", color=C_IMU, ms=5.5, zorder=3)
        ax2.text(-0.25, yv, lab, ha="right", va="center", fontsize=8)
    for k in range(4):
        ax2.add_patch(FancyArrowPatch((k + 0.06, 2.0), (k + 0.94, 2.0), arrowstyle="-|>", mutation_scale=8,
                                      color=C_DR, lw=1.3, zorder=2))
    ax2.text(2.0, 2.28, r"(5) dead reckoning + current: $\mathbf{p}_n[k+1]-\mathbf{p}_n[k]"
             r" = \Delta\mathbf{p}_{\mathrm{DR}}[k] + \mathbf{u}_w\,\Delta t$  ($\mathbf{u}_w$ unknown, one per 20 s)",
             ha="center", va="bottom", fontsize=7.5, color=C_DR)
    ax2.plot([1, 3], [1.0, 1.0], color=C_TIME, lw=5, alpha=0.35, solid_capstyle="round", zorder=2)
    ax2.text(2.0, 0.72, r"(4) temporal smoothing: $\mathbf{p}_j[k+1]-2\mathbf{p}_j[k]+\mathbf{p}_j[k-1] \approx 0$",
             ha="center", va="top", fontsize=7.5, color=C_TIME)
    for k, lab in zip(ks, ["$k-2$", "$k-1$", "$k$", "$k+1$", "$k+2$"]):
        ax2.text(k, 0.12, lab, ha="center", va="center", fontsize=8)
    ax2.text(2.0, -0.18, "time step", ha="center", va="center", fontsize=8, color=INK2)
    ax2.set_xlim(-2.0, 4.6)
    ax2.set_ylim(-0.35, 2.75)
    ax2.text(-2.0, 2.75, "(b)", fontsize=9, fontweight="bold", va="top")
    save(fig, "fig02_residuals.png")


# ----------------------------------------------------------------------------------------- study data
def load_data():
    from experiments.study_report import Data
    with open(ROOT / "results" / "cache.pkl", "rb") as f:
        return Data(pickle.load(f))


def fig_rmse(D):
    from experiments.study_report import CONDS
    fig, ax = plt.subplots(figsize=(W, 2.7))
    x = np.arange(len(CONDS))
    bw = 0.84 / len(KEYS)
    for i, k in enumerate(KEYS):
        ms = [D.stat(k, c) for c in CONDS]
        ax.bar(x + (i - (len(KEYS) - 1) / 2) * bw, [m for m, _ in ms], bw * 0.9, yerr=[s for _, s in ms],
               color=COL[k], label=LAB[k], capsize=1.2, error_kw=dict(lw=0.6, ecolor="#444444"))
    ax.set_yscale("log")
    ax.set_xticks(x, [CLAB_SHORT[c] for c in CONDS])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Horizontal RMSE [m]")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=1.0, handlelength=1.0)
    save(fig, "fig03_rmse.png")


def fig_drupt_cable(D):
    from drupt import model as Mo
    conds = ["lawn_u0.0", "lawn_u0.1", "lawn_u0.2"]
    masses = (0.2, 1.0)
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.6), sharex=True, sharey=True)
    for i, m in enumerate(masses):
        for j, c in enumerate(conds):
            ax = axs[i, j]
            s = D.sb[(c, m)]
            A, E = s["nodes"][0], s["nodes"][-1]
            hz = (E[:2] - A[:2]) / np.linalg.norm(E[:2] - A[:2])
            h = lambda P: (P[..., :2] - A[:2]) @ hz          # noqa: E731
            col = COL[f"drupt_m{m}"]
            ax.plot(h(s["cable"]), s["cable"][:, 2], color=INK, lw=1.5, label="true cable")
            t = s["tan"]
            Eh, l12 = Mo.estimate(t[None, 1], t[None, 14], np.array([E[2]]), A, 15.0)
            Bh = A + l12[0, 0] * t[1] / np.linalg.norm(t[1])
            pts = np.array([A, Bh, Eh[0]])
            ax.plot(h(pts), pts[:, 2], "--", color=col, lw=1.2, label="two-branch model [8]")
            ax.plot(h(s["ballast"]), s["ballast"][2], "v", color=col, ms=6, label="ballast")
            ax.set_aspect("equal", adjustable="box")
            if i == 0:
                ax.set_title(CLAB_SHORT[c].replace("\n", ", "), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{m} kg ballast\n$z$ [m]")
            if i == 1:
                ax.set_xlabel("Horizontal distance [m]")
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=INK, lw=1.5), Line2D([], [], color="#777777", ls="--", lw=1.2),
          Line2D([], [], ls="", marker="v", color="#777777", ms=6)]
    l1 = ["true cable", "two-branch model of [8]", "ballast (colour: 0.2 kg / 1.0 kg)"]
    fig.legend(h1, l1, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "fig04_drupt_cable_shape.png")


def fig_accuracy_power(D):
    from experiments.study_report import CONDS
    fig = plt.figure(figsize=(W, 3.0))
    ax = fig.add_axes([0.09, 0.14, 0.52, 0.83])
    mk = dict(zip(CONDS, ("o", "s", "^", "P", "D", "v")))
    for k in KEYS:
        mass = float(k.split("_m")[1]) if k.startswith("drupt") else 0.0
        for c in CONDS:
            ax.scatter(D.power(c, mass), D.stat(k, c)[0], color=COL[k], marker=mk[c], s=22, zorder=3,
                       edgecolors="white", linewidths=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("Mean thruster power [W]")
    ax.set_ylabel("Horizontal RMSE [m]")
    from matplotlib.lines import Line2D
    hm = [Line2D([], [], ls="", marker="s", color=COL[k], ms=5, label=LAB[k]) for k in KEYS]
    hc = [Line2D([], [], ls="", marker=mk[c], color="#666666", ms=5, label=CLAB_SHORT[c].replace("\n", ", "))
          for c in CONDS]
    l1 = ax.legend(handles=hm, title="Method", loc="upper left", bbox_to_anchor=(1.01, 1.02), title_fontsize=7.5, borderaxespad=0)
    ax.add_artist(l1)
    ax.legend(handles=hc, title="Condition", loc="upper left", bbox_to_anchor=(1.01, 0.42), title_fontsize=7.5, borderaxespad=0)
    save(fig, "fig05_accuracy_vs_power.png", tight=False)


def fig_error_time(D):
    from experiments.study_report import CONDS
    keys = ["dr", "drupt_m0.2", "drupt_m1.0", "opt_stage1_1m", "opt_stage2_1m", "opt_stage2_2m"]
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharey=True)
    for ax, c in zip(axs.ravel(), CONDS):
        for k in keys:
            t, truth, wp, p, eh = D.track(k, c)
            ax.plot(t - t[0], eh, color=COL[k], lw=0.8, label=LAB[k])
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 2e2)
        ax.set_title(CLAB_SHORT[c].replace("\n", ", "), fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("Time [s]")
    for ax in axs[:, 0]:
        ax.set_ylabel("Horizontal error [m]")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    save(fig, "fig_error_vs_time.png")


def fig_batch_causal():
    from experiments.study import CONDITIONS
    with open(ROOT / "results" / "extras" / "causal.pkl", "rb") as f:
        rows = pickle.load(f)
    conds = [c for c, *_ in CONDITIONS]
    # rows: list of dicts with method, cond, seed, mode ('batch'|'causal'), rmse
    meths = [m for m in ["drupt_m0.2", "drupt_m1.0", "opt_stage1_1m", "opt_stage1_2m", "opt_stage2_1m", "opt_stage2_2m"]
             if any(r.get("method") == m or r.get("key") == m for r in rows)]
    key = "method" if "method" in rows[0] else "key"
    fig, ax = plt.subplots(figsize=(W, 2.6))
    x = np.arange(len(conds))
    bw = 0.84 / (2 * len(meths))
    seeds = sorted({r["seed"] for r in rows})

    def stat(m, mode, c):
        g = [r for r in rows if r[key] == m and r["mode"] == mode and r["cond"] == c]
        if "cfg" in g[0]:                       # Drupt: best configuration per condition, as in Table 3
            per = {cf: np.mean([np.mean([r["rmse"] for r in g if r["cfg"] == cf and r["seed"] == s]) for s in seeds])
                   for cf in {r["cfg"] for r in g}}
            return min(per.values())
        return float(np.mean([np.mean([r["rmse"] for r in g if r["seed"] == s]) for s in seeds]))

    for i, m in enumerate(meths):
        for jm, mode in enumerate(("batch", "causal")):
            v = [stat(m, mode, c) for c in conds]
            xi = x + (2 * i + jm - (2 * len(meths) - 1) / 2) * bw
            ax.bar(xi, v, bw * 0.92, color=COL[m], alpha=1.0 if mode == "batch" else 0.45,
                   hatch=None if mode == "batch" else "////", edgecolor="white" if mode == "batch" else COL[m],
                   lw=0, label=LAB[m] if mode == "batch" else None)
    ax.set_yscale("log")
    ax.set_xticks(x, [CLAB_SHORT[c] for c in conds])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Horizontal RMSE [m]")
    from matplotlib.patches import Patch
    h, lab = ax.get_legend_handles_labels()
    h += [Patch(color="#888888"), Patch(facecolor="#cccccc", hatch="////", edgecolor="#888888")]
    lab += ["batch (offline)", "causal (real-time)"]
    ax.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=1.0, handlelength=1.2)
    save(fig, "fig_batch_vs_causal.png")


def fig_constraints():
    with open(ROOT / "results" / "extras" / "constraints.pkl", "rb") as f:
        recs = [r for o in pickle.load(f) for r in o]
    names = {"opt_stage1_1m": LAB["opt_stage1_1m"], "opt_stage1_2m": LAB["opt_stage1_2m"],
             "opt_stage2_1m": LAB["opt_stage2_1m"], "opt_stage2_2m": LAB["opt_stage2_2m"]}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.32))
    for key, n in names.items():
        st = np.concatenate([r["stretch"] for r in recs if r["method"] == key])
        axs[0].hist(st, bins=np.linspace(-1.5, 1.2, 109), histtype="step", lw=1.1, color=COL[key], label=n)
    axs[0].axvline(0, color=INK2, lw=0.8, ls="--")
    axs[0].set_yscale("log")
    axs[0].set_xlabel(r"$\|\mathbf{p}_j-\mathbf{p}_{j-1}\| - L_j$ of the QP solution [m]")
    axs[0].set_ylabel("Number of segments")
    axs[0].text(0.58, 0.9, "stretched →", transform=axs[0].transAxes, fontsize=7.5, color=INK2)
    h, lab = axs[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[k], lw=1.2) for k in names]
    fig.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98), handlelength=1.4)
    panel(axs[0], "(a)")
    d = next(r for r in recs if r["duals"] is not None and r["method"] == "opt_stage1_2m")
    im = axs[1].imshow(d["duals"].T, aspect="auto", origin="lower", cmap="magma_r", interpolation="nearest",
                       extent=(d["t"][0] - d["t"][0], d["t"][-1] - d["t"][0], 0.5, d["duals"].shape[1] + 0.5))
    axs[1].grid(False)
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("Segment $j$ (vessel → ROV)")
    cb = fig.colorbar(im, ax=axs[1], pad=0.02)
    cb.set_label(r"$\lambda_j$")
    cb.ax.tick_params(labelsize=7)
    panel(axs[1], "(b)")
    save(fig, "fig06_constraints_duals.png")


def fig_convergence():
    from experiments.convergence import admm_history, build_batch, kkt_check
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=0.3))
    colors = {("stage1", 1): COL["opt_stage1_1m"], ("stage1", 2): COL["opt_stage1_2m"],
              ("stage2", 1): COL["opt_stage2_1m"], ("stage2", 2): COL["opt_stage2_2m"]}
    for (st, spc), col in colors.items():
        A, b, F, n, L, anchor = build_batch("lawn_u0.0", 0, st, spc)
        res = admm_history(A, b, F, n, L, anchor)
        k = kkt_check(A, b, res)
        h = res["hist"]
        it = np.arange(1, len(h["primal"]) + 1)
        lab = LAB[f"opt_{st}_{spc}m"]
        axs[0].semilogy(it, np.maximum(h["primal"], 1e-16), color=col, lw=1.0, label=lab)
        axs[0].semilogy(it, np.maximum(h["dual"], 1e-16), color=col, lw=1.0, ls="--")
        axs[1].semilogy(it, np.maximum(np.abs(h["obj"] - k["g"]) / abs(k["f"]), 1e-16), color=col, lw=1.0)
        print(st, spc, res["iters"])
    axs[0].axhline(1e-6, color=INK2, lw=0.7, ls=":")
    axs[0].text(5, 1.4e-6, "tolerance", fontsize=7, color=INK2, va="bottom")
    axs[0].set(xlabel="ADMM iteration", ylabel="Residual [m]")
    from matplotlib.lines import Line2D
    h0, l0 = axs[0].get_legend_handles_labels()
    h0 += [Line2D([], [], color="#666666"), Line2D([], [], color="#666666", ls="--")]
    l0 += ["primal $\\|G\\mathbf{x}-\\mathbf{c}-\\mathbf{z}\\|_\\infty$", "dual $\\|\\mathbf{z}-\\mathbf{z}^{-}\\|_\\infty$"]
    axs[0].legend(h0, l0, loc="upper right", fontsize=6.5, handlelength=1.4)
    axs[1].set(xlabel="ADMM iteration", ylabel=r"$|f(\mathbf{x}_k)-g(\boldsymbol{\nu}^\star)|\,/\,f^\star$")
    panel(axs[0], "(a)")
    panel(axs[1], "(b)")
    save(fig, "fig07_admm_convergence.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    setup()
    jobs = {"concept": fig_concept, "segment": fig_segment, "residuals": fig_residuals,
            "constraints": fig_constraints, "causal": fig_batch_causal, "convergence": fig_convergence}
    data_jobs = {"rmse": fig_rmse, "drupt": fig_drupt_cable, "power": fig_accuracy_power, "errtime": fig_error_time}
    sel = a.only or list(jobs) + list(data_jobs)
    D = load_data() if any(s in data_jobs for s in sel) else None
    for s in sel:
        (jobs[s]() if s in jobs else data_jobs[s](D))


if __name__ == "__main__":
    main()
