"""Main study: DR vs Drupt vs Optimize, 16 tether IMUs at 1 m spacing (both cable ends).

    python -m experiments.study --stage simulate     # 30 free-cable + 60 ballast runs -> data/v2/
    python -m experiments.study --stage evaluate     # MC evaluation -> results/cache.pkl
    python -m experiments.study --stage report       # tables + figures -> results/<method>/, results/compare/

Conditions: lawnmower and figure-eight in area A, mean current
0 / 0.1 / 0.2 m/s, seeds 0-4; hw noise, real sensor sampling, Monte-Carlo runs.

Methods
  dead_reckoning   thrust model + AHRS (+ pressure for z)                    free cable
  drupt            sliding ballast 0.2 / 1.0 kg + 2 cable IMUs, closed form   ballast runs
                   (best of 3 IMU positions x filter 0/2/5/10 s per condition, i.e. favourable to Drupt)
  optimize stage1  IMUs (incl. both cable ends) + pressure + DR + inextensible cable (SOCP)   free cable
  optimize stage2  stage1 + water current as unknown + spline (along the cable) + constant-velocity
                   prior (in time)                                                           free cable
  each Optimize stage with IMUs every 1 m (16) and every 2 m (9: s = 0, 2, ..., 14, 15 m).
"""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TETHER_DATA_DIR", ROOT / "data" / "v2"))   # override to read existing logs elsewhere
RES = ROOT / "results"
AREA = (6.0, 11.0, -4.0, 4.0)
CONDITIONS = [  # key, pattern, current speed, label
    ("lawn_u0.0", "lawnmower", 0.0, "lawnmower, calm"),
    ("lawn_u0.1", "lawnmower", 0.1, "lawnmower, 0.1 m/s"),
    ("lawn_u0.2", "lawnmower", 0.2, "lawnmower, 0.2 m/s"),
    ("f8_u0.0", "figure8", 0.0, "figure-8, calm"),
    ("f8_u0.1", "figure8", 0.1, "figure-8, 0.1 m/s"),
    ("f8_u0.2", "figure8", 0.2, "figure-8, 0.2 m/s"),
]
DURATION = {"lawnmower": 300.0, "figure8": 340.0}
SEEDS = (0, 1, 2, 3, 4)
MASSES = (0.2, 1.0)
DRUPT_PAIRS = ((1, 14), (2, 13), (4, 11))    # cable IMU nodes (1 m spacing; node 15 = cable end at the ROV)
DRUPT_FILTERS = (0.0, 2.0, 5.0, 10.0)        # s, centred moving average (0 = raw closed form, as in the paper)
OPT = [("stage1", 1), ("stage1", 2), ("stage2", 1), ("stage2", 2)]


def log_path(cond, seed, mass=None):
    sub = "free" if mass is None else f"ballast_m{mass:.1f}"
    return DATA / sub / f"{cond}_s{seed}.npz"


# --------------------------------------------------------------------------- simulate
def simulate(args):
    todo = []
    for cond, pattern, sp, _ in CONDITIONS:
        if cond not in getattr(args, "conds", [cond]):          # subset used by scripts/quick_check.py
            continue
        for s in args.seeds:
            for mass in (None,) + tuple(getattr(args, "masses", MASSES)):
                out = log_path(cond, s, mass)
                if out.exists():
                    continue
                cmd = [sys.executable, "-m", "sim.run_sim", "--duration", str(DURATION[pattern]), "--seed", str(s),
                       "--current-speed", str(sp), "--pattern", pattern, "--area", *map(str, AREA), "--out", str(out)]
                if mass is not None:
                    cmd += ["--ballast", "--ballast-mass", str(mass)]
                todo.append((cmd, out.with_suffix(".log")))
    todo.sort(key=lambda c: "--ballast" not in c[0])          # slow ballast runs first
    print(f"simulate: {len(todo)} runs, {args.jobs} in parallel", flush=True)

    def run(c):
        c[1].parent.mkdir(parents=True, exist_ok=True)
        with open(c[1], "w", encoding="utf-8") as f:
            code = subprocess.call(c[0], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"  {'ok ' if code == 0 else 'ERR'} {c[1].parent.name}/{c[1].stem}", flush=True)
        return code
    with ThreadPoolExecutor(args.jobs) as ex:
        codes = list(ex.map(run, todo))
    bad = [str(l) for (c, l), k in zip(todo, codes) if k]
    if bad:
        raise RuntimeError(f"failed: {bad}")


# --------------------------------------------------------------------------- estimators
def node_idx(n_nodes, spacing_m):
    if spacing_m == 1:
        return np.arange(n_nodes)
    return np.array(sorted(set(range(0, n_nodes - 1, int(spacing_m))) | {n_nodes - 1}))


def optimize(run, meas, port, stage, spacing):
    from estimation import wls
    idx = node_idx(run.node_pos.shape[1], spacing)
    dt = float(np.median(np.diff(run.t)))
    w = wls.WLSWeights(sigma_depth=0.01)
    if stage == "stage2":
        w = replace(w, **wls.CURRENT_AWARE, **wls.SPLINE)
    w = replace(w, sigma_dr_step=w.sigma_dr_rate * dt)
    tip_dr = wls.tip_from_rov(meas.dr_pos, meas.R_hat, port)
    nodes = wls.estimate(meas.tangent[:, idx], meas.depth[:, idx], run.s[idx], run.node_pos[0, 0], "bisector_chord",
                         w, dr_delta=np.diff(tip_dr, axis=0), window=max(2, int(round(w.window_s / dt))),
                         first_method=None, last_method=None, inextensible=True, dt=dt)
    return wls.rov_from_tip(nodes[:, -1], meas.R_hat, port)


def drupt(run, meas, port, pair, filt):
    from drupt import model as M
    from drupt.compare import smooth
    from estimation import wls
    E, _ = M.estimate(meas.tangent[:, pair[0]], meas.tangent[:, pair[1]], meas.depth[:, -1], run.node_pos[0, 0],
                      run.config["tether"]["length"])
    p = wls.rov_from_tip(E, meas.R_hat, port)
    return smooth(p, run.t, filt) if filt > 0 else p


# --------------------------------------------------------------------------- evaluate
def errors(run, p):
    eh = np.linalg.norm((p - run.rov_pos)[:, :2], axis=1)
    return float(np.sqrt(np.mean(eh ** 2))), float(eh[-1]), eh


def eval_free(job):
    cond, seed, mc = job
    from experiments.measurements import measure
    from drupt.compare import _prep
    from drupt.energy import energy_summary
    from estimation.noise import PRESETS, TIMING
    full, run, rdr, rf = _prep(log_path(cond, seed))
    port = np.asarray(full.config["rov"]["tether_port"], float)
    acc = {k: [] for k in ["dr"] + [f"opt_{st}_{sp}m" for st, sp in OPT]}
    keep = {}
    for k in range(mc):
        m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([seed, k]), rf, TIMING["hw"])
        est = {"dr": m.dr_pos}
        for st, sp in OPT:
            est[f"opt_{st}_{sp}m"] = optimize(run, m, port, st, sp)
        for key, p in est.items():
            r, e, eh = errors(run, p)
            acc[key].append((r, e))
            if k == 0:
                keep[key] = (p.astype(np.float32), eh.astype(np.float32))
    rows = [dict(cond=cond, seed=seed, mass=0.0, method=key, rmse=float(np.mean([a[0] for a in v])),
                 end=float(np.mean([a[1] for a in v]))) for key, v in acc.items()]
    sample = dict(t=run.t - run.t[0], truth=run.rov_pos.astype(np.float32), wp=run.waypoints, est=keep) if seed == 0 else None
    return rows, dict(cond=cond, seed=seed, mass=0.0, **energy_summary(full)), sample


def eval_ballast(job):
    cond, seed, mass, mc = job
    from experiments.measurements import measure
    from drupt.compare import _prep
    from drupt.energy import energy_summary
    from estimation.noise import PRESETS, TIMING
    full, run, rdr, rf = _prep(log_path(cond, seed, mass))
    port = np.asarray(full.config["rov"]["tether_port"], float)
    acc = {(pr, f): [] for pr in DRUPT_PAIRS for f in DRUPT_FILTERS}
    tr = {}
    for k in range(mc):
        m = measure(run, rdr, PRESETS["hw"], port, np.random.default_rng([seed, k]), rf, TIMING["hw"])
        for pr in DRUPT_PAIRS:
            for f in DRUPT_FILTERS:
                p = drupt(run, m, port, pr, f)
                r, e, eh = errors(run, p)
                acc[(pr, f)].append((r, e))
                if k == 0:
                    tr[(pr, f)] = (p.astype(np.float32), eh.astype(np.float32))
    rows = [dict(cond=cond, seed=seed, mass=mass, method=f"drupt_{pr[0]}-{pr[1]}_f{f:g}",
                 rmse=float(np.mean([a[0] for a in v])), end=float(np.mean([a[1] for a in v])))
            for (pr, f), v in acc.items()]
    st = straightness(run)
    sample = dict(t=run.t - run.t[0], truth=run.rov_pos.astype(np.float32), wp=run.waypoints, est=tr,
                  cable=run.cable_pos[len(run.t) // 2], ballast=run.ballast_pos[len(run.t) // 2],
                  tan=run.node_tangent[len(run.t) // 2], nodes=run.node_pos[len(run.t) // 2]) if seed == 0 else None
    return rows, dict(cond=cond, seed=seed, mass=mass, **energy_summary(full), **st), sample


def straightness(run):
    """Max distance of the true cable from Drupt's two straight lines (m)."""
    A, E, B, c = run.node_pos[:, 0], run.node_pos[:, -1], run.ballast_pos, run.cable_pos
    dev = []
    for k in range(0, len(run.t), 5):
        i = int(run.ballast_idx[k])
        def d(P, a, b):
            u = (b - a) / np.linalg.norm(b - a)
            v = P - a
            return np.linalg.norm(v - np.outer(v @ u, u), axis=1).max()
        dev.append(max(d(c[k][:i + 1], A[k], B[k]), d(c[k][i + 1:], B[k], E[k])))
    return dict(cable_dev_m=float(np.mean(dev)))


def evaluate(args):
    RES.mkdir(parents=True, exist_ok=True)
    free = [(c, s, args.mc) for c, *_ in CONDITIONS for s in args.seeds]
    ball = [(c, s, m, args.mc) for c, *_ in CONDITIONS for s in args.seeds for m in MASSES]
    print(f"evaluate: {len(free)} free + {len(ball)} ballast logs, {args.jobs} processes", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        out_f = list(ex.map(eval_free, free))
        out_b = list(ex.map(eval_ballast, ball))
    cache = dict(rows=[r for o in out_f + out_b for r in o[0]], energy=[o[1] for o in out_f + out_b],
                 samples_free={k[0]: o[2] for k, o in zip(free, out_f) if o[2] is not None},
                 samples_ball={(k[0], k[2]): o[2] for k, o in zip(ball, out_b) if o[2] is not None})
    with open(RES / "cache.pkl", "wb") as f:
        pickle.dump(cache, f)
    print("evaluate: done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("all", "simulate", "evaluate", "report"), default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    if args.stage in ("all", "simulate"):
        simulate(args)
    if args.stage in ("all", "evaluate"):
        evaluate(args)
    if args.stage in ("all", "report"):
        from experiments.study_report import report
        report(args)


if __name__ == "__main__":
    main()
