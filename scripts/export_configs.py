"""Export every experiment setting to configs/*.json, read directly from the code (nothing is typed here).

    python -m scripts.export_configs
"""

from __future__ import annotations

import inspect
import json
import platform
import re
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drupt import compare, model
from estimation import wls
from estimation.noise import PRESETS, TIMING
from experiments import study, study_extras
from sim.config import RHO_WATER, G, SimConfig
from sim.motors import k_thrust, thrust_range
from sim.run_sim import Simulation

OUT = Path(__file__).resolve().parents[1] / "configs"


def defaults(fn) -> dict:
    return {k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not p.empty}


def from_source(fn, pattern: str) -> list[float]:
    """Numeric literals of `fn` that match `pattern` (one capture group)."""
    found = [float(v) for v in re.findall(pattern, inspect.getsource(fn))]
    if not found:
        raise RuntimeError(f"pattern {pattern!r} not found in {fn.__name__}")
    return found


def cli_default(module, option: str):
    return from_source(module.main, rf'"{option}", type=\w+, default=([\d.]+)')[0]


def default_socp_solver() -> str:
    """Solver that CVXPY selects by default for a least-squares objective with second-order cones."""
    import cvxpy as cp
    x = cp.Variable(3)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 1)), [cp.norm(x, 2) <= 1])
    prob.solve()
    return prob.solver_stats.solver_name


def write(name: str, data) -> None:
    text = json.dumps(data, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    (OUT / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"configs/{name}.json")


def sim_default() -> dict:
    cfg = SimConfig()
    opt = Simulation(cfg).model.opt
    lo_hi = {}
    for s in cfg.thrusters:
        lo, hi = thrust_range(s)[:2]
        lo_hi[s.name] = dict(min_N=float(lo), max_N=float(hi), k_thrust=float(k_thrust(s)))
    return dict(physics=dict(timestep_s=opt.timestep, rho_water=RHO_WATER, gravity=G), **asdict(cfg),
                derived_thrust_limits=lo_hi)


def study_grid() -> dict:
    n = len(study.CONDITIONS) * len(study.SEEDS)
    return dict(
        conditions=[dict(key=k, mission=p, mean_current_m_s=u, duration_s=study.DURATION[p])
                    for k, p, u, _ in study.CONDITIONS],
        seeds=study.SEEDS, area_x0_x1_y0_y1_m=study.AREA, ballast_masses_kg=study.MASSES,
        simulations=dict(free_cable=n, with_ballast=n * len(study.MASSES), total=n * (1 + len(study.MASSES))),
        monte_carlo_draws=int(cli_default(study, "--mc")),
        monte_carlo_draws_causal=int(cli_default(study_extras, "--mc")),
        noise_rng="numpy.random.default_rng([seed, draw])", noise="noise_hw.json", timing="timing_hw.json",
        rates_hz=dict(zip(("evaluation", "dead_reckoning"), from_source(compare._prep, r"lr / (\d+)"))))


def estimators() -> dict:
    """Weights exactly as assembled by experiments.study_extras.setup (same as study.optimize)."""
    n_nodes = SimConfig().tether.n_intervals + 1
    F = 10
    rate = from_source(compare._prep, r"lr / (\d+)")[0]
    run = SimpleNamespace(node_pos=np.zeros((F, n_nodes, 3)), t=np.arange(F) / rate)
    meas = SimpleNamespace(dr_pos=np.zeros((F, 3)), R_hat=np.tile(np.eye(3), (F, 1, 1)))
    call = inspect.getsource(study.optimize)
    admm = defaults(wls.solve_soc_admm)
    variants = {}
    for stage, spacing in study.OPT:
        idx, dt, w, _, frames = study_extras.setup(run, meas, np.zeros(3), stage, spacing)
        variants[f"{stage}_{spacing}m"] = dict(
            imu_spacing_m=spacing, n_imus=len(idx), node_arclength_m=idx, frame_dt_s=round(dt, 6),
            batch_frames=frames, weights={k: round(v, 9) if isinstance(v, float) else v for k, v in asdict(w).items()},
            estimates_current=w.current_window_s is not None, spline=w.sigma_spline is not None,
            constant_velocity_prior=w.sigma_acc is not None,
            causal_update_s=round(dt, 6) if stage == "stage1" else study_extras.UPDATE_S)
    return dict(
        segment_model=re.search(r'"(bisector\w*)"', call).group(1),
        inextensibility_soc="inextensible=True" in call,
        variants=variants,
        solvers=dict(
            batch=dict(qp="scipy.sparse.linalg.spsolve", socp=defaults(wls.estimate)["soc_solver"],
                       socp_backend=default_socp_solver()),
            causal=dict(socp="admm"),
            admm=dict(rho=f"{from_source(wls.solve_soc_admm, r'rho = ([0-9.]+) [*]')[0]} * median(diag(A^T A))",
                      tol_m=admm["tol"], max_iter=admm["max_iter"])))


def drupt_cfg() -> dict:
    b = asdict(SimConfig().ballast)
    radius = defaults(model.estimate)["r"]
    return dict(ballast_masses_kg=study.MASSES, ballast={k: b[k] for k in ("density", "cd", "area", "stop_nodes")},
                imu_node_pairs_tried=study.DRUPT_PAIRS, filter_windows_s_tried=study.DRUPT_FILTERS,
                selection="best pair x filter per condition and mass (mean RMSE over seeds)",
                model_used="NP (two straight branches)" if radius == 0 else "P (pulley)",
                pulley_radius_used_m=radius, pulley_radius_of_P_model_m=b["pulley_radius"])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    write("sim_default", sim_default())
    write("study", study_grid())
    write("noise_hw", asdict(PRESETS["hw"]))
    write("timing_hw", asdict(TIMING["hw"]))
    write("estimators", estimators())
    write("drupt", drupt_cfg())
    pk = ("mujoco", "numpy", "scipy", "cvxpy", "clarabel", "matplotlib", "pillow", "pytest")
    write("environment", dict(python=platform.python_version(), packages={p: version(p) for p in pk}))


if __name__ == "__main__":
    main()
