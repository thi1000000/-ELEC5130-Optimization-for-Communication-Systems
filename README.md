# Tether-based ROV localization as a convex program (QP → SOCP)

[![Demo: dead reckoning, Drupt et al. and the proposed estimator on a lawnmower survey](media/demo.gif)](media/demo.mp4)

*Lawnmower survey in a 0.2 m/s current (click for the full video, 46 s). Left: the true cable, the estimated cable and the IMU + pressure nodes. Right: the ROV track seen from above and the horizontal error over time. Dead reckoning (blue) drifts by tens of metres and Drupt et al. with a 1 kg ballast (purple) has an error of about 1 m, while the proposed estimator (green, stage 2 with a node every 1 m) stays within about 0.3 m.*

A small underwater vehicle (ROV) is localized from low-cost IMU + pressure nodes placed along its 15 m tether.
Each cable segment is predicted from the tangents measured at its two ends (bisector–chord model, exact for a circular arc), so all residuals are affine in the node positions and the estimate is a convex weighted least-squares problem (QP).
The inextensible cable adds the cones ‖p_j − p_{j−1}‖₂ ≤ L_j, which gives a second-order cone program (SOCP), solved with CVXPY/Clarabel and with an ADMM solver written for this project.
The method is compared in MuJoCo simulation with dead reckoning and with the sliding-ballast method of Drupt et al. [1].

Two versions of the estimator are evaluated, each with a node every 1 m (16 IMUs) or every 2 m (9 IMUs):

- **Stage 1:** segments, depth, dead-reckoning increments and cones; 10 s batches.
- **Stage 2:** stage 1 plus the water current as an unknown (one vector per 20 s), a C² spline penalty along the cable and a constant-velocity prior in time; 60 s batches.

## Repository structure

| Folder | Content |
|---|---|
| `configs/` | experiment settings as JSON, exported from the code (see `configs/README.md`) |
| `model/` | MuJoCo scene, ROV URDF and meshes |
| `sim/` | simulation: scene, hydrodynamics, current field, motors, thrusters, controller, logging |
| `estimation/` | log loader, noise and timing models, dead reckoning, segment models, QP/SOCP and ADMM |
| `drupt/` | Drupt et al. baseline: sliding ballast, closed-form estimator, thruster energy |
| `experiments/` | main study, report tables, causal mode, constraint analysis, solver validation |
| `figures/` | figures of the report |
| `media/` | demo video and its preview |
| `scripts/` | config export, full and quick reproduction, comparison with the reference |
| `tests/` | unit tests |
| `results/reference/` | reference tables and figures |

Simulation logs (`data/`) and new results (`results/`) are created by the scripts and are not tracked.

## Installation

Python 3.11 was used for the reference results.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The ADMM x-update uses CHOLMOD (`scikit-sparse`); pip usually cannot build it on Windows, so use `conda install -c conda-forge scikit-sparse` there (without it the code falls back to sparse LU and says so).

**MuJoCo must be 3.x** (`>=3.2,<4`): version 4.0 removed the `<composite>` element used for the cable.
The code was run on Windows 11. The `.sh` scripts are provided for Linux and macOS, but were not tested there.

## Quick check

```bash
python -m pytest -q
```

Expected: **16 passed, 4 skipped**. The skipped tests need the log `data/run_s0.npz`, which is not distributed.
Create it with `python -m tests.make_test_log` (about 5 minutes) to obtain 20 passed.

## Quick reproduction (about 10 minutes)

```bash
bash scripts/reproduce_quick.sh                                          # Linux / macOS
powershell -ExecutionPolicy Bypass -File scripts/reproduce_quick.ps1     # Windows
```

This runs the tests, simulates two logs (lawnmower, 0.1 m/s, seed 0; free cable and 1.0 kg ballast), evaluates
every method with 2 noise draws, and validates the ADMM solver against CVXPY on the same log.
Expected horizontal RMSE:

| Method | RMSE [m] |
|---|---|
| Dead reckoning | 16.292 |
| Stage 1, 1 m | 0.165 |
| Stage 1, 2 m | 0.285 |
| Stage 2, 1 m | 0.162 |
| Stage 2, 2 m | 0.259 |
| Drupt, 1.0 kg (IMUs at nodes 2 and 13, 5 s filter) | 0.395 |

These numbers are for one seed and 2 draws, so they differ from the five-seed means below.
They are stored in `results/reference/quick_rmse.csv`; the script prints the differences.

## Reproduce the main results

```bash
bash scripts/reproduce_all.sh 4                                                  # 4 parallel jobs
powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1 -Jobs 4
```

The steps can also be run one by one, in this order. Times are approximate, for a laptop with 4 jobs.

| Step | Command | Config | Output | Time |
|---|---|---|---|---|
| (a) simulate 90 logs | `python -m experiments.study --stage simulate --jobs 4` | `sim_default`, `study`, `drupt` | `data/v2/` (about 2.7 GB) | 2.5 h |
| (b) evaluate DR, Drupt, stages 1–2 | `python -m experiments.study --stage evaluate --jobs 4` | `study`, `noise_hw`, `timing_hw`, `estimators`, `drupt` | `results/cache.pkl` | 45 min |
| (b) tables | `python -m experiments.study --stage report` | – | `results/{dead_reckoning,drupt,optimize,compare}/` | 1 min |
| (b) causal mode | `python -m experiments.study_extras --stage causal --jobs 4` | `estimators` | `results/extras/causal.pkl` | 2 h |
| (c) cones and multipliers λ | `python -m experiments.study_extras --stage constraints --jobs 4` | `estimators` | `results/extras/constraints.pkl` | 5 min |
| (b, c) tables | `python -m experiments.study_extras --stage report` | – | `results/extras/*.md` | < 1 min |
| (d) KKT, duality gap, ADMM vs CVXPY | `python -m experiments.convergence --cvxpy` | `estimators` | `results/validation/` | < 1 min |
| (d2) ADMM x-update timing, CHOLMOD vs SuperLU, and causal wall time | `python -m scripts.backend_benchmark --causal` | `estimators` | `results/validation/backend_benchmark.md` | a few minutes |
| (e) figures | `python -m figures.make_paper_figures` and `python -m figures.render_scene` | – | `results/figures/` | 2 min |
| compare with reference | `python -m scripts.compare_reference` | – | printed | – |

Runs of about 1× real time dominate step (a); finished logs are skipped, so it can be interrupted and resumed.
To read logs stored elsewhere in steps (b)–(e), set the environment variable `TETHER_DATA_DIR` to the folder that contains `free/`, `ballast_m0.2/` and `ballast_m1.0/`.

### Tables and figures

| Report | Result | Reference file | Step |
|---|---|---|---|
| Table 1 | Residuals of the optimization problem (definitions, not a result) | `estimation/wls.py`, `configs/estimators.json` | – |
| Table 2 | RMSE (and thruster power), all methods and conditions | `compare/table.md` | (a), (b) |
| Table 3 | Batch vs causal | `extras/causal.md` | (a), (b) |
| Tables 4, 5 | QP vs SOCP; problem size and solve time | `extras/constraints.md` | (a), (c) |
| Table 6 | KKT residuals, duality gap, ADMM vs CVXPY; the "Time ADMM / CVXPY" row is from the Cholesky vs SuperLU benchmark (median of 5 runs, one thread, conda env listed in the file) | `validation/kkt.md`, `validation/backend_benchmark.md` | (a), (d), (d2) |
| Fig. 1 | Concept | `figures/fig01_concept.png` | (e) |
| Fig. 2 | Simulation view | `figures/fig_sim_rov_tether.png` | (e) |
| Fig. 3 | Cable segment models | `figures/fig_segment_models.png` | (e) |
| Fig. 4 | Residuals of the estimator | `figures/fig02_residuals.png` | (e) |
| Fig. 5 | RMSE of all methods | `figures/fig03_rmse.png` | (a), (b), (e) |
| Fig. 6 | Error vs time | `figures/fig_error_vs_time.png` | (a), (b), (e) |
| Fig. 7 | Estimated trajectories, all methods | `figures/fig_xy_grid.png` | (a), (b) |
| Fig. 8 | Ballasted cable vs the two-branch model | `figures/fig04_drupt_cable_shape.png` | (a), (b), (e) |
| Fig. 9 | Accuracy vs thruster power | `figures/fig05_accuracy_vs_power.png` | (a), (b), (e) |
| Fig. 10 | Batch vs causal, all methods | `figures/fig_batch_vs_causal.png` | (a), (b), (e) |
| Fig. 11 | QP stretch and multipliers λ_j(t) | `figures/fig06_constraints_duals.png` | (a), (c), (e) |
| Fig. 12 | ADMM convergence | `figures/fig07_admm_convergence.png` | (a), (e) |
| – | Dead reckoning; Drupt (best and paper configuration); stage 1 vs 2 | `dead_reckoning/`, `drupt/`, `optimize/report.txt` | (a), (b) |
| – | RMSE and energy for each seed | `per_seed_rmse.csv`, `per_seed_energy.csv` | (a), (b) |

All reference files are relative to `results/reference/`, except those of Table 1, which are relative to the repository root.
File names do not follow the figure numbers of the report; use the first column to find a figure.
The scripts write new figures to `results/figures/`, except Fig. 7, which `python -m experiments.study --stage report` writes to `results/compare/fig_xy_grid.png`.
In figure labels, "[8]" is Drupt et al.

### Expected results

Horizontal RMSE of the ROV [m], mean over 5 seeds and 10 noise draws (`results/reference/compare/table.md`):

| Method | Lawnmower, calm | 0.1 m/s | 0.2 m/s | Figure-8, calm | 0.1 m/s | 0.2 m/s |
|---|---|---|---|---|---|---|
| Dead reckoning | 1.77 | 17.54 | 33.67 | 2.14 | 21.54 | 39.91 |
| Drupt, 0.2 kg ballast | 0.57 | 1.35 | 2.78 | 0.59 | 1.52 | 3.35 |
| Drupt, 1.0 kg ballast | 0.35 | 0.47 | 0.81 | 0.34 | 0.47 | 0.96 |
| Stage 1, 1 m | 0.45 | 0.20 | 0.22 | 0.42 | 0.24 | 0.23 |
| Stage 1, 2 m | 1.34 | 0.35 | 0.36 | 1.19 | 0.41 | 0.37 |
| **Stage 2, 1 m** | **0.36** | **0.19** | **0.18** | **0.32** | **0.25** | **0.18** |
| Stage 2, 2 m | 1.21 | 0.29 | 0.28 | 0.92 | 0.36 | 0.27 |

For Drupt, the best of 12 configurations (3 IMU position pairs × 4 filter settings) is taken for each condition, which favours that baseline.
In calm water the 1.0 kg ballast is about as accurate as stage 2, but the thrusters then draw about 27 W instead of 4–5 W.

## Notes and assumptions

- Simulation only. Logs are noise-free; sensor noise, sampling rates and latencies are added afterwards, with the random generator seeded by `[seed, draw]`.
- The ROV controller uses the true position (sampled at 10 Hz), so control is separated from localization. Errors are measured against the true trajectory, not the planned path.
- The vessel is fixed at the origin and its position is known exactly.
- Dead reckoning starts from the true state and uses the simulator's vehicle parameters with random errors (see `configs/noise_hw.json`).
- Drag, propeller and motor coefficients are approximate values, not measurements of the real vehicle.
- Sensor nodes have no mass or drag of their own in the simulation.
- The current estimated by stage 2 is an apparent current: it also absorbs errors of the thrust model.

## References

1. J. Drupt, C. Viel, C. Dune, V. Hugel, "ROV localization using ballasted umbilical equipped with IMUs," *IEEE Journal of Oceanic Engineering*, vol. 50, no. 2, 2025. doi:10.1109/JOE.2024.3467448
2. S. Boyd, L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004.
3. S. Diamond, S. Boyd, "CVXPY: A Python-embedded modeling language for convex optimization," *Journal of Machine Learning Research*, 2016.
4. P. J. Goulart, Y. Chen, "Clarabel: An interior-point solver for conic programs with quadratic objectives," *Mathematical Programming Computation*, 2026. doi:10.1007/s12532-026-00320-7
5. S. Boyd et al., "Distributed optimization and statistical learning via the alternating direction method of multipliers," *Foundations and Trends in Machine Learning*, 2011.
6. E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," IROS, 2012.
