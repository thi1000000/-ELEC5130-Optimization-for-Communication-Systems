# Experiment settings

These files are exported from the code by `python -m scripts.export_configs`. They document the settings;
the programs read the code, so to change a setting, edit the code and export again.

| File | Content | Defined in |
|---|---|---|
| `sim_default.json` | tether, ROV, motors, propellers, current, waves, mission, controller, sensor and control rates, solver, timestep | `SimConfig` in `sim/config.py`; timestep in `model/mjcf/cps5_water.xml` |
| `study.json` | missions, currents, seeds, ballast masses, survey area, durations, Monte-Carlo draws | top of `experiments/study.py`; draws for the causal mode in `experiments/study_extras.py` |
| `noise_hw.json` | sensor noise preset of the study | `PRESETS["hw"]` in `estimation/noise.py` |
| `timing_hw.json` | sensor rates and latencies seen by the estimator | `TIMING["hw"]` in `estimation/noise.py` |
| `estimators.json` | stages 1 and 2 at 1 m and 2 m: batch and current windows, weights, segment model, cones, solvers | `WLSWeights`, `CURRENT_AWARE`, `SPLINE`, `solve_soc_admm` in `estimation/wls.py`; assembled in `experiments/study.py` |
| `drupt.json` | ballast, IMU positions and filters tried, estimator model | `BallastConfig` in `sim/config.py`; `DRUPT_PAIRS`, `DRUPT_FILTERS` in `experiments/study.py` |
| `environment.json` | Python and package versions of the reference results | installed packages |

`study.json` overrides the mission pattern, mean current, duration, seed and ballast of `sim_default.json` for each run.

## Main estimator weights (`estimators.json`)

| Name | Meaning | Unit |
|---|---|---|
| `sigma_seg` | segment model error per metre of cable | m/m |
| `sigma_depth` | pressure depth | m |
| `sigma_dr_rate`, `sigma_dr_step` | dead-reckoning velocity error; the same per frame | m/s; m |
| `window_s` | batch length | s |
| `current_window_s` | duration of one current unknown (`null`: current not estimated) | s |
| `sigma_current_change` | change of the current between windows | m/s |
| `sigma_spline` | C² spline residual (scaled by the node spacing in the code) | – |
| `sigma_acc` | constant-velocity prior, second difference per frame | m |
| `sigma_vel` | zero-velocity prior (`null`: not used) | m |
