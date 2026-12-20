"""Noisy sensor data as received by the laptop on the vessel, built from a clean simulation log."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from estimation.data import Run, quat_to_mat
from estimation.dead_reckoning import _rotz, dead_reckon_full, heading_error
from estimation.noise import NoiseConfig, SensorTiming, hold, perturb_node_tangents
from estimation.timing import rov_telemetry, tether_streams


@dataclass
class Measurements:
    tangent: np.ndarray      # (F, N, 3) measured node tangents
    depth: np.ndarray        # (F, N)     measured node depths (tip from the ROV pressure sensor)
    R_hat: np.ndarray        # (F, 3, 3)  ROV attitude from the AHRS
    dr_pos: np.ndarray       # (F, 3)     DR baseline position of the ROV reference point


def measure(run: Run, run_dr: Run, noise: NoiseConfig, port: np.ndarray, rng: np.random.Generator,
            full: Run | None = None, timing: SensorTiming | None = None) -> Measurements:
    """Noisy sensor data on the evaluation grid `run`, as received by the laptop on the vessel.

    With `timing` (and the full-rate log `full`), every stream is sample-and-hold at its
    real rate with its latency (noise.SensorTiming); otherwise ideal instantaneous samples.
    DR is integrated on the finer `run_dr` grid from the ROV telemetry."""
    r_tan, r_dep, r_ahrs, r_dr = rng.spawn(4)
    if timing is not None and full is not None:
        quat, z_nodes = tether_streams(run, full, timing)
        rov_quat = hold(full.t, full.rov_quat, run.t, timing.rov_hz, timing.rov_latency)
        z_rov = hold(full.t, full.rov_pos[:, 2], run.t, timing.rov_hz, timing.rov_latency)
        run_dr = rov_telemetry(run_dr, full, timing)
        tangent_true, R_rov = quat_to_mat(quat)[..., :, 0], quat_to_mat(rov_quat)
    else:
        z_nodes, z_rov = run.node_pos[..., 2], run.rov_pos[:, 2]
        tangent_true, R_rov = run.node_tangent, run.rov_R
    tangent = perturb_node_tangents(tangent_true, noise, r_tan)
    depth = z_nodes + r_dep.standard_normal(z_nodes.shape) * noise.node_depth
    R_hat = _rotz(heading_error(run, "ahrs", noise, r_ahrs)) @ R_rov
    z_rov = z_rov + r_dep.standard_normal(len(run.t)) * noise.rov_depth
    depth[:, -1] = z_rov + (R_hat @ port)[:, 2]
    dr = dead_reckon_full(run_dr, "thrust_model", "ahrs", noise, r_dr)
    dr_pos = np.stack([np.interp(run.t, run_dr.t, dr.pos[:, k]) for k in range(3)], axis=1)
    return Measurements(tangent, depth, R_hat, dr_pos)
