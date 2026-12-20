"""Dead-reckoning (DR) baselines for the ROV.

DR = integrate an estimated velocity, rotated to the world frame with an
estimated heading:  p(t) = p(t0) + int R_hat(t) v_hat(t) dt ;  z from the depth sensor.

Sensor suite assumed: IMU (gyro, accelerometer, magnetometer) + pressure sensor
on the ROV, NO velocity sensor (no DVL) - as on CPS5 / a stock BlueROV2.

Velocity sources (`velocity=`)
------------------------------
"thrust_model"  the commanded thrust drives a model of the ROV (mass + added
                mass, linear + quadratic drag) -> velocity relative to the
                WATER. Errors: unknown current (the dominant one), model
                mismatch (drag, thrust curve, added mass) and the unmodelled
                tether drag.
"imu"           double integration of the accelerometer. Any bias b gives
                0.5*b*t^2 -> diverges in seconds/minutes; shown for reference.

Heading sources (`heading=`)
----------------------------
"true"          perfect heading (isolates the velocity error)
"ahrs"          magnetometer-aided AHRS: constant bias + white noise (bounded)
"gyro"          integrated z-gyro: bias b_g -> heading error b_g*t (unbounded)

The estimated attitude is R_hat = Rz(dpsi) R_true (roll/pitch are observable
from gravity, so only the heading error is modelled).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Run
from .noise import NoiseConfig

G_VEC = np.array([0.0, 0.0, -9.81])
RHO_WATER = 1000.0
VELOCITY_SOURCES = ("thrust_model", "imu")
HEADING_SOURCES = ("true", "ahrs", "gyro")


@dataclass
class DRResult:
    t: np.ndarray
    pos: np.ndarray          # (T, 3) estimated position
    vel_world: np.ndarray    # (T, 3) estimated world velocity
    heading_err: np.ndarray  # (T,) heading error used (rad)
    v_body: np.ndarray | None = None   # (T, 3) estimated body velocity (not for "imu")


def _rotz(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1
    return R


def heading_error(run: Run, heading: str, noise: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    """Heading error dpsi(t) (rad) of the chosen heading source."""
    n = len(run.t)
    if heading == "true":
        return np.zeros(n)
    if heading == "ahrs":
        return (np.deg2rad(noise.heading_bias_deg)
                + rng.standard_normal(n) * np.deg2rad(noise.heading_deg))
    if heading == "gyro":
        dt = np.diff(run.t)
        b = rng.standard_normal() * np.deg2rad(noise.gyro_bias_dps)
        arw = rng.standard_normal(n - 1) * np.deg2rad(noise.gyro_arw) * np.sqrt(dt)
        return np.concatenate([[0.0], np.cumsum(b * dt + arw)])
    raise ValueError(f"heading must be one of {HEADING_SOURCES}")


def thrust_model_velocity(run: Run, noise: NoiseConfig, rng: np.random.Generator,
                          v0: np.ndarray | None = None) -> np.ndarray:
    """Body-frame velocity relative to the water predicted from the commanded thrust.

    (m + m_A) dv/dt = F_thrust - D_lin v - D_quad |v| v   (per body axis, decoupled)
    The model knows nothing about the current or the tether.
    """
    if run.thrust_cmd is None or run.thrust_B is None or run.rov_mass is None:
        raise ValueError("log has no thrust data - rerun sim.run_sim")
    rc = run.config["rov"]
    e = rng.standard_normal(3)
    gain = 1.0 + e[0] * noise.thrust_gain_err
    drag = 1.0 + e[1] * noise.drag_err
    am = 1.0 + e[2] * noise.added_mass_err
    m_eff = run.rov_mass + am * np.asarray(run.added_mass[:3] if run.added_mass is not None else 0.0)
    d_lin = drag * np.asarray(rc["lin_damp"], float)
    d_quad = drag * 0.5 * RHO_WATER * np.asarray(rc["cd"], float) * np.asarray(rc["area"], float)
    F = gain * run.thrust_cmd @ run.thrust_B[:3].T          # (T, 3) body force
    dt = np.diff(run.t)
    v = np.zeros((len(run.t), 3))
    v[0] = 0.0 if v0 is None else v0
    for k in range(len(dt)):                               # semi-implicit Euler (stable)
        vk = v[k]
        acc = (F[k] - d_quad * np.abs(vk) * vk) / m_eff
        v[k + 1] = (vk + dt[k] * acc) / (1.0 + dt[k] * d_lin / m_eff)
    return v


def dead_reckon_full(run: Run, velocity: str, heading: str, noise: NoiseConfig,
                     rng: np.random.Generator) -> DRResult:
    """Dead reckoning from the first sample of `run` (true initial position/velocity known)."""
    R = run.rov_R
    dpsi = heading_error(run, heading, noise, rng)
    R_hat = _rotz(dpsi) @ R
    v_body = None
    if velocity == "thrust_model":
        v0 = run.rov_vel_body[0] - R[0].T @ run.current_rov[0]
        v_body = thrust_model_velocity(run, noise, rng, v0)
    elif velocity == "imu":
        if run.rov_acc is None:
            raise ValueError("log has no accelerometer data")
        f = run.rov_acc + rng.standard_normal(3) * noise.accel_bias \
            + rng.standard_normal(run.rov_acc.shape) * noise.accel_sigma
        a_w = np.einsum("tij,tj->ti", R_hat, f) + G_VEC
        dt = np.diff(run.t)[:, None]
        v0 = R[0] @ run.rov_vel_body[0]
        v_w = np.vstack([v0, v0 + np.cumsum(0.5 * (a_w[1:] + a_w[:-1]) * dt, axis=0)])
    else:
        raise ValueError(f"velocity must be one of {VELOCITY_SOURCES}")
    if v_body is not None:
        v_w = np.einsum("tij,tj->ti", R_hat, v_body)

    dt = np.diff(run.t)[:, None]
    pos = np.vstack([run.rov_pos[:1], run.rov_pos[0] + np.cumsum(0.5 * (v_w[1:] + v_w[:-1]) * dt, axis=0)])
    pos[:, 2] = run.rov_pos[:, 2] + rng.standard_normal(len(run.t)) * noise.rov_depth   # depth sensor
    return DRResult(run.t, pos, v_w, dpsi, v_body)


# --------------------------------------------------------------------------- #
# Short API for the WLS fused mode (DR increments of the tether tip)
# --------------------------------------------------------------------------- #
def dead_reckon(run: Run, mode: str = "thrust_model", noise: NoiseConfig | None = None,
                rng: np.random.Generator | None = None, heading: str = "ahrs",
                depth_meas: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions (T,3), per-step displacements (T-1,3)). Starts at the true initial position."""
    noise = noise if noise is not None else NoiseConfig()
    rng = rng if rng is not None else np.random.default_rng(0)
    res = dead_reckon_full(run, mode, heading, noise, rng)
    pos = res.pos.copy()
    if depth_meas is not None:
        pos[:, 2] = depth_meas
    return pos, np.diff(pos, axis=0)
