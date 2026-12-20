"""Sensor noise models applied to the clean simulation log.

Keeping noise out of the simulator lets one run be re-used with many noise
levels / seeds. Presets are deliberately simple; tune them to datasheets.

Convention: "*_bias" fields are the std of a constant bias drawn once per
Monte-Carlo run (sign random; node_heading_bias_deg: one bias per node), except
heading_bias_deg (ROV AHRS) which is a fixed value.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np


@dataclass
class NoiseConfig:
    # ---- tether (not used by dead reckoning)
    node_dir_deg: float = 0.0        # legacy: isotropic white tangent-direction error (std, deg)
    # 9-axis node IMU (ICM-20948): tilt from gravity (bounded, small), azimuth from the
    # magnetometer (calibration residual / local disturbance = constant bias per node + white)
    node_tilt_deg: float = 0.0       # white tilt error of the tangent (std, deg)
    node_heading_deg: float = 0.0    # white azimuth error (std, deg)
    node_heading_bias_deg: float = 0.0  # per-node constant azimuth bias (std of the drawn bias, deg)
    node_depth: float = 0.0          # tether pressure-sensor depth error (std, m)
    # ---- ROV depth
    rov_depth: float = 0.0           # ROV depth sensor (std, m)
    # ---- heading from an AHRS (magnetometer-aided): bounded error
    heading_deg: float = 0.0         # white heading error (std, deg)
    heading_bias_deg: float = 0.0    # constant heading bias (deg) - magnetic declination / hard-iron
    # ---- heading from gyro integration (no magnetometer): unbounded drift
    gyro_bias_dps: float = 0.0       # z-gyro bias (std of drawn bias, deg/s)
    gyro_arw: float = 0.0            # angle random walk (deg/sqrt(s))
    # ---- accelerometer (only for IMU double integration)
    accel_bias: float = 0.0          # per-axis bias (std of drawn bias, m/s^2), incl. tilt error * g
    accel_sigma: float = 0.0         # white noise (std per sample, m/s^2)
    # ---- thrust-model velocity estimate (no velocity sensor on the ROV): model mismatch
    thrust_gain_err: float = 0.0     # thrust-curve error (std, fraction)
    drag_err: float = 0.0            # drag-coefficient error (std, fraction)
    added_mass_err: float = 0.0      # added-mass error (std, fraction)


PRESETS = {
    "none": NoiseConfig(),
    "low": NoiseConfig(node_dir_deg=0.5, node_depth=0.01, rov_depth=0.01,
                       heading_deg=0.5, heading_bias_deg=1.0,
                       gyro_bias_dps=0.01, gyro_arw=0.005, accel_bias=0.01, accel_sigma=0.02,
                       thrust_gain_err=0.05, drag_err=0.10, added_mass_err=0.2),
    # Typical low-cost ROV sensor suite (BNO055/MPU-class IMU, Bar30-class depth,
    # thruster model from bench tests). No DVL.
    "medium": NoiseConfig(node_dir_deg=2.0, node_depth=0.03, rov_depth=0.03,
                          heading_deg=2.0, heading_bias_deg=3.0,
                          gyro_bias_dps=0.05, gyro_arw=0.02, accel_bias=0.05, accel_sigma=0.05,
                          thrust_gain_err=0.10, drag_err=0.20, added_mass_err=0.3),
    # Hardware preset used in the study:
    #   tether nodes : ICM-20948 (9-axis, AK09916 magnetometer) + MS5837-30BA
    #   ROV          : Pixhawk / ArduSub EKF3 AHRS (compass close to the motors) + MS5837-30BA
    # MS5837-30BA: 0.2 mbar resolution (~2 mm) at OSR 8192; 1 cm also covers wave-induced
    # pressure fluctuations. Node azimuth bias = magnetometer calibration residual.
    "hw": NoiseConfig(node_tilt_deg=0.5, node_heading_deg=1.0, node_heading_bias_deg=3.0,
                      node_depth=0.01, rov_depth=0.01,
                      heading_deg=2.0, heading_bias_deg=5.0,
                      gyro_bias_dps=0.05, gyro_arw=0.02, accel_bias=0.05, accel_sigma=0.05,
                      thrust_gain_err=0.10, drag_err=0.20, added_mass_err=0.3),
}

@dataclass
class SensorTiming:
    """When does the laptop on the vessel receive each measurement?

    Each stream is sampled at its own rate, delivered after a latency and held
    until the next sample (the estimator only sees the latest delivered value).
    Tether nodes are polled one after another on the bus, so their sampling
    instants are staggered over one period. None = sampled at every log step,
    no latency (ideal).
    """
    tether_hz: float | None = 10.0     # poll rate of each node on the tether bus (ICM-20948 + MS5837)
    tether_latency: float = 0.05       # s, bus + node processing
    rov_hz: float | None = 10.0        # MAVLink stream rate: ATTITUDE, SERVO_OUTPUT_RAW, depth
    rov_latency: float = 0.10          # s, Pixhawk -> Pi 5 -> Ethernet -> laptop


TIMING = {"ideal": SensorTiming(None, 0.0, None, 0.0), "hw": SensorTiming()}


def hold(t_src: np.ndarray, x: np.ndarray, t_query: np.ndarray, rate: float | None, latency: float = 0.0,
         phase: float = 0.0) -> np.ndarray:
    """Value of a sampled stream as seen at times t_query.

    x (T, ...) is the signal on the log grid t_src. The sensor samples it at
    t_src[0] + phase + k / rate, the value is delivered `latency` s later and
    held until the next delivery. Before the first delivery the first sample is used."""
    if rate:
        ts = np.arange(t_src[0] + phase, t_src[-1] + 1e-9, 1.0 / rate)
    else:
        ts = t_src
    src = np.clip(np.searchsorted(t_src, ts - 1e-9), 0, len(t_src) - 1)    # log sample at / after ts
    k = np.searchsorted(ts + latency, np.asarray(t_query) + 1e-9, side="right") - 1
    return x[src[np.clip(k, 0, None)]]


# Fields that matter for dead reckoning (used by the error-budget analysis)
DR_FIELDS = ("rov_depth", "heading_deg", "heading_bias_deg",
             "gyro_bias_dps", "gyro_arw", "accel_bias", "accel_sigma", "thrust_gain_err", "drag_err",
             "added_mass_err")


def only(cfg: NoiseConfig, name: str) -> NoiseConfig:
    """Copy of cfg with every field zero except `name` (one-at-a-time error budget)."""
    zero = {f.name: 0.0 for f in fields(cfg)}
    zero[name] = getattr(cfg, name)
    return replace(cfg, **zero)


def perturb_directions(t: np.ndarray, sigma_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Rotate unit vectors (..., 3) by a small random angle (isotropic, std sigma_deg)."""
    if sigma_deg <= 0:
        return t
    n = rng.standard_normal(t.shape) * np.deg2rad(sigma_deg)
    n -= np.sum(n * t, axis=-1, keepdims=True) * t       # tangent-plane perturbation
    out = t + n
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def perturb_node_tangents(t: np.ndarray, cfg: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    """Measured tether tangents (F, N, 3) from the true ones.

    Azimuth error (rotation about world z) = per-node constant bias + white noise;
    then a small isotropic tilt error; then the legacy isotropic `node_dir_deg`."""
    out = t
    if cfg.node_heading_deg > 0 or cfg.node_heading_bias_deg > 0:
        F, N = t.shape[:2]
        dpsi = np.deg2rad(rng.standard_normal(N) * cfg.node_heading_bias_deg
                          + rng.standard_normal((F, N)) * cfg.node_heading_deg)
        c, s = np.cos(dpsi), np.sin(dpsi)
        out = np.stack([c * t[..., 0] - s * t[..., 1], s * t[..., 0] + c * t[..., 1], t[..., 2]], axis=-1)
    out = perturb_directions(out, cfg.node_tilt_deg, rng)
    return perturb_directions(out, cfg.node_dir_deg, rng)


def add_gaussian(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return x + rng.standard_normal(x.shape) * sigma if sigma > 0 else x
