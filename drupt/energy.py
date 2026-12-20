"""Thruster torque, electrical power and energy from a simulation log.

Per thruster and sample, from the actual thrust T (N) and the motor + prop model of sim/motors.py:
    omega = sqrt(|T| / k)          k = k_fwd, or k_fwd * reverse_ratio in the weak direction
    Q     = c_q omega^2            prop torque = motor shaft torque (N m), c_q = K_Q rho D^5 / (2 pi)^2
    I     = Q / K_t + I_0          motor current (K_t = 1 / K_v in SI), 0 when the prop is stopped
    V     = omega / K_v + I R      terminal voltage
    P     = V I                    electrical power drawn from the ESC (ESC losses neglected)
Energy = integral of the summed P over the mission. Same equations as sim/motors.py.
"""

from __future__ import annotations

import numpy as np

from sim.config import RHO_WATER, default_thrusters
from sim.motors import RPM_PER_RADS, k_thrust


def thruster_power(run) -> dict:
    specs = default_thrusters()
    T = run.thrust                                            # (T, n)
    if T.shape[1] != len(specs):
        raise ValueError("thrust log does not match sim.config.default_thrusters()")
    k_fwd = np.array([k_thrust(s) for s in specs])
    k = np.where(np.sign(T) == np.array([s.forward_sign for s in specs]), k_fwd,
                 k_fwd * np.array([s.prop.reverse_ratio for s in specs]))
    w = np.sqrt(np.abs(T) / k)                               # rad/s
    cq = np.array([s.prop.k_q * RHO_WATER * s.prop.diameter ** 5 / (2 * np.pi) ** 2 for s in specs])
    kv = np.array([s.motor.kv / RPM_PER_RADS for s in specs])          # (rad/s)/V
    R = np.array([s.motor.r_internal for s in specs])
    I0 = np.array([s.motor.i_noload for s in specs])
    Q = cq * w ** 2
    I = np.where(w > 1e-3, Q * kv + I0, 0.0)
    P = (w / kv + I * R) * I
    return dict(names=[s.name for s in specs], omega=w, torque=Q, current=I, power=P)


def energy_summary(run, t_max: float | None = None) -> dict:
    """Mission window (settle_time .. mission_done). Returns scalars for CSV/report."""
    t0 = float(run.config["settle_time"])
    t1 = float(run.t[np.argmax(run.mission_done)]) if run.mission_done.any() else float(run.t[-1])
    if t_max is not None:
        t1 = min(t1, t0 + t_max)
    sel = (run.t >= t0) & (run.t <= t1)
    tp = thruster_power(run)
    t = run.t[sel]
    P = tp["power"][sel]
    E = np.trapezoid(P.sum(1), t) if hasattr(np, "trapezoid") else np.trapz(P.sum(1), t)
    out = dict(mission_s=float(t1 - t0), energy_J=float(E), mean_power_W=float(E / (t1 - t0)))
    for i, n in enumerate(tp["names"]):
        out[f"P_{n}_W"] = float(P[:, i].mean())
        out[f"Q_{n}_mNm"] = float(1e3 * tp["torque"][sel, i].mean())
        out[f"T_{n}_N"] = float(np.abs(run.thrust[sel, i]).mean())
    return out
