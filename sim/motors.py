"""Brushless (outrunner) motor + propeller model for the CPS5 thrusters.

The thrust limits are derived from motor data (KV, winding resistance,
no-load current, ESC current limit) and propeller coefficients, instead of
being hand-picked:

  motor      Kt = 60 / (2*pi*KV)                [N*m/A]   (= 1 / Kv in rad/s/V)
             I(w) = min((V - w/Kv) / R, I_max)   (voltage- or current-limited)
             Q_m(w) = Kt * (I(w) - I0)
  propeller  T = K_T * rho * n^2 * D^4,  Q = K_Q * rho * n^2 * D^5,  n = w / (2*pi)

The maximum (bollard) thrust is the speed where Q_m(w) = Q_prop(w). In water an
air-hobby motor is almost always *current*-limited, i.e. it runs far below its
no-load speed KV*V.

  T = k_thrust * w*|w|,   k_thrust = K_T * rho * D^4 / (2*pi)^2
  reaction torque / thrust = K_Q * D / K_T  [m]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RHO_WATER, ThrusterSpec

RPM_PER_RADS = 60.0 / (2 * np.pi)


@dataclass
class ThrusterLimits:
    t_fwd: float        # max thrust in the propeller's efficient direction (N, > 0)
    t_rev: float        # max thrust in the reverse direction (N, > 0)
    omega_max: float    # prop speed at max forward thrust (rad/s)
    current: float      # motor current at that point (A)
    voltage: float      # terminal voltage needed (V)
    limited_by: str     # "current" or "voltage"

    @property
    def rpm_max(self) -> float:
        return self.omega_max * RPM_PER_RADS


def k_thrust(spec: ThrusterSpec, rho: float = RHO_WATER) -> float:
    """T = k * w|w| in the forward direction (N / (rad/s)^2)."""
    return spec.prop.k_t * rho * spec.prop.diameter**4 / (2 * np.pi) ** 2


def torque_ratio(spec: ThrusterSpec) -> float:
    """Propeller reaction torque per unit thrust (N*m / N)."""
    return spec.prop.k_q * spec.prop.diameter / spec.prop.k_t


def operating_point(spec: ThrusterSpec, rho: float = RHO_WATER) -> ThrusterLimits:
    """Bollard-pull operating point at full throttle (bisection on prop speed)."""
    mo, pr = spec.motor, spec.prop
    kv_rad = mo.kv / RPM_PER_RADS              # (rad/s) / V
    kt = 1.0 / kv_rad                          # N*m/A
    cq = pr.k_q * rho * pr.diameter**5 / (2 * np.pi) ** 2   # Q = cq * w^2

    def current(w):
        return min((spec.supply_voltage - w / kv_rad) / mo.r_internal, mo.i_max)

    def excess_torque(w):
        return kt * (current(w) - mo.i_noload) - cq * w**2

    lo, hi = 0.0, spec.supply_voltage * kv_rad     # no-load speed bounds the root
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if excess_torque(mid) > 0:
            lo = mid
        else:
            hi = mid
    w = 0.5 * (lo + hi)
    i = current(w)
    v = w / kv_rad + i * mo.r_internal
    t_fwd = k_thrust(spec, rho) * w**2
    return ThrusterLimits(t_fwd=t_fwd, t_rev=pr.reverse_ratio * t_fwd, omega_max=w, current=i,
                          voltage=v, limited_by="current" if i >= mo.i_max - 1e-9 else "voltage")


def thrust_range(spec: ThrusterSpec) -> tuple[float, float]:
    """(lo, hi) thrust along the actuator (site z) axis, honouring forward_sign."""
    lim = operating_point(spec)
    if spec.forward_sign > 0:
        return -lim.t_rev, lim.t_fwd
    return -lim.t_fwd, lim.t_rev


def describe(specs: list[ThrusterSpec]) -> str:
    rows = [f"{'thruster':9s} {'motor':22s} {'D[mm]':>5s} {'T_fwd[N]':>8s} {'T_rev[N]':>8s} "
            f"{'rpm':>6s} {'I[A]':>5s} {'V[V]':>5s} {'P_el[W]':>7s} {'k_thrust':>9s}  limit"]
    for s in specs:
        lim = operating_point(s)
        rows.append(f"{s.name:9s} {s.motor.model:22s} {s.prop.diameter*1e3:5.1f} {lim.t_fwd:8.2f} "
                    f"{lim.t_rev:8.2f} {lim.rpm_max:6.0f} {lim.current:5.1f} {lim.voltage:5.1f} "
                    f"{lim.current*lim.voltage:7.1f} {k_thrust(s):9.2e}  {lim.limited_by}")
    return "\n".join(rows)
