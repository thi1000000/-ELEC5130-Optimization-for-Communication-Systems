"""Thruster model and control allocation.

Physics in MuJoCo: each thruster is a `motor` actuator on a site whose local
z-axis is the propeller axis (taken from the URDF joint frame), so the
actuator force is the thrust T (N) along that axis (plus the prop reaction
torque about it, see scene.py).

Thrust limits and T = k * w * |w| come from the motor + propeller model in
sim/motors.py (asymmetric: the reverse direction is weaker). The commanded
thrust passes through a first-order lag (ESC + motor spin-up).
The propeller joints are spun only for visualisation; they do not create thrust.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .config import SimConfig
from .motors import k_thrust, operating_point, thrust_range, torque_ratio
from .scene import SceneInfo

# Allocation priorities (rows of the body wrench [Fx Fy Fz Mx My Mz]):
# roll/pitch first, then depth, then yaw, then surge/sway. A saturated depth or
# surge demand can therefore never take away attitude / heading authority.
PRIORITY_LEVELS = ([3, 4], [2], [5], [0, 1])


class Thrusters:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, info: SceneInfo, cfg: SimConfig):
        self.m, self.info, self.specs = model, info, cfg.thrusters
        rng = np.array([thrust_range(s) for s in self.specs])
        self.lo, self.hi = rng[:, 0], rng[:, 1]
        self.k_fwd = np.array([k_thrust(s) for s in self.specs])
        self.k_rev = self.k_fwd * np.array([s.prop.reverse_ratio for s in self.specs])
        self.fwd_sign = np.array([s.forward_sign for s in self.specs])
        self.spin = np.array([s.spin_dir for s in self.specs])
        self.tau = np.array([s.time_constant for s in self.specs])
        self.visual_scale = cfg.prop_visual_scale
        self.T = np.zeros(len(self.specs))            # actual (lagged) thrust
        self.B = self.allocation_matrix(data)
        self.B_pinv = np.linalg.pinv(self.B)

    def allocation_matrix(self, data: mujoco.MjData) -> np.ndarray:
        """6 x n map from thrust vector to body-frame wrench [F; tau] about the ROV CoM."""
        mujoco.mj_forward(self.m, data)
        b = self.info.rov_base_id
        R = data.xmat[b].reshape(3, 3)
        com = data.subtree_com[b]
        cols = []
        for sid, s in zip(self.info.thruster_site_ids, self.specs):
            p = R.T @ (data.site_xpos[sid] - com)
            d = R.T @ data.site_xmat[sid].reshape(3, 3)[:, 2]
            ratio = torque_ratio(s) if s.reaction_torque else 0.0
            tau = np.cross(p, d) + s.spin_dir * ratio * d
            cols.append(np.concatenate([d, tau]))
        return np.array(cols).T

    def _max_scale(self, base: np.ndarray, dT: np.ndarray) -> float:
        """Largest s in [0, 1] with lo <= base + s*dT <= hi."""
        s = 1.0
        for b, d, lo, hi in zip(base, dT, self.lo, self.hi):
            if d > 1e-12:
                s = min(s, (hi - b) / d)
            elif d < -1e-12:
                s = min(s, (lo - b) / d)
        return max(s, 0.0)

    def allocate(self, wrench_body: np.ndarray) -> np.ndarray:
        """Prioritised least-squares allocation with saturation.

        Each priority level is allocated with the pseudo-inverse and scaled
        (direction kept) to fit into the thrust left over by higher levels.
        """
        T = np.zeros(len(self.specs))
        for rows in PRIORITY_LEVELS:
            w = np.zeros(6)
            w[rows] = wrench_body[rows]
            dT = self.B_pinv @ w
            T = T + self._max_scale(T, dT) * dT
        return np.clip(T, self.lo, self.hi)

    def omega_from_thrust(self, T: np.ndarray) -> np.ndarray:
        k = np.where(np.sign(T) == self.fwd_sign, self.k_fwd, self.k_rev)
        return np.sign(T) * np.sqrt(np.abs(T) / k)

    def apply(self, data: mujoco.MjData, T_cmd: np.ndarray, dt: float) -> np.ndarray:
        """Advance the thrust lag towards T_cmd and write it to the actuators. Returns actual thrust."""
        self.T += (np.clip(T_cmd, self.lo, self.hi) - self.T) * np.minimum(dt / self.tau, 1.0)
        data.ctrl[self.info.thruster_act_ids] = self.T
        # visual propeller spin (tiny inertia -> negligible effect on dynamics)
        data.qvel[self.info.prop_dof_adr] = self.spin * self.omega_from_thrust(self.T) * self.visual_scale
        return self.T.copy()

    def summary(self) -> str:
        lines = []
        for s, lo, hi in zip(self.specs, self.lo, self.hi):
            op = operating_point(s)
            lines.append(f"  {s.name:9s} range [{lo:6.2f}, {hi:6.2f}] N along site z, "
                         f"max {op.rpm_max:.0f} rpm @ {op.current:.1f} A")
        return "\n".join(lines)
