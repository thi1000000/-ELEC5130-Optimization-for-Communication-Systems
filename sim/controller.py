"""Simple waypoint controller for a lawnmower (boustrophedon) survey.

The CPS5 thruster layout (3 vertical + 2 horizontal) cannot sway, so the
controller steers the heading with integral line-of-sight guidance (ILOS,
Borhaug & Fossen) along each lane and surges once roughly aligned; the
integral term finds the crab angle needed against cross-currents. Surge uses
drag feed-forward + PI, depth uses a saturated PID with buoyancy feed-forward,
roll/pitch are stabilised by the vertical thrusters.
This is only meant to produce realistic trajectories, not to be optimal.
"""

from __future__ import annotations

import numpy as np

from .config import MissionConfig


def lawnmower(cfg: MissionConfig) -> np.ndarray:
    x0, x1, y0, y1 = cfg.area
    ys = np.arange(y0, y1 + 1e-9, cfg.lane_spacing)
    wps = []
    for i, y in enumerate(ys):
        xs = (x1, x0) if i % 2 == 0 else (x0, x1)
        wps += [(xs[0], y, cfg.depth), (xs[1], y, cfg.depth)]
    return np.array(wps)


def figure8(cfg: MissionConfig) -> np.ndarray:
    """Infinity-shaped path filling cfg.area: x = cx + W/2 sin(2s), y = cy + H/2 sin(s).

    Starts at the bottom (s = -pi/2, point (cx, y0)) moving towards -x, crosses the
    centre twice per lap; waypoints are spaced ~cfg.fig8_spacing m along the curve."""
    x0, x1, y0, y1 = cfg.area
    cx, cy, ax, ay = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    s = np.linspace(-np.pi / 2, -np.pi / 2 + 2 * np.pi * cfg.fig8_laps, 20000)
    xy = np.c_[cx + ax * np.sin(2 * s), cy + ay * np.sin(s)]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    pick = np.searchsorted(arc, np.arange(0.0, arc[-1] + 1e-9, cfg.fig8_spacing))
    pts = xy[np.clip(pick, 0, len(xy) - 1)]
    return np.c_[pts, np.full(len(pts), cfg.depth)]


def planned_path(cfg: MissionConfig) -> np.ndarray:
    if cfg.pattern == "lawnmower":
        return lawnmower(cfg)
    if cfg.pattern == "figure8":
        return figure8(cfg)
    raise ValueError(f"unknown mission pattern {cfg.pattern!r}")


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class WaypointController:
    def __init__(self, cfg: MissionConfig, forward_axis, net_buoyancy: float,
                 surge_drag_lin: float = 0.0, surge_drag_quad: float = 0.0):
        self.cfg = cfg
        self.wps = planned_path(cfg)
        self.idx = 0
        self.fwd = np.asarray(forward_axis, float)
        self.ff_z = -net_buoyancy          # cancel the static net buoyancy
        self.drag_lin, self.drag_quad = surge_drag_lin, surge_drag_quad
        self.int_z = 0.0
        self.int_u = 0.0
        self.los_int = np.zeros(2)         # ILOS integral as a world-frame vector, so the learned
                                           # crab against the current survives turns between lanes
        self.prev_wp = None                # start of the current path segment
        self.done = False
        self.psi_hold = None               # heading held after the last waypoint

    def _next_waypoint(self, p: np.ndarray) -> None:
        self.prev_wp = self.wps[self.idx].copy()
        if self.idx < len(self.wps) - 1:
            self.idx += 1
        else:
            self.done = True

    def compute(self, p: np.ndarray, R: np.ndarray, v: np.ndarray, w_body: np.ndarray, dt: float) -> np.ndarray:
        """Return desired body-frame wrench [F; tau] given position, rotation, world velocity, body rates."""
        c = self.cfg
        if self.prev_wp is None:
            self.prev_wp = p.copy()
        wp = self.wps[self.idx]

        # ---- waypoint switching: inside the acceptance circle or past the end of the segment
        seg = (wp - self.prev_wp)[:2]
        seg_len = np.linalg.norm(seg)
        e = wp - p
        dist_h = np.linalg.norm(e[:2])
        passed = seg_len > 1e-6 and np.dot(p[:2] - wp[:2], seg) > 0
        if not self.done and (dist_h < c.accept_radius or passed):
            self._next_waypoint(p)
            wp = self.wps[self.idx]
            seg = (wp - self.prev_wp)[:2]
            seg_len = np.linalg.norm(seg)
            e = wp - p
            dist_h = np.linalg.norm(e[:2])

        # ---- heading (ILOS along prev_wp -> wp)
        f = R @ self.fwd
        f_h = np.array([f[0], f[1], 0.0])
        f_h /= max(np.linalg.norm(f_h), 1e-9)
        psi = np.arctan2(f_h[1], f_h[0])
        homing = False
        if self.done:
            # station keeping at the last waypoint (no sway thruster): drift until
            # 2*accept_radius away, then turn back and surge to the waypoint.
            if dist_h > 2 * c.accept_radius:
                self.psi_hold = None
            if self.psi_hold is None and dist_h > c.accept_radius:
                homing = True
                psi_d = np.arctan2(e[1], e[0])
            else:
                if self.psi_hold is None:
                    self.psi_hold = psi
                psi_d = self.psi_hold
        elif seg_len > 1e-6 and dist_h > 0.05:
            psi_p = np.arctan2(seg[1], seg[0])
            d = p[:2] - self.prev_wp[:2]
            y_e = -np.sin(psi_p) * d[0] + np.cos(psi_p) * d[1]      # cross-track error (left +)
            delta = c.los_lookahead
            n_left = np.array([-np.sin(psi_p), np.cos(psi_p)])
            sigma = self.los_int @ n_left
            y_i = y_e + c.los_ki * sigma
            sigma_new = np.clip(sigma + dt * delta * y_e / (delta**2 + y_i**2), -c.los_int_max, c.los_int_max)
            self.los_int += (sigma_new - sigma) * n_left
            psi_d = psi_p - np.arctan(y_i / delta)
        elif dist_h > 0.05:
            psi_d = np.arctan2(e[1], e[0])
        else:
            psi_d = psi
        e_psi = wrap(psi_d - psi)
        w_world = R @ w_body
        m_z = c.kp_yaw * e_psi - c.kd_yaw * w_world[2]

        # ---- surge (only when roughly aligned): drag feed-forward + PI
        moving = homing or not self.done
        v_des = min(c.cruise_speed, 0.5 * dist_h) * max(np.cos(e_psi), 0.0) ** 4 if moving else 0.0
        v_f = v @ f_h
        err_u = v_des - v_f
        if v_des > 0.02:
            self.int_u = np.clip(self.int_u + err_u * dt, -c.int_surge_max, c.int_surge_max)
        f_surge = (self.drag_lin * v_des + self.drag_quad * v_des**2
                   + c.kp_surge * err_u + c.ki_surge * self.int_u)

        # ---- depth PID (saturated so it cannot starve roll/pitch)
        ez = wp[2] - p[2]
        self.int_z = np.clip(self.int_z + ez * dt, -2.0, 2.0)
        f_z = c.kp_depth * ez - c.kd_depth * v[2] + c.ki_depth * self.int_z + self.ff_z
        f_z = np.clip(f_z, -c.fz_max, c.fz_max)

        # ---- roll / pitch: align body z with world z
        zb = R[:, 2]
        tau_att = c.kp_att * np.cross(zb, [0.0, 0.0, 1.0]) - c.kd_att * np.array([w_world[0], w_world[1], 0.0])

        F_world = f_surge * f_h + np.array([0.0, 0.0, f_z])
        tau_world = tau_att + np.array([0.0, 0.0, m_z])
        return np.concatenate([R.T @ F_world, R.T @ tau_world])
