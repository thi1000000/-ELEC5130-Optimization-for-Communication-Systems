"""Run a CPS5 survey mission and log ground truth + clean sensor data.

Usage (from the project root):
    python -m sim.run_sim --duration 300 --out data/run_seed0.npz          # headless
    python -m sim.run_sim --viewer                                          # watch it
    python -m sim.run_sim --no-current --duration 120 --out data/calm.npz

Logged data are noise-free; sensor noise is added later in estimation/noise.py
so the same run can be reused with different noise levels.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from .config import ROOT, SimConfig
from .controller import WaypointController
from .hydro import CurrentField, Hydrodynamics
from .scene import build_model, place_rov_at_tether_end, read_sensor
from .thrusters import Thrusters


class Held:
    """Zero-order hold of a signal sampled at `rate` Hz (None = every call)."""

    def __init__(self, rate: float | None):
        self.period = 0.0 if not rate else 1.0 / rate
        self.next_t = -np.inf
        self.value = None

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self.next_t:
            self.next_t = (t if not np.isfinite(self.next_t) else self.next_t) + self.period
            if self.next_t <= t:                  # never fall behind (e.g. after the settle phase)
                self.next_t = t + self.period
            return True
        return False

    def update(self, t: float, fn):
        if self.value is None or self.due(t):
            self.value = fn()
        return self.value


class Simulation:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.model, self.info = build_model(cfg)
        self.data = mujoco.MjData(self.model)
        place_rov_at_tether_end(self.model, self.data, self.info)
        self.rng = np.random.default_rng(cfg.seed)
        self.current = CurrentField(cfg.current, self.rng)
        self.hydro = Hydrodynamics(self.model, self.info, cfg, self.current)
        self.thr = Thrusters(self.model, self.data, self.info, cfg)
        self.ballast = None
        if cfg.ballast.enabled:                              # Drupt et al. baseline (drupt/ballast.py)
            from drupt.ballast import SlidingBallast
            self.ballast = SlidingBallast(self.model, self.info, cfg, self.current)
            mujoco.mj_forward(self.model, self.data)
            self.ballast.apply(self.data, 0.0)            # place it before the first log sample
        ax = int(np.argmax(np.abs(cfg.rov.forward_axis)))     # body axis used for surge
        self.ctrl = WaypointController(cfg.mission, cfg.rov.forward_axis,
                                       self.hydro.rov_buoy - self.hydro.rov_weight,
                                       surge_drag_lin=cfg.rov.lin_damp[ax],
                                       surge_drag_quad=float(self.hydro.rov_quad[ax]))
        rc = cfg.rates
        self.h_imu, self.h_depth, self.h_nav = Held(rc.imu_hz), Held(rc.depth_hz), Held(rc.nav_hz)
        self.h_ctrl, self.h_esc = Held(rc.control_hz), Held(rc.esc_hz)
        self.T_alloc = np.zeros(len(cfg.thrusters))     # latest allocation of the control loop
        self.T_cmd = np.zeros(len(cfg.thrusters))       # command held at the ESCs
        self.T = np.zeros(len(cfg.thrusters))
        self.u_rov = np.zeros(3)
        self.log: dict[str, list] = {k: [] for k in
                                     ["t", "rov_pos", "rov_quat", "rov_vel_body", "rov_gyro", "rov_acc",
                                      "rov_com", "node_pos", "node_quat", "current_rov", "thrust", "thrust_cmd", "wp_idx", "mission_done", "cable_pos",
                                      "ballast_pos", "ballast_idx"]}
        self._tip_site = self.model.site("TS_last").id
        k, tb = cfg.tether.subdivisions, self.info.tether_body_ids
        j = np.arange(1, cfg.tether.n_intervals)                 # interior nodes (not anchor, not tip)
        self._node_mid = (j, tb[j * k - 1], tb[j * k])           # (node index, body before, body after)
        if cfg.tether.node_attitude not in ("central", "forward"):
            raise ValueError(f"unknown node_attitude {cfg.tether.node_attitude!r}")

    # ------------------------------------------------------------------ #
    def step(self) -> None:
        m, d, cfg = self.model, self.data, self.cfg
        dt = m.opt.timestep
        self.current.step(dt)
        self.u_rov = self.hydro.apply(d, d.time)
        if self.ballast is not None:
            self.ballast.apply(d, d.time)

        if d.time >= cfg.settle_time:          # after the mission: hold depth/heading at the last waypoint
            t = d.time
            if self.h_ctrl.due(t):             # on-board control loop (Pixhawk), sensors held at their rates
                b = self.info.rov_base_id
                vel6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
                R, w_body = self.h_imu.update(t, lambda: (d.xmat[b].reshape(3, 3).copy(),
                                                          d.xmat[b].reshape(3, 3).T @ vel6[:3]))
                z, vz = self.h_depth.update(t, lambda: (d.subtree_com[b][2], vel6[5]))
                p_xy, v_xy = self.h_nav.update(t, lambda: (d.subtree_com[b][:2].copy(), vel6[3:5].copy()))
                dt_c = self.h_ctrl.period or dt
                wrench = self.ctrl.compute(np.r_[p_xy, z], R, np.r_[v_xy, vz], w_body, dt_c)
                self.T_alloc = self.thr.allocate(wrench)
            if self.h_esc.due(t):              # PWM update reaching the ESCs
                self.T_cmd = self.T_alloc.copy()
        else:
            self.T_cmd[:] = 0.0
        self.T = self.thr.apply(d, self.T_cmd, dt)
        mujoco.mj_step(m, d)

    def record(self) -> None:
        d, info = self.data, self.info
        L = self.log
        L["t"].append(d.time)
        L["rov_pos"].append(read_sensor(d, info, "rov_pos"))
        L["rov_quat"].append(read_sensor(d, info, "rov_quat"))
        L["rov_vel_body"].append(read_sensor(d, info, "rov_vel"))
        L["rov_gyro"].append(read_sensor(d, info, "rov_gyro"))
        L["rov_acc"].append(read_sensor(d, info, "rov_acc"))
        L["rov_com"].append(d.subtree_com[info.rov_base_id].copy())
        L["node_pos"].append(np.array([read_sensor(d, info, f"{n}_pos") for n in info.node_names]))
        nq = np.array([read_sensor(d, info, f"{n}_quat") for n in info.node_names])
        if self.cfg.tether.node_attitude == "central":
            j, b0, b1 = self._node_mid
            q0, q1 = d.xquat[b0], d.xquat[b1]
            q1 = q1 * np.sign(np.sum(q0 * q1, axis=1, keepdims=True) + 1e-12)
            qm = q0 + q1                                          # = slerp(q0, q1, 1/2) after normalising
            nq[j] = qm / np.linalg.norm(qm, axis=1, keepdims=True)
        L["node_quat"].append(nq)
        if self.cfg.tether.log_shape:           # dense ground-truth cable shape (segment ends + tip)
            L["cable_pos"].append(np.vstack([d.xpos[info.tether_body_ids],
                                             d.site_xpos[self._tip_site][None]]).astype(np.float32))
        L["current_rov"].append(self.u_rov.copy())
        L["thrust"].append(self.T.copy())
        L["thrust_cmd"].append(self.T_cmd.copy())
        L["wp_idx"].append(self.ctrl.idx)
        L["mission_done"].append(self.ctrl.done)
        if self.ballast is not None and self.ballast.idx is not None:
            L["ballast_pos"].append(self.ballast.position(d))
            L["ballast_idx"].append(self.ballast.idx)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.array(v) for k, v in self.log.items() if len(v)}
        arrays["node_arclength"] = self.info.node_arclength
        if "cable_pos" in arrays:
            n_seg = len(self.info.tether_body_ids)
            arrays["cable_arclength"] = np.linspace(0.0, self.cfg.tether.length, n_seg + 1)
        arrays["waypoints"] = self.ctrl.wps
        arrays["thrust_B"] = self.thr.B                       # 6 x n, body wrench about CoM per N of thrust
        arrays["added_mass"] = self.info.added_mass           # body [m_x m_y m_z I_x I_y I_z]
        arrays["rov_mass"] = np.array(self.model.body_mass[self.info.rov_body_ids].sum())
        arrays["config_json"] = np.array(json.dumps(asdict(self.cfg), default=str))
        np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------------- #
def run(cfg: SimConfig, out: Path | None, viewer: bool, realtime: bool) -> Simulation:
    sim = Simulation(cfg)
    m, d = sim.model, sim.data
    every = max(1, int(round(1.0 / (cfg.log_rate * m.opt.timestep))))
    print(sim.hydro.summary())
    print(f"Mission: {len(sim.ctrl.wps)} waypoints at z = {cfg.mission.depth} m; "
          f"tether nodes logged: {len(sim.info.node_names)}")
    print("Thrusters (motor + prop model, sim/motors.py):")
    print(sim.thr.summary())
    print("Thrust allocation matrix B (body frame, rows Fx Fy Fz Mx My Mz):")
    print(np.array2string(sim.thr.B, precision=3, suppress_small=True))

    n_steps = int(cfg.duration / m.opt.timestep)
    t0 = time.perf_counter()

    def loop(sync=None):
        for i in range(n_steps):
            if i % every == 0:
                sim.record()
            sim.step()
            if sync is not None:
                if not sync():
                    break
            if i % int(10.0 / m.opt.timestep) == 0 and i > 0:
                p = d.subtree_com[sim.info.rov_base_id]
                print(f"  t={d.time:6.1f}s  rov=({p[0]:6.2f},{p[1]:6.2f},{p[2]:6.2f})  wp={sim.ctrl.idx}"
                      f"/{len(sim.ctrl.wps)}  |u|={np.linalg.norm(sim.u_rov):.2f} m/s")

    if viewer:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(m, d) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = sim.info.rov_base_id
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 3.0, 135.0, -20.0
            wall = time.perf_counter()

            def sync():
                if not v.is_running():
                    return False
                if d.time % 0.02 < m.opt.timestep:        # ~50 Hz redraw
                    if sim.ballast is not None and sim.ballast.idx is not None:   # draw the sliding ballast
                        v.user_scn.ngeom = 1
                        mujoco.mjv_initGeom(v.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([0.08, 0, 0]), sim.ballast.position(d),
                                            np.eye(3).ravel(), np.array([0.92, 0.41, 0.2, 1.0], np.float32))
                    v.sync()
                    if realtime:
                        lag = d.time - (time.perf_counter() - wall)
                        if lag > 0:
                            time.sleep(lag)
                return True
            loop(sync)
    else:
        loop()

    el = time.perf_counter() - t0
    print(f"Simulated {d.time:.1f}s in {el:.1f}s ({d.time / max(el, 1e-9):.1f}x real time)")
    if out is not None:
        sim.save(out)
        print(f"Saved {out}")
    return sim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "run.npz")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--no-realtime", action="store_true", help="viewer: run as fast as possible")
    ap.add_argument("--no-current", action="store_true", help="disable water current / waves")
    ap.add_argument("--current-speed", type=float, default=None, help="mean surface current (m/s)")
    ap.add_argument("--depth", type=float, default=None, help="survey depth z (negative, m)")
    ap.add_argument("--pattern", choices=("lawnmower", "figure8"), default=None,
                    help="planned path (default MissionConfig.pattern)")
    ap.add_argument("--ballast", action="store_true",
                    help="Drupt et al. baseline: sliding ballast on the tether (BallastConfig)")
    ap.add_argument("--ballast-mass", type=float, default=None, help="ballast mass (kg)")
    ap.add_argument("--joint-limit", type=float, default=None,
                    help="optional (not used in the study): max rotation of each cable joint (deg)")
    ap.add_argument("--joint-limit-last", type=float, default=None,
                    help="apply --joint-limit only on the last N metres of cable (ROV side)")
    ap.add_argument("--area", type=float, nargs=4, default=None, metavar=("X0", "X1", "Y0", "Y1"),
                    help="lawnmower rectangle (m), default MissionConfig.area")
    args = ap.parse_args()

    cfg = SimConfig(duration=args.duration, seed=args.seed)
    if args.no_current:
        cfg.current.enabled = False
    if args.current_speed is not None:
        cfg.current.speed = args.current_speed
    if args.depth is not None:
        cfg.mission.depth = args.depth
    if args.area is not None:
        cfg.mission.area = tuple(args.area)
    if args.pattern is not None:
        cfg.mission.pattern = args.pattern
    if args.joint_limit is not None:
        cfg.tether.joint_limit_deg = args.joint_limit
        cfg.tether.joint_limit_last_m = args.joint_limit_last
    if args.ballast:
        cfg.ballast.enabled = True
    if args.ballast_mass is not None:
        cfg.ballast.mass = args.ballast_mass
    run(cfg, args.out, args.viewer, not args.no_realtime)


if __name__ == "__main__":
    main()
