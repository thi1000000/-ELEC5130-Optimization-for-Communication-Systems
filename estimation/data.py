"""Load a simulation log (data/*.npz) into a convenient structure."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z), shape (..., 4) -> rotation matrices (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


# fields indexed by time (first axis), used by subsample()
_TIME_FIELDS = ("t", "rov_pos", "rov_quat", "rov_vel_body", "rov_gyro", "current_rov", "node_pos",
                "node_quat", "rov_acc", "rov_com", "thrust", "thrust_cmd", "wp_idx", "mission_done", "cable_pos",
                "ballast_pos", "ballast_idx")


@dataclass
class Run:
    t: np.ndarray            # (T,)
    rov_pos: np.ndarray      # (T, 3) ground truth of the IMU site / tether port (= base_link origin)
    rov_quat: np.ndarray     # (T, 4)
    rov_vel_body: np.ndarray  # (T, 3) true velocity over ground, body frame (ground truth only)
    rov_gyro: np.ndarray     # (T, 3) body angular rate (rad/s)
    current_rov: np.ndarray  # (T, 3) water velocity at the ROV (world)
    node_pos: np.ndarray     # (T, N, 3) ground truth node positions (node 0 = vessel anchor, N-1 = tip)
    node_quat: np.ndarray    # (T, N, 4)
    s: np.ndarray            # (N,) arc length of each node
    waypoints: np.ndarray
    config: dict
    # optional fields
    rov_acc: np.ndarray | None = None       # (T, 3) accelerometer specific force, body frame (m/s^2)
    rov_com: np.ndarray | None = None       # (T, 3) ROV centre of mass
    thrust: np.ndarray | None = None        # (T, n) actual thrust (N)
    thrust_cmd: np.ndarray | None = None    # (T, n) commanded thrust (N)
    wp_idx: np.ndarray | None = None
    mission_done: np.ndarray | None = None
    thrust_B: np.ndarray | None = None      # (6, n) allocation matrix (body frame)
    added_mass: np.ndarray | None = None    # (6,)
    rov_mass: float | None = None
    cable_pos: np.ndarray | None = None     # (T, M+1, 3) dense true cable shape (all segment ends + tip)
    cable_s: np.ndarray | None = None       # (M+1,) arc length of cable_pos points
    ballast_pos: np.ndarray | None = None   # (T, 3) sliding ballast position (drupt/ballast.py runs)
    ballast_idx: np.ndarray | None = None   # (T,) cable segment carrying the ballast

    @property
    def node_tangent(self) -> np.ndarray:
        """Unit cable tangent at each node = body x-axis, (T, N, 3)."""
        return quat_to_mat(self.node_quat)[..., :, 0]

    @property
    def rov_R(self) -> np.ndarray:
        return quat_to_mat(self.rov_quat)

    def subsample(self, every: int, t_min: float = 0.0, t_max: float = np.inf) -> "Run":
        idx = np.where((self.t >= t_min) & (self.t <= t_max))[0][::every]
        upd = {f: getattr(self, f)[idx] for f in _TIME_FIELDS if getattr(self, f) is not None}
        return dataclasses.replace(self, **upd)


def load_run(path: str | Path) -> Run:
    z = np.load(path, allow_pickle=False)

    def opt(k):
        return z[k] if k in z.files else None

    def ballast(k):                       # older ballast logs miss the very first sample
        v = opt(k)
        if v is not None and len(v) < len(z["t"]):
            v = np.concatenate([np.repeat(v[:1], len(z["t"]) - len(v), axis=0), v])
        return v

    return Run(
        t=z["t"], rov_pos=z["rov_pos"], rov_quat=z["rov_quat"], rov_vel_body=z["rov_vel_body"],
        rov_gyro=z["rov_gyro"], current_rov=z["current_rov"], node_pos=z["node_pos"],
        node_quat=z["node_quat"], s=z["node_arclength"], waypoints=z["waypoints"],
        config=json.loads(str(z["config_json"])),
        rov_acc=opt("rov_acc"), rov_com=opt("rov_com"), thrust=opt("thrust"), thrust_cmd=opt("thrust_cmd"),
        wp_idx=opt("wp_idx"), mission_done=opt("mission_done"), thrust_B=opt("thrust_B"),
        added_mass=opt("added_mass"), rov_mass=float(z["rov_mass"]) if "rov_mass" in z.files else None,
        cable_pos=opt("cable_pos"), cable_s=opt("cable_arclength"),
        ballast_pos=ballast("ballast_pos"), ballast_idx=ballast("ballast_idx"),
    )
