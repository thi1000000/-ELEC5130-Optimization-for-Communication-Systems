"""What the laptop on the vessel sees: sensor streams resampled with their real rates.

Builds `Run` objects whose sensor fields are sample-and-hold versions of the
clean log (see noise.SensorTiming / noise.hold). Ground truth is never touched:
callers keep the original Run for the error computation.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .data import Run
from .noise import SensorTiming, hold


def rov_telemetry(grid: Run, full: Run, timing: SensorTiming) -> Run:
    """`grid` with the ROV telemetry used by dead reckoning (attitude, thrust command,
    depth) replaced by what arrives over MAVLink at rov_hz with rov_latency."""
    tq = grid.t
    h = lambda x: hold(full.t, x, tq, timing.rov_hz, timing.rov_latency)  # noqa: E731
    pos = grid.rov_pos.copy()
    pos[:, 2] = h(full.rov_pos[:, 2])                    # pressure-sensor depth stream
    upd = dict(rov_quat=h(full.rov_quat), rov_pos=pos)
    if full.thrust_cmd is not None:
        upd["thrust_cmd"] = h(full.thrust_cmd)
    return dataclasses.replace(grid, **upd)


def tether_streams(grid: Run, full: Run, timing: SensorTiming) -> tuple[np.ndarray, np.ndarray]:
    """Node attitude quaternions (F, N, 4) and node depths (F, N) as received at grid.t.
    Nodes are polled sequentially: node j is sampled with phase j / (N * tether_hz)."""
    N = full.node_quat.shape[1]
    quat = np.empty(grid.t.shape + (N, 4))
    depth = np.empty(grid.t.shape + (N,))
    for j in range(N):
        ph = j / (N * timing.tether_hz) if timing.tether_hz else 0.0
        quat[:, j] = hold(full.t, full.node_quat[:, j], grid.t, timing.tether_hz, timing.tether_latency, ph)
        depth[:, j] = hold(full.t, full.node_pos[:, j, 2], grid.t, timing.tether_hz, timing.tether_latency, ph)
    return quat, depth
