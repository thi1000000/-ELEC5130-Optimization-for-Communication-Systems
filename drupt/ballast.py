"""Sliding ballast on the composite cable (Drupt et al. 2024 setup).

The ballast (pulley + lead mass) is modelled as a point load on one cable segment:
    F = -w_net z + 1/2 rho Cd A |u - v| (u - v)
with w_net its wet weight and v the velocity of that segment. A frictionless pulley settles at
the lowest point of the rope (minimum potential energy), so after every physics step the load
moves to a neighbouring segment if that one is lower. End stops keep it strictly between the two
cable IMUs (BallastConfig.stop_nodes), as in the paper.

Simplifications: the ballast's own inertia / added mass is not modelled (0.2 kg vs a 2 kg ROV and
a 15 m cable), and the pulley arc is not resolved (cable segments are 0.19 m, the pulley radius
2 cm); the cable itself keeps its drag, neutral buoyancy and bending stiffness, so it is NOT forced
to be straight - whether it is, is exactly what this baseline tests.
"""

from __future__ import annotations

import numpy as np

from sim.config import G, RHO_WATER
from sim.hydro import point_velocity


class SlidingBallast:
    def __init__(self, model, info, cfg, current):
        bc, k = cfg.ballast, cfg.tether.subdivisions
        self.m, self.tb, self.current = model, info.tether_body_ids, current
        n0, n1 = bc.stop_nodes
        self.lo, self.hi = n0 * k, n1 * k - 1          # segment indices strictly between the stop nodes
        self.w_net = bc.mass * G * (1.0 - RHO_WATER / bc.density)
        self.kd = 0.5 * RHO_WATER * bc.cd * bc.area
        self.idx: int | None = None

    def apply(self, data, t: float) -> None:
        z = data.xipos[self.tb, 2]
        if self.idx is None:
            self.idx = self.lo + int(np.argmin(z[self.lo:self.hi + 1]))
        else:                                           # slide downhill (one segment per step)
            i = self.idx
            cand = [j for j in (i - 1, i + 1) if self.lo <= j <= self.hi]
            j = min(cand, key=lambda q: z[q])
            if z[j] < z[i]:
                self.idx = j
        b = self.tb[self.idx]
        pos = data.xipos[b][None, :]
        v = point_velocity(self.m, data, np.array([b]))[0]
        vr = self.current.velocity(pos, t)[0] - v
        f = self.kd * np.linalg.norm(vr) * vr
        f[2] -= self.w_net
        data.xfrc_applied[b, :3] += f

    def position(self, data) -> np.ndarray:
        return data.xipos[self.tb[self.idx]].copy()
