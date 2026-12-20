"""Custom hydrodynamics: water current field, buoyancy and drag.

MuJoCo has no free surface and no buoyancy, and its built-in fluid model uses
one uniform `wind` vector. This module replaces it (see scene.py: density=0):

  * CurrentField   u(x, y, z, t) = depth profile * slowly varying mean current
                                  + linear (Airy) wave orbital velocity
                                  + Ornstein-Uhlenbeck turbulence
  * Hydrodynamics  - tether: Morison cable drag (normal + tangential) with the
                     relative velocity v - u, neutral buoyancy per segment
                   - ROV: buoyancy at the centre of buoyancy (righting moment),
                     linear + quadratic drag in body axes, angular damping

Forces are written to data.xfrc_applied (world frame, applied at body CoM).
"""

from __future__ import annotations

import mujoco
import numpy as np

from .config import G, RHO_WATER, CurrentConfig, SimConfig
from .scene import SceneInfo

WATER_SURFACE_Z = 0.0


# --------------------------------------------------------------------------- #
# Current field
# --------------------------------------------------------------------------- #
def wave_number(omega: float, depth: float) -> float:
    """Solve the linear dispersion relation omega^2 = g k tanh(k h) (Newton)."""
    k = omega**2 / G  # deep-water initial guess
    for _ in range(50):
        f = G * k * np.tanh(k * depth) - omega**2
        df = G * np.tanh(k * depth) + G * k * depth / np.cosh(k * depth) ** 2
        k_new = k - f / df
        if abs(k_new - k) < 1e-12:
            break
        k = k_new
    return k


class CurrentField:
    def __init__(self, cfg: CurrentConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.turb = np.zeros(3)
        self.omega = 2 * np.pi / cfg.wave_period if cfg.wave_period > 0 else 0.0
        self.k = wave_number(self.omega, cfg.water_depth) if self.omega > 0 else 0.0

    def step(self, dt: float) -> None:
        """Advance the turbulence (OU) state by dt."""
        c = self.cfg
        if c.turb_sigma <= 0:
            return
        noise = self.rng.standard_normal(3) * np.array([1.0, 1.0, 0.3])
        self.turb += -self.turb / c.turb_tau * dt + c.turb_sigma * np.sqrt(2 * dt / c.turb_tau) * noise

    def mean(self, t: float) -> np.ndarray:
        c = self.cfg
        speed = c.speed * (1 + c.slow_amp * np.sin(2 * np.pi * t / c.slow_period))
        heading = np.deg2rad(c.heading_deg + c.heading_wander_deg * np.sin(2 * np.pi * t / (1.7 * c.slow_period)))
        return speed * np.array([np.cos(heading), np.sin(heading), 0.0])

    def _profile(self, pos: np.ndarray) -> np.ndarray:
        h = self.cfg.water_depth
        z = np.clip(pos[:, 2], -h, WATER_SURFACE_Z)
        return np.clip((z + h) / h, 0.0, 1.0) ** self.cfg.profile_exponent

    def velocity(self, pos: np.ndarray, t: float) -> np.ndarray:
        """Water velocity at points pos (N, 3) and time t -> (N, 3)."""
        pos = np.atleast_2d(pos)
        if not self.cfg.enabled:
            return np.zeros_like(pos)
        return self._deterministic(pos, t) + self._profile(pos)[:, None] * self.turb[None, :]

    def acceleration(self, pos: np.ndarray, t: float, eps: float = 1e-3) -> np.ndarray:
        """Local water acceleration du/dt of the smooth part (mean current + waves), (N, 3).

        The OU turbulence is excluded (its derivative is white noise)."""
        pos = np.atleast_2d(pos)
        if not self.cfg.enabled:
            return np.zeros_like(pos)
        return (self._deterministic(pos, t + eps) - self._deterministic(pos, t - eps)) / (2 * eps)

    def _deterministic(self, pos: np.ndarray, t: float) -> np.ndarray:
        c = self.cfg
        h = c.water_depth
        z = np.clip(pos[:, 2], -h, WATER_SURFACE_Z)

        # 1) mean current with power-law depth profile
        u = self._profile(pos)[:, None] * self.mean(t)[None, :]

        # 2) Airy wave orbital velocity (finite depth)
        if c.wave_height > 0 and self.omega > 0:
            a = c.wave_height / 2
            beta = np.deg2rad(c.wave_heading_deg)
            phase = self.k * (pos[:, 0] * np.cos(beta) + pos[:, 1] * np.sin(beta)) - self.omega * t
            sh = np.sinh(self.k * h)
            uh = a * self.omega * np.cosh(self.k * (z + h)) / sh * np.cos(phase)
            uw = a * self.omega * np.sinh(self.k * (z + h)) / sh * np.sin(phase)
            u[:, 0] += uh * np.cos(beta)
            u[:, 1] += uh * np.sin(beta)
            u[:, 2] += uw
        # 3) turbulence (spatially uniform, decays with depth like the profile) is added in velocity()
        return u


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def point_velocity(model: mujoco.MjModel, data: mujoco.MjData, body_ids: np.ndarray) -> np.ndarray:
    """World-frame linear velocity at each body's CoM, vectorised from data.cvel."""
    cvel = data.cvel[body_ids]                       # [rot(3), lin(3)] at subtree CoM of the tree root
    root = model.body_rootid[body_ids]
    r = data.xipos[body_ids] - data.subtree_com[root]
    return cvel[:, 3:] + np.cross(cvel[:, :3], r)


def submerged_fraction(z: np.ndarray, half_h: np.ndarray) -> np.ndarray:
    top, bot = z + half_h, z - half_h
    frac = (WATER_SURFACE_Z - bot) / np.maximum(top - bot, 1e-9)
    return np.clip(frac, 0.0, 1.0)


def mesh_volume(model: mujoco.MjModel, mesh_id: int) -> float:
    v0, vn = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    f0, fn = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
    v = model.mesh_vert[v0:v0 + vn]
    f = model.mesh_face[f0:f0 + fn]
    return abs(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()) / 6.0


# --------------------------------------------------------------------------- #
# Hydrodynamics
# --------------------------------------------------------------------------- #
class Hydrodynamics:
    def __init__(self, model: mujoco.MjModel, info: SceneInfo, cfg: SimConfig, current: CurrentField):
        self.m, self.info, self.cfg, self.current = model, info, cfg, current

        # ---- tether segments (capsules along the body x-axis) ----
        tc = cfg.tether
        tb = info.tether_body_ids
        gid = model.body_geomadr[tb]
        self.t_radius = model.geom_size[gid, 0]
        self.t_len = 2 * model.geom_size[gid, 1]
        vol = np.pi * self.t_radius**2 * self.t_len + 4 / 3 * np.pi * self.t_radius**3
        weight = model.body_mass[tb] * G
        if tc.buoyancy_mode == "neutral":
            self.t_buoy = weight + tc.net_buoyancy_per_m * self.t_len
        else:
            self.t_buoy = RHO_WATER * vol * G
        # tether drag constants
        d = 2 * self.t_radius
        self.t_kn = 0.5 * RHO_WATER * tc.cd_normal * d * self.t_len
        self.t_kt = 0.5 * RHO_WATER * tc.cd_tangent * np.pi * d * self.t_len

        # ---- ROV ----
        rc = cfg.rov
        rov_ids = info.rov_body_ids
        rov_mass = model.body_mass[rov_ids].sum()
        mesh_vol = 0.0
        for g in range(model.ngeom):
            if model.geom_bodyid[g] in rov_ids and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh_vol += mesh_volume(model, int(model.geom_dataid[g]))
        self.rov_weight = rov_mass * G
        self.rov_mesh_volume = mesh_vol
        if rc.buoyancy_mode == "trim":
            self.rov_buoy = self.rov_weight + rc.net_buoyancy
        else:
            self.rov_buoy = RHO_WATER * mesh_vol * G
        self.rov_half_h = 0.06
        self.rov_quad = 0.5 * RHO_WATER * np.array(rc.cd) * np.array(rc.area)
        self.rov_lin = np.array(rc.lin_damp)
        self.cob_offset = np.array(rc.cob_offset)
        # Froude-Krylov + hydrodynamic mass of accelerating water: (rho V + M_A) du/dt
        self.fk_mass = RHO_WATER * info.displaced_volume + info.added_mass[:3]

    def summary(self) -> str:
        am = self.info.added_mass
        return (f"ROV added mass [kg]: surge {am[0]:.2f}, sway {am[1]:.2f}, heave {am[2]:.2f}; "
                f"added inertia [kg m^2]: {am[3]:.4f}, {am[4]:.4f}, {am[5]:.4f} "
                f"(mode={self.cfg.rov.added_mass_mode})\n"
                f"ROV: mass*g = {self.rov_weight:.2f} N, buoyancy = {self.rov_buoy:.2f} N "
                f"(mode={self.cfg.rov.buoyancy_mode}, mesh volume = {self.rov_mesh_volume*1e3:.2f} L)\n"
                f"Tether: {len(self.t_len)} segments, total weight = {self.m.body_mass[self.info.tether_body_ids].sum()*G:.2f} N, "
                f"total buoyancy = {self.t_buoy.sum():.2f} N (mode={self.cfg.tether.buoyancy_mode})")

    def apply(self, data: mujoco.MjData, t: float) -> np.ndarray:
        """Write hydrodynamic forces into data.xfrc_applied. Returns current at the ROV."""
        m, info = self.m, self.info
        data.xfrc_applied[:] = 0.0

        # ---------------- tether ----------------
        tb = info.tether_body_ids
        pos = data.xipos[tb]
        axis = data.xmat[tb].reshape(-1, 3, 3)[:, :, 0]     # body x-axis = cable tangent
        u = self.current.velocity(pos, t)
        vr = point_velocity(m, data, tb) - u
        vt_mag = np.einsum("ij,ij->i", vr, axis)
        vt = vt_mag[:, None] * axis
        vn = vr - vt
        f = -(self.t_kn * np.linalg.norm(vn, axis=1))[:, None] * vn \
            - (self.t_kt * np.abs(vt_mag))[:, None] * vt
        frac = submerged_fraction(pos[:, 2], self.t_radius)
        f[:, 2] += self.t_buoy * frac
        data.xfrc_applied[tb, :3] = f

        # ---------------- ROV ----------------
        b = info.rov_base_id
        R = data.xmat[b].reshape(3, 3)
        com = data.subtree_com[b]
        u_rov = self.current.velocity(com[None, :], t)[0]

        vel6 = np.zeros(6)
        # NOTE: world orientation (flg_local=0) then rotate with xmat ourselves -
        # flg_local=1 would use the *inertial* frame (ximat), which differs from xmat.
        mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
        w = R.T @ vel6[:3]
        vr_local = R.T @ (vel6[3:] - u_rov)
        f_local = -(self.rov_lin * vr_local + self.rov_quad * np.abs(vr_local) * vr_local)
        tau_local = -(self.cfg.rov.ang_damp_lin * w + self.cfg.rov.ang_damp_quad * np.abs(w) * w)

        frac = submerged_fraction(np.array([com[2]]), np.array([self.rov_half_h]))[0]
        fb = np.array([0.0, 0.0, self.rov_buoy * frac])
        cob = com + R @ self.cob_offset
        lever = cob - data.xipos[b]

        if self.cfg.rov.froude_krylov:
            a_u = R.T @ self.current.acceleration(com[None, :], t)[0]
            f_local = f_local + self.fk_mass * a_u * frac
        data.xfrc_applied[b, :3] += R @ f_local + fb
        data.xfrc_applied[b, 3:] += R @ tau_local + np.cross(lever, fb)
        return u_rov
