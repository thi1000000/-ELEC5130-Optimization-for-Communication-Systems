"""Build the simulation model from the original scene XML (left untouched).

Additions made programmatically with MjSpec:
  * built-in MuJoCo fluid model disabled (hydrodynamics handled in hydro.py)
  * cable refined to n_intervals*subdivisions segments (XML patched in memory)
  * one site + framepos/framequat sensor per candidate IMU node (incl. the cable tip)
  * ROV IMU site with ground-truth pose, velocimeter, gyro, accelerometer
  * one site + motor actuator per thruster (force along the propeller axis)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import mujoco
import numpy as np

from .config import SCENE_XML, SimConfig
from .added_mass import ellipsoid_added_mass, equivalent_ellipsoid
from .config import G, RHO_WATER
from .motors import thrust_range, torque_ratio


@dataclass
class SceneInfo:
    node_names: list[str]          # site names, ordered from vessel to ROV tip
    node_arclength: np.ndarray     # arc length s_i of each node (m), s_0 = 0 at the vessel
    tether_body_ids: np.ndarray
    rov_body_ids: np.ndarray
    rov_base_id: int
    thruster_site_ids: np.ndarray
    thruster_act_ids: np.ndarray
    prop_dof_adr: np.ndarray
    sensor_adr: dict               # sensor name -> (adr, dim)
    added_mass: np.ndarray         # (6,) body-frame [m_x m_y m_z I_x I_y I_z] (kg, kg m^2)
    displaced_volume: float        # m^3, from the trimmed buoyancy
    start_yaw_deg: float = 0.0     # initial ROV heading


def _tether_body_names(spec: mujoco.MjSpec, prefix: str) -> list[str]:
    names = [b.name for b in spec.bodies if b.name.startswith(prefix)]
    first = [n for n in names if n.endswith("first")]
    last = [n for n in names if n.endswith("last")]
    mid = sorted((n for n in names if n not in first + last), key=lambda n: int(n.split("_")[-1]))
    return first + mid + last


def _rotz(yaw: float) -> np.ndarray:
    c, s_ = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def tether_tip_start(cfg: SimConfig) -> np.ndarray | None:
    """World position of the tether tip (= tether port) for the configured ROV start pose."""
    rc = cfg.rov
    if rc.start_pos is None:
        return None
    return np.asarray(rc.start_pos, float) + _rotz(np.deg2rad(rc.start_yaw_deg)) @ np.asarray(rc.tether_port, float)


def sagging_arc(a: np.ndarray, b: np.ndarray, length: float, n: int) -> np.ndarray:
    """n points equally spaced along a circular arc of the given length from a to b,
    in the vertical plane through a and b, bulging downwards."""
    chord = np.linalg.norm(b - a)
    if chord >= length:
        raise ValueError(f"start point is {chord:.2f} m from the anchor, beyond the tether length {length} m")
    lo, hi = 1e-9, 2 * np.pi - 1e-9                      # solve L sin(th/2)/(th/2) = chord (bisection)
    for _ in range(200):
        th = 0.5 * (lo + hi)
        if length * np.sin(th / 2) / (th / 2) > chord:
            lo = th
        else:
            hi = th
    rho = length / th
    e1 = (b - a) / chord
    down = np.array([0.0, 0.0, -1.0])
    e2 = down - np.dot(down, e1) * e1
    if np.linalg.norm(e2) < 1e-9:                        # vertical chord: bulge sideways
        e2 = np.array([1.0, 0.0, 0.0])
    e2 /= np.linalg.norm(e2)
    centre = 0.5 * (a + b) - e2 * rho * np.cos(th / 2)
    al = np.linspace(-th / 2, th / 2, n)
    return centre + rho * (np.sin(al)[:, None] * e1 + np.cos(al)[:, None] * e2)


def _load_spec(cfg: SimConfig) -> mujoco.MjSpec:
    """Parse the scene XML with the cable refined to n_intervals*subdivisions segments.

    The file itself is never modified: its text is patched in memory (composite
    count, weld relpose) and relative asset paths are made absolute.
    """
    tc = cfg.tether
    n_seg = tc.n_intervals * tc.subdivisions
    xml = SCENE_XML.read_text(encoding="utf-8")
    xml = re.sub(r'\b(meshdir|texturedir|file)="([^"]+)"',
                 lambda m: f'{m.group(1)}="{(SCENE_XML.parent / m.group(2)).resolve().as_posix()}"', xml)
    xml, n = re.subn(r'(<composite[^>]*type="cable"[^>]*count=")\d+', rf"\g<1>{n_seg + 1}", xml)
    if n != 1:
        raise RuntimeError("could not find the cable <composite count=...> in the scene XML")
    tip = tether_tip_start(cfg)
    if tip is not None:                                   # initial cable shape: sagging arc to the ROV start
        anchor = np.array([float(v) for v in re.search(r'<composite[^>]*offset="([^"]+)"', xml).group(1).split()])
        pts = sagging_arc(anchor, tip, tc.length, n_seg + 1) - anchor
        if pts[:, 2].max() + anchor[2] > 1e-6 or pts[:, 2].min() + anchor[2] < -cfg.current.water_depth:
            raise ValueError("initial tether arc leaves the water column; change RovConfig.start_pos")
        vert = " ".join(f"{v:.6f}" for v in pts.ravel())
        xml = re.sub(r'(<composite[^>]*type="cable"[^>]*?)\s+count="[^"]*"', r"\g<1>", xml)
        xml = re.sub(r'(<composite[^>]*type="cable"[^>]*?)\s+size="[^"]*"', rf'\g<1> vertex="{vert}"', xml)
        xml = re.sub(r'(<composite[^>]*type="cable"[^>]*?)\s+curve="[^"]*"', r"\g<1>", xml)
    if tc.anchor_joint not in ("ball", "none"):
        raise ValueError(f"unknown anchor_joint {tc.anchor_joint!r}")
    xml = re.sub(r'(<composite[^>]*type="cable"[^>]*?initial=")[^"]*"', rf'\g<1>{tc.anchor_joint}"', xml)
    # weld mode only: the tip offset on TB_last equals one segment length
    xml = re.sub(r'(name="tether_to_rov"[^>]*relpose=")[-\d.eE]+',
                 rf"\g<1>{tc.length / n_seg:.6g}", xml)
    spec = mujoco.MjSpec.from_string(xml)

    arm = tc.joint_armature
    lim_from = 1                                          # first limited cable body (TJ_k bends body k-1 -> k)
    if tc.joint_limit_last_m is not None:
        lim_from = max(1, int(round(n_seg - tc.joint_limit_last_m / (tc.length / n_seg))))
    for j in spec.joints:
        if tc.joint_limit_deg is not None and j.name.startswith("TJ_") and j.name != "TJ_first":
            k = n_seg - 1 if j.name == "TJ_last" else int(j.name[3:])
            if k >= lim_from:
                j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                j.range = [0.0, np.radians(tc.joint_limit_deg)]
        if j.name.startswith("TJ_"):
            j.armature = arm if arm is not None else j.armature / tc.subdivisions**3
            if tc.joint_damping is not None:
                j.damping[0] = tc.joint_damping
    return spec


def build_model(cfg: SimConfig) -> tuple[mujoco.MjModel, SceneInfo]:
    spec = _load_spec(cfg)

    # The hydrodynamics in hydro.py replace MuJoCo's inertia-box fluid model.
    spec.option.density = 0.0
    spec.option.viscosity = 0.0
    spec.option.solver = {"pgs": mujoco.mjtSolver.mjSOL_PGS, "cg": mujoco.mjtSolver.mjSOL_CG,
                          "newton": mujoco.mjtSolver.mjSOL_NEWTON}[cfg.solver.lower()]

    # ---------------- tether node sensors ----------------
    # One candidate IMU node every `subdivisions` segments (node 0 = vessel anchor),
    # plus the cable tip. Node arc lengths are therefore unchanged by refinement.
    tb_names = _tether_body_names(spec, cfg.tether.body_prefix)
    k = cfg.tether.subdivisions
    if len(tb_names) != cfg.tether.n_intervals * k:
        raise RuntimeError(f"expected {cfg.tether.n_intervals * k} cable bodies, got {len(tb_names)}")
    node_names = []
    for i, bname in enumerate(tb_names[::k]):
        sname = f"node_{i:02d}"
        spec.body(bname).add_site(name=sname, pos=[0, 0, 0], size=[0.03, 0, 0],
                                  rgba=[1.0, 0.85, 0.1, 1.0], group=2)
        node_names.append(sname)
    # cable tip (welded to the ROV) already has a site
    node_names.append("TS_last")
    for sname in node_names:
        spec.add_sensor(name=f"{sname}_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=sname)
        spec.add_sensor(name=f"{sname}_quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=sname)

    # ---------------- tether -> ROV attachment ----------------
    base = spec.body(cfg.rov.base_body)
    base.add_site(name="tether_port", pos=list(cfg.rov.tether_port), size=[0.015, 0, 0],
                  rgba=[1.0, 0.5, 0.0, 1.0], group=2)
    if cfg.rov.tether_joint == "connect":
        eq = next(e for e in spec.equalities if e.name == "tether_to_rov")
        eq.type = mujoco.mjtEq.mjEQ_CONNECT       # ball joint: position only, no rotation lock
        eq.objtype = mujoco.mjtObj.mjOBJ_SITE
        eq.name1, eq.name2 = "TS_last", "tether_port"
    elif cfg.rov.tether_joint != "weld":
        raise ValueError(f"unknown tether_joint {cfg.rov.tether_joint!r}")

    # ---------------- ROV sensors ----------------
    base.add_site(name="rov_imu", pos=[0, 0, 0], size=[0.02, 0, 0], rgba=[0.1, 1, 0.3, 1], group=2)
    S = mujoco.mjtSensor
    for name, typ in [("rov_pos", S.mjSENS_FRAMEPOS), ("rov_quat", S.mjSENS_FRAMEQUAT),
                      ("rov_vel", S.mjSENS_VELOCIMETER), ("rov_gyro", S.mjSENS_GYRO),
                      ("rov_acc", S.mjSENS_ACCELEROMETER)]:
        spec.add_sensor(name=name, type=typ, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="rov_imu")

    # ---------------- thrusters ----------------
    for th in cfg.thrusters:
        spec.body(th.link).add_site(name=th.name, pos=[0, 0, 0], size=[0.012, 0, 0],
                                    rgba=[1, 0.2, 0.2, 1], group=2)
        ratio = torque_ratio(th) if th.reaction_torque else 0.0
        spec.add_actuator(name=th.name, trntype=mujoco.mjtTrn.mjTRN_SITE, target=th.name,
                          gear=[0, 0, 1, 0, 0, th.spin_dir * ratio],
                          ctrllimited=True, ctrlrange=list(thrust_range(th)))

    model = spec.compile()

    # ---------------- index bookkeeping ----------------
    tb_ids = np.array([model.body(n).id for n in tb_names])
    spacing = cfg.tether.length / cfg.tether.n_intervals
    arclen = np.append(np.arange(cfg.tether.n_intervals) * spacing, cfg.tether.length)

    rov_ids = np.array([i for i in range(model.nbody)
                        if (model.body(i).name or "").startswith(cfg.rov.body_prefix)])
    prop_dofs = np.array([model.jnt_dofadr[model.joint(th.joint).id] for th in cfg.thrusters])

    # ---------------- added mass -> armature of the ROV free joint ----------------
    rov_mass = float(model.body_mass[rov_ids].sum())
    rc = cfg.rov
    disp_vol = (rov_mass * G + (rc.net_buoyancy if rc.buoyancy_mode == "trim" else 0.0)) / (RHO_WATER * G)
    if rc.added_mass_mode == "ellipsoid":
        ma, ia = ellipsoid_added_mass(*equivalent_ellipsoid(rc.hull_extent, disp_vol), rho=RHO_WATER)
        added = np.concatenate([ma, ia])
    elif rc.added_mass_mode == "manual":
        added = np.array(rc.added_mass_manual, float)
    elif rc.added_mass_mode == "none":
        added = np.zeros(6)
    else:
        raise ValueError(f"unknown added_mass_mode {rc.added_mass_mode!r}")
    base_id = model.body(cfg.rov.base_body).id
    dof0 = int(model.jnt_dofadr[model.body_jntadr[base_id]])
    m_h = added[0] if rc.horizontal_added_mass == "surge" else 0.5 * (added[0] + added[1])
    model.dof_armature[dof0:dof0 + 6] = [m_h, m_h, added[2], added[3], added[4], added[5]]

    sensor_adr = {}
    for i in range(model.nsensor):
        sensor_adr[model.sensor(i).name] = (int(model.sensor_adr[i]), int(model.sensor_dim[i]))

    info = SceneInfo(
        node_names=node_names,
        node_arclength=arclen,
        tether_body_ids=tb_ids,
        rov_body_ids=rov_ids,
        rov_base_id=model.body(cfg.rov.base_body).id,
        thruster_site_ids=np.array([model.site(th.name).id for th in cfg.thrusters]),
        thruster_act_ids=np.array([model.actuator(th.name).id for th in cfg.thrusters]),
        prop_dof_adr=prop_dofs,
        sensor_adr=sensor_adr,
        added_mass=added,
        displaced_volume=disp_vol,
        start_yaw_deg=cfg.rov.start_yaw_deg,
    )
    return model, info


def read_sensor(data: mujoco.MjData, info: SceneInfo, name: str) -> np.ndarray:
    adr, dim = info.sensor_adr[name]
    return data.sensordata[adr:adr + dim].copy()


def place_rov_at_tether_end(model: mujoco.MjModel, data: mujoco.MjData, info: SceneInfo) -> None:
    """Snap the ROV free joint to the cable tip."""
    mujoco.mj_forward(model, data)
    tip = data.site_xpos[model.site("TS_last").id].copy()
    port = model.site_pos[model.site("tether_port").id]    # in base_link frame
    jnt = int(model.body_jntadr[info.rov_base_id])
    qadr, dadr = int(model.jnt_qposadr[jnt]), int(model.jnt_dofadr[jnt])
    yaw = np.deg2rad(info.start_yaw_deg)
    data.qpos[qadr:qadr + 3] = tip - _rotz(yaw) @ port
    data.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qvel[dadr:dadr + 6] = 0
    mujoco.mj_forward(model, data)
