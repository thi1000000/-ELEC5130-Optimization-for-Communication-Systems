"""Central configuration for the CPS5 tether-localization simulation.

All physical parameters live here so experiments are reproducible and the
assumptions are easy to cite. Units: SI (m, s, kg, N, rad).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = ROOT / "model" / "mjcf" / "cps5_water.xml"

RHO_WATER = 1000.0
G = 9.81


# --------------------------------------------------------------------------- #
# Tether
# --------------------------------------------------------------------------- #
@dataclass
class TetherConfig:
    body_prefix: str = "TB_"          # cable bodies: TB_first, TB_1..TB_(n-2), TB_last
    length: float = 15.0              # must match <composite size=...>
    # Discretisation. The cable is a chain of rigid capsules joined by ball joints
    # (inextensible, with bending/twist stiffness from the elasticity plugin).
    # n_intervals = number of candidate IMU-node intervals (XML: count=17 -> 16).
    # Each interval is split into `subdivisions` rigid segments so the cable can
    # BEND between two nodes (with subdivisions=1 every interval is a straight
    # stick and the "start" method is trivially exact). The XML file is not
    # edited: scene.py rewrites the composite count in memory.
    n_intervals: int = 15             # 15 x 1.0 m -> 16 IMU nodes (s = 0, 1, ..., 15 m) incl. both ends
    subdivisions: int = 5             # 15*5 = 75 segments of 0.2 m (cable can bend between nodes)
    # Per-joint armature of the cable joints. None -> XML value scaled by
    # (1/subdivisions)^3 so it stays proportional to the segment inertia
    # (the XML value 0.01 was chosen for 0.94 m segments). Damping: None = XML value.
    joint_armature: float | None = None
    joint_damping: float | None = None
    # Joint of the first cable segment at the vessel. XML: initial="none" = rigidly
    # fixed (a stiff stub; with the sagging start arc it is frozen ~65 deg down and
    # the cable kinks right after it). "ball" = free to swing, like a tether paid out
    # over a roller / A-frame (default).
    anchor_joint: str = "ball"        # "ball" | "none"
    # Optional joint limit (not used in the study): max rotation of each cable joint (ball-joint limit = bend + twist, deg),
    # optionally only on the last N metres of cable (ROV side). None -> unlimited (default).
    joint_limit_deg: float | None = None
    joint_limit_last_m: float | None = None
    log_shape: bool = True            # log every segment end ("cable_pos", float32) as ground truth
    # Orientation logged for an interior node (sits on a joint between two segments):
    # "central" = halfway rotation of the two adjacent segments (what an IMU clamped
    # on a smooth cable measures); "forward" = the segment after the node.
    node_attitude: str = "central"
    # Hydrodynamics (Morison-type cable drag)
    cd_normal: float = 1.2            # normal drag coefficient (cylinder)
    cd_tangent: float = 0.01          # skin-friction (tangential) coefficient
    # Buoyancy: "neutral" scales displaced volume so each segment is neutrally
    # buoyant (like a commercial ROV tether); "geometry" uses capsule volume.
    buoyancy_mode: str = "neutral"
    net_buoyancy_per_m: float = 0.0   # N/m added on top when mode == "neutral"


# --------------------------------------------------------------------------- #
# ROV
# --------------------------------------------------------------------------- #
@dataclass
class RovConfig:
    body_prefix: str = "cps5/"
    base_body: str = "cps5/base_link"
    # Buoyancy: "trim" -> total buoyancy = weight + net_buoyancy (CAD meshes
    # rarely give the true displacement); "mesh" -> rho * V_mesh * g.
    buoyancy_mode: str = "trim"
    net_buoyancy: float = 0.5         # N, slightly positive (fail-safe ascent)
    # Centre of buoyancy offset above CoM (m, body frame) -> passive righting.
    cob_offset: tuple = (0.0, 0.0, 0.02)
    # Quadratic drag 0.5*rho*Cd*A*|v|v, per body axis (x, y, z)
    cd: tuple = (1.0, 1.1, 1.2)
    area: tuple = (0.02, 0.035, 0.06)  # projected areas (m^2) - rough guess
    lin_damp: tuple = (2.0, 3.0, 4.0)  # linear damping N/(m/s), low-speed regime
    ang_damp_lin: float = 0.05         # N*m/(rad/s)
    ang_damp_quad: float = 0.02        # N*m/(rad/s)^2
    # Body axis that points "forward" (direction of travel). In the URDF,
    # base_link +x points to the bow (tail thruster at x = -0.209,
    # hull x in [-0.278, 0.179]), +z up, origin at the bottom of the hull.
    forward_axis: tuple = (1.0, 0.0, 0.0)
    # Tether attachment. The scene XML welds the cable tip to base_link, which
    # also locks rotation: the last 0.94 m rigid cable segment then acts as a
    # boom on the ROV (large pitch/yaw moments, tether twisted by every turn).
    # "connect" = ball joint (flexible strain relief), as on a real ROV.
    tether_joint: str = "connect"      # "connect" or "weld" (original XML)
    # Tether attachment point in base_link frame (m): at the stern, about CoM height
    # (CoM z = 0.045). The ROV IMU + pressure sensor stay at the base_link origin.
    tether_port: tuple = (-0.270, 0.0, 0.045)
    # Initial pose of the ROV (base_link origin, world frame) and its heading.
    # None -> legacy: ROV at the tip of the straight 15 m cable of the XML
    # (x = 15, tether fully stretched, 5.7 m from the first waypoint).
    # Otherwise the cable starts as a planar circular arc (in the vertical plane
    # through anchor and tip, sagging downwards) of exactly tether.length, so the
    # ROV can start near the survey area with a slack tether.
    start_pos: tuple | None = (11.5, -4.0, -0.5)
    start_yaw_deg: float = 0.0
    # Added mass (sim/added_mass.py): "ellipsoid" = Lamb coefficients of an
    # ellipsoid with the hull bounding-box aspect ratio and the displaced volume;
    # "manual" = added_mass_manual (m_x, m_y, m_z, I_x, I_y, I_z); "none".
    added_mass_mode: str = "ellipsoid"
    hull_extent: tuple = (0.457, 0.233, 0.099)   # m, base_link mesh bounding box (x, y, z)
    added_mass_manual: tuple = (0.24, 0.71, 3.7, 0.0021, 0.0143, 0.0017)
    # Free-joint translation dofs are world-aligned: one horizontal added mass
    # for world x/y. "surge" (ROV mostly moves forward) or "mean" of surge/sway.
    horizontal_added_mass: str = "surge"
    froude_krylov: bool = True          # force from accelerating water (waves): (rho V + M_A) du/dt


# --------------------------------------------------------------------------- #
# Thrusters
# --------------------------------------------------------------------------- #
@dataclass
class MotorSpec:
    """Outrunner BLDC motor. Values are typical hobby datasheet numbers
    (approximate - check the label / datasheet of the actual motors)."""
    model: str
    kv: float                  # rpm / V
    r_internal: float          # winding resistance (ohm)
    i_noload: float            # no-load current (A)
    i_max: float               # current limit used in the sim (ESC limit / motor rating, A)
    mass: float                # kg (motor only; CAD prop links carry their own mass)


@dataclass
class PropSpec:
    """Propeller in water. Diameter measured from the CAD prop meshes.
    K_T, K_Q: bollard (J = 0) coefficients of a small 3-blade marine-style prop
    (P/D ~ 1). Aero props have lower K_T but the resulting max thrust is similar
    because the motor is power/current limited. Replace with bench data."""
    diameter: float            # m
    k_t: float = 0.30          # T = K_T rho n^2 D^4
    k_q: float = 0.045         # Q = K_Q rho n^2 D^5
    reverse_ratio: float = 0.7  # reverse thrust / forward thrust (asymmetric blades)


MOTORS = {
    # A2212/13T, 1000 KV: Rm ~ 90 mOhm, I0 ~ 0.5 A @ 10 V, 12 A / 60 s, ~47 g
    "A2212_1000KV": MotorSpec("A2212 1000KV", kv=1000.0, r_internal=0.090, i_noload=0.5, i_max=10.0, mass=0.047),
    # A2212 930 KV (2212/920-930KV class): Rm ~ 110 mOhm, I0 ~ 0.4 A, ~52 g
    "A2212_930KV": MotorSpec("A2212 930KV", kv=930.0, r_internal=0.110, i_noload=0.4, i_max=10.0, mass=0.052),
    # SunnySky X2212-13 980 KV: Rm ~ 133 mOhm, I0 ~ 0.3 A @ 10 V, 15 A / 30 s, ~56 g
    "SunnySky_X2212_980KV": MotorSpec("SunnySky X2212 980KV", kv=980.0, r_internal=0.133, i_noload=0.3,
                                      i_max=10.0, mass=0.056),
}
PROP_A2212 = PropSpec(diameter=0.0486)   # max radial extent of A2212_*_link.stl = 24.3 mm
PROP_SUNNY = PropSpec(diameter=0.0560)   # max radial extent of Sunny_*_link.stl = 27.7-28.2 mm
SUPPLY_VOLTAGE = 12.0                    # V at the ESCs (3S LiPo / 12 V tether supply)
A2212_VARIANT = "A2212_1000KV"           # or "A2212_930KV" (both variants exist)


@dataclass
class ThrusterSpec:
    name: str
    link: str                  # propeller link (its local z = rotation/thrust axis)
    joint: str                 # propeller joint (spun for visualisation only)
    motor: MotorSpec = field(default_factory=lambda: MOTORS[A2212_VARIANT])
    prop: PropSpec = field(default_factory=lambda: PROP_A2212)
    supply_voltage: float = SUPPLY_VOLTAGE
    # Sign of thrust (along the site z-axis) in which the prop is efficient.
    # Max thrust / k_thrust in sim/motors.py are derived from motor + prop.
    forward_sign: int = 1
    spin_dir: int = 1          # +1 / -1 for counter-rotating props (visual + reaction torque sign)
    reaction_torque: bool = True   # add prop reaction torque K_Q*D/K_T * T about the axis
    time_constant: float = 0.10    # s, first-order ESC + motor + prop spin-up lag


def default_thrusters() -> list[ThrusterSpec]:
    """A2212 x3: vertical (heave/roll/pitch). SunnySky x2: horizontal (surge/yaw).

    Axis directions are taken from the URDF joint frames (site z): the A2212
    axes point down (body -z), the Sunny axes point -x (aft). forward_sign is
    an ASSUMPTION to confirm on the real ROV:
      * A2212: efficient direction pushes the ROV down (holds the positively
        buoyant ROV at depth)
      * Sunny: efficient direction pushes the ROV forward (+x, bow), i.e.
        negative thrust along the -x site axis.
    """
    a = MOTORS[A2212_VARIANT]
    s = MOTORS["SunnySky_X2212_980KV"]
    return [
        ThrusterSpec("thr_fl", "cps5/A2212_front_left_link", "cps5/A2212_front_left_joint", a, PROP_A2212,
                     forward_sign=1, spin_dir=1),
        ThrusterSpec("thr_fr", "cps5/A2212_front_right_link", "cps5/A2212_front_right_joint", a, PROP_A2212,
                     forward_sign=1, spin_dir=-1),
        ThrusterSpec("thr_tail", "cps5/A2212_tail_link", "cps5/A2212_tail_joint", a, PROP_A2212,
                     forward_sign=1, spin_dir=1),
        ThrusterSpec("thr_sl", "cps5/Sunny_left_link", "cps5/Sunny_left_joint", s, PROP_SUNNY,
                     forward_sign=-1, spin_dir=1),
        ThrusterSpec("thr_sr", "cps5/Sunny_right_link", "cps5/Sunny_right_joint", s, PROP_SUNNY,
                     forward_sign=-1, spin_dir=-1),
    ]


# --------------------------------------------------------------------------- #
# Environment: water current = depth profile + slow drift + waves + turbulence
# --------------------------------------------------------------------------- #
@dataclass
class CurrentConfig:
    enabled: bool = True
    # Mean current (at surface), heading measured from +x towards +y
    speed: float = 0.10                # m/s
    heading_deg: float = 90.0          # +y: cross-flow w.r.t. the tether spawn line
    profile_exponent: float = 1 / 7    # U(z) = U0 * ((z+h)/h)^(1/7)
    water_depth: float = 15.0          # h (pool floor at z = -h)
    # Slow variation of the mean current (tide / gusts)
    slow_amp: float = 0.3              # relative amplitude of speed modulation
    slow_period: float = 120.0         # s
    heading_wander_deg: float = 15.0   # +/- heading oscillation
    # Linear (Airy) surface waves
    wave_height: float = 0.3           # H (m); amplitude a = H/2
    wave_period: float = 4.0           # s
    wave_heading_deg: float = 60.0
    # Turbulence: Ornstein-Uhlenbeck process added to the current (uniform in space)
    turb_sigma: float = 0.03           # m/s stationary std
    turb_tau: float = 5.0              # s correlation time


# --------------------------------------------------------------------------- #
# Mission / controller
# --------------------------------------------------------------------------- #
@dataclass
class MissionConfig:
    depth: float = -3.0                # survey depth (z)
    # Planned path: "lawnmower" (boustrophedon lanes over `area`) or "figure8"
    # (infinity-shaped Lissajous curve x = cx + W/2 sin 2s, y = cy + H/2 sin s that
    # fills `area`, discretised into waypoints every fig8_spacing m, fig8_laps laps).
    pattern: str = "lawnmower"
    fig8_laps: int = 2
    fig8_spacing: float = 0.5          # m between waypoints along the curve
    # Lawnmower over a rectangle (x0, x1, y0, y1); must stay inside tether reach
    area: tuple = (6.0, 11.0, -4.0, 4.0)
    lane_spacing: float = 1.0          # m -> 9 lanes, mission ~ 300 s at 0.2 m/s
    accept_radius: float = 0.3
    cruise_speed: float = 0.2          # m/s, desired surge (survey imaging speed)
    # ILOS guidance along each lane (lookahead and integral gain for crab angle)
    los_lookahead: float = 1.5         # m
    los_ki: float = 0.4
    los_int_max: float = 3.0
    # Gains
    kp_surge: float = 8.0              # N per (m/s) of speed error
    ki_surge: float = 4.0              # N per (m/s * s); takes up tether drag
    int_surge_max: float = 1.0         # (m/s * s) -> max 4 N from the integral
    kp_yaw: float = 1.0
    kd_yaw: float = 0.3
    kp_depth: float = 20.0
    kd_depth: float = 15.0
    ki_depth: float = 2.0
    fz_max: float = 8.0                # N, saturation of the depth command
    kp_att: float = 3.0               # roll / pitch stabilisation
    kd_att: float = 0.6


# --------------------------------------------------------------------------- #
# Simulation / logging
# --------------------------------------------------------------------------- #
@dataclass
class RateConfig:
    """Sample / update rates of the on-board loop (CPS5: Raspberry Pi 5 + Pixhawk/ArduSub).

    Physics runs at 1/timestep (1 kHz). Every signal the controller uses is
    sampled at its own rate and held (zero-order hold) in between; the thrust
    command reaching the ESCs is held at esc_hz. None = every physics step (ideal).
    """
    control_hz: float | None = 400.0   # ArduSub main loop: attitude, depth hold, thrust allocation
    imu_hz: float | None = 400.0       # attitude + body rates from the Pixhawk EKF3
    depth_hz: float | None = 25.0      # MS5837-30BA at OSR 8192 (2 x 18 ms conversions per reading)
    nav_hz: float | None = 10.0        # position / velocity fed to the guidance (Pi 5 -> MAVLink)
    esc_hz: float | None = 50.0        # PWM update to the ESCs (standard servo rate; ArduSub up to 490 Hz)


@dataclass
class BallastConfig:
    """Drupt et al. (IEEE JOE 2024) baseline: sliding ballast (pulley + lead) riding on the tether.

    Physics (drupt/ballast.py): the ballast is a point load (wet weight + drag) on the composite
    cable that slides to the lowest neighbouring cable segment (frictionless pulley -> minimum
    potential energy). End stops keep it between the two cable IMUs, as in the paper.
    """
    enabled: bool = False
    mass: float = 0.2                  # kg; paper: 240 g, rule of thumb <= 1/10 of the ROV mass (CPS5 ~2 kg)
    density: float = 11300.0           # kg/m^3 (lead); pulley assumed neutrally buoyant
    cd: float = 1.0                    # drag coefficient of pulley + lead
    area: float = 0.0015               # m^2 projected area
    stop_nodes: tuple = (1, 14)        # ballast stays strictly between these tether nodes (end stops)
    # Drupt estimator
    imu_nodes: tuple = (1, 14)         # one cable IMU on each branch, near the cable ends (paper: 0.2-0.8 m)
    pulley_radius: float = 0.02175     # m (paper). 0 -> NP-model (straight lines only)


@dataclass
class SimConfig:
    duration: float = 300.0
    log_rate: float = 50.0             # Hz
    settle_time: float = 5.0           # s before the mission starts (tether sinks/settles)
    seed: int = 0
    prop_visual_scale: float = 0.05    # scale of prop spin in the viewer (visual only)
    # Constraint solver. The only constraint is the 3-row tether->ROV ball joint;
    # Newton builds an nv x nv Hessian (nv ~ 250 with the refined cable) and is
    # 2x slower than PGS for identical results.
    solver: str = "PGS"                # "PGS" | "CG" | "Newton"
    tether: TetherConfig = field(default_factory=TetherConfig)
    rov: RovConfig = field(default_factory=RovConfig)
    thrusters: list = field(default_factory=default_thrusters)
    current: CurrentConfig = field(default_factory=CurrentConfig)
    mission: MissionConfig = field(default_factory=MissionConfig)
    rates: RateConfig = field(default_factory=RateConfig)
    ballast: BallastConfig = field(default_factory=BallastConfig)
