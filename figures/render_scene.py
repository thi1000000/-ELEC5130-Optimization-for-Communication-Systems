"""Offscreen render of the ROV and the last metres of tether -> results/figures/fig_sim_rov_tether.png.

    python -m figures.render_scene                 # default: current 0.1 m/s, snapshot at t = 60 s
    python -m figures.render_scene --t 120 --current-speed 0.2

Runs the normal simulation (sim.run_sim.Simulation, same controller and hydrodynamics) up to
the snapshot time, then renders the view with mujoco.Renderer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from sim.config import SimConfig  # noqa: E402
from sim.run_sim import Simulation  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "figures"
W, H = 1600, 900


def render(sim: Simulation, lookat, distance, azimuth, elevation, show_sites=False) -> np.ndarray:
    m, d = sim.model, sim.data
    r = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    opt = mujoco.MjvOption()
    if show_sites:
        opt.sitegroup[:] = 1
    r.update_scene(d, camera=cam, scene_option=opt)
    img = r.render()
    r.close()
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t", type=float, default=60.0, help="snapshot time (s)")
    ap.add_argument("--current-speed", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = SimConfig(duration=args.t, seed=args.seed)
    cfg.current.speed = args.current_speed
    sim = Simulation(cfg)
    m, d = sim.model, sim.data
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    for _ in range(int(args.t / m.opt.timestep)):
        sim.step()

    rov = d.xpos[sim.info.rov_base_id].copy()
    heading = np.degrees(np.arctan2(rov[1], rov[0]))             # vessel -> ROV direction
    look = rov + [-0.6 * np.cos(np.radians(heading)), -0.6 * np.sin(np.radians(heading)), 0.2]
    img = render(sim, look, 3.5, heading + 140, -18, True)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.imsave(OUT / "fig_sim_rov_tether.png", img)
    print(f"saved {OUT / 'fig_sim_rov_tether.png'}   (t = {d.time:.1f} s, ROV at {np.round(rov, 2)})")


if __name__ == "__main__":
    main()
