"""Create data/run_s0.npz for the four log-based tests (17 nodes = 16 intervals, seed 0, 0.1 m/s; ~5 min)."""

from sim.config import ROOT, SimConfig
from sim.run_sim import run

if __name__ == "__main__":
    cfg = SimConfig(duration=300.0, seed=0)
    cfg.tether.n_intervals = 16
    run(cfg, ROOT / "data" / "run_s0.npz", viewer=False, realtime=False)
