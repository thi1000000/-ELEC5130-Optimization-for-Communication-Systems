"""Helpers shared by the comparison of Drupt's method with the other estimators (experiments/study.py)."""

from __future__ import annotations

import numpy as np


def _prep(path):
    from estimation.data import load_run
    full = load_run(path)
    lr = 1.0 / np.median(np.diff(full.t))
    t0 = float(full.config["settle_time"])
    t1 = float(full.t[np.argmax(full.mission_done)]) if full.mission_done.any() else float(full.t[-1])
    run = full.subsample(int(round(lr / 5)), t_min=t0, t_max=t1)
    run_dr = full.subsample(int(round(lr / 10)), t_min=t0, t_max=t1)
    rf = full.subsample(1, t_min=t0, t_max=t1)
    return full, run, run_dr, rf


def smooth(p, t, window_s):
    """Centred moving average over window_s seconds (offline, edges padded) - a simple filter added
    to Drupt's per-frame closed form, which the paper uses unfiltered."""
    n = max(1, int(round(window_s / float(np.median(np.diff(t))))))
    if n <= 1:
        return p
    k = np.ones(n) / n
    pad = np.pad(p, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(p.shape[1])], axis=1)
