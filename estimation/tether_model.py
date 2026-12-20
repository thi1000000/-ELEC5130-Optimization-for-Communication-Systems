"""Geometric model of a tether segment between two sensor nodes.

Given unit tangents t_a, t_b measured at the two ends and the known arc
length L between them, predict the chord vector  d = p_b - p_a.

Methods
-------
"start"          d = L * t_a                     (Drupt-style: first-node direction only)
"end"            d = L * t_b                     (only the far-end direction; used for the first
                                                  segment, since the vessel anchor has no IMU)
"bisector"       d = L * b,   b = (t_a + t_b)/|t_a + t_b|
"bisector_chord" d = L * sinc(theta/2) * b       (theta = angle between t_a and t_b)

The bisector + chord factor is exact for a planar circular arc: the chord of
an arc of length L and turning angle theta has direction b and length
L * sin(theta/2) / (theta/2).
"""

from __future__ import annotations

import numpy as np

METHODS = ("start", "bisector", "bisector_chord")
END_METHODS = ("start", "end")              # one-sided models for un-instrumented ends


def chord_factor(theta: np.ndarray) -> np.ndarray:
    """sin(theta/2) / (theta/2), with the theta -> 0 limit handled."""
    return np.sinc(theta / (2 * np.pi))   # np.sinc(x) = sin(pi x)/(pi x)


def segment_vectors(t_a: np.ndarray, t_b: np.ndarray, L: np.ndarray, method: str = "bisector_chord") -> np.ndarray:
    """Vectorised chord prediction. t_a, t_b: (..., 3) unit vectors; L broadcastable to (...)."""
    L = np.asarray(L)[..., None]
    if method == "start":
        return L * t_a
    if method == "end":
        return L * t_b
    s = t_a + t_b
    norm = np.linalg.norm(s, axis=-1, keepdims=True)
    b = np.where(norm > 1e-9, s / np.maximum(norm, 1e-12), t_a)
    if method == "bisector":
        return L * b
    if method == "bisector_chord":
        cos_th = np.clip(np.sum(t_a * t_b, axis=-1), -1.0, 1.0)
        theta = np.arccos(cos_th)[..., None]
        return L * chord_factor(theta) * b
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def select_nodes(n_total: int, n_sensors: int) -> np.ndarray:
    """Indices of sensor nodes, evenly spread, always including the anchor (0) and the tip (n_total-1).

    n_total   : number of node points available in the log (incl. anchor and tip)
    n_sensors : number of instrumented nodes excluding the anchor (>= 1; 1 = tip only)
    """
    last = n_total - 1
    n_sensors = int(np.clip(n_sensors, 1, last))
    idx = np.round(np.linspace(0, last, n_sensors + 1)).astype(int)
    return np.unique(idx)
