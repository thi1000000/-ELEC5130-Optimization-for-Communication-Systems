"""Drupt et al. (2024) estimator: the cable is two straight branches A->B->E meeting at the sliding
ballast B (plus, in the P-model, an arc around the pulley of radius r).

Measured: unit direction d1 of branch AB (cable IMU 1), d2 of branch BE (cable IMU 2), and the
depth of the cable end E (ROV pressure sensor + attitude). Known: anchor A and the cable length L_c.
Unknown: branch lengths l1, l2. Two linear equations
    l1 + l2               = L_hat(theta)             (cable length, eq. 5/12)
    l1 d1_z + l2 d2_z     = z_E - z_A                (depth of E)
give l1, l2 and E = A + l1 d1 + l2 d2.

`estimate` solves this vector form; `estimate_paper` evaluates the paper's angle formulas
(eqs. 12-24, angles alpha/beta/mu/eta in the frame F_O with z down) - both give the same E
(tests/test_drupt.py). Eq. (80) of the paper has sign typos for BE; we follow eqs. (13)/(74).
The pulley term only matters for large pulleys (the paper finds no gain with IMU data).
"""

from __future__ import annotations

import numpy as np


def length_hat(Lc: float, theta: np.ndarray, r: float, L_max: float | None = None) -> np.ndarray:
    """Eq. (12): straight-line length l1 + l2 when the cable wraps a pulley of radius r.
    theta = interior angle ABE at the ballast. Saturated at L_max (paper: avoids theta -> 0)."""
    if r <= 0:
        return np.full_like(np.asarray(theta, float), Lc)
    x = np.pi - np.asarray(theta, float)
    L = Lc - r * x + 2.0 * np.tan(x / 2.0) * r
    L_max = Lc + 10 * r if L_max is None else L_max
    return np.where((L > L_max) | ~np.isfinite(L), Lc, L)


def estimate(d1: np.ndarray, d2: np.ndarray, z_E: np.ndarray, anchor: np.ndarray, Lc: float,
             r: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Vector form. d1, d2 (F, 3) branch directions in the world frame (z up), d1 pointing from
    A to B and d2 from B to E; z_E (F,) world z of the cable end. Returns E (F, 3) and (l1, l2) (F, 2)."""
    d1 = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 = d2 / np.linalg.norm(d2, axis=-1, keepdims=True)
    theta = np.arccos(np.clip(np.einsum("ij,ij->i", -d1, d2), -1.0, 1.0))
    L = length_hat(Lc, theta, r)
    dz = z_E - anchor[2]
    det = d2[:, 2] - d1[:, 2]
    det = np.where(np.abs(det) < 1e-6, np.sign(det + 1e-12) * 1e-6, det)  # parallel branches
    l1 = np.clip((L * d2[:, 2] - dz) / det, 0.0, L)
    l2 = L - l1
    E = anchor + l1[:, None] * d1 + l2[:, None] * d2
    return E, np.stack([l1, l2], axis=1)


def angles_paper(d1: np.ndarray, d2: np.ndarray):
    """alpha, mu (branch AB) and beta, eta (branch BE) in F_O = (x, -y, -z) of the world (z down),
    following eqs. (13), (74): AB = (l1x sin a, l1y sin mu, +l1x cos a), BE = (l2x sin b, l2y sin eta, -l2x cos b)."""
    f = np.array([1.0, -1.0, -1.0])
    u, w = d1 * f, d2 * f
    alpha, mu = np.arctan2(u[:, 0], u[:, 2]), np.arctan2(u[:, 1], u[:, 2])
    beta, eta = np.arctan2(w[:, 0], -w[:, 2]), np.arctan2(w[:, 1], -w[:, 2])
    return alpha, beta, mu, eta


def estimate_paper(alpha, beta, mu, eta, zE_O, Lc: float, r: float = 0.0, l0: float = 0.0, sb: int = 1):
    """Paper's closed form (eqs. 12-24). zE_O: depth of E below O (positive). Returns E in F_O."""
    a1 = np.sqrt(1 + np.tan(mu) ** 2 * np.cos(alpha) ** 2)                     # (20)
    a2 = np.sqrt(1 + np.tan(eta) ** 2 * np.cos(beta) ** 2)                     # (21)
    a3 = np.sqrt(np.sin(mu) ** 2 + (np.cos(mu) / np.cos(alpha)) ** 2)          # (23)
    a4 = np.sqrt(np.sin(eta) ** 2 + (np.cos(eta) / np.cos(beta)) ** 2)         # (24)
    # interior angle at B from the branch unit vectors (eq. 22 is this dot product, up to the BE sign typo)
    u1 = np.stack([np.sin(alpha) / a1, np.sin(mu) / a3, np.cos(alpha) / a1], -1)
    u2 = np.stack([np.sin(beta) / a2, np.sin(eta) / a4, -np.cos(beta) / a2], -1)
    theta = np.arccos(np.clip(np.einsum("ij,ij->i", -u1, u2), -1, 1))
    L = length_hat(Lc, theta, r)                                                # (12)
    l2 = (L * np.cos(alpha) / a1 - sb * (zE_O - l0)) / (np.cos(alpha) / a1 + np.cos(beta) / a2)  # (19)
    l1 = L - l2                                                                  # (18)
    l1x, l1y, l2x, l2y = l1 / a1, l1 / a3, l2 / a2, l2 / a4                      # (14)-(17)
    xE = l1x * np.sin(alpha) + l2x * np.sin(beta)                                # (13)
    yE = l1y * np.sin(mu) + l2y * np.sin(eta)
    return np.stack([xE, yE, zE_O], axis=-1)
