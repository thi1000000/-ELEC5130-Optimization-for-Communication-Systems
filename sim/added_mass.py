"""Added mass / inertia of the ROV from an equivalent ellipsoid (Lamb, 1932).

A body accelerating in water must also accelerate the surrounding fluid; this
acts as extra (direction-dependent) inertia. For a 2 kg ROV it is of the same
order as the dry mass, so it changes how fast the ROV responds to thrust.

Ellipsoid with semi-axes a (x), b (y), c (z) and volume V:
    alpha0 = a b c * int_0^inf du / ((a^2+u) * Delta(u)),  Delta = sqrt((a^2+u)(b^2+u)(c^2+u))
    (beta0, gamma0: same with b^2, c^2)
    m_x = alpha0 / (2 - alpha0) * rho * V                 (similar for y, z)
    I_x = rho V / 5 * (b^2-c^2)^2 (gamma0-beta0) / (2(b^2-c^2) + (b^2+c^2)(beta0-gamma0))   (cyclic)

In MuJoCo the added mass is put into the armature of the ROV free joint
(implicit -> unconditionally stable, and it adds inertia without adding
weight). Limitation: translational free-joint dofs are world-aligned, so the
horizontal added mass is one value for world x and y (the surge value by
default); rotational dofs are body-aligned and therefore exact.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def _shape_integrals(a: float, b: float, c: float) -> tuple[float, float, float]:
    def delta(u):
        return np.sqrt((a * a + u) * (b * b + u) * (c * c + u))

    out = []
    for s in (a, b, c):
        val, _ = quad(lambda u, s=s: 1.0 / ((s * s + u) * delta(u)), 0.0, np.inf, limit=200)
        out.append(a * b * c * val)
    return tuple(out)


def ellipsoid_added_mass(a: float, b: float, c: float, rho: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (added mass [m_x, m_y, m_z] in kg, added inertia [I_x, I_y, I_z] in kg m^2)."""
    al, be, ga = _shape_integrals(a, b, c)
    V = 4.0 / 3.0 * np.pi * a * b * c
    m = rho * V * np.array([al / (2 - al), be / (2 - be), ga / (2 - ga)])

    def rot(p2, q2, kp, kq):           # rotation about the third axis; p, q the other two
        den = 2 * (p2 - q2) + (p2 + q2) * (kp - kq)
        return 0.0 if abs(p2 - q2) < 1e-12 else rho * V / 5 * (p2 - q2) ** 2 * (kq - kp) / den

    I = np.array([rot(b * b, c * c, be, ga),
                  rot(c * c, a * a, ga, al),
                  rot(a * a, b * b, al, be)])
    return m, I


def equivalent_ellipsoid(extent: tuple, volume: float) -> np.ndarray:
    """Semi-axes with the aspect ratio of the hull bounding box `extent` (full lengths) and given volume."""
    e = np.asarray(extent, float) / 2
    k = (volume / (4.0 / 3.0 * np.pi * np.prod(e))) ** (1.0 / 3.0)
    return k * e
