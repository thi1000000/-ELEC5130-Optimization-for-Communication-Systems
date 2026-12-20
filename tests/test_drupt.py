"""Drupt et al. (2024) baseline: estimator geometry and energy model."""

import numpy as np

from drupt import model as M


def _two_branch(rng, F=50, Lc=15.0):
    """Random exact V-shaped cables A -> B -> E with l1 + l2 = Lc (B below A and E)."""
    A = np.zeros(3)
    l1 = rng.uniform(3, 12, F)
    l2 = Lc - l1
    def unit(z_sign):
        v = rng.normal(size=(F, 3))
        v[:, 2] = z_sign * np.abs(v[:, 2]) - z_sign * 0.5
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    d1, d2 = unit(-1.0), unit(1.0)          # down to the ballast, then up to the ROV
    B = A + l1[:, None] * d1
    E = B + l2[:, None] * d2
    return A, d1, d2, E, Lc


def test_vector_form_recovers_exact_two_branch_cable():
    A, d1, d2, E, Lc = _two_branch(np.random.default_rng(0))
    Eh, l12 = M.estimate(d1, d2, E[:, 2], A, Lc)
    np.testing.assert_allclose(Eh, E, atol=1e-9)
    np.testing.assert_allclose(l12.sum(1), Lc)


def test_paper_closed_form_matches_vector_form():
    A, d1, d2, E, Lc = _two_branch(np.random.default_rng(1))
    a, b, mu, eta = M.angles_paper(d1, d2)
    E_O = M.estimate_paper(a, b, mu, eta, -(E[:, 2] - A[2]), Lc)
    np.testing.assert_allclose(E_O * np.array([1, -1, -1]) + A, E, atol=1e-9)
    # with a pulley (P-model) both forms still agree
    Ev, _ = M.estimate(d1, d2, E[:, 2], A, Lc, r=0.05)
    Ep = M.estimate_paper(a, b, mu, eta, -(E[:, 2] - A[2]), Lc, r=0.05) * np.array([1, -1, -1]) + A
    np.testing.assert_allclose(Ep, Ev, atol=1e-9)


def test_pulley_length_hat():
    # straight-through cable (theta = pi) -> no wrap; a fold adds length (tan(x/2) >= x/2)
    assert M.length_hat(15.0, np.array([np.pi]), 0.02)[0] == 15.0
    assert M.length_hat(15.0, np.array([np.pi / 2]), 0.02)[0] > 15.0
    assert M.length_hat(15.0, np.array([0.01]), 0.02)[0] == 15.0          # saturation (eq. 12 diverges)


def test_energy_zero_thrust_and_monotone():
    from types import SimpleNamespace
    from drupt.energy import thruster_power
    T = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [2, 2, 2, 2, 2.0]])
    p = thruster_power(SimpleNamespace(thrust=T))["power"]
    assert np.all(p[0] == 0) and np.all(p[2] > p[1]) and np.all(p[1] > 0)
