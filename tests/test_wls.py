"""Tests for the tether segment models and the WLS estimator.

Run from the project root:  python -m pytest -q
Tests that need a simulation log are skipped when data/run_s0.npz is missing
(logs are not committed). They use a 17-node cable without IMUs at its two ends; create the log with
    python -m tests.make_test_log
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from estimation import wls
from estimation.tether_model import segment_vectors, select_nodes

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "run_s0.npz"


# --------------------------------------------------------------------------- #
# Synthetic geometry
# --------------------------------------------------------------------------- #
def planar_arc(radius: float, n: int, length: float):
    """n equally spaced points on a circular arc in the x-z plane, with unit tangents."""
    phi = np.linspace(0.0, length / radius, n)
    p = np.stack([radius * np.sin(phi), np.zeros(n), -radius * (1 - np.cos(phi))], axis=1)
    t = np.stack([np.cos(phi), np.zeros(n), -np.sin(phi)], axis=1)
    return p, t


def test_bisector_chord_exact_on_circular_arc():
    p, t = planar_arc(radius=3.0, n=6, length=7.5)
    L = np.full(5, 1.5)
    true = np.diff(p, axis=0)
    err = {m: np.abs(segment_vectors(t[:-1], t[1:], L, m) - true).max()
           for m in ("start", "end", "bisector", "bisector_chord")}
    assert err["bisector_chord"] < 1e-12
    assert err["bisector_chord"] < err["bisector"] < err["start"]


def test_straight_cable_all_models_agree():
    t = np.tile([1.0, 0.0, 0.0], (4, 1))
    for m in ("start", "end", "bisector", "bisector_chord"):
        np.testing.assert_allclose(segment_vectors(t[:-1], t[1:], 2.0, m), np.tile([2.0, 0, 0], (3, 1)))


def test_select_nodes_keeps_anchor_and_tip():
    for k in (1, 2, 4, 8, 16):
        idx = select_nodes(17, k)
        assert idx[0] == 0 and idx[-1] == 16 and len(idx) == k + 1


def test_rov_tip_transform_roundtrip():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((5, 3, 3)))
    p = rng.standard_normal((5, 3))
    port = np.array([-0.27, 0.0, 0.045])
    np.testing.assert_allclose(wls.rov_from_tip(wls.tip_from_rov(p, q, port), q, port), p, atol=1e-12)


def test_no_tether_imu_is_rejected():
    t = np.tile([1.0, 0.0, 0.0], (2, 2, 1))
    with pytest.raises(ValueError):
        wls.estimate(t, np.zeros((2, 2)), np.array([0.0, 15.0]), np.zeros(3))


def synthetic_problem(F=4, seed=1):
    """Noisy tangents/depths on a planar arc, enough to make the residuals non-zero."""
    rng = np.random.default_rng(seed)
    p, t = planar_arc(radius=6.0, n=9, length=12.0)
    s = np.linspace(0.0, 12.0, 9)
    tan = np.repeat(t[None], F, axis=0) + 0.03 * rng.standard_normal((F, 9, 3))
    tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
    depth = np.repeat(p[None, :, 2], F, axis=0) + 0.02 * rng.standard_normal((F, 9))
    dr = 0.05 * rng.standard_normal((F - 1, 3))
    return tan, depth, s, p[0], dr


@pytest.mark.parametrize("fused", [False, True])
def test_cvxpy_matches_numpy_synthetic(fused):
    tan, depth, s, anchor, dr = synthetic_problem()
    kw = dict(dr_delta=dr if fused else None)
    a = wls.estimate(tan, depth, s, anchor, solver="numpy", **kw)
    b = wls.estimate(tan, depth, s, anchor, solver="cvxpy", **kw)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_current_estimation_recovers_constant_drift():
    """ROV holds station against a current u: the tether shows a static tip, while DR (velocity
    relative to the water) reports a steady motion of -u. The current-aware fused mode must
    recover u and keep the tip in place; plain fused is pulled towards the biased DR."""
    rng = np.random.default_rng(1)
    F, dt, u = 60, 0.5, np.array([0.0, 0.2, 0.0])
    p, t = planar_arc(radius=6.0, n=9, length=12.0)
    s = np.linspace(0.0, 12.0, 9)
    tan = np.repeat(t[None], F, axis=0) + 0.02 * rng.standard_normal((F, 9, 3))
    tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
    depth = np.repeat(p[None, :, 2], F, axis=0)
    dr = np.tile(-u * dt, (F - 1, 1))
    plain = wls.WLSWeights(sigma_dr_step=0.005)
    aware = wls.WLSWeights(sigma_dr_step=0.005, current_window_s=10.0)
    tip_plain = wls.estimate(tan, depth, s, p[0], weights=plain, dr_delta=dr)[:, -1]
    nodes, cur = wls.estimate(tan, depth, s, p[0], weights=aware, dr_delta=dr, dt=dt, return_current=True)
    np.testing.assert_allclose(cur, np.tile(u, (F, 1)), atol=0.02)
    err_aware = np.linalg.norm(nodes[:, -1] - p[-1], axis=1).max()
    err_plain = np.linalg.norm(tip_plain - p[-1], axis=1).max()
    assert err_aware < 0.3 * err_plain


def test_current_cvxpy_matches_numpy():
    tan, depth, s, anchor, dr = synthetic_problem()
    w = wls.WLSWeights(current_window_s=2.0)
    a = wls.estimate(tan, depth, s, anchor, weights=w, dr_delta=dr, dt=0.5, solver="numpy")
    b = wls.estimate(tan, depth, s, anchor, weights=w, dr_delta=dr, dt=0.5, solver="cvxpy")
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_spline_residual_consistent_on_arc_and_cvxpy_matches():
    """Noise-free circular arc: adding the C2-spline (Simpson) residuals keeps the exact
    bisector_chord solution within a few mm; numpy and CVXPY agree with spline + smoothing."""
    p, t = planar_arc(radius=6.0, n=9, length=12.0)
    s = np.linspace(0.0, 12.0, 9)
    F = 3
    tan, depth = np.repeat(t[None], F, axis=0), np.repeat(p[None, :, 2], F, axis=0)
    w = wls.WLSWeights(sigma_spline=0.001)
    # ends with known tangents (first/last_method=None) so the chord model alone is exact
    est = wls.estimate(tan, depth, s, p[0], weights=w, first_method=None, last_method=None)
    assert np.abs(est[0] - p).max() < 0.01
    tan, depth, s, anchor, _ = synthetic_problem()
    w = wls.WLSWeights(**wls.SPLINE)
    a = wls.estimate(tan, depth, s, anchor, weights=w, solver="numpy")
    b = wls.estimate(tan, depth, s, anchor, weights=w, solver="cvxpy")
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_inextensible_constraint_holds_and_is_inactive_when_feasible():
    tan, depth, s, anchor, _ = synthetic_problem()
    L = np.diff(s)
    soc = wls.estimate(tan, depth, s, anchor, inextensible=True)
    assert (np.linalg.norm(np.diff(soc, axis=1), axis=-1) - L).max() < 1e-5
    # noise-free straight cable: the unconstrained optimum has |seg| = L exactly -> same solution
    t = np.tile([1.0, 0.0, 0.0], (2, 5, 1))
    s2 = np.linspace(0, 4, 5)
    a = wls.estimate(t, np.zeros((2, 5)), s2, np.zeros(3))
    b = wls.estimate(t, np.zeros((2, 5)), s2, np.zeros(3), inextensible=True)
    np.testing.assert_allclose(a, b, atol=1e-4)


# --------------------------------------------------------------------------- #
# Simulation log (noise-free)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def run():
    if not LOG.exists():
        pytest.skip(f"{LOG.name} not found (create it with python -m tests.make_test_log)")
    from estimation.data import load_run
    full = load_run(LOG)
    return full.subsample(25, t_min=float(full.config["settle_time"]))       # 2 Hz


def tip_rmse(run, method, n_imu, **kw):
    idx = select_nodes(run.node_pos.shape[1], n_imu + 1)
    est = wls.estimate(run.node_tangent[:, idx], run.node_pos[:, idx, 2], run.s[idx], run.node_pos[0, 0],
                       method, **kw)
    e = est[:, -1, :2] - run.node_pos[:, -1, :2]
    return float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))


def test_cvxpy_matches_numpy_on_log(run):
    sub = run.subsample(10)
    idx = select_nodes(sub.node_pos.shape[1], 16)
    args = (sub.node_tangent[:, idx], sub.node_pos[:, idx, 2], sub.s[idx], sub.node_pos[0, 0])
    np.testing.assert_allclose(wls.estimate(*args, solver="numpy"), wls.estimate(*args, solver="cvxpy"), atol=1e-6)


def test_bisector_chord_beats_start_with_most_nodes(run):
    assert tip_rmse(run, "bisector_chord", 15) < tip_rmse(run, "start", 15)


def test_error_decreases_with_more_imus(run):
    errs = [tip_rmse(run, "bisector_chord", n) for n in (1, 3, 7, 15)]
    assert all(a > b for a, b in zip(errs, errs[1:]))


def test_tether_tip_far_better_than_dead_reckoning(run):
    from estimation.dead_reckoning import dead_reckon_full
    from estimation.noise import PRESETS
    dr = dead_reckon_full(run, "thrust_model", "ahrs", PRESETS["none"], np.random.default_rng(0))
    port = np.asarray(run.config["rov"]["tether_port"], float)
    dr_tip = wls.tip_from_rov(dr.pos, run.rov_R, port)
    e_dr = float(np.sqrt(np.mean(np.sum((dr_tip[:, :2] - run.node_pos[:, -1, :2]) ** 2, axis=1))))
    assert tip_rmse(run, "bisector_chord", 15) < 0.1 * e_dr


def test_admm_matches_cvxpy_soc():
    """ADMM (ball projections) reaches the CVXPY SOCP optimum, incl. the duals of the cones."""
    import cvxpy as cp
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    F, n = 4, 6
    anchor = np.zeros(3)
    L = np.ones(n)
    # target points of a cable stretched by 30 %, plus noise -> many active cones
    pts = np.cumsum(np.tile([1.3, 0.0, -0.2], (F, n, 1)), axis=1) + 0.05 * rng.standard_normal((F, n, 3))
    A = sp.identity(F * n * 3, format="csr")
    b = pts.ravel()
    info = {}
    xa = wls.solve_soc_admm(A, b, F, n, L, anchor, tol=1e-9, info=info)
    D, c = wls.segment_operator(F, n, anchor)
    x = cp.Variable(F * n * 3)
    con = cp.norm(cp.reshape(D @ x - c, (F * n, 3), order="C"), 2, axis=1) <= np.tile(L, F)
    cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b)), [con]).solve()
    assert np.abs(xa - x.value).max() < 1e-4
    assert np.abs(info["lam"] - con.dual_value).max() < 1e-3 * max(1.0, np.abs(con.dual_value).max())
