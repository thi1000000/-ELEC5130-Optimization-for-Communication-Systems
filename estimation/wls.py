"""Weighted least-squares estimation of tether node and ROV positions.

Unknowns: positions of the instrumented nodes j = 1..N-1 (node 0 is the vessel
anchor, known from GPS; node N-1 is the tether tip = ROV attachment point),
for every frame f in a batch.

Residuals (all linear in the unknowns, IMU directions are fixed inputs):
  segment   (p_j - p_{j-1}) - d_j(t_{j-1}, t_j, L_j)        weight 1 / (sigma_seg * L_j)
  depth     p_j.z - z_j  (pressure sensors / ROV depth)     weight 1 / sigma_depth
  DR        (p_tip[f+1] - p_tip[f]) - Delta_DR[f] - u_w dt   weight 1 / sigma_dr_step   (fused mode)
  current   u_w - u_{w-1}                                    weight 1 / sigma_current_change
  spline    C2 cubic spline through the nodes whose node tangents equal the IMU tangents
            (optional, sigma_spline). For interior IMU node j with neighbours j-1, j+1
            (spacings h0 = s_j - s_{j-1}, h1 = s_{j+1} - s_j):
              3 [h1/h0 (p_j - p_{j-1}) + h0/h1 (p_{j+1} - p_j)] - (h1 t_{j-1} + 2 (h0+h1) t_j + h0 t_{j+1})
            = 0 for an interpolating C2 cubic in arc length with dr/ds = t at the nodes.
            Uniform spacing h: p_{j+1} - p_{j-1} = h/3 (t_{j-1} + 4 t_j + t_{j+1})  (Simpson's rule).
  temporal  p_j[f+1] - p_j[f]                    (optional, sigma_vel: node stays close)
            p_j[f+1] - 2 p_j[f] + p_j[f-1]       (optional, sigma_acc: constant velocity)

The DR increments come from the thrust model, i.e. velocity relative to the WATER.
Optionally (`current_window_s`), the unknown water current u_w (one 3-vector per
window of that length) is added to the unknowns, so the systematic gap between DR and
tether is explained as current instead of pulling the tip estimate. u_w enters
linearly, hence the problem stays a linear least-squares (convex QP).

=> minimise || W (A x - b) ||^2 : a convex quadratic program, solved either
in closed form (sparse normal equations, fast) or with CVXPY (reference solver).

Un-instrumented ends (default arguments; the study instruments both ends and
passes first_method=last_method=None): neither the vessel anchor nor the
tether tip carries an IMU (anchor: GPS position only, the cable swings freely
over the roller; tip: ball joint to the ROV, the ROV IMU does not measure the
cable tangent). The FIRST segment uses only the tangent of node 1
(`first_method="end"`), the LAST segment only the tangent of the node before
the tip (`last_method="start"`). At least one tether IMU is required.
The tip POSITION is the tether port; the ROV reference point (base_link origin,
where the ROV IMU + pressure sensor sit) is p_rov = p_tip - R_rov @ port
(see rov_from_tip), and the tip depth comes from the ROV pressure sensor as
z_tip = z_rov + (R_rov @ port)_z.
"""

from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .tether_model import segment_vectors


@dataclass
class WLSWeights:
    sigma_seg: float = 0.05        # relative chord-model error (m per m of arc length)
    sigma_depth: float = 0.02      # m (floor value; keeps weights finite with noise-free data)
    sigma_dr_step: float = 0.01    # m per DR increment (used by build_system)
    # Fused mode helpers (experiments/study.py): sigma_dr_step = sigma_dr_rate * dt.
    # The DR increments are biased by the unknown current (~0.1-0.2 m/s), so the
    # rate is of that order; the batch window bounds how long DR is trusted.
    sigma_dr_rate: float = 0.15    # m/s
    window_s: float = 10.0         # s per fused batch
    # Current-aware fused mode: None -> current assumed zero (plain fused).
    current_window_s: float | None = None   # s per current unknown u_w
    sigma_current_change: float = 0.02      # m/s, allowed change of u between windows
    # Optional extra residual blocks (None = off)
    sigma_spline: float | None = None       # m, C2-cubic-spline (Simpson) residual
    sigma_vel: float | None = None          # m per frame, p_j[f+1] - p_j[f]
    sigma_acc: float | None = None          # m per frame^2, p_j[f+1] - 2 p_j[f] + p_j[f-1]


# Current-aware fused mode, tuned on preliminary logs (0 / 0.1 / 0.2 m/s, two seeds):
# 60 s batches, one current u per 20 s, DR trusted to 0.05 m/s once the current is removed.
# u absorbs every slowly varying DR bias (current + thrust-model error from the tether drag),
# so it is an "apparent current" (about +0.1 m/s too high at 0.2 m/s).
CURRENT_AWARE = dict(window_s=60.0, current_window_s=20.0, sigma_dr_rate=0.05)


# Tether-only with a C2 cubic spline through the nodes + constant-velocity prior, tuned on
# preliminary logs: -15..-27 % RMSE in calm water (15 IMUs), about 0..-9 % with current.
SPLINE = dict(sigma_spline=0.02, sigma_acc=0.01)


def rov_from_tip(p_tip: np.ndarray, R_rov: np.ndarray, port) -> np.ndarray:
    """ROV reference point (base_link origin) from tether-tip positions.

    p_tip (..., 3), R_rov (..., 3, 3) ROV attitude from its IMU, port (3,) in the body frame."""
    return p_tip - np.einsum("...ij,j->...i", R_rov, np.asarray(port, float))


def tip_from_rov(p_rov: np.ndarray, R_rov: np.ndarray, port) -> np.ndarray:
    """Inverse of rov_from_tip (e.g. tip depth from the ROV pressure sensor, tip DR increments)."""
    return p_rov + np.einsum("...ij,j->...i", R_rov, np.asarray(port, float))


def build_system(tangent: np.ndarray, depth: np.ndarray, s: np.ndarray, anchor: np.ndarray,
                 method: str, w: WLSWeights, dr_delta: np.ndarray | None = None,
                 last_method: str | None = "start", first_method: str | None = "end",
                 current_steps: int | None = None, dt: float = 1.0):
    """Assemble the weighted sparse system.

    tangent : (F, N, 3) measured unit tangents at the selected nodes (node 0 = anchor)
    depth   : (F, N)    measured z of each selected node (column 0 unused)
    s       : (N,)      arc length of the selected nodes
    anchor  : (3,)      known anchor position
    dr_delta: (F-1, 3)  dead-reckoning displacement of the tip between frames, or None
    last_method: chord model of the last segment (ending at the tip). "start" (default)
                 uses only the tangent of the node before the tip, since the tangent at
                 the tip is not measured; None -> same as `method` (tip tangent known).
    first_method: chord model of the first segment (from the anchor). "end" (default) uses only
                 the tangent of node 1; None -> same as `method` (anchor tangent known).
    current_steps: estimate the water current, one u per `current_steps` DR increments
                 (needs dr_delta; dt = time per increment). Its unknowns are appended
                 after the node positions (see n_current).
    Returns (A, b) with weights already applied, and n_unknown_nodes.
    """
    F, N, _ = tangent.shape
    n = N - 1                                   # unknown nodes per frame
    L = np.diff(s)                              # (n,)
    d = segment_vectors(tangent[:, :-1], tangent[:, 1:], L[None, :], method)  # (F, n, 3)
    if N == 2 and first_method is not None and last_method is not None:
        raise ValueError("no tether IMU between the anchor and the tip: horizontal position unobservable")
    if first_method is not None and first_method != method:
        d[:, 0] = segment_vectors(tangent[:, 0], tangent[:, 1], L[0], first_method)
    if last_method is not None and last_method != method:
        d[:, -1] = segment_vectors(tangent[:, -2], tangent[:, -1], L[-1], last_method)

    def var(f, j, k):                           # j in 1..N-1
        return (f * n + (j - 1)) * 3 + k

    rows, cols, vals, rhs = [], [], [], []
    r = 0
    # --- segment residuals ---
    for f in range(F):
        for j in range(1, N):
            wt = 1.0 / (w.sigma_seg * L[j - 1])
            for k in range(3):
                rows.append(r); cols.append(var(f, j, k)); vals.append(wt)
                target = d[f, j - 1, k]
                if j - 1 == 0:
                    target += anchor[k]
                else:
                    rows.append(r); cols.append(var(f, j - 1, k)); vals.append(-wt)
                rhs.append(wt * target)
                r += 1
    # --- depth residuals ---
    wt = 1.0 / w.sigma_depth
    for f in range(F):
        for j in range(1, N):
            rows.append(r); cols.append(var(f, j, 2)); vals.append(wt)
            rhs.append(wt * depth[f, j])
            r += 1
    # --- C2 cubic spline through the nodes (interior nodes whose neighbours have IMUs too) ---
    if w.sigma_spline:
        wt = 1.0 / w.sigma_spline
        for f in range(F):
            # j-1, j, j+1 must all carry an IMU and be unknowns: nodes 1..N-2, plus the tip N-1 when its
            # tangent is measured (last_method=None, IMU at the ROV end). Not at j = 1 even with an anchor
            # IMU: tested, +2-4 % with 17 IMUs but -7..-14 % in calm water with 9 IMUs (dropped).
            j_hi = N - 1 if last_method is None else N - 2
            for j in range(2, j_hi):
                h0, h1 = L[j - 1], L[j]
                a_m, a_p = 3 * h1 / h0, 3 * h0 / h1          # p_{j-1}: -a_m, p_j: a_m - a_p, p_{j+1}: a_p
                tgt = h1 * tangent[f, j - 1] + 2 * (h0 + h1) * tangent[f, j] + h0 * tangent[f, j + 1]
                sc = wt / (h0 + h1)                          # residual in metres
                for k in range(3):
                    for jj, c in ((j - 1, -a_m), (j, a_m - a_p), (j + 1, a_p)):
                        rows.append(r); cols.append(var(f, jj, k)); vals.append(sc * c)
                    rhs.append(sc * tgt[k])
                    r += 1
    # --- temporal priors on every unknown node ---
    for sig, stencil in ((w.sigma_vel, (1.0, -1.0)), (w.sigma_acc, (1.0, -2.0, 1.0))):
        if not sig or F < len(stencil):
            continue
        wt = 1.0 / sig
        for f in range(F - len(stencil) + 1):
            for j in range(1, N):
                for k in range(3):
                    for i, c in enumerate(stencil):
                        rows.append(r); cols.append(var(f + len(stencil) - 1 - i, j, k)); vals.append(wt * c)
                    rhs.append(0.0)
                    r += 1
    n_cur = n_current(F, current_steps) if dr_delta is not None else 0
    u0 = F * n * 3                              # first current unknown
    if dr_delta is not None and F > 1:
        wt = 1.0 / w.sigma_dr_step
        for f in range(F - 1):
            for k in range(3):
                rows += [r, r]; cols += [var(f + 1, N - 1, k), var(f, N - 1, k)]; vals += [wt, -wt]
                if n_cur:
                    rows.append(r); cols.append(u0 + (f // current_steps) * 3 + k); vals.append(-wt * dt)
                rhs.append(wt * dr_delta[f, k])
                r += 1
    # --- slowly varying current: u_w - u_{w-1} ---
    wt = 1.0 / (w.sigma_current_change or np.inf) if n_cur else 0.0
    for c in range(1, n_cur):
        for k in range(3):
            rows += [r, r]; cols += [u0 + c * 3 + k, u0 + (c - 1) * 3 + k]; vals += [wt, -wt]
            rhs.append(0.0)
            r += 1

    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, u0 + n_cur * 3))
    return A, np.array(rhs), n


def n_current(F: int, current_steps: int | None) -> int:
    """Number of current unknowns u_w for a batch of F frames (F-1 DR increments)."""
    if not current_steps or F < 2:
        return 0
    return -(-(F - 1) // current_steps)


def segment_operator(F: int, n: int, anchor: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """Linear map x -> stacked segment vectors p_j - p_{j-1} (j = 1..n, anchor known): seg = D x - c."""
    rows, cols, vals = [], [], []
    c = np.zeros(F * n * 3)
    for f in range(F):
        for j in range(1, n + 1):
            for k in range(3):
                r = (f * n + j - 1) * 3 + k
                rows.append(r); cols.append(r); vals.append(1.0)
                if j == 1:
                    c[r] = anchor[k]
                else:
                    rows.append(r); cols.append(r - 3); vals.append(-1.0)
    return sp.csr_matrix((vals, (rows, cols)), shape=(F * n * 3, F * n * 3)), c


def solve(A: sp.csr_matrix, b: np.ndarray, solver: str = "numpy",
          inextensible: tuple | None = None) -> np.ndarray:
    """min ||A x - b||^2. `inextensible = (F, n, L, anchor)` adds the second-order-cone
    constraints ||p_j - p_{j-1}||_2 <= L_j (cable cannot stretch) -> SOCP, CVXPY only."""
    if inextensible is not None and solver not in ("cvxpy", "admm"):
        raise ValueError("the inextensibility (SOC) constraints need solver='cvxpy' or 'admm'")
    if solver == "numpy":
        return spla.spsolve((A.T @ A).tocsc(), A.T @ b)
    if solver == "admm":
        F, n, L, anchor = inextensible
        return solve_soc_admm(A, b, F, n, L, anchor)
    if solver == "cvxpy":
        import cvxpy as cp
        x = cp.Variable(A.shape[1])
        cons = []
        if inextensible is not None:
            F, n, L, anchor = inextensible
            D, c = segment_operator(F, n, np.asarray(anchor, float))
            seg = cp.reshape(D @ x[:F * n * 3] - c, (F * n, 3), order="C")
            cons.append(cp.norm(seg, 2, axis=1) <= np.tile(np.asarray(L, float), F))
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b)), cons)
        prob.solve()
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"CVXPY status: {prob.status}")
        return np.asarray(x.value)
    raise ValueError(solver)


def factor_spd(K):
    """Sparse Cholesky (CHOLMOD) of the SPD matrix K, done once and reused.
    Returns (solve, backend) with backend "cholmod", or "superlu" (with a warning) if
    scikit-sparse is not installed."""
    K = sp.csc_matrix(K)
    try:
        from sksparse import cholmod
    except ImportError:
        warnings.warn("scikit-sparse (CHOLMOD) not available: ADMM x-update falls back to sparse LU "
                      "(scipy SuperLU). Install it with `conda install -c conda-forge scikit-sparse`.",
                      RuntimeWarning, stacklevel=2)
        return spla.factorized(K), "superlu"
    if hasattr(cholmod, "CholeskyFactor"):          # scikit-sparse >= 0.5
        fac = cholmod.CholeskyFactor(K)
        fac.factorize(K, ldl=False)                 # numeric LL^T Cholesky, fill-reducing ordering
        return fac.solve, "cholmod"
    return cholmod.cholesky(K), "cholmod"           # scikit-sparse <= 0.4: Factor is callable


def solve_soc_admm(A, b, F, n, L, anchor, rho=None, tol=1e-6, max_iter=5000, x0=None, info=None):
    """min ||A x - b||^2  s.t. ||p_j - p_(j-1)||_2 <= L_j  by ADMM (scaled form), splitting z = G x - c:

        x <- argmin ||A x - b||^2 + rho/2 ||G x - c - z + y||^2      (one sparse Cholesky, reused)
        z <- projection of G x - c + y onto the balls ||z_i|| <= L_i  (closed form, per segment)
        y <- y + G x - c - z

    Same optimum as the CVXPY SOCP (to `tol` m), much faster on long batches. `info` (dict) receives
    the iteration count and final residuals."""
    D, c = segment_operator(F, n, np.asarray(anchor, float))
    m = D.shape[0]
    G = sp.hstack([D, sp.csr_matrix((m, A.shape[1] - m))]).tocsr()
    AtA = (A.T @ A).tocsc()
    if rho is None:
        rho = 0.2 * float(np.median(AtA.diagonal()[:m]))   # tuned on study batches (stage 1 and 2)
    solve_k, backend = factor_spd(2.0 * AtA + rho * (G.T @ G))   # Cholesky, once per batch
    Atb2 = 2.0 * (A.T @ b)
    Lr = np.tile(np.asarray(L, float), F)
    x = spla.spsolve(AtA, A.T @ b) if x0 is None else x0
    z = (G @ x - c).reshape(-1, 3)
    z *= np.minimum(1.0, Lr / np.maximum(np.linalg.norm(z, axis=1), 1e-12))[:, None]
    z = z.ravel()
    y = np.zeros(m)
    for it in range(1, max_iter + 1):
        x = solve_k(Atb2 + rho * (G.T @ (c + z - y)))
        v = (G @ x - c + y).reshape(-1, 3)
        z_old = z
        z = (v * np.minimum(1.0, Lr / np.maximum(np.linalg.norm(v, axis=1), 1e-12))[:, None]).ravel()
        r = G @ x - c - z
        y += r
        if np.abs(r).max() < tol and np.abs(z - z_old).max() < tol:
            break
    if info is not None:
        info.update(iters=it, primal=float(np.abs(r).max()), dual=float(np.abs(z - z_old).max()), rho=rho, backend=backend,
                    lam=rho * np.linalg.norm(y.reshape(-1, 3), axis=1))
    return x


def estimate(tangent, depth, s, anchor, method="bisector_chord", weights: WLSWeights | None = None,
             dr_delta=None, solver="numpy", window: int | None = None,
             last_method: str | None = "start", first_method: str | None = "end",
             inextensible: bool = False, dt: float | None = None,
             return_current: bool = False, soc_solver: str = "cvxpy"):
    """Estimate node positions for all frames. Returns (F, N, 3) incl. the anchor.

    window: frames per batch. None -> one batch for tether-only (frames are
    independent anyway) or for fused mode. Batches do not overlap.
    inextensible: add ||p_j - p_{j-1}|| <= L_j (SOCP, convex). With solver="numpy" the QP is solved
        first and the SOCP (soc_solver = "cvxpy" or "admm") only when the QP stretches the cable.
    dt: time per frame; with weights.current_window_s set (fused mode) the water current is
        estimated as well. return_current -> also return u (F, 3), the current per frame
        (NaN without current estimation).
    """
    w = weights or WLSWeights()
    F, N, _ = tangent.shape
    window = window or F
    L_seg = np.diff(s)
    steps = None
    if dr_delta is not None and w.current_window_s:
        if dt is None:
            raise ValueError("current estimation needs dt")
        steps = max(1, int(round(w.current_window_s / dt)))
    out = np.empty((F, N, 3))
    out[:, 0] = anchor
    cur = np.full((F, 3), np.nan)
    for f0 in range(0, F, window):
        f1 = min(F, f0 + window)
        dd = None if dr_delta is None else dr_delta[f0:f1 - 1]
        A, b, n = build_system(tangent[f0:f1], depth[f0:f1], s, anchor, method, w, dd, last_method,
                               first_method, current_steps=steps, dt=dt or 1.0)
        m = (f1 - f0) * n * 3
        if inextensible and solver == "numpy":
            # exact fast path: if the unconstrained QP optimum already satisfies ||p_j - p_(j-1)|| <= L_j,
            # it is also the SOCP optimum (inactive constraints); only otherwise call CVXPY.
            x = solve(A, b, "numpy")
            P = np.concatenate([np.broadcast_to(anchor, (f1 - f0, 1, 3)), x[:m].reshape(f1 - f0, n, 3)], axis=1)
            if (np.linalg.norm(np.diff(P, axis=1), axis=2) - L_seg).max() > 1e-6:
                x = solve(A, b, soc_solver, (f1 - f0, n, L_seg, anchor))
        else:
            soc = (f1 - f0, n, L_seg, anchor) if inextensible else None
            x = solve(A, b, "cvxpy" if inextensible else solver, soc)
        out[f0:f1, 1:] = x[:m].reshape(f1 - f0, n, 3)
        if steps and x.size > m:
            u = x[m:].reshape(-1, 3)
            cur[f0:f1] = u[np.minimum(np.arange(f1 - f0) // steps, len(u) - 1)]
    return (out, cur) if return_current else out
