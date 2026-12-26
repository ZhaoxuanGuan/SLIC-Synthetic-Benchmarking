"""Shared geometry, stress-tensor utilities, and grid-search kernels.

Conventions:
  - Geographic frame: North-East-Down (NED), angles in degrees.
  - Stress tensor: compression positive, normalized to S1 = 1, S2 = 2*Phi - 1, S3 = -1.
  - Fault normal: upward unit normal n (n_z <= 0); hanging-wall shear traction uses -n.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from config import (
    DEFAULT_MECHANISM_UNCERTAINTY_DEG,
    FAST_DECIMALS,
    MAX_MECHANISM_UNCERTAINTY_DEG,
    MIN_MECHANISM_UNCERTAINTY_DEG,
    PLOT_FIELD_IDS,
    PLOT_ROW_LABELS,
    STRESS_FIELD_DEFS,
)
from numba import njit, prange


def azpl_to_vec(az_deg: float, pl_deg: float) -> np.ndarray:
    az = np.deg2rad(az_deg)
    pl = np.deg2rad(pl_deg)
    v = np.array([
        np.cos(pl) * np.cos(az),
        np.cos(pl) * np.sin(az),
        -np.sin(pl),
    ], dtype=np.float64)
    return v / np.linalg.norm(v)


def build_principal_axes(sigma1_az_pl: Tuple[float, float], sigma3_az_pl: Tuple[float, float]) -> np.ndarray:
    e1 = azpl_to_vec(*sigma1_az_pl)
    e3 = azpl_to_vec(*sigma3_az_pl)
    e2 = np.cross(e3, e1)
    norm_e2 = np.linalg.norm(e2)
    if norm_e2 <= 1.0e-12:
        raise ValueError("sigma1 and sigma3 axes must not be parallel.")
    e2 = e2 / norm_e2
    e3 = np.cross(e1, e2)
    e3 = e3 / np.linalg.norm(e3)
    E = np.column_stack([e1, e2, e3])
    if np.linalg.det(E) < 0.0:
        E[:, 1] *= -1.0
    return E


def vec2trendplunge(v: np.ndarray) -> Tuple[float, float]:
    v = np.asarray(v, dtype=np.float64).ravel()
    if np.linalg.norm(v) == 0.0:
        return np.nan, np.nan
    if v[2] > 0.0:
        v = -v
    v = v / np.linalg.norm(v)
    pl = np.degrees(np.arcsin(-v[2]))
    if pl > 89.999999:
        return 0.0, float(pl)
    az = np.mod(np.degrees(np.arctan2(v[1], v[0])), 360.0)
    if abs(pl) < 1e-8 and az >= 180.0:
        az -= 180.0
    return float(az), float(pl)


def canonicalize_basis(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, dtype=np.float64).copy()
    for j in range(3):
        v = E[:, j]
        if v[2] > 0.0:
            E[:, j] = -v
        elif abs(v[2]) < 1e-12:
            az, _ = vec2trendplunge(v)
            if az >= 180.0:
                E[:, j] = -v
    if np.linalg.det(E) < 0.0:
        E[:, 2] *= -1.0
    return E


def rotation_matrix_to_angle_deg(R: np.ndarray) -> float:
    x = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(x)))


def align_basis_signs(E: np.ndarray, E_ref: np.ndarray) -> np.ndarray:
    sign_options = [
        np.diag([1.0, 1.0, 1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([1.0, -1.0, -1.0]),
    ]
    best = E.copy()
    best_ang = 1.0e300
    for S in sign_options:
        Ec = E @ S
        ang = rotation_matrix_to_angle_deg(Ec @ E_ref.T)
        if ang < best_ang:
            best_ang = ang
            best = Ec
    return best


def basis_rotation_angle_deg(E_est: np.ndarray, E_true: np.ndarray) -> float:
    E_est = align_basis_signs(E_est, E_true)
    return rotation_matrix_to_angle_deg(E_est @ E_true.T)


def basis_phi_to_tensor(E: np.ndarray, Phi: float) -> np.ndarray:
    return E @ np.diag([1.0, 2.0 * float(Phi) - 1.0, -1.0]) @ E.T


def tensor_to_basis_phi(T: np.ndarray) -> Tuple[np.ndarray, float]:
    symmetric_tensor = 0.5 * (np.asarray(T, dtype=np.float64) + np.asarray(T, dtype=np.float64).T)
    evals, evecs = np.linalg.eigh(symmetric_tensor)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    E = canonicalize_basis(evecs[:, order])
    den = float(evals[0] - evals[2])
    Phi = 0.5 if abs(den) < 1e-12 else float((evals[1] - evals[2]) / den)
    return E, float(np.clip(Phi, 0.0, 1.0))


def _degenerate_expected_kagan_deg(
    unique_axis: np.ndarray,
    unique_col: int,
    E_true: np.ndarray,
    n_angles: int = 720,
) -> float:
    """Expected 3D Kagan angle averaged uniformly over rotations in the degenerate plane.

    At Phi_est = 0 (unique_col = 0, sigma1) or Phi_est = 1 (unique_col = 2, sigma3),
    the remaining two principal axes are defined only up to an arbitrary rotation
    gamma in [0, pi) around unique_axis. Building the reference tangent frame from
    (unique_axis, E_true) alone guarantees invariance to that arbitrary rotation.
    """
    u = np.asarray(unique_axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    if u[2] > 0.0:
        u = -u
    elif abs(u[2]) < 1.0e-12:
        az, _ = vec2trendplunge(u)
        if az >= 180.0:
            u = -u

    ref_cols = (1, 2, 0) if unique_col == 0 else (0, 1, 2)
    t1 = None
    for col in ref_cols:
        cand = E_true[:, col] - np.dot(E_true[:, col], u) * u
        norm_c = float(np.linalg.norm(cand))
        if norm_c > 1.0e-6:
            t1 = cand / norm_c
            break
    if t1 is None:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = fallback - np.dot(fallback, u) * u
        t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    t2 /= np.linalg.norm(t2)

    gammas = (np.arange(n_angles, dtype=np.float64) + 0.5) * (np.pi / n_angles)
    cg = np.cos(gammas)
    sg = np.sin(gammas)
    e_a = cg[:, None] * t1[None, :] + sg[:, None] * t2[None, :]
    e_b = -sg[:, None] * t1[None, :] + cg[:, None] * t2[None, :]

    if unique_col == 0:
        d0 = np.broadcast_to(np.dot(u, E_true[:, 0]), (n_angles,))
        d1 = e_a @ E_true[:, 1]
        d2 = e_b @ E_true[:, 2]
    else:
        d0 = e_a @ E_true[:, 0]
        d1 = e_b @ E_true[:, 1]
        d2 = np.broadcast_to(np.dot(u, E_true[:, 2]), (n_angles,))

    max_tr = np.maximum.reduce([
        d0 + d1 + d2,
        -d0 - d1 + d2,
        -d0 + d1 - d2,
        d0 - d1 - d2,
    ])
    angles_deg = np.degrees(np.arccos(np.clip((max_tr - 1.0) / 2.0, -1.0, 1.0)))
    return float(np.mean(angles_deg))


def stress_rotation_angle_deg(
    E_est: np.ndarray, E_true: np.ndarray, phi_est: float | None = None
) -> float:
    E_est = canonicalize_basis(E_est)
    E_true = canonicalize_basis(E_true)
    if phi_est is not None:
        phi_val = float(phi_est)
        if phi_val <= 1.0e-9:
            return _degenerate_expected_kagan_deg(E_est[:, 0], 0, E_true)
        if phi_val >= 1.0 - 1.0e-9:
            return _degenerate_expected_kagan_deg(E_est[:, 2], 2, E_true)
    return basis_rotation_angle_deg(E_est, E_true)


def _inclusive_grid(start: float, stop: float, step: float) -> np.ndarray:
    step = float(step)
    start = float(start)
    stop = float(stop)
    if stop < start:
        return np.array([start], dtype=np.float64)
    n_steps = int(math.floor((stop - start) / step + 1.0e-9))
    values = start + np.arange(n_steps + 1, dtype=np.float64) * step
    return np.clip(values, start, stop)


def make_grid_clamped(center: float, half_width: float, step: float, lo: float, hi: float) -> np.ndarray:
    center_r = round(float(center), 6)
    a = max(float(lo), center_r - float(half_width))
    b = min(float(hi), center_r + float(half_width))
    g = _inclusive_grid(a, b, float(step))
    if g.size == 0:
        g = np.array([float(np.clip(center_r, lo, hi))], dtype=np.float64)
    return g


def make_periodic_grid(center: float, half_width: float, step: float, period: float) -> np.ndarray:
    step = float(step)
    period = float(period)
    n_half = int(math.floor(float(half_width) / step + 1.0e-9))
    offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * step
    wrapped = np.mod(round(float(center), 6) + offsets, period)
    wrapped = np.where(np.isclose(wrapped, period, atol=1.0e-9), 0.0, wrapped)
    return np.unique(np.round(wrapped, 9))


def make_angle_trig(v_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rad = np.deg2rad(np.asarray(v_deg, dtype=np.float64))
    return np.cos(rad), np.sin(rad)


def stress_tensor_from_axes(axes_geo: np.ndarray, Phi: float) -> np.ndarray:
    return basis_phi_to_tensor(np.asarray(axes_geo, dtype=np.float64), Phi)


def strike_dip_to_normal(strike_deg: float, dip_deg: float) -> np.ndarray:
    st = np.deg2rad(strike_deg)
    dp = np.deg2rad(dip_deg)
    n = np.array([-np.sin(dp) * np.sin(st), np.sin(dp) * np.cos(st), -np.cos(dp)], dtype=np.float64)
    return n / np.linalg.norm(n)


def strike_dip_to_normal_array(strike_deg: np.ndarray, dip_deg: np.ndarray) -> np.ndarray:
    st = np.deg2rad(np.asarray(strike_deg, dtype=np.float64))
    dp = np.deg2rad(np.asarray(dip_deg, dtype=np.float64))
    n = np.stack([-np.sin(dp) * np.sin(st), np.sin(dp) * np.cos(st), -np.cos(dp)], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


def strike_vector(strike_deg: float) -> np.ndarray:
    st = np.deg2rad(strike_deg)
    return np.array([np.cos(st), np.sin(st), 0.0], dtype=np.float64)


def dip_vector(strike_deg: float, dip_deg: float) -> np.ndarray:
    n = strike_dip_to_normal(strike_deg, dip_deg)
    s = strike_vector(strike_deg)
    d = np.cross(n, s)
    d /= np.linalg.norm(d)
    if d[2] > 0.0:
        d = -d
    return d


def strike_dip_rake_to_vectors(strike_deg: float, dip_deg: float, rake_deg: float) -> tuple[np.ndarray, np.ndarray]:
    n = strike_dip_to_normal(strike_deg, dip_deg)
    s = strike_vector(strike_deg)
    d = dip_vector(strike_deg, dip_deg)
    rk = np.deg2rad(rake_deg)
    slip = np.cos(rk) * s + np.sin(rk) * d
    return n, slip / np.linalg.norm(slip)


def vectors_to_sdr(n_in: np.ndarray, slip_in: np.ndarray) -> tuple[float, float, float]:
    n = np.asarray(n_in, dtype=np.float64).copy()
    slip = np.asarray(slip_in, dtype=np.float64).copy()
    normal_norm = np.linalg.norm(n)
    slip_norm = np.linalg.norm(slip)
    if normal_norm <= 1.0e-12 or slip_norm <= 1.0e-12:
        raise ValueError("Normal and slip vectors must be nonzero.")
    n /= normal_norm
    slip /= slip_norm
    if n[2] > 0.0:
        n = -n
        slip = -slip
    strike = (np.degrees(np.arctan2(-n[0], n[1])) + 360.0) % 360.0
    dip = np.degrees(np.arccos(np.clip(-n[2], -1.0, 1.0)))
    s = strike_vector(strike)
    d = dip_vector(strike, dip)
    rake = np.degrees(np.arctan2(np.dot(slip, d), np.dot(slip, s)))
    if rake <= -180.0:
        rake += 360.0
    if rake > 180.0:
        rake -= 360.0
    return float(strike), float(dip), float(rake)


def traction_components_array(n_geo: np.ndarray, stress_tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(n_geo, dtype=np.float64)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    traction = n @ np.asarray(stress_tensor, dtype=np.float64).T
    sigma_n = np.sum(n * traction, axis=1)
    shear = traction - sigma_n[:, None] * n
    tau = np.linalg.norm(shear, axis=1)
    return sigma_n, tau, shear


@njit(cache=True, fastmath=True, inline="always")
def failure_distance(sigma_n, tau, mu):
    """Mohr-space distance to the normalized optimal rupture point."""
    scale = math.sqrt(1.0 + mu * mu)
    sigma_c = -mu / scale
    tau_c = 1.0 / scale
    return math.sqrt(
        (sigma_n - sigma_c) * (sigma_n - sigma_c)
        + (tau - tau_c) * (tau - tau_c)
    )


@njit(cache=True, fastmath=True, inline="always")
def failure_criticality(sigma_n, tau, mu):
    """Failure criticality C in [0, 1] for the normalized Mohr domain.

    The feasible traction domain is the upper half of the unit Mohr circle
    (sigma_1 = 1, sigma_3 = -1).  The point farthest from the optimal rupture
    point is the sigma_1 endpoint (1, 0), which gives a global D_max for a
    prescribed friction coefficient.
    """
    scale = math.sqrt(1.0 + mu * mu)
    sigma_c = -mu / scale
    tau_c = 1.0 / scale
    distance = failure_distance(sigma_n, tau, mu)
    distance_max = math.sqrt(
        (1.0 - sigma_c) * (1.0 - sigma_c) + tau_c * tau_c
    )
    return min(1.0, max(0.0, 1.0 - distance / distance_max))


@njit(cache=True, fastmath=True)
def _rotation_axes_from_euler(a1_deg, a2_deg, a3_deg):
    a1 = np.deg2rad(a1_deg)
    a2 = np.deg2rad(a2_deg)
    a3 = np.deg2rad(a3_deg)

    c1 = np.cos(a1)
    s1 = np.sin(a1)
    c2 = np.cos(a2)
    s2 = np.sin(a2)
    c3 = np.cos(a3)
    s3 = np.sin(a3)

    vs1 = np.array([c1 * c3 - s1 * c2 * s3,
                    s1 * c3 + c1 * c2 * s3,
                    s2 * s3], dtype=np.float64)
    vs2 = np.array([-c1 * s3 - s1 * c2 * c3,
                    -s1 * s3 + c1 * c2 * c3,
                    s2 * c3], dtype=np.float64)
    vs3 = np.array([s1 * s2,
                    -c1 * s2,
                    c2], dtype=np.float64)
    return vs1, vs2, vs3


# ``event_loss`` is a method-specific Numba dispatcher passed at runtime.
# Persisting a specialization that contains this dispatcher is unsafe when
# several spawned benchmark workers compile concurrently on Windows.
@njit(cache=False, fastmath=True)
def _mean_event_objective(
    v11, v12, v13,
    v21, v22, v23,
    v31, v32, v33,
    Phiv,
    n1, n2, fl1, fm1, fn1, fl2, fm2, fn2,
    cr1, sr1, cr2, sr2,
    w, wsum,
    mu_fric,
    pore_pressure,
    sigma_inv, sigma_inv_sq,
    event_loss,
    plane_prior1,
    plane_prior2,
    maximize,
):
    nR = Phiv.size
    sumObj = np.zeros(nR, dtype=np.float64)

    sig1 = 1.0
    sig3 = -1.0
    N = w.size

    for i in range(N):
        wi = w[i]
        
        # Per-event inverse angular scales (used only by probabilistic losses).
        beta_i = sigma_inv[i]
        kappa_i = sigma_inv_sq[i]

        n1x = n1[i, 0]
        n1y = n1[i, 1]
        n1z = n1[i, 2]
        n11p = n1x * v11 + n1y * v12 + n1z * v13
        n12p = n1x * v21 + n1y * v22 + n1z * v23
        n13p = n1x * v31 + n1y * v32 + n1z * v33
        n11p2 = n11p * n11p
        n12p2 = n12p * n12p
        n13p2 = n13p * n13p

        fn1x = fn1[i, 0]
        fn1y = fn1[i, 1]
        fn1z = fn1[i, 2]
        fl1x = fl1[i, 0]
        fl1y = fl1[i, 1]
        fl1z = fl1[i, 2]
        fm1x = fm1[i, 0]
        fm1y = fm1[i, 1]
        fm1z = fm1[i, 2]

        fn1_vs1 = fn1x * v11 + fn1y * v12 + fn1z * v13
        fn1_vs2 = fn1x * v21 + fn1y * v22 + fn1z * v23
        fn1_vs3 = fn1x * v31 + fn1y * v32 + fn1z * v33
        fl1_vs1 = fl1x * v11 + fl1y * v12 + fl1z * v13
        fl1_vs2 = fl1x * v21 + fl1y * v22 + fl1z * v23
        fl1_vs3 = fl1x * v31 + fl1y * v32 + fl1z * v33
        fm1_vs1 = fm1x * v11 + fm1y * v12 + fm1z * v13
        fm1_vs2 = fm1x * v21 + fm1y * v22 + fm1z * v23
        fm1_vs3 = fm1x * v31 + fm1y * v32 + fm1z * v33
        A11 = fn1_vs1 * fl1_vs1 - fn1_vs3 * fl1_vs3
        B11 = fn1_vs2 * fl1_vs2
        A12 = fn1_vs1 * fm1_vs1 - fn1_vs3 * fm1_vs3
        B12 = fn1_vs2 * fm1_vs2

        n2x = n2[i, 0]
        n2y = n2[i, 1]
        n2z = n2[i, 2]
        n21p = n2x * v11 + n2y * v12 + n2z * v13
        n22p = n2x * v21 + n2y * v22 + n2z * v23
        n23p = n2x * v31 + n2y * v32 + n2z * v33
        n21p2 = n21p * n21p
        n22p2 = n22p * n22p
        n23p2 = n23p * n23p

        fn2x = fn2[i, 0]
        fn2y = fn2[i, 1]
        fn2z = fn2[i, 2]
        fl2x = fl2[i, 0]
        fl2y = fl2[i, 1]
        fl2z = fl2[i, 2]
        fm2x = fm2[i, 0]
        fm2y = fm2[i, 1]
        fm2z = fm2[i, 2]

        fn2_vs1 = fn2x * v11 + fn2y * v12 + fn2z * v13
        fn2_vs2 = fn2x * v21 + fn2y * v22 + fn2z * v23
        fn2_vs3 = fn2x * v31 + fn2y * v32 + fn2z * v33
        fl2_vs1 = fl2x * v11 + fl2y * v12 + fl2z * v13
        fl2_vs2 = fl2x * v21 + fl2y * v22 + fl2z * v23
        fl2_vs3 = fl2x * v31 + fl2y * v32 + fl2z * v33
        fm2_vs1 = fm2x * v11 + fm2y * v12 + fm2z * v13
        fm2_vs2 = fm2x * v21 + fm2y * v22 + fm2z * v23
        fm2_vs3 = fm2x * v31 + fm2y * v32 + fm2z * v33
        A21 = fn2_vs1 * fl2_vs1 - fn2_vs3 * fl2_vs3
        B21 = fn2_vs2 * fl2_vs2
        A22 = fn2_vs1 * fm2_vs1 - fn2_vs3 * fm2_vs3
        B22 = fn2_vs2 * fm2_vs2

        c1 = cr1[i]
        s1 = sr1[i]
        c2 = cr2[i]
        s2 = sr2[i]

        for iR in range(nR):
            Phi = Phiv[iR]
            sig2 = 2.0 * Phi - 1.0

            T11 = A11 + sig2 * B11
            T12 = A12 + sig2 * B12
            tnorm1 = math.sqrt(T11 * T11 + T12 * T12)
            if tnorm1 <= 1.0e-9:
                cos_ma1 = 0.0
            else:
                cos_ma1 = (T11 * c1 + T12 * s1) / tnorm1
                if cos_ma1 > 1.0:
                    cos_ma1 = 1.0
                elif cos_ma1 < -1.0:
                    cos_ma1 = -1.0

            T21 = A21 + sig2 * B21
            T22 = A22 + sig2 * B22
            tnorm2 = math.sqrt(T21 * T21 + T22 * T22)
            if tnorm2 <= 1.0e-9:
                cos_ma2 = 0.0
            else:
                cos_ma2 = (T21 * c2 + T22 * s2) / tnorm2
                if cos_ma2 > 1.0:
                    cos_ma2 = 1.0
                elif cos_ma2 < -1.0:
                    cos_ma2 = -1.0

            sig_n1 = n11p2 * sig1 + n12p2 * sig2 + n13p2 * sig3
            sig_n2 = n21p2 * sig1 + n22p2 * sig2 + n23p2 * sig3

            t2_1 = n11p2 + (sig2 * sig2) * n12p2 + n13p2
            t2_2 = n21p2 + (sig2 * sig2) * n22p2 + n23p2
            tmp1 = t2_1 - sig_n1 * sig_n1
            tmp2 = t2_2 - sig_n2 * sig_n2
            if tmp1 < 0.0:
                tmp1 = 0.0
            if tmp2 < 0.0:
                tmp2 = 0.0
            tau1 = math.sqrt(tmp1)
            tau2 = math.sqrt(tmp2)

            sumObj[iR] += event_loss(
                cos_ma1, sig_n1, tau1, cos_ma2, sig_n2, tau2,
                mu_fric, pore_pressure, beta_i, kappa_i,
                plane_prior1[i], plane_prior2[i],
            ) * wi

    inv_wsum = 1.0 / wsum
    bestV = -1.0e30 if maximize else 1.0e30
    bestPhi = 0.0
    for iR in range(nR):
        V = sumObj[iR] * inv_wsum
        if (V > bestV) if maximize else (V < bestV):
            bestV = V
            bestPhi = Phiv[iR]
    return bestV, bestPhi


@njit(parallel=True, fastmath=True)
def search_best_params64_generic(
    A1v, A2v, A3v, Phiv,
    cosA1, sinA1, cosA2, sinA2, cosA3, sinA3,
    n1, n2, fl1, fm1, fn1, fl2, fm2, fn2,
    cr1, sr1, cr2, sr2,
    w, wsum,
    sigma_inv, sigma_inv_sq,
    mu_fric, pore_pressure, event_loss,
    plane_prior1,
    plane_prior2,
    maximize,
    allow_symmetry_dedup,
):
    nA1 = A1v.shape[0]
    nA2 = A2v.shape[0]
    nA3 = A3v.shape[0]
    INF = 1.0e30

    n_jobs = nA1 * nA3
    best_score = np.full(n_jobs, -INF if maximize else INF, dtype=np.float64)
    best_params = np.zeros((n_jobs, 4), dtype=np.float64)

    for idx in prange(n_jobs):
        iA1 = idx // nA3
        iA3 = idx - iA1 * nA3

        c1 = cosA1[iA1]
        s1 = sinA1[iA1]
        c3 = cosA3[iA3]
        s3 = sinA3[iA3]

        local_best = -INF if maximize else INF
        p0 = 0.0
        p1 = 0.0
        p2 = 0.0
        p3 = 0.0

        for iA2 in range(nA2):
            a2_val = A2v[iA2]
            if allow_symmetry_dedup:
                # At a2 = 0 deg, orientation depends only on (a1 + a3) mod 180 deg.
                if iA1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                # At a2 = 90 deg, a1 >= 180 deg duplicates a1 - 180 deg with a3 -> 180 - a3.
                if A1v[iA1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c2 = cosA2[iA2]
            s2 = sinA2[iA2]

            v11 = c1 * c3 - s1 * c2 * s3
            v12 = s1 * c3 + c1 * c2 * s3
            v13 = s2 * s3
            v21 = -c1 * s3 - s1 * c2 * c3
            v22 = -s1 * s3 + c1 * c2 * c3
            v23 = s2 * c3
            v31 = s1 * s2
            v32 = -c1 * s2
            v33 = c2

            V, bestPhi = _mean_event_objective(
                v11, v12, v13,
                v21, v22, v23,
                v31, v32, v33,
                Phiv,
                n1, n2, fl1, fm1, fn1, fl2, fm2, fn2,
                cr1, sr1, cr2, sr2,
                w, wsum,
                mu_fric,
                pore_pressure,
                sigma_inv, sigma_inv_sq,
                event_loss,
                plane_prior1, plane_prior2, maximize,
            )
            if (V > local_best) if maximize else (V < local_best):
                local_best = V
                p0 = A1v[iA1]
                p1 = A2v[iA2]
                p2 = A3v[iA3]
                p3 = bestPhi

        best_score[idx] = local_best
        best_params[idx, 0] = p0
        best_params[idx, 1] = p1
        best_params[idx, 2] = p2
        best_params[idx, 3] = p3

    return best_score, best_params


def invert_one_raw(
    A1v, A2v, A3v, Phiv,
    prep,
    mu,
    event_loss,
    pore_pressure: float = 0.0,
    plane_priors: tuple[np.ndarray, np.ndarray] | None = None,
    maximize: bool = False,
    allow_symmetry_dedup: bool = False,
):
    kernel_data = prep.kernel_data if isinstance(prep, PreparedCatalog) else prep
    n1, n2, fl1, fm1, fn1, fl2, fm2, fn2, cr1, sr1, cr2, sr2, w, wsum, sigma_inv, sigma_inv_sq = kernel_data
    if plane_priors is None:
        prior1 = np.full(w.size, 0.5, dtype=np.float64)
        prior2 = np.full(w.size, 0.5, dtype=np.float64)
    else:
        prior1 = np.ascontiguousarray(plane_priors[0], dtype=np.float64)
        prior2 = np.ascontiguousarray(plane_priors[1], dtype=np.float64)
        if prior1.shape != w.shape or prior2.shape != w.shape:
            raise ValueError("Plane-prior arrays must match the number of events.")
    cosA1, sinA1 = make_angle_trig(A1v)
    cosA2, sinA2 = make_angle_trig(A2v)
    cosA3, sinA3 = make_angle_trig(A3v)
    bs, bp = search_best_params64_generic(
        A1v, A2v, A3v, Phiv,
        cosA1, sinA1, cosA2, sinA2, cosA3, sinA3,
        n1, n2, fl1, fm1, fn1, fl2, fm2, fn2,
        cr1, sr1, cr2, sr2,
        w, wsum,
        sigma_inv, sigma_inv_sq,
        float(mu), float(pore_pressure),
        event_loss,
        prior1, prior2, maximize, bool(allow_symmetry_dedup),
    )
    j = int(np.argmax(bs) if maximize else np.argmin(bs))
    V = float(bs[j])
    a1, a2, a3, Phibest = bp[j, :]
    return float(a1), float(a2), float(a3), float(Phibest), V


def normalize_mu_grid(mu) -> np.ndarray:
    if np.isscalar(mu):
        arr = np.array([float(mu)], dtype=np.float64)
    else:
        arr = np.asarray(mu, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("mu grid must contain at least one finite value.")
    values = np.unique(np.round(arr, FAST_DECIMALS)).astype(np.float64)
    if np.any(values < 0.0):
        raise ValueError("Friction coefficient mu must be nonnegative.")
    return values


def normalize_pore_pressure_grid(pore_pressure) -> np.ndarray:
    if np.isscalar(pore_pressure):
        arr = np.array([float(pore_pressure)], dtype=np.float64)
    else:
        arr = np.asarray(pore_pressure, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("pore-pressure grid must contain at least one finite value.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("pore-pressure grid values must be within [0, 1].")
    return np.unique(np.round(arr, FAST_DECIMALS)).astype(np.float64)


def invert_one_raw_mu_grid(
    A1v, A2v, A3v, Phiv,
    prep,
    mu_grid,
    event_loss,
    pore_pressure_grid=0.0,
    plane_priors: tuple[np.ndarray, np.ndarray] | None = None,
    maximize: bool = False,
    allow_symmetry_dedup: bool = False,
):
    best = None
    for mu_val in normalize_mu_grid(mu_grid):
        for pp_val in normalize_pore_pressure_grid(pore_pressure_grid):
            a1, a2, a3, phi_best, obj = invert_one_raw(
                A1v, A2v, A3v, Phiv, prep,
                float(mu_val), event_loss, pore_pressure=float(pp_val),
                plane_priors=plane_priors, maximize=maximize,
                allow_symmetry_dedup=allow_symmetry_dedup,
            )
            if best is None or ((obj > best[-1]) if maximize else (obj < best[-1])):
                best = (a1, a2, a3, phi_best, float(mu_val), float(pp_val), obj)
    if best is None:
        raise RuntimeError("No valid mu/pore-pressure candidate was evaluated.")
    return best


from dataclasses import dataclass
from importlib import import_module
from typing import Callable


@dataclass(frozen=True)
class MethodSpec:
    key: str
    display: str
    module: str
    result_file: str
    uses_mu: bool = False
    uses_pore_pressure: bool = False
    maximize: bool = False

    def event_loss(self) -> Callable:
        return import_module(self.module).event_loss

    def solve_prepared(self, prepared: "PreparedCatalog", **kwargs) -> dict:
        """Dispatch to the method-owned prepared-catalog solver."""
        return import_module(self.module).solve_prepared(prepared, **kwargs)


@dataclass(frozen=True)
class PreparedCatalog:
    """Precomputed plane geometry and raw focal mechanisms."""

    kernel_data: tuple
    eq: np.ndarray
    sigma_deg: np.ndarray


METHOD_MODULES = {
    "C": "run_C",
    "SLIC": "run_SLIC",
    "SLIC-I": "run_SLIC_I",
    "Instability": "run_Instability",
    "misfit": "run_misfit",
}


def get_methods(names: list[str]) -> list[MethodSpec]:
    methods = []
    for name in names:
        if name not in METHOD_MODULES:
            raise ValueError(f"Unknown method {name!r}; choose from {', '.join(METHOD_MODULES)}.")
        methods.append(import_module(METHOD_MODULES[name]).METHOD_SPEC)
    return methods


@dataclass(frozen=True)
class StressField:
    field_id: int
    regime: str
    regime_short: str
    sigma1_az_pl: Tuple[float, float]
    sigma3_az_pl: Tuple[float, float]
    Phi: float


def build_field_dict() -> dict[int, StressField]:
    return {
        field_id: StressField(field_id, regime, short, sigma1, sigma3, phi)
        for field_id, regime, short, sigma1, sigma3, phi in STRESS_FIELD_DEFS
    }


def extract_eq_input_array(df) -> np.ndarray:
    columns = ["s1", "d1", "r1", "s2", "d2", "r2"]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Catalog is missing required focal-mechanism columns: {missing}."
        )
    for uncertainty in (
        "mechanism_uncertainty_deg",
        "sigma_deg",
        "sigma",
        "unc",
        "error",
    ):
        if uncertainty in df.columns:
            columns.append(uncertainty)
            break
    return np.round(df.loc[:, columns].to_numpy(dtype=np.float64), FAST_DECIMALS)


def prepare_data_from_array(eq: np.ndarray):
    eq = np.round(np.asarray(eq, dtype=np.float64), FAST_DECIMALS)
    if eq.ndim == 1:
        eq = eq.reshape(1, -1)
    if eq.ndim != 2 or eq.shape[1] < 6:
        raise ValueError("Input must contain s1,d1,r1,s2,d2,r2 columns.")
    if eq.shape[0] == 0:
        raise ValueError("Input catalog cannot be empty.")
    if not np.all(np.isfinite(eq[:, :6])):
        raise ValueError(
            "Focal-mechanism strike, dip, and rake values must be finite."
        )
    dips = eq[:, [1, 4]]
    if np.any((dips < 0.0) | (dips > 90.0)):
        raise ValueError("Dip angles must lie within [0, 90] degrees.")
    sigma_deg = (
        np.where(np.isfinite(eq[:, 6]), eq[:, 6], DEFAULT_MECHANISM_UNCERTAINTY_DEG)
        if eq.shape[1] >= 7 else np.full(eq.shape[0], DEFAULT_MECHANISM_UNCERTAINTY_DEG)
    )
    sigma_deg = np.clip(
        sigma_deg, MIN_MECHANISM_UNCERTAINTY_DEG, MAX_MECHANISM_UNCERTAINTY_DEG
    )
    sigma_rad = sigma_deg * np.pi / 180.0
    # Keep sigma_deg == 0 intact for SLIC/SLIC-I; floor only the inverse scales.
    sigma_rad_kernel = np.maximum(sigma_rad, 1.0e-12)

    def f64(values):
        return np.ascontiguousarray(values, dtype=np.float64)

    def plane_arrays(strike, dip, rake):
        cs, ss, cd, sd = np.cos(strike), np.sin(strike), np.cos(dip), np.sin(dip)
        normal = np.stack((-sd * ss, sd * cs, -cd), axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        fl = np.stack((cs, ss, np.zeros_like(cs)), axis=1)
        fm = np.stack((ss * cd, -cs * cd, -sd), axis=1)
        fn = np.stack((ss * sd, -cs * sd, cd), axis=1)
        return normal, fl, fm, fn, np.cos(rake), np.sin(rake)

    s1, d1, r1, s2, d2, r2 = np.deg2rad(eq[:, :6]).T
    n1, fl1, fm1, fn1, cr1, sr1 = plane_arrays(s1, d1, r1)
    n2, fl2, fm2, fn2, cr2, sr2 = plane_arrays(s2, d2, r2)
    weights = np.ones(eq.shape[0], dtype=np.float64)
    kernel_data = (
        f64(n1), f64(n2), f64(fl1), f64(fm1), f64(fn1), f64(fl2), f64(fm2), f64(fn2),
        f64(cr1), f64(sr1), f64(cr2), f64(sr2), weights, np.float64(weights.sum()),
        f64(1.0 / sigma_rad_kernel), f64(1.0 / (sigma_rad_kernel * sigma_rad_kernel)),
    )
    return PreparedCatalog(
        kernel_data=kernel_data,
        eq=np.ascontiguousarray(eq[:, :6], dtype=np.float64),
        sigma_deg=np.ascontiguousarray(sigma_deg, dtype=np.float64),
    )


def compute_metrics_for_results(df, fields: dict[int, StressField]):
    out = df.copy()
    rotations, signed_errors = [], []
    for row in out.itertuples(index=False):
        field = fields[int(row.field_id)]
        true_basis = build_principal_axes(field.sigma1_az_pl, field.sigma3_az_pl)
        estimated = canonicalize_basis(np.column_stack([
            azpl_to_vec(float(row.sigma1_az), float(row.sigma1_pl)),
            azpl_to_vec(float(row.sigma2_az), float(row.sigma2_pl)),
            azpl_to_vec(float(row.sigma3_az), float(row.sigma3_pl)),
        ]))
        rotations.append(
            stress_rotation_angle_deg(estimated, true_basis, phi_est=float(row.Phi))
        )
        signed_errors.append(float(row.Phi) - float(field.Phi))
    out["spatial_rotation_angle_deg"] = rotations
    out["Phi_est_minus_Phi_true"] = signed_errors
    out["abs_Phi_error"] = np.abs(signed_errors)
    return out


def write_excel_sheets(path, sheets: dict) -> None:
    import pandas as pd
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import openpyxl  # noqa: F401
        engine = "openpyxl"
    except ImportError:
        try:
            import xlsxwriter  # noqa: F401
            engine = "xlsxwriter"
        except ImportError as exc:
            raise RuntimeError(
                "Writing Excel output requires openpyxl or xlsxwriter."
            ) from exc
    with pd.ExcelWriter(path, engine=engine) as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, index=False, sheet_name=sheet_name)


def write_excel(df, path, sheet_name: str = "data") -> None:
    write_excel_sheets(path, {sheet_name: df})


def full_search_grids(angle_step: float, phi_step: float):
    """Build exhaustive 4D grids over SO(3)/D2: a1 in [0, 360), a2 in [0, 90], a3 in [0, 180)."""
    from config import GRID_DTYPE

    step_a = float(angle_step)
    n1 = max(1, int(math.ceil(360.0 / step_a - 1.0e-9)))
    a1 = np.arange(n1, dtype=np.float64) * step_a
    a1 = a1[a1 < 360.0 - 1.0e-9]
    n3 = max(1, int(math.ceil(180.0 / step_a - 1.0e-9)))
    a3 = np.arange(n3, dtype=np.float64) * step_a
    a3 = a3[a3 < 180.0 - 1.0e-9]
    return (
        a1.astype(GRID_DTYPE),
        _inclusive_grid(0.0, 90.0, step_a).astype(GRID_DTYPE),
        a3.astype(GRID_DTYPE),
        _inclusive_grid(0.0, 1.0, float(phi_step)).astype(GRID_DTYPE),
    )


def refinement_grids(
    a1: float, a2: float, a3: float, phi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build local Stage-2 grids around a coarse solution (a1 mod 360, a3 mod 180)."""
    from config import (
        GRID_DTYPE,
        REFINE_A_STEP,
        REFINE_HALF_WIDTH_A,
        REFINE_HALF_WIDTH_PHI,
        REFINE_PHI_STEP,
    )

    return (
        make_periodic_grid(
            a1, REFINE_HALF_WIDTH_A, REFINE_A_STEP, 360.0
        ).astype(GRID_DTYPE),
        make_grid_clamped(
            a2, REFINE_HALF_WIDTH_A, REFINE_A_STEP, 0.0, 90.0
        ).astype(GRID_DTYPE),
        make_periodic_grid(
            a3, REFINE_HALF_WIDTH_A, REFINE_A_STEP, 180.0
        ).astype(GRID_DTYPE),
        make_grid_clamped(
            phi,
            REFINE_HALF_WIDTH_PHI,
            REFINE_PHI_STEP,
            0.0,
            1.0,
        ).astype(GRID_DTYPE),
    )


def _method_mu_grid(method: MethodSpec, override=None) -> np.ndarray:
    from config import INVERSION_MU_GRID

    values = normalize_mu_grid(INVERSION_MU_GRID if override is None else override)
    return values if method.uses_mu else values[:1]


def _method_pore_grid(method: MethodSpec, override=None) -> np.ndarray:
    from config import INVERSION_PORE_PRESSURE_GRID

    values = normalize_pore_pressure_grid(
        INVERSION_PORE_PRESSURE_GRID if override is None else override
    )
    return values if method.uses_pore_pressure else np.array([0.0], dtype=np.float64)


def finish_solution(
    a1,
    a2,
    a3,
    phi_best,
    mu,
    pore_pressure,
    objective,
    mode,
    method,
    *,
    mu_search_enabled: bool | None = None,
    pore_pressure_search_enabled: bool | None = None,
):
    # Use the Euler basis directly so degenerate Phi = 0 or 1 does not trigger
    # arbitrary eigenvector rotations in the equal-eigenvalue subspace.
    raw_basis = np.column_stack(_rotation_axes_from_euler(a1, a2, a3))
    basis = canonicalize_basis(raw_basis)
    phi = float(np.clip(phi_best, 0.0, 1.0))
    axes = [vec2trendplunge(basis[:, index]) for index in range(3)]
    if mu_search_enabled is None:
        mu_search_enabled = bool(method.uses_mu and _method_mu_grid(method).size > 1)
    if pore_pressure_search_enabled is None:
        pore_pressure_search_enabled = bool(
            method.uses_pore_pressure and _method_pore_grid(method).size > 1
        )
    return {
        "sigma1_az": axes[0][0], "sigma1_pl": axes[0][1],
        "sigma2_az": axes[1][0], "sigma2_pl": axes[1][1],
        "sigma3_az": axes[2][0], "sigma3_pl": axes[2][1],
        "Phi": float(phi), "objective": float(objective),
        "friction_mu_est": float(mu), "mu_grid_best": float(mu),
        "pore_pressure_est": float(pore_pressure),
        "pore_pressure_grid_best": float(pore_pressure),
        "mu_search_enabled": bool(mu_search_enabled),
        "pore_pressure_search_enabled": bool(pore_pressure_search_enabled),
        "search_mode": str(mode),
        "a1": float(a1), "a2": float(a2), "a3": float(a3),
        "phi_grid_best": float(phi_best),
    }


def _solve_grid(
    prepared: PreparedCatalog,
    method: MethodSpec,
    *,
    plane_priors: tuple[np.ndarray, np.ndarray] | None = None,
    mu_grid=None,
    pore_pressure_grid=None,
) -> dict:
    """Run the configured grid search for a prepared catalog."""
    from config import (
        COARSE_A_STEP,
        COARSE_PHI_STEP,
        ONE_STAGE_A_STEP,
        ONE_STAGE_PHI_STEP,
        SEARCH_MODE,
    )

    mode = str(SEARCH_MODE).strip().lower()
    method_mu = _method_mu_grid(method, mu_grid)
    method_pore = _method_pore_grid(method, pore_pressure_grid)
    mu_search = bool(method.uses_mu and method_mu.size > 1)
    pore_search = bool(method.uses_pore_pressure and method_pore.size > 1)
    event_loss = method.event_loss()

    if mode == "one_stage":
        grids = full_search_grids(ONE_STAGE_A_STEP, ONE_STAGE_PHI_STEP)
        result = invert_one_raw_mu_grid(
            *grids, prepared, method_mu, event_loss,
            pore_pressure_grid=method_pore, plane_priors=plane_priors,
            maximize=method.maximize, allow_symmetry_dedup=True,
        )
        return finish_solution(
            *result,
            mode,
            method,
            mu_search_enabled=mu_search,
            pore_pressure_search_enabled=pore_search,
        )

    if mode != "two_stage":
        raise ValueError(f"Unknown SEARCH_MODE={SEARCH_MODE!r}; use 'one_stage' or 'two_stage'.")

    best = None
    for mu in method_mu:
        for pore_pressure in method_pore:
            coarse_grids = full_search_grids(
                COARSE_A_STEP, COARSE_PHI_STEP
            )
            a1c, a2c, a3c, phic, coarse_obj = invert_one_raw(
                *coarse_grids, prepared, float(mu), event_loss,
                pore_pressure=float(pore_pressure), plane_priors=plane_priors,
                maximize=method.maximize, allow_symmetry_dedup=True,
            )
            fine_grids = refinement_grids(a1c, a2c, a3c, phic)
            a1, a2, a3, phi_best, objective = invert_one_raw(
                *fine_grids, prepared, float(mu), event_loss,
                pore_pressure=float(pore_pressure), plane_priors=plane_priors,
                maximize=method.maximize, allow_symmetry_dedup=False,
            )
            if (coarse_obj > objective) if method.maximize else (coarse_obj < objective):
                a1, a2, a3, phi_best, objective = a1c, a2c, a3c, phic, coarse_obj
            if best is None or ((objective > best[6]) if method.maximize else (objective < best[6])):
                best = (
                    a1, a2, a3, phi_best, float(mu), float(pore_pressure), objective,
                    a1c, a2c, a3c, phic,
                )

    if best is None:
        raise RuntimeError("No valid mu/pore-pressure candidate was evaluated.")
    result = finish_solution(
        *best[:7],
        mode,
        method,
        mu_search_enabled=mu_search,
        pore_pressure_search_enabled=pore_search,
    )
    result.update({
        "coarse_a1": float(best[7]), "coarse_a2": float(best[8]),
        "coarse_a3": float(best[9]), "coarse_phi": float(best[10]),
        "coarse_mu": float(best[4]), "coarse_pore_pressure": float(best[5]),
    })
    return result


def solve_prepared_dataset(
    prepared: PreparedCatalog,
    method: MethodSpec,
    *,
    mu_grid=None,
    pore_pressure_grid=None,
    plane_priors: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """One-pass grid search shared by deterministic inversion methods."""
    return _solve_grid(
        prepared, method, plane_priors=plane_priors,
        mu_grid=mu_grid, pore_pressure_grid=pore_pressure_grid,
    )


def solve_catalog(eq6: np.ndarray, method: MethodSpec, **kwargs) -> dict:
    """Direct-call entry point for a 6- or 7-column focal-mechanism array."""
    prepared = prepare_data_from_array(eq6)
    mu = kwargs.pop("mu", None)
    pore_pressure = kwargs.pop("pore_pressure", None)
    perturbation_seed = kwargs.pop("perturbation_seed", None)
    if kwargs:
        raise TypeError(f"Unexpected solve options: {', '.join(sorted(kwargs))}")
    return method.solve_prepared(
        prepared, perturbation_seed=perturbation_seed, mu_grid=mu,
        pore_pressure_grid=pore_pressure,
    )
