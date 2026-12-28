"""SLIC-I: SLIC mixture likelihood using Vavrycuk (2014) fault instability I.

Uses the same perturbation ensemble, win-frequency weights, directional score,
and two-stage grid search as run_SLIC.py, replacing C with I for plane ranking.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from config import (
    COARSE_A_STEP,
    COARSE_PHI_STEP,
    INVERSION_MU_GRID,
    ONE_STAGE_A_STEP,
    ONE_STAGE_PHI_STEP,
    RANDOM_SEED,
    SEARCH_MODE,
    SLIC_PERTURBATION_DRAWS,
)
from common import (
    MethodSpec,
    PreparedCatalog,
    finish_solution,
    full_search_grids,
    make_angle_trig,
    normalize_mu_grid,
    refinement_grids,
    solve_catalog,
)
from run_SLIC import (
    catalog_uncertainty_prior,
    make_perturbation_ensemble,
    prepare_slic_kernel_inputs,
)


METHOD_SPEC = MethodSpec(
    key="SLIC-I",
    display="SLIC-I",
    module=__name__,
    uses_mu=True,
    maximize=True,
    result_file="test_SLIC-I.xlsx",
)


@njit(cache=True, fastmath=True)
def _mean_objective(
    v11, v12, v13, v21, v22, v23, v31, v32, v33,
    phi_values, original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    event_weights, inv_weight_sum,
    mu_f32, tol_f32,
    totals, base_sn1, p1_2sq, a_dot1, ps1_2,
    base_sn2, p2_2sq, a_dot2, ps2_2,
):
    """Mean log-likelihood over phi_values at fixed principal axes (float32 SIMD kernel)."""
    n_events = event_weights.size
    draws = n1x.shape[1]
    n_phi = phi_values.size
    inverse_draws = 1.0 / draws
    zero = np.float32(0.0)
    one = np.float32(1.0)
    half = np.float32(0.5)
    tau_eps = np.float32(1.0e-5)

    for phi_index in range(n_phi):
        totals[phi_index] = 0.0

    for event in range(n_events):
        w_evt = event_weights[event]
        s1x, s1y, s1z = original_slip1[event, 0], original_slip1[event, 1], original_slip1[event, 2]
        sv1_1 = s1x * v11 + s1y * v12 + s1z * v13
        sv1_2 = s1x * v21 + s1y * v22 + s1z * v23
        sv1_3 = s1x * v31 + s1y * v32 + s1z * v33

        s2x, s2y, s2z = original_slip2[event, 0], original_slip2[event, 1], original_slip2[event, 2]
        sv2_1 = s2x * v11 + s2y * v12 + s2z * v13
        sv2_2 = s2x * v21 + s2y * v22 + s2z * v23
        sv2_3 = s2x * v31 + s2y * v32 + s2z * v33

        for draw in range(draws):
            nx1, ny1, nz1 = n1x[event, draw], n1y[event, draw], n1z[event, draw]
            p1_1 = nx1 * v11 + ny1 * v12 + nz1 * v13
            p1_2 = nx1 * v21 + ny1 * v22 + nz1 * v23
            p1_3 = nx1 * v31 + ny1 * v32 + nz1 * v33
            p1_2sq[draw] = p1_2 * p1_2
            base_sn1[draw] = p1_1 * p1_1 - p1_3 * p1_3
            ps1_2[draw] = p1_2 * sv1_2
            a_dot1[draw] = p1_1 * sv1_1 - p1_3 * sv1_3

            nx2, ny2, nz2 = n2x[event, draw], n2y[event, draw], n2z[event, draw]
            p2_1 = nx2 * v11 + ny2 * v12 + nz2 * v13
            p2_2 = nx2 * v21 + ny2 * v22 + nz2 * v23
            p2_3 = nx2 * v31 + ny2 * v32 + nz2 * v33
            p2_2sq[draw] = p2_2 * p2_2
            base_sn2[draw] = p2_1 * p2_1 - p2_3 * p2_3
            ps2_2[draw] = p2_2 * sv2_2
            a_dot2[draw] = p2_1 * sv2_1 - p2_3 * sv2_3

        for phi_index in range(n_phi):
            sigma2 = np.float32(2.0 * phi_values[phi_index] - 1.0)
            s2sq_m1 = sigma2 * sigma2 - one
            wins1 = zero
            cos_sum1 = zero
            cos_sum2 = zero

            for draw in range(draws):
                p12 = p1_2sq[draw]
                sn1 = base_sn1[draw] + sigma2 * p12
                t2_1 = one + s2sq_m1 * p12
                tau1_sq = t2_1 - sn1 * sn1
                tau1 = np.sqrt(tau1_sq) if tau1_sq > zero else zero
                inv_tau1 = (one / tau1) if tau1 > tau_eps else zero
                cos_sum1 += (a_dot1[draw] + sigma2 * ps1_2[draw] - sn1 * c_dot1[event, draw]) * inv_tau1

                p22 = p2_2sq[draw]
                sn2 = base_sn2[draw] + sigma2 * p22
                t2_2 = one + s2sq_m1 * p22
                tau2_sq = t2_2 - sn2 * sn2
                tau2 = np.sqrt(tau2_sq) if tau2_sq > zero else zero
                inv_tau2 = (one / tau2) if tau2 > tau_eps else zero
                cos_sum2 += (a_dot2[draw] + sigma2 * ps2_2[draw] - sn2 * c_dot2[event, draw]) * inv_tau2

                m1 = tau1 - mu_f32 * sn1
                m2 = tau2 - mu_f32 * sn2
                wins1 += one if m1 > m2 + tol_f32 else (zero if m2 > m1 + tol_f32 else half)

            log_likelihood1 = inverse_draws * float(cos_sum1)
            log_likelihood2 = inverse_draws * float(cos_sum2)
            weight1 = float(wins1) * inverse_draws
            if weight1 <= 1.0e-15:
                log_mixture = log_likelihood2
            elif weight1 >= 1.0 - 1.0e-15:
                log_mixture = log_likelihood1
            else:
                term1 = math.log(weight1) + log_likelihood1
                term2 = math.log(1.0 - weight1) + log_likelihood2
                maximum = max(term1, term2)
                log_mixture = maximum + math.log(
                    math.exp(term1 - maximum) + math.exp(term2 - maximum)
                )
            totals[phi_index] += log_mixture * w_evt

    best_value = -1.0e300
    best_phi = 0.0
    for phi_index in range(n_phi):
        value = totals[phi_index] * inv_weight_sum
        if value > best_value:
            best_value = value
            best_phi = phi_values[phi_index]
    return best_value, best_phi


@njit(cache=True, fastmath=True)
def _mean_objective_mu_grid(
    v11, v12, v13, v21, v22, v23, v31, v32, v33,
    phi_values, original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    event_weights, inv_weight_sum,
    mu_f32s, tols_f32,
    totals, wins1, base_sn1, p1_2sq, a_dot1, ps1_2,
    base_sn2, p2_2sq, a_dot2, ps2_2,
    best_values, best_phis,
):
    """Evaluate all friction_values with shared projections (float32 SIMD kernel)."""
    n_mu = mu_f32s.size
    n_events = event_weights.size
    draws = n1x.shape[1]
    n_phi = phi_values.size
    inverse_draws = 1.0 / draws
    zero = np.float32(0.0)
    one = np.float32(1.0)
    half = np.float32(0.5)
    tau_eps = np.float32(1.0e-5)

    for phi_index in range(n_phi):
        for mu_index in range(n_mu):
            totals[phi_index, mu_index] = 0.0

    for event in range(n_events):
        w_evt = event_weights[event]
        s1x, s1y, s1z = original_slip1[event, 0], original_slip1[event, 1], original_slip1[event, 2]
        sv1_1 = s1x * v11 + s1y * v12 + s1z * v13
        sv1_2 = s1x * v21 + s1y * v22 + s1z * v23
        sv1_3 = s1x * v31 + s1y * v32 + s1z * v33

        s2x, s2y, s2z = original_slip2[event, 0], original_slip2[event, 1], original_slip2[event, 2]
        sv2_1 = s2x * v11 + s2y * v12 + s2z * v13
        sv2_2 = s2x * v21 + s2y * v22 + s2z * v23
        sv2_3 = s2x * v31 + s2y * v32 + s2z * v33

        for draw in range(draws):
            nx1, ny1, nz1 = n1x[event, draw], n1y[event, draw], n1z[event, draw]
            p1_1 = nx1 * v11 + ny1 * v12 + nz1 * v13
            p1_2 = nx1 * v21 + ny1 * v22 + nz1 * v23
            p1_3 = nx1 * v31 + ny1 * v32 + nz1 * v33
            p1_2sq[draw] = p1_2 * p1_2
            base_sn1[draw] = p1_1 * p1_1 - p1_3 * p1_3
            ps1_2[draw] = p1_2 * sv1_2
            a_dot1[draw] = p1_1 * sv1_1 - p1_3 * sv1_3

            nx2, ny2, nz2 = n2x[event, draw], n2y[event, draw], n2z[event, draw]
            p2_1 = nx2 * v11 + ny2 * v12 + nz2 * v13
            p2_2 = nx2 * v21 + ny2 * v22 + nz2 * v23
            p2_3 = nx2 * v31 + ny2 * v32 + nz2 * v33
            p2_2sq[draw] = p2_2 * p2_2
            base_sn2[draw] = p2_1 * p2_1 - p2_3 * p2_3
            ps2_2[draw] = p2_2 * sv2_2
            a_dot2[draw] = p2_1 * sv2_1 - p2_3 * sv2_3

        for phi_index in range(n_phi):
            sigma2 = np.float32(2.0 * phi_values[phi_index] - 1.0)
            s2sq_m1 = sigma2 * sigma2 - one
            for mu_index in range(n_mu):
                wins1[mu_index] = zero
            cos_sum1 = zero
            cos_sum2 = zero

            for draw in range(draws):
                p12 = p1_2sq[draw]
                sn1 = base_sn1[draw] + sigma2 * p12
                t2_1 = one + s2sq_m1 * p12
                tau1_sq = t2_1 - sn1 * sn1
                tau1 = np.sqrt(tau1_sq) if tau1_sq > zero else zero
                inv_tau1 = (one / tau1) if tau1 > tau_eps else zero
                cos_sum1 += (a_dot1[draw] + sigma2 * ps1_2[draw] - sn1 * c_dot1[event, draw]) * inv_tau1

                p22 = p2_2sq[draw]
                sn2 = base_sn2[draw] + sigma2 * p22
                t2_2 = one + s2sq_m1 * p22
                tau2_sq = t2_2 - sn2 * sn2
                tau2 = np.sqrt(tau2_sq) if tau2_sq > zero else zero
                inv_tau2 = (one / tau2) if tau2 > tau_eps else zero
                cos_sum2 += (a_dot2[draw] + sigma2 * ps2_2[draw] - sn2 * c_dot2[event, draw]) * inv_tau2

                for mu_index in range(n_mu):
                    mu_val = mu_f32s[mu_index]
                    tol = tols_f32[mu_index]
                    m1 = tau1 - mu_val * sn1
                    m2 = tau2 - mu_val * sn2
                    wins1[mu_index] += one if m1 > m2 + tol else (zero if m2 > m1 + tol else half)

            log_likelihood1 = inverse_draws * float(cos_sum1)
            log_likelihood2 = inverse_draws * float(cos_sum2)
            for mu_index in range(n_mu):
                weight1 = float(wins1[mu_index]) * inverse_draws
                if weight1 <= 1.0e-15:
                    log_mixture = log_likelihood2
                elif weight1 >= 1.0 - 1.0e-15:
                    log_mixture = log_likelihood1
                else:
                    term1 = math.log(weight1) + log_likelihood1
                    term2 = math.log(1.0 - weight1) + log_likelihood2
                    maximum = max(term1, term2)
                    log_mixture = maximum + math.log(
                        math.exp(term1 - maximum) + math.exp(term2 - maximum)
                    )
                totals[phi_index, mu_index] += log_mixture * w_evt

    for mu_index in range(n_mu):
        best_values[mu_index] = -1.0e300
        best_phis[mu_index] = 0.0
    for phi_index in range(n_phi):
        for mu_index in range(n_mu):
            value = totals[phi_index, mu_index] * inv_weight_sum
            if value > best_values[mu_index]:
                best_values[mu_index] = value
                best_phis[mu_index] = phi_values[phi_index]


@njit(parallel=True, cache=True)
def _search_grid(
    a1_values, a2_values, a3_values, phi_values,
    cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
    original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    event_weights, weight_sum, friction_mu, allow_symmetry_dedup,
):
    jobs = a1_values.size * a3_values.size
    values = np.full(jobs, -1.0e30, dtype=np.float64)
    parameters = np.zeros((jobs, 4), dtype=np.float64)
    mu_f32 = np.float32(friction_mu)
    tol_f32 = np.float32(1.0e-6 * (friction_mu + math.sqrt(1.0 + friction_mu * friction_mu)))
    draws = n1x.shape[1]
    n_phi = phi_values.size
    inv_weight_sum = 1.0 / weight_sum

    for job in prange(jobs):
        index1 = job // a3_values.size
        index3 = job % a3_values.size
        local_best = -1.0e300
        c1, s1 = cos_a1[index1], sin_a1[index1]
        c3, s3 = cos_a3[index3], sin_a3[index3]
        totals = np.empty(n_phi, dtype=np.float64)
        base_sn1 = np.empty(draws, dtype=np.float32)
        p1_2sq = np.empty(draws, dtype=np.float32)
        a_dot1 = np.empty(draws, dtype=np.float32)
        ps1_2 = np.empty(draws, dtype=np.float32)
        base_sn2 = np.empty(draws, dtype=np.float32)
        p2_2sq = np.empty(draws, dtype=np.float32)
        a_dot2 = np.empty(draws, dtype=np.float32)
        ps2_2 = np.empty(draws, dtype=np.float32)

        for index2 in range(a2_values.size):
            a2_val = a2_values[index2]
            if allow_symmetry_dedup:
                if index1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                if a1_values[index1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c2, s2 = cos_a2[index2], sin_a2[index2]
            value, phi = _mean_objective(
                np.float32(c1 * c3 - s1 * c2 * s3), np.float32(s1 * c3 + c1 * c2 * s3), np.float32(s2 * s3),
                np.float32(-c1 * s3 - s1 * c2 * c3), np.float32(-s1 * s3 + c1 * c2 * c3), np.float32(s2 * c3),
                np.float32(s1 * s2), np.float32(-c1 * s2), np.float32(c2),
                phi_values, original_slip1, original_slip2,
                n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
                event_weights, inv_weight_sum,
                mu_f32, tol_f32,
                totals, base_sn1, p1_2sq, a_dot1, ps1_2,
                base_sn2, p2_2sq, a_dot2, ps2_2,
            )
            if value > local_best:
                local_best = value
                parameters[job, 0] = a1_values[index1]
                parameters[job, 1] = a2_values[index2]
                parameters[job, 2] = a3_values[index3]
                parameters[job, 3] = phi
        values[job] = local_best
    return values, parameters


@njit(parallel=True, cache=True)
def _search_grid_mu_grid(
    a1_values, a2_values, a3_values, phi_values,
    cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
    original_slip1, original_slip2,
    n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
    event_weights, weight_sum, friction_values, allow_symmetry_dedup,
):
    n_mu = friction_values.size
    jobs = a1_values.size * a3_values.size
    values = np.full((jobs, n_mu), -1.0e30, dtype=np.float64)
    parameters = np.zeros((jobs, n_mu, 4), dtype=np.float64)
    mu_f32s = np.empty(n_mu, dtype=np.float32)
    tols_f32 = np.empty(n_mu, dtype=np.float32)
    for mu_index in range(n_mu):
        mu_val = friction_values[mu_index]
        mu_f32s[mu_index] = np.float32(mu_val)
        tols_f32[mu_index] = np.float32(
            1.0e-6 * (mu_val + math.sqrt(1.0 + mu_val * mu_val))
        )
    draws = n1x.shape[1]
    n_phi = phi_values.size
    inv_weight_sum = 1.0 / weight_sum

    for job in prange(jobs):
        index1 = job // a3_values.size
        index3 = job % a3_values.size
        local_best = np.full(n_mu, -1.0e300, dtype=np.float64)
        c1, s1 = cos_a1[index1], sin_a1[index1]
        c3, s3 = cos_a3[index3], sin_a3[index3]
        totals = np.empty((n_phi, n_mu), dtype=np.float64)
        wins1 = np.empty(n_mu, dtype=np.float32)
        candidate_values = np.empty(n_mu, dtype=np.float64)
        candidate_phis = np.empty(n_mu, dtype=np.float64)
        base_sn1 = np.empty(draws, dtype=np.float32)
        p1_2sq = np.empty(draws, dtype=np.float32)
        a_dot1 = np.empty(draws, dtype=np.float32)
        ps1_2 = np.empty(draws, dtype=np.float32)
        base_sn2 = np.empty(draws, dtype=np.float32)
        p2_2sq = np.empty(draws, dtype=np.float32)
        a_dot2 = np.empty(draws, dtype=np.float32)
        ps2_2 = np.empty(draws, dtype=np.float32)

        for index2 in range(a2_values.size):
            a2_val = a2_values[index2]
            if allow_symmetry_dedup:
                if index1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                if a1_values[index1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c2, s2 = cos_a2[index2], sin_a2[index2]
            _mean_objective_mu_grid(
                np.float32(c1 * c3 - s1 * c2 * s3), np.float32(s1 * c3 + c1 * c2 * s3), np.float32(s2 * s3),
                np.float32(-c1 * s3 - s1 * c2 * c3), np.float32(-s1 * s3 + c1 * c2 * c3), np.float32(s2 * c3),
                np.float32(s1 * s2), np.float32(-c1 * s2), np.float32(c2),
                phi_values, original_slip1, original_slip2,
                n1x, n1y, n1z, n2x, n2y, n2z, c_dot1, c_dot2,
                event_weights, inv_weight_sum,
                mu_f32s, tols_f32,
                totals, wins1, base_sn1, p1_2sq, a_dot1, ps1_2,
                base_sn2, p2_2sq, a_dot2, ps2_2,
                candidate_values, candidate_phis,
            )
            for mu_index in range(n_mu):
                if candidate_values[mu_index] > local_best[mu_index]:
                    local_best[mu_index] = candidate_values[mu_index]
                    parameters[job, mu_index, 0] = a1_values[index1]
                    parameters[job, mu_index, 1] = a2_values[index2]
                    parameters[job, mu_index, 2] = a3_values[index3]
                    parameters[job, mu_index, 3] = candidate_phis[mu_index]
        for mu_index in range(n_mu):
            values[job, mu_index] = local_best[mu_index]
    return values, parameters


def _invert_grid(
    a1_values, a2_values, a3_values, phi_values,
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    friction_mu: float,
    *,
    allow_symmetry_dedup: bool = False,
    packed_inputs=None,
):
    slip1, slip2, kernel_inputs, event_weights, weight_sum = (
        prepare_slic_kernel_inputs(prepared, perturbations)
        if packed_inputs is None
        else packed_inputs
    )
    cos_a1, sin_a1 = make_angle_trig(a1_values)
    cos_a2, sin_a2 = make_angle_trig(a2_values)
    cos_a3, sin_a3 = make_angle_trig(a3_values)
    values, parameters = _search_grid(
        a1_values, a2_values, a3_values, phi_values.astype(np.float64),
        cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
        slip1, slip2, *kernel_inputs,
        event_weights, weight_sum, float(friction_mu), bool(allow_symmetry_dedup),
    )
    index = int(np.argmax(values))
    return (
        float(parameters[index, 0]),
        float(parameters[index, 1]),
        float(parameters[index, 2]),
        float(parameters[index, 3]),
        float(values[index]),
    )


def _invert_grid_mu_grid(
    a1_values, a2_values, a3_values, phi_values,
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    friction_values: np.ndarray,
    *,
    allow_symmetry_dedup: bool = False,
    packed_inputs=None,
):
    if friction_values.size == 1:
        return [
            _invert_grid(
                a1_values, a2_values, a3_values, phi_values,
                prepared, perturbations, float(friction_values[0]),
                allow_symmetry_dedup=allow_symmetry_dedup,
                packed_inputs=packed_inputs,
            )
        ]
    slip1, slip2, kernel_inputs, event_weights, weight_sum = (
        prepare_slic_kernel_inputs(prepared, perturbations)
        if packed_inputs is None
        else packed_inputs
    )
    cos_a1, sin_a1 = make_angle_trig(a1_values)
    cos_a2, sin_a2 = make_angle_trig(a2_values)
    cos_a3, sin_a3 = make_angle_trig(a3_values)
    values, parameters = _search_grid_mu_grid(
        a1_values, a2_values, a3_values, phi_values.astype(np.float64),
        cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
        slip1, slip2, *kernel_inputs,
        event_weights, weight_sum,
        np.ascontiguousarray(friction_values, dtype=np.float64),
        bool(allow_symmetry_dedup),
    )
    candidates = []
    for mu_index in range(friction_values.size):
        index = int(np.argmax(values[:, mu_index]))
        candidates.append((
            float(parameters[index, mu_index, 0]),
            float(parameters[index, mu_index, 1]),
            float(parameters[index, mu_index, 2]),
            float(parameters[index, mu_index, 3]),
            float(values[index, mu_index]),
        ))
    return candidates


def solve_prepared(
    prepared: PreparedCatalog, *, perturbation_seed=None, mu_grid=None,
    pore_pressure_grid=None,
):
    seed = RANDOM_SEED if perturbation_seed is None else int(perturbation_seed)
    catalog_uncertainty_deg, uncertainty_mode = catalog_uncertainty_prior(prepared)
    perturbations = make_perturbation_ensemble(
        prepared, draws=SLIC_PERTURBATION_DRAWS, seed=seed
    )
    packed_inputs = prepare_slic_kernel_inputs(prepared, perturbations)
    mode = str(SEARCH_MODE).strip().lower()
    best = None
    friction_values = np.ascontiguousarray(
        normalize_mu_grid(INVERSION_MU_GRID if mu_grid is None else mu_grid),
        dtype=np.float64,
    )
    if mode == "one_stage":
        candidates = _invert_grid_mu_grid(
            *full_search_grids(ONE_STAGE_A_STEP, ONE_STAGE_PHI_STEP),
            prepared, perturbations, friction_values,
            allow_symmetry_dedup=True, packed_inputs=packed_inputs,
        )
        for friction_mu, candidate in zip(friction_values, candidates):
            record = (*candidate, float(friction_mu), None)
            if best is None or record[4] > best[4]:
                best = record
    elif mode == "two_stage":
        coarse_candidates = _invert_grid_mu_grid(
            *full_search_grids(COARSE_A_STEP, COARSE_PHI_STEP),
            prepared, perturbations, friction_values,
            allow_symmetry_dedup=True, packed_inputs=packed_inputs,
        )
        for friction_mu, coarse in zip(friction_values, coarse_candidates):
            fine = _invert_grid(
                *refinement_grids(*coarse[:4]),
                prepared, perturbations, float(friction_mu),
                allow_symmetry_dedup=False, packed_inputs=packed_inputs,
            )
            chosen = coarse if coarse[4] > fine[4] else fine
            record = (*chosen, float(friction_mu), coarse)
            if best is None or record[4] > best[4]:
                best = record
    else:
        raise ValueError(
            f"Unknown SEARCH_MODE={SEARCH_MODE!r}; use 'one_stage' or 'two_stage'."
        )

    if best is None:
        raise RuntimeError("No SLIC-I candidate was evaluated.")

    a1, a2, a3, phi, objective, friction_mu, coarse = best
    result = finish_solution(
        a1, a2, a3, phi, friction_mu, 0.0, objective, mode, METHOD_SPEC,
        mu_search_enabled=bool(friction_values.size > 1),
        pore_pressure_search_enabled=False,
    )
    result.update(
        {
            "slic_selector": "I",
            "slic_perturbation_draws": int(SLIC_PERTURBATION_DRAWS),
            "slic_perturbation_seed": int(seed),
            "slic_mechanism_uncertainty_deg": catalog_uncertainty_deg,
            "slic_uncertainty_mode": uncertainty_mode,
        }
    )
    if coarse is not None:
        result.update(
            {
                "coarse_a1": coarse[0],
                "coarse_a2": coarse[1],
                "coarse_a3": coarse[2],
                "coarse_phi": coarse[3],
            }
        )
    return result


def solve(eq6, **kwargs):
    return solve_catalog(eq6, METHOD_SPEC, **kwargs)
