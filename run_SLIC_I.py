"""SLIC-I: SLIC mixture likelihood using Vavrycuk (2014) fault instability I.

Uses the same perturbation ensemble, win-frequency weights, directional score,
and two-stage grid search as run_SLIC.py, replacing C with I for plane ranking.
"""
from __future__ import annotations

import math

import numpy as np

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
from numba import njit, prange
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
)


METHOD_SPEC = MethodSpec(
    key="SLIC-I",
    display="SLIC-I",
    module=__name__,
    uses_mu=True,
    maximize=True,
    result_file="test_SLIC-I.xlsx",
)


@njit(cache=True, fastmath=True, inline="always")
def _instability_plane1_share(
    sigma1, tau1, sigma2, tau2, friction_mu, tol
):
    """Plane-1 win share (1.0, 0.5, or 0.0) using fault instability I = (tau - mu*(sigma_n - 1)) / denom."""
    m1 = tau1 - friction_mu * sigma1
    m2 = tau2 - friction_mu * sigma2
    if m1 > m2 + tol:
        return 1.0
    if m2 > m1 + tol:
        return 0.0
    return 0.5


@njit(cache=True, fastmath=True)
def _mean_objective(
    v11,
    v12,
    v13,
    v21,
    v22,
    v23,
    v31,
    v32,
    v33,
    phi_values,
    original_slip1,
    original_slip2,
    perturbed_normal1,
    perturbed_normal2,
    event_weights,
    weight_sum,
    friction_mu,
):
    """Mean log-likelihood over phi_values at fixed principal axes (v1, v2, v3)."""
    n_events = event_weights.size
    draws = perturbed_normal1.shape[1]
    n_phi = phi_values.size
    inverse_draws = 1.0 / draws
    tol = 1.0e-12 * (friction_mu + math.sqrt(1.0 + friction_mu * friction_mu))

    totals = np.zeros(n_phi, dtype=np.float64)
    p1a = np.empty(draws, dtype=np.float64)
    p2a = np.empty(draws, dtype=np.float64)
    p3a = np.empty(draws, dtype=np.float64)
    a1_base = np.empty(draws, dtype=np.float64)
    p2sq1 = np.empty(draws, dtype=np.float64)

    p1b = np.empty(draws, dtype=np.float64)
    p2b = np.empty(draws, dtype=np.float64)
    p3b = np.empty(draws, dtype=np.float64)
    a2_base = np.empty(draws, dtype=np.float64)
    p2sq2 = np.empty(draws, dtype=np.float64)

    for event in range(n_events):
        w_evt = event_weights[event]
        ox1 = original_slip1[event, 0]
        oy1 = original_slip1[event, 1]
        oz1 = original_slip1[event, 2]
        s1_1 = ox1 * v11 + oy1 * v12 + oz1 * v13
        s1_2 = ox1 * v21 + oy1 * v22 + oz1 * v23
        s1_3 = ox1 * v31 + oy1 * v32 + oz1 * v33

        ox2 = original_slip2[event, 0]
        oy2 = original_slip2[event, 1]
        oz2 = original_slip2[event, 2]
        s2_1 = ox2 * v11 + oy2 * v12 + oz2 * v13
        s2_2 = ox2 * v21 + oy2 * v22 + oz2 * v23
        s2_3 = ox2 * v31 + oy2 * v32 + oz2 * v33

        for draw in range(draws):
            nx = perturbed_normal1[event, draw, 0]
            ny = perturbed_normal1[event, draw, 1]
            nz = perturbed_normal1[event, draw, 2]
            p1 = nx * v11 + ny * v12 + nz * v13
            p2 = nx * v21 + ny * v22 + nz * v23
            p3 = nx * v31 + ny * v32 + nz * v33
            p1a[draw] = p1
            p2a[draw] = p2
            p3a[draw] = p3
            a1_base[draw] = p1 * p1 - p3 * p3
            p2sq1[draw] = p2 * p2

            nx = perturbed_normal2[event, draw, 0]
            ny = perturbed_normal2[event, draw, 1]
            nz = perturbed_normal2[event, draw, 2]
            p1 = nx * v11 + ny * v12 + nz * v13
            p2 = nx * v21 + ny * v22 + nz * v23
            p3 = nx * v31 + ny * v32 + nz * v33
            p1b[draw] = p1
            p2b[draw] = p2
            p3b[draw] = p3
            a2_base[draw] = p1 * p1 - p3 * p3
            p2sq2[draw] = p2 * p2

        for phi_index in range(n_phi):
            sigma2 = 2.0 * phi_values[phi_index] - 1.0
            wins1 = 0.0
            cos_sum1 = 0.0
            cos_sum2 = 0.0

            for draw in range(draws):
                sig1 = a1_base[draw] + sigma2 * p2sq1[draw]
                q1 = (1.0 - sig1) * p1a[draw]
                q2 = (sigma2 - sig1) * p2a[draw]
                q3 = (-1.0 - sig1) * p3a[draw]
                tau1 = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
                if tau1 > 1.0e-9:
                    cos_sum1 += (q1 * s1_1 + q2 * s1_2 + q3 * s1_3) / tau1

                sig2_n = a2_base[draw] + sigma2 * p2sq2[draw]
                q1 = (1.0 - sig2_n) * p1b[draw]
                q2 = (sigma2 - sig2_n) * p2b[draw]
                q3 = (-1.0 - sig2_n) * p3b[draw]
                tau2 = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
                if tau2 > 1.0e-9:
                    cos_sum2 += (q1 * s2_1 + q2 * s2_2 + q3 * s2_3) / tau2

                wins1 += _instability_plane1_share(
                    sig1, tau1, sig2_n, tau2, friction_mu, tol
                )

            log_likelihood1 = inverse_draws * cos_sum1
            log_likelihood2 = inverse_draws * cos_sum2
            weight1 = wins1 * inverse_draws
            if weight1 <= 1.0e-15:
                log_mixture = log_likelihood2
            elif weight1 >= 1.0 - 1.0e-15:
                log_mixture = log_likelihood1
            else:
                term1 = math.log(weight1) + log_likelihood1
                term2 = math.log(1.0 - weight1) + log_likelihood2
                maximum = max(term1, term2)
                log_mixture = maximum + math.log(
                    math.exp(term1 - maximum)
                    + math.exp(term2 - maximum)
                )
            totals[phi_index] += log_mixture * w_evt

    best_value = -1.0e300
    best_phi = 0.0
    inv_weight_sum = 1.0 / weight_sum
    for phi_index in range(n_phi):
        value = totals[phi_index] * inv_weight_sum
        if value > best_value:
            best_value = value
            best_phi = phi_values[phi_index]
    return best_value, best_phi


@njit(cache=True, fastmath=True)
def _mean_objective_mu_grid(
    v11,
    v12,
    v13,
    v21,
    v22,
    v23,
    v31,
    v32,
    v33,
    phi_values,
    original_slip1,
    original_slip2,
    perturbed_normal1,
    perturbed_normal2,
    event_weights,
    weight_sum,
    friction_values,
):
    n_mu = friction_values.size
    best_values = np.full(n_mu, -1.0e300, dtype=np.float64)
    best_phis = np.zeros(n_mu, dtype=np.float64)
    if n_mu == 1:
        val, phi = _mean_objective(
            v11, v12, v13, v21, v22, v23, v31, v32, v33,
            phi_values, original_slip1, original_slip2,
            perturbed_normal1, perturbed_normal2,
            event_weights, weight_sum, friction_values[0],
        )
        best_values[0] = val
        best_phis[0] = phi
        return best_values, best_phis

    n_events = event_weights.size
    draws = perturbed_normal1.shape[1]
    n_phi = phi_values.size
    inverse_draws = 1.0 / draws
    totals = np.zeros((n_phi, n_mu), dtype=np.float64)
    wins1 = np.zeros(n_mu, dtype=np.float64)
    tols = np.empty(n_mu, dtype=np.float64)
    for mu_index in range(n_mu):
        mu_val = friction_values[mu_index]
        tols[mu_index] = 1.0e-12 * (mu_val + math.sqrt(1.0 + mu_val * mu_val))

    p1a = np.empty(draws, dtype=np.float64)
    p2a = np.empty(draws, dtype=np.float64)
    p3a = np.empty(draws, dtype=np.float64)
    a1_base = np.empty(draws, dtype=np.float64)
    p2sq1 = np.empty(draws, dtype=np.float64)

    p1b = np.empty(draws, dtype=np.float64)
    p2b = np.empty(draws, dtype=np.float64)
    p3b = np.empty(draws, dtype=np.float64)
    a2_base = np.empty(draws, dtype=np.float64)
    p2sq2 = np.empty(draws, dtype=np.float64)

    for event in range(n_events):
        w_evt = event_weights[event]
        ox1 = original_slip1[event, 0]
        oy1 = original_slip1[event, 1]
        oz1 = original_slip1[event, 2]
        s1_1 = ox1 * v11 + oy1 * v12 + oz1 * v13
        s1_2 = ox1 * v21 + oy1 * v22 + oz1 * v23
        s1_3 = ox1 * v31 + oy1 * v32 + oz1 * v33

        ox2 = original_slip2[event, 0]
        oy2 = original_slip2[event, 1]
        oz2 = original_slip2[event, 2]
        s2_1 = ox2 * v11 + oy2 * v12 + oz2 * v13
        s2_2 = ox2 * v21 + oy2 * v22 + oz2 * v23
        s2_3 = ox2 * v31 + oy2 * v32 + oz2 * v33

        for draw in range(draws):
            nx = perturbed_normal1[event, draw, 0]
            ny = perturbed_normal1[event, draw, 1]
            nz = perturbed_normal1[event, draw, 2]
            p1 = nx * v11 + ny * v12 + nz * v13
            p2 = nx * v21 + ny * v22 + nz * v23
            p3 = nx * v31 + ny * v32 + nz * v33
            p1a[draw] = p1
            p2a[draw] = p2
            p3a[draw] = p3
            a1_base[draw] = p1 * p1 - p3 * p3
            p2sq1[draw] = p2 * p2

            nx = perturbed_normal2[event, draw, 0]
            ny = perturbed_normal2[event, draw, 1]
            nz = perturbed_normal2[event, draw, 2]
            p1 = nx * v11 + ny * v12 + nz * v13
            p2 = nx * v21 + ny * v22 + nz * v23
            p3 = nx * v31 + ny * v32 + nz * v33
            p1b[draw] = p1
            p2b[draw] = p2
            p3b[draw] = p3
            a2_base[draw] = p1 * p1 - p3 * p3
            p2sq2[draw] = p2 * p2

        for phi_index in range(n_phi):
            sigma2 = 2.0 * phi_values[phi_index] - 1.0
            for mu_index in range(n_mu):
                wins1[mu_index] = 0.0
            cos_sum1 = 0.0
            cos_sum2 = 0.0

            for draw in range(draws):
                sig1 = a1_base[draw] + sigma2 * p2sq1[draw]
                q1 = (1.0 - sig1) * p1a[draw]
                q2 = (sigma2 - sig1) * p2a[draw]
                q3 = (-1.0 - sig1) * p3a[draw]
                tau1 = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
                if tau1 > 1.0e-9:
                    cos_sum1 += (q1 * s1_1 + q2 * s1_2 + q3 * s1_3) / tau1

                sig2_n = a2_base[draw] + sigma2 * p2sq2[draw]
                q1 = (1.0 - sig2_n) * p1b[draw]
                q2 = (sigma2 - sig2_n) * p2b[draw]
                q3 = (-1.0 - sig2_n) * p3b[draw]
                tau2 = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
                if tau2 > 1.0e-9:
                    cos_sum2 += (q1 * s2_1 + q2 * s2_2 + q3 * s2_3) / tau2

                for mu_index in range(n_mu):
                    wins1[mu_index] += _instability_plane1_share(
                        sig1,
                        tau1,
                        sig2_n,
                        tau2,
                        friction_values[mu_index],
                        tols[mu_index],
                    )

            log_likelihood1 = inverse_draws * cos_sum1
            log_likelihood2 = inverse_draws * cos_sum2
            for mu_index in range(n_mu):
                weight1 = wins1[mu_index] * inverse_draws
                if weight1 <= 1.0e-15:
                    log_mixture = log_likelihood2
                elif weight1 >= 1.0 - 1.0e-15:
                    log_mixture = log_likelihood1
                else:
                    term1 = math.log(weight1) + log_likelihood1
                    term2 = math.log(1.0 - weight1) + log_likelihood2
                    maximum = max(term1, term2)
                    log_mixture = maximum + math.log(
                        math.exp(term1 - maximum)
                        + math.exp(term2 - maximum)
                    )
                totals[phi_index, mu_index] += log_mixture * w_evt

    inv_weight_sum = 1.0 / weight_sum
    for phi_index in range(n_phi):
        for mu_index in range(n_mu):
            value = totals[phi_index, mu_index] * inv_weight_sum
            if value > best_values[mu_index]:
                best_values[mu_index] = value
                best_phis[mu_index] = phi_values[phi_index]

    return best_values, best_phis


@njit(parallel=True, cache=True)
def _search_grid(
    a1_values,
    a2_values,
    a3_values,
    phi_values,
    cos_a1,
    sin_a1,
    cos_a2,
    sin_a2,
    cos_a3,
    sin_a3,
    original_slip1,
    original_slip2,
    perturbed_normal1,
    perturbed_normal2,
    event_weights,
    weight_sum,
    friction_mu,
    allow_symmetry_dedup,
):
    jobs = a1_values.size * a3_values.size
    values = np.full(jobs, -1.0e30, dtype=np.float64)
    parameters = np.zeros((jobs, 4), dtype=np.float64)
    for job in prange(jobs):
        index1 = job // a3_values.size
        index3 = job % a3_values.size
        local_best = -1.0e300
        for index2 in range(a2_values.size):
            a2_val = a2_values[index2]
            if allow_symmetry_dedup:
                if index1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                if a1_values[index1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c1, s1 = cos_a1[index1], sin_a1[index1]
            c2, s2 = cos_a2[index2], sin_a2[index2]
            c3, s3 = cos_a3[index3], sin_a3[index3]
            value, phi = _mean_objective(
                c1 * c3 - s1 * c2 * s3,
                s1 * c3 + c1 * c2 * s3,
                s2 * s3,
                -c1 * s3 - s1 * c2 * c3,
                -s1 * s3 + c1 * c2 * c3,
                s2 * c3,
                s1 * s2,
                -c1 * s2,
                c2,
                phi_values,
                original_slip1,
                original_slip2,
                perturbed_normal1,
                perturbed_normal2,
                event_weights,
                weight_sum,
                friction_mu,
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
    a1_values,
    a2_values,
    a3_values,
    phi_values,
    cos_a1,
    sin_a1,
    cos_a2,
    sin_a2,
    cos_a3,
    sin_a3,
    original_slip1,
    original_slip2,
    perturbed_normal1,
    perturbed_normal2,
    event_weights,
    weight_sum,
    friction_values,
    allow_symmetry_dedup,
):
    jobs = a1_values.size * a3_values.size
    n_mu = friction_values.size
    values = np.full((jobs, n_mu), -1.0e30, dtype=np.float64)
    parameters = np.zeros((jobs, n_mu, 4), dtype=np.float64)
    for job in prange(jobs):
        index1 = job // a3_values.size
        index3 = job % a3_values.size
        local_best = np.full(n_mu, -1.0e300, dtype=np.float64)
        for index2 in range(a2_values.size):
            a2_val = a2_values[index2]
            if allow_symmetry_dedup:
                if index1 > 0 and abs(a2_val) <= 1.0e-6:
                    continue
                if a1_values[index1] >= 180.0 - 1.0e-6 and abs(a2_val - 90.0) <= 1.0e-6:
                    continue
            c1, s1 = cos_a1[index1], sin_a1[index1]
            c2, s2 = cos_a2[index2], sin_a2[index2]
            c3, s3 = cos_a3[index3], sin_a3[index3]
            candidate_values, candidate_phis = _mean_objective_mu_grid(
                c1 * c3 - s1 * c2 * s3,
                s1 * c3 + c1 * c2 * s3,
                s2 * s3,
                -c1 * s3 - s1 * c2 * c3,
                -s1 * s3 + c1 * c2 * c3,
                s2 * c3,
                s1 * s2,
                -c1 * s2,
                c2,
                phi_values,
                original_slip1,
                original_slip2,
                perturbed_normal1,
                perturbed_normal2,
                event_weights,
                weight_sum,
                friction_values,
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
    a1_values,
    a2_values,
    a3_values,
    phi_values,
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    friction_mu: float,
    *,
    allow_symmetry_dedup: bool = False,
):
    (
        _,
        _,
        strike1,
        dip1,
        _,
        strike2,
        dip2,
        _,
        cos_rake1,
        sin_rake1,
        cos_rake2,
        sin_rake2,
        event_weights,
        weight_sum,
        _,
        _,
    ) = prepared.kernel_data
    original_slip1 = np.ascontiguousarray(
        cos_rake1[:, None] * strike1 + sin_rake1[:, None] * dip1
    )
    original_slip2 = np.ascontiguousarray(
        cos_rake2[:, None] * strike2 + sin_rake2[:, None] * dip2
    )
    cos_a1, sin_a1 = make_angle_trig(a1_values)
    cos_a2, sin_a2 = make_angle_trig(a2_values)
    cos_a3, sin_a3 = make_angle_trig(a3_values)
    values, parameters = _search_grid(
        a1_values,
        a2_values,
        a3_values,
        phi_values,
        cos_a1,
        sin_a1,
        cos_a2,
        sin_a2,
        cos_a3,
        sin_a3,
        original_slip1,
        original_slip2,
        perturbations[0],
        perturbations[1],
        event_weights,
        weight_sum,
        float(friction_mu),
        bool(allow_symmetry_dedup),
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
    a1_values,
    a2_values,
    a3_values,
    phi_values,
    prepared: PreparedCatalog,
    perturbations: tuple[np.ndarray, np.ndarray],
    friction_values: np.ndarray,
    *,
    allow_symmetry_dedup: bool = False,
):
    (
        _, _, strike1, dip1, _, strike2, dip2, _,
        cos_rake1, sin_rake1, cos_rake2, sin_rake2,
        event_weights, weight_sum, _, _,
    ) = prepared.kernel_data
    original_slip1 = np.ascontiguousarray(
        cos_rake1[:, None] * strike1 + sin_rake1[:, None] * dip1
    )
    original_slip2 = np.ascontiguousarray(
        cos_rake2[:, None] * strike2 + sin_rake2[:, None] * dip2
    )
    cos_a1, sin_a1 = make_angle_trig(a1_values)
    cos_a2, sin_a2 = make_angle_trig(a2_values)
    cos_a3, sin_a3 = make_angle_trig(a3_values)
    values, parameters = _search_grid_mu_grid(
        a1_values, a2_values, a3_values, phi_values,
        cos_a1, sin_a1, cos_a2, sin_a2, cos_a3, sin_a3,
        original_slip1, original_slip2,
        perturbations[0], perturbations[1],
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
    mode = str(SEARCH_MODE).strip().lower()
    best = None
    friction_values = np.ascontiguousarray(
        normalize_mu_grid(INVERSION_MU_GRID if mu_grid is None else mu_grid),
        dtype=np.float64,
    )
    if mode == "one_stage":
        candidates = _invert_grid_mu_grid(
            *full_search_grids(ONE_STAGE_A_STEP, ONE_STAGE_PHI_STEP),
            prepared,
            perturbations,
            friction_values,
            allow_symmetry_dedup=True,
        )
        for friction_mu, candidate in zip(friction_values, candidates):
            record = (*candidate, float(friction_mu), None)
            if best is None or record[4] > best[4]:
                best = record
    elif mode == "two_stage":
        coarse_candidates = _invert_grid_mu_grid(
            *full_search_grids(COARSE_A_STEP, COARSE_PHI_STEP),
            prepared,
            perturbations,
            friction_values,
            allow_symmetry_dedup=True,
        )
        for friction_mu, coarse in zip(friction_values, coarse_candidates):
            fine = _invert_grid(
                *refinement_grids(*coarse[:4]),
                prepared,
                perturbations,
                float(friction_mu),
                allow_symmetry_dedup=False,
            )
            chosen = coarse if coarse[4] > fine[4] else fine
            record = (*chosen, float(friction_mu), coarse)
            if best is None or record[4] > best[4]:
                best = record
    else:
        raise ValueError(
            f"Unknown SEARCH_MODE={SEARCH_MODE!r}; "
            "use 'one_stage' or 'two_stage'."
        )

    if best is None:
        raise RuntimeError("No SLIC-I candidate was evaluated.")

    a1, a2, a3, phi, objective, friction_mu, coarse = best
    result = finish_solution(
        a1,
        a2,
        a3,
        phi,
        friction_mu,
        0.0,
        objective,
        mode,
        METHOD_SPEC,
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
