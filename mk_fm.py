"""Generate synthetic focal-mechanism catalogs under Mohr-Coulomb reactivation.

For each reference stress model and pore pressure P (at mu = 0.6, S0 = 0.85):
  1. Sample candidate fault normals uniformly over the hemisphere.
  2. Keep planes satisfying tau >= S0 + mu * (sigma_n - P).
  3. Assign slip parallel to hanging-wall shear traction (Wallace-Bott).
  4. Apply independent uniform [-Delta, +Delta] perturbations to (strike, dip,
     rake) and randomize nodal-plane column order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg

from common import (
    StressField, build_field_dict,
    build_principal_axes,
    strike_dip_rake_to_vectors,
    strike_dip_to_normal_array,
    stress_tensor_from_axes,
    traction_components_array,
    vectors_to_sdr,
    write_excel,
)

def moment_tensor_from_plane_slip(n: np.ndarray, slip: np.ndarray) -> np.ndarray:
    n = n / np.linalg.norm(n)
    slip = slip / np.linalg.norm(slip)
    M = np.outer(slip, n) + np.outer(n, slip)
    M -= np.eye(3) * np.trace(M) / 3.0
    return M


def calc_mp(sigma_n: np.ndarray, tau: np.ndarray, pore_pressure: float, friction_mu: float) -> np.ndarray:
    """Mohr-Coulomb failure margin: tau - S0 - mu * (sigma_n - P)."""
    sigma_eff = sigma_n - pore_pressure
    return tau - cfg.COHESION_C - float(friction_mu) * sigma_eff


def build_mp_sampling_weights(mp_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mp_max = float(np.max(mp_vals))
    span = mp_max - float(cfg.MP_WEIGHT_REFERENCE_MIN)
    if span <= 0.0:
        base = np.ones_like(mp_vals)
    else:
        base = np.clip((mp_vals - float(cfg.MP_WEIGHT_REFERENCE_MIN)) / span, 0.0, 1.0)
    weighted = np.power(base, float(cfg.MP_WEIGHT_POWER))
    return base, weighted


def weighted_sample_without_replacement(weights: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    w = np.clip(weights, 0.0, None)
    if w.sum() <= 0.0:
        w = np.ones_like(w)
    p = w / w.sum()
    return rng.choice(w.size, size=min(k, w.size), replace=False, p=p)


def uniform_sample_without_replacement(n_total: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(n_total, size=min(k, n_total), replace=False)


def select_catalog_indices(mp_weighted: np.ndarray, k: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    scheme = str(cfg.SAMPLING_SCHEME).strip().lower()
    if scheme == "weighted":
        return weighted_sample_without_replacement(mp_weighted, k, rng), "weighted"
    if scheme == "uniform":
        return uniform_sample_without_replacement(mp_weighted.size, k, rng), "uniform"
    raise ValueError(f"Unsupported SAMPLING_SCHEME={cfg.SAMPLING_SCHEME!r}. Use 'weighted' or 'uniform'.")


def pt_axes_from_fault(n: np.ndarray, slip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = n / np.linalg.norm(n)
    slip = slip / np.linalg.norm(slip)
    t = slip + n
    p = slip - n
    t /= np.linalg.norm(t)
    p /= np.linalg.norm(p)
    return p, t


def candidate_variety_mask(normals: np.ndarray, slips: np.ndarray, mode: str) -> np.ndarray:
    if mode.lower() == "full":
        return np.ones(normals.shape[0], dtype=bool)

    mask = np.zeros(normals.shape[0], dtype=bool)
    for i in range(normals.shape[0]):
        p, _ = pt_axes_from_fault(normals[i], slips[i])
        mask[i] = p[2] <= 0.0
    return mask


def random_strike_dip_batch(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample plane normals uniformly over the configured hemisphere."""
    strike = rng.uniform(cfg.STRIKE_MIN, cfg.STRIKE_MAX, size=n)
    cos_dip = rng.uniform(
        np.cos(np.deg2rad(cfg.DIP_MAX)),
        np.cos(np.deg2rad(cfg.DIP_MIN)),
        size=n,
    )
    dip = np.rad2deg(np.arccos(cos_dip))
    return strike, dip


def generate_catalog_for_field(
    sf: StressField,
    pore_pressure: float,
    friction_mu: float,
    rng: np.random.Generator,
    n_per_level: int | None = None,
) -> list[dict]:
    target_n = int(cfg.N_FM_PER_LEVEL if n_per_level is None else n_per_level)
    axes_geo = build_principal_axes(sf.sigma1_az_pl, sf.sigma3_az_pl)
    stress_tensor = stress_tensor_from_axes(axes_geo, sf.Phi)

    target_pool = max(cfg.CANDIDATE_POOL_MIN, cfg.CANDIDATE_POOL_MULTIPLIER * target_n)

    pool_parts: dict[str, list[np.ndarray]] = {
        "n1": [], "slip1": [], "sigma_n": [], "tau": [], "Mp": [],
    }

    for _ in range(cfg.MAX_GENERATION_LOOPS):
        strike, dip = random_strike_dip_batch(rng, cfg.CATALOG_RANDOM_BATCH)
        normals = strike_dip_to_normal_array(strike, dip)
        sigma_n, tau, shear = traction_components_array(normals, stress_tensor)

        # Mohr-Coulomb failure margin (>= 0 means admissible for slip);
        # require tau > 1e-12 so the Wallace-Bott slip direction is well-defined.
        mp_vals = calc_mp(sigma_n, tau, pore_pressure, friction_mu)
        ok = (mp_vals >= 0.0) & (tau > 1.0e-12)
        if not np.any(ok):
            continue

        normals_ok = normals[ok]
        tau_ok = tau[ok]
        shear_ok = shear[ok]
        sigma_ok = sigma_n[ok]
        mp_ok = mp_vals[ok]
        slips_ok = -shear_ok / tau_ok[:, None]

        keep_variety = candidate_variety_mask(normals_ok, slips_ok, cfg.VARIETY_MODE)
        if not np.any(keep_variety):
            continue

        pool_parts["n1"].append(normals_ok[keep_variety])
        pool_parts["slip1"].append(slips_ok[keep_variety])
        pool_parts["sigma_n"].append(sigma_ok[keep_variety])
        pool_parts["tau"].append(tau_ok[keep_variety])
        pool_parts["Mp"].append(mp_ok[keep_variety])

        current = sum(x.shape[0] for x in pool_parts["sigma_n"])
        if current >= target_pool:
            break

    if not pool_parts["sigma_n"]:
        raise RuntimeError(f"Cannot build admissible fault pool for field={sf.field_id}, p={pore_pressure}, mu={friction_mu}.")

    pool = {k: np.concatenate(v, axis=0) for k, v in pool_parts.items()}
    n_pool = pool["sigma_n"].shape[0]
    if n_pool < target_n:
        raise RuntimeError(f"Admissible pool too small for field={sf.field_id}, p={pore_pressure}, mu={friction_mu}: got {n_pool}, need {target_n}.")

    mp_pref_p_linear, mp_pref_p_weighted = build_mp_sampling_weights(pool["Mp"])
    picks, sampling_scheme_used = select_catalog_indices(mp_pref_p_weighted, target_n, rng)

    rows: list[dict] = []
    for i_evt, idx in enumerate(picks, start=1):
        n1 = pool["n1"][idx]
        slip1 = pool["slip1"][idx]
        s1, d1, r1 = vectors_to_sdr(n1, slip1)
        s2, d2, r2 = vectors_to_sdr(slip1.copy(), n1.copy())

        rows.append({
            "field_id": sf.field_id,
            "regime": sf.regime,
            "Phi_true": sf.Phi,
            "pore_pressure_norm": float(pore_pressure),
            "event_index": int(i_evt),
            "noise_deg": 0.0,
            "noise_upper_bound_deg": 0.0,
            "noise_model": "none",
            "s1": s1, "d1": d1, "r1": r1,
            "s2": s2, "d2": d2, "r2": r2,
            "true_plane_index": 1,
            "true_plane_label": "Plane 1 (s1, d1, r1)",
            "true_s": s1, "true_d": d1, "true_r": r1,
            "sigma_n": float(pool["sigma_n"][idx]),
            "tau": float(pool["tau"][idx]),
            "mc_margin": float(pool["Mp"][idx]),
            "Mp": float(pool["Mp"][idx]),
            "Mp_pref_p_linear": float(mp_pref_p_linear[idx]),
            "Mp_pref_p_weighted": float(mp_pref_p_weighted[idx]),
            "Mp_weight_power": float(cfg.MP_WEIGHT_POWER),
            "sampling_scheme": str(sampling_scheme_used),
            "cohesion": float(cfg.COHESION_C),
            "friction_mu": float(friction_mu),
            "mechanism_uncertainty_deg": 0.0,
            "variety_mode": str(cfg.VARIETY_MODE),
            "catalog_size_target": int(target_n),
            "source_group": (
                "Vavrycuk2014_MC_failure_set_Mp_weighted"
                if sampling_scheme_used == "weighted"
                else "Vavrycuk2014_MC_failure_set_uniform"
            ),
        })
    return rows

def _strike_dip_rake_to_vectors_batch(
    strike_deg: np.ndarray, dip_deg: np.ndarray, rake_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    st = np.deg2rad(strike_deg)
    dp = np.deg2rad(dip_deg)
    rk = np.deg2rad(rake_deg)
    sin_st, cos_st = np.sin(st), np.cos(st)
    sin_dp, cos_dp = np.sin(dp), np.cos(dp)
    sin_rk, cos_rk = np.sin(rk), np.cos(rk)
    n = np.column_stack((-sin_dp * sin_st, sin_dp * cos_st, -cos_dp))
    s = np.column_stack((cos_st, sin_st, np.zeros_like(st)))
    d = np.column_stack((sin_st * cos_dp, -cos_st * cos_dp, -sin_dp))
    slip = cos_rk[:, None] * s + sin_rk[:, None] * d
    slip /= np.linalg.norm(slip, axis=1, keepdims=True)
    return n, slip


def _vectors_to_sdr_batch(
    n_in: np.ndarray, slip_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = n_in / np.linalg.norm(n_in, axis=1, keepdims=True)
    slip = slip_in / np.linalg.norm(slip_in, axis=1, keepdims=True)
    flip = n[:, 2] > 0.0
    n = np.where(flip[:, None], -n, n)
    slip = np.where(flip[:, None], -slip, slip)
    strike = (np.degrees(np.arctan2(-n[:, 0], n[:, 1])) + 360.0) % 360.0
    dip = np.degrees(np.arccos(np.clip(-n[:, 2], -1.0, 1.0)))
    st = np.deg2rad(strike)
    dp = np.deg2rad(dip)
    sin_st, cos_st = np.sin(st), np.cos(st)
    sin_dp, cos_dp = np.sin(dp), np.cos(dp)
    s_dot = slip[:, 0] * cos_st + slip[:, 1] * sin_st
    d_dot = (
        slip[:, 0] * (sin_st * cos_dp)
        - slip[:, 1] * (cos_st * cos_dp)
        - slip[:, 2] * sin_dp
    )
    rake = np.degrees(np.arctan2(d_dot, s_dot))
    rake = np.where(rake <= -180.0, rake + 360.0, rake)
    rake = np.where(rake > 180.0, rake - 360.0, rake)
    return strike, dip, rake


def _plane_slip_distance_batch(
    cand_n: np.ndarray,
    cand_slip: np.ndarray,
    ref_n: np.ndarray,
    ref_slip: np.ndarray,
) -> np.ndarray:
    dot_n = np.sum(cand_n * ref_n, axis=1)
    sign = np.where(dot_n >= 0.0, 1.0, -1.0)
    normal_angle = np.degrees(np.arccos(np.clip(sign * dot_n, -1.0, 1.0)))
    slip_angle = np.degrees(
        np.arccos(np.clip(sign * np.sum(cand_slip * ref_slip, axis=1), -1.0, 1.0))
    )
    return np.hypot(normal_angle, slip_angle)


def generate_best_catalog(
    fields: dict[int, StressField],
    mu_levels: list[float] | None = None,
    seed: int | None = None,
    n_per_level: int | None = None,
    pore_pressure_levels: list[float] | None = None,
) -> pd.DataFrame:
    target_mus = list(cfg.FRICTION_MU_LEVELS if mu_levels is None else mu_levels)
    target_pores = list(
        cfg.PORE_PRESSURE_LEVELS if pore_pressure_levels is None else pore_pressure_levels
    )
    rng = np.random.default_rng(cfg.RANDOM_SEED if seed is None else int(seed))
    rows: list[dict] = []
    for field_id in sorted(fields):
        sf = fields[field_id]
        for pore_pressure in target_pores:
            for friction_mu in target_mus:
                rows.extend(
                    generate_catalog_for_field(
                        sf, pore_pressure, friction_mu, rng, n_per_level=n_per_level
                    )
                )
    return pd.DataFrame(rows)


def generate_noisy_catalog(
    best_df: pd.DataFrame,
    seed: int | None = None,
    noise_levels: list[float] | None = None,
) -> pd.DataFrame:
    """Apply uniform SDR noise (dip clipped to [0, 90]) and random plane swapping."""
    target_noises = list(
        cfg.MECHANISM_NOISE_LEVELS_DEG if noise_levels is None else noise_levels
    )
    rng = np.random.default_rng(cfg.RANDOM_SEED if seed is None else int(seed))
    keep_cols = [
        "field_id", "regime", "Phi_true", "pore_pressure_norm", "event_index",
        "true_s", "true_d", "true_r",
        "sigma_n", "tau", "mc_margin", "Mp", "Mp_pref_p_linear", "Mp_pref_p_weighted", "Mp_weight_power",
        "sampling_scheme", "cohesion", "friction_mu", "variety_mode", "catalog_size_target", "source_group",
        "mechanism_uncertainty_deg",
    ]
    n_rows = len(best_df)
    ref_s = best_df["true_s"].to_numpy(dtype=np.float64)
    ref_d = best_df["true_d"].to_numpy(dtype=np.float64)
    ref_r = best_df["true_r"].to_numpy(dtype=np.float64)
    ref_n, ref_slip = _strike_dip_rake_to_vectors_batch(ref_s, ref_d, ref_r)
    base_df = best_df[keep_cols].reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    for noise_deg in target_noises:
        nd = float(noise_deg)
        delta = rng.uniform(-nd, nd, size=(n_rows, 3))
        sp = np.mod(ref_s + delta[:, 0], 360.0)
        dp = np.clip(ref_d + delta[:, 1], 0.0, 90.0)
        rp = np.mod(ref_r + delta[:, 2] + 180.0, 360.0) - 180.0

        n_true, slip_true = _strike_dip_rake_to_vectors_batch(sp, dp, rp)
        s_aux, d_aux, r_aux = _vectors_to_sdr_batch(slip_true, n_true)
        n_aux, slip_aux = _strike_dip_rake_to_vectors_batch(s_aux, d_aux, r_aux)

        dist_true = _plane_slip_distance_batch(n_true, slip_true, ref_n, ref_slip)
        dist_aux = _plane_slip_distance_batch(n_aux, slip_aux, ref_n, ref_slip)

        swap = rng.random(n_rows) < 0.5
        s1p = np.where(swap, s_aux, sp)
        d1p = np.where(swap, d_aux, dp)
        r1p = np.where(swap, r_aux, rp)
        s2p = np.where(swap, sp, s_aux)
        d2p = np.where(swap, dp, d_aux)
        r2p = np.where(swap, rp, r_aux)
        true_plane_index = np.where(swap, 2, 1).astype(np.int64)
        true_label = np.where(
            swap, "Plane 2 (s2, d2, r2)", "Plane 1 (s1, d1, r1)"
        )
        dist1 = np.where(swap, dist_aux, dist_true)
        dist2 = np.where(swap, dist_true, dist_aux)

        chunk = base_df.copy()
        chunk["noise_deg"] = nd
        chunk["noise_model"] = "independent_sdr_uniform"
        chunk["noise_upper_bound_deg"] = nd
        chunk["mechanism_uncertainty_deg"] = nd
        chunk["s1"] = s1p
        chunk["d1"] = d1p
        chunk["r1"] = r1p
        chunk["s2"] = s2p
        chunk["d2"] = d2p
        chunk["r2"] = r2p
        chunk["true_plane_index"] = true_plane_index
        chunk["true_plane_label"] = true_label
        chunk["dist_to_true_plane1_deg"] = dist1
        chunk["dist_to_true_plane2_deg"] = dist2
        frames.append(chunk)

    return pd.concat(frames, ignore_index=True)


def validate_generated_catalogs(
    best_df: pd.DataFrame,
    noisy_df: pd.DataFrame,
    expected_mu_levels: list[float] | None = None,
    expected_n_per_level: int | None = None,
    expected_pore_pressure_levels: list[float] | None = None,
    expected_noise_levels: list[float] | None = None,
) -> None:
    """Reject inconsistent noise labels before either catalog is written."""
    target_n = int(cfg.N_FM_PER_LEVEL if expected_n_per_level is None else expected_n_per_level)
    target_pores = list(
        cfg.PORE_PRESSURE_LEVELS if expected_pore_pressure_levels is None else expected_pore_pressure_levels
    )
    target_noises = list(
        cfg.MECHANISM_NOISE_LEVELS_DEG if expected_noise_levels is None else expected_noise_levels
    )
    required_best = {
        "field_id", "pore_pressure_norm", "friction_mu", "event_index",
        "noise_deg", "noise_upper_bound_deg", "noise_model",
        "mechanism_uncertainty_deg",
        "s1", "d1", "r1", "s2", "d2", "r2",
    }
    required_noisy = required_best | {"true_plane_index"}
    missing_best = sorted(required_best.difference(best_df.columns))
    missing_noisy = sorted(required_noisy.difference(noisy_df.columns))
    if missing_best or missing_noisy:
        raise RuntimeError(
            "Generated catalogs lack required columns: "
            f"best={missing_best}, noisy={missing_noisy}."
        )
    if best_df.empty or noisy_df.empty:
        raise RuntimeError("Generated catalogs must not be empty.")

    for column in (
        "noise_deg",
        "noise_upper_bound_deg",
        "mechanism_uncertainty_deg",
    ):
        values = pd.to_numeric(best_df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.all(np.isfinite(values)) or not np.allclose(
            values, 0.0, rtol=0.0, atol=1.0e-12
        ):
            raise RuntimeError(
                f"Noise-free catalog column {column!r} must contain only 0."
            )
    if set(best_df["noise_model"].astype(str).unique()) != {"none"}:
        raise RuntimeError(
            "Noise-free catalog must use noise_model='none'."
        )

    noisy_level = pd.to_numeric(
        noisy_df["noise_deg"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    noisy_bound = pd.to_numeric(
        noisy_df["noise_upper_bound_deg"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    noisy_uncertainty = pd.to_numeric(
        noisy_df["mechanism_uncertainty_deg"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    if not (
        np.all(np.isfinite(noisy_level))
        and np.all(np.isfinite(noisy_bound))
        and np.all(np.isfinite(noisy_uncertainty))
    ):
        raise RuntimeError("Noisy-catalog uncertainty columns must be finite.")
    if not np.allclose(
        noisy_level, noisy_bound, rtol=0.0, atol=1.0e-12
    ) or not np.allclose(
        noisy_level, noisy_uncertainty, rtol=0.0, atol=1.0e-12
    ):
        raise RuntimeError(
            "Each noisy mechanism must satisfy "
            "noise_deg == noise_upper_bound_deg == "
            "mechanism_uncertainty_deg."
        )
    expected_levels = np.asarray(
        [float(value) for value in target_noises],
        dtype=np.float64,
    )
    actual_levels = np.unique(noisy_level)
    if actual_levels.shape != expected_levels.shape or not np.allclose(
        actual_levels, expected_levels, rtol=0.0, atol=1.0e-12
    ):
        raise RuntimeError(
            "Noisy catalog levels do not match config.py: "
            f"expected={expected_levels.tolist()}, "
            f"actual={actual_levels.tolist()}."
        )
    if set(noisy_df["noise_model"].astype(str).unique()) != {
        "independent_sdr_uniform"
    }:
        raise RuntimeError(
            "Noisy catalog must use "
            "noise_model='independent_sdr_uniform'."
        )

    best_group_columns = [
        "field_id", "pore_pressure_norm", "friction_mu"
    ]
    noisy_group_columns = best_group_columns + ["noise_deg"]
    best_sizes = best_df.groupby(
        best_group_columns, observed=True
    ).size()
    noisy_sizes = noisy_df.groupby(
        noisy_group_columns, observed=True
    ).size()
    if best_sizes.empty or not np.all(
        best_sizes.to_numpy() == target_n
    ):
        raise RuntimeError(
            "Every noise-free field/P/mu group must contain exactly "
            f"{target_n} mechanisms."
        )
    if noisy_sizes.empty or not np.all(
        noisy_sizes.to_numpy() == target_n
    ):
        raise RuntimeError(
            "Every noisy field/P/mu/noise group must contain exactly "
            f"{target_n} mechanisms."
        )
    target_mus = cfg.FRICTION_MU_LEVELS if expected_mu_levels is None else expected_mu_levels
    expected_best_groups = (
        len(cfg.STRESS_FIELD_DEFS)
        * len(target_pores)
        * len(target_mus)
    )
    expected_noisy_groups = (
        expected_best_groups * len(target_noises)
    )
    if len(best_sizes) != expected_best_groups:
        raise RuntimeError(
            f"Expected {expected_best_groups} noise-free groups, "
            f"found {len(best_sizes)}."
        )
    if len(noisy_sizes) != expected_noisy_groups:
        raise RuntimeError(
            f"Expected {expected_noisy_groups} noisy groups, "
            f"found {len(noisy_sizes)}."
        )


def main() -> None:
    cfg.validate_config()
    cfg.CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    fields = build_field_dict()

    best_df = generate_best_catalog(fields)
    noisy_df = generate_noisy_catalog(best_df)
    validate_generated_catalogs(best_df, noisy_df)

    best_xlsx = cfg.INPUT_BEST_FM
    noisy_csv = cfg.INPUT_NOISY_FM
    best_tmp = best_xlsx.with_name(f"{best_xlsx.stem}.tmp{best_xlsx.suffix}")
    noisy_tmp = noisy_csv.with_name(f"{noisy_csv.stem}.tmp{noisy_csv.suffix}")
    noisy_csv.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_excel(best_df, best_tmp)
        noisy_df.to_csv(noisy_tmp, index=False)
        best_tmp.replace(best_xlsx)
        noisy_tmp.replace(noisy_csv)
    finally:
        for temporary in (best_tmp, noisy_tmp):
            if temporary.exists():
                temporary.unlink()
    print(f"Saved: {best_xlsx}")
    print(f"Saved: {noisy_csv}")

    from plot_figures import make_synthetic_catalog_figures
    make_synthetic_catalog_figures(best_df=best_df)
    print(f"Saved synthetic catalog figures in: {cfg.CATALOG_DIR}")

if __name__ == "__main__":
    main()
