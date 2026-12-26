"""Lightweight synthetic benchmark runner for quick verification.

Runs mk_fm, run_C, run_Instability, run_misfit, run_SLIC, and run_SLIC_I on
smaller catalogs generated in memory (~1-2 min with --preset quick):
  1. Single-plane selection accuracy by Phi (C, I, misfit).
  2. Paired five-method comparison (C, Instability, misfit, SLIC, SLIC-I).
  3. Assumed inversion friction sensitivity (mu_inv in INVERSION_MU_LEVELS
     applied to the mu_true = 0.6 catalog).

Usage:
  python run_lightweight_verification.py
  python run_lightweight_verification.py --preset standard
  python run_lightweight_verification.py --threads 8 --repeats 2
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a reduced-size synthetic benchmark comparing SLIC, SLIC-I, "
            "C, Instability, and misfit across stress regimes, pore pressures, "
            "noise levels, and assumed inversion friction coefficients."
        )
    )
    parser.add_argument(
        "--preset",
        choices=("quick", "standard"),
        default="quick",
        help=(
            "'quick' (~1-2 min on a multi-core CPU) runs 36 five-method cases "
            "+ 3 catalogs x 4 mu_inv; 'standard' (~8-10 min) doubles repeats "
            "and expands stress regimes, pore pressures, and noise levels."
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Numba thread count (0 = automatic 80%% of available CPU cores).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=0,
        help="Override number of repeats per scenario (0 = preset default).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=30,
        help="Number of focal mechanisms per synthetic inversion (default: 30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master random seed for catalog generation and sampling (default: config.RANDOM_SEED).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for CSV tables (default: output/lightweight_verification).",
    )
    return parser.parse_args()


def _configure_threads(requested: int) -> int:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["BLIS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    avail = max(1, int(avail))
    auto_threads = max(1, int(avail * 0.80))
    threads = auto_threads if requested <= 0 else max(1, min(requested, avail))
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    return threads


def _plane_selection_accuracy_true_stress(
    df, fields: dict, friction_mu: float = 0.6
) -> list[dict]:
    """Evaluate single-plane selection accuracy (C, I, misfit) under true stress."""
    import numpy as np
    import common

    rows = []
    scale = float(np.sqrt(1.0 + friction_mu * friction_mu))
    sigma_c = -friction_mu / scale
    tau_c = 1.0 / scale
    inv_denom = 1.0 / (friction_mu + scale)

    for (field_id, noise_deg), sub in df.groupby(["field_id", "noise_deg"]):
        sf = fields[int(field_id)]
        axes = common.build_principal_axes(sf.sigma1_az_pl, sf.sigma3_az_pl)
        tensor = common.stress_tensor_from_axes(axes, sf.Phi)

        n1 = common.strike_dip_to_normal_array(sub["s1"].to_numpy(), sub["d1"].to_numpy())
        n2 = common.strike_dip_to_normal_array(sub["s2"].to_numpy(), sub["d2"].to_numpy())
        sig1, tau1, sh1 = common.traction_components_array(n1, tensor)
        sig2, tau2, sh2 = common.traction_components_array(n2, tensor)

        truth = sub["true_plane_index"].to_numpy(int)
        tol = 1.0e-12

        def _score_accuracy(better1: np.ndarray, better2: np.ndarray) -> float:
            # Award 0.5 on exact ties so unswapped noise-free catalogs are unbiased.
            hit = np.where(
                better1,
                (truth == 1).astype(float),
                np.where(better2, (truth == 2).astype(float), 0.5),
            )
            return float(np.mean(hit))

        # C: smaller Euclidean distance to (sigma_c, tau_c) wins
        ds1 = (sig1 - sigma_c) ** 2 + (tau1 - tau_c) ** 2
        ds2 = (sig2 - sigma_c) ** 2 + (tau2 - tau_c) ** 2
        acc_c = _score_accuracy(ds1 + tol < ds2, ds2 + tol < ds1)

        # I: larger fault instability wins
        i1 = np.clip((tau1 - friction_mu * (sig1 - 1.0)) * inv_denom, 0.0, 1.0)
        i2 = np.clip((tau2 - friction_mu * (sig2 - 1.0)) * inv_denom, 0.0, 1.0)
        acc_i = _score_accuracy(i1 > i2 + tol, i2 > i1 + tol)

        # Misfit angle: larger cos(theta) using hanging-wall traction (-shear);
        # zero-shear planes have undefined slip direction so cos is set to 0.
        import mk_fm
        _, sl1 = mk_fm._strike_dip_rake_to_vectors_batch(
            sub["s1"].to_numpy(), sub["d1"].to_numpy(), sub["r1"].to_numpy()
        )
        _, sl2 = mk_fm._strike_dip_rake_to_vectors_batch(
            sub["s2"].to_numpy(), sub["d2"].to_numpy(), sub["r2"].to_numpy()
        )
        cos1 = np.divide(-np.sum(sh1 * sl1, axis=1), tau1, out=np.zeros_like(tau1), where=tau1 > 1e-12)
        cos2 = np.divide(-np.sum(sh2 * sl2, axis=1), tau2, out=np.zeros_like(tau2), where=tau2 > 1e-12)
        acc_m = _score_accuracy(cos1 > cos2 + tol, cos2 > cos1 + tol)

        rows.append(
            {
                "Phi_true": float(sf.Phi),
                "noise_deg": float(noise_deg),
                "acc_C": acc_c,
                "acc_I": acc_i,
                "acc_misfit": acc_m,
                "n_events": int(len(truth)),
            }
        )
    return rows


def _solve_methods_for_sample(
    prep,
    methods: list,
    inv_mu_levels: list[float],
    pair_seed: int,
    *,
    field_id: int,
    phi_true: float,
    pore_pressure: float,
    true_mu: float,
    noise_deg: float,
    sample_size: int,
    repeat_id: int,
) -> list[dict]:
    rows = []
    for inv_mu in inv_mu_levels:
        mu_val = float(inv_mu)
        for method in methods:
            pseed = pair_seed if method.key in {"SLIC", "SLIC-I"} else None
            res = method.solve_prepared(
                prep, perturbation_seed=pseed, mu_grid=[mu_val]
            )
            res.update(
                {
                    "method": method.key,
                    "field_id": int(field_id),
                    "Phi_true": float(phi_true),
                    "pore_pressure_norm": float(pore_pressure),
                    "friction_mu_true": float(true_mu),
                    "friction_mu_assumed": mu_val,
                    "noise_deg": float(noise_deg),
                    "sample_size": int(sample_size),
                    "repeat_id": int(repeat_id),
                }
            )
            rows.append(res)
    return rows


def main() -> None:
    args = _parse_args()
    n_threads = _configure_threads(args.threads)
    t_total = time.perf_counter()

    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    import numpy as np
    import pandas as pd
    import config as cfg
    from numba import set_num_threads
    import common
    import mk_fm

    set_num_threads(n_threads)
    seed = int(cfg.RANDOM_SEED if args.seed is None else args.seed)
    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else cfg.OUTPUT_DIR / "lightweight_verification"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.preset == "quick":
        repeats = args.repeats if args.repeats > 0 else 1
        core_pores = [0.0, 0.6]
        core_noises = [10.0, 30.0]
        mu_field_ids = [4, 5, 6]  # Strike-slip across Phi = 0.1, 0.5, 0.9
        mu_pores = [0.3]
        mu_noise = 20.0
        pool_per_group = 300
    else:
        repeats = args.repeats if args.repeats > 0 else 2
        core_pores = [0.0, 0.3, 0.6, 0.9]
        core_noises = [10.0, 20.0, 30.0]
        mu_field_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        mu_pores = [0.0, 0.6]
        mu_noise = 20.0
        pool_per_group = 500

    n_sample = int(args.sample_size)
    if n_sample < 1:
        raise ValueError("--sample-size must be at least 1.")
    pool_per_group = max(pool_per_group, n_sample)
    true_mu = float(cfg.FRICTION_MU_LEVELS[0])
    default_inv_mu = float(cfg.INVERSION_MU_DEFAULT)
    inv_mu_levels = [float(v) for v in cfg.INVERSION_MU_LEVELS]
    method_keys = ["C", "Instability", "misfit", "SLIC", "SLIC-I"]
    methods = common.get_methods(method_keys)
    fields = common.build_field_dict()

    print("=" * 72)
    print(f"SLIC Lightweight Synthetic Verification (preset={args.preset}, threads={n_threads}, seed={seed})")
    print(f"Methods: {method_keys} | sample_size={n_sample} | repeats={repeats}")
    print("=" * 72, flush=True)

    t0 = time.perf_counter()
    best_core = mk_fm.generate_best_catalog(
        fields,
        mu_levels=[true_mu],
        seed=seed,
        n_per_level=pool_per_group,
        pore_pressure_levels=core_pores,
    )
    noisy_core = mk_fm.generate_noisy_catalog(
        best_core, seed=seed, noise_levels=core_noises
    )

    best_eval = best_core.copy()
    best_eval["noise_deg"] = 0.0
    sel_rows = _plane_selection_accuracy_true_stress(best_eval, fields, friction_mu=default_inv_mu)
    sel_rows.extend(_plane_selection_accuracy_true_stress(noisy_core, fields, friction_mu=default_inv_mu))
    sel_df = pd.DataFrame(sel_rows)
    sel_summary = (
        sel_df.groupby(["noise_deg", "Phi_true"], as_index=False)[["acc_C", "acc_I", "acc_misfit"]]
        .mean()
    )
    sel_summary["C_minus_I_pp"] = 100.0 * (sel_summary["acc_C"] - sel_summary["acc_I"])
    sel_summary.to_csv(out_dir / "plane_selection_by_phi.csv", index=False)
    print(f"\n[1/3] Plane selection accuracy under true stress (generated in {time.perf_counter()-t0:.2f} s):")
    print(sel_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    t1 = time.perf_counter()
    rng = np.random.default_rng(seed + 100)
    ablation_rows = []
    case_idx = 0
    total_core = len(fields) * len(core_pores) * len(core_noises) * repeats
    for field_id in sorted(fields):
        for pp in core_pores:
            for noise in core_noises:
                sub = noisy_core[
                    (noisy_core["field_id"] == field_id)
                    & np.isclose(noisy_core["pore_pressure_norm"], pp)
                    & np.isclose(noisy_core["noise_deg"], noise)
                ]
                arr = common.extract_eq_input_array(sub)
                for rep in range(1, repeats + 1):
                    case_idx += 1
                    picks = rng.choice(arr.shape[0], size=n_sample, replace=False)
                    prep = common.prepare_data_from_array(arr[picks])
                    ablation_rows.extend(
                        _solve_methods_for_sample(
                            prep,
                            methods,
                            [default_inv_mu],
                            int(seed + 10000 + case_idx),
                            field_id=field_id,
                            phi_true=fields[field_id].Phi,
                            pore_pressure=pp,
                            true_mu=true_mu,
                            noise_deg=noise,
                            sample_size=n_sample,
                            repeat_id=rep,
                        )
                    )
        print(f"  Completed field {field_id}/{len(fields)} ({case_idx}/{total_core} cases)", flush=True)

    ab_df = common.compute_metrics_for_results(pd.DataFrame(ablation_rows), fields)
    ab_df.to_csv(out_dir / "ablation_five_methods.csv", index=False)

    ab_overall = (
        ab_df.groupby("method", as_index=False)
        .agg(
            mean_angle_deg=("spatial_rotation_angle_deg", "mean"),
            median_angle_deg=("spatial_rotation_angle_deg", "median"),
            mean_abs_Phi=("abs_Phi_error", "mean"),
            median_abs_Phi=("abs_Phi_error", "median"),
        )
    )
    ab_phi05 = (
        ab_df[np.isclose(ab_df["Phi_true"], 0.5)]
        .groupby("method", as_index=False)
        .agg(
            phi05_mean_angle_deg=("spatial_rotation_angle_deg", "mean"),
            phi05_mean_abs_Phi=("abs_Phi_error", "mean"),
        )
    )
    ab_summary = ab_overall.merge(ab_phi05, on="method")
    ab_summary.to_csv(out_dir / "ablation_summary.csv", index=False)
    print(f"\n[2/3] Paired five-method ablation ({total_core} cases x {len(methods)} methods in {time.perf_counter()-t1:.2f} s):")
    print(ab_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    t2 = time.perf_counter()
    mu_fields = {fid: fields[fid] for fid in mu_field_ids}
    best_mu = mk_fm.generate_best_catalog(
        mu_fields,
        mu_levels=[true_mu],
        seed=seed + 600,
        n_per_level=pool_per_group,
        pore_pressure_levels=mu_pores,
    )
    noisy_mu = mk_fm.generate_noisy_catalog(
        best_mu, seed=seed + 600, noise_levels=[mu_noise]
    )

    mu_methods = common.get_methods(["Instability", "C", "SLIC-I", "SLIC"])
    mu_rows = []
    mu_case_idx = 0
    for field_id in sorted(mu_fields):
        for pp in mu_pores:
            sub = noisy_mu[
                (noisy_mu["field_id"] == field_id)
                & np.isclose(noisy_mu["pore_pressure_norm"], pp)
            ]
            arr = common.extract_eq_input_array(sub)
            for rep in range(1, repeats + 1):
                mu_case_idx += 1
                picks = rng.choice(arr.shape[0], size=n_sample, replace=False)
                prep = common.prepare_data_from_array(arr[picks])
                mu_rows.extend(
                    _solve_methods_for_sample(
                        prep,
                        mu_methods,
                        inv_mu_levels,
                        int(seed + 50000 + mu_case_idx),
                        field_id=field_id,
                        phi_true=fields[field_id].Phi,
                        pore_pressure=pp,
                        true_mu=true_mu,
                        noise_deg=mu_noise,
                        sample_size=n_sample,
                        repeat_id=rep,
                    )
                )

    mu_df = common.compute_metrics_for_results(pd.DataFrame(mu_rows), fields)
    mu_df.to_csv(out_dir / "mu_sensitivity.csv", index=False)
    mu_summary = (
        mu_df.groupby(["friction_mu_assumed", "method"], as_index=False)
        .agg(
            mean_angle_deg=("spatial_rotation_angle_deg", "mean"),
            mean_abs_Phi=("abs_Phi_error", "mean"),
        )
    )
    mu_summary.to_csv(out_dir / "mu_sensitivity_summary.csv", index=False)
    print(
        f"\n[3/3] Assumed inversion friction sensitivity "
        f"({mu_case_idx} catalogs x {len(inv_mu_levels)} mu_inv x {len(mu_methods)} methods in {time.perf_counter()-t2:.2f} s):"
    )
    print(mu_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    print("\n" + "=" * 72)
    print(f"Verification complete in {time.perf_counter() - t_total:.2f} s.")
    print(f"CSV outputs saved to: {out_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
