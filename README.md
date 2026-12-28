# SLIC Synthetic Benchmarking

> Zhaoxuan Guan et al., *Robust Stress Likelihood Inversion Based on Coulomb Failure Criticality: Resolving Genuine Spatial Heterogeneity in Complex Tectonic Environments*

Includes synthetic focal-mechanism catalog generation, five-method stress-inversion benchmarks, and plotting scripts. Multi-core parallelism is enabled automatically at 80% of available CPU cores (respecting Linux `sched_getaffinity` limits when present).

## Requirements

- Python >= 3.10
- `numpy`, `pandas`, `numba`, `matplotlib`
- `openpyxl` (only required for `.xlsx` I/O in `mk_fm.py`, `run_benchmark.py`, and `plot_figures.py`; not required by `run_lightweight_verification.py`)

```bash
pip install numpy pandas numba matplotlib openpyxl
```

## Quick Verification (~1-2 min)

To verify the synthetic results on a desktop or laptop without generating full-scale catalogs, run:

```bash
python run_lightweight_verification.py
```

This uses the same catalog generator (`mk_fm.py`) and inversion modules (`run_C.py`, `run_Instability.py`, `run_misfit.py`, `run_SLIC.py`, `run_SLIC_I.py`) on smaller in-memory catalogs and writes CSV tables and 300-DPI PNG summary figures to `output/verification/`:

1. `plane_selection_by_phi.csv` & `verification_plane_selection.png`: single-plane selection accuracy (`C`, `I`, `misfit`) evaluated under the **true reference stress tensor**, grouped by noise level and reference stress ratio `Phi` (0.1, 0.5, 0.9). (By contrast, `Figure3` in `plot_figures.py` evaluates nodal-plane selection accuracy under each method's **inverted stress tensor**.)
2. `ablation_five_methods.csv`, `ablation_summary.csv`, & `verification_five_method_ablation.png`: paired five-method comparison (`C`, `Instability`, `misfit`, `SLIC`, `SLIC-I`) using identical event subsets and shared perturbation seeds for `SLIC` and `SLIC-I`.
3. `mu_sensitivity.csv`, `mu_sensitivity_summary.csv`, & `verification_mu_sensitivity.png`: sensitivity to assumed inversion friction (`mu_inv` = 0.2, 0.4, 0.6, 0.8) on the `mu_true` = 0.6 synthetic catalog.

Options:

```bash
python run_lightweight_verification.py --preset standard   # ~8-10 min; 2 repeats, expanded regimes/P/noise
python run_lightweight_verification.py --threads 8 --repeats 2 --sample-size 30
python run_lightweight_verification.py --no-plots          # skip PNG generation, CSV tables only
```

## Full Benchmark Reproduction

The full suite uses the `mu = 0.6` synthetic catalog across 9 reference stress fields (NF, SS, RF x `Phi` in {0.1, 0.5, 0.9}), 4 normalized pore pressures (`P` in {0.0, 0.3, 0.6, 0.9}), 10 noise levels (5-50 deg), 10 catalog sizes (10-100 events), and 100 repeats (360,000 inversions per `(method, mu_inv)` combination). All 5 methods (`C`, `Instability`, `misfit`, `SLIC`, `SLIC-I`) are evaluated at the default `mu_inv = 0.6`; `mu`-dependent methods are additionally evaluated at `mu_inv` in {0.2, 0.4, 0.8}.

Running the full suite on a multi-core server is strongly recommended: expect roughly 10-15 hours for the default `mu_inv = 0.6` benchmark and ~1.5-2.5 days for all four `mu_inv` levels on a 64-core server (scaling roughly inversely with core count). For smaller runs, reduce `N_REPEATS` or `INVERSION_MU_LEVELS` in `config.py`.

```bash
python mk_fm.py           # 1. generate noise-free & noisy catalogs (mu = 0.6) and catalog figures
python run_benchmark.py   # 2. run all 5 methods across INVERSION_MU_LEVELS (multi-core server recommended)
python plot_figures.py    # 3. generate benchmark comparison figures for each mu_inv
```

All outputs (catalogs, workbooks, and 600-DPI `.tif`/`.pdf`/`.eps` figures) are organized into subfolders under `output/` (`misfit` is `mu`-independent and run once):

- Catalogs (`mk_fm.py`): `output/catalogs/best_test_fm.xlsx`, `output/catalogs/noisy_test_fm.csv`, `output/catalogs/best_test_fm_p*_mu0p6.*` (Figures S1-S4)
- Benchmark workbooks (`run_benchmark.py`): `output/results/runtime_progress.log`, `output/results/test_<method>.xlsx` (`mu_inv = 0.6`), `output/results/test_<method>_mu0p*.xlsx` (`mu_inv = 0.2, 0.4, 0.8`)
- Benchmark figures (`plot_figures.py`): `output/figures/plane_selection_summary*.csv`, `output/figures/Figure3`-`Figure5.*`, `output/figures/FigureS5`-`FigureS8.*` (plus `_mu0p2`/`_mu0p4`/`_mu0p8` variants)
- Lightweight verification (`run_lightweight_verification.py`): `output/verification/*.csv` and `output/verification/verification_*.png`

All parameters (`STRESS_FIELD_DEFS`, `PORE_PRESSURE_LEVELS`, `INVERSION_MU_LEVELS`, `MECHANISM_NOISE_LEVELS_DEG`, `SAMPLE_SIZES`, `N_REPEATS`, `SEARCH_MODE`, `SKIP_EXISTING_RESULTS`, and `CPU_UTILIZATION_FRACTION`) are defined in `config.py`.

## File Layout

| File | Role |
| --- | --- |
| `config.py` | Central parameters, per-`mu_inv` output paths, and 80% CPU budget |
| `common.py` | NED/stress geometry, Kagan rotation angle, shared grid-search kernels, method registry |
| `mk_fm.py` | Mohr-Coulomb synthetic catalog generator (`mu = 0.6`, `S0 = 0.85`) |
| `run_SLIC.py` | SLIC mixture-likelihood inversion weighted by Coulomb failure criticality (`C`) |
| `run_SLIC_I.py` | SLIC variant replacing `C` with Vavrycuk (2014) fault instability (`I`) |
| `run_C.py` | Deterministic `C` plane-selection inversion |
| `run_Instability.py` | Deterministic fault-instability (`I`) inversion |
| `run_misfit.py` | Minimum slip-misfit-angle inversion |
| `run_benchmark.py` | Multi-process driver for the full synthetic suite |
| `run_lightweight_verification.py` | Reduced-size verification runner (~1-2 min) |
| `plot_figures.py` | Synthetic catalog figures and five-method benchmark figures per `mu_inv` |

## Conventions

- **Coordinates**: North-East-Down (NED); strike in `[0, 360)`, dip in `[0, 90]`, rake in `[-180, 180]` (degrees).
- **Stress tensor**: compression positive, normalized to `S1 = 1`, `S2 = 2*Phi - 1`, `S3 = -1`.
- **Orientation search domain**: Euler angles `a1 in [0, 360)`, `a2 in [0, 90]`, `a3 in [0, 180)`.
- **Focal-mechanism noise**: independent uniform perturbations in `[-Delta, +Delta]` applied to strike (wrapped modulo 360 deg), dip (clipped to `[0, 90]` deg), and rake (wrapped to `[-180, 180]` deg) of the true fault plane, with the orthogonal auxiliary plane recomputed and nodal-plane column order randomized with probability 0.5.
- **Direction error**: minimum 3D Kagan rotation angle between recovered and reference principal stress tensors. For axially symmetric boundary estimates (`Phi = 0` or `Phi = 1`), where the two axes perpendicular to the unique principal axis are defined only up to an arbitrary rotation `gamma` in `[0, 180)` deg, the direction error is evaluated as the uniform expectation of the Kagan angle over `gamma` in `[0, 180)` deg (strictly invariant to arbitrary degenerate-plane rotation and avoiding artificial boundary-collapse rewards against triaxial reference fields).