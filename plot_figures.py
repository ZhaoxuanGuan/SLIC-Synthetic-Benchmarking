"""Plot synthetic focal-mechanism catalogs and five-method benchmark figures."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib import colormaps
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    TwoSlopeNorm,
)
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

import config as cfg
from common import (
    PLOT_FIELD_IDS,
    PLOT_ROW_LABELS,
    azpl_to_vec,
    stress_tensor_from_axes,
    strike_dip_to_normal_array,
)

_BEACHBALL_CACHE: dict[tuple[int, int, int], np.ndarray] = {}

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

def _save_figure(
    fig: Figure,
    output_path: Path,
    *,
    dpi: int = 600,
    bbox_inches: str = "tight",
    facecolor: str = "white",
    pad_inches: float | None = None,
) -> tuple[Path, Path, Path]:
    """Save a figure as 600-DPI TIFF, PDF, and EPS."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".png", ".tif", ".tiff", ".pdf", ".eps"}:
        tif_path = path.with_suffix(".tif")
        pdf_path = path.with_suffix(".pdf")
        eps_path = path.with_suffix(".eps")
    else:
        tif_path = path.parent / f"{path.name}.tif"
        pdf_path = path.parent / f"{path.name}.pdf"
        eps_path = path.parent / f"{path.name}.eps"
    options = {
        "bbox_inches": bbox_inches,
        "facecolor": facecolor,
        "dpi": dpi,
    }
    if pad_inches is not None:
        options["pad_inches"] = pad_inches
    fig.savefig(tif_path, format="tiff", **options)
    fig.savefig(pdf_path, format="pdf", **options)
    fig.savefig(eps_path, format="eps", **options)
    return tif_path, pdf_path, eps_path


# -----------------------------------------------------------------------------
# Synthetic catalog figures (called by mk_fm.py and main())
# -----------------------------------------------------------------------------
def _synthetic_panel_cmap(cmap_name: str):
    if cmap_name in {"TruncatedPlasmaR", "SoftPlasmaR"}:
        lower = float(np.clip(cfg.SYNTH_PLASMA_R_MIN, 0.0, 1.0))
        upper = float(np.clip(cfg.SYNTH_PLASMA_R_MAX, lower, 1.0))
        white_mix = float(np.clip(cfg.SYNTH_PLASMA_R_WHITE_MIX, 0.0, 1.0))
        colors = np.asarray(
            colormaps["plasma_r"](np.linspace(lower, upper, 256)),
            dtype=np.float64,
        )
        colors[:, :3] = (1.0 - white_mix) * colors[:, :3] + white_mix
        return LinearSegmentedColormap.from_list(cmap_name, colors, N=256)
    if cmap_name != "NatureCoulomb":
        return plt.get_cmap(cmap_name).copy()
    return LinearSegmentedColormap.from_list(
        "NatureCoulomb",
        ["#153B5C", "#4E819A", "#B7D2D4", "#F7F4EE", "#E7B77D", "#C8784B", "#9B2E2E"],
        N=256,
    )


def make_beachball_image_from_sdr(
    synth, strike: float, dip: float, rake: float
) -> np.ndarray:
    key = (int(strike * 100), int(dip * 100), int(rake * 100))
    if key in _BEACHBALL_CACHE:
        return _BEACHBALL_CACHE[key]
    normal, slip = synth.strike_dip_rake_to_vectors(strike, dip, rake)
    tensor = synth.moment_tensor_from_plane_slip(normal, slip)
    xy = np.linspace(-1.0, 1.0, cfg.SYNTH_BEACHBALL_PIXELS)
    xx, yy = np.meshgrid(xy, xy)
    radius_squared = xx ** 2 + yy ** 2
    inside = radius_squared <= 1.0
    image = np.full((cfg.SYNTH_BEACHBALL_PIXELS, cfg.SYNTH_BEACHBALL_PIXELS), np.nan)
    zz = np.zeros_like(xx)
    zz[inside] = -np.sqrt(np.clip(1.0 - radius_squared[inside], 0.0, 1.0))
    directions = np.stack([yy, xx, zz], axis=-1)
    lengths = np.linalg.norm(directions, axis=-1, keepdims=True)
    valid = inside & (lengths[..., 0] > 0.0)
    directions[valid] /= lengths[valid]
    amplitude = np.einsum("...i,ij,...j->...", directions, tensor, directions)
    image[inside] = np.where(amplitude[inside] >= 0.0, 0.0, 1.0)
    ring = np.abs(np.sqrt(radius_squared) - 1.0) < (1.6 / cfg.SYNTH_BEACHBALL_PIXELS)
    image[ring] = 0.5
    _BEACHBALL_CACHE[key] = image
    return image


def plot_beachball_xy(synth, ax, strike: float, dip: float, rake: float) -> None:
    image = make_beachball_image_from_sdr(synth, strike, dip, rake)
    beachball_cmap = ListedColormap(
        [
            cfg.SYNTH_BEACHBALL_COMPRESSIVE_COLOR,
            cfg.SYNTH_BEACHBALL_OUTLINE_COLOR,
            cfg.SYNTH_BEACHBALL_DILATATIONAL_COLOR,
        ],
        name="SoftBeachball",
    )
    beachball_cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    beachball_norm = BoundaryNorm([-0.25, 0.25, 0.75, 1.25], beachball_cmap.N)
    offset = OffsetImage(
        image,
        cmap=beachball_cmap,
        norm=beachball_norm,
        zoom=cfg.SYNTH_BEACHBALL_ZOOM,
        interpolation=cfg.SYNTH_BEACHBALL_INTERPOLATION,
        resample=True,
    )
    artist = AnnotationBbox(
        offset, (strike, dip), frameon=False, pad=0.0, box_alignment=(0.5, 0.5)
    )
    artist.set_alpha(cfg.SYNTH_BEACHBALL_ALPHA)
    ax.add_artist(artist)


def _synthetic_mp_map(synth, field, pore_pressure: float, friction_mu: float):
    axes = synth.build_principal_axes(field.sigma1_az_pl, field.sigma3_az_pl)
    stress_tensor = synth.stress_tensor_from_axes(axes, field.Phi)
    strike_edges = np.arange(0.0, 360.0 + cfg.SYNTH_STRIKE_GRID_STEP, cfg.SYNTH_STRIKE_GRID_STEP)
    dip_edges = np.arange(0.0, 90.0 + cfg.SYNTH_DIP_GRID_STEP, cfg.SYNTH_DIP_GRID_STEP)
    strike_centers = 0.5 * (strike_edges[:-1] + strike_edges[1:])
    dip_centers = 0.5 * (dip_edges[:-1] + dip_edges[1:])
    strikes, dips = np.meshgrid(strike_centers, dip_centers)
    normals = synth.strike_dip_to_normal_array(strikes.ravel(), dips.ravel())
    sigma_n, tau, _ = synth.traction_components_array(normals, stress_tensor)
    values = synth.calc_mp(sigma_n, tau, pore_pressure, friction_mu).reshape(dips.shape)
    return strike_edges, dip_edges, values


def _select_synthetic_rows(
    rows: pd.DataFrame, field_id: int, pressure: float, mu: float
) -> pd.DataFrame:
    if len(rows) <= cfg.SYNTH_PLOT_MAX_FM_PER_PANEL:
        return rows
    seed = cfg.RANDOM_SEED + field_id * 1000 + int(round(pressure * 100)) + int(round(mu * 1000))
    indices = np.random.default_rng(seed).choice(
        rows.index.to_numpy(), size=cfg.SYNTH_PLOT_MAX_FM_PER_PANEL, replace=False
    )
    return rows.loc[np.sort(indices)].copy()


def _level_label(value: float) -> str:
    return f"{float(value):.1f}".replace(".", "p")


def plot_synthetic_level(
    synth,
    best_df,
    fields,
    pressure,
    mu,
    map_cache,
    norm,
    cmap_name: str | None = None,
    filename_suffix: str = "",
    output_dir: Path | None = None,
):
    fig, axes = plt.subplots(
        3, 3, figsize=cfg.SYNTH_FIGSIZE, dpi=cfg.SYNTH_FIG_DPI, facecolor=cfg.SYNTH_FIG_BG
    )
    cmap = _synthetic_panel_cmap(cmap_name or cfg.SYNTH_PANEL_CMAP)
    cmap.set_bad(cfg.SYNTH_MASKED_COLOR)
    last_mesh = None
    for row_index, field_ids in enumerate(PLOT_FIELD_IDS):
        for col_index, field_id in enumerate(field_ids):
            ax = axes[row_index, col_index]
            field = fields[field_id]
            rows = best_df[
                (best_df["field_id"] == field_id)
                & np.isclose(best_df["pore_pressure_norm"], pressure)
                & np.isclose(best_df["friction_mu"], mu)
            ].sort_values("event_index")
            rows = _select_synthetic_rows(rows, field_id, pressure, mu)
            strike_edges, dip_edges, values = map_cache[(field_id, float(pressure), float(mu))]
            last_mesh = ax.pcolormesh(
                strike_edges, dip_edges, values, cmap=cmap, norm=norm,
                shading="flat", antialiased=True,
            )
            ax.set(xlim=(0, 360), ylim=(0, 90), facecolor=cfg.SYNTH_FIG_BG)
            ax.set_box_aspect(cfg.SYNTH_PANEL_BOX_ASPECT)
            ax.set_xticks(cfg.SYNTH_X_TICKS)
            ax.set_yticks(cfg.SYNTH_Y_TICKS)
            ax.tick_params(
                labelsize=cfg.SYNTH_FONT_SIZE_TICKS,
                colors=cfg.SYNTH_AXIS_COLOR,
                width=cfg.SYNTH_SPINE_WIDTH,
            )
            for spine in ax.spines.values():
                spine.set_color(cfg.SYNTH_SPINE_COLOR)
                spine.set_linewidth(cfg.SYNTH_SPINE_WIDTH)
            if row_index == 2:
                ax.set_xlabel("Strike (°)", fontsize=cfg.SYNTH_FONT_SIZE_AXIS)
            else:
                ax.set_xticklabels([])
            if col_index == 0:
                ax.text(
                    -0.40, 0.5, PLOT_ROW_LABELS[row_index], rotation=90,
                    va="center", ha="center", transform=ax.transAxes,
                    fontsize=cfg.SYNTH_FONT_SIZE_ROW_LABEL,
                )
            else:
                ax.set_yticklabels([])
            if row_index == 0:
                ax.text(
                    0.5, cfg.SYNTH_COLUMN_PHI_LABEL_Y, f"Φ = {field.Phi:.1f}",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=cfg.SYNTH_FONT_SIZE_COLUMN_LABEL,
                )
            for row in rows.itertuples(index=False):
                plot_beachball_xy(synth, ax, float(row.s1), float(row.d1), float(row.r1))
            ax.xaxis.label.set_color(cfg.SYNTH_AXIS_COLOR)
            ax.yaxis.label.set_color(cfg.SYNTH_AXIS_COLOR)
            for label in ax.texts:
                label.set_color(cfg.SYNTH_AXIS_COLOR)
    fig.text(
        0.080, 0.50, "Dip (°)", rotation=90, va="center", ha="center",
        fontsize=cfg.SYNTH_FONT_SIZE_AXIS, color=cfg.SYNTH_AXIS_COLOR,
    )
    color_ax = fig.add_axes([0.90, 0.18, 0.022, 0.68])
    tick_positions = norm.inverse(np.linspace(0.0, 1.0, 7))
    colorbar = fig.colorbar(last_mesh, cax=color_ax, ticks=tick_positions)
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    colorbar.ax.tick_params(
        labelsize=cfg.SYNTH_FONT_SIZE_COLORBAR_TICKS,
        colors=cfg.SYNTH_AXIS_COLOR,
        width=cfg.SYNTH_SPINE_WIDTH,
    )
    colorbar.outline.set_edgecolor(cfg.SYNTH_SPINE_COLOR)
    colorbar.outline.set_linewidth(cfg.SYNTH_SPINE_WIDTH)
    colorbar.ax.set_title(
        cfg.SYNTH_COLORBAR_TITLE,
        fontsize=cfg.SYNTH_FONT_SIZE_COLORBAR_TITLE,
        color=cfg.SYNTH_AXIS_COLOR,
        pad=cfg.SYNTH_COLORBAR_TITLE_PAD,
    )
    fig.subplots_adjust(
        left=cfg.SYNTH_SUBPLOT_LEFT, right=cfg.SYNTH_SUBPLOT_RIGHT,
        bottom=cfg.SYNTH_SUBPLOT_BOTTOM, top=cfg.SYNTH_SUBPLOT_TOP,
        wspace=cfg.SYNTH_SUBPLOT_WSPACE, hspace=cfg.SYNTH_SUBPLOT_HSPACE,
    )
    stem = f"best_test_fm_p{_level_label(pressure)}_mu{_level_label(mu)}{filename_suffix}"
    save_dir = output_dir or cfg.CATALOG_DIR
    tif_path, _pdf_path, eps_path = _save_figure(
        fig, save_dir / f"{stem}.tif", dpi=600, facecolor=cfg.SYNTH_FIG_BG
    )
    plt.close(fig)
    return tif_path, eps_path


def make_synthetic_catalog_figures(best_df: pd.DataFrame | None = None) -> None:
    """Plot strike-dip Mohr-Coulomb margin maps with subsampled beachballs."""
    import mk_fm as synth

    if best_df is None:
        if not cfg.INPUT_BEST_FM.exists():
            print(f"Skip synthetic figures; missing: {cfg.INPUT_BEST_FM}")
            return
        best_df = pd.read_excel(cfg.INPUT_BEST_FM)
    if "friction_mu" not in best_df.columns:
        best_df = best_df.copy()
        best_df["friction_mu"] = float(cfg.FRICTION_MU_LEVELS[0])
    fields = synth.build_field_dict()
    cache, values = {}, []
    for field_id, field in fields.items():
        for pressure in cfg.PORE_PRESSURE_LEVELS:
            for mu in cfg.FRICTION_MU_LEVELS:
                item = _synthetic_mp_map(synth, field, float(pressure), float(mu))
                cache[(field_id, float(pressure), float(mu))] = item
                finite = item[2][np.isfinite(item[2])]
                if finite.size:
                    values.append(finite)
    merged = np.concatenate(values) if values else np.array([-1.0, 1.0])
    vmin, vmax = np.nanpercentile(merged, [5.0, 95.0])
    vmax = float(vmax if vmax > vmin else vmin + 1.0)
    norm = (
        TwoSlopeNorm(vmin=float(vmin), vcenter=0.0, vmax=vmax)
        if vmin < 0.0 < vmax
        else Normalize(vmin=float(vmin), vmax=vmax)
    )
    for pressure in cfg.PORE_PRESSURE_LEVELS:
        for mu in cfg.FRICTION_MU_LEVELS:
            plot_synthetic_level(synth, best_df, fields, pressure, float(mu), cache, norm)


# -----------------------------------------------------------------------------
# Benchmark summary configuration and per-mu routing
# -----------------------------------------------------------------------------
OUTPUT_DIR = cfg.SUMMARY_FIGURE_DIR
METHOD_ORDER = list(cfg.PLOT_METHOD_ORDER)
REFERENCE_METHOD = "SLIC" if "SLIC" in METHOD_ORDER else METHOD_ORDER[0]
DIFF_METHOD_ORDER = [key for key in METHOD_ORDER if key != REFERENCE_METHOD]
ACTIVE_FRICTION_MU = float(cfg.INVERSION_MU_DEFAULT)
ACTIVE_NOISY_CATALOG = cfg.INPUT_NOISY_FM

PLANE_SELECTION_CACHE_VERSION = 8
PLANE_SELECTION_METHODS = ["C", "Instability", "misfit"]

FIG_PLANE_SELECTION = OUTPUT_DIR / "Figure3.png"
FIG_SLIC_COMPACT_HEATMAPS = OUTPUT_DIR / "Figure4.png"
FIG_HERO_PROFILES = OUTPUT_DIR / "Figure5.png"
FIG_SLIC_PORE_HEATMAPS = {
    pressure: OUTPUT_DIR / f"FigureS{5 + index}.png"
    for index, pressure in enumerate(cfg.PORE_PRESSURE_LEVELS)
}
PLANE_SELECTION_SUMMARY = OUTPUT_DIR / "plane_selection_summary.csv"
FIG_SLIC_RANK_ANGLE = OUTPUT_DIR / "supp_SLIC_rank_stress_direction.png"
FIG_SLIC_RANK_PHI = OUTPUT_DIR / "supp_SLIC_rank_Phi.png"
FIG_MIN_SAMPLE = OUTPUT_DIR / "supp_minimum_sample_size_for_joint_success.png"
FIG_ERROR_DECOMPOSITION = OUTPUT_DIR / "supp_error_decomposition.png"
LEGACY_FIG_ANGLE_DIFF = OUTPUT_DIR / "supp_angle_error_diff_mean_over_p.png"
LEGACY_FIG_PHI_DIFF = OUTPUT_DIR / "supp_phi_error_diff_mean_over_p.png"
LEGACY_ANGLE_PP_FIGS = {
    pp: OUTPUT_DIR / f"supp_angle_error_diff_P{pp:g}.png"
    for pp in cfg.PORE_PRESSURE_LEVELS
}
LEGACY_PHI_PP_FIGS = {
    pp: OUTPUT_DIR / f"supp_phi_error_diff_P{pp:g}.png"
    for pp in cfg.PORE_PRESSURE_LEVELS
}

METHOD_PATHS = {
    key: cfg.result_workbook_path(key, ACTIVE_FRICTION_MU)
    for key in METHOD_ORDER
}
METHOD_SHORT = {
    key: (
        "Failure criticality" if key == "C"
        else "Misfit" if key == "misfit"
        else key
    )
    for key in METHOD_ORDER
}
METHOD_COLORS = dict(cfg.PLOT_METHOD_COLORS)
FIGURE5_METHOD_COLORS = {
    "C": "#3B0F70",
    "SLIC": "#CC4778",
    "SLIC-I": "#2878B5",
    "Instability": "#F89441",
    "misfit": "#4DAF4A",
}
PORE_PRESSURE_LEVELS = list(cfg.PORE_PRESSURE_LEVELS)
PORE_MARKERS = dict(cfg.PLOT_PORE_MARKERS)
NOISE_LEVELS = [float(x) for x in cfg.NOISE_LEVELS_PERCENT]
SAMPLE_SIZES = list(cfg.SAMPLE_SIZES)
ANGLE_SUCCESS_THRESHOLD_DEG = cfg.ANGLE_SUCCESS_THRESHOLD_DEG
PHI_SUCCESS_THRESHOLD = cfg.PHI_SUCCESS_THRESHOLD
FIG_DPI = cfg.SUMMARY_FIG_DPI
SPINE_COLOR = cfg.SUMMARY_SPINE_COLOR
HEATMAP_FIGSIZE = cfg.SUMMARY_HEATMAP_FIGSIZE
HEATMAP_LABEL_SIZE = cfg.SUMMARY_HEATMAP_LABEL_SIZE
HEATMAP_TICK_SIZE = cfg.SUMMARY_HEATMAP_TICK_SIZE
HEATMAP_ANNOT_SIZE = cfg.SUMMARY_HEATMAP_ANNOT_SIZE
HEATMAP_CBAR_LABEL_SIZE = cfg.SUMMARY_HEATMAP_CBAR_LABEL_SIZE
HEATMAP_CBAR_TICK_SIZE = cfg.SUMMARY_HEATMAP_CBAR_TICK_SIZE
HEATMAP_PANEL_LABEL_SIZE = cfg.SUMMARY_HEATMAP_PANEL_LABEL_SIZE
HEATMAP_PANEL_LABEL_WEIGHT = cfg.SUMMARY_HEATMAP_PANEL_LABEL_WEIGHT
FIG6_FIGSIZE = cfg.SUMMARY_FIG6_FIGSIZE
AXIS_LABEL_SIZE = cfg.SUMMARY_AXIS_LABEL_SIZE
TICK_SIZE = cfg.SUMMARY_TICK_SIZE
LEGEND_SIZE = cfg.SUMMARY_LEGEND_SIZE
LINE_WIDTH = cfg.SUMMARY_LINE_WIDTH
JOINT_SUCCESS_TARGET = cfg.SUMMARY_JOINT_SUCCESS_TARGET
REPRESENTATIVE_SAMPLE_SIZES = list(cfg.SUMMARY_REPRESENTATIVE_SAMPLE_SIZES)
ANGLE_HEATMAP_CMAP = cfg.ANGLE_HEATMAP_CMAP
PHI_HEATMAP_CMAP = cfg.PHI_HEATMAP_CMAP
GENERATE_SELECTION_DIFFERENCE_FIGURES = cfg.PLOT_GENERATE_SELECTION_DIFFERENCE_FIGURES

_xlsx_cache: Dict[Tuple[str, str], pd.DataFrame] = {}

SLIC_DIFFERENCE_CMAP = LinearSegmentedColormap.from_list(
    "SLICDifference",
    [
        (0.00, "#244B74"),
        (0.28, "#78ACCB"),
        (0.47, "#E8F2F7"),
        (0.50, "#FFFFFF"),
        (0.53, "#F9ECE8"),
        (0.72, "#D98472"),
        (1.00, "#8E3033"),
    ],
    N=256,
)


def configure_for_mu(inversion_mu: float) -> None:
    """Route figure outputs and result workbooks to a specific assumed inversion mu."""
    global ACTIVE_FRICTION_MU, ACTIVE_NOISY_CATALOG, OUTPUT_DIR
    global FIG_PLANE_SELECTION, FIG_SLIC_COMPACT_HEATMAPS, FIG_HERO_PROFILES
    global FIG_SLIC_PORE_HEATMAPS, PLANE_SELECTION_SUMMARY, METHOD_PATHS
    global FIG_SLIC_RANK_ANGLE, FIG_SLIC_RANK_PHI, FIG_MIN_SAMPLE, FIG_ERROR_DECOMPOSITION
    global LEGACY_FIG_ANGLE_DIFF, LEGACY_FIG_PHI_DIFF, LEGACY_ANGLE_PP_FIGS, LEGACY_PHI_PP_FIGS

    ACTIVE_FRICTION_MU = float(inversion_mu)
    ACTIVE_NOISY_CATALOG = cfg.INPUT_NOISY_FM
    OUTPUT_DIR = cfg.summary_figure_dir(ACTIVE_FRICTION_MU)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sfx = cfg.mu_suffix(ACTIVE_FRICTION_MU)
    METHOD_PATHS = {
        key: cfg.result_workbook_path(key, ACTIVE_FRICTION_MU)
        for key in METHOD_ORDER
    }
    PLANE_SELECTION_SUMMARY = OUTPUT_DIR / f"plane_selection_summary{sfx}.csv"
    FIG_PLANE_SELECTION = OUTPUT_DIR / f"Figure3{sfx}.png"
    FIG_SLIC_COMPACT_HEATMAPS = OUTPUT_DIR / f"Figure4{sfx}.png"
    FIG_HERO_PROFILES = OUTPUT_DIR / f"Figure5{sfx}.png"
    FIG_SLIC_PORE_HEATMAPS = {
        pressure: OUTPUT_DIR / f"FigureS{5 + index}{sfx}.png"
        for index, pressure in enumerate(cfg.PORE_PRESSURE_LEVELS)
    }
    FIG_SLIC_RANK_ANGLE = OUTPUT_DIR / f"supp_SLIC_rank_stress_direction{sfx}.png"
    FIG_SLIC_RANK_PHI = OUTPUT_DIR / f"supp_SLIC_rank_Phi{sfx}.png"
    FIG_MIN_SAMPLE = OUTPUT_DIR / f"supp_minimum_sample_size_for_joint_success{sfx}.png"
    FIG_ERROR_DECOMPOSITION = OUTPUT_DIR / f"supp_error_decomposition{sfx}.png"
    LEGACY_FIG_ANGLE_DIFF = OUTPUT_DIR / f"supp_angle_error_diff_mean_over_p{sfx}.png"
    LEGACY_FIG_PHI_DIFF = OUTPUT_DIR / f"supp_phi_error_diff_mean_over_p{sfx}.png"
    LEGACY_ANGLE_PP_FIGS = {
        pp: OUTPUT_DIR / f"supp_angle_error_diff_P{pp:g}{sfx}.png"
        for pp in cfg.PORE_PRESSURE_LEVELS
    }
    LEGACY_PHI_PP_FIGS = {
        pp: OUTPUT_DIR / f"supp_phi_error_diff_P{pp:g}{sfx}.png"
        for pp in cfg.PORE_PRESSURE_LEVELS
    }
    _xlsx_cache.clear()


def _match_float_levels(series: pd.Series, allowed: list[float]) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    mask = np.zeros(values.size, dtype=bool)
    for target in allowed:
        mask |= np.isclose(values, float(target))
    return mask


def _saved_stem_label(path: Path) -> str:
    return f"{path.with_suffix('')}.{{tif,pdf,eps}}"


def resolve_cmap(cmap_name: str, fallback: str):
    if cmap_name == "SLICDifference":
        return SLIC_DIFFERENCE_CMAP
    try:
        colormaps[cmap_name]
        return cmap_name
    except Exception:
        return fallback


def load_sheet(method_key: str, sheet_name: str) -> pd.DataFrame:
    key = (method_key, sheet_name)
    if key in _xlsx_cache:
        return _xlsx_cache[key].copy()
    path = METHOD_PATHS[method_key]
    detail_csv = path.with_name(f"{path.stem}_detailed.csv")
    if sheet_name == "detailed_results" and detail_csv.exists():
        df = pd.read_csv(detail_csv)
    else:
        if not path.exists():
            raise FileNotFoundError(f"Missing result workbook: {path}")
        df = pd.read_excel(path, sheet_name=sheet_name)
    if "noise_percent" not in df.columns and "noise_deg" in df.columns:
        df = df.rename(columns={"noise_deg": "noise_percent"})
    if "noise_percent" in df.columns:
        df = df.loc[_match_float_levels(df["noise_percent"], NOISE_LEVELS)].copy()
    _xlsx_cache[key] = df
    return df.copy()


def load_repeat_counts(method_key: str) -> pd.DataFrame:
    """Return completed repeat counts for every benchmark case."""
    key = (method_key, "_repeat_counts")
    if key in _xlsx_cache:
        return _xlsx_cache[key].copy()

    if cfg.PLOT_USE_CONFIGURED_REPEAT_COUNT:
        cases = load_sheet(method_key, "mean_by_case")
        case_columns = [
            "field_id", "pore_pressure_norm", "friction_mu_true",
            "noise_percent", "sample_size",
        ]
        counts = cases[case_columns].copy()
        counts["repeat_count"] = int(cfg.N_REPEATS)
        _xlsx_cache[key] = counts
        return counts.copy()

    path = METHOD_PATHS[method_key]
    count_columns = [
        "field_id", "pore_pressure_norm", "friction_mu_true",
        "noise_percent", "noise_deg", "sample_size", "repeat_id",
    ]
    detail_csv = path.with_name(f"{path.stem}_detailed.csv")
    if detail_csv.exists():
        details = pd.read_csv(detail_csv, usecols=lambda name: name in count_columns)
    else:
        details = pd.read_excel(
            path,
            sheet_name="detailed_results",
            usecols=lambda name: name in count_columns,
        )
    if "noise_percent" not in details.columns and "noise_deg" in details.columns:
        details = details.rename(columns={"noise_deg": "noise_percent"})
    required = {
        "field_id", "pore_pressure_norm", "friction_mu_true",
        "noise_percent", "sample_size", "repeat_id",
    }
    missing = required - set(details.columns)
    if missing:
        raise ValueError(
            f"{method_key} detailed_results sheet lacks repeat identifiers: {sorted(missing)}"
        )
    details = details.loc[_match_float_levels(details["noise_percent"], NOISE_LEVELS)].copy()
    case_columns = [
        "field_id", "pore_pressure_norm", "friction_mu_true",
        "noise_percent", "sample_size",
    ]
    counts = (
        details.groupby(case_columns, as_index=False)["repeat_id"]
        .nunique()
        .rename(columns={"repeat_id": "repeat_count"})
    )
    if (counts["repeat_count"] < 1).any():
        raise ValueError(f"{method_key} contains a benchmark case without repeats.")
    _xlsx_cache[key] = counts
    return counts.copy()


def prettify_axes(ax, tick_size: float) -> None:
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(0.8)
    ax.tick_params(labelsize=tick_size)


def nice_upper(values: np.ndarray, step: float, min_upper: float) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return min_upper
    vmax = max(float(np.nanmax(vals)), min_upper)
    return float(np.ceil(vmax / step) * step)


def format_heatmap_value(value: float, value_format: str) -> str:
    """Format cell labels without displaying signed zero (-0.0)."""
    text = value_format.format(value)
    try:
        if float(text) == 0.0:
            return text.lstrip("+-")
    except ValueError:
        pass
    return text


# -----------------------------------------------------------------------------
# Figure 3: Single-plane selection dominance (C vs Instability and misfit)
# -----------------------------------------------------------------------------
def _estimated_stress_tensor(row) -> np.ndarray:
    axes = np.column_stack(
        [
            azpl_to_vec(float(row.sigma1_az), float(row.sigma1_pl)),
            azpl_to_vec(float(row.sigma2_az), float(row.sigma2_pl)),
            azpl_to_vec(float(row.sigma3_az), float(row.sigma3_pl)),
        ]
    )
    return stress_tensor_from_axes(axes, float(row.Phi))


def _selection_accuracy(row, mechanisms: pd.DataFrame, method_key: str) -> float:
    normals1 = strike_dip_to_normal_array(
        mechanisms["s1"].to_numpy(), mechanisms["d1"].to_numpy()
    )
    normals2 = strike_dip_to_normal_array(
        mechanisms["s2"].to_numpy(), mechanisms["d2"].to_numpy()
    )
    tensor = _estimated_stress_tensor(row)

    def plane_components(normals):
        traction = normals @ tensor.T
        sigma_n = np.sum(normals * traction, axis=1)
        shear = traction - sigma_n[:, None] * normals
        return sigma_n, np.linalg.norm(shear, axis=1), shear

    sigma1, tau1, shear1 = plane_components(normals1)
    sigma2, tau2, shear2 = plane_components(normals2)
    if method_key == "Instability":
        friction = float(row.friction_mu_est)
        denominator = friction + np.sqrt(1.0 + friction * friction)
        score1 = np.clip((tau1 - friction * (sigma1 - 1.0)) / denominator, 0.0, 1.0)
        score2 = np.clip((tau2 - friction * (sigma2 - 1.0)) / denominator, 0.0, 1.0)
        selected_plane = np.where(score1 >= score2, 1, 2)
    elif method_key == "misfit":
        rake1 = np.deg2rad(mechanisms["r1"].to_numpy(float))
        rake2 = np.deg2rad(mechanisms["r2"].to_numpy(float))
        strike1 = np.deg2rad(mechanisms["s1"].to_numpy(float))
        dip1 = np.deg2rad(mechanisms["d1"].to_numpy(float))
        strike2 = np.deg2rad(mechanisms["s2"].to_numpy(float))
        dip2 = np.deg2rad(mechanisms["d2"].to_numpy(float))
        slip1 = np.column_stack((
            np.cos(rake1) * np.cos(strike1) + np.sin(rake1) * np.sin(strike1) * np.cos(dip1),
            np.cos(rake1) * np.sin(strike1) - np.sin(rake1) * np.cos(strike1) * np.cos(dip1),
            -np.sin(rake1) * np.sin(dip1),
        ))
        slip2 = np.column_stack((
            np.cos(rake2) * np.cos(strike2) + np.sin(rake2) * np.sin(strike2) * np.cos(dip2),
            np.cos(rake2) * np.sin(strike2) - np.sin(rake2) * np.cos(strike2) * np.cos(dip2),
            -np.sin(rake2) * np.sin(dip2),
        ))
        # Hanging-wall shear traction uses downward normal (-normals),
        # matching mk_fm.py (slips = -shear / tau) and common.py (fn = -normal).
        # Zero-shear planes have undefined slip direction so cos is set to 0.
        cos1 = np.divide(
            -np.sum(shear1 * slip1, axis=1), tau1,
            out=np.zeros_like(tau1), where=tau1 > 1.0e-12,
        )
        cos2 = np.divide(
            -np.sum(shear2 * slip2, axis=1), tau2,
            out=np.zeros_like(tau2), where=tau2 > 1.0e-12,
        )
        selected_plane = np.where(cos1 >= cos2, 1, 2)
    else:
        friction = float(row.friction_mu_est)
        scale = np.sqrt(1.0 + friction * friction)
        sigma_optimal, tau_optimal = -friction / scale, 1.0 / scale
        distance1 = (sigma1 - sigma_optimal) ** 2 + (tau1 - tau_optimal) ** 2
        distance2 = (sigma2 - sigma_optimal) ** 2 + (tau2 - tau_optimal) ** 2
        selected_plane = np.where(distance1 <= distance2, 1, 2)
    return float(np.mean(selected_plane == mechanisms["true_plane_index"].to_numpy(int)))


def load_plane_selection_sources() -> Dict[Tuple[int, float, float, float], pd.DataFrame]:
    """Read the noisy catalog once and index subsets by (field_id, P, mu, noise)."""
    required_columns = [
        "field_id", "pore_pressure_norm", "friction_mu", "event_index",
        "s1", "d1", "r1", "s2", "d2", "r2", "true_plane_index",
    ]
    noisy_header = pd.read_csv(ACTIVE_NOISY_CATALOG, nrows=0)
    noisy_noise_column = (
        "noise_deg" if "noise_deg" in noisy_header.columns
        else "noise_percent" if "noise_percent" in noisy_header.columns
        else None
    )
    if noisy_noise_column is None:
        raise ValueError(
            "Noisy catalog must contain 'noise_deg' or 'noise_percent'."
        )
    noisy = pd.read_csv(
        ACTIVE_NOISY_CATALOG, usecols=required_columns + [noisy_noise_column]
    )
    noisy = noisy.loc[
        _match_float_levels(noisy[noisy_noise_column], [float(v) for v in cfg.MECHANISM_NOISE_LEVELS_DEG])
    ].copy()
    sources = {}
    for (field_id, pore_pressure, friction, noise), subset in noisy.groupby(
        ["field_id", "pore_pressure_norm", "friction_mu", noisy_noise_column]
    ):
        sources[
            (
                int(field_id),
                round(float(pore_pressure), 6),
                round(float(friction), 6),
                round(float(noise), 6),
            )
        ] = subset.sort_values("event_index").reset_index(drop=True)
    return sources


def build_plane_selection_summary(
    method_key: str,
    sources: Dict[Tuple[int, float, float, float], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Evaluate nodal-plane selection accuracy for every stored inversion case."""
    path = METHOD_PATHS[method_key]
    detail_csv = path.with_name(f"{path.stem}_detailed.csv")
    detail_columns = [
        "sigma1_az", "sigma1_pl", "sigma2_az", "sigma2_pl", "sigma3_az", "sigma3_pl",
        "Phi", "friction_mu_est", "field_id", "pore_pressure_norm",
        "friction_mu_true", "sample_size", "repeat_id",
    ]
    if detail_csv.exists():
        detail_header = pd.read_csv(detail_csv, nrows=0)
    else:
        detail_header = pd.read_excel(path, sheet_name="detailed_results", nrows=0)
    detail_noise_column = (
        "noise_deg" if "noise_deg" in detail_header.columns
        else "noise_percent" if "noise_percent" in detail_header.columns
        else None
    )
    if detail_noise_column is None:
        raise ValueError(f"Detailed results for {method_key} lack a noise-level column.")
    use_cols = detail_columns + [detail_noise_column]
    if detail_csv.exists():
        details = pd.read_csv(detail_csv, usecols=use_cols)
    else:
        details = pd.read_excel(path, sheet_name="detailed_results", usecols=use_cols)
    if detail_noise_column == "noise_deg":
        details = details.rename(columns={"noise_deg": "noise_percent"})
    if sources is None:
        sources = load_plane_selection_sources()

    details_index = {
        (
            int(row.field_id),
            round(float(row.pore_pressure_norm), 6),
            round(float(row.friction_mu_true), 6),
            round(float(row.noise_percent), 6),
            int(row.sample_size),
            int(row.repeat_id),
        ): row
        for row in details.itertuples(index=False)
    }
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    records = []
    for source_key in sorted(sources):
        mechanisms = sources[source_key]
        for sample_size in SAMPLE_SIZES:
            for repeat_id in range(1, int(cfg.N_REPEATS) + 1):
                indices = rng.choice(len(mechanisms), size=sample_size, replace=False)
                case_key = (*source_key, int(sample_size), repeat_id)
                row = details_index.get(case_key)
                if row is None:
                    continue
                records.append({
                    "field_id": source_key[0],
                    "pore_pressure_norm": source_key[1],
                    "noise_percent": source_key[3],
                    "sample_size": sample_size,
                    "selection_accuracy": _selection_accuracy(
                        row, mechanisms.iloc[indices], method_key
                    ),
                })
    if not records:
        raise RuntimeError(
            f"No matching benchmark cases found when building plane-selection summary for {method_key} ({path})."
        )
    repeat_mean = pd.DataFrame(records).groupby(
        ["field_id", "pore_pressure_norm", "noise_percent", "sample_size"],
        as_index=False,
    ).agg(selection_accuracy=("selection_accuracy", "mean"))
    return repeat_mean.groupby(
        ["pore_pressure_norm", "noise_percent", "sample_size"], as_index=False
    ).agg(selection_accuracy=("selection_accuracy", "mean"))


def load_plane_selection_summaries() -> Dict[str, pd.DataFrame]:
    """Load cached plane-selection summaries for the active mu, rebuilding if stale."""
    inputs = [ACTIVE_NOISY_CATALOG]
    for method in PLANE_SELECTION_METHODS:
        wb = METHOD_PATHS[method]
        csv_fallback = wb.with_name(f"{wb.stem}_detailed.csv")
        inputs.append(csv_fallback if csv_fallback.exists() else wb)

    cache_is_current = (
        PLANE_SELECTION_SUMMARY.exists()
        and all(path.exists() for path in inputs)
        and PLANE_SELECTION_SUMMARY.stat().st_mtime
        >= max(path.stat().st_mtime for path in inputs)
    )
    if cache_is_current:
        cached = pd.read_csv(PLANE_SELECTION_SUMMARY)
        cache_is_current = (
            "_cache_version" in cached.columns
            and cached["_cache_version"].eq(PLANE_SELECTION_CACHE_VERSION).all()
        )
    if not cache_is_current:
        sources = load_plane_selection_sources()
        tables = []
        for method in PLANE_SELECTION_METHODS:
            table = build_plane_selection_summary(method, sources)
            table.insert(0, "method", method)
            tables.append(table)
        cached = pd.concat(tables, ignore_index=True)
        cached["_cache_version"] = PLANE_SELECTION_CACHE_VERSION
        PLANE_SELECTION_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(PLANE_SELECTION_SUMMARY, index=False)
    return {
        method: cached[cached["method"] == method].drop(
            columns=["method", "_cache_version"]
        ).copy()
        for method in PLANE_SELECTION_METHODS
    }


def _selection_accuracy_sem(frame: pd.DataFrame) -> np.ndarray:
    """Binomial sampling SEM for pooled nodal-plane selection accuracy."""
    accuracy = np.clip(frame["selection_accuracy"].to_numpy(dtype=float), 0.0, 1.0)
    trials = (
        len(cfg.STRESS_FIELD_DEFS)
        * int(cfg.N_REPEATS)
        * frame["sample_size"].to_numpy(dtype=float)
    )
    return np.sqrt(accuracy * (1.0 - accuracy) / np.maximum(trials, 1.0))


def make_plane_selection_dominance_figure(
    data_by_method: Dict[str, pd.DataFrame], output_path: Path
) -> None:
    """Plot Figure 3: C plane-selection accuracy vs Instability and misfit."""
    font_scale = 2.25

    def scaled(value: float) -> float:
        return float(value) * font_scale

    tick_font = scaled(HEATMAP_TICK_SIZE) * 0.82
    legend_font = scaled(HEATMAP_ANNOT_SIZE) * 1.30
    axis_label_font = scaled(HEATMAP_LABEL_SIZE) * 0.62
    panel_title_font = scaled(HEATMAP_PANEL_LABEL_SIZE) * 0.68

    keys = ["pore_pressure_norm", "noise_percent", "sample_size"]
    c = data_by_method["C"].rename(columns={"selection_accuracy": "accuracy_c"})
    instability = data_by_method["Instability"].rename(
        columns={"selection_accuracy": "accuracy_instability"}
    )
    misfit = data_by_method["misfit"].rename(
        columns={"selection_accuracy": "accuracy_misfit"}
    )
    comparison = c.merge(instability, on=keys, validate="one_to_one").merge(
        misfit, on=keys, validate="one_to_one"
    )
    comparison = comparison.loc[_match_float_levels(comparison["noise_percent"], NOISE_LEVELS)].copy()
    for method_key, source_column in (
        ("c", "accuracy_c"),
        ("instability", "accuracy_instability"),
        ("misfit", "accuracy_misfit"),
    ):
        comparison["selection_accuracy"] = comparison[source_column]
        comparison[f"sem_{method_key}"] = _selection_accuracy_sem(comparison)
    comparison.drop(columns="selection_accuracy", inplace=True)

    pressure_values = sorted(float(value) for value in comparison["pore_pressure_norm"].unique())
    marker_map = dict(zip(pressure_values, ["s", "^", "o", "P"]))
    noise_values = sorted(float(value) for value in comparison["noise_percent"].unique())
    plasma = plt.get_cmap("plasma")
    noise_cmap = ListedColormap(
        plasma(np.linspace(0.04, 0.96, len(noise_values))),
        name="DiscretePlasmaNoise",
    )
    noise_array = np.asarray(noise_values, dtype=float)
    if len(noise_values) == 1:
        noise_boundaries = np.asarray([noise_array[0] - 0.5, noise_array[0] + 0.5])
    else:
        midpoints = (noise_array[:-1] + noise_array[1:]) / 2.0
        noise_boundaries = np.concatenate((
            [noise_array[0] - (midpoints[0] - noise_array[0])],
            midpoints,
            [noise_array[-1] + (noise_array[-1] - midpoints[-1])],
        ))
    noise_norm = BoundaryNorm(noise_boundaries, ncolors=noise_cmap.N, clip=True)

    size_min, size_max = 96.0, 344.0
    sample_min = float(comparison["sample_size"].min())
    sample_max = float(comparison["sample_size"].max())
    sample_span = max(sample_max - sample_min, 1.0)

    accuracy_values = 100.0 * comparison[
        ["accuracy_c", "accuracy_instability", "accuracy_misfit"]
    ].to_numpy(dtype=float)
    shared_limit_low = max(0.0, 5.0 * np.floor((accuracy_values.min() - 3.0) / 5.0))
    shared_limit_high = min(100.0, 5.0 * np.ceil((accuracy_values.max() + 3.0) / 5.0))

    fig, axes = plt.subplots(
        1, 2, figsize=(17.8, 8.6), dpi=FIG_DPI, facecolor="white", sharey=True,
    )
    panels = [
        (
            "accuracy_instability",
            "(a) Coulomb failure criticality vs. Fault instability",
            "Fault instability selection accuracy / %",
        ),
        (
            "accuracy_misfit",
            "(b) Coulomb failure criticality vs. Misfit angle",
            "Misfit angle selection accuracy / %",
        ),
    ]
    scatter_handle = None
    for ax, (baseline_key, title, xlabel) in zip(axes, panels):
        ax.plot(
            [shared_limit_low, shared_limit_high],
            [shared_limit_low, shared_limit_high],
            color="#c83c3c", linestyle="--", linewidth=1.35, zorder=4,
        )
        for pressure in pressure_values:
            subset = comparison[np.isclose(comparison["pore_pressure_norm"], pressure)]
            point_sizes = size_min + (size_max - size_min) * (
                (subset["sample_size"].to_numpy(dtype=float) - sample_min) / sample_span
            )
            baseline_sem = (
                subset["sem_instability"]
                if baseline_key == "accuracy_instability"
                else subset["sem_misfit"]
            )
            ax.errorbar(
                100.0 * subset[baseline_key],
                100.0 * subset["accuracy_c"],
                xerr=100.0 * 1.96 * baseline_sem,
                yerr=100.0 * 1.96 * subset["sem_c"],
                fmt="none", ecolor="#4A4A4A", elinewidth=0.68,
                capsize=1.65, capthick=0.68, alpha=0.48, zorder=2,
            )
            scatter_handle = ax.scatter(
                100.0 * subset[baseline_key], 100.0 * subset["accuracy_c"],
                c=subset["noise_percent"], cmap=noise_cmap, norm=noise_norm,
                s=point_sizes, marker=marker_map[pressure], edgecolors="white",
                linewidths=0.55, alpha=0.84, zorder=3,
            )
        ax.set(
            xlim=(shared_limit_low, shared_limit_high),
            ylim=(shared_limit_low, shared_limit_high),
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            title, fontsize=panel_title_font,
            fontweight=HEATMAP_PANEL_LABEL_WEIGHT, pad=6,
        )
        ax.set_xlabel(xlabel, fontsize=axis_label_font, labelpad=5)
        ax.grid(alpha=0.18)
        prettify_axes(ax, tick_font)

    axes[0].set_ylabel(
        "Coulomb failure criticality selection accuracy / %",
        fontsize=axis_label_font, labelpad=6,
    )
    colorbar_axis = fig.add_axes([0.865, 0.20, 0.016, 0.61])
    colorbar = fig.colorbar(
        scatter_handle, cax=colorbar_axis,
        boundaries=noise_boundaries, ticks=noise_values, spacing="uniform",
    )
    colorbar.set_label(
        "Focal mechanism uncertainty / °",
        fontsize=scaled(HEATMAP_LABEL_SIZE), labelpad=12,
    )
    colorbar.ax.set_yticklabels([f"{value:g}" for value in noise_values])
    colorbar.ax.tick_params(labelsize=tick_font)

    pressure_handles = [
        Line2D(
            [0], [0], marker=marker_map[pressure], color="0.25",
            linestyle="None", markersize=14.8, label=f"P = {pressure:.1f}",
        )
        for pressure in pressure_values
    ]
    size_ticks = sorted({float(SAMPLE_SIZES[0]), float(SAMPLE_SIZES[len(SAMPLE_SIZES) // 2]), float(SAMPLE_SIZES[-1])})
    size_handles = [
        plt.scatter(
            [], [],
            s=size_min + (size_max - size_min) * ((value - sample_min) / sample_span),
            color="0.45", label=f"N = {value:g}",
        )
        for value in size_ticks
    ]
    pressure_legend = axes[1].legend(
        pressure_handles, [handle.get_label() for handle in pressure_handles],
        loc="lower right", bbox_to_anchor=(0.98, 0.025), ncol=1, frameon=False,
        fontsize=legend_font, handletextpad=0.55, labelspacing=0.45,
    )
    axes[1].add_artist(pressure_legend)
    axes[0].legend(
        size_handles, [handle.get_label() for handle in size_handles],
        loc="lower right", bbox_to_anchor=(0.98, 0.025), ncol=1, frameon=False,
        fontsize=legend_font, handletextpad=0.65,
    )
    fig.subplots_adjust(left=0.15, right=0.86, bottom=0.18, top=0.88, wspace=0.01)
    _save_figure(fig, output_path, dpi=FIG_DPI)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Figure 4 & Figure S5-S8: SLIC error-reduction heatmaps
# -----------------------------------------------------------------------------
def _metric_matrix(df: pd.DataFrame, metric_col: str, pore_pressure: float) -> np.ndarray:
    noise_column = "noise_percent" if "noise_percent" in df.columns else "noise_deg"
    use_df = df[np.isclose(df["pore_pressure_norm"], pore_pressure)]
    matrix = np.full((len(NOISE_LEVELS), len(SAMPLE_SIZES)), np.nan, dtype=float)
    for i, noise in enumerate(NOISE_LEVELS):
        for j, sample_size in enumerate(SAMPLE_SIZES):
            subset = use_df[
                np.isclose(use_df[noise_column], noise)
                & (use_df["sample_size"] == sample_size)
            ]
            if not subset.empty:
                matrix[i, j] = pd.to_numeric(subset[metric_col], errors="coerce").mean()
    return matrix


def _metric_matrix_all_pressures(df: pd.DataFrame, metric_col: str) -> np.ndarray:
    noise_column = "noise_percent" if "noise_percent" in df.columns else "noise_deg"
    matrix = np.full((len(NOISE_LEVELS), len(SAMPLE_SIZES)), np.nan, dtype=float)
    for i, noise in enumerate(NOISE_LEVELS):
        for j, sample_size in enumerate(SAMPLE_SIZES):
            subset = df[
                np.isclose(df[noise_column], noise)
                & (df["sample_size"] == sample_size)
            ]
            if not subset.empty:
                matrix[i, j] = pd.to_numeric(subset[metric_col], errors="coerce").mean()
    return matrix


def make_slic_compact_difference_heatmaps(
    data_by_method: Dict[str, pd.DataFrame],
    output_path: Path,
    pore_pressure: float | None = None,
) -> None:
    """Draw N x 2 SLIC error-reduction heatmaps (rows = comparators, cols = angle & Phi)."""
    if "SLIC" not in data_by_method:
        return
    comparisons = [method for method in METHOD_ORDER if method != "SLIC"]
    if not comparisons:
        return

    full_method_names = {
        "SLIC": "SLIC",
        "SLIC-I": "SLIC-I",
        "C": "Coulomb failure criticality",
        "Instability": "Fault instability",
        "misfit": "Misfit angle",
    }
    font_scale = 3.0

    def scaled(value: float) -> float:
        return value * font_scale

    metrics = [
        ("spatial_rotation_angle_deg_mean", "Direction error reduction / °", 5.0, 5.0),
        ("abs_Phi_error_mean", r"$\Phi$ error reduction", 0.05, 0.05),
    ]
    matrices: Dict[tuple[str, str], np.ndarray] = {}
    norms: Dict[str, TwoSlopeNorm] = {}
    range_pressures = PORE_PRESSURE_LEVELS if pore_pressure is not None else [None]

    def metric_matrix(method: str, metric: str, pressure: float | None) -> np.ndarray:
        if pressure is None:
            return _metric_matrix_all_pressures(data_by_method[method], metric)
        return _metric_matrix(data_by_method[method], metric, pressure)

    for metric, _, step, minimum in metrics:
        metric_values = []
        for pressure_for_range in range_pressures:
            slic_matrix = metric_matrix("SLIC", metric, pressure_for_range)
            for method in comparisons:
                # Positive = comparator error minus SLIC error (SLIC lower error).
                difference = metric_matrix(method, metric, pressure_for_range) - slic_matrix
                metric_values.append(difference[np.isfinite(difference)])
                is_target = (
                    (pore_pressure is None and pressure_for_range is None)
                    or (
                        pore_pressure is not None
                        and pressure_for_range is not None
                        and np.isclose(pressure_for_range, pore_pressure)
                    )
                )
                if is_target:
                    matrices[(method, metric)] = difference
        values = [value for value in metric_values if value.size]
        maximum = nice_upper(
            np.abs(np.concatenate(values)) if values else np.array([minimum]),
            step, minimum,
        )
        norms[metric] = TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum)

    fig_h = 8.0 * max(1, len(comparisons))
    fig, axes = plt.subplots(
        len(comparisons), len(metrics),
        figsize=(17.3, fig_h), dpi=FIG_DPI,
        facecolor="white", sharex=True, sharey=True, squeeze=False,
    )
    images = {}
    for row, method in enumerate(comparisons):
        for col, (metric, _header, _, _) in enumerate(metrics):
            ax = axes[row, col]
            panel_index = row * len(metrics) + col
            ax.text(
                -0.035, 1.018, f"({chr(ord('a') + panel_index)})",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=scaled(11.2), fontweight="bold", color="#171717",
                clip_on=False, zorder=20,
            )
            matrix = matrices[(method, metric)]
            panel_cmap = "PiYG" if col == 0 else "PRGn"
            x_edges = np.arange(matrix.shape[1] + 1, dtype=float) - 0.5
            y_edges = np.arange(matrix.shape[0] + 1, dtype=float) - 0.5
            image = ax.pcolormesh(
                x_edges, y_edges, matrix,
                cmap=panel_cmap, norm=norms[metric], shading="flat",
                edgecolors="none", antialiased=False,
            )
            ax.set_aspect("equal")
            images[metric] = image
            value_format = "{:+.1f}" if col == 0 else "{:+.2f}"
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    value = matrix[i, j]
                    if not np.isfinite(value):
                        continue
                    red, green, blue, _ = image.cmap(image.norm(value))
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    ax.text(
                        j, i, format_heatmap_value(value, value_format),
                        ha="center", va="center", fontsize=17.25,
                        color="#1E1E1E" if luminance > 0.62 else "white",
                    )
            ax.set_xticks(np.arange(len(SAMPLE_SIZES)))
            ax.set_xticklabels([str(value) for value in SAMPLE_SIZES])
            ax.set_yticks(np.arange(len(NOISE_LEVELS)))
            ax.set_yticklabels([str(int(value)) for value in NOISE_LEVELS])
            ax.yaxis.tick_right()
            ax.tick_params(axis="y", labelright=True, labelleft=False)
            if col == 0:
                ax.text(
                    -0.20, 0.5, full_method_names[method],
                    transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=scaled(10.8),
                    fontweight="bold", color="#171717", clip_on=False,
                )
            if col == len(metrics) - 1:
                ax.set_ylabel(
                    "Focal mechanism uncertainty / °",
                    fontsize=scaled(10.8), labelpad=scaled(8), fontweight="normal",
                )
                ax.yaxis.set_label_position("right")
            if row == len(comparisons) - 1:
                ax.set_xlabel("Catalog size", fontsize=scaled(10.8))
            ax.tick_params(labelsize=scaled(9.0))
            prettify_axes(ax, scaled(9.0))
            ax.set_xlim(-0.5, len(SAMPLE_SIZES) - 0.5)
            ax.set_ylim(-0.5, len(NOISE_LEVELS) - 0.5)
            ax.set_xticks(np.arange(-0.5, len(SAMPLE_SIZES), 1.0), minor=True)
            ax.set_yticks(np.arange(-0.5, len(NOISE_LEVELS), 1.0), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.35, alpha=0.55)
            ax.tick_params(which="minor", bottom=False, left=False, right=False)

    h_scale = 24.0 / fig_h
    fig.subplots_adjust(
        left=0.13, right=0.80,
        bottom=0.095 * h_scale,
        top=1.0 - (0.055 if pore_pressure is not None else 0.015) * h_scale,
        hspace=0.015, wspace=0.14,
    )
    fig.canvas.draw()
    cbar_y = 0.060 * h_scale
    cbar_height = 0.014 * h_scale
    for col, (metric, _, _, _) in enumerate(metrics):
        column_box = axes[-1, col].get_position()
        cax = fig.add_axes([column_box.x0, cbar_y, column_box.width, cbar_height])
        colorbar = fig.colorbar(images[metric], cax=cax, orientation="horizontal")
        colorbar.set_label(
            "Comparison minus SLIC" + (" / °" if col == 0 else ""),
            fontsize=scaled(9.3), labelpad=scaled(3),
        )
        colorbar.ax.tick_params(labelsize=scaled(8.4), length=scaled(2.5))

    if pore_pressure is not None:
        fig.suptitle(
            f"Normalized pore pressure, P = {pore_pressure:.1f}",
            fontsize=scaled(12.2), fontweight="semibold",
            y=1.0 - 0.018 * h_scale,
        )
    _save_figure(fig, output_path, dpi=FIG_DPI)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Figure 5: Error trade-off panel + four factor profiles
# -----------------------------------------------------------------------------
def _factor_profile_tables(
    data_by_method: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """Aggregate errors and repeat-run SEM by (P, noise, sample_size)."""
    tables = {}
    for method in METHOD_ORDER:
        source = data_by_method[method].copy()
        source = source.loc[_match_float_levels(source["noise_percent"], NOISE_LEVELS)].copy()
        required = {
            "spatial_rotation_angle_deg_mean",
            "spatial_rotation_angle_deg_std",
            "abs_Phi_error_mean",
            "abs_Phi_error_std",
        }
        missing = required - set(source.columns)
        if missing:
            raise ValueError(
                f"{method} mean_by_case sheet lacks repeat-run statistics: {sorted(missing)}"
            )
        case_columns = [
            "field_id", "pore_pressure_norm", "friction_mu_true",
            "noise_percent", "sample_size",
        ]
        source = source.merge(
            load_repeat_counts(method), on=case_columns, how="left", validate="one_to_one",
        )
        if source["repeat_count"].isna().any():
            raise ValueError(
                f"{method} mean_by_case rows could not be matched to detailed repeats."
            )
        group_columns = ["pore_pressure_norm", "noise_percent", "sample_size"]
        grouped = source.groupby(group_columns, sort=True)
        table = grouped.agg(
            direction=("spatial_rotation_angle_deg_mean", "mean"),
            phi=("abs_Phi_error_mean", "mean"),
        ).reset_index()
        counts = grouped.size().rename("_count").reset_index()
        for metric, std_column in (
            ("direction", "spatial_rotation_angle_deg_std"),
            ("phi", "abs_Phi_error_std"),
        ):
            variance_of_mean = (
                pd.to_numeric(source[std_column], errors="coerce") ** 2
                / pd.to_numeric(source["repeat_count"], errors="coerce")
            )
            sem_sum = (
                source.assign(_repeat_variance=variance_of_mean)
                .groupby(group_columns, sort=True)["_repeat_variance"]
                .sum(min_count=1)
                .rename(f"{metric}_sem_sum")
                .reset_index()
            )
            table = table.merge(sem_sum, on=group_columns, how="left")
        table = table.merge(counts, on=group_columns, how="left")
        for metric in ("direction", "phi"):
            table[f"{metric}_sem"] = (
                np.sqrt(table.pop(f"{metric}_sem_sum").clip(lower=0.0))
                / table["_count"].clip(lower=1)
            )
        tables[method] = table.drop(columns="_count")
    return tables


def _aggregate_profile_statistics(
    frame: pd.DataFrame, group_columns: list[str],
) -> pd.DataFrame:
    grouped = frame.groupby(group_columns, sort=True)
    result = grouped.agg(direction=("direction", "mean"), phi=("phi", "mean")).reset_index()
    counts = grouped.size().rename("_count").reset_index()
    result = result.merge(counts, on=group_columns, how="left")
    for metric in ("direction", "phi"):
        sem_sum = (
            frame.assign(_sem_sq=frame[f"{metric}_sem"] ** 2)
            .groupby(group_columns, sort=True)["_sem_sq"]
            .sum(min_count=1)
            .rename(f"{metric}_sem_sum")
            .reset_index()
        )
        result = result.merge(sem_sum, on=group_columns, how="left")
        result[f"{metric}_sem"] = (
            np.sqrt(result.pop(f"{metric}_sem_sum").clip(lower=0.0))
            / result["_count"].clip(lower=1)
        )
    return result.drop(columns="_count")


def make_hero_plus_factor_profiles(
    data_by_method: Dict[str, pd.DataFrame],
    output_path: Path = FIG_HERO_PROFILES,
) -> None:
    """Plot Figure 5: pore-pressure error trade-off and four marginal error profiles."""
    tables = _factor_profile_tables(data_by_method)
    method_colors = FIGURE5_METHOD_COLORS
    full_method_names = {
        "C": "Failure criticality",
        "SLIC": "SLIC",
        "SLIC-I": "SLIC-I",
        "Instability": "Fault instability",
        "misfit": "Misfit angle",
    }
    font_scale = 3.0
    figure_font = 17.0 * font_scale
    tick_font = 15.5 * font_scale
    legend_font = 15.0 * font_scale
    x_label_font = figure_font * 0.80
    profile_y_label_font = figure_font * (2.0 / 3.0)
    panel_label_font = figure_font * 0.70

    fig = plt.figure(figsize=(23.5, 14.5), dpi=FIG_DPI, facecolor="white")
    outer_grid = GridSpec(1, 2, figure=fig, width_ratios=[1.16, 2.0], wspace=0.205)
    right_grid = GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer_grid[0, 1], wspace=0.20, hspace=0.40,
    )
    hero_ax = fig.add_subplot(outer_grid[0, 0])
    top_catalog_ax = fig.add_subplot(right_grid[0, 0])
    top_uncertainty_ax = fig.add_subplot(right_grid[0, 1])
    bottom_catalog_ax = fig.add_subplot(right_grid[1, 0], sharex=top_catalog_ax)
    bottom_uncertainty_ax = fig.add_subplot(right_grid[1, 1], sharex=top_uncertainty_ax)
    axes = np.asarray([
        [top_catalog_ax, top_uncertainty_ax],
        [bottom_catalog_ax, bottom_uncertainty_ax],
    ])

    def summary(frame: pd.DataFrame) -> tuple[float, float]:
        return (
            float(np.nanmean(frame["phi"].to_numpy(float))),
            float(np.nanmean(frame["direction"].to_numpy(float))),
        )

    for method in METHOD_ORDER:
        for pressure in PORE_PRESSURE_LEVELS:
            frame = tables[method][
                np.isclose(tables[method]["pore_pressure_norm"], pressure)
            ]
            phi, direction = summary(frame)
            hero_ax.scatter(
                phi, direction, s=448, marker=PORE_MARKERS[pressure],
                color=method_colors[method], edgecolors="white", linewidths=0.8,
                zorder=4,
            )
    hero_ax.set_title("(a)", loc="left", fontsize=panel_label_font, fontweight="semibold", pad=3)
    hero_ax.set_xlabel(r"Mean absolute $\Phi$ error", fontsize=figure_font)
    hero_ax.set_ylabel(r"Mean stress direction error / $^\circ$", fontsize=figure_font)
    hero_ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    hero_ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    hero_ax.grid(color="#E7E7E7", linewidth=0.55, zorder=0)
    prettify_axes(hero_ax, tick_font)

    pressure_handles = [
        Line2D(
            [0], [0], color="#656565", marker=PORE_MARKERS[pressure],
            linestyle="none", markersize=16.0, markeredgecolor="white",
            markeredgewidth=0.7, label=f"P = {pressure:.1f}",
        )
        for pressure in PORE_PRESSURE_LEVELS
    ]
    hero_ax.legend(
        pressure_handles, [item.get_label() for item in pressure_handles],
        loc="upper left", bbox_to_anchor=(0.02, 0.98), frameon=False,
        fontsize=legend_font, ncol=1, handletextpad=0.45, labelspacing=0.45,
    )

    specs = (
        (axes[0, 0], "sample_size", "direction", "(b)", "Catalog size", r"Mean stress direction error / $^\circ$"),
        (axes[0, 1], "noise_percent", "direction", "(c)", r"Focal mechanism uncertainty / $^\circ$", None),
        (axes[1, 0], "sample_size", "phi", "(d)", "Catalog size", r"Mean absolute $\Phi$ error"),
        (axes[1, 1], "noise_percent", "phi", "(e)", r"Focal mechanism uncertainty / $^\circ$", None),
    )
    for ax, factor, metric, title, xlabel, ylabel in specs:
        for method in METHOD_ORDER:
            profile = _aggregate_profile_statistics(tables[method], [factor]).sort_values(factor)
            ax.plot(
                profile[factor].to_numpy(float),
                profile[metric].to_numpy(float),
                color=method_colors[method], linewidth=2.6, zorder=3,
            )
        ax.set_title(title, loc="left", fontsize=panel_label_font, fontweight="semibold", pad=3)
        ax.set_xlabel(xlabel, fontsize=x_label_font)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=profile_y_label_font)
        ax.set_xticks(
            [10, 30, 50, 70, 90] if factor == "sample_size" else [5, 15, 25, 35, 45]
        )
        ax.set_xlim((6, 104) if factor == "sample_size" else (2.5, 52.5))
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.55, zorder=0)
        prettify_axes(ax, tick_font)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#5A5A5A")
            spine.set_linewidth(1.15)
            spine.set_zorder(10)
        ax.tick_params(
            axis="both", which="major", labelsize=tick_font,
            width=1.15, length=6.5, color="#4A4A4A",
            direction="out", bottom=True, top=False, left=True, right=False,
        )

    for ax in (axes[0, 0], axes[1, 0]):
        ax.yaxis.tick_left()
        ax.tick_params(axis="y", left=True, right=False, labelleft=True, labelright=False)
        ax.yaxis.set_label_position("left")
    for ax in (axes[0, 1], axes[1, 1]):
        ax.yaxis.tick_right()
        ax.tick_params(axis="y", left=False, right=True, labelleft=False, labelright=True)
    axes[0, 0].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0, 1].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(2.5))
    axes[0, 1].yaxis.set_major_locator(MultipleLocator(10.0))
    for ax in axes[0]:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=True)
    axes[1, 0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[1, 1].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axes[1, 0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[1, 1].yaxis.set_major_locator(MultipleLocator(0.05))

    legend_order = ["SLIC"] + [method for method in METHOD_ORDER if method != "SLIC"]
    ordered_method_handles = [
        Line2D([0], [0], color=method_colors[method], linewidth=2.4, label=full_method_names[method])
        for method in legend_order
    ]
    fig.legend(
        ordered_method_handles,
        [item.get_label() for item in ordered_method_handles],
        loc="lower center", bbox_to_anchor=(0.56, 0.008),
        ncol=len(ordered_method_handles),
        frameon=False, fontsize=legend_font, handletextpad=0.55, columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.235, top=0.96)
    _save_figure(fig, output_path, dpi=600, pad_inches=0.08)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Optional supplementary figures (enabled by PLOT_GENERATE_SUPPLEMENTARY_FIGURES)
# -----------------------------------------------------------------------------
def make_metric_heatmap(
    data_by_method: Dict[str, pd.DataFrame],
    metric_col: str,
    output_path: Path,
    colorbar_label: str,
    value_format: str,
    vmax_step: float,
    min_upper: float,
    cmap,
    pore_pressure: float | None = None,
) -> None:
    raw_matrices: Dict[str, np.ndarray] = {}
    for method_key, df in data_by_method.items():
        use_df = df.copy()
        if pore_pressure is not None:
            use_df = use_df[np.isclose(use_df["pore_pressure_norm"], pore_pressure)].copy()
        mat = np.full((len(NOISE_LEVELS), len(SAMPLE_SIZES)), np.nan, dtype=float)
        for i, noise in enumerate(NOISE_LEVELS):
            for j, sample_size in enumerate(SAMPLE_SIZES):
                sub = use_df[
                    np.isclose(use_df["noise_percent"], noise)
                    & (use_df["sample_size"] == sample_size)
                ]
                if not sub.empty:
                    mat[i, j] = pd.to_numeric(sub[metric_col], errors="coerce").mean()
        raw_matrices[method_key] = mat

    baseline = raw_matrices[REFERENCE_METHOD]
    matrices = {
        method_key: raw_matrices[method_key] - baseline
        for method_key in DIFF_METHOD_ORDER
    }
    vals_list = [mat[np.isfinite(mat)] for mat in matrices.values() if np.any(np.isfinite(mat))]
    vals = np.concatenate(vals_list) if vals_list else np.array([], dtype=float)
    max_abs = nice_upper(np.abs(vals), vmax_step, min_upper) if vals.size else max(min_upper, 1.0)
    if not np.isfinite(max_abs) or max_abs <= 0.0:
        max_abs = max(min_upper, 1.0)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    if not matrices:
        return

    ncols = 2
    nrows = max(1, int(np.ceil(len(DIFF_METHOD_ORDER) / ncols)))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=HEATMAP_FIGSIZE, dpi=FIG_DPI,
        facecolor="white", sharex=True, sharey=True,
    )
    fig.subplots_adjust(left=0.08, right=0.90, top=0.95, bottom=0.10, wspace=0.10, hspace=0.13)

    last_im = None
    axes_flat = np.asarray(axes, dtype=object).reshape(-1)
    for index, method_key in enumerate(DIFF_METHOD_ORDER):
        r, c = divmod(index, ncols)
        ax = axes_flat[index]
        mat = matrices[method_key]
        last_im = ax.imshow(mat, cmap=cmap, norm=norm, origin="lower", aspect="auto")
        ax.set_xticks(np.arange(len(SAMPLE_SIZES)))
        ax.set_xticklabels([str(x) for x in SAMPLE_SIZES])
        ax.set_yticks(np.arange(len(NOISE_LEVELS)))
        ax.set_yticklabels([str(int(x)) for x in NOISE_LEVELS])
        if r == nrows - 1:
            ax.set_xlabel("Number of focal mechanisms", fontsize=HEATMAP_LABEL_SIZE)
        if c == 0:
            ax.set_ylabel("Focal mechanism uncertainty / °", fontsize=HEATMAP_LABEL_SIZE)
        prettify_axes(ax, HEATMAP_TICK_SIZE)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isfinite(val):
                    ax.text(
                        j, i, format_heatmap_value(val, value_format),
                        ha="center", va="center", fontsize=HEATMAP_ANNOT_SIZE, color="black",
                    )
        panel_name = "Misfit" if method_key == "misfit" else method_key
        ax.text(
            0.02, 1.03, f"({chr(97 + index)}) {panel_name}",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=HEATMAP_PANEL_LABEL_SIZE, color="#222222",
            fontweight=HEATMAP_PANEL_LABEL_WEIGHT, clip_on=False,
        )

    for ax in axes_flat[len(DIFF_METHOD_ORDER):]:
        ax.set_visible(False)

    cax = fig.add_axes([0.925, 0.12, 0.020, 0.74])
    cb = fig.colorbar(last_im, cax=cax)
    cb.set_label(colorbar_label, fontsize=HEATMAP_CBAR_LABEL_SIZE)
    cb.ax.tick_params(labelsize=HEATMAP_CBAR_TICK_SIZE)
    _save_figure(fig, output_path, dpi=FIG_DPI)
    plt.close(fig)


def make_slic_rank_heatmap(
    data_by_method: Dict[str, pd.DataFrame],
    metric_col: str,
    output_path: Path,
    metric_label: str,
) -> None:
    """Plot SLIC rank (1 = lowest error) across noise, sample size, and pore pressure."""
    n_methods = len(METHOD_ORDER)
    cmap = ListedColormap(plt.get_cmap("RdYlGn_r")(np.linspace(0.08, 0.92, n_methods)))
    norm = BoundaryNorm(np.arange(0.5, n_methods + 1.5), cmap.N)
    ncols = 2
    nrows = int(np.ceil(len(PORE_PRESSURE_LEVELS) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=HEATMAP_FIGSIZE, dpi=FIG_DPI,
        facecolor="white", sharex=True, sharey=True,
    )
    axes_flat = np.asarray(axes, dtype=object).reshape(-1)
    last_image = None

    for panel, pp in enumerate(PORE_PRESSURE_LEVELS):
        ax = axes_flat[panel]
        rank_matrix = np.full((len(NOISE_LEVELS), len(SAMPLE_SIZES)), np.nan)
        for i, noise in enumerate(NOISE_LEVELS):
            for j, sample_size in enumerate(SAMPLE_SIZES):
                values = {}
                for method, df in data_by_method.items():
                    subset = df[
                        np.isclose(df["pore_pressure_norm"], pp)
                        & np.isclose(df["noise_percent"], noise)
                        & (df["sample_size"] == sample_size)
                    ]
                    value = pd.to_numeric(subset[metric_col], errors="coerce").mean()
                    if np.isfinite(value):
                        values[method] = float(value)
                if REFERENCE_METHOD in values:
                    rank_matrix[i, j] = 1 + sum(v < values[REFERENCE_METHOD] for v in values.values())

        last_image = ax.imshow(rank_matrix, cmap=cmap, norm=norm, origin="lower", aspect="auto")
        ax.set_title(
            f"P = {pp:g}", fontsize=HEATMAP_PANEL_LABEL_SIZE, fontweight=HEATMAP_PANEL_LABEL_WEIGHT
        )
        ax.set_xticks(np.arange(len(SAMPLE_SIZES)))
        ax.set_xticklabels([str(x) for x in SAMPLE_SIZES])
        ax.set_yticks(np.arange(len(NOISE_LEVELS)))
        ax.set_yticklabels([str(int(x)) for x in NOISE_LEVELS])
        for i in range(rank_matrix.shape[0]):
            for j in range(rank_matrix.shape[1]):
                if np.isfinite(rank_matrix[i, j]):
                    ax.text(j, i, str(int(rank_matrix[i, j])), ha="center", va="center", fontsize=HEATMAP_ANNOT_SIZE)
        prettify_axes(ax, HEATMAP_TICK_SIZE)
        if panel // ncols == nrows - 1:
            ax.set_xlabel("Number of focal mechanisms", fontsize=HEATMAP_LABEL_SIZE)
        if panel % ncols == 0:
            ax.set_ylabel("Focal-mechanism uncertainty (deg)", fontsize=HEATMAP_LABEL_SIZE)

    for ax in axes_flat[len(PORE_PRESSURE_LEVELS):]:
        ax.set_visible(False)
    fig.suptitle(f"{REFERENCE_METHOD} rank by {metric_label}: 1 = best method", fontsize=HEATMAP_PANEL_LABEL_SIZE + 1, y=0.99)
    cbar = fig.colorbar(last_image, ax=axes_flat[:len(PORE_PRESSURE_LEVELS)], ticks=np.arange(1, n_methods + 1), shrink=0.88)
    cbar.set_label(f"{REFERENCE_METHOD} rank (lower is better)", fontsize=HEATMAP_CBAR_LABEL_SIZE)
    cbar.ax.tick_params(labelsize=HEATMAP_CBAR_TICK_SIZE)
    _save_figure(fig, output_path, dpi=FIG_DPI)
    plt.close(fig)


def build_joint_success_summary(method_key: str) -> pd.DataFrame:
    df = load_sheet(method_key, "detailed_results").copy()
    rot_error = pd.to_numeric(df["spatial_rotation_angle_deg"], errors="coerce")
    phi_error = pd.to_numeric(df["abs_Phi_error"], errors="coerce")
    df["joint_success"] = (
        (rot_error <= ANGLE_SUCCESS_THRESHOLD_DEG + 1.0e-6)
        & (phi_error <= PHI_SUCCESS_THRESHOLD + 1.0e-6)
    ).astype(float)
    return df.groupby(
        ["pore_pressure_norm", "noise_percent", "sample_size"], as_index=False
    ).agg(joint_success_rate=("joint_success", "mean"))


def make_minimum_sample_size_figure(output_path: Path) -> None:
    summaries = {method: build_joint_success_summary(method) for method in METHOD_ORDER}
    ncols = 2
    nrows = int(np.ceil(len(PORE_PRESSURE_LEVELS) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=FIG6_FIGSIZE, dpi=FIG_DPI,
        facecolor="white", sharex=True, sharey=True,
    )
    axes_flat = np.asarray(axes, dtype=object).reshape(-1)
    for panel, pp in enumerate(PORE_PRESSURE_LEVELS):
        ax = axes_flat[panel]
        for method, summary in summaries.items():
            xs, ys = [], []
            for noise in NOISE_LEVELS:
                subset = summary[
                    np.isclose(summary["pore_pressure_norm"], pp)
                    & np.isclose(summary["noise_percent"], noise)
                ].sort_values("sample_size")
                reached = subset[subset["joint_success_rate"] >= JOINT_SUCCESS_TARGET]
                xs.append(noise)
                ys.append(float(reached["sample_size"].iloc[0]) if not reached.empty else np.nan)
            ax.scatter(
                xs, ys, color=METHOD_COLORS[method], s=34,
                edgecolors="black", linewidths=0.35, label=METHOD_SHORT[method],
            )
        ax.set_title(
            f"P = {pp:g}", fontsize=HEATMAP_PANEL_LABEL_SIZE, fontweight=HEATMAP_PANEL_LABEL_WEIGHT
        )
        prettify_axes(ax, TICK_SIZE)
        if panel // ncols == nrows - 1:
            ax.set_xlabel("Focal-mechanism uncertainty (deg)", fontsize=AXIS_LABEL_SIZE)
        if panel % ncols == 0:
            ax.set_ylabel(
                f"Minimum N for {int(JOINT_SUCCESS_TARGET * 100)}% joint success",
                fontsize=AXIS_LABEL_SIZE,
            )
        ax.set_ylim(min(SAMPLE_SIZES) - 5, max(SAMPLE_SIZES) + 5)
    for ax in axes_flat[len(PORE_PRESSURE_LEVELS):]:
        ax.set_visible(False)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHOD_ORDER), frameon=False, fontsize=LEGEND_SIZE)
    fig.text(
        0.5, 0.01,
        "Missing markers indicate that the target was not reached within the tested sample sizes.",
        ha="center", fontsize=LEGEND_SIZE,
    )
    fig.subplots_adjust(top=0.86, wspace=0.18, hspace=0.22)
    _save_figure(fig, output_path, dpi=FIG_DPI)
    plt.close(fig)


def make_error_decomposition_figure(
    data_by_method: Dict[str, pd.DataFrame], output_path: Path
) -> None:
    sample_sizes = [n for n in REPRESENTATIVE_SAMPLE_SIZES if n in SAMPLE_SIZES]
    if not sample_sizes:
        raise ValueError("SUMMARY_REPRESENTATIVE_SAMPLE_SIZES must occur in SAMPLE_SIZES.")
    fig, axes = plt.subplots(
        len(sample_sizes), 2, figsize=FIG6_FIGSIZE, dpi=FIG_DPI,
        facecolor="white", sharex=True,
    )
    axes = np.asarray(axes, dtype=object).reshape(len(sample_sizes), 2)
    metrics = [
        ("spatial_rotation_angle_deg_mean", "Mean stress direction error (deg)"),
        ("abs_Phi_error_mean", r"Mean $|\Delta\Phi|$"),
    ]
    for row, sample_size in enumerate(sample_sizes):
        for col, (metric_col, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for method, df in data_by_method.items():
                means = []
                for noise in NOISE_LEVELS:
                    subset = df[
                        np.isclose(df["noise_percent"], noise)
                        & (df["sample_size"] == sample_size)
                    ]
                    means.append(pd.to_numeric(subset[metric_col], errors="coerce").mean())
                ax.plot(
                    NOISE_LEVELS, means, color=METHOD_COLORS[method], marker="o",
                    markersize=4.3, linewidth=LINE_WIDTH + 0.4, label=METHOD_SHORT[method],
                )
            prettify_axes(ax, TICK_SIZE)
            ax.set_title(
                f"N = {sample_size}", fontsize=HEATMAP_PANEL_LABEL_SIZE, fontweight=HEATMAP_PANEL_LABEL_WEIGHT
            )
            ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE)
            if row == len(sample_sizes) - 1:
                ax.set_xlabel("Focal-mechanism uncertainty (deg)", fontsize=AXIS_LABEL_SIZE)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHOD_ORDER), frameon=False, fontsize=LEGEND_SIZE)
    fig.subplots_adjust(top=0.86, wspace=0.28, hspace=0.30)
    _save_figure(fig, output_path, dpi=FIG_DPI)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main entry
# -----------------------------------------------------------------------------
def _render_figures_for_active_mu() -> None:
    missing = [key for key in METHOD_ORDER if not METHOD_PATHS[key].exists()]
    if missing:
        print(
            f"Skip summary figures for mu={ACTIVE_FRICTION_MU:g}; missing workbooks for: {missing}"
        )
        return

    case_mean_by_method = {
        method: load_sheet(method, "mean_by_case")
        for method in METHOD_ORDER
    }
    make_hero_plus_factor_profiles(case_mean_by_method, FIG_HERO_PROFILES)

    if GENERATE_SELECTION_DIFFERENCE_FIGURES:
        plane_selection_by_method = load_plane_selection_summaries()
        make_plane_selection_dominance_figure(plane_selection_by_method, FIG_PLANE_SELECTION)
        make_slic_compact_difference_heatmaps(
            case_mean_by_method, FIG_SLIC_COMPACT_HEATMAPS
        )
        for pressure, output_path in FIG_SLIC_PORE_HEATMAPS.items():
            make_slic_compact_difference_heatmaps(
                case_mean_by_method, output_path, pore_pressure=float(pressure)
            )

    if not cfg.PLOT_GENERATE_SUPPLEMENTARY_FIGURES:
        print(f"Saved (mu={ACTIVE_FRICTION_MU:g}): {_saved_stem_label(FIG_HERO_PROFILES)}")
        if GENERATE_SELECTION_DIFFERENCE_FIGURES:
            print(f"Saved (mu={ACTIVE_FRICTION_MU:g}): {_saved_stem_label(FIG_PLANE_SELECTION)}")
            print(
                f"Saved all-condition SLIC heatmaps (mu={ACTIVE_FRICTION_MU:g}): "
                f"{_saved_stem_label(FIG_SLIC_COMPACT_HEATMAPS)}"
            )
            for pressure, output_path in FIG_SLIC_PORE_HEATMAPS.items():
                print(
                    f"Saved P = {pressure:g} SLIC heatmaps (mu={ACTIVE_FRICTION_MU:g}): "
                    f"{_saved_stem_label(output_path)}"
                )
        return

    make_slic_rank_heatmap(
        case_mean_by_method, "spatial_rotation_angle_deg_mean",
        FIG_SLIC_RANK_ANGLE, "stress-direction error",
    )
    make_slic_rank_heatmap(
        case_mean_by_method, "abs_Phi_error_mean",
        FIG_SLIC_RANK_PHI, r"$\Phi$ error",
    )
    make_minimum_sample_size_figure(FIG_MIN_SAMPLE)
    make_error_decomposition_figure(case_mean_by_method, FIG_ERROR_DECOMPOSITION)

    angle_cmap = resolve_cmap(ANGLE_HEATMAP_CMAP, "viridis")
    phi_cmap = resolve_cmap(PHI_HEATMAP_CMAP, "cividis")
    make_metric_heatmap(
        case_mean_by_method, "spatial_rotation_angle_deg_mean", LEGACY_FIG_ANGLE_DIFF,
        f"Mean stress direction error difference vs {REFERENCE_METHOD} /deg",
        "{:.1f}", 5.0, 5.0, angle_cmap,
    )
    make_metric_heatmap(
        case_mean_by_method, "abs_Phi_error_mean", LEGACY_FIG_PHI_DIFF,
        rf"Mean $\Phi$ error difference vs {REFERENCE_METHOD}",
        "{:.2f}", 0.05, 0.05, phi_cmap,
    )
    for pp in PORE_PRESSURE_LEVELS:
        make_metric_heatmap(
            case_mean_by_method, "spatial_rotation_angle_deg_mean", LEGACY_ANGLE_PP_FIGS[pp],
            f"Mean stress direction error difference vs {REFERENCE_METHOD} /deg",
            "{:.1f}", 5.0, 5.0, angle_cmap, pore_pressure=pp,
        )
        make_metric_heatmap(
            case_mean_by_method, "abs_Phi_error_mean", LEGACY_PHI_PP_FIGS[pp],
            rf"Mean $\Phi$ error difference vs {REFERENCE_METHOD}",
            "{:.2f}", 0.05, 0.05, phi_cmap, pore_pressure=pp,
        )

    print(
        f"Saved supplementary rank figures (mu={ACTIVE_FRICTION_MU:g}): "
        f"{_saved_stem_label(FIG_SLIC_RANK_ANGLE)}, {_saved_stem_label(FIG_SLIC_RANK_PHI)}"
    )
    print(f"Saved: {_saved_stem_label(FIG_MIN_SAMPLE)}")
    print(f"Saved: {_saved_stem_label(FIG_ERROR_DECOMPOSITION)}")
    print(
        f"Saved extra heatmaps: {_saved_stem_label(LEGACY_FIG_ANGLE_DIFF)}, "
        f"{_saved_stem_label(LEGACY_FIG_PHI_DIFF)}"
    )


def main() -> None:
    cfg.validate_config()
    cfg.SUMMARY_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    make_synthetic_catalog_figures()

    for inversion_mu in cfg.INVERSION_MU_LEVELS:
        configure_for_mu(float(inversion_mu))
        _render_figures_for_active_mu()


if __name__ == "__main__":
    main()
