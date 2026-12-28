"""Single source of user-adjustable parameters for the stress benchmark."""
from pathlib import Path
import os

# Paths: every generated file stays beside this code directory.
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
CATALOG_DIR = OUTPUT_DIR / "catalogs"
INPUT_BEST_FM = CATALOG_DIR / "best_test_fm.xlsx"
INPUT_NOISY_FM = CATALOG_DIR / "noisy_test_fm.csv"
RESULT_DIR = OUTPUT_DIR / "results"
SUMMARY_FIGURE_DIR = OUTPUT_DIR / "figures"
VERIFICATION_DIR = OUTPUT_DIR / "verification"

# Shared numerical controls.
FAST_DECIMALS = 6
FRICTION_MU_LEVELS = [0.6]
PORE_PRESSURE_LEVELS = [0.0, 0.3, 0.6, 0.9]
# Default assumed friction coefficient during inversion, plus sensitivity levels.
INVERSION_MU_DEFAULT = 0.6
INVERSION_MU_GRID = [INVERSION_MU_DEFAULT]
INVERSION_MU_LEVELS = [0.2, 0.4, 0.6, 0.8]
INVERSION_PORE_PRESSURE_GRID = [0.0]
SKIP_EXISTING_RESULTS = False


def mu_tag(friction_mu: float) -> str:
    """Filename tag for an inversion friction coefficient (e.g. 0.2 -> 'mu0p2')."""
    text = f"{float(friction_mu):.4f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return f"mu{text}".replace(".", "p")


def _is_default_mu(friction_mu: float) -> bool:
    return abs(float(friction_mu) - float(INVERSION_MU_DEFAULT)) <= 1.0e-9


def result_workbook_path(method_key: str, inversion_mu: float) -> Path:
    """Output workbook path for a method and inversion mu (misfit is mu-independent)."""
    if method_key == "misfit" or _is_default_mu(inversion_mu):
        return RESULT_DIR / f"test_{method_key}.xlsx"
    return RESULT_DIR / f"test_{method_key}_{mu_tag(inversion_mu)}.xlsx"


def mu_suffix(friction_mu: float) -> str:
    """Filename suffix for an inversion mu (empty for default, e.g. '_mu0p2' otherwise)."""
    return "" if _is_default_mu(friction_mu) else f"_{mu_tag(friction_mu)}"


def summary_figure_dir(inversion_mu: float) -> Path:
    """Summary figure directory (output/figures)."""
    return SUMMARY_FIGURE_DIR


DEFAULT_MECHANISM_UNCERTAINTY_DEG = 10.0
MIN_MECHANISM_UNCERTAINTY_DEG = 0.0
MAX_MECHANISM_UNCERTAINTY_DEG = 50.0

# Synthetic stress fields: id, regime, short name, sigma1(az,pl), sigma3(az,pl), Phi.
STRESS_FIELD_DEFS = [
    (1, "Normal", "NF", (0.0, 90.0), (90.0, 0.0), 0.1),
    (2, "Normal", "NF", (0.0, 90.0), (90.0, 0.0), 0.5),
    (3, "Normal", "NF", (0.0, 90.0), (90.0, 0.0), 0.9),
    (4, "Strike-slip", "SS", (90.0, 0.0), (0.0, 0.0), 0.1),
    (5, "Strike-slip", "SS", (90.0, 0.0), (0.0, 0.0), 0.5),
    (6, "Strike-slip", "SS", (90.0, 0.0), (0.0, 0.0), 0.9),
    (7, "Reverse", "RF", (90.0, 0.0), (0.0, 90.0), 0.1),
    (8, "Reverse", "RF", (90.0, 0.0), (0.0, 90.0), 0.5),
    (9, "Reverse", "RF", (90.0, 0.0), (0.0, 90.0), 0.9),
]
PLOT_FIELD_IDS = [[7, 8, 9], [4, 5, 6], [1, 2, 3]]
PLOT_ROW_LABELS = ["Reverse", "Strike-slip", "Normal"]

# Synthetic focal-mechanism generation (mk_fm.py).
# Single reproducibility control for catalog generation, benchmark sampling,
# SLIC perturbations, and deterministic figure subsampling.
RANDOM_SEED = 20251201
N_FM_PER_LEVEL = 5000
CATALOG_SIZE_EXPECTED = N_FM_PER_LEVEL
# Uniform SDR noise half-widths (deg) applied in mk_fm.py and read by SLIC/SLIC-I.
MECHANISM_NOISE_LEVELS_DEG = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
BENCHMARK_NOISE_LEVELS_DEG = [float(x) for x in MECHANISM_NOISE_LEVELS_DEG]
# Compatibility alias for legacy noise_percent column names (values are degrees).
NOISE_LEVELS_PERCENT = BENCHMARK_NOISE_LEVELS_DEG
COHESION_C = 0.85
STRIKE_MIN = 0.0
STRIKE_MAX = 360.0
DIP_MIN = 0.1
DIP_MAX = 89.9
CATALOG_RANDOM_BATCH = 16000
CANDIDATE_POOL_MULTIPLIER = 25
CANDIDATE_POOL_MIN = 20000
MAX_GENERATION_LOOPS = 400
VARIETY_MODE = "full"
SAMPLING_SCHEME = "uniform"  # "uniform" or "weighted"
MP_WEIGHT_POWER = 1.0
MP_WEIGHT_REFERENCE_MIN = 0.0

# Synthetic-catalog figure style (called by plot_figures.py).
SYNTH_FIGSIZE = (14.5, 8.4)
SYNTH_FIG_DPI = 600
SYNTH_FIG_BG = "#FFFFFF"
SYNTH_PANEL_CMAP = "TruncatedPlasmaR"
SYNTH_PLASMA_R_MIN = 0.0
SYNTH_PLASMA_R_MAX = 0.68
SYNTH_PLASMA_R_WHITE_MIX = 0.0
SYNTH_COLORBAR_TITLE = r"$\Delta\tau$"
SYNTH_COLORBAR_TITLE_PAD = 8.0
SYNTH_MASKED_COLOR = "#e6e6e6"
SYNTH_BEACHBALL_PIXELS = 180
SYNTH_BEACHBALL_ZOOM = 0.05
SYNTH_BEACHBALL_ALPHA = 1.0
SYNTH_BEACHBALL_COMPRESSIVE_COLOR = "#000000"
SYNTH_BEACHBALL_DILATATIONAL_COLOR = "#FFFFFF"
SYNTH_BEACHBALL_OUTLINE_COLOR = "#000000"
SYNTH_BEACHBALL_INTERPOLATION = "nearest"
SYNTH_AXIS_COLOR = "#000000"
SYNTH_SPINE_COLOR = "#000000"
SYNTH_SPINE_WIDTH = 0.8
SYNTH_PANEL_BOX_ASPECT = 0.5
SYNTH_SUBPLOT_LEFT = 0.12
SYNTH_SUBPLOT_RIGHT = 0.88
SYNTH_SUBPLOT_BOTTOM = 0.08
SYNTH_SUBPLOT_TOP = 0.93
SYNTH_SUBPLOT_WSPACE = 0.10
SYNTH_SUBPLOT_HSPACE = 0.07
SYNTH_COLUMN_PHI_LABEL_Y = 1.04
SYNTH_PLOT_MAX_FM_PER_PANEL = 100
# Scale catalog-figure fonts for manuscript legibility.
SYNTH_FONT_SCALE = 2.0
SYNTH_FONT_SIZE_TICKS = 10 * SYNTH_FONT_SCALE
SYNTH_FONT_SIZE_AXIS = 11 * SYNTH_FONT_SCALE
SYNTH_FONT_SIZE_COLORBAR_TICKS = 11 * SYNTH_FONT_SCALE
SYNTH_FONT_SIZE_COLORBAR_TITLE = 13 * SYNTH_FONT_SCALE
SYNTH_FONT_SIZE_COLUMN_LABEL = 14 * SYNTH_FONT_SCALE
SYNTH_FONT_SIZE_ROW_LABEL = 17 * SYNTH_FONT_SCALE
SYNTH_STRIKE_GRID_STEP = 1.0
SYNTH_DIP_GRID_STEP = 1.0
SYNTH_X_TICKS = [0, 90, 180, 270, 360]
SYNTH_Y_TICKS = [0, 30, 60, 90]

# Benchmark controls (run_benchmark.py).
SAMPLE_SIZES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
N_REPEATS = 100
RUN_METHOD_KEYS = ["C", "Instability", "misfit", "SLIC", "SLIC-I"]
SEARCH_MODE = "two_stage"  # "one_stage" or "two_stage"
ONE_STAGE_A_STEP = 5.0
ONE_STAGE_PHI_STEP = 0.1
COARSE_A_STEP = 5.0
COARSE_PHI_STEP = 0.1
REFINE_HALF_WIDTH_A = 5.0
REFINE_HALF_WIDTH_PHI = 0.1
REFINE_A_STEP = 1.0
REFINE_PHI_STEP = 0.01
GRID_DTYPE = "float32"

# Parallel runtime: auto-use 80% of available CPU cores (4 Numba threads per worker).
CPU_UTILIZATION_FRACTION = 0.80
try:
    AVAILABLE_CPU_CORES = len(os.sched_getaffinity(0))
except (AttributeError, OSError):
    AVAILABLE_CPU_CORES = os.cpu_count() or 1
AVAILABLE_CPU_CORES = max(1, int(AVAILABLE_CPU_CORES))
CPU_CORE_BUDGET = max(1, int(AVAILABLE_CPU_CORES * CPU_UTILIZATION_FRACTION))
PREFERRED_NUMBA_THREADS_PER_PROCESS = 4
PARALLEL_WORKERS = max(1, CPU_CORE_BUDGET // PREFERRED_NUMBA_THREADS_PER_PROCESS)
NUMBA_THREADS_PER_PROCESS = max(1, CPU_CORE_BUDGET // PARALLEL_WORKERS)
EFFECTIVE_CPU_THREADS = PARALLEL_WORKERS * NUMBA_THREADS_PER_PROCESS
NUMBA_THREADS = NUMBA_THREADS_PER_PROCESS if PARALLEL_WORKERS > 1 else CPU_CORE_BUDGET
# Default to 80% core budget for standalone solver calls unless already set by a driver.
os.environ.setdefault("NUMBA_NUM_THREADS", str(CPU_CORE_BUDGET))

# SLIC Monte Carlo perturbations.
SLIC_PERTURBATION_DRAWS = 100

# Benchmark output and progress.
PROGRESS_ENABLED = True
PROGRESS_EVERY_CASES = 25
WRITE_PROGRESS_LOG = True
PROGRESS_LOG_FILE = RESULT_DIR / "runtime_progress.log"

# Summary figures (plot_figures.py).
PLOT_METHOD_ORDER = ["C", "SLIC", "SLIC-I", "Instability", "misfit"]
PLOT_METHOD_COLORS = {
    "C": "#9A6A00", "SLIC": "#8E2C7C", "SLIC-I": "#D95F02",
    "Instability": "#2878B5", "misfit": "#4E8A62",
}
PLOT_PORE_MARKERS = {0.0: "s", 0.3: "^", 0.6: "o", 0.9: "P"}
ANGLE_SUCCESS_THRESHOLD_DEG = 27.0
PHI_SUCCESS_THRESHOLD = 0.15
SUMMARY_FIG_DPI = 600
SUMMARY_SPINE_COLOR = "#5A5A5A"
SUMMARY_HEATMAP_FIGSIZE = (12, 8)
SUMMARY_HEATMAP_LABEL_SIZE = 13
SUMMARY_HEATMAP_TICK_SIZE = 10
SUMMARY_HEATMAP_ANNOT_SIZE = 9
SUMMARY_HEATMAP_CBAR_LABEL_SIZE = 12
SUMMARY_HEATMAP_CBAR_TICK_SIZE = 10
SUMMARY_HEATMAP_PANEL_LABEL_SIZE = 14
SUMMARY_HEATMAP_PANEL_LABEL_WEIGHT = "semibold"
SUMMARY_FIG6_FIGSIZE = (12.0, 8.0)
SUMMARY_AXIS_LABEL_SIZE = 13.0
SUMMARY_TICK_SIZE = 10.0
SUMMARY_LEGEND_SIZE = 9.2
SUMMARY_LINE_WIDTH = 1.0
SUMMARY_JOINT_SUCCESS_TARGET = 0.80
SUMMARY_REPRESENTATIVE_SAMPLE_SIZES = [20, 80]
PLOT_GENERATE_SUPPLEMENTARY_FIGURES = False
PLOT_GENERATE_SELECTION_DIFFERENCE_FIGURES = True
# Reuse configured N_REPEATS when plotting; set False for incomplete runs.
PLOT_USE_CONFIGURED_REPEAT_COUNT = True
# Diverging colormap centered at zero.
ANGLE_HEATMAP_CMAP = "SLICDifference"
PHI_HEATMAP_CMAP = "SLICDifference"


def validate_config() -> None:
    """Validate config parameters."""
    if not RUN_METHOD_KEYS:
        raise ValueError("RUN_METHOD_KEYS cannot be empty.")
    unknown = set(RUN_METHOD_KEYS) - {
        "C", "SLIC", "SLIC-I", "Instability", "misfit"
    }
    if unknown:
        raise ValueError(
            f"Unknown RUN_METHOD_KEYS: {sorted(unknown)}."
        )
    if len(PLOT_METHOD_ORDER) != len(set(PLOT_METHOD_ORDER)):
        raise ValueError("PLOT_METHOD_ORDER cannot contain duplicates.")
    unknown_plot = set(PLOT_METHOD_ORDER) - {
        "C", "SLIC", "SLIC-I", "Instability", "misfit"
    }
    if unknown_plot:
        raise ValueError(
            f"Unknown PLOT_METHOD_ORDER entries: {sorted(unknown_plot)}."
        )
    if SEARCH_MODE not in {"one_stage", "two_stage"}:
        raise ValueError(
            "SEARCH_MODE must be 'one_stage' or 'two_stage'."
        )
    if N_REPEATS < 1:
        raise ValueError("N_REPEATS must be at least 1.")
    if CATALOG_SIZE_EXPECTED < 1:
        raise ValueError("CATALOG_SIZE_EXPECTED must be positive.")
    if not SAMPLE_SIZES or any(
        int(n) < 1 or int(n) > CATALOG_SIZE_EXPECTED
        for n in SAMPLE_SIZES
    ):
        raise ValueError(
            "Every SAMPLE_SIZES entry must be within "
            "[1, CATALOG_SIZE_EXPECTED]."
        )
    noise_levels = [float(value) for value in MECHANISM_NOISE_LEVELS_DEG]
    if not noise_levels or any(
        value <= 0.0 or value > MAX_MECHANISM_UNCERTAINTY_DEG
        for value in noise_levels
    ):
        raise ValueError(
            "MECHANISM_NOISE_LEVELS_DEG must contain values within "
            "(0, MAX_MECHANISM_UNCERTAINTY_DEG]."
        )
    if noise_levels != sorted(set(noise_levels)):
        raise ValueError(
            "MECHANISM_NOISE_LEVELS_DEG must be strictly increasing "
            "without duplicates."
        )
    benchmark_noise_levels = [
        float(value) for value in BENCHMARK_NOISE_LEVELS_DEG
    ]
    if (
        benchmark_noise_levels != noise_levels
        or any(value <= 0.0 for value in benchmark_noise_levels)
    ):
        raise ValueError(
            "BENCHMARK_NOISE_LEVELS_DEG must match the configured "
            "nonzero mechanism-noise levels."
        )
    if not PORE_PRESSURE_LEVELS or any(
        not 0.0 <= float(value) <= 1.0
        for value in PORE_PRESSURE_LEVELS
    ):
        raise ValueError(
            "PORE_PRESSURE_LEVELS must lie within [0, 1]."
        )
    if not FRICTION_MU_LEVELS or any(
        not 0.0 <= float(value) <= 1.0
        for value in FRICTION_MU_LEVELS
    ):
        raise ValueError(
            "FRICTION_MU_LEVELS must lie within [0, 1]."
        )
    if not (0.0 <= float(INVERSION_MU_DEFAULT) <= 2.0):
        raise ValueError("INVERSION_MU_DEFAULT must lie within [0, 2].")
    inversion_mu_grid = [float(value) for value in INVERSION_MU_GRID]
    if not inversion_mu_grid or any(not 0.0 <= value <= 2.0 for value in inversion_mu_grid):
        raise ValueError("INVERSION_MU_GRID values must lie within [0, 2].")
    inversion_mu_levels = [float(value) for value in INVERSION_MU_LEVELS]
    if not inversion_mu_levels or any(not 0.0 <= value <= 2.0 for value in inversion_mu_levels):
        raise ValueError("INVERSION_MU_LEVELS must lie within [0, 2].")
    if len(set(round(v, FAST_DECIMALS) for v in inversion_mu_levels)) != len(inversion_mu_levels):
        raise ValueError("INVERSION_MU_LEVELS cannot contain duplicates.")
    if not (
        0.0 <= MIN_MECHANISM_UNCERTAINTY_DEG
        <= DEFAULT_MECHANISM_UNCERTAINTY_DEG
        <= MAX_MECHANISM_UNCERTAINTY_DEG
        <= 90.0
    ):
        raise ValueError(
            "Mechanism-uncertainty limits must satisfy "
            "0 <= min <= default <= max <= 90 degrees."
        )
    if SLIC_PERTURBATION_DRAWS < 1:
        raise ValueError(
            "SLIC_PERTURBATION_DRAWS must be at least 1."
        )
    if CPU_CORE_BUDGET < 1:
        raise ValueError("CPU_CORE_BUDGET must be positive.")
    if PARALLEL_WORKERS < 1 or NUMBA_THREADS_PER_PROCESS < 1:
        raise ValueError(
            "Parallel worker and Numba thread counts must be positive."
        )
    if EFFECTIVE_CPU_THREADS > CPU_CORE_BUDGET:
        raise ValueError(
            "PARALLEL_WORKERS * NUMBA_THREADS_PER_PROCESS cannot exceed "
            "CPU_CORE_BUDGET."
        )
    positive_steps = (
        ONE_STAGE_A_STEP,
        ONE_STAGE_PHI_STEP,
        COARSE_A_STEP,
        COARSE_PHI_STEP,
        REFINE_A_STEP,
        REFINE_PHI_STEP,
    )
    if any(float(step) <= 0.0 for step in positive_steps):
        raise ValueError("All grid-search step sizes must be positive.")
