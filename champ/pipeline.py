"""End-to-end CHAMP data preparation, modelling pipeline, and console summary."""

from datetime import datetime
from pathlib import Path

import pandas as pd

from champ import config as cfg
from champ.altitude import add_altitude_simulation
from champ.columns import (
    ALTITUDE_COL,
    CHAMP_SIMULATED_ALTITUDE_COL,
    FIELD_LABELS,
    OBSERVED_DENSITY_COL,
    SIMULATED_ALTITUDE_COL,
    TIME_COL,
    friendly_column_name,
    make_readable_csv,
)
from champ.config import (
    DEFAULT_COMBINED_FIELDS,
    DEFAULT_DATA_ROOT,
    DEFAULT_END,
    DEFAULT_MISSION_CADENCE_SECONDS,
    DEFAULT_PROCESSED_CSV,
    DEFAULT_RESULTS_CSV,
    DEFAULT_SEED,
    DEFAULT_SIGMA,
    DEFAULT_START,
    DEFAULT_TAU,
    MAX_STATISTICS_PCT_ERROR,
    SHORT_WINDOW_DAYS,
)
from champ.drag import add_drag_columns
from champ.processing import extract_champ_data
from champ.simulation import (
    REQUIRED_COLUMNS,
    compute_density_statistics,
    compute_drag_statistics,
    run_density_simulation,
)


def progress(percent: int, stage: str) -> None:
    """Print a simple stage progress bar."""
    filled = percent // 5
    print(f"[{'#' * filled}{'-' * (20 - filled)}] {percent:3d}%  {stage}", flush=True)


def select_model_fields(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep available model inputs in the canonical order for CLI and viewer extraction."""
    return make_readable_csv(raw[[field for field in DEFAULT_COMBINED_FIELDS if field in raw]])


def has_required_model_columns(frame: pd.DataFrame) -> bool:
    """Return True when a DataFrame contains every column required by the density model."""
    canonical = {friendly_column_name(col) for col in frame.columns}
    if OBSERVED_DENSITY_COL not in canonical and FIELD_LABELS["observed_density"] in canonical:
        canonical.add(OBSERVED_DENSITY_COL)
    return all(col in canonical for col in REQUIRED_COLUMNS)


def prepare_champ_data(
    input_csv: Path = DEFAULT_PROCESSED_CSV,
    data_root: Path = DEFAULT_DATA_ROOT,
    start: datetime | None = None,
    end: datetime | None = None,
    product: str = "combined",
    force_extract: bool = False,
    sample_every_seconds: int | None = None,
) -> pd.DataFrame:
    """Load processed CHAMP CSV if complete, otherwise extract it from the local archive."""
    need_extract = (
        force_extract
        or start is not None
        or end is not None
        or sample_every_seconds is not None
        or not input_csv.is_file()
    )
    if not need_extract:
        existing = pd.read_csv(input_csv)
        if has_required_model_columns(existing):
            print(f"Loaded existing processed CHAMP data from {input_csv.name} ({len(existing):,} rows).")
            return existing
        canonical = {friendly_column_name(c) for c in existing.columns}
        missing = [col for col in REQUIRED_COLUMNS if col not in canonical]
        print(
            f"Existing {input_csv.name} is missing model inputs ({', '.join(missing)}). "
            "Re-extracting from local CHAMP archive..."
        )

    if not data_root.is_dir():
        raise FileNotFoundError(
            f"CHAMP data folder not found at {data_root}. "
            "Either provide a complete processed CSV via --input or place the archive in champ_data/."
        )

    extract_start = start or DEFAULT_START
    extract_end = end or DEFAULT_END
    span_days = (pd.Timestamp(extract_end) - pd.Timestamp(extract_start)).total_seconds() / 86400.0
    cadence = (
        sample_every_seconds
        if sample_every_seconds is not None
        else (DEFAULT_MISSION_CADENCE_SECONDS if span_days > SHORT_WINDOW_DAYS else 30)
    )
    cadence_label = f"{cadence // 60} min" if cadence >= 60 and cadence % 60 == 0 else f"{cadence} s"
    print(f"Extracting CHAMP ({product}) + OMNI2 from {extract_start} to {extract_end} (cadence: {cadence_label})...")
    readable = select_model_fields(
        extract_champ_data(data_root, extract_start, extract_end, product=product, sample_every_seconds=cadence)
    )
    input_csv.parent.mkdir(parents=True, exist_ok=True)
    readable.to_csv(input_csv, index=False)
    print(f"      Saved {len(readable):,} rows to {input_csv.name}.")
    return readable


def run_models(
    processed_data: pd.DataFrame,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed=DEFAULT_SEED,
    *,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Run CH-Therm-2018 density, atmospheric drag, and altitude decay using A_eff(alpha)."""
    if show_progress:
        progress(20, "Density")
    results = run_density_simulation(
        processed_data,
        density_scale=cfg.DENSITY_SCALE,
        density_offset=cfg.DENSITY_OFFSET,
    )
    if results.empty:
        raise ValueError(
            "No rows remained after filtering to the CH-Therm-2018 valid range "
            "(altitude 310–470 km, dates 2000-08-01 to 2009-08-01, non-null space-weather inputs)."
        )
    if show_progress:
        progress(40, "Drag acceleration")
    results = add_drag_columns(
        results,
        c_d=cfg.CHAMP.C_D,
        cx=cfg.CHAMP_CX,
        cy=cfg.CHAMP_CY,
        mass=cfg.CHAMP.MASS,
    )
    if show_progress:
        progress(60, "Altitude decay")
    results = add_altitude_simulation(
        results,
        tau=tau,
        sigma=sigma,
        seed=seed,
        c_d=cfg.CHAMP_C_D,
        cx=cfg.CHAMP_CX,
        cy=cfg.CHAMP_CY,
        mass=cfg.CHAMP_MASS,
        altitude_offset=cfg.CHAMP_ALTITUDE_OFFSET,
        segment_params=cfg.CHAMP_SEGMENT_PARAMS,
    )
    return make_readable_csv(results)


def summarize_results(results: pd.DataFrame) -> None:
    """Print a concise summary comparing CHAMP observations and model outputs."""
    stats = compute_density_statistics(results, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)
    print("\n=== CHAMP Observations vs Our Model Summary ===")
    print(f"Effective area     : A_eff = {cfg.CHAMP_CX:.4f}*cos(a) + {cfg.CHAMP_CY:.4f}*sin(a) m²")
    print(f"Rows modelled      : {len(results):,}")
    print(
        f"Stats rows (≤{MAX_STATISTICS_PCT_ERROR:.0f}%) : {stats['used_count']:,} "
        f"(cropped {stats['excluded_count']:,} rows with |error| > {MAX_STATISTICS_PCT_ERROR:.0f}%)"
    )
    print(f"Time span          : {results[TIME_COL].iloc[0]} -> {results[TIME_COL].iloc[-1]}")
    print(f"CHAMP mean density : {stats['mean_obs']:.3e} kg/m³")
    print(f"Model mean density : {stats['mean_pred']:.3e} kg/m³ ({stats['bias_pct']:+.2f}% bias)")
    print(f"Density RMSE / MAE : {stats['rmse']:.3e} / {stats['mae']:.3e} kg/m³")
    print(
        f"Density MAPE / MPE : {stats['mape']:.2f}% / {stats['mpe']:+.2f}% "
        f"(r = {stats['corr']:.3f}, R² = {stats['r2']:.3f})"
    )

    if ALTITUDE_COL in results.columns and SIMULATED_ALTITUDE_COL in results.columns:
        obs_alt = pd.to_numeric(results[ALTITUDE_COL], errors="coerce")
        sim_alt = pd.to_numeric(results[SIMULATED_ALTITUDE_COL], errors="coerce")
        print(f"CHAMP altitude     : {obs_alt.iloc[0] / 1000:.3f} -> {obs_alt.iloc[-1] / 1000:.3f} km")
        print(
            f"Model altitude     : {sim_alt.iloc[0] / 1000:.3f} -> {sim_alt.iloc[-1] / 1000:.3f} km "
            f"(decay {(sim_alt.iloc[-1] - sim_alt.iloc[0]):.1f} m)"
        )
        if CHAMP_SIMULATED_ALTITUDE_COL in results.columns:
            champ_sim_alt = pd.to_numeric(results[CHAMP_SIMULATED_ALTITUDE_COL], errors="coerce")
            print(
                f"CHAMP-rho decay    : {champ_sim_alt.iloc[0] / 1000:.3f} -> {champ_sim_alt.iloc[-1] / 1000:.3f} km "
                f"(decay {(champ_sim_alt.iloc[-1] - champ_sim_alt.iloc[0]):.1f} m)"
            )

    drag_stats = compute_drag_statistics(results, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)
    if drag_stats is not None and drag_stats["used_count"] > 0:
        print(f"CHAMP mean drag    : {drag_stats['mean_obs']:.3e} m/s²")
        print(
            f"Model mean drag    : {drag_stats['mean_pred']:.3e} m/s² "
            f"(RMSE {drag_stats['rmse']:.3e}, r = {drag_stats['corr']:.3f})"
        )
    print("===============================================\n")


def run_full_pipeline(
    input_csv: Path = DEFAULT_PROCESSED_CSV,
    output_csv: Path = DEFAULT_RESULTS_CSV,
    data_root: Path = DEFAULT_DATA_ROOT,
    start: datetime | None = None,
    end: datetime | None = None,
    product: str = "combined",
    force_extract: bool = False,
    sample_every_seconds: int | None = None,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed=DEFAULT_SEED,
) -> pd.DataFrame:
    """Execute extraction (if needed), density simulation, drag, and altitude decay."""
    progress(0, "Preparing CHAMP data")
    processed = prepare_champ_data(
        input_csv=input_csv,
        data_root=data_root,
        start=start,
        end=end,
        product=product,
        force_extract=force_extract,
        sample_every_seconds=sample_every_seconds,
    )
    results = run_models(processed, tau, sigma, seed, show_progress=True)
    progress(90, f"Saving {output_csv.name}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_csv, index=False)
    progress(100, "Simulation complete")
    summarize_results(results)
    return results
