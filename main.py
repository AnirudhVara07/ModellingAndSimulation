from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from altitude_decay import (
    ALTITUDE_COL,
    CHAMP_SIMULATED_ALTITUDE_COL,
    SIMULATED_ALTITUDE_COL,
    add_altitude_simulation,
)
from calculate_drag import add_drag_columns
from champ_data_processing import (
    FIELD_LABELS,
    extract_champ_data,
    friendly_column_name,
    make_readable_csv,
)
from density_simulation import (
    MAX_STATISTICS_PCT_ERROR,
    OBSERVED_DENSITY_COL,
    REQUIRED_COLUMNS,
    TIME_COL,
    compute_density_statistics,
    compute_drag_statistics,
    run_density_simulation,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "champ_data"
DEFAULT_PROCESSED_CSV = PROJECT_ROOT / "processed_champ_data.csv"
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "density_results.csv"
EXPLORER_SCRIPT = PROJECT_ROOT / "streamlit_test.py"

DEFAULT_START = datetime(2002, 5, 1, 0, 0, 0)
DEFAULT_END = datetime(2009, 8, 1, 0, 0, 0)
DEFAULT_MISSION_CADENCE_SECONDS = 1800  # 30-minute cadence for the full 7.25-year mission
SHORT_WINDOW_DAYS = 14

DEFAULT_COMBINED_FIELDS = [
    "time",
    "alt",
    "density",
    "lat",
    "lon",
    "mlt",
    "x_km",
    "y_km",
    "z_km",
    "vx_m_s",
    "vy_m_s",
    "vz_m_s",
    "daily_solar_flux",
    "average_solar_flux",
    "merging_electric_field",
]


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
            print(f"[1/4] Loaded existing processed CHAMP data from {input_csv.name} ({len(existing):,} rows).")
            return existing
        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in {friendly_column_name(c) for c in existing.columns}
        ]
        print(
            f"[1/4] Existing {input_csv.name} is missing model inputs ({', '.join(missing)}). "
            "Re-extracting from local CHAMP archive..."
        )
        need_extract = True

    if not data_root.is_dir():
        raise FileNotFoundError(
            f"CHAMP data folder not found at {data_root}. "
            "Either provide a complete processed CSV via --input or place the archive in champ_data/."
        )

    extract_start = start or DEFAULT_START
    extract_end = end or DEFAULT_END
    span_days = (pd.Timestamp(extract_end) - pd.Timestamp(extract_start)).total_seconds() / 86400.0
    if sample_every_seconds is None:
        cadence = DEFAULT_MISSION_CADENCE_SECONDS if span_days > SHORT_WINDOW_DAYS else 30
    else:
        cadence = sample_every_seconds

    cadence_label = f"{cadence // 60} min" if cadence >= 60 and cadence % 60 == 0 else f"{cadence} s"
    print(
        f"[1/4] Extracting CHAMP ({product}) + NASA OMNI2 data from {extract_start} to {extract_end} "
        f"(cadence: {cadence_label})..."
    )
    extracted = extract_champ_data(
        data_root,
        extract_start,
        extract_end,
        product=product,
        sample_every_seconds=cadence,
    )

    keep_fields = [field for field in DEFAULT_COMBINED_FIELDS if field in extracted.columns]
    extracted = extracted[keep_fields].copy()
    readable = make_readable_csv(extracted)
    readable.to_csv(input_csv, index=False)
    print(f"      Saved {len(readable):,} rows to {input_csv.name}.")
    return readable


def run_models(
    processed_data: pd.DataFrame,
    tau: float = 300.0,
    sigma: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Run CH-Therm-2018 density, atmospheric drag, and altitude decay models on CHAMP data."""
    results = run_density_simulation(processed_data)
    if results.empty:
        raise ValueError(
            "No rows remained after filtering to the CH-Therm-2018 valid range "
            "(altitude 310–470 km, dates 2000-08-01 to 2009-08-01, non-null space-weather inputs)."
        )
    results = add_drag_columns(results)
    results = add_altitude_simulation(results, tau=tau, sigma=sigma, seed=seed)
    return make_readable_csv(results)


def summarize_results(results: pd.DataFrame) -> None:
    """Print a concise summary comparing CHAMP observations and our model outputs."""
    stats = compute_density_statistics(results, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)

    print("\n=== CHAMP Observations vs Our Model Summary ===")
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
    tau: float = 300.0,
    sigma: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Execute extraction (if needed), density simulation, drag, and altitude decay."""
    processed = prepare_champ_data(
        input_csv=input_csv,
        data_root=data_root,
        start=start,
        end=end,
        product=product,
        force_extract=force_extract,
        sample_every_seconds=sample_every_seconds,
    )

    print("[2/4] Running CH-Therm-2018 neutral density model...")
    results = run_density_simulation(processed)
    if results.empty:
        raise ValueError(
            "No valid rows remained after CH-Therm-2018 range filtering "
            "(310–470 km altitude, 2000-08-01 to 2009-08-01)."
        )

    print("[3/4] Computing atmospheric drag acceleration and orbital altitude decay...")
    results = add_drag_columns(results)
    results = add_altitude_simulation(results, tau=tau, sigma=sigma, seed=seed)
    results = make_readable_csv(results)

    print(f"[4/4] Saving combined CHAMP & model results to {output_csv.name}...")
    results.to_csv(output_csv, index=False)
    summarize_results(results)
    return results


def launch_explorer(port: int | None = None) -> int:
    """Launch the Satellite Data Explorer Streamlit application."""
    command = [sys.executable, "-m", "streamlit", "run", str(EXPLORER_SCRIPT)]
    if port is not None:
        command.extend(["--server.port", str(port)])
    print(f"Launching Satellite Data Explorer ({EXPLORER_SCRIPT.name})...")
    completed = subprocess.run(command, cwd=str(PROJECT_ROOT))
    return completed.returncode


def _parse_datetime(value: str | None) -> datetime | None:
    if value is None:
        return None
    return pd.Timestamp(value).to_pydatetime()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full CHAMP extraction, CH-Therm-2018 density, drag acceleration, "
            "and orbital altitude decay pipeline, then open the Satellite Data Explorer."
        )
    )
    parser.add_argument("--start", type=str, default=None, help="Extraction start date/time (default: 2002-05-01)")
    parser.add_argument("--end", type=str, default=None, help="Extraction end date/time (default: 2009-08-01)")
    parser.add_argument(
        "--cadence",
        type=int,
        default=None,
        help="Sampling interval in seconds (default: 1800s / 30 min for ranges > 14 days, 30s for shorter ranges).",
    )
    parser.add_argument(
        "--product",
        choices=["combined", "tnd"],
        default="combined",
        help="CHAMP archive product to extract when generating processed_champ_data.csv (default: combined).",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Force fresh extraction from champ_data/ even if processed_champ_data.csv is already complete.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_PROCESSED_CSV,
        help=f"Processed CHAMP CSV path (default: {DEFAULT_PROCESSED_CSV.name}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_CSV,
        help=f"Output model results CSV path (default: {DEFAULT_RESULTS_CSV.name}).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Local CHAMP archive root folder (default: {DEFAULT_DATA_ROOT.name}).",
    )
    parser.add_argument("--tau", type=float, default=300.0, help="Altitude SDE correlation time tau in seconds.")
    parser.add_argument("--sigma", type=float, default=0.05, help="Altitude SDE noise amplitude sigma.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for altitude decay SDE.")
    parser.add_argument("--port", type=int, default=None, help="Optional Streamlit server port.")
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Run the simulation pipeline and save CSVs without launching Streamlit.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_full_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        data_root=args.data_root,
        start=_parse_datetime(args.start),
        end=_parse_datetime(args.end),
        product=args.product,
        force_extract=args.extract,
        sample_every_seconds=args.cadence,
        tau=args.tau,
        sigma=args.sigma,
        seed=args.seed,
    )
    if args.no_ui:
        return 0
    return launch_explorer(port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
