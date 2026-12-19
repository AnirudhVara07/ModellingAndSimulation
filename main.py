from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from champ.config import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_CSV,
    DEFAULT_RESULTS_CSV,
    DEFAULT_SEED,
    DEFAULT_SIGMA,
    DEFAULT_TAU,
    EXPLORER_SCRIPT,
    PROJECT_ROOT,
)
from champ.pipeline import run_full_pipeline


def launch_explorer(port: int | None = None, output=DEFAULT_RESULTS_CSV) -> int:
    """Launch the Satellite Data Explorer Streamlit application."""
    command = [sys.executable, "-m", "streamlit", "run", str(EXPLORER_SCRIPT)]
    if port is not None:
        command.extend(["--server.port", str(port)])
    command.extend(["--", str(output.resolve())])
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
    parser.add_argument(
        "--start", type=str, default=None, help="Extraction start date/time (default: 2002-05-01)"
    )
    parser.add_argument(
        "--end", type=str, default=None, help="Extraction end date/time (default: 2009-08-01)"
    )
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
    parser.add_argument(
        "--tau",
        type=float,
        default=DEFAULT_TAU,
        help="Altitude SDE correlation time tau in seconds.",
    )
    parser.add_argument(
        "--sigma", type=float, default=DEFAULT_SIGMA, help="Altitude SDE noise amplitude sigma."
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Random seed for altitude decay SDE."
    )
    parser.add_argument("--port", type=int, default=None, help="Optional Streamlit server port.")
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Run the simulation pipeline and save CSVs without launching Streamlit.",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Show the original standalone density and altitude plots.",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Generate residual tables, report and five diagnostic plots.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    results = run_full_pipeline(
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
    if args.diagnostics:
        subprocess.run(
            [sys.executable, "-m", "champ.diagnostics", "--input", str(args.output.resolve())],
            cwd=PROJECT_ROOT,
            check=True,
        )
    if args.plots:
        from champ.plots import plot_results

        plot_results(results)
    if args.no_ui:
        return 0
    return launch_explorer(port=args.port, output=args.output)


if __name__ == "__main__":
    raise SystemExit(main())
