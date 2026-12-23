"""Standalone Matplotlib plots for optional --plots CLI flag."""

import matplotlib.pyplot as plt
import pandas as pd

from champ.columns import (
    OBSERVED_DENSITY_COL,
    PREDICTED_DENSITY_COL,
    SIMULATED_ALTITUDE_COL,
    TIME_COL,
)


def plot_results(results: pd.DataFrame) -> None:
    """Display observed vs predicted density and simulated altitude trajectory."""
    plt.figure(figsize=(12, 5))
    plt.plot(results[TIME_COL], results[OBSERVED_DENSITY_COL], label="CHAMP observations")
    plt.plot(results[TIME_COL], results[PREDICTED_DENSITY_COL], label="Model predictions")
    plt.xlabel(TIME_COL)
    plt.ylabel(OBSERVED_DENSITY_COL)
    plt.title("CHAMP Observed vs Predicted Density")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure()
    times = (pd.to_datetime(results[TIME_COL]) - pd.Timestamp(results[TIME_COL].iloc[0])).dt.total_seconds()
    plt.plot(times / 3600.0, results[SIMULATED_ALTITUDE_COL] / 1000.0)
    plt.xlabel("Elapsed time (hours)")
    plt.ylabel("Simulated altitude (km)")
    plt.grid(True)
    plt.show()
