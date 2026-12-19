import matplotlib.pyplot as plt
import pandas as pd

from champ.columns import (
    OBSERVED_DENSITY_COL,
    PREDICTED_DENSITY_COL,
    SIMULATED_ALTITUDE_COL,
    TIME_COL,
)


def plot_results(results):
    """Display observed and predicted densities and the default altitude trajectory."""
    plt.figure(figsize=(12, 5))

    plt.plot(
        results[TIME_COL],
        results[OBSERVED_DENSITY_COL],
        label="CHAMP observations",
    )

    plt.plot(
        results[TIME_COL],
        results[PREDICTED_DENSITY_COL],
        label="Model predictions",
    )

    plt.xlabel(TIME_COL)
    plt.ylabel(OBSERVED_DENSITY_COL)
    plt.title("CHAMP Observed vs Predicted Density")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.figure()
    times = (
        pd.to_datetime(results[TIME_COL]) - pd.Timestamp(results[TIME_COL].iloc[0])
    ).dt.total_seconds()
    altitudes = results[SIMULATED_ALTITUDE_COL]
    plt.plot(times / 3600, altitudes / 1000)
    plt.xlabel("Elapsed time (hours)")
    plt.ylabel("Simulated altitude (km)")
    plt.grid(True)
    plt.show()
