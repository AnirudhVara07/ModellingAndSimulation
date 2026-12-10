from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

EARTH_RADIUS = 6_371_000.0   # m
EARTH_MU = 3.986004418e14    # m³/s²
CHAMP_C_D = 2.2
CHAMP_AREA = 0.7425          # m², fixed frontal area
CHAMP_MASS = 520.0          # kg


def solve_altitude(data):

    data = (
        data.dropna(subset=["timestamp", "altitude", "predicted_density"])
        .sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
    )

    if len(data) < 2:
        raise ValueError("Need at least two distinct timestamps.")

    first = data.iloc[0]
    h0 = float(first["altitude"])
    start_time = first["timestamp"]

    times = (data["timestamp"] - start_time).dt.total_seconds().to_numpy()
    densities = data["predicted_density"].to_numpy()

    def dhdt(t, state):
        h = state[0]
        rho = np.interp(t, times, densities)

        rate = (
            -(CHAMP_C_D * CHAMP_AREA / CHAMP_MASS)
            * rho
            * np.sqrt(EARTH_MU * (EARTH_RADIUS + h))
        )
        return [rate]

    solution = solve_ivp(dhdt, (0.0, times[-1]), [h0], t_eval=times)

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution.t, solution.y[0]


if __name__ == "__main__":
    
    csv_path = Path(__file__).resolve().parent / "data" / "density_results.csv"
    data = pd.read_csv(csv_path)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)

    times, altitudes = solve_altitude(data)

    plt.plot(times / 3600, altitudes / 1000)
    plt.xlabel("Elapsed time (hours)")
    plt.ylabel("Simulated altitude (km)")
    plt.grid(True)
    plt.show()