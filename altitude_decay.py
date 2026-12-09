from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from calculate_density import atmospheric_density
from calculate_drag import drag_acceleration

EARTH_RADIUS = 6_371_000.0     # m
EARTH_MU_E = 3.986004418e14   # m³/s²


def solve_altitude(initial_position, initial_velocity, times, start_date,
                   conditions_at):
    times = np.asarray(times, dtype=float)
    initial_state = np.concatenate((initial_position, initial_velocity))

    def orbit_ode(elapsed_seconds, state):
        position = state[:3]
        velocity = state[3:]
        radius = np.linalg.norm(position)
        current_date = start_date + timedelta(seconds=elapsed_seconds)

        density = atmospheric_density(
            altitude=radius - EARTH_RADIUS,
            current_date=current_date,
            **conditions_at(current_date, position),
        )

        a_gravity = -EARTH_MU_E * position / radius**3
        a_drag = drag_acceleration(position, velocity, density)

        # First three derivatives are dr/dt, last three are dv/dt.
        return np.concatenate((velocity, a_gravity + a_drag))

    solution = solve_ivp(
        orbit_ode,
        (0.0, times[-1]),
        initial_state,
        t_eval=times,
        rtol=1e-9,
        max_step=60.0,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    altitudes = np.linalg.norm(solution.y[:3], axis=0) - EARTH_RADIUS
    return solution, altitudes


def example_conditions(current_date, position):
    # Fixed inputs for a test run.
    return {
        "daily_solar_flux": 150,
        "average_solar_flux": 145,
        "magnetic_local_time": 14,
        "latitude": 30,
        "longitude": 45,
        "merging_electric_field": 1.6,
    }


if __name__ == "__main__":
    # Example circular polar orbit at 400 km.
    r0 = np.array([EARTH_RADIUS + 400_000.0, 0.0, 0.0])
    v0 = np.array([0.0, 0.0, np.sqrt(EARTH_MU_E / np.linalg.norm(r0))])
    times = np.linspace(0.0, 86_400.0, 241)

    solution, altitudes = solve_altitude(
        r0, v0, times, datetime(2003, 10, 27), example_conditions
    )

    plt.plot(solution.t / 3600, altitudes / 1000)
    plt.xlabel("Elapsed time (hours)")
    plt.ylabel("Altitude (km)")
    plt.grid(True)
    plt.show()