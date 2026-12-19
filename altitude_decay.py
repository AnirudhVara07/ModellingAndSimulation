from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp

from champ_data_processing import FIELD_LABELS, friendly_column_name

PROJECT_ROOT = Path(__file__).resolve().parent

TIME_COL = FIELD_LABELS["time"]
ALTITUDE_COL = FIELD_LABELS["alt"]
LATITUDE_COL = FIELD_LABELS.get("lat", friendly_column_name("lat"))
PREDICTED_DENSITY_COL = FIELD_LABELS["predicted_density"]
OBSERVED_DENSITY_COL = FIELD_LABELS["density"]
SIMULATED_ALTITUDE_COL = FIELD_LABELS["simulated_altitude"]
CHAMP_SIMULATED_ALTITUDE_COL = FIELD_LABELS["champ_simulated_altitude"]
ALTITUDE_ERROR_COL = FIELD_LABELS["altitude_error"]

EARTH_RADIUS = 6_371_000.0   # m
EARTH_MU = 3.986004418e14    # m³/s²
CHAMP_C_D = 2.5
CHAMP_AREA = 0.7425     # m², official CHAMP frontal cross-sectional area

CHAMP_MASS = 520.0           # kg

EARTH_EQ_RADIUS = 6_378_137.0           # m (WGS84 equatorial radius)
EARTH_FLATTENING = 1.0 / 298.257223563  # WGS84 flattening
EARTH_J2 = 1.08262668e-3                # Earth J2 zonal harmonic
CHAMP_INCLINATION = np.deg2rad(87.2)    # rad

# Manual CHAMP orbit-raising maneuvers: (UTC date, altitude boost in meters).
# Adjust dates/heights if needed to match the exact daily-mean jumps in your CSV.
CHAMP_MANEUVERS = [
    ("2002-06-10", 13_000.0),  # June 2002 reboost
    ("2002-12-10", 16_000.0),  # Dec 2002 reboost
    ("2006-03-27", 18_500.0),  # Mar 2006 reboost (main mid-mission shift)
    ("2009-03-27", 10_000.0),  # Mar 2009 reboost
]


def add_orbital_oscillations(
    times,
    h_mean,
    eccentricity=0.0006,
    inclination=CHAMP_INCLINATION,
    m0=0.0,
    omega0=0.0,
    lat_deg=None,
):
    """Superimpose WGS84 oblateness, J2, and eccentricity oscillations onto mean altitude (m)."""
    times = np.asarray(times, dtype=float)
    h_mean = np.asarray(h_mean, dtype=float)

    sin2_i = np.sin(inclination) ** 2
    r_mean_surface = EARTH_EQ_RADIUS * (1.0 - 0.5 * EARTH_FLATTENING * sin2_i)
    a = np.maximum(h_mean + r_mean_surface, 1.0)

    # Mean motion n(t) and J2 apsidal precession omega_dot(t)
    n = np.sqrt(EARTH_MU / a**3)
    omega_dot = (
        0.75
        * n
        * EARTH_J2
        * (EARTH_EQ_RADIUS / a) ** 2
        * (5.0 * np.cos(inclination) ** 2 - 1.0)
    )

    M = m0 + cumulative_trapezoid(n, times, initial=0.0)
    omega = omega0 + cumulative_trapezoid(omega_dot, times, initial=0.0)
    u = omega + M

    # Earth oblateness + J2 short-period perturbation (~18.1 km peak-to-peak for CHAMP)
    dh_oblate_j2_analytic = (
        (EARTH_J2 * EARTH_EQ_RADIUS**2) / (4.0 * a)
        - 0.5 * EARTH_EQ_RADIUS * EARTH_FLATTENING
    ) * sin2_i * np.cos(2.0 * u)

    if lat_deg is not None:
        # Use observed latitude where available so oblateness stays phase-locked with CHAMP
        lat_arr = np.asarray(lat_deg, dtype=float)
        sin2_lat = np.sin(np.deg2rad(lat_arr)) ** 2
        dh_oblate_j2_lat = (
            EARTH_EQ_RADIUS * EARTH_FLATTENING - (EARTH_J2 * EARTH_EQ_RADIUS**2) / (2.0 * a)
        ) * (sin2_lat - 0.5 * sin2_i)
        dh_oblate_j2 = np.where(np.isfinite(lat_arr), dh_oblate_j2_lat, dh_oblate_j2_analytic)
    else:
        dh_oblate_j2 = dh_oblate_j2_analytic

    # Eccentricity swing (~8 km peak-to-peak at e=0.0006; ~38 km at e=0.0028)
    dh_ecc = -a * eccentricity * np.cos(M)

    return h_mean + dh_oblate_j2 + dh_ecc


def solve_altitude(
    data,
    density_column=PREDICTED_DENSITY_COL,
    tau=300.0,
    sigma=0.05,
    initial_error=0.0,
    seed=42,
    maneuvers=CHAMP_MANEUVERS,
    include_oscillations=True,
    c_d=CHAMP_C_D,
    area=CHAMP_AREA,
    mass=CHAMP_MASS,
):
    data = data.rename(columns={col: friendly_column_name(col) for col in data.columns}).copy()
    density_col = friendly_column_name(density_column)

    if density_col not in data.columns and OBSERVED_DENSITY_COL in data.columns:
        density_col = OBSERVED_DENSITY_COL

    data[TIME_COL] = pd.to_datetime(data[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    data[ALTITUDE_COL] = pd.to_numeric(data[ALTITUDE_COL], errors="coerce")
    data[density_col] = pd.to_numeric(data[density_col], errors="coerce")

    data = (
        data.dropna(subset=[TIME_COL, ALTITUDE_COL, density_col])
        .sort_values(TIME_COL)
        .drop_duplicates(subset=TIME_COL)
    )

    if len(data) < 2:
        raise ValueError("Need at least two distinct timestamps.")

    start_time = data[TIME_COL].iloc[0]
    times = (data[TIME_COL] - start_time).dt.total_seconds().to_numpy()
    densities = data[density_col].to_numpy()
    lat_deg = (
        pd.to_numeric(data[LATITUDE_COL], errors="coerce").to_numpy()
        if LATITUDE_COL in data.columns
        else None
    )

    # Initialize mean altitude over the first day (or first orbit for short runs)
    # so the simulation does not start biased by a single pole/equator sample.
    init_window = 86_400.0 if times[-1] >= 86_400.0 else 5_600.0
    first_window = data.loc[times <= init_window, ALTITUDE_COL]
    h0 = float(first_window.mean()) if not first_window.empty else float(data[ALTITUDE_COL].iloc[0])

    def SDE(time, tau, sigma, initial_error=0.0, seed=None):
        if tau <= 0 or sigma < 0:
            raise ValueError("tau must be positive and sigma non-negative")

        rng = np.random.default_rng(seed)
        dt = np.diff(time, prepend=time[0])

        epsilon = np.zeros_like(time, dtype=float)
        epsilon[0] = initial_error

        # Exact Ornstein-Uhlenbeck transition keeps the SDE stable across any time gap.
        for i in range(1, len(time)):
            decay = np.exp(-dt[i] / tau)
            std = sigma * np.sqrt(max(0.0, 1.0 - decay * decay))
            epsilon[i] = epsilon[i - 1] * decay + std * rng.normal()
        return epsilon

    epsilon = SDE(
        times,
        tau=tau,
        sigma=sigma,
        initial_error=initial_error,
        seed=seed,
    )

    density_perturbed = densities * np.exp(epsilon)

    def dhdt(t, state):
        h = max(state[0], -EARTH_RADIUS + 1.0)
        rho = np.interp(t, times, density_perturbed)
        rate = -(c_d * area / mass) * rho * np.sqrt(EARTH_MU * (EARTH_RADIUS + h))
        return [rate]

    # Collect manual thruster maneuvers falling inside this simulation window
    events = []
    for date_str, delta_h in (maneuvers or []):
        t_burn = (pd.Timestamp(date_str) - start_time).total_seconds()
        if 0.0 < t_burn < times[-1]:
            events.append((t_burn, float(delta_h)))
    events.sort(key=lambda item: item[0])

    # Integrate segment by segment, applying each manual altitude boost at its burn date
    h_mean = np.empty_like(times, dtype=float)
    t_curr = 0.0
    h_curr = h0

    for t_burn, delta_h in events:
        if t_burn > t_curr:
            sol = solve_ivp(dhdt, (t_curr, t_burn), [h_curr], dense_output=True)
            mask = (times >= t_curr) & (times < t_burn)
            if np.any(mask):
                h_mean[mask] = sol.sol(times[mask])[0]
            h_curr = float(sol.y[0, -1])
            t_curr = t_burn
        h_curr += delta_h

    sol = solve_ivp(dhdt, (t_curr, times[-1]), [h_curr], dense_output=True)
    mask = times >= t_curr
    if np.any(mask):
        h_mean[mask] = sol.sol(times[mask])[0]

    if not include_oscillations:
        return times, h_mean

    # Natural circularization from early-mission eccentricity toward the ~26 km late band
    e_t = 0.0006 + (0.0028 - 0.0006) * np.exp(-times / (1.5 * 365.25 * 86_400.0))

    h_oscillating = add_orbital_oscillations(
        times,
        h_mean,
        eccentricity=e_t,
        lat_deg=lat_deg,
    )

    return times, h_oscillating


def add_altitude_simulation(
    data: pd.DataFrame,
    tau: float = 300.0,
    sigma: float = 0.05,
    seed: int = 42,
    maneuvers=CHAMP_MANEUVERS,
    include_oscillations: bool = True,
    c_d: float = CHAMP_C_D,
    area: float = CHAMP_AREA,
    mass: float = CHAMP_MASS,
) -> pd.DataFrame:
    """Append simulated altitude columns from model-predicted and CHAMP observed densities."""
    output = data.rename(columns={col: friendly_column_name(col) for col in data.columns}).copy()
    if TIME_COL not in output.columns or ALTITUDE_COL not in output.columns:
        return output

    parsed_times = pd.to_datetime(output[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    output["_sim_time_key"] = parsed_times

    def _run_and_map(density_col: str) -> pd.Series | None:
        if density_col not in output.columns:
            return None
        valid = output.copy()
        valid[ALTITUDE_COL] = pd.to_numeric(valid[ALTITUDE_COL], errors="coerce")
        valid[density_col] = pd.to_numeric(valid[density_col], errors="coerce")
        valid = (
            valid.dropna(subset=["_sim_time_key", ALTITUDE_COL, density_col])
            .sort_values("_sim_time_key")
            .drop_duplicates(subset="_sim_time_key")
        )
        if len(valid) < 2:
            return None
        _, altitudes = solve_altitude(
            valid,
            density_column=density_col,
            tau=tau,
            sigma=sigma,
            seed=seed,
            maneuvers=maneuvers,
            include_oscillations=include_oscillations,
            c_d=c_d,
            area=area,
            mass=mass,
        )
        mapping = pd.Series(altitudes, index=valid["_sim_time_key"])
        return output["_sim_time_key"].map(mapping)

    if PREDICTED_DENSITY_COL in output.columns:
        sim_pred = _run_and_map(PREDICTED_DENSITY_COL)
        if sim_pred is not None:
            output[SIMULATED_ALTITUDE_COL] = sim_pred
            output[ALTITUDE_ERROR_COL] = (
                output[SIMULATED_ALTITUDE_COL] - pd.to_numeric(output[ALTITUDE_COL], errors="coerce")
            )

    if OBSERVED_DENSITY_COL in output.columns:
        sim_obs = _run_and_map(OBSERVED_DENSITY_COL)
        if sim_obs is not None:
            if SIMULATED_ALTITUDE_COL not in output.columns:
                output[SIMULATED_ALTITUDE_COL] = sim_obs
                output[ALTITUDE_ERROR_COL] = (
                    output[SIMULATED_ALTITUDE_COL] - pd.to_numeric(output[ALTITUDE_COL], errors="coerce")
                )
            else:
                output[CHAMP_SIMULATED_ALTITUDE_COL] = sim_obs

    return output.drop(columns=["_sim_time_key"])


def optimize_drag_parameters(
    data: pd.DataFrame,
    target: str = "c_d",
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float = CHAMP_AREA,
    mass: float = CHAMP_MASS,
    density_column: str = PREDICTED_DENSITY_COL,
    tau: float = 300.0,
    sigma: float = 0.05,
    seed: int = 42,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
) -> dict:
    """Coarse-to-fine search for one constant ('c_d', 'mass', or 'area') to 5 s.f. minimizing altitude RMSE."""
    target_key = target.lower().strip()
    bounds_map = {
        "c_d": (float(c_d_min), float(c_d_max)),
        "mass": (450.0, 600.0),
        "area": (0.5, 1.5),
    }
    if target_key not in bounds_map:
        raise ValueError(f"Unsupported optimization target: {target!r}. Use 'c_d', 'mass', or 'area'.")

    prepared = data.rename(columns={col: friendly_column_name(col) for col in data.columns}).copy()
    density_col = friendly_column_name(density_column)
    if density_col not in prepared.columns and OBSERVED_DENSITY_COL in prepared.columns:
        density_col = OBSERVED_DENSITY_COL

    prepared[TIME_COL] = pd.to_datetime(prepared[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    prepared[ALTITUDE_COL] = pd.to_numeric(prepared[ALTITUDE_COL], errors="coerce")
    prepared[density_col] = pd.to_numeric(prepared[density_col], errors="coerce")

    valid = (
        prepared.dropna(subset=[TIME_COL, ALTITUDE_COL, density_col])
        .sort_values(TIME_COL)
        .drop_duplicates(subset=TIME_COL)
    )
    if len(valid) < 2:
        raise ValueError("Need at least two distinct timestamps to optimize drag parameters.")

    obs_alt = valid[ALTITUDE_COL].to_numpy(dtype=float)

    _, baseline_sim = solve_altitude(
        valid,
        density_column=density_col,
        tau=tau,
        sigma=sigma,
        seed=seed,
        maneuvers=maneuvers,
        include_oscillations=False,
        c_d=c_d,
        area=area,
        mass=mass,
    )
    baseline_rmse_m = float(np.sqrt(np.mean((baseline_sim - obs_alt) ** 2)))

    n_passes = 6
    points_per_pass = 15
    total = n_passes * points_per_pass
    low, high = bounds_map[target_key]
    bound_low, bound_high = low, high
    seen: dict[float, dict] = {}
    step = 0

    for _ in range(n_passes):
        candidates = np.linspace(low, high, points_per_pass)
        pass_best_val = float(candidates[0])
        pass_best_rmse = float("inf")
        span = high - low

        for raw_val in candidates:
            val = float(f"{float(raw_val):.5g}")
            if val in seen:
                rmse_m = seen[val]["rmse_m"]
            else:
                cur_cd = val if target_key == "c_d" else float(c_d)
                cur_area = val if target_key == "area" else float(area)
                cur_mass = val if target_key == "mass" else float(mass)
                _, h_sim = solve_altitude(
                    valid,
                    density_column=density_col,
                    tau=tau,
                    sigma=sigma,
                    seed=seed,
                    maneuvers=maneuvers,
                    include_oscillations=False,
                    c_d=cur_cd,
                    area=cur_area,
                    mass=cur_mass,
                )
                diff = h_sim - obs_alt
                rmse_m = float(np.sqrt(np.mean(diff ** 2)))
                mae_m = float(np.mean(np.abs(diff)))
                seen[val] = {
                    "CHAMP_C_D": cur_cd,
                    "CHAMP_AREA": cur_area,
                    "CHAMP_MASS": cur_mass,
                    "C_D_x_Area": float(f"{cur_cd * cur_area:.5g}"),
                    "rmse_m": rmse_m,
                    "mae_m": mae_m,
                }
            if rmse_m < pass_best_rmse:
                pass_best_rmse = rmse_m
                pass_best_val = val
            step += 1
            if progress_callback is not None:
                progress_callback(step, total)

        half_width = max(span / (points_per_pass - 1) * 1.5, 1e-5)
        low = max(bound_low, pass_best_val - half_width)
        high = min(bound_high, pass_best_val + half_width)

    results = (
        pd.DataFrame(list(seen.values()))
        .sort_values("rmse_m", ascending=True)
        .reset_index(drop=True)
    )
    best = results.iloc[0]
    best_c_d = float(f"{float(best['CHAMP_C_D']):.5g}")
    best_area = float(f"{float(best['CHAMP_AREA']):.5g}")
    best_mass = float(f"{float(best['CHAMP_MASS']):.5g}")
    best_value = {"c_d": best_c_d, "area": best_area, "mass": best_mass}[target_key]
    return {
        "target": target_key,
        "best_value": best_value,
        "best_c_d": best_c_d,
        "best_area": best_area,
        "best_mass": best_mass,
        "fixed_area": best_area,
        "best_product": float(f"{best_c_d * best_area:.5g}"),
        "best_rmse_m": float(best["rmse_m"]),
        "best_mae_m": float(best["mae_m"]),
        "baseline_rmse_m": baseline_rmse_m,
        "results": results,
    }


def optimize_cumulative_decay(
    data: pd.DataFrame,
    target: str = "c_d",
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float = CHAMP_AREA,
    mass: float = CHAMP_MASS,
    tau: float = 300.0,
    sigma: float = 0.05,
    seed: int = 42,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
) -> dict:
    """Coarse-to-fine search for one constant ('c_d', 'mass', or 'area') to 5 s.f. matching cumulative decay vs CHAMP-density decay."""
    target_key = target.lower().strip()
    bounds_map = {
        "c_d": (float(c_d_min), float(c_d_max)),
        "mass": (450.0, 600.0),
        "area": (0.5, 1.5),
    }
    if target_key not in bounds_map:
        raise ValueError(f"Unsupported optimization target: {target!r}. Use 'c_d', 'mass', or 'area'.")

    prepared = data.rename(columns={col: friendly_column_name(col) for col in data.columns}).copy()
    for req_col in (TIME_COL, ALTITUDE_COL, PREDICTED_DENSITY_COL, OBSERVED_DENSITY_COL):
        if req_col not in prepared.columns:
            raise ValueError(f"Missing required column for cumulative decay optimization: {req_col}")

    prepared[TIME_COL] = pd.to_datetime(prepared[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    prepared[ALTITUDE_COL] = pd.to_numeric(prepared[ALTITUDE_COL], errors="coerce")
    prepared[PREDICTED_DENSITY_COL] = pd.to_numeric(prepared[PREDICTED_DENSITY_COL], errors="coerce")
    prepared[OBSERVED_DENSITY_COL] = pd.to_numeric(prepared[OBSERVED_DENSITY_COL], errors="coerce")

    valid = (
        prepared.dropna(subset=[TIME_COL, ALTITUDE_COL, PREDICTED_DENSITY_COL, OBSERVED_DENSITY_COL])
        .sort_values(TIME_COL)
        .drop_duplicates(subset=TIME_COL)
    )
    if len(valid) < 2:
        raise ValueError("Need at least two distinct timestamps to optimize cumulative decay.")

    _, h_ref = solve_altitude(
        valid,
        density_column=OBSERVED_DENSITY_COL,
        tau=tau,
        sigma=sigma,
        seed=seed,
        maneuvers=maneuvers,
        include_oscillations=False,
        c_d=CHAMP_C_D,
        area=CHAMP_AREA,
        mass=CHAMP_MASS,
    )
    ref_decay = h_ref - h_ref[0]

    _, h_base = solve_altitude(
        valid,
        density_column=PREDICTED_DENSITY_COL,
        tau=tau,
        sigma=sigma,
        seed=seed,
        maneuvers=maneuvers,
        include_oscillations=False,
        c_d=c_d,
        area=area,
        mass=mass,
    )
    baseline_rmse_m = float(np.sqrt(np.mean(((h_base - h_base[0]) - ref_decay) ** 2)))

    n_passes = 6
    points_per_pass = 15
    total = n_passes * points_per_pass
    low, high = bounds_map[target_key]
    bound_low, bound_high = low, high
    seen: dict[float, dict] = {}
    step = 0

    for _ in range(n_passes):
        candidates = np.linspace(low, high, points_per_pass)
        pass_best_val = float(candidates[0])
        pass_best_rmse = float("inf")
        span = high - low

        for raw_val in candidates:
            val = float(f"{float(raw_val):.5g}")
            if val in seen:
                rmse_m = seen[val]["rmse_m"]
            else:
                cur_cd = val if target_key == "c_d" else float(c_d)
                cur_area = val if target_key == "area" else float(area)
                cur_mass = val if target_key == "mass" else float(mass)
                _, h_sim = solve_altitude(
                    valid,
                    density_column=PREDICTED_DENSITY_COL,
                    tau=tau,
                    sigma=sigma,
                    seed=seed,
                    maneuvers=maneuvers,
                    include_oscillations=False,
                    c_d=cur_cd,
                    area=cur_area,
                    mass=cur_mass,
                )
                diff = (h_sim - h_sim[0]) - ref_decay
                rmse_m = float(np.sqrt(np.mean(diff ** 2)))
                mae_m = float(np.mean(np.abs(diff)))
                seen[val] = {
                    "CHAMP_C_D": cur_cd,
                    "CHAMP_AREA": cur_area,
                    "CHAMP_MASS": cur_mass,
                    "rmse_m": rmse_m,
                    "mae_m": mae_m,
                }
            if rmse_m < pass_best_rmse:
                pass_best_rmse = rmse_m
                pass_best_val = val
            step += 1
            if progress_callback is not None:
                progress_callback(step, total)

        half_width = max(span / (points_per_pass - 1) * 1.5, 1e-5)
        low = max(bound_low, pass_best_val - half_width)
        high = min(bound_high, pass_best_val + half_width)

    results = (
        pd.DataFrame(list(seen.values()))
        .sort_values("rmse_m", ascending=True)
        .reset_index(drop=True)
    )
    best = results.iloc[0]
    best_c_d = float(f"{float(best['CHAMP_C_D']):.5g}")
    best_area = float(f"{float(best['CHAMP_AREA']):.5g}")
    best_mass = float(f"{float(best['CHAMP_MASS']):.5g}")
    best_value = {"c_d": best_c_d, "area": best_area, "mass": best_mass}[target_key]
    return {
        "target": target_key,
        "best_value": best_value,
        "best_c_d": best_c_d,
        "best_area": best_area,
        "best_mass": best_mass,
        "best_rmse_m": float(best["rmse_m"]),
        "best_mae_m": float(best["mae_m"]),
        "baseline_rmse_m": baseline_rmse_m,
        "results": results,
    }


if __name__ == "__main__":
    csv_path = PROJECT_ROOT / "density_results.csv"
    if not csv_path.is_file() and (PROJECT_ROOT / "data" / "density_results.csv").is_file():
        csv_path = PROJECT_ROOT / "data" / "density_results.csv"
    data = pd.read_csv(csv_path)

    times, altitudes = solve_altitude(data)

    plt.plot(times / 3600, altitudes / 1000)
    plt.xlabel("Elapsed time (hours)")
    plt.ylabel("Simulated altitude (km)")
    plt.grid(True)
    plt.show()