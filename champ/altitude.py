import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp

from champ.columns import (
    ALTITUDE_COL,
    ALTITUDE_ERROR_COL,
    CHAMP_SIMULATED_ALTITUDE_COL,
    LATITUDE_COL,
    OBSERVED_DENSITY_COL,
    PREDICTED_DENSITY_COL,
    SIMULATED_ALTITUDE_COL,
    TIME_COL,
    friendly_column_name,
    normalize_columns,
)
from champ.config import (
    CHAMP_AREA,
    CHAMP_C_D,
    CHAMP_INCLINATION,
    CHAMP_MANEUVERS,
    CHAMP_MASS,
    DEFAULT_SEED,
    DEFAULT_SIGMA,
    DEFAULT_TAU,
    EARTH_EQ_RADIUS,
    EARTH_FLATTENING,
    EARTH_J2,
    EARTH_MU,
    EARTH_RADIUS,
    FINAL_ECCENTRICITY,
    INITIAL_ECCENTRICITY,
)


def add_orbital_oscillations(
    times,
    h_mean,
    eccentricity=FINAL_ECCENTRICITY,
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
        0.75 * n * EARTH_J2 * (EARTH_EQ_RADIUS / a) ** 2 * (5.0 * np.cos(inclination) ** 2 - 1.0)
    )

    M = m0 + cumulative_trapezoid(n, times, initial=0.0)
    omega = omega0 + cumulative_trapezoid(omega_dot, times, initial=0.0)
    u = omega + M

    # Earth oblateness + J2 short-period perturbation (~18.1 km peak-to-peak for CHAMP)
    dh_oblate_j2_analytic = (
        ((EARTH_J2 * EARTH_EQ_RADIUS**2) / (4.0 * a) - 0.5 * EARTH_EQ_RADIUS * EARTH_FLATTENING)
        * sin2_i
        * np.cos(2.0 * u)
    )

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

    # Eccentricity swing (~8 km peak-to-peak at e=FINAL_ECCENTRICITY; ~38 km at e=INITIAL_ECCENTRICITY)
    dh_ecc = -a * eccentricity * np.cos(M)

    return h_mean + dh_oblate_j2 + dh_ecc


def prepare_altitude_data(data, *density_columns, parsed_times=None):
    """Select valid UTC samples and retain one row per time in chronological order."""
    required = [TIME_COL, ALTITUDE_COL, *density_columns]
    fields = required + ([LATITUDE_COL] if LATITUDE_COL in data else [])
    data = data[fields].copy()
    if parsed_times is None:
        parsed_times = pd.to_datetime(data[TIME_COL], utc=True, errors="coerce").dt.tz_localize(
            None
        )
    data[TIME_COL] = parsed_times
    for col in required[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna(subset=required).sort_values(TIME_COL).drop_duplicates(subset=TIME_COL)


def log_density_error(time, tau, sigma, initial_error, seed):
    """Exact Ornstein–Uhlenbeck recurrence on a possibly irregular grid (seconds)."""
    if tau <= 0 or sigma < 0:
        raise ValueError("tau must be positive and sigma non-negative")
    rng = np.random.default_rng(seed)
    decay = np.exp(-np.diff(time) / tau)
    std = sigma * np.sqrt(np.maximum(0.0, 1.0 - decay * decay))
    innovations = std * rng.normal(size=len(decay))
    epsilon = np.empty(len(time))
    epsilon[0] = initial_error
    for i in range(len(decay)):
        epsilon[i + 1] = epsilon[i] * decay[i] + innovations[i]
    return epsilon


def prepare_forcing(data, density_col, tau, sigma, seed, maneuvers, initial_error=0.0):
    """Build elapsed seconds, initial height (m), perturbed density (kg/m³) and burns once per run."""
    if len(data) < 2:
        raise ValueError("Need at least two distinct timestamps.")

    start_time = data[TIME_COL].iloc[0]
    times = (data[TIME_COL] - start_time).dt.total_seconds().to_numpy()
    densities = data[density_col].to_numpy()
    # Initialize mean altitude over the first day (or first orbit for short runs)
    # so the simulation does not start biased by a single pole/equator sample.
    init_window = 86_400.0 if times[-1] >= 86_400.0 else 5_600.0
    first_window = data.loc[times <= init_window, ALTITUDE_COL]
    h0 = float(first_window.mean()) if not first_window.empty else float(data[ALTITUDE_COL].iloc[0])

    epsilon = log_density_error(times, tau, sigma, initial_error, seed)
    density_perturbed = densities * np.exp(epsilon)
    # Collect manual thruster maneuvers falling inside this simulation window
    events = []
    for date_str, delta_h in maneuvers or []:
        t_burn = (pd.Timestamp(date_str) - start_time).total_seconds()
        if 0.0 < t_burn < times[-1]:
            events.append((t_burn, float(delta_h)))
    events.sort(key=lambda item: item[0])

    return times, h0, density_perturbed, events


def integrate_mean_altitude(forcing, c_d, area, mass):
    """Integrate mean altitude (m) between burns using area in m² and mass in kg."""
    times, h0, density_perturbed, events = forcing

    def dhdt(t, state):
        h = max(state[0], -EARTH_RADIUS + 1.0)
        rho = np.interp(t, times, density_perturbed)
        rate = -(c_d * area / mass) * rho * np.sqrt(EARTH_MU * (EARTH_RADIUS + h))
        return [rate]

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

    return h_mean


def solve_altitude(
    data,
    density_column=PREDICTED_DENSITY_COL,
    tau=DEFAULT_TAU,
    sigma=DEFAULT_SIGMA,
    initial_error=0.0,
    seed=DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    include_oscillations=True,
    c_d=CHAMP_C_D,
    area=CHAMP_AREA,
    mass=CHAMP_MASS,
    altitude_offset=0.0,
    segment_params=None,
):
    """Return elapsed seconds and altitude in metres, optionally including orbital oscillations."""
    data = normalize_columns(data)
    density_col = friendly_column_name(density_column)
    if density_col not in data and OBSERVED_DENSITY_COL in data:
        density_col = OBSERVED_DENSITY_COL
    valid = prepare_altitude_data(data, density_col)
    return _solve_prepared(
        valid,
        density_col,
        tau,
        sigma,
        seed,
        maneuvers,
        include_oscillations,
        c_d,
        area,
        mass,
        initial_error,
        altitude_offset=altitude_offset,
        segment_params=segment_params,
    )


def _solve_prepared(
    data,
    density_col,
    tau,
    sigma,
    seed,
    maneuvers,
    include_oscillations,
    c_d,
    area,
    mass,
    initial_error=0.0,
    altitude_offset=0.0,
    segment_params=None,
):
    if segment_params:
        t_series = data[TIME_COL]
        out_times = (t_series - t_series.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
        out_heights = np.full(len(data), np.nan, dtype=float)
        filled = False
        for seg in segment_params:
            t_start = pd.Timestamp(seg["start"])
            t_end = pd.Timestamp(seg["end"])
            mask = ((t_series >= t_start) & (t_series <= t_end)).to_numpy() & np.isnan(out_heights)
            seg_df = data.loc[mask]
            if len(seg_df) < 2:
                continue
            seg_forcing = prepare_forcing(seg_df, density_col, tau, sigma, seed, (), initial_error)
            seg_times = seg_forcing[0]
            seg_h_mean = integrate_mean_altitude(
                seg_forcing,
                float(seg.get("c_d", c_d)),
                area,
                mass,
            ) + float(seg.get("offset_m", 0.0))
            if include_oscillations:
                lat_deg = (
                    pd.to_numeric(seg_df[LATITUDE_COL], errors="coerce").to_numpy()
                    if LATITUDE_COL in seg_df.columns
                    else None
                )
                e_t = FINAL_ECCENTRICITY + (INITIAL_ECCENTRICITY - FINAL_ECCENTRICITY) * np.exp(
                    -seg_times / (1.5 * 365.25 * 86_400.0)
                )
                seg_h = add_orbital_oscillations(
                    seg_times, seg_h_mean, eccentricity=e_t, lat_deg=lat_deg
                )
            else:
                seg_h = seg_h_mean
            out_heights[mask] = seg_h
            filled = True
        if filled:
            return out_times, out_heights

    forcing = prepare_forcing(data, density_col, tau, sigma, seed, maneuvers, initial_error)
    times = forcing[0]
    h_mean = integrate_mean_altitude(forcing, c_d, area, mass) + float(altitude_offset)
    if not include_oscillations:
        return times, h_mean
    lat_deg = (
        pd.to_numeric(data[LATITUDE_COL], errors="coerce").to_numpy()
        if LATITUDE_COL in data.columns
        else None
    )

    # Natural circularization from early-mission eccentricity toward the ~26 km late band
    e_t = FINAL_ECCENTRICITY + (INITIAL_ECCENTRICITY - FINAL_ECCENTRICITY) * np.exp(
        -times / (1.5 * 365.25 * 86_400.0)
    )

    h_oscillating = add_orbital_oscillations(
        times,
        h_mean,
        eccentricity=e_t,
        lat_deg=lat_deg,
    )

    return times, h_oscillating


def add_altitude_simulation(
    data: pd.DataFrame,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed: int = DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    include_oscillations: bool = True,
    c_d: float = CHAMP_C_D,
    area: float = CHAMP_AREA,
    mass: float = CHAMP_MASS,
    altitude_offset: float = 0.0,
    segment_params=None,
) -> pd.DataFrame:
    """Append simulated altitude columns from model-predicted and CHAMP observed densities."""
    output = normalize_columns(data)
    if TIME_COL not in output.columns or ALTITUDE_COL not in output.columns:
        return output

    parsed_times = pd.to_datetime(output[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)

    for density_col in (PREDICTED_DENSITY_COL, OBSERVED_DENSITY_COL):
        if density_col not in output:
            continue
        valid = prepare_altitude_data(output, density_col, parsed_times=parsed_times)
        if len(valid) < 2:
            continue
        use_segments = segment_params if density_col == PREDICTED_DENSITY_COL else None
        use_offset = altitude_offset if density_col == PREDICTED_DENSITY_COL else 0.0
        _, altitudes = _solve_prepared(
            valid,
            density_col,
            tau,
            sigma,
            seed,
            maneuvers,
            include_oscillations,
            c_d,
            area,
            mass,
            altitude_offset=use_offset,
            segment_params=use_segments,
        )
        heights = parsed_times.map(pd.Series(altitudes, index=valid[TIME_COL]))
        if density_col == OBSERVED_DENSITY_COL and SIMULATED_ALTITUDE_COL in output:
            output[CHAMP_SIMULATED_ALTITUDE_COL] = heights
        else:
            output[SIMULATED_ALTITUDE_COL] = heights
            output[ALTITUDE_ERROR_COL] = heights - pd.to_numeric(
                output[ALTITUDE_COL], errors="coerce"
            )
    return output
