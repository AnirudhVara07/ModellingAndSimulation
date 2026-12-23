"""Orbital altitude decay solver with time-varying effective cross-sectional area.

Uses A_eff(t) = Cx * cos(alpha(t)) + Cy * sin(alpha(t)) computed from SP3
position/velocity vectors (falling back to Cx when orbit vectors are absent).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp

from champ.columns import (
    ALTITUDE_COL,
    ALTITUDE_ERROR_COL,
    CHAMP_SIMULATED_ALTITUDE_COL,
    LATITUDE_COL,
    OBSERVED_DENSITY_COL,
    POSITION_COLS,
    PREDICTED_DENSITY_COL,
    SIMULATED_ALTITUDE_COL,
    TIME_COL,
    VELOCITY_COLS,
    friendly_column_name,
    normalize_columns,
)
from champ.config import (
    CHAMP_C_D,
    CHAMP_CX,
    CHAMP_CY,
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
from champ.drag import effective_area_components


@dataclass
class AltitudeForcing:
    """Precomputed time grid, initial height, perturbed density, burns, and airflow angles."""

    times: np.ndarray
    h0: float
    density_perturbed: np.ndarray
    events: list[tuple[float, float]]
    cos_alpha: np.ndarray
    sin_alpha: np.ndarray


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

    n = np.sqrt(EARTH_MU / a**3)
    omega_dot = (
        0.75 * n * EARTH_J2 * (EARTH_EQ_RADIUS / a) ** 2 * (5.0 * np.cos(inclination) ** 2 - 1.0)
    )
    M = m0 + cumulative_trapezoid(n, times, initial=0.0)
    omega = omega0 + cumulative_trapezoid(omega_dot, times, initial=0.0)
    u = omega + M

    dh_oblate_j2_analytic = (
        ((EARTH_J2 * EARTH_EQ_RADIUS**2) / (4.0 * a) - 0.5 * EARTH_EQ_RADIUS * EARTH_FLATTENING)
        * sin2_i
        * np.cos(2.0 * u)
    )

    if lat_deg is not None:
        lat_arr = np.asarray(lat_deg, dtype=float)
        sin2_lat = np.sin(np.deg2rad(lat_arr)) ** 2
        dh_oblate_j2_lat = (
            EARTH_EQ_RADIUS * EARTH_FLATTENING - (EARTH_J2 * EARTH_EQ_RADIUS**2) / (2.0 * a)
        ) * (sin2_lat - 0.5 * sin2_i)
        dh_oblate_j2 = np.where(np.isfinite(lat_arr), dh_oblate_j2_lat, dh_oblate_j2_analytic)
    else:
        dh_oblate_j2 = dh_oblate_j2_analytic

    dh_ecc = -a * eccentricity * np.cos(M)
    return h_mean + dh_oblate_j2 + dh_ecc


def _apply_oscillations(times: np.ndarray, h_mean: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    """Apply natural eccentricity relaxation plus WGS84/J2 oscillations."""
    lat_deg = (
        pd.to_numeric(frame[LATITUDE_COL], errors="coerce").to_numpy()
        if LATITUDE_COL in frame.columns
        else None
    )
    e_t = FINAL_ECCENTRICITY + (INITIAL_ECCENTRICITY - FINAL_ECCENTRICITY) * np.exp(
        -times / (1.5 * 365.25 * 86_400.0)
    )
    return add_orbital_oscillations(times, h_mean, eccentricity=e_t, lat_deg=lat_deg)


def prepare_altitude_data(data: pd.DataFrame, *density_columns: str, parsed_times=None) -> pd.DataFrame:
    """Select valid UTC rows in chronological order, preserving optional latitude and orbit vectors."""
    required = [TIME_COL, ALTITUDE_COL, *density_columns]
    optional = [
        col for col in (LATITUDE_COL, *POSITION_COLS, *VELOCITY_COLS) if col in data.columns
    ]
    subset = data[[*required, *optional]].copy()
    if parsed_times is None:
        parsed_times = pd.to_datetime(subset[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    subset[TIME_COL] = parsed_times
    for col in required[1:]:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")
    return subset.dropna(subset=required).sort_values(TIME_COL).drop_duplicates(subset=TIME_COL)


def log_density_error(time, tau: float, sigma: float, initial_error: float, seed) -> np.ndarray:
    """Exact Ornstein-Uhlenbeck log-density error on an arbitrary time grid (seconds)."""
    if tau <= 0 or sigma < 0:
        raise ValueError("tau must be positive and sigma non-negative")
    rng = np.random.default_rng(seed)
    decay = np.exp(-np.diff(time) / tau)
    std = sigma * np.sqrt(np.maximum(0.0, 1.0 - decay * decay))
    innovations = std * rng.normal(size=len(decay))
    epsilon = np.empty(len(time), dtype=float)
    epsilon[0] = initial_error
    for i in range(len(decay)):
        epsilon[i + 1] = epsilon[i] * decay[i] + innovations[i]
    return epsilon


def prepare_forcing(
    data: pd.DataFrame,
    density_col: str,
    tau: float,
    sigma: float,
    seed,
    maneuvers,
    initial_error: float = 0.0,
) -> AltitudeForcing:
    """Build elapsed seconds, initial height (m), perturbed density, burns, and airflow angles."""
    if len(data) < 2:
        raise ValueError("Need at least two distinct timestamps.")

    start_time = data[TIME_COL].iloc[0]
    times = (data[TIME_COL] - start_time).dt.total_seconds().to_numpy(dtype=float)
    densities = data[density_col].to_numpy(dtype=float)

    init_window = 86_400.0 if times[-1] >= 86_400.0 else 5_600.0
    first_window = data.loc[times <= init_window, ALTITUDE_COL]
    h0 = float(first_window.mean()) if not first_window.empty else float(data[ALTITUDE_COL].iloc[0])

    epsilon = log_density_error(times, tau, sigma, initial_error, seed)
    density_perturbed = densities * np.exp(epsilon)

    events = []
    for date_str, delta_h in maneuvers or ():
        t_burn = (pd.Timestamp(date_str) - start_time).total_seconds()
        if 0.0 < t_burn < times[-1]:
            events.append((t_burn, float(delta_h)))
    events.sort(key=lambda item: item[0])

    cos_alpha, sin_alpha, _ = effective_area_components(data)
    return AltitudeForcing(times, h0, density_perturbed, events, cos_alpha, sin_alpha)


def integrate_mean_altitude(
    forcing: AltitudeForcing,
    c_d: float,
    cx: float = CHAMP_CX,
    mass: float = CHAMP_MASS,
    *,
    cy: float = CHAMP_CY,
) -> np.ndarray:
    """Integrate mean altitude (m) using A_eff(t) = Cx * cos(alpha) + Cy * sin(alpha)."""
    times = forcing.times
    effective_areas = float(cx) * forcing.cos_alpha + float(cy) * forcing.sin_alpha

    def dhdt(t, state):
        h = max(state[0], -EARTH_RADIUS + 1.0)
        rho = np.interp(t, times, forcing.density_perturbed)
        a_eff = np.interp(t, times, effective_areas)
        return [-(c_d * a_eff / mass) * rho * np.sqrt(EARTH_MU * (EARTH_RADIUS + h))]

    h_mean = np.empty_like(times, dtype=float)
    t_curr = 0.0
    h_curr = forcing.h0

    for t_burn, delta_h in forcing.events:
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


def _solve_prepared(
    data: pd.DataFrame,
    density_col: str,
    tau: float,
    sigma: float,
    seed,
    maneuvers,
    include_oscillations: bool,
    c_d: float,
    cx: float,
    cy: float,
    mass: float,
    initial_error: float = 0.0,
    altitude_offset: float = 0.0,
    segment_params=None,
) -> tuple[np.ndarray, np.ndarray]:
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
            seg_h_mean = integrate_mean_altitude(
                seg_forcing, float(seg.get("c_d", c_d)), cx, mass, cy=cy
            ) + float(seg.get("offset_m", 0.0))
            out_heights[mask] = (
                _apply_oscillations(seg_forcing.times, seg_h_mean, seg_df)
                if include_oscillations
                else seg_h_mean
            )
            filled = True
        if filled:
            return out_times, out_heights

    forcing = prepare_forcing(data, density_col, tau, sigma, seed, maneuvers, initial_error)
    h_mean = integrate_mean_altitude(forcing, c_d, cx, mass, cy=cy) + float(altitude_offset)
    if not include_oscillations:
        return forcing.times, h_mean
    return forcing.times, _apply_oscillations(forcing.times, h_mean, data)


def solve_altitude(
    data: pd.DataFrame,
    density_column: str = PREDICTED_DENSITY_COL,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    initial_error: float = 0.0,
    seed=DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    include_oscillations: bool = True,
    c_d: float = CHAMP_C_D,
    area: float | None = None,
    mass: float = CHAMP_MASS,
    altitude_offset: float = 0.0,
    segment_params=None,
    *,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
) -> tuple[np.ndarray, np.ndarray]:
    """Return elapsed seconds and simulated altitude (m), optionally with orbital oscillations."""
    use_cx = float(area if area is not None else cx)
    normalized = normalize_columns(data)
    density_col = friendly_column_name(density_column)
    if density_col not in normalized and OBSERVED_DENSITY_COL in normalized:
        density_col = OBSERVED_DENSITY_COL
    valid = prepare_altitude_data(normalized, density_col)
    return _solve_prepared(
        valid,
        density_col,
        tau,
        sigma,
        seed,
        maneuvers,
        include_oscillations,
        c_d,
        use_cx,
        float(cy),
        mass,
        initial_error=initial_error,
        altitude_offset=altitude_offset,
        segment_params=segment_params,
    )


def add_altitude_simulation(
    data: pd.DataFrame,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed=DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    include_oscillations: bool = True,
    c_d: float = CHAMP_C_D,
    area: float | None = None,
    mass: float = CHAMP_MASS,
    altitude_offset: float = 0.0,
    segment_params=None,
    *,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
) -> pd.DataFrame:
    """Append simulated altitude columns from predicted and CHAMP-observed densities."""
    use_cx = float(area if area is not None else cx)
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
            use_cx,
            float(cy),
            mass,
            altitude_offset=use_offset,
            segment_params=use_segments,
        )
        heights = parsed_times.map(pd.Series(altitudes, index=valid[TIME_COL]))
        if density_col == OBSERVED_DENSITY_COL and SIMULATED_ALTITUDE_COL in output:
            output[CHAMP_SIMULATED_ALTITUDE_COL] = heights
        else:
            output[SIMULATED_ALTITUDE_COL] = heights
            output[ALTITUDE_ERROR_COL] = heights - pd.to_numeric(output[ALTITUDE_COL], errors="coerce")
    return output
