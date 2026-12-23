"""CH-Therm-2018 neutral density model (Xiong et al., 2018, Table 1)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from champ.config import (
    DENSITY_SCALE,
    MAX_VALID_ALTITUDE_M,
    MIN_VALID_ALTITUDE_M,
    MODEL_END,
    MODEL_START,
    OVERLAP_END,
    OVERLAP_START,
)


@dataclass(frozen=True)
class PeriodParameters:
    """Empirical CH-Therm-2018 coefficients for one calibration period."""

    reference_density: float  # kg/m³ at reference_altitude
    scale_height: float  # m
    reference_solar_flux: float  # sfu
    solar_coefficients: np.ndarray
    seasonal_coefficients: np.ndarray
    local_time_coefficients: np.ndarray
    latitude_coefficients: np.ndarray
    longitude_coefficients: np.ndarray
    reference_electric_field: float  # mV/m
    geomagnetic_coefficients: np.ndarray
    reference_altitude: float = 310_000.0  # m


# Period 1: August 2000 – July 2005
PARAMETERS_1 = PeriodParameters(
    reference_density=7.6540e-12,
    scale_height=94.3487 * 1000.0,
    reference_solar_flux=144.7,
    solar_coefficients=np.array([9.43396e-03, -2.22615e-06]),
    seasonal_coefficients=np.array(
        [[0.209135, -0.133610, -0.002318344], [0.0957844, -0.0443634, 0.0325542]]
    ),
    local_time_coefficients=np.array(
        [
            [-0.278983, 0.0284595, -0.00449755, -0.00969936],
            [-0.198421, 0.0430628, -0.00929224, -0.00295443],
        ]
    ),
    latitude_coefficients=np.array(
        [
            [0.109347, -0.0129948, -0.00831644, -0.00359449, 0.000522521, -0.00110054],
            [0.0101188, 0.00234080, -0.000932401, -0.00172102, -0.00156578, 0.00141373],
        ]
    ),
    longitude_coefficients=np.array(
        [
            [-0.00477705, -0.00147749, 0.00151963, 0.000165757],
            [-0.00566262, 0.00301145, 0.0000608981, 0.0000934866],
        ]
    ),
    reference_electric_field=1.6,
    geomagnetic_coefficients=np.array([0.0467775, 0.000335777]),
)

# Period 2: August 2004 – July 2009
PARAMETERS_2 = PeriodParameters(
    reference_density=3.3711e-12,
    scale_height=79.9404 * 1000.0,
    reference_solar_flux=79.7,
    solar_coefficients=np.array([0.0208690, -0.0000976385]),
    seasonal_coefficients=np.array(
        [[0.131082, -0.118733, -0.0408388], [0.0219884, -0.0593100, -0.0137226]]
    ),
    local_time_coefficients=np.array(
        [
            [-0.277790, 0.0392145, -0.000725256, 0.0152304],
            [-0.217354, 0.0459899, 0.00473289, 0.0123554],
        ]
    ),
    latitude_coefficients=np.array(
        [
            [0.144814, 0.00729394, -0.00645977, -0.00114291, -0.000587996, 0.000219460],
            [0.0578031, -0.0182840, 0.0123597, -0.0122364, 0.00792947, -0.00642885],
        ]
    ),
    longitude_coefficients=np.array(
        [
            [-0.00264432, -0.00263336, 0.00321108, -0.00180075],
            [-0.00537701, -0.00133626, 0.00121844, 0.0000279883],
        ]
    ),
    reference_electric_field=1.1,
    geomagnetic_coefficients=np.array([0.118627, -0.00136904]),
)


def get_parameters(current_date):
    """Return (params_1, params_2_or_None, overlap_weight) for a UTC datetime."""
    if MODEL_START <= current_date < OVERLAP_START:
        return PARAMETERS_1, None, 0.0
    if OVERLAP_START <= current_date < OVERLAP_END:
        weight = (current_date - OVERLAP_START).total_seconds() / (
            OVERLAP_END - OVERLAP_START
        ).total_seconds()
        return PARAMETERS_1, PARAMETERS_2, weight
    if OVERLAP_END <= current_date < MODEL_END:
        return PARAMETERS_2, None, 0.0
    raise ValueError("Date outside CH-Therm-2018 fitting period")


def calculate_solar_flux(daily_solar_flux, average_solar_flux):
    """Solar activity index P10.7 = mean of daily and 81-day centred F10.7."""
    return 0.5 * (daily_solar_flux + average_solar_flux)


def calculate_day_of_year(current_date) -> float:
    """Fractional day of year from a datetime."""
    day = current_date.timetuple().tm_yday
    seconds = (
        current_date.hour * 3600
        + current_date.minute * 60
        + current_date.second
        + current_date.microsecond / 1e6
    )
    return day + seconds / 86400.0


def baseline_density(altitude, parameters: PeriodParameters):
    """Equation 4: exponential altitude baseline."""
    return parameters.reference_density * np.exp(
        -(altitude - parameters.reference_altitude) / parameters.scale_height
    )


def solar_factor(p107, parameters: PeriodParameters):
    """Equation 5: quadratic solar-flux modulation."""
    a1, a2 = parameters.solar_coefficients
    diff = p107 - parameters.reference_solar_flux
    return 1.0 + a1 * diff + a2 * diff**2


def harmonic_factor(value, period: float, coefficients: np.ndarray):
    """Fourier series modulation 1 + sum(c_k cos + s_k sin)."""
    total = 0.0
    for k in range(1, coefficients.shape[1] + 1):
        angle = 2.0 * np.pi * k * value / period
        total += coefficients[0, k - 1] * np.cos(angle) + coefficients[1, k - 1] * np.sin(angle)
    return 1.0 + total


def seasonal_factor(day_of_year, parameters: PeriodParameters):
    """Equation 6: seasonal variation."""
    return harmonic_factor(day_of_year, 365.25, parameters.seasonal_coefficients)


def magnetic_local_time_factor(magnetic_local_time, parameters: PeriodParameters):
    """Equation 7: magnetic local time variation."""
    return harmonic_factor(magnetic_local_time, 24.0, parameters.local_time_coefficients)


def latitude_factor(latitude, parameters: PeriodParameters):
    """Equation 8: geographic latitude variation (degrees)."""
    return harmonic_factor(latitude, 180.0, parameters.latitude_coefficients)


def longitude_factor(longitude, parameters: PeriodParameters):
    """Equation 9: geographic longitude variation (degrees)."""
    return harmonic_factor(longitude, 360.0, parameters.longitude_coefficients)


def geomagnetic_factor(merging_electric_field, parameters: PeriodParameters):
    """Equation 10: quadratic merging electric field modulation."""
    m1, m2 = parameters.geomagnetic_coefficients
    diff = merging_electric_field - parameters.reference_electric_field
    return 1.0 + m1 * diff + m2 * diff**2


def _multiply_factors(alt, p107, doy, mlt, lat, lon, em, parameters: PeriodParameters):
    """Evaluate all seven CH-Therm-2018 factors and mask any non-positive/NaN value."""
    factors = (
        baseline_density(alt, parameters),
        solar_factor(p107, parameters),
        seasonal_factor(doy, parameters),
        magnetic_local_time_factor(mlt, parameters),
        latitude_factor(lat, parameters),
        longitude_factor(lon, parameters),
        geomagnetic_factor(em, parameters),
    )
    valid = np.ones_like(factors[0], dtype=bool)
    product = np.ones_like(factors[0], dtype=float)
    for factor in factors:
        valid &= np.isfinite(factor) & (factor > 0)
        product = product * factor
    return np.where(valid, product, np.nan)


def atmospheric_density(
    altitude,
    current_date,
    daily_solar_flux,
    average_solar_flux,
    magnetic_local_time,
    latitude,
    longitude,
    merging_electric_field,
    apply_scaling: bool = True,
) -> float:
    """Scalar CH-Therm-2018 density (kg/m³) for a single UTC timestamp."""
    if not MIN_VALID_ALTITUDE_M <= altitude <= MAX_VALID_ALTITUDE_M:
        raise ValueError("Altitude outside recommended model range")
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("Invalid geographic latitude")

    doy = calculate_day_of_year(current_date)
    p107 = calculate_solar_flux(daily_solar_flux, average_solar_flux)
    params_1, params_2, weight = get_parameters(current_date)

    d1 = float(_multiply_factors(np.array(altitude), p107, doy, magnetic_local_time, latitude, longitude, merging_electric_field, params_1))
    if not np.isfinite(d1):
        raise ValueError("Invalid density factor. Check model inputs.")

    if params_2 is not None:
        d2 = float(_multiply_factors(np.array(altitude), p107, doy, magnetic_local_time, latitude, longitude, merging_electric_field, params_2))
        if not np.isfinite(d2):
            raise ValueError("Invalid density factor. Check model inputs.")
        density = (1.0 - weight) * d1 + weight * d2
    else:
        density = d1

    return float(density * DENSITY_SCALE if apply_scaling else density)


def atmospheric_density_vectorized(
    altitude,
    dates,
    daily_solar_flux,
    average_solar_flux,
    magnetic_local_time,
    latitude,
    longitude,
    merging_electric_field,
    apply_scaling: bool = True,
) -> np.ndarray:
    """Vectorized CH-Therm-2018 density (kg/m³) for arrays or pandas Series."""
    alt = np.asarray(altitude, dtype=float)
    f107_daily = np.asarray(daily_solar_flux, dtype=float)
    f107_avg = np.asarray(average_solar_flux, dtype=float)
    mlt = np.asarray(magnetic_local_time, dtype=float)
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    em = np.asarray(merging_electric_field, dtype=float)

    times = pd.DatetimeIndex(pd.to_datetime(dates, utc=True, errors="coerce")).tz_localize(None)
    day_of_year = (
        times.dayofyear.to_numpy(dtype=float)
        + (
            times.hour.to_numpy(dtype=float) * 3600.0
            + times.minute.to_numpy(dtype=float) * 60.0
            + times.second.to_numpy(dtype=float)
            + times.microsecond.to_numpy(dtype=float) / 1e6
        )
        / 86400.0
    )
    p107 = calculate_solar_flux(f107_daily, f107_avg)

    in_domain = (
        (alt >= MIN_VALID_ALTITUDE_M)
        & (alt <= MAX_VALID_ALTITUDE_M)
        & (lat >= -90.0)
        & (lat <= 90.0)
        & (times >= MODEL_START)
        & (times < MODEL_END)
    )

    p1_mask = in_domain & (times < OVERLAP_START)
    ov_mask = in_domain & (times >= OVERLAP_START) & (times < OVERLAP_END)
    p2_mask = in_domain & (times >= OVERLAP_END)

    result = np.full(len(alt), np.nan, dtype=float)

    def _eval(mask, params):
        return _multiply_factors(
            alt[mask], p107[mask], day_of_year[mask], mlt[mask], lat[mask], lon[mask], em[mask], params
        )

    for mask, params in ((p1_mask, PARAMETERS_1), (p2_mask, PARAMETERS_2)):
        if np.any(mask):
            result[mask] = _eval(mask, params)

    if np.any(ov_mask):
        d1 = _eval(ov_mask, PARAMETERS_1)
        d2 = _eval(ov_mask, PARAMETERS_2)
        ov_seconds = (OVERLAP_END - OVERLAP_START).total_seconds()
        weight = (times[ov_mask] - OVERLAP_START).total_seconds().to_numpy(dtype=float) / ov_seconds
        result[ov_mask] = (1.0 - weight) * d1 + weight * d2

    if apply_scaling:
        result *= DENSITY_SCALE
    return result
