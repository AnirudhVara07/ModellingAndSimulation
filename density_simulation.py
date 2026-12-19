from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from champ_data_processing import FIELD_LABELS, friendly_column_name
from density_model import atmospheric_density_vectorized


PROJECT_ROOT = Path(__file__).resolve().parent

TIME_COL = FIELD_LABELS["time"]
ALTITUDE_COL = FIELD_LABELS["alt"]
LATITUDE_COL = FIELD_LABELS["lat"]
LONGITUDE_COL = FIELD_LABELS["lon"]
MLT_COL = FIELD_LABELS["mlt"]
DAILY_SOLAR_FLUX_COL = FIELD_LABELS["daily_solar_flux"]
AVERAGE_SOLAR_FLUX_COL = FIELD_LABELS["average_solar_flux"]
MERGING_ELECTRIC_FIELD_COL = FIELD_LABELS["merging_electric_field"]
OBSERVED_DENSITY_COL = FIELD_LABELS["density"]
PREDICTED_DENSITY_COL = FIELD_LABELS["predicted_density"]
ERROR_COL = FIELD_LABELS["density_error"]
PERCENTAGE_ERROR_COL = FIELD_LABELS["percentage_error"]
OBSERVED_DRAG_COL = FIELD_LABELS["drag_accel_m_s2"]
PREDICTED_DRAG_COL = FIELD_LABELS["predicted_drag_accel_m_s2"]

# Exclude extreme percentage-error outliers when computing error metrics, correlation, and summary stats.
MAX_STATISTICS_PCT_ERROR = 150.0

# Valid CH-Therm-2018 altitude bounds (metres and kilometres).
MIN_VALID_ALTITUDE_KM = 310.0
MAX_VALID_ALTITUDE_KM = 470.0
MIN_VALID_ALTITUDE_M = MIN_VALID_ALTITUDE_KM * 1000.0
MAX_VALID_ALTITUDE_M = MAX_VALID_ALTITUDE_KM * 1000.0

_ALTITUDE_METRE_COLUMNS = {
    "alt",
    "altitude",
    "altitude (m)",
    "simulated_altitude",
    "simulated altitude (m)",
    "champ_simulated_altitude",
    "champ-density simulated altitude (m)",
}
_ALTITUDE_KM_COLUMNS = {
    "altitude_km",
    "altitude (km)",
    "simulated_altitude_km",
    "simulated altitude (km)",
    "champ_simulated_altitude_km",
    "champ-density simulated altitude (km)",
}

REQUIRED_COLUMNS = [
    TIME_COL,
    ALTITUDE_COL,
    LATITUDE_COL,
    LONGITUDE_COL,
    MLT_COL,
    DAILY_SOLAR_FLUX_COL,
    AVERAGE_SOLAR_FLUX_COL,
    MERGING_ELECTRIC_FIELD_COL,
    OBSERVED_DENSITY_COL,
]


def run_density_simulation(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate CH-Therm-2018 predicted densities and errors on processed CHAMP data."""
    data = data.rename(columns={col: friendly_column_name(col) for col in data.columns}).copy()

    if OBSERVED_DENSITY_COL not in data.columns and FIELD_LABELS["observed_density"] in data.columns:
        data = data.rename(columns={FIELD_LABELS["observed_density"]: OBSERVED_DENSITY_COL})

    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise KeyError(
            "Missing required columns in input CSV: "
            + ", ".join(missing)
            + ". Re-extract processed_champ_data.csv using streamlit_extract.py with default fields."
        )

    data[TIME_COL] = pd.to_datetime(data[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    for col in REQUIRED_COLUMNS:
        if col != TIME_COL:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values(TIME_COL)

    # Remove missing and physically invalid/glitched accelerometer observations
    data = data.dropna(subset=REQUIRED_COLUMNS)
    data = data[data[OBSERVED_DENSITY_COL] >= 1e-13]

    # Restrict data to the model's applicable range
    data = data[
        data[ALTITUDE_COL].between(MIN_VALID_ALTITUDE_M, MAX_VALID_ALTITUDE_M)
        & data[LATITUDE_COL].between(-90, 90)
        & (data[TIME_COL] >= "2000-08-01")
        & (data[TIME_COL] < "2009-08-01")
    ].copy()

    # Calculate density for every observation (vectorized CH-Therm-2018)
    data[PREDICTED_DENSITY_COL] = atmospheric_density_vectorized(
        altitude=data[ALTITUDE_COL],
        dates=data[TIME_COL],
        daily_solar_flux=data[DAILY_SOLAR_FLUX_COL],
        average_solar_flux=data[AVERAGE_SOLAR_FLUX_COL],
        magnetic_local_time=data[MLT_COL],
        latitude=data[LATITUDE_COL],
        longitude=data[LONGITUDE_COL],
        merging_electric_field=data[MERGING_ELECTRIC_FIELD_COL],
    )
    data = data.dropna(subset=[PREDICTED_DENSITY_COL]).copy()
    data[ERROR_COL] = data[PREDICTED_DENSITY_COL] - data[OBSERVED_DENSITY_COL]
    data[PERCENTAGE_ERROR_COL] = (data[ERROR_COL] / data[OBSERVED_DENSITY_COL]) * 100

    return data


def _percentage_error_series(data: pd.DataFrame) -> pd.Series | None:
    """Return numeric percentage error series from existing column or observed/predicted densities."""
    if PERCENTAGE_ERROR_COL in data.columns:
        return pd.to_numeric(data[PERCENTAGE_ERROR_COL], errors="coerce")
    obs_col = (
        OBSERVED_DENSITY_COL
        if OBSERVED_DENSITY_COL in data.columns
        else FIELD_LABELS["observed_density"]
        if FIELD_LABELS["observed_density"] in data.columns
        else None
    )
    if obs_col is not None and PREDICTED_DENSITY_COL in data.columns:
        obs = pd.to_numeric(data[obs_col], errors="coerce")
        pred = pd.to_numeric(data[PREDICTED_DENSITY_COL], errors="coerce")
        valid_obs = obs.where(obs > 0)
        return ((pred - valid_obs) / valid_obs) * 100.0
    return None


def find_altitude_columns(
    data: pd.DataFrame,
    include_simulated: bool = True,
) -> list[tuple[str, float]]:
    """Return (column_name, scale_to_metres) pairs for altitude columns present in data."""
    found: list[tuple[str, float]] = []
    for col in data.columns:
        key = str(col).strip().casefold()
        if not include_simulated and "simulated" in key:
            continue
        if key in _ALTITUDE_METRE_COLUMNS:
            found.append((col, 1.0))
        elif key in _ALTITUDE_KM_COLUMNS:
            found.append((col, 1000.0))
    return found


def filter_by_altitude_range(
    data: pd.DataFrame,
    min_alt_m: float = MIN_VALID_ALTITUDE_M,
    max_alt_m: float = MAX_VALID_ALTITUDE_M,
    include_simulated: bool = True,
) -> tuple[pd.DataFrame, int, list[str]]:
    """Remove rows where any altitude column (observed or simulated) is outside [min_alt_m, max_alt_m]."""
    alt_cols = find_altitude_columns(data, include_simulated=include_simulated)
    if not alt_cols or data.empty:
        return data, 0, [col for col, _ in alt_cols]

    keep = pd.Series(True, index=data.index)
    for col, scale in alt_cols:
        vals_m = pd.to_numeric(data[col], errors="coerce") * scale
        keep &= vals_m.notna() & np.isfinite(vals_m) & (vals_m >= min_alt_m) & (vals_m <= max_alt_m)

    removed_count = int((~keep).sum())
    return data.loc[keep].copy(), removed_count, [col for col, _ in alt_cols]


def filter_by_percentage_error(
    data: pd.DataFrame,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
) -> pd.DataFrame:
    """Crop a DataFrame to rows whose |percentage error| <= max_abs_pct_error."""
    pct_err = _percentage_error_series(data)
    if pct_err is None:
        return data
    mask = pct_err.notna() & np.isfinite(pct_err) & (pct_err.abs() <= max_abs_pct_error)
    return data.loc[mask]


def compute_density_statistics(
    data: pd.DataFrame,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
) -> dict[str, float | int]:
    """Compute density error metrics, correlation, and summary stats with |percentage error| cropped."""
    obs_col = (
        OBSERVED_DENSITY_COL
        if OBSERVED_DENSITY_COL in data.columns
        else FIELD_LABELS["observed_density"]
        if FIELD_LABELS["observed_density"] in data.columns
        else None
    )
    if obs_col is None or PREDICTED_DENSITY_COL not in data.columns:
        return {
            "total_count": 0,
            "used_count": 0,
            "excluded_count": 0,
            "max_abs_pct_error": float(max_abs_pct_error),
            "mean_obs": float("nan"),
            "mean_pred": float("nan"),
            "bias": float("nan"),
            "bias_pct": float("nan"),
            "mpe": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "corr": float("nan"),
            "r2": float("nan"),
        }

    obs = pd.to_numeric(data[obs_col], errors="coerce")
    pred = pd.to_numeric(data[PREDICTED_DENSITY_COL], errors="coerce")
    valid = pd.DataFrame({"obs": obs, "pred": pred}).replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[valid["obs"] > 0]
    total_count = int(len(valid))

    if total_count == 0:
        return {
            "total_count": 0,
            "used_count": 0,
            "excluded_count": 0,
            "max_abs_pct_error": float(max_abs_pct_error),
            "mean_obs": float("nan"),
            "mean_pred": float("nan"),
            "bias": float("nan"),
            "bias_pct": float("nan"),
            "mpe": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "corr": float("nan"),
            "r2": float("nan"),
        }

    valid["err"] = valid["pred"] - valid["obs"]
    valid["pct_err"] = (valid["err"] / valid["obs"]) * 100.0
    cropped = valid[valid["pct_err"].abs() <= max_abs_pct_error]
    used_count = int(len(cropped))
    excluded_count = total_count - used_count

    if used_count == 0:
        return {
            "total_count": total_count,
            "used_count": 0,
            "excluded_count": excluded_count,
            "max_abs_pct_error": float(max_abs_pct_error),
            "mean_obs": float("nan"),
            "mean_pred": float("nan"),
            "bias": float("nan"),
            "bias_pct": float("nan"),
            "mpe": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "corr": float("nan"),
            "r2": float("nan"),
        }

    mean_obs = float(cropped["obs"].mean())
    mean_pred = float(cropped["pred"].mean())
    bias = float(cropped["err"].mean())
    bias_pct = ((mean_pred - mean_obs) / mean_obs * 100.0) if mean_obs else float("nan")
    mpe = float(cropped["pct_err"].mean())
    mae = float(np.mean(np.abs(cropped["err"])))
    rmse = float(np.sqrt(np.mean(cropped["err"] ** 2)))
    mape = float(np.mean(np.abs(cropped["pct_err"])))
    corr = float(cropped["obs"].corr(cropped["pred"])) if used_count > 1 else float("nan")

    ss_res = float(np.sum((cropped["obs"] - cropped["pred"]) ** 2))
    ss_tot = float(np.sum((cropped["obs"] - mean_obs) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if used_count > 1 and ss_tot > 0 else float("nan")

    return {
        "total_count": total_count,
        "used_count": used_count,
        "excluded_count": excluded_count,
        "max_abs_pct_error": float(max_abs_pct_error),
        "mean_obs": mean_obs,
        "mean_pred": mean_pred,
        "bias": bias,
        "bias_pct": bias_pct,
        "mpe": mpe,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "corr": corr,
        "r2": r2,
    }


def compute_drag_statistics(
    data: pd.DataFrame,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
) -> dict[str, float | int] | None:
    """Compute atmospheric drag statistics cropped to |percentage error| <= max_abs_pct_error."""
    if OBSERVED_DRAG_COL not in data.columns or PREDICTED_DRAG_COL not in data.columns:
        return None

    obs = pd.to_numeric(data[OBSERVED_DRAG_COL], errors="coerce")
    pred = pd.to_numeric(data[PREDICTED_DRAG_COL], errors="coerce")
    pct_err = _percentage_error_series(data)

    valid = pd.DataFrame({"obs": obs, "pred": pred})
    if pct_err is not None:
        valid["pct_err"] = pct_err
    else:
        valid["pct_err"] = ((pred - obs) / obs.where(obs > 0)) * 100.0

    valid = valid.replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[valid["obs"] > 0]
    total_count = int(len(valid))
    if total_count == 0:
        return None

    cropped = valid[valid["pct_err"].abs() <= max_abs_pct_error]
    used_count = int(len(cropped))
    excluded_count = total_count - used_count
    if used_count == 0:
        return {
            "total_count": total_count,
            "used_count": 0,
            "excluded_count": excluded_count,
            "max_abs_pct_error": float(max_abs_pct_error),
            "mean_obs": float("nan"),
            "mean_pred": float("nan"),
            "bias": float("nan"),
            "bias_pct": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "corr": float("nan"),
        }

    err = cropped["pred"] - cropped["obs"]
    drag_pct_err = (err / cropped["obs"]) * 100.0
    mean_obs = float(cropped["obs"].mean())
    mean_pred = float(cropped["pred"].mean())
    bias = float(err.mean())
    bias_pct = ((mean_pred - mean_obs) / mean_obs * 100.0) if mean_obs else float("nan")
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(drag_pct_err)))
    corr = float(cropped["obs"].corr(cropped["pred"])) if used_count > 1 else float("nan")

    return {
        "total_count": total_count,
        "used_count": used_count,
        "excluded_count": excluded_count,
        "max_abs_pct_error": float(max_abs_pct_error),
        "mean_obs": mean_obs,
        "mean_pred": mean_pred,
        "bias": bias,
        "bias_pct": bias_pct,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "corr": corr,
    }


if __name__ == "__main__":
    # 1. Load processed data
    input_path = PROJECT_ROOT / "processed_champ_data.csv"
    if not input_path.is_file() and (PROJECT_ROOT / "data" / "processed_champ_data.csv").is_file():
        input_path = PROJECT_ROOT / "data" / "processed_champ_data.csv"

    output_path = PROJECT_ROOT / "density_results.csv"

    raw_data = pd.read_csv(input_path)
    results = run_density_simulation(raw_data)

    # 2. Save results
    results.to_csv(output_path, index=False)

    # 3. Plot observed and predicted density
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
    plt.show()
