"""Density simulation runner, filtering helpers, and error statistics."""

import numpy as np
import pandas as pd

from champ import config as cfg
from champ.columns import (
    ALTITUDE_COL,
    AVERAGE_SOLAR_FLUX_COL,
    DAILY_SOLAR_FLUX_COL,
    ERROR_COL,
    FIELD_LABELS,
    LATITUDE_COL,
    LONGITUDE_COL,
    MERGING_ELECTRIC_FIELD_COL,
    MLT_COL,
    OBSERVED_DENSITY_COL,
    OBSERVED_DRAG_COL,
    PERCENTAGE_ERROR_COL,
    PREDICTED_DENSITY_COL,
    PREDICTED_DRAG_COL,
    SIMULATED_ALTITUDE_COL,
    TIME_COL,
    normalize_columns,
)
from champ.config import (
    MAX_STATISTICS_PCT_ERROR,
    MAX_VALID_ALTITUDE_M,
    MIN_VALID_ALTITUDE_M,
    MODEL_END,
    MODEL_START,
)
from champ.density import atmospheric_density_vectorized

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


def run_density_simulation(
    data: pd.DataFrame,
    density_scale: float | None = None,
    density_offset: float | None = None,
) -> pd.DataFrame:
    """Calculate CH-Therm-2018 predicted densities and errors on processed CHAMP data."""
    data = normalize_columns(data, density_alias=True)
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise KeyError(
            "Missing required columns in input CSV: "
            + ", ".join(missing)
            + ". Re-extract processed_champ_data.csv using extract.py with default fields."
        )

    data[TIME_COL] = pd.to_datetime(data[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    for col in REQUIRED_COLUMNS:
        if col != TIME_COL:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values(TIME_COL).dropna(subset=REQUIRED_COLUMNS)
    data = data[data[OBSERVED_DENSITY_COL] >= 1e-13]
    data = data[
        data[ALTITUDE_COL].between(MIN_VALID_ALTITUDE_M, MAX_VALID_ALTITUDE_M)
        & data[LATITUDE_COL].between(-90, 90)
        & (data[TIME_COL] >= MODEL_START)
        & (data[TIME_COL] < MODEL_END)
    ].copy()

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

    active_scale = cfg.DENSITY_SCALE if density_scale is None else float(density_scale)
    active_offset = cfg.DENSITY_OFFSET if density_offset is None else float(density_offset)
    base_scale = cfg.FACTORY_DEFAULTS["DENSITY_SCALE"]
    if not np.isclose(active_scale, base_scale) or not np.isclose(active_offset, 0.0):
        data[PREDICTED_DENSITY_COL] = (
            data[PREDICTED_DENSITY_COL] * (active_scale / base_scale) + active_offset
        )

    data = data.dropna(subset=[PREDICTED_DENSITY_COL]).copy()
    data[ERROR_COL] = data[PREDICTED_DENSITY_COL] - data[OBSERVED_DENSITY_COL]
    data[PERCENTAGE_ERROR_COL] = (data[ERROR_COL] / data[OBSERVED_DENSITY_COL]) * 100.0
    return data


def _percentage_error_series(data: pd.DataFrame) -> pd.Series | None:
    if PERCENTAGE_ERROR_COL in data.columns:
        return pd.to_numeric(data[PERCENTAGE_ERROR_COL], errors="coerce")
    obs_col = _find_observed_density_col(data)
    if obs_col is not None and PREDICTED_DENSITY_COL in data.columns:
        obs = pd.to_numeric(data[obs_col], errors="coerce")
        pred = pd.to_numeric(data[PREDICTED_DENSITY_COL], errors="coerce")
        return ((pred - obs.where(obs > 0)) / obs.where(obs > 0)) * 100.0
    return None


def _find_observed_density_col(data: pd.DataFrame) -> str | None:
    if OBSERVED_DENSITY_COL in data.columns:
        return OBSERVED_DENSITY_COL
    alias = FIELD_LABELS["observed_density"]
    return alias if alias in data.columns else None


def find_altitude_columns(data: pd.DataFrame, include_simulated: bool = True) -> list[tuple[str, float]]:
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
    """Remove rows where any altitude column falls outside [min_alt_m, max_alt_m]."""
    alt_cols = find_altitude_columns(data, include_simulated=include_simulated)
    if not alt_cols or data.empty:
        return data, 0, [col for col, _ in alt_cols]

    keep = pd.Series(True, index=data.index)
    for col, scale in alt_cols:
        vals_m = pd.to_numeric(data[col], errors="coerce") * scale
        keep &= vals_m.notna() & np.isfinite(vals_m) & vals_m.between(min_alt_m, max_alt_m)
    return data.loc[keep].copy(), int((~keep).sum()), [col for col, _ in alt_cols]


def filter_by_percentage_error(
    data: pd.DataFrame,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
) -> pd.DataFrame:
    """Keep rows whose |percentage error| <= max_abs_pct_error."""
    pct_err = _percentage_error_series(data)
    if pct_err is None:
        return data
    mask = pct_err.notna() & np.isfinite(pct_err) & (pct_err.abs() <= max_abs_pct_error)
    return data.loc[mask]


def _empty_statistics(limit: float, total_count: int, *, include_r2: bool) -> dict[str, float | int]:
    metrics = ["mean_obs", "mean_pred", "bias", "bias_pct", "mae", "rmse", "mape", "corr"]
    if include_r2:
        metrics.extend(["mpe", "r2"])
    return dict(
        total_count=total_count,
        used_count=0,
        excluded_count=total_count,
        max_abs_pct_error=float(limit),
        **dict.fromkeys(metrics, float("nan")),
    )


def _compute_error_stats(
    obs: pd.Series,
    pred: pd.Series,
    pct_filter: pd.Series | None,
    max_abs_pct_error: float,
    *,
    include_r2: bool,
) -> dict[str, float | int]:
    """Shared metric calculation for density and drag comparisons."""
    valid = pd.DataFrame({"obs": obs, "pred": pred})
    valid["pct_filter"] = (
        pct_filter if pct_filter is not None else ((pred - obs) / obs.where(obs > 0)) * 100.0
    )
    valid = valid.replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[valid["obs"] > 0]
    total_count = int(len(valid))
    if total_count == 0:
        return _empty_statistics(max_abs_pct_error, 0, include_r2=include_r2)

    cropped = valid[valid["pct_filter"].abs() <= max_abs_pct_error]
    used_count = int(len(cropped))
    if used_count == 0:
        return _empty_statistics(max_abs_pct_error, total_count, include_r2=include_r2)

    err = cropped["pred"] - cropped["obs"]
    pct_err = (err / cropped["obs"]) * 100.0
    mean_obs = float(cropped["obs"].mean())
    mean_pred = float(cropped["pred"].mean())
    result: dict[str, float | int] = {
        "total_count": total_count,
        "used_count": used_count,
        "excluded_count": total_count - used_count,
        "max_abs_pct_error": float(max_abs_pct_error),
        "mean_obs": mean_obs,
        "mean_pred": mean_pred,
        "bias": float(err.mean()),
        "bias_pct": ((mean_pred - mean_obs) / mean_obs * 100.0) if mean_obs else float("nan"),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(pct_err))),
        "corr": float(cropped["obs"].corr(cropped["pred"])) if used_count > 1 else float("nan"),
    }
    if include_r2:
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((cropped["obs"] - mean_obs) ** 2))
        result["mpe"] = float(pct_err.mean())
        result["r2"] = float(1.0 - ss_res / ss_tot) if used_count > 1 and ss_tot > 0 else float("nan")
    return result


def compute_density_statistics(
    data: pd.DataFrame,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
) -> dict[str, float | int]:
    """Compute density summary metrics cropped to |percentage error| <= max_abs_pct_error."""
    obs_col = _find_observed_density_col(data)
    if obs_col is None or PREDICTED_DENSITY_COL not in data.columns:
        return _empty_statistics(max_abs_pct_error, 0, include_r2=True)
    obs = pd.to_numeric(data[obs_col], errors="coerce")
    pred = pd.to_numeric(data[PREDICTED_DENSITY_COL], errors="coerce")
    return _compute_error_stats(obs, pred, None, max_abs_pct_error, include_r2=True)


def compute_drag_statistics(
    data: pd.DataFrame,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
) -> dict[str, float | int] | None:
    """Compute atmospheric drag statistics cropped to |percentage error| <= max_abs_pct_error."""
    if OBSERVED_DRAG_COL not in data.columns or PREDICTED_DRAG_COL not in data.columns:
        return None
    obs = pd.to_numeric(data[OBSERVED_DRAG_COL], errors="coerce")
    pred = pd.to_numeric(data[PREDICTED_DRAG_COL], errors="coerce")
    stats = _compute_error_stats(obs, pred, _percentage_error_series(data), max_abs_pct_error, include_r2=False)
    return None if stats["total_count"] == 0 else stats


def compute_altitude_statistics(data: pd.DataFrame) -> dict[str, float | int]:
    """Compute validation metrics comparing observed CHAMP altitude against simulated altitude."""
    if ALTITUDE_COL not in data.columns or SIMULATED_ALTITUDE_COL not in data.columns:
        return {"count": 0}

    obs_m = pd.to_numeric(data[ALTITUDE_COL], errors="coerce").to_numpy(dtype=float)
    pred_m = pd.to_numeric(data[SIMULATED_ALTITUDE_COL], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(obs_m) & np.isfinite(pred_m)
    obs_m, pred_m = obs_m[valid], pred_m[valid]
    count = int(len(obs_m))
    if count == 0:
        return {"count": 0}

    err_m = pred_m - obs_m
    mean_obs_m = float(np.mean(obs_m))
    mean_pred_m = float(np.mean(pred_m))
    bias_m = float(np.mean(err_m))
    nonzero = np.abs(obs_m) > 0
    if np.any(nonzero):
        pct_err = (err_m[nonzero] / obs_m[nonzero]) * 100.0
        mape, mpe = float(np.mean(np.abs(pct_err))), float(np.mean(pct_err))
    else:
        mape = mpe = float("nan")

    corr = (
        float(np.corrcoef(obs_m, pred_m)[0, 1])
        if count > 1 and np.std(obs_m) > 0 and np.std(pred_m) > 0
        else float("nan")
    )
    ss_tot = float(np.sum((obs_m - mean_obs_m) ** 2))
    r2 = float(1.0 - np.sum(err_m**2) / ss_tot) if ss_tot > 0 else float("nan")

    obs_start_km, obs_end_km = float(obs_m[0] / 1000.0), float(obs_m[-1] / 1000.0)
    pred_start_km, pred_end_km = float(pred_m[0] / 1000.0), float(pred_m[-1] / 1000.0)
    return {
        "count": count,
        "mean_obs_km": mean_obs_m / 1000.0,
        "mean_pred_km": mean_pred_m / 1000.0,
        "bias_m": bias_m,
        "bias_km": bias_m / 1000.0,
        "bias_pct": (bias_m / mean_obs_m * 100.0) if mean_obs_m else float("nan"),
        "rmse_m": float(np.sqrt(np.mean(err_m**2))),
        "rmse_km": float(np.sqrt(np.mean(err_m**2))) / 1000.0,
        "mae_m": float(np.mean(np.abs(err_m))),
        "mae_km": float(np.mean(np.abs(err_m))) / 1000.0,
        "mape": mape,
        "mpe": mpe,
        "corr": corr,
        "r2": r2,
        "obs_start_km": obs_start_km,
        "obs_end_km": obs_end_km,
        "obs_decay_km": obs_end_km - obs_start_km,
        "pred_start_km": pred_start_km,
        "pred_end_km": pred_end_km,
        "pred_decay_km": pred_end_km - pred_start_km,
        "end_error_km": pred_end_km - obs_end_km,
    }
