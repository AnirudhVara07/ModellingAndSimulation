from datetime import datetime

import numpy as np
import pandas as pd

from champ.columns import (
    ALTITUDE_COL,
    FIELD_LABELS,
    OBSERVED_DENSITY_COL,
    PERCENTAGE_ERROR_COL,
    PREDICTED_DENSITY_COL,
)
from champ.config import (
    EARTH_RADIUS_KM,
    MAX_STATISTICS_PCT_ERROR,
)
from champ.processing import sample_buckets


def find_date_columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
    found = {}
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            continue
        parsed = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.tz_localize(None)
        if parsed.notna().sum() >= max(2, int(len(frame) * 0.5)):
            found[column] = parsed
    return found


def orbit_xyz(frame: pd.DataFrame) -> pd.DataFrame | None:
    names = {str(column).casefold(): column for column in frame.columns}
    candidates = [
        ("x_km", "y_km", "z_km"),
        ("position x (km)", "position y (km)", "position z (km)"),
        ("x", "y", "z"),
    ]
    for keys in candidates:
        if all(key in names for key in keys):
            return pd.DataFrame(
                {
                    axis: pd.to_numeric(frame[names[key]], errors="coerce")
                    for axis, key in zip(("x", "y", "z"), keys)
                },
                index=frame.index,
            ).dropna()

    lat_key = next((names[k] for k in ("lat", "latitude", "latitude (°)") if k in names), None)
    lon_key = next(
        (names[k] for k in ("lon", "long", "longitude", "longitude (°)") if k in names), None
    )
    alt_key = next(
        (
            names[k]
            for k in ("alt", "altitude", "altitude (m)", "altitude_km", "altitude (km)")
            if k in names
        ),
        None,
    )
    if lat_key is None or lon_key is None or alt_key is None:
        return None

    lat = np.radians(pd.to_numeric(frame[lat_key], errors="coerce"))
    lon = np.radians(pd.to_numeric(frame[lon_key], errors="coerce"))
    alt_vals = pd.to_numeric(frame[alt_key], errors="coerce")
    if "km" not in str(alt_key).casefold():
        alt_vals = alt_vals / 1000.0
    radius = EARTH_RADIUS_KM + alt_vals
    xyz = (
        pd.DataFrame(
            {
                "x": radius * np.cos(lat) * np.cos(lon),
                "y": radius * np.cos(lat) * np.sin(lon),
                "z": radius * np.sin(lat),
            },
            index=frame.index,
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    return xyz


def sample_series_frame(
    frame: pd.DataFrame,
    axis_is_date: bool,
    interval_size: int,
    interval_unit: str,
    points_per_interval: int,
) -> pd.DataFrame:
    frame = frame.sort_values("_viewer_x").drop_duplicates("_viewer_x")
    if frame.empty:
        return frame
    if axis_is_date:
        x = pd.DatetimeIndex(frame["_viewer_x"])
        if interval_unit == "Years":
            bucket = (x.year - x.year[0]) // interval_size
        elif interval_unit == "Months":
            bucket = ((x.year - x.year[0]) * 12 + x.month - x.month[0]) // interval_size
        else:
            seconds = {"Days": 86400, "Hours": 3600, "Minutes": 60, "Seconds": 1}[interval_unit]
            bucket = np.floor((x - x[0]).total_seconds() / (seconds * interval_size)).astype(int)
    else:
        x = pd.to_numeric(frame["_viewer_x"], errors="coerce").to_numpy()
        bucket = np.floor((x - x[0]) / interval_size).astype(int)
    return sample_buckets(frame, bucket, points_per_interval)


def build_time_presets(first: datetime, last: datetime) -> dict[str, tuple[datetime, datetime]]:
    """Build quick time-window presets suited to the span of the loaded dataset."""
    presets: dict[str, tuple[datetime, datetime]] = {
        f"Whole dataset ({first:%Y-%m-%d} → {last:%Y-%m-%d})": (first, last)
    }
    span_days = (last - first).total_seconds() / 86400.0
    if span_days <= 35:
        return presets

    highlights = [
        ("Halloween Storm (Oct–Nov 2003)", datetime(2003, 10, 25), datetime(2003, 11, 5)),
        ("Nov 2004 Superstorm", datetime(2004, 11, 6), datetime(2004, 11, 14)),
        ("Solar Maximum (2002–2003)", datetime(2002, 5, 1), datetime(2003, 12, 31, 23, 59, 59)),
        ("Solar Minimum (2008–2009)", datetime(2008, 1, 1), datetime(2009, 8, 1)),
    ]
    for label, start_dt, end_dt in highlights:
        clamped_start = max(first, start_dt)
        clamped_end = min(last, end_dt)
        if clamped_start < clamped_end and (clamped_end - clamped_start).total_seconds() >= 86400:
            presets[label] = (clamped_start, clamped_end)

    for year in range(first.year, last.year + 1):
        y_start = max(first, datetime(year, 1, 1, 0, 0, 0))
        y_end = min(last, datetime(year, 12, 31, 23, 59, 59))
        if y_start < y_end:
            presets[f"Year {year}"] = (y_start, y_end)

    return presets


def default_sampling_for_span(span_days: float) -> tuple[str, int]:
    """Choose responsive default chart sampling for any window from hours to 7+ years."""
    if span_days > 730:
        return "Days", 1
    if span_days > 180:
        return "Days", 4
    if span_days > 30:
        return "Days", 12
    if span_days > 7:
        return "Hours", 2
    return "Hours", 12


def compute_smoothed_error_frame(
    frame: pd.DataFrame,
    axis_is_date: bool,
    max_points: int = 2500,
) -> pd.DataFrame:
    """Compute 27-day and 81-day centered rolling average percentage errors on full filtered data."""
    if "_viewer_x" not in frame.columns or frame.empty:
        return pd.DataFrame()

    if PERCENTAGE_ERROR_COL in frame.columns:
        err_pct = pd.to_numeric(frame[PERCENTAGE_ERROR_COL], errors="coerce")
    elif OBSERVED_DENSITY_COL in frame.columns and PREDICTED_DENSITY_COL in frame.columns:
        obs = pd.to_numeric(frame[OBSERVED_DENSITY_COL], errors="coerce")
        pred = pd.to_numeric(frame[PREDICTED_DENSITY_COL], errors="coerce")
        err_pct = ((pred - obs.where(obs > 0)) / obs.where(obs > 0)) * 100.0
    else:
        return pd.DataFrame()

    work = pd.DataFrame({"_viewer_x": frame["_viewer_x"], "ErrorPct": err_pct})
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    work = work[work["ErrorPct"].abs() <= MAX_STATISTICS_PCT_ERROR]
    if work.empty:
        return pd.DataFrame()

    work = work.sort_values("_viewer_x").drop_duplicates("_viewer_x").reset_index(drop=True)
    if axis_is_date:
        indexed = work.set_index("_viewer_x")["ErrorPct"]
        work["Roll27"] = indexed.rolling("27D", center=True, min_periods=1).mean().to_numpy()
        work["Roll81"] = indexed.rolling("81D", center=True, min_periods=1).mean().to_numpy()
    else:
        w27 = max(1, min(len(work), 27))
        w81 = max(1, min(len(work), 81))
        work["Roll27"] = work["ErrorPct"].rolling(w27, center=True, min_periods=1).mean()
        work["Roll81"] = work["ErrorPct"].rolling(w81, center=True, min_periods=1).mean()

    if len(work) > max_points:
        work = work.iloc[np.linspace(0, len(work) - 1, max_points, dtype=int)].copy()
    return work


def compute_gap_safe_orbit_mean(times: pd.Series, values: pd.Series) -> np.ndarray:
    """Compute a 93-minute centered rolling mean on a uniform grid, leaving gaps as NaN (no spikes)."""
    ts = pd.to_datetime(times, errors="coerce")
    vals = pd.to_numeric(values, errors="coerce")
    valid_mask = ts.notna()
    if valid_mask.sum() < 2:
        return np.full(len(values), np.nan, dtype=float)

    t_valid = ts[valid_mask]
    diffs_s = t_valid.sort_values().diff().dt.total_seconds().dropna()
    diffs_s = diffs_s[diffs_s > 0]
    median_dt_s = float(diffs_s.median()) if not diffs_s.empty else 60.0

    if median_dt_s <= 90.0:
        step_min = 1
        min_periods = 75
    else:
        step_min = max(1, int(round(median_dt_s / 60.0)))
        min_periods = max(2, int(np.ceil(0.8 * (93.0 / step_min))))

    series = pd.Series(vals.to_numpy(dtype=float), index=ts).dropna()
    if series.empty:
        return np.full(len(values), np.nan, dtype=float)

    uniform = series.resample(f"{step_min}min").mean()
    rolling_mean = uniform.rolling("93min", min_periods=min_periods, center=True).mean()

    mapped = rolling_mean.reindex(
        ts,
        method="nearest",
        tolerance=pd.Timedelta(minutes=step_min),
    )
    return mapped.to_numpy(dtype=float)


def build_error_histogram_frame(values: pd.Series, bins: int = 50) -> pd.DataFrame:
    """Pre-bin error values into a compact DataFrame for fast Altair histogram rendering."""
    arr = (
        pd.to_numeric(values, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )
    if arr.size == 0:
        return pd.DataFrame()

    if float(arr.min()) == float(arr.max()):
        v = float(arr[0])
        pad = max(abs(v) * 0.05, 1.0)
        return pd.DataFrame(
            {
                "bin_start": [v - pad],
                "bin_end": [v + pad],
                "bin_mid": [v],
                "count": [int(arr.size)],
                "pct": [100.0],
                "Direction": [
                    "Overpredicting (> 0)"
                    if v > 0
                    else "Underpredicting (< 0)"
                    if v < 0
                    else "Centered at 0"
                ],
            }
        )

    counts, edges = np.histogram(arr, bins=int(bins))
    mids = 0.5 * (edges[:-1] + edges[1:])
    pcts = (counts / arr.size) * 100.0
    directions = np.where(
        edges[:-1] >= 0,
        "Overpredicting (> 0)",
        np.where(
            edges[1:] <= 0,
            "Underpredicting (< 0)",
            np.where(mids >= 0, "Overpredicting (> 0)", "Underpredicting (< 0)"),
        ),
    )
    return pd.DataFrame(
        {
            "bin_start": edges[:-1],
            "bin_end": edges[1:],
            "bin_mid": mids,
            "count": counts.astype(int),
            "pct": pcts,
            "Direction": directions,
        }
    )


def prepare_validation_scatter(
    frame: pd.DataFrame,
    max_points: int = 4000,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Prepare observed vs predicted density scatter data and exact full-sample fit stats."""
    if OBSERVED_DENSITY_COL not in frame.columns or PREDICTED_DENSITY_COL not in frame.columns:
        return pd.DataFrame(), {}

    cols: dict[str, pd.Series] = {
        "CHAMP": pd.to_numeric(frame[OBSERVED_DENSITY_COL], errors="coerce"),
        "Model": pd.to_numeric(frame[PREDICTED_DENSITY_COL], errors="coerce"),
    }
    if ALTITUDE_COL in frame.columns:
        cols["AltitudeKm"] = pd.to_numeric(frame[ALTITUDE_COL], errors="coerce") / 1000.0
    elif FIELD_LABELS["altitude_km"] in frame.columns:
        cols["AltitudeKm"] = pd.to_numeric(frame[FIELD_LABELS["altitude_km"]], errors="coerce")

    work = pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan).dropna(subset=["CHAMP", "Model"])
    work = work[work["CHAMP"] > 0].copy()
    if work.empty:
        return pd.DataFrame(), {}

    work["ErrorPct"] = ((work["Model"] - work["CHAMP"]) / work["CHAMP"]) * 100.0
    work = work[work["ErrorPct"].abs() <= MAX_STATISTICS_PCT_ERROR].copy()
    if work.empty:
        return pd.DataFrame(), {}

    x = work["CHAMP"].to_numpy(dtype=float)
    y = work["Model"].to_numpy(dtype=float)
    n = len(work)
    if n > 1 and float(np.std(x)) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        corr = float(np.corrcoef(x, y)[0, 1])
        ss_res = float(np.sum((y - x) ** 2))
        ss_tot = float(np.sum((x - np.mean(x)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    else:
        slope, intercept, corr, r2 = float("nan"), float("nan"), float("nan"), float("nan")

    within_25 = float(np.mean(np.abs(work["ErrorPct"]) <= 25.0) * 100.0)
    within_50 = float(np.mean(np.abs(work["ErrorPct"]) <= 50.0) * 100.0)

    fit_stats = {
        "n": float(n),
        "slope": float(slope),
        "intercept": float(intercept),
        "corr": corr,
        "r2": r2,
        "within_25": within_25,
        "within_50": within_50,
    }

    if n > max_points:
        work = work.iloc[np.linspace(0, n - 1, max_points, dtype=int)].copy()
    return work, fit_stats
