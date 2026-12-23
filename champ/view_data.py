"""Data preparation helpers for the Streamlit Satellite Data Explorer."""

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
from champ.config import EARTH_RADIUS_KM, MAX_STATISTICS_PCT_ERROR
from champ.processing import sample_buckets, time_bucket_indices


def find_date_columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Identify string/object columns that parse mostly as timestamps."""
    found = {}
    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]):
            continue
        parsed = pd.to_datetime(frame[col], errors="coerce", utc=True).dt.tz_localize(None)
        if parsed.notna().sum() >= max(2, int(len(frame) * 0.5)):
            found[col] = parsed
    return found


def orbit_xyz(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Return Cartesian orbit coordinates (km) from X/Y/Z or lat/lon/altitude."""
    names = {str(c).casefold(): c for c in frame.columns}
    for keys in (
        ("x_km", "y_km", "z_km"),
        ("position x (km)", "position y (km)", "position z (km)"),
        ("x", "y", "z"),
    ):
        if all(k in names for k in keys):
            return pd.DataFrame(
                {axis: pd.to_numeric(frame[names[k]], errors="coerce") for axis, k in zip(("x", "y", "z"), keys)},
                index=frame.index,
            ).dropna()

    lat_key = next((names[k] for k in ("lat", "latitude", "latitude (°)") if k in names), None)
    lon_key = next((names[k] for k in ("lon", "long", "longitude", "longitude (°)") if k in names), None)
    alt_key = next((names[k] for k in ("alt", "altitude", "altitude (m)", "altitude_km", "altitude (km)") if k in names), None)
    if lat_key is None or lon_key is None or alt_key is None:
        return None

    lat = np.radians(pd.to_numeric(frame[lat_key], errors="coerce"))
    lon = np.radians(pd.to_numeric(frame[lon_key], errors="coerce"))
    alt_km = pd.to_numeric(frame[alt_key], errors="coerce")
    if "km" not in str(alt_key).casefold():
        alt_km = alt_km / 1000.0
    radius = EARTH_RADIUS_KM + alt_km
    return (
        pd.DataFrame(
            {"x": radius * np.cos(lat) * np.cos(lon), "y": radius * np.cos(lat) * np.sin(lon), "z": radius * np.sin(lat)},
            index=frame.index,
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def sample_series_frame(
    frame: pd.DataFrame,
    axis_is_date: bool,
    interval_size: int,
    interval_unit: str,
    points_per_interval: int,
) -> pd.DataFrame:
    """Sort, deduplicate, and downsample a chart DataFrame along _viewer_x."""
    frame = frame.sort_values("_viewer_x").drop_duplicates("_viewer_x")
    if frame.empty:
        return frame
    buckets = time_bucket_indices(frame["_viewer_x"], axis_is_date, interval_size, interval_unit)
    return sample_buckets(frame, buckets, points_per_interval)


def build_time_presets(first: datetime, last: datetime) -> dict[str, tuple[datetime, datetime]]:
    """Build quick time-window presets suited to the span of the loaded dataset."""
    presets: dict[str, tuple[datetime, datetime]] = {
        f"Whole dataset ({first:%Y-%m-%d} → {last:%Y-%m-%d})": (first, last)
    }
    if (last - first).total_seconds() / 86400.0 <= 35:
        return presets

    highlights = [
        ("Halloween Storm (Oct–Nov 2003)", datetime(2003, 10, 25), datetime(2003, 11, 5)),
        ("Nov 2004 Superstorm", datetime(2004, 11, 6), datetime(2004, 11, 14)),
        ("Solar Maximum (2002–2003)", datetime(2002, 5, 1), datetime(2003, 12, 31, 23, 59, 59)),
        ("Solar Minimum (2008–2009)", datetime(2008, 1, 1), datetime(2009, 8, 1)),
    ]
    for label, s_dt, e_dt in highlights:
        s, e = max(first, s_dt), min(last, e_dt)
        if s < e and (e - s).total_seconds() >= 86400:
            presets[label] = (s, e)
    for year in range(first.year, last.year + 1):
        s, e = max(first, datetime(year, 1, 1)), min(last, datetime(year, 12, 31, 23, 59, 59))
        if s < e:
            presets[f"Year {year}"] = (s, e)
    return presets


def default_sampling_for_span(span_days: float) -> tuple[str, int]:
    """Choose responsive default chart sampling for any window length."""
    for threshold, unit, points in ((730, "Days", 1), (180, "Days", 4), (30, "Days", 12), (7, "Hours", 2)):
        if span_days > threshold:
            return unit, points
    return "Hours", 12


def compute_smoothed_error_frame(frame: pd.DataFrame, axis_is_date: bool, max_points: int = 2500) -> pd.DataFrame:
    """Compute 27-day and 81-day centered rolling average percentage errors."""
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

    work = pd.DataFrame({"_viewer_x": frame["_viewer_x"], "ErrorPct": err_pct}).replace([np.inf, -np.inf], np.nan).dropna()
    work = work[work["ErrorPct"].abs() <= MAX_STATISTICS_PCT_ERROR].sort_values("_viewer_x").drop_duplicates("_viewer_x").reset_index(drop=True)
    if work.empty:
        return work
    if axis_is_date:
        indexed = work.set_index("_viewer_x")["ErrorPct"]
        work["Roll27"] = indexed.rolling("27D", center=True, min_periods=1).mean().to_numpy()
        work["Roll81"] = indexed.rolling("81D", center=True, min_periods=1).mean().to_numpy()
    else:
        work["Roll27"] = work["ErrorPct"].rolling(max(1, min(len(work), 27)), center=True, min_periods=1).mean()
        work["Roll81"] = work["ErrorPct"].rolling(max(1, min(len(work), 81)), center=True, min_periods=1).mean()
    if len(work) > max_points:
        work = work.iloc[np.linspace(0, len(work) - 1, max_points, dtype=int)].copy()
    return work


def compute_gap_safe_orbit_mean(times: pd.Series, values: pd.Series) -> np.ndarray:
    """Compute a 93-minute centered rolling mean on a uniform grid, leaving gaps as NaN."""
    ts = pd.to_datetime(times, errors="coerce")
    vals = pd.to_numeric(values, errors="coerce")
    if ts.notna().sum() < 2:
        return np.full(len(values), np.nan, dtype=float)
    diffs_s = ts[ts.notna()].sort_values().diff().dt.total_seconds().dropna()
    diffs_s = diffs_s[diffs_s > 0]
    median_dt_s = float(diffs_s.median()) if not diffs_s.empty else 60.0
    step_min = 1 if median_dt_s <= 90.0 else max(1, int(round(median_dt_s / 60.0)))
    min_periods = 75 if median_dt_s <= 90.0 else max(2, int(np.ceil(0.8 * (93.0 / step_min))))

    series = pd.Series(vals.to_numpy(dtype=float), index=ts).dropna()
    if series.empty:
        return np.full(len(values), np.nan, dtype=float)
    rolling = series.resample(f"{step_min}min").mean().rolling("93min", min_periods=min_periods, center=True).mean()
    return rolling.reindex(ts, method="nearest", tolerance=pd.Timedelta(minutes=step_min)).to_numpy(dtype=float)


def build_error_histogram_frame(values: pd.Series, bins: int = 50) -> pd.DataFrame:
    """Pre-bin error values for fast Altair histogram rendering."""
    arr = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return pd.DataFrame()
    if float(arr.min()) == float(arr.max()):
        v = float(arr[0])
        pad = max(abs(v) * 0.05, 1.0)
        direction = "Overpredicting (> 0)" if v > 0 else "Underpredicting (< 0)" if v < 0 else "Centered at 0"
        return pd.DataFrame({"bin_start": [v - pad], "bin_end": [v + pad], "bin_mid": [v], "count": [int(arr.size)], "pct": [100.0], "Direction": [direction]})

    counts, edges = np.histogram(arr, bins=int(bins))
    mids = 0.5 * (edges[:-1] + edges[1:])
    directions = np.where(
        edges[:-1] >= 0,
        "Overpredicting (> 0)",
        np.where(edges[1:] <= 0, "Underpredicting (< 0)", np.where(mids >= 0, "Overpredicting (> 0)", "Underpredicting (< 0)")),
    )
    return pd.DataFrame({"bin_start": edges[:-1], "bin_end": edges[1:], "bin_mid": mids, "count": counts.astype(int), "pct": (counts / arr.size) * 100.0, "Direction": directions})


def prepare_validation_scatter(frame: pd.DataFrame, max_points: int = 4000) -> tuple[pd.DataFrame, dict[str, float]]:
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

    x, y = work["CHAMP"].to_numpy(dtype=float), work["Model"].to_numpy(dtype=float)
    n = len(work)
    if n > 1 and float(np.std(x)) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        corr = float(np.corrcoef(x, y)[0, 1])
        ss_tot = float(np.sum((x - np.mean(x)) ** 2))
        r2 = float(1.0 - np.sum((y - x) ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    else:
        slope = intercept = corr = r2 = float("nan")

    fit_stats = {
        "n": float(n),
        "slope": float(slope),
        "intercept": float(intercept),
        "corr": corr,
        "r2": r2,
        "within_25": float(np.mean(np.abs(work["ErrorPct"]) <= 25.0) * 100.0),
        "within_50": float(np.mean(np.abs(work["ErrorPct"]) <= 50.0) * 100.0),
    }
    if n > max_points:
        work = work.iloc[np.linspace(0, n - 1, max_points, dtype=int)].copy()
    return work, fit_stats
