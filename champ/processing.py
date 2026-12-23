"""Archive merging, OMNI2 space-weather driver loading, and time-interval sampling."""

from __future__ import annotations

import re
from calendar import monthrange
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from champ.loader import load_sp3_files_dataframe, load_tnd_dataframe

Product = Literal["combined", "tnd", "sp3"]

TND_FIELDS = ["time", "alt", "density", "lat", "lon", "arglat", "mlat", "mlt", "lst", "shadow"]
SP3_FIELDS = [
    "time", "x_km", "y_km", "z_km", "altitude_km",
    "vx_m_s", "vy_m_s", "vz_m_s", "velocity_m_s", "speed_m_s", "speed_km_s",
]
SPACE_WEATHER_FIELDS = ["daily_solar_flux", "average_solar_flux", "merging_electric_field"]
_SECONDS_PER_UNIT = {"Seconds": 1, "Minutes": 60, "Hours": 3600, "Days": 86400}


def fields_for_product(product: Product) -> list[str]:
    """Return selectable data fields for a CHAMP product."""
    if product == "tnd":
        return [*TND_FIELDS, *SPACE_WEATHER_FIELDS]
    if product == "sp3":
        return [*SP3_FIELDS, *SPACE_WEATHER_FIELDS]
    return [*TND_FIELDS, *[f for f in SP3_FIELDS if f != "time"], *SPACE_WEATHER_FIELDS]


def _to_naive_timestamp(value: datetime | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_convert(None) if ts.tzinfo is not None else ts


def _tnd_month(path: Path) -> tuple[int, int] | None:
    match = re.search(r"(\d{4})-(\d{2})\.nc$", path.name, re.IGNORECASE)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _month_bounds(year: int, month: int) -> tuple[datetime, datetime]:
    return datetime(year, month, 1), datetime(year, month, monthrange(year, month)[1], 23, 59, 59)


def _sp3_interval(path: Path) -> tuple[datetime, datetime] | None:
    match = re.search(r"_(\d{8})_(\d{6})_(\d{8})_(\d{6})_v\d+\.sp3$", path.name, re.IGNORECASE)
    if not match:
        return None

    def _stamp(date_text: str, time_text: str) -> datetime:
        minute = datetime.strptime(date_text + time_text[:4] + "00", "%Y%m%d%H%M%S")
        return minute + timedelta(seconds=int(time_text[4:6]))

    return _stamp(match.group(1), match.group(2)), _stamp(match.group(3), match.group(4))


def available_date_range(data_root: str | Path, product: Product = "combined") -> tuple[datetime, datetime]:
    """Return overall available date bounds for a CHAMP product."""
    root = Path(data_root).expanduser()
    tnd_months = [m for p in sorted((root / "TND_IGG_NetCDF").glob("*.nc")) if (m := _tnd_month(p))]
    sp3_ranges = [r for p in sorted((root / "Orbit_SP3_L06").rglob("*.sp3")) if (r := _sp3_interval(p))]

    tnd_bounds = (_month_bounds(*min(tnd_months))[0], _month_bounds(*max(tnd_months))[1]) if tnd_months else None
    sp3_bounds = (min(r[0] for r in sp3_ranges), max(r[1] for r in sp3_ranges)) if sp3_ranges else None

    if product == "tnd" and tnd_bounds:
        return tnd_bounds
    if product == "sp3" and sp3_bounds:
        return sp3_bounds
    if product == "combined" and tnd_bounds and sp3_bounds:
        low, high = max(tnd_bounds[0], sp3_bounds[0]), min(tnd_bounds[1], sp3_bounds[1])
        if low <= high:
            return low, high
    raise FileNotFoundError(f"No complete {product} product was found under {root}.")


def files_for_date_range(
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
) -> dict[str, list[Path]]:
    """List TND and SP3 source files overlapping [start, end]."""
    root = Path(data_root).expanduser()
    start_dt = _to_naive_timestamp(start).to_pydatetime()
    end_dt = _to_naive_timestamp(end).to_pydatetime()

    tnd_files = [
        p
        for p in sorted((root / "TND_IGG_NetCDF").glob("*.nc"))
        if (ym := _tnd_month(p)) and _month_bounds(*ym)[0] <= end_dt and _month_bounds(*ym)[1] >= start_dt
    ]
    sp3_files = [
        p
        for p in sorted((root / "Orbit_SP3_L06").rglob("*.sp3"))
        if (interval := _sp3_interval(p)) and interval[0] <= end_dt and interval[1] >= start_dt
    ]
    return {"tnd": tnd_files, "sp3": sp3_files}


def load_space_weather_drivers(
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Load hourly NASA OMNI2 drivers and derive 81-day F10.7A and weighted merging Em."""
    root = Path(data_root).expanduser() / "space_weather" / "OMNI2_hourly"
    start_time, end_time = _to_naive_timestamp(start), _to_naive_timestamp(end)
    files = [
        p for year in range(start_time.year - 1, end_time.year + 2) if (p := root / f"omni2_{year}.dat").is_file()
    ]
    if not files:
        return pd.DataFrame(columns=["time", *SPACE_WEATHER_FIELDS])

    frames = []
    for path in files:
        try:
            raw = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2, 15, 16, 24, 50], dtype=float)
        except (pd.errors.ParserError, ValueError) as error:
            raise ValueError(f"Could not parse NASA OMNI2 file {path.name}: {error}") from error
        raw.columns = ["year", "doy", "hour", "by_gsm", "bz_gsm", "speed_km_s", "f107"]
        raw = raw.loc[raw["year"].between(1900, 2200) & raw["doy"].between(1, 366) & raw["hour"].between(0, 23)].copy()
        raw["time"] = (
            pd.to_datetime(raw["year"].astype(int).astype(str) + "-01-01")
            + pd.to_timedelta(raw["doy"].astype(int) - 1, unit="D")
            + pd.to_timedelta(raw["hour"].astype(int), unit="h")
        )
        for col, fill in (("by_gsm", 999.9), ("bz_gsm", 999.9), ("speed_km_s", 9999.0), ("f107", 999.9)):
            raw.loc[raw[col] >= fill, col] = np.nan
        raw.loc[raw["speed_km_s"] <= 0, "speed_km_s"] = np.nan
        raw.loc[raw[["by_gsm", "bz_gsm"]].abs().max(axis=1) > 100, ["by_gsm", "bz_gsm"]] = np.nan
        frames.append(raw[["time", "by_gsm", "bz_gsm", "speed_km_s", "f107"]])

    hourly = pd.concat(frames, ignore_index=True).drop_duplicates("time", keep="last").sort_values("time")
    daily = hourly.assign(date=hourly["time"].dt.floor("D")).groupby("date")["f107"].median()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D")).interpolate(
        limit=3, limit_direction="both"
    )
    average_81day = daily.rolling(81, center=True, min_periods=81).mean()

    by, bz, speed = (hourly[c].to_numpy(dtype=float) for c in ("by_gsm", "bz_gsm", "speed_km_s"))
    raw_em = (
        speed ** (4.0 / 3.0)
        * np.hypot(by, bz) ** (2.0 / 3.0)
        * np.sin(np.arctan2(np.abs(by), bz) / 2.0) ** (8.0 / 3.0)
        / 3000.0
    )
    raw_em[~np.isfinite(raw_em)] = np.nan

    weights = np.exp(-np.arange(3, -1, -1, dtype=float) / 0.5)
    weighted_em = np.full(len(raw_em), np.nan)
    for i in range(len(raw_em)):
        vals = raw_em[max(0, i - 3) : i + 1]
        w = weights[-len(vals) :]
        valid = np.isfinite(vals)
        if valid.any():
            weighted_em[i] = np.average(vals[valid], weights=w[valid])

    drivers = pd.DataFrame({"time": hourly["time"].to_numpy(), "merging_electric_field": weighted_em})
    drivers["daily_solar_flux"] = hourly["time"].dt.floor("D").map(daily)
    drivers["average_solar_flux"] = hourly["time"].dt.floor("D").map(average_81day)
    return drivers[
        drivers["time"].between(start_time - pd.Timedelta(days=1), end_time + pd.Timedelta(days=1))
    ].reset_index(drop=True)


def add_space_weather_drivers(
    data: pd.DataFrame,
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Join solar flux and merging electric field onto a time-stamped DataFrame."""
    if data.empty or "time" not in data.columns:
        return data.copy()
    drivers = load_space_weather_drivers(data_root, start, end)
    if drivers.empty:
        return data.copy()

    output = data.copy()
    output["time"] = pd.to_datetime(output["time"], errors="coerce")
    times = pd.DatetimeIndex(output["time"])
    daily = (
        drivers.assign(_date=drivers["time"].dt.floor("D"))
        .groupby("_date")[["daily_solar_flux", "average_solar_flux"]]
        .first()
    )
    dates = times.floor("D")
    output["daily_solar_flux"] = dates.map(daily["daily_solar_flux"])
    output["average_solar_flux"] = dates.map(daily["average_solar_flux"])

    hourly = drivers.set_index("time")["merging_electric_field"].sort_index()
    hourly = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")).interpolate(
        method="time", limit=2, limit_area="inside"
    )
    prev_h, next_h = times.floor("h"), times.ceil("h")
    v_prev, v_next = hourly.reindex(prev_h).to_numpy(dtype=float), hourly.reindex(next_h).to_numpy(dtype=float)
    frac = (times - prev_h).total_seconds().to_numpy(dtype=float) / 3600.0
    output["merging_electric_field"] = np.where(frac == 0.0, v_prev, v_prev + frac * (v_next - v_prev))
    return output


def _circular_mean_by_bucket(df: pd.DataFrame, column: str, period: float, wrap_positive: bool = False) -> pd.Series:
    """Compute circular mean of a periodic quantity (degrees or hours) per 30 s bucket."""
    radians = df[column] * (2.0 * np.pi / period)
    angular = pd.DataFrame({"_bucket_time": df["_bucket_time"], "_sin": np.sin(radians), "_cos": np.cos(radians)})
    circular = angular.groupby("_bucket_time").mean()
    angles = np.arctan2(circular["_sin"], circular["_cos"])
    if wrap_positive:
        angles = angles % (2.0 * np.pi)
    return angles * (period / (2.0 * np.pi))


def _combine_at_30_seconds(tnd: pd.DataFrame, orbit: pd.DataFrame) -> pd.DataFrame:
    """Average TND samples into 30-second bins and join matching SP3 epochs."""
    tnd = tnd.copy()
    tnd["_bucket_time"] = tnd["time"].dt.floor("30s")
    numeric_cols = [c for c in tnd.select_dtypes(include=["number"]).columns if c != "_bucket_time"]
    cat_cols = [c for c in tnd.columns if c not in {"time", "_bucket_time", *numeric_cols}]

    averages = (
        tnd.groupby("_bucket_time", as_index=False)[numeric_cols].mean()
        if numeric_cols
        else tnd[["_bucket_time"]].drop_duplicates().copy()
    )
    lon_col = next((c for c in numeric_cols if c.casefold() in {"lon", "longitude"}), None)
    if lon_col:
        averages[lon_col] = _circular_mean_by_bucket(tnd, lon_col, 360.0).reindex(averages["_bucket_time"]).to_numpy()
    mlt_col = next((c for c in numeric_cols if c.casefold() == "mlt"), None)
    if mlt_col:
        averages[mlt_col] = _circular_mean_by_bucket(tnd, mlt_col, 24.0, wrap_positive=True).reindex(averages["_bucket_time"]).to_numpy()

    for col in cat_cols:
        modes = tnd.groupby("_bucket_time")[col].agg(lambda v: v.mode().iloc[0] if not v.mode().empty else v.iloc[0])
        averages[col] = averages["_bucket_time"].map(modes)

    if orbit.empty:
        return averages.rename(columns={"_bucket_time": "time"}).sort_values("time").reset_index(drop=True)

    orbit = orbit.copy()
    orbit["_bucket_time"] = orbit["time"].dt.floor("30s")
    return orbit.merge(averages, on="_bucket_time", how="left", suffixes=("", "_tnd")).drop(columns=["_bucket_time"]).sort_values("time").reset_index(drop=True)


def extract_champ_data(
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
    product: Product = "combined",
    selected_tnd_files: list[str | Path] | None = None,
    selected_sp3_files: list[str | Path] | None = None,
    sample_every_seconds: int | None = None,
) -> pd.DataFrame:
    """Extract TND and/or SP3 records for [start, end] and join OMNI2 space weather."""
    if product not in {"combined", "tnd", "sp3"}:
        raise ValueError("product must be 'combined', 'tnd', or 'sp3'")
    start_time, end_time = _to_naive_timestamp(start), _to_naive_timestamp(end)
    if start_time > end_time:
        raise ValueError("start must be earlier than or equal to end")

    step = int(sample_every_seconds) if sample_every_seconds and sample_every_seconds > 30 else None
    root = Path(data_root).expanduser()
    auto_files = files_for_date_range(root, start_time, end_time)
    result = None

    if product in {"combined", "tnd"}:
        tnd_paths = (
            [Path(p) for p in selected_tnd_files if (ym := _tnd_month(Path(p))) and _month_bounds(*ym)[0] <= end_time.to_pydatetime() and _month_bounds(*ym)[1] >= start_time.to_pydatetime()]
            if selected_tnd_files is not None
            else auto_files["tnd"]
        )
        chunks = []
        for path in tnd_paths:
            chunk = load_tnd_dataframe(path)
            chunk["time"] = pd.to_datetime(chunk["time"], utc=True).dt.tz_localize(None)
            chunk = chunk[chunk["time"].between(start_time, end_time)]
            if step is not None and not chunk.empty:
                bucket_sec = chunk["time"].dt.floor("30s").astype("datetime64[s]").astype("int64")
                chunk = chunk[(bucket_sec % step) == 0]
            if not chunk.empty:
                chunks.append(chunk)
        if chunks:
            result = pd.concat(chunks, ignore_index=True).sort_values("time")
            if product == "tnd":
                result = _combine_at_30_seconds(result, pd.DataFrame())
        elif product == "tnd":
            return pd.DataFrame()

    if product in {"combined", "sp3"}:
        sp3_paths = (
            [Path(p) for p in selected_sp3_files if (iv := _sp3_interval(Path(p))) and iv[0] <= end_time.to_pydatetime() and iv[1] >= start_time.to_pydatetime()]
            if selected_sp3_files is not None
            else auto_files["sp3"]
        )
        orbit = load_sp3_files_dataframe(sp3_paths, sample_every_seconds=step)
        if not orbit.empty:
            orbit["time"] = pd.to_datetime(orbit["time"], utc=True).dt.tz_localize(None)
            orbit = orbit[orbit["time"].between(start_time, end_time)].copy().sort_values("time")
        result = orbit if (product == "sp3" or result is None or result.empty) else _combine_at_30_seconds(result, orbit)

    if result is None:
        return pd.DataFrame()
    result = add_space_weather_drivers(result, root, start_time, end_time).sort_values("time").reset_index(drop=True)
    result.attrs.update({"product": product, "start": str(start_time), "end": str(end_time)})
    return result


def time_bucket_indices(values: pd.Series, axis_is_date: bool, interval_size: int, interval_unit: str) -> np.ndarray:
    """Compute integer bucket indices for date/time or numeric axes."""
    if not axis_is_date:
        x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        return np.floor((x - x[0]) / interval_size).astype(int)
    ts = pd.DatetimeIndex(values)
    if interval_unit == "Years":
        return ((ts.year - ts.year[0]) // interval_size).to_numpy()
    if interval_unit == "Months":
        return (((ts.year - ts.year[0]) * 12 + ts.month - ts.month[0]) // interval_size).to_numpy()
    seconds = _SECONDS_PER_UNIT.get(interval_unit)
    if seconds is None:
        raise ValueError("interval_unit must be Seconds, Minutes, Hours, Days, Months, or Years")
    return np.floor((ts - ts[0]).total_seconds() / (seconds * interval_size)).astype(int)


def sample_buckets(frame: pd.DataFrame, bucket: np.ndarray, points_per_interval: int) -> pd.DataFrame:
    """Select evenly spaced row positions from each contiguous bucket."""
    boundaries = np.flatnonzero(bucket[1:] != bucket[:-1]) + 1
    keep = []
    for group in np.split(np.arange(len(frame)), boundaries):
        if len(group) <= points_per_interval:
            keep.extend(group)
        else:
            keep.extend(group[np.linspace(0, len(group) - 1, points_per_interval, dtype=int)])
    return frame.iloc[keep]


def sample_by_interval(data: pd.DataFrame, interval_size: int, interval_unit: str, points_per_interval: int) -> pd.DataFrame:
    """Keep evenly spaced rows within each time interval."""
    if data.empty or "time" not in data.columns:
        return data.copy()
    if interval_size < 1 or points_per_interval < 1:
        raise ValueError("interval_size and points_per_interval must be at least 1")
    frame = data.copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    if frame.empty:
        return frame
    buckets = time_bucket_indices(frame["time"], True, interval_size, interval_unit)
    return sample_buckets(frame, buckets, points_per_interval).reset_index(drop=True)
