from __future__ import annotations

from calendar import monthrange
from datetime import datetime, timedelta
from pathlib import Path
import re
from typing import Literal

import pandas as pd
import numpy as np

from champ_data_loader import load_sp3_files_dataframe, load_tnd_dataframe


Product = Literal["combined", "tnd", "sp3"]

TND_FIELDS = ["time", "alt", "density", "lat", "lon", "arglat", "mlat", "mlt", "lst", "shadow"]
SP3_FIELDS = [
    "time", "x_km", "y_km", "z_km", "altitude_km",
    "vx_m_s", "vy_m_s", "vz_m_s", "velocity_m_s", "speed_m_s", "speed_km_s",
]
SPACE_WEATHER_FIELDS = ["daily_solar_flux", "average_solar_flux", "merging_electric_field"]


def fields_for_product(product: Product) -> list[str]:
    """Return selectable data fields, ordered with the most useful fields first."""
    if product == "tnd":
        return [*TND_FIELDS, *SPACE_WEATHER_FIELDS]
    if product == "sp3":
        return [*SP3_FIELDS, *SPACE_WEATHER_FIELDS]
    return [*TND_FIELDS, *[field for field in SP3_FIELDS if field != "time"], *SPACE_WEATHER_FIELDS]


def _tnd_month(path: Path) -> tuple[int, int] | None:
    match = re.search(r"(\d{4})-(\d{2})\.nc$", path.name, re.IGNORECASE)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1)


def _month_end(year: int, month: int) -> datetime:
    return datetime(year, month, monthrange(year, month)[1], 23, 59, 59)


def _sp3_interval(path: Path) -> tuple[datetime, datetime] | None:
    """Read the time interval encoded in a GFZ L06 SP3 filename."""
    match = re.search(
        r"_(\d{8})_(\d{6})_(\d{8})_(\d{6})_v\d+\.sp3$",
        path.name,
        re.IGNORECASE,
    )
    if not match:
        return None

    def parse_stamp(date_text: str, time_text: str) -> datetime:
        # Handles leap seconds written as :60 in some filenames.
        minute = datetime.strptime(date_text + time_text[:4] + "00", "%Y%m%d%H%M%S")
        return minute + timedelta(seconds=int(time_text[4:6]))

    return (
        parse_stamp(match.group(1), match.group(2)),
        parse_stamp(match.group(3), match.group(4)),
    )


def available_date_range(data_root: str | Path, product: Product = "combined") -> tuple[datetime, datetime]:
    """Return the available overall date bounds for a CHAMP product."""
    root = Path(data_root).expanduser()
    tnd_files = sorted((root / "TND_IGG_NetCDF").glob("*.nc"))
    sp3_files = sorted((root / "Orbit_SP3_L06").rglob("*.sp3"))

    tnd_months = [month for path in tnd_files if (month := _tnd_month(path)) is not None]
    sp3_ranges = [interval for path in sp3_files if (interval := _sp3_interval(path)) is not None]

    tnd_bounds = None
    if tnd_months:
        first = min(tnd_months)
        last = max(tnd_months)
        tnd_bounds = (_month_start(*first), _month_end(*last))

    sp3_bounds = None
    if sp3_ranges:
        sp3_bounds = (min(item[0] for item in sp3_ranges), max(item[1] for item in sp3_ranges))

    if product == "tnd" and tnd_bounds:
        return tnd_bounds
    if product == "sp3" and sp3_bounds:
        return sp3_bounds
    if product == "combined" and tnd_bounds and sp3_bounds:
        low = max(tnd_bounds[0], sp3_bounds[0])
        high = min(tnd_bounds[1], sp3_bounds[1])
        if low <= high:
            return low, high
    raise FileNotFoundError(f"No complete {product} product was found under {root}.")


def files_for_date_range(
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
) -> dict[str, list[Path]]:
    """List TND and SP3 source files whose file intervals overlap a date range."""
    root = Path(data_root).expanduser()
    start_time, end_time = pd.Timestamp(start), pd.Timestamp(end)
    if start_time.tzinfo is not None:
        start_time = start_time.tz_convert(None)
    if end_time.tzinfo is not None:
        end_time = end_time.tz_convert(None)
    start_dt, end_dt = start_time.to_pydatetime(), end_time.to_pydatetime()

    tnd_files = []
    for path in sorted((root / "TND_IGG_NetCDF").glob("*.nc")):
        ym = _tnd_month(path)
        if ym and _month_start(*ym) <= end_dt and _month_end(*ym) >= start_dt:
            tnd_files.append(path)

    sp3_files = []
    for path in sorted((root / "Orbit_SP3_L06").rglob("*.sp3")):
        interval = _sp3_interval(path)
        if interval and interval[0] <= end_dt and interval[1] >= start_dt:
            sp3_files.append(path)
    return {"tnd": tnd_files, "sp3": sp3_files}


def load_space_weather_drivers(
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Load hourly NASA OMNI2 drivers and derive F10.7A and CH-Therm Em.

    OMNI2 contains hourly solar-wind speed, GSM IMF By/Bz, and daily F10.7.
    The merging field follows Xiong et al. (2018): Newell coupling function,
    then an exponentially weighted mean over the preceding three hours (tau=0.5 h).
    """
    root = Path(data_root).expanduser() / "space_weather" / "OMNI2_hourly"
    start_time, end_time = pd.Timestamp(start), pd.Timestamp(end)
    first_year = start_time.year - 1
    last_year = end_time.year + 1
    files = [root / f"omni2_{year}.dat" for year in range(first_year, last_year + 1)]
    files = [path for path in files if path.is_file()]
    if not files:
        return pd.DataFrame(columns=["time", *SPACE_WEATHER_FIELDS])

    frames = []
    for path in files:
        try:
            raw = pd.read_csv(
                path,
                sep=r"\s+",
                header=None,
                usecols=[0, 1, 2, 15, 16, 24, 50],
                dtype=float,
            )
        except (pd.errors.ParserError, ValueError) as error:
            raise ValueError(f"Could not parse NASA OMNI2 file {path.name}: {error}") from error
        raw.columns = ["year", "doy", "hour", "by_gsm", "bz_gsm", "speed_km_s", "f107"]
        valid_date = raw["year"].between(1900, 2200) & raw["doy"].between(1, 366) & raw["hour"].between(0, 23)
        raw = raw.loc[valid_date].copy()
        raw["time"] = (
            pd.to_datetime(raw["year"].astype(int).astype(str) + "-01-01")
            + pd.to_timedelta(raw["doy"].astype(int) - 1, unit="D")
            + pd.to_timedelta(raw["hour"].astype(int), unit="h")
        )
        for column, fill in (("by_gsm", 999.9), ("bz_gsm", 999.9), ("speed_km_s", 9999.0), ("f107", 999.9)):
            raw.loc[raw[column] >= fill, column] = np.nan
        raw.loc[raw["speed_km_s"] <= 0, "speed_km_s"] = np.nan
        raw.loc[raw[["by_gsm", "bz_gsm"]].abs().max(axis=1) > 100, ["by_gsm", "bz_gsm"]] = np.nan
        frames.append(raw[["time", "by_gsm", "bz_gsm", "speed_km_s", "f107"]])

    hourly = pd.concat(frames, ignore_index=True).drop_duplicates("time", keep="last").sort_values("time")
    # Build a continuous daily F10.7 series before the centered 81-day mean.
    daily = hourly.assign(date=hourly["time"].dt.floor("D")).groupby("date")["f107"].median()
    complete_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(complete_days).interpolate(limit=3, limit_direction="both")
    average_81day = daily.rolling(81, center=True, min_periods=81).mean()

    by = hourly["by_gsm"].to_numpy(dtype=float)
    bz = hourly["bz_gsm"].to_numpy(dtype=float)
    speed = hourly["speed_km_s"].to_numpy(dtype=float)
    clock_angle = np.arctan2(np.abs(by), bz)
    transverse_field = np.hypot(by, bz)
    raw_merging = speed ** (4.0 / 3.0) * transverse_field ** (2.0 / 3.0)
    raw_merging *= np.sin(clock_angle / 2.0) ** (8.0 / 3.0) / 3000.0
    raw_merging[~np.isfinite(raw_merging)] = np.nan

    # Hourly OMNI input; the weighted window includes this hour and the prior 3 hours.
    weights = np.exp(-np.arange(3, -1, -1, dtype=float) / 0.5)
    weighted_merging = np.full(len(raw_merging), np.nan)
    for index in range(len(raw_merging)):
        lo = max(0, index - 3)
        values = raw_merging[lo:index + 1]
        sample_weights = weights[-len(values):]
        valid = np.isfinite(values)
        if valid.any():
            weighted_merging[index] = np.average(values[valid], weights=sample_weights[valid])

    drivers = pd.DataFrame({
        "time": hourly["time"].to_numpy(),
        "merging_electric_field": weighted_merging,
    })
    drivers["daily_solar_flux"] = hourly["time"].dt.floor("D").map(daily)
    drivers["average_solar_flux"] = hourly["time"].dt.floor("D").map(average_81day)
    return drivers[drivers["time"].between(start_time - pd.Timedelta(days=1), end_time + pd.Timedelta(days=1))].reset_index(drop=True)


def add_space_weather_drivers(
    data: pd.DataFrame,
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Join solar and geomagnetic model inputs onto any time-stamped product."""
    if data.empty or "time" not in data.columns:
        return data.copy()
    drivers = load_space_weather_drivers(data_root, start, end)
    if drivers.empty:
        return data.copy()

    output = data.copy()
    output["time"] = pd.to_datetime(output["time"], errors="coerce")
    times = pd.DatetimeIndex(output["time"])
    daily = drivers.assign(_date=drivers["time"].dt.floor("D")).groupby("_date")[
        ["daily_solar_flux", "average_solar_flux"]
    ].first()
    dates = times.floor("D")
    output["daily_solar_flux"] = dates.map(daily["daily_solar_flux"])
    output["average_solar_flux"] = dates.map(daily["average_solar_flux"])

    hourly = drivers.set_index("time")["merging_electric_field"].sort_index()
    full_hours = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(full_hours).interpolate(method="time", limit=2, limit_area="inside")
    prev_hour = times.floor("h")
    next_hour = times.ceil("h")
    v_prev = hourly.reindex(prev_hour).to_numpy(dtype=float)
    v_next = hourly.reindex(next_hour).to_numpy(dtype=float)
    frac = (times - prev_hour).total_seconds().to_numpy(dtype=float) / 3600.0
    output["merging_electric_field"] = np.where(frac == 0.0, v_prev, v_prev + frac * (v_next - v_prev))
    return output


def extract_champ_data(
    data_root: str | Path,
    start: datetime | pd.Timestamp,
    end: datetime | pd.Timestamp,
    product: Product = "combined",
    selected_tnd_files: list[str | Path] | None = None,
    selected_sp3_files: list[str | Path] | None = None,
    sample_every_seconds: int | None = None,
) -> pd.DataFrame:
    """Extract TND and/or SP3 records for a date range and optionally merge them.

    TND readings are averaged into 30-second buckets. Combined output joins those
    averages to the SP3 record for the same bucket. Standalone TND output also uses
    the 30-second averages. Pass ``sample_every_seconds`` (e.g. 1800 for 30 min)
    to downsample cleanly while reading multi-year archives.
    """
    if product not in {"combined", "tnd", "sp3"}:
        raise ValueError("product must be 'combined', 'tnd', or 'sp3'")

    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    if start_time.tzinfo is not None:
        start_time = start_time.tz_convert(None)
    if end_time.tzinfo is not None:
        end_time = end_time.tz_convert(None)
    if start_time > end_time:
        raise ValueError("start must be earlier than or equal to end")

    step = int(sample_every_seconds) if sample_every_seconds and sample_every_seconds > 30 else None

    root = Path(data_root).expanduser()
    start_dt, end_dt = start_time.to_pydatetime(), end_time.to_pydatetime()
    result = None

    if product in {"combined", "tnd"}:
        tnd_files = (
            [Path(path) for path in selected_tnd_files]
            if selected_tnd_files is not None
            else sorted((root / "TND_IGG_NetCDF").glob("*.nc"))
        )
        month_files = []
        for path in tnd_files:
            ym = _tnd_month(path)
            if ym is None:
                continue
            if _month_start(*ym) <= end_dt and _month_end(*ym) >= start_dt:
                month_files.append(path)
        if month_files:
            month_frames = []
            for path in month_files:
                chunk = load_tnd_dataframe(path)
                chunk["time"] = pd.to_datetime(chunk["time"], utc=True).dt.tz_localize(None)
                chunk = chunk[chunk["time"].between(start_time, end_time)]
                if chunk.empty:
                    continue
                if step is not None:
                    bucket_sec = chunk["time"].dt.floor("30s").astype("datetime64[s]").astype("int64")
                    chunk = chunk[(bucket_sec % step) == 0]
                if not chunk.empty:
                    month_frames.append(chunk)
            if month_frames:
                result = pd.concat(month_frames, ignore_index=True).sort_values("time")
                if product == "tnd" and not result.empty:
                    # Average TND's 10-second samples into the same 30-second cadence as SP3.
                    result = _combine_at_30_seconds(result, pd.DataFrame())
            elif product == "tnd":
                return pd.DataFrame()
        elif product == "tnd":
            return pd.DataFrame()

    if product in {"combined", "sp3"}:
        sp3_paths = []
        candidates = (
            [Path(path) for path in selected_sp3_files]
            if selected_sp3_files is not None
            else (root / "Orbit_SP3_L06").rglob("*.sp3")
        )
        for path in candidates:
            interval = _sp3_interval(path)
            if interval and interval[0] <= end_dt and interval[1] >= start_dt:
                sp3_paths.append(path)
        orbit = load_sp3_files_dataframe(sp3_paths, sample_every_seconds=step)
        if not orbit.empty:
            orbit["time"] = pd.to_datetime(orbit["time"], utc=True).dt.tz_localize(None)
            orbit = orbit[orbit["time"].between(start_time, end_time)].copy().sort_values("time")

        if product == "sp3":
            result = orbit
        elif result is not None and not result.empty:
            result = _combine_at_30_seconds(result, orbit)
        elif result is None or result.empty:
            result = orbit

    if result is None:
        return pd.DataFrame()
    result = add_space_weather_drivers(result, root, start_time, end_time)
    result = result.sort_values("time").reset_index(drop=True)
    result.attrs["product"] = product
    result.attrs["start"] = str(start_time)
    result.attrs["end"] = str(end_time)
    return result


def _combine_at_30_seconds(tnd: pd.DataFrame, orbit: pd.DataFrame) -> pd.DataFrame:
    """Average TND samples into 30-second bins and join matching SP3 epochs."""
    tnd = tnd.copy()
    tnd["_bucket_time"] = tnd["time"].dt.floor("30s")
    numeric_columns = [
        column for column in tnd.select_dtypes(include=["number"]).columns
        if column != "_bucket_time"
    ]
    categorical_columns = [
        column for column in tnd.columns
        if column not in {"time", "_bucket_time", *numeric_columns}
    ]

    if numeric_columns:
        averages = tnd.groupby("_bucket_time", as_index=False)[numeric_columns].mean()
    else:
        averages = tnd[["_bucket_time"]].drop_duplicates().copy()

    # Longitude is angular, so use a circular mean to behave correctly near ±180°.
    longitude = next((column for column in numeric_columns if column.casefold() in {"lon", "longitude"}), None)
    if longitude:
        radians = np.deg2rad(tnd[longitude])
        angular = pd.DataFrame({"_bucket_time": tnd["_bucket_time"], "_sin": np.sin(radians), "_cos": np.cos(radians)})
        circular = angular.groupby("_bucket_time").mean()
        averages[longitude] = np.rad2deg(np.arctan2(circular["_sin"], circular["_cos"])).reindex(averages["_bucket_time"]).to_numpy()

    magnetic_local_time = next((column for column in numeric_columns if column.casefold() == "mlt"), None)
    if magnetic_local_time:
        radians = tnd[magnetic_local_time] * (2.0 * np.pi / 24.0)
        angular = pd.DataFrame({"_bucket_time": tnd["_bucket_time"], "_sin": np.sin(radians), "_cos": np.cos(radians)})
        circular = angular.groupby("_bucket_time").mean()
        averages[magnetic_local_time] = (
            np.arctan2(circular["_sin"], circular["_cos"]).reindex(averages["_bucket_time"]).to_numpy()
            % (2.0 * np.pi)
        ) * (24.0 / (2.0 * np.pi))

    for column in categorical_columns:
        modes = tnd.groupby("_bucket_time")[column].agg(
            lambda values: values.mode().iloc[0] if not values.mode().empty else values.iloc[0]
        )
        averages[column] = averages["_bucket_time"].map(modes)

    if orbit.empty:
        averages = averages.rename(columns={"_bucket_time": "time"})
        return averages.sort_values("time").reset_index(drop=True)

    orbit = orbit.copy()
    orbit["_bucket_time"] = orbit["time"].dt.floor("30s")
    # SP3 records define the output timestamps and cadence.
    merged = orbit.merge(
        averages,
        on="_bucket_time",
        how="left",
        suffixes=("", "_tnd"),
    )
    merged = merged.drop(columns=["_bucket_time"])
    return merged.sort_values("time").reset_index(drop=True)


def sample_by_interval(
    data: pd.DataFrame,
    interval_size: int,
    interval_unit: str,
    points_per_interval: int,
) -> pd.DataFrame:
    """Keep evenly spaced rows within each time interval; preserve all other columns."""
    if data.empty or "time" not in data.columns:
        return data.copy()
    if interval_size < 1 or points_per_interval < 1:
        raise ValueError("interval_size and points_per_interval must be at least 1")

    frame = data.copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    if frame.empty:
        return frame

    timestamps = pd.DatetimeIndex(frame["time"])
    if interval_unit == "Years":
        buckets = (timestamps.year - timestamps.year[0]) // interval_size
    elif interval_unit == "Months":
        month_offsets = (timestamps.year - timestamps.year[0]) * 12 + timestamps.month - timestamps.month[0]
        buckets = month_offsets // interval_size
    else:
        seconds_per_unit = {
            "Seconds": 1,
            "Minutes": 60,
            "Hours": 3600,
            "Days": 86400,
        }.get(interval_unit)
        if seconds_per_unit is None:
            raise ValueError("interval_unit must be Seconds, Minutes, Hours, Days, Months, or Years")
        elapsed = (timestamps - timestamps[0]).total_seconds()
        buckets = (elapsed // (seconds_per_unit * interval_size)).astype(int)

    breaks = pd.Series(buckets).ne(pd.Series(buckets).shift()).to_numpy().nonzero()[0][1:]
    groups = np.split(np.arange(len(frame)), breaks)
    keep = []
    for group in groups:
        if len(group) <= points_per_interval:
            keep.extend(group)
        else:
            keep.extend(group[np.linspace(0, len(group) - 1, points_per_interval, dtype=int)])
    return frame.iloc[keep].reset_index(drop=True)


FIELD_LABELS = {
    "date": "Date",
    "time": "Date and time",
    "timestamp": "Date and time",
    "time_min": "Elapsed time (minutes)",
    "alt": "Altitude (m)",
    "altitude": "Altitude (m)",
    "altitude_km": "Altitude (km)",
    "simulated_altitude": "Simulated altitude (m)",
    "simulated_altitude_km": "Simulated altitude (km)",
    "champ_simulated_altitude": "CHAMP-density simulated altitude (m)",
    "altitude_error": "Altitude error (m)",
    "density": "Neutral density (kg/m³)",
    "density_kg_m3": "Neutral density (kg/m³)",
    "observed_density": "Observed density (kg/m³)",
    "predicted_density": "Predicted density (kg/m³)",
    "error": "Density error (kg/m³)",
    "density_error": "Density error (kg/m³)",
    "percentage_error": "Percentage error (%)",
    "x_km": "Position X (km)",
    "y_km": "Position Y (km)",
    "z_km": "Position Z (km)",
    "x": "Position X (km)",
    "y": "Position Y (km)",
    "z": "Position Z (km)",
    "vx_m_s": "Velocity X (m/s)",
    "vy_m_s": "Velocity Y (m/s)",
    "vz_m_s": "Velocity Z (m/s)",
    "velocity_m_s": "Velocity magnitude (m/s)",
    "speed_m_s": "Speed (m/s)",
    "speed_km_s": "Speed (km/s)",
    "lat": "Latitude (°)",
    "latitude": "Latitude (°)",
    "lon": "Longitude (°)",
    "long": "Longitude (°)",
    "longitude": "Longitude (°)",
    "solar_flux_f107": "Solar flux F10.7",
    "daily_solar_flux": "Daily solar flux F10.7",
    "average_solar_flux": "Average solar flux F10.7",
    "average_solar_flux_f107": "Average solar flux F10.7",
    "f107": "Solar flux F10.7",
    "f107a": "Average solar flux F10.7",
    "merging_electric_field": "Merging electric field (mV/m)",
    "geomag_ap": "Geomagnetic Ap index",
    "drag_accel_m_s2": "Drag acceleration (m/s²)",
    "observed_drag_accel_m_s2": "Drag acceleration (m/s²)",
    "predicted_drag_accel_m_s2": "Predicted drag acceleration (m/s²)",
    "arglat": "Argument of latitude (°)",
    "mlat": "Magnetic latitude (°)",
    "mlt": "Magnetic local time (hours)",
    "magnetic_local_time": "Magnetic local time (hours)",
    "lst": "Local solar time (hours)",
    "shadow": "Shadow",
}

_CANONICAL_LABELS = {label.casefold(): label for label in FIELD_LABELS.values()}


def friendly_column_name(name: str) -> str:
    """Map raw or already-formatted column names to canonical CSV headings."""
    key = str(name).strip().casefold()
    if key in FIELD_LABELS:
        return FIELD_LABELS[key]
    if key in _CANONICAL_LABELS:
        return _CANONICAL_LABELS[key]
    return str(name).replace("_", " ").strip().title()


def make_readable_csv(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with friendly CSV headings and a separate calendar-date field."""
    output = data.copy()
    has_date = any(str(column).casefold() == "date" for column in output.columns)
    time_column = next(
        (column for column in output.columns if str(column).casefold() in {"time", "date and time", "timestamp"}),
        None,
    )
    if time_column is not None and not has_date:
        times = pd.to_datetime(output[time_column], errors="coerce")
        output.insert(0, "date", times.dt.strftime("%Y-%m-%d"))
    rename = {name: friendly_column_name(name) for name in output.columns}
    return output.rename(columns=rename)
