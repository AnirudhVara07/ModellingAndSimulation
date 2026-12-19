from datetime import date, datetime
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from altitude_decay import (
    CHAMP_AREA,
    CHAMP_C_D,
    CHAMP_MASS,
    CHAMP_SIMULATED_ALTITUDE_COL,
    SIMULATED_ALTITUDE_COL,
    add_altitude_simulation,
    optimize_cumulative_decay,
    optimize_drag_parameters,
)
from calculate_drag import CHAMP, add_drag_columns
from champ_data_processing import FIELD_LABELS, extract_champ_data, friendly_column_name, make_readable_csv
from density_simulation import (
    MAX_STATISTICS_PCT_ERROR,
    MAX_VALID_ALTITUDE_KM,
    MAX_VALID_ALTITUDE_M,
    MIN_VALID_ALTITUDE_KM,
    MIN_VALID_ALTITUDE_M,
    compute_density_statistics,
    compute_drag_statistics,
    filter_by_altitude_range,
    filter_by_percentage_error,
    find_altitude_columns,
)
from main import DEFAULT_COMBINED_FIELDS, DEFAULT_DATA_ROOT, has_required_model_columns, run_models

alt.data_transformers.disable_max_rows()


PROJECT_ROOT = Path(__file__).parent
DEFAULT_FILES = [
    PROJECT_ROOT / "density_results.csv",
    PROJECT_ROOT / "processed_champ_data.csv",
    PROJECT_ROOT / "data.csv",
]

OBS_DENSITY_COL = FIELD_LABELS["density"]
PRED_DENSITY_COL = FIELD_LABELS["predicted_density"]
DENSITY_ERROR_COL = FIELD_LABELS["density_error"]
PCT_ERROR_COL = FIELD_LABELS["percentage_error"]
OBS_ALT_COL = FIELD_LABELS["alt"]
OBS_DRAG_COL = FIELD_LABELS["drag_accel_m_s2"]
PRED_DRAG_COL = FIELD_LABELS["predicted_drag_accel_m_s2"]

st.set_page_config(page_title="Satellite Data Explorer — Modelling and Simulation", layout="wide")
st.title("Satellite Data Explorer")
st.markdown("**Modelling and Simulation — Aryan, Joe & Sunny**")
st.write(
    "Compare our CH-Therm-2018 density, drag, and altitude decay model against CHAMP satellite observations. "
    "Filter the date range, inspect model vs CHAMP graphs, view the 3D orbit, and download filtered CSVs."
)


def friendly_name(name: str) -> str:
    return friendly_column_name(name)


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.rename(columns={col: friendly_name(col) for col in frame.columns}).copy()
    if OBS_DENSITY_COL not in renamed.columns and FIELD_LABELS["observed_density"] in renamed.columns:
        renamed = renamed.rename(columns={FIELD_LABELS["observed_density"]: OBS_DENSITY_COL})
    return renamed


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
                {axis: pd.to_numeric(frame[names[key]], errors="coerce") for axis, key in zip(("x", "y", "z"), keys)},
                index=frame.index,
            ).dropna()

    aliases = {str(column).casefold(): column for column in frame.columns}
    lat_key = next((aliases[k] for k in ("lat", "latitude", "latitude (°)") if k in aliases), None)
    lon_key = next((aliases[k] for k in ("lon", "long", "longitude", "longitude (°)") if k in aliases), None)
    alt_key = next((aliases[k] for k in ("alt", "altitude", "altitude (m)", "altitude_km", "altitude (km)") if k in aliases), None)
    if lat_key is None or lon_key is None or alt_key is None:
        return None

    lat = np.radians(pd.to_numeric(frame[lat_key], errors="coerce"))
    lon = np.radians(pd.to_numeric(frame[lon_key], errors="coerce"))
    alt_vals = pd.to_numeric(frame[alt_key], errors="coerce")
    if "km" not in str(alt_key).casefold():
        alt_vals = alt_vals / 1000.0
    radius = 6371.0 + alt_vals
    xyz = pd.DataFrame(
        {
            "x": radius * np.cos(lat) * np.cos(lon),
            "y": radius * np.cos(lat) * np.sin(lon),
            "z": radius * np.sin(lat),
        },
        index=frame.index,
    ).replace([np.inf, -np.inf], np.nan).dropna()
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
    boundaries = np.flatnonzero(bucket[1:] != bucket[:-1]) + 1
    keep = []
    for group in np.split(np.arange(len(frame)), boundaries):
        if len(group) <= points_per_interval:
            keep.extend(group)
        else:
            keep.extend(group[np.linspace(0, len(group) - 1, points_per_interval, dtype=int)])
    return frame.iloc[keep]


@st.cache_data(show_spinner="Loading CSV dataset…")
def load_csv_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    del mtime_ns
    return normalize_columns(pd.read_csv(path_str))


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

    if PCT_ERROR_COL in frame.columns:
        err_pct = pd.to_numeric(frame[PCT_ERROR_COL], errors="coerce")
    elif OBS_DENSITY_COL in frame.columns and PRED_DENSITY_COL in frame.columns:
        obs = pd.to_numeric(frame[OBS_DENSITY_COL], errors="coerce")
        pred = pd.to_numeric(frame[PRED_DENSITY_COL], errors="coerce")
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


def apply_density_constants(frame: pd.DataFrame, scale: float, offset: float) -> pd.DataFrame:
    """Apply scale and bias offset to predicted density and recompute density error columns."""
    out = frame.copy()
    if PRED_DENSITY_COL not in out.columns:
        return out
    pred = pd.to_numeric(out[PRED_DENSITY_COL], errors="coerce") * float(scale) + float(offset)
    out[PRED_DENSITY_COL] = pred
    if OBS_DENSITY_COL in out.columns:
        obs = pd.to_numeric(out[OBS_DENSITY_COL], errors="coerce")
        err = pred - obs
        out[DENSITY_ERROR_COL] = err
        out[PCT_ERROR_COL] = (err / obs.where(obs > 0)) * 100.0
    return out


def optimize_density_constant(frame: pd.DataFrame, target: str = "scale") -> dict:
    """Optimize either density scale factor or bias offset (to 5 s.f.) minimizing RMSE vs CHAMP."""
    obs = pd.to_numeric(frame[OBS_DENSITY_COL], errors="coerce")
    pred = pd.to_numeric(frame[PRED_DENSITY_COL], errors="coerce")
    pct_err = ((pred - obs.where(obs > 0)) / obs.where(obs > 0)) * 100.0
    mask = obs.notna() & pred.notna() & (obs > 0) & (pct_err.abs() <= MAX_STATISTICS_PCT_ERROR)
    o = obs[mask].to_numpy(dtype=float)
    p = pred[mask].to_numpy(dtype=float)
    if o.size == 0 or np.all(p == 0):
        raise ValueError("Not enough valid density rows to optimize.")

    baseline_rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    if target == "scale":
        raw_val = float(np.dot(p, o) / np.dot(p, p))
        best_val = float(f"{raw_val:.5g}")
        best_rmse = float(np.sqrt(np.mean((p * best_val - o) ** 2)))
    else:
        raw_val = float(np.mean(o - p))
        best_val = float(f"{raw_val:.5g}")
        best_rmse = float(np.sqrt(np.mean((p + best_val - o) ** 2)))
    return {
        "target": target,
        "best_value": best_val,
        "best_rmse": best_rmse,
        "baseline_rmse": baseline_rmse,
    }


def render_density_constant_fixer(section_key: str, source_df: pd.DataFrame) -> None:
    """Render shared optimize/reset controls for predicted density scale and bias offset."""
    cur_scale = float(st.session_state.get("opt_density_scale", 1.0))
    cur_offset = float(st.session_state.get("opt_density_offset", 0.0))
    is_default = np.isclose(cur_scale, 1.0) and np.isclose(cur_offset, 0.0)
    with st.expander("Density constants (optimize / reset)", expanded=False):
        dc_cols = st.columns([1.4, 1.2, 1.1, 2.3])
        with dc_cols[0]:
            choice = st.selectbox(
                "Constant to optimize",
                ["Density scale factor", "Density bias offset (kg/m³)"],
                key=f"density_opt_target_{section_key}",
            )
        with dc_cols[1]:
            opt_btn = st.button(
                "Optimize density constant",
                type="primary",
                key=f"btn_opt_density_{section_key}",
            )
        with dc_cols[2]:
            if st.button(
                "Reset density constants",
                key=f"btn_reset_density_{section_key}",
                disabled=is_default,
            ):
                st.session_state.pop("opt_density_scale", None)
                st.session_state.pop("opt_density_offset", None)
                st.session_state.pop("opt_density_result", None)
                st.rerun()
        with dc_cols[3]:
            res = st.session_state.get("opt_density_result")
            rmse_txt = f" · RMSE {res['best_rmse']:.3e}" if res is not None else ""
            st.caption(
                f"Active: `Scale = {cur_scale:.5g}` · `Offset = {cur_offset:.5g} kg/m³`{rmse_txt}"
            )
        if opt_btn:
            try:
                tgt = "scale" if choice == "Density scale factor" else "offset"
                res = optimize_density_constant(source_df, target=tgt)
                if tgt == "scale":
                    st.session_state["opt_density_scale"] = res["best_value"]
                    st.session_state["opt_density_offset"] = 0.0
                else:
                    st.session_state["opt_density_scale"] = 1.0
                    st.session_state["opt_density_offset"] = res["best_value"]
                st.session_state["opt_density_result"] = res
                st.rerun()
            except Exception as error:
                st.error(f"Density optimization failed: {error}")


def build_error_histogram_frame(values: pd.Series, bins: int = 50) -> pd.DataFrame:
    """Pre-bin error values into a compact DataFrame for fast Altair histogram rendering."""
    arr = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return pd.DataFrame()

    if float(arr.min()) == float(arr.max()):
        v = float(arr[0])
        pad = max(abs(v) * 0.05, 1.0)
        return pd.DataFrame({
            "bin_start": [v - pad],
            "bin_end": [v + pad],
            "bin_mid": [v],
            "count": [int(arr.size)],
            "pct": [100.0],
            "Direction": ["Overpredicting (> 0)" if v > 0 else "Underpredicting (< 0)" if v < 0 else "Centered at 0"],
        })

    counts, edges = np.histogram(arr, bins=int(bins))
    mids = 0.5 * (edges[:-1] + edges[1:])
    pcts = (counts / arr.size) * 100.0
    directions = np.where(
        edges[:-1] >= 0,
        "Overpredicting (> 0)",
        np.where(edges[1:] <= 0, "Underpredicting (< 0)", np.where(mids >= 0, "Overpredicting (> 0)", "Underpredicting (< 0)")),
    )
    return pd.DataFrame({
        "bin_start": edges[:-1],
        "bin_end": edges[1:],
        "bin_mid": mids,
        "count": counts.astype(int),
        "pct": pcts,
        "Direction": directions,
    })


def prepare_validation_scatter(
    frame: pd.DataFrame,
    max_points: int = 4000,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Prepare observed vs predicted density scatter data and exact full-sample fit stats."""
    if OBS_DENSITY_COL not in frame.columns or PRED_DENSITY_COL not in frame.columns:
        return pd.DataFrame(), {}

    cols: dict[str, pd.Series] = {
        "CHAMP": pd.to_numeric(frame[OBS_DENSITY_COL], errors="coerce"),
        "Model": pd.to_numeric(frame[PRED_DENSITY_COL], errors="coerce"),
    }
    if OBS_ALT_COL in frame.columns:
        cols["AltitudeKm"] = pd.to_numeric(frame[OBS_ALT_COL], errors="coerce") / 1000.0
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


live_archive_data = st.session_state.get("live_archive_frame")
live_archive_name = st.session_state.get("live_archive_name")

if DEFAULT_DATA_ROOT.is_dir():
    with st.expander("Extract custom date range / full 30s resolution directly from champ_data/", expanded=False):
        st.caption(
            "Load any custom window across the CHAMP + CH-Therm-2018 mission (2002-05-01 to 2009-08-01) "
            "directly from the local archive and run our density, drag, and altitude decay models live."
        )
        ex_cols = st.columns([1, 1, 1.3, 1])
        with ex_cols[0]:
            custom_start = st.date_input(
                "Start date",
                value=date(2003, 10, 27),
                min_value=date(2002, 5, 1),
                max_value=date(2009, 7, 31),
                key="live_extract_start",
            )
        with ex_cols[1]:
            custom_end = st.date_input(
                "End date",
                value=date(2003, 11, 2),
                min_value=date(2002, 5, 1),
                max_value=date(2009, 8, 1),
                key="live_extract_end",
            )
        cadence_options = {
            "30 seconds (full resolution, ≤14 days)": 30,
            "5 minutes": 300,
            "15 minutes": 900,
            "30 minutes": 1800,
            "1 hour": 3600,
        }
        with ex_cols[2]:
            cadence_label = st.selectbox("Sampling cadence", list(cadence_options.keys()), index=0)
        with ex_cols[3]:
            st.write("")
            extract_clicked = st.button("Extract & run model", type="primary", width="stretch")

        if extract_clicked:
            if custom_start >= custom_end:
                st.error("End date must be after start date.")
            else:
                cadence_sec = cadence_options[cadence_label]
                with st.spinner(f"Extracting {custom_start} → {custom_end} ({cadence_label}) and running models…"):
                    try:
                        raw = extract_champ_data(
                            DEFAULT_DATA_ROOT,
                            datetime.combine(custom_start, datetime.min.time()),
                            datetime.combine(custom_end, datetime.min.time()),
                            product="combined",
                            sample_every_seconds=cadence_sec,
                        )
                        keep_fields = [f for f in DEFAULT_COMBINED_FIELDS if f in raw.columns]
                        modeled = run_models(make_readable_csv(raw[keep_fields].copy()))
                        st.session_state["live_archive_frame"] = modeled
                        st.session_state["live_archive_name"] = f"Live archive ({custom_start} to {custom_end}, {cadence_sec}s)"
                        live_archive_data = modeled
                        live_archive_name = st.session_state["live_archive_name"]
                        st.success(f"Loaded {len(modeled):,} modelled rows from local archive.")
                    except Exception as error:
                        st.error(f"Extraction/model failed: {error}")

        if live_archive_data is not None:
            if st.button("Return to full-mission dataset file", width="content"):
                st.session_state.pop("live_archive_frame", None)
                st.session_state.pop("live_archive_name", None)
                live_archive_data = None
                live_archive_name = None
                st.rerun()

uploaded = st.file_uploader("Upload a CSV to view", type=["csv"])
if uploaded is not None:
    try:
        data = normalize_columns(pd.read_csv(uploaded))
        data_name = uploaded.name
        source_key = f"upload:{uploaded.name}:{uploaded.size}"
    except Exception as error:
        st.error(f"Could not read this CSV: {error}")
        st.stop()
elif live_archive_data is not None:
    data = live_archive_data.copy()
    data_name = live_archive_name or "Live CHAMP archive"
    source_key = f"live:{data_name}:{len(data)}"
else:
    available = [path for path in DEFAULT_FILES if path.is_file()]
    if not available:
        st.info("No processed CSV found. Run `python main.py` or `streamlit_extract.py` first, or upload a CSV here.")
        st.stop()
    selected_path = st.selectbox("Data file", available, format_func=lambda path: path.name)
    mtime_ns = selected_path.stat().st_mtime_ns
    data = load_csv_cached(str(selected_path), mtime_ns).copy()
    data_name = selected_path.name
    source_key = f"file:{selected_path}:{mtime_ns}"

if data.empty:
    st.warning("This CSV has no rows.")
    st.stop()

# Allow running our full model directly from the explorer when viewing raw processed CHAMP data.
if PRED_DENSITY_COL not in data.columns and has_required_model_columns(data):
    cached_key = st.session_state.get("explorer_model_source_key")
    cached_frame = st.session_state.get("explorer_model_frame")
    if cached_key == source_key and cached_frame is not None:
        data = cached_frame.copy()
        st.success("Showing live model simulation outputs alongside CHAMP observations.")
    else:
        run_col, info_col = st.columns([1, 3])
        with run_col:
            run_clicked = st.button("Run our model on this dataset", type="primary", width="stretch")
        with info_col:
            st.caption(
                "This CSV contains CHAMP observations and space-weather drivers. "
                "Click to run our CH-Therm-2018 density, drag, and altitude decay models."
            )
        if run_clicked:
            with st.spinner("Running density, drag, and altitude decay models…"):
                try:
                    modeled = run_models(data)
                    modeled.to_csv(PROJECT_ROOT / "density_results.csv", index=False)
                    st.session_state["explorer_model_source_key"] = source_key
                    st.session_state["explorer_model_frame"] = modeled
                    data = modeled.copy()
                    st.success("Model run complete and saved to density_results.csv.")
                except Exception as error:
                    st.error(f"Could not run model on this dataset: {error}")

# If a density-only results file is loaded (or drag is all-zero from legacy C_D=0), enrich on the fly.
if PRED_DENSITY_COL in data.columns:
    drag_col_vals = (
        pd.to_numeric(data[PRED_DRAG_COL], errors="coerce").dropna()
        if PRED_DRAG_COL in data.columns
        else pd.Series(dtype=float)
    )
    needs_drag_recompute = PRED_DRAG_COL not in data.columns or (
        not drag_col_vals.empty and (drag_col_vals == 0).all()
    )
    if needs_drag_recompute:
        data = add_drag_columns(data)
    if SIMULATED_ALTITUDE_COL not in data.columns and OBS_ALT_COL in data.columns:
        try:
            data = add_altitude_simulation(data)
        except Exception:
            pass

st.caption(f"Viewing {data_name}: {len(data):,} rows × {len(data.columns)} columns.")
date_columns = find_date_columns(data)
axis_options = [*date_columns.keys()]
numeric_axis = [column for column in data.columns if pd.api.types.is_numeric_dtype(data[column])]
axis_options += [column for column in numeric_axis if column not in axis_options]
if not axis_options:
    data["Sample number"] = np.arange(len(data))
    axis_options = ["Sample number"]
default_axis = next(
    (name for name in axis_options if name.casefold() in {"date and time", "time", "timestamp"}),
    None,
)
default_axis = default_axis or next(
    (name for name in axis_options if name.casefold() in {"date", "elapsed time (minutes)", "time_min"}),
    axis_options[0],
)
axis_column = st.selectbox("Time / X axis", axis_options, index=axis_options.index(default_axis))

span_days = 0.0
is_full_dataset_window = True

if axis_column in date_columns:
    data["_viewer_x"] = date_columns[axis_column]
    data = data[data["_viewer_x"].notna()].copy()
    first = data["_viewer_x"].min().to_pydatetime()
    last = data["_viewer_x"].max().to_pydatetime()
    if first < last:
        presets = build_time_presets(first, last)
        preset_labels = list(presets.keys())
        preset_start, preset_end = first, last
        if len(preset_labels) > 1:
            chosen_preset = st.selectbox(
                "Quick time window",
                preset_labels,
                index=0,
                key=f"preset_{source_key}",
            )
            preset_start, preset_end = presets[chosen_preset]
        chosen_start, chosen_end = st.slider(
            "Date range",
            first,
            last,
            (preset_start, preset_end),
            format="YYYY-MM-DD HH:mm:ss",
            key=f"slider_{source_key}_{preset_start.isoformat()}_{preset_end.isoformat()}",
        )
        is_full_dataset_window = chosen_start == first and chosen_end == last
        data = data[data["_viewer_x"].between(chosen_start, chosen_end)].copy()
        span_days = (chosen_end - chosen_start).total_seconds() / 86400.0
    axis_label = friendly_name(axis_column)
    axis_is_date = True
else:
    data["_viewer_x"] = pd.to_numeric(data[axis_column], errors="coerce")
    data = data[data["_viewer_x"].notna()].copy()
    low, high = float(data["_viewer_x"].min()), float(data["_viewer_x"].max())
    if low < high:
        chosen_low, chosen_high = st.slider("X range", low, high, (low, high))
        is_full_dataset_window = chosen_low == low and chosen_high == high
        data = data[data["_viewer_x"].between(chosen_low, chosen_high)].copy()
    axis_label = friendly_name(axis_column)
    axis_is_date = False

if data.empty:
    st.warning("No data falls inside the selected range.")
    st.stop()

altitude_columns = find_altitude_columns(data)
restrict_altitude_range = st.checkbox(
    f"Remove all data outside valid altitude range ({MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km)",
    value=False,
    key="restrict_altitude_range",
    disabled=not altitude_columns,
    help=(
        "Removes every point where observed or simulated altitude falls outside "
        f"{MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km before all calculations, "
        "statistics, graphs, 3D orbit rendering, and CSV export."
    ),
)

window_resim_applied = False
if restrict_altitude_range and altitude_columns:
    rows_before_alt = len(data)
    data, _, _ = filter_by_altitude_range(
        data,
        min_alt_m=MIN_VALID_ALTITUDE_M,
        max_alt_m=MAX_VALID_ALTITUDE_M,
        include_simulated=False,
    )
    if (
        OBS_ALT_COL in data.columns
        and SIMULATED_ALTITUDE_COL in data.columns
        and bool(st.session_state.get("alt_resim_window", True))
        and not is_full_dataset_window
        and len(data) >= 2
    ):
        try:
            viewer_x = data["_viewer_x"].copy()
            data = add_altitude_simulation(data.drop(columns=["_viewer_x"], errors="ignore"))
            data["_viewer_x"] = viewer_x.to_numpy()
            window_resim_applied = True
        except Exception:
            pass

    data, _, filtered_alt_cols = filter_by_altitude_range(
        data,
        min_alt_m=MIN_VALID_ALTITUDE_M,
        max_alt_m=MAX_VALID_ALTITUDE_M,
        include_simulated=True,
    )
    removed_alt_rows = rows_before_alt - len(data)
    checked_cols_label = ", ".join(filtered_alt_cols)
    if data.empty:
        st.warning(
            f"No data remains within the {MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km altitude range "
            f"for the selected window ({removed_alt_rows:,} row(s) removed across {checked_cols_label})."
        )
        if not is_full_dataset_window and not bool(st.session_state.get("alt_resim_window", True)):
            if st.button("Re-enable 'Start altitude decay at selected window'", width="content"):
                st.session_state["alt_resim_window"] = True
                st.rerun()
        st.stop()
    if removed_alt_rows > 0:
        st.caption(
            f"Altitude filter active ({MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km): "
            f"removed {removed_alt_rows:,} row(s) outside range across {checked_cols_label} "
            f"({len(data):,} rows remaining)."
        )
    else:
        st.caption(
            f"Altitude filter active ({MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km): "
            f"all {len(data):,} rows in the selected range are within range."
        )

auto_unit, auto_points = default_sampling_for_span(span_days) if axis_is_date else ("X units / samples", 12)
span_bucket = f"{auto_unit}_{auto_points}"

interval_controls = st.columns(3)
with interval_controls[0]:
    interval_size = int(st.number_input("Interval size", min_value=1, value=1, key=f"int_size_{span_bucket}"))
with interval_controls[1]:
    interval_units = ["Years", "Months", "Days", "Hours", "Minutes", "Seconds"] if axis_is_date else ["X units / samples"]
    interval_default = auto_unit if auto_unit in interval_units else interval_units[0]
    interval_unit = st.selectbox(
        "Interval unit",
        interval_units,
        index=interval_units.index(interval_default),
        key=f"int_unit_{span_bucket}",
    )
with interval_controls[2]:
    points_per_interval = int(
        st.number_input("Points per interval", min_value=1, value=auto_points, key=f"int_pts_{span_bucket}")
    )

chart_frame = sample_series_frame(data, axis_is_date, interval_size, interval_unit, points_per_interval)


# ---------------------------------------------------------------------------
# Dedicated Our Model vs CHAMP Comparison Graphs
# ---------------------------------------------------------------------------
has_density_comparison = OBS_DENSITY_COL in data.columns and PRED_DENSITY_COL in data.columns
has_altitude_comparison = OBS_ALT_COL in data.columns and SIMULATED_ALTITUDE_COL in data.columns
has_drag_comparison = OBS_DRAG_COL in data.columns and PRED_DRAG_COL in data.columns

if has_density_comparison or has_altitude_comparison or has_drag_comparison:
    st.divider()
    header_col, reset_all_col = st.columns([3.2, 1.0])
    with header_col:
        st.subheader("Our Model vs CHAMP Observations")

    any_custom_constants = (
        not np.isclose(float(st.session_state.get("opt_density_scale", 1.0)), 1.0)
        or not np.isclose(float(st.session_state.get("opt_density_offset", 0.0)), 0.0)
        or not np.isclose(float(st.session_state.get("opt_champ_c_d", CHAMP_C_D)), CHAMP_C_D)
        or not np.isclose(float(st.session_state.get("opt_champ_area", CHAMP_AREA)), CHAMP_AREA)
        or not np.isclose(float(st.session_state.get("opt_champ_mass", CHAMP_MASS)), CHAMP_MASS)
        or not np.isclose(float(st.session_state.get("opt_decay_c_d", CHAMP_C_D)), CHAMP_C_D)
        or not np.isclose(float(st.session_state.get("opt_decay_area", CHAMP_AREA)), CHAMP_AREA)
        or not np.isclose(float(st.session_state.get("opt_decay_mass", CHAMP_MASS)), CHAMP_MASS)
        or not np.isclose(float(st.session_state.get("drag_c_d", CHAMP.C_D)), CHAMP.C_D)
        or not np.isclose(float(st.session_state.get("drag_cax", CHAMP.CAX)), CHAMP.CAX)
        or not np.isclose(float(st.session_state.get("drag_cay", CHAMP.CAY)), CHAMP.CAY)
        or not np.isclose(float(st.session_state.get("drag_mass", CHAMP.MASS)), CHAMP.MASS)
    )
    with reset_all_col:
        if any_custom_constants:
            if st.button("Reset all constants to defaults", key="btn_reset_all_constants"):
                for key in (
                    "opt_density_scale",
                    "opt_density_offset",
                    "opt_density_result",
                    "opt_champ_c_d",
                    "opt_champ_area",
                    "opt_champ_mass",
                    "opt_drag_result",
                    "opt_decay_c_d",
                    "opt_decay_area",
                    "opt_decay_mass",
                    "opt_decay_result",
                    "drag_c_d",
                    "drag_cax",
                    "drag_cay",
                    "drag_mass",
                ):
                    st.session_state.pop(key, None)
                st.rerun()

    raw_density_data = data
    active_density_scale = float(st.session_state.get("opt_density_scale", 1.0))
    active_density_offset = float(st.session_state.get("opt_density_offset", 0.0))
    if has_density_comparison and (
        not np.isclose(active_density_scale, 1.0) or not np.isclose(active_density_offset, 0.0)
    ):
        data = apply_density_constants(data, active_density_scale, active_density_offset)
        chart_frame = sample_series_frame(
            data, axis_is_date, interval_size, interval_unit, points_per_interval
        )

    if has_density_comparison:
        stats = compute_density_statistics(data, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)
        kpi_cols = st.columns(4)
        kpi_cols_2 = st.columns(4)
        if stats["used_count"] > 0:
            kpi_cols[0].metric("CHAMP mean density", f"{stats['mean_obs']:.3e} kg/m³")
            kpi_cols[1].metric(
                "Our model mean density",
                f"{stats['mean_pred']:.3e} kg/m³",
                delta=f"{stats['bias_pct']:+.1f}%" if np.isfinite(stats["bias_pct"]) else None,
            )
            kpi_cols[2].metric(
                "Density MAPE / RMSE",
                f"{stats['mape']:.1f}%",
                delta=f"RMSE {stats['rmse']:.2e}",
                delta_color="off",
            )
            kpi_cols[3].metric(
                "Density correlation (r)",
                f"{stats['corr']:.3f}" if np.isfinite(stats["corr"]) else "N/A",
            )

            kpi_cols_2[0].metric("Density MAE", f"{stats['mae']:.3e} kg/m³")
            kpi_cols_2[1].metric(
                "Mean error (bias)",
                f"{stats['bias']:+.3e} kg/m³",
                delta=f"MPE {stats['mpe']:+.1f}%",
                delta_color="off",
            )
            kpi_cols_2[2].metric(
                "Coefficient of determination (R²)",
                f"{stats['r2']:.3f}" if np.isfinite(stats["r2"]) else "N/A",
            )
            kpi_cols_2[3].metric(
                f"Stats rows (|err| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%)",
                f"{stats['used_count']:,}",
                delta=f"{stats['excluded_count']:,} cropped" if stats["excluded_count"] > 0 else "0 cropped",
                delta_color="off",
            )
            alt_note = (
                f" and altitude within {MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km"
                if restrict_altitude_range and altitude_columns
                else ""
            )
            st.caption(
                f"All error metrics, correlation, and summary statistics are computed with "
                f"|percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%{alt_note} "
                f"({stats['used_count']:,} of {stats['total_count']:,} valid rows; "
                f"{stats['excluded_count']:,} extreme outlier rows excluded)."
            )
        else:
            st.warning(
                f"No rows in the selected range have |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}% "
                f"for summary statistics."
            )

    tab_labels = []
    if has_density_comparison:
        tab_labels.append("Neutral Density")
        tab_labels.append("Model Validation")
    if has_altitude_comparison:
        tab_labels.append("Orbital Altitude")
    if has_drag_comparison:
        tab_labels.append("Atmospheric Drag")

    tabs = st.tabs(tab_labels)
    tab_index = 0
    x_type = "temporal" if axis_is_date else "quantitative"
    x_tooltip = alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label)

    if has_density_comparison:
        with tabs[tab_index]:
            tab_index += 1
            render_density_constant_fixer("neutral_density", raw_density_data)
            log_scale = st.checkbox("Logarithmic density Y-axis", value=False, key="density_log_scale")

            density_plot = chart_frame[["_viewer_x", OBS_DENSITY_COL, PRED_DENSITY_COL]].rename(
                columns={
                    OBS_DENSITY_COL: "CHAMP observed",
                    PRED_DENSITY_COL: "Our model (CH-Therm-2018)",
                }
            )
            density_long = density_plot.melt(
                id_vars="_viewer_x", var_name="Series", value_name="Density"
            ).dropna(subset=["Density"])
            if log_scale:
                density_long = density_long[density_long["Density"] > 0]

            density_chart = (
                alt.Chart(density_long)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                    y=alt.Y(
                        "Density:Q",
                        title=OBS_DENSITY_COL,
                        scale=alt.Scale(type="log" if log_scale else "linear", zero=False),
                    ),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(
                            domain=["CHAMP observed", "Our model (CH-Therm-2018)"],
                            range=["#1f77b4", "#ff6b35"],
                        ),
                        title="Model / Source",
                    ),
                    tooltip=[
                        x_tooltip,
                        alt.Tooltip("Series:N", title="Source"),
                        alt.Tooltip("Density:Q", title="Density (kg/m³)", format=".4e"),
                    ],
                )
                .properties(height=360, title="Thermospheric Neutral Density: CHAMP Observed vs Our Model")
                .interactive()
            )
            st.altair_chart(density_chart, width="stretch")

            err_col, scatter_col = st.columns(2, gap="large")
            with err_col:
                if PCT_ERROR_COL in chart_frame.columns:
                    err_df = chart_frame[["_viewer_x", PCT_ERROR_COL]].rename(
                        columns={PCT_ERROR_COL: "ErrorPct"}
                    ).dropna()
                    err_df = err_df[err_df["ErrorPct"].abs() <= MAX_STATISTICS_PCT_ERROR]
                    err_line = (
                        alt.Chart(err_df)
                        .mark_line(color="#9467bd", strokeWidth=1.8)
                        .encode(
                            x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                            y=alt.Y("ErrorPct:Q", title=PCT_ERROR_COL),
                            tooltip=[
                                x_tooltip,
                                alt.Tooltip("ErrorPct:Q", title="Error (%)", format="+.2f"),
                            ],
                        )
                    )
                    zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
                        color="#666666", strokeDash=[4, 4]
                    ).encode(y="y:Q")
                    st.altair_chart(
                        (err_line + zero_rule)
                        .properties(
                            height=280,
                            title=f"Model Percentage Error Over Time (|error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%)",
                        )
                        .interactive(),
                        width="stretch",
                    )

            with scatter_col:
                scatter_df = chart_frame[[OBS_DENSITY_COL, PRED_DENSITY_COL]].rename(
                    columns={OBS_DENSITY_COL: "CHAMP", PRED_DENSITY_COL: "Model"}
                ).dropna()
                if not scatter_df.empty:
                    low_val = float(min(scatter_df["CHAMP"].min(), scatter_df["Model"].min()))
                    high_val = float(max(scatter_df["CHAMP"].max(), scatter_df["Model"].max()))
                    parity = pd.DataFrame({"x": [low_val, high_val], "y": [low_val, high_val]})
                    points = (
                        alt.Chart(scatter_df)
                        .mark_circle(size=28, opacity=0.55, color="#1f77b4")
                        .encode(
                            x=alt.X("CHAMP:Q", title="CHAMP observed density (kg/m³)", scale=alt.Scale(zero=False)),
                            y=alt.Y("Model:Q", title="Our model predicted density (kg/m³)", scale=alt.Scale(zero=False)),
                            tooltip=[
                                alt.Tooltip("CHAMP:Q", title="CHAMP", format=".4e"),
                                alt.Tooltip("Model:Q", title="Our model", format=".4e"),
                            ],
                        )
                    )
                    parity_line = (
                        alt.Chart(parity)
                        .mark_line(color="#ff6b35", strokeDash=[5, 4], strokeWidth=2)
                        .encode(x="x:Q", y="y:Q")
                    )
                    st.altair_chart(
                        (points + parity_line)
                        .properties(height=280, title="Our Model vs CHAMP Parity Plot (1:1 dashed)")
                        .interactive(),
                        width="stretch",
                    )

        with tabs[tab_index]:
            tab_index += 1
            render_density_constant_fixer("model_validation", raw_density_data)
            val_cropped = filter_by_percentage_error(data, MAX_STATISTICS_PCT_ERROR)
            if val_cropped.empty:
                st.warning(
                    f"No rows with |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}% "
                    "are available for validation plots."
                )
            else:
                # --- A. Smoothed percentage error (27-day & 81-day rolling average) ---
                st.markdown("#### A. Smoothed Percentage Error")
                st.caption(
                    "27-day (1 solar rotation) and 81-day (3 solar rotations) centered rolling averages "
                    f"computed across all {len(val_cropped):,} valid rows (|error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%) "
                    "to highlight long-term seasonal and solar-cycle error patterns."
                )
                smooth_cols = st.columns(3)
                with smooth_cols[0]:
                    show_roll_27 = st.checkbox(
                        "27-day rolling mean" if axis_is_date else "27-sample rolling mean",
                        value=True,
                        key="val_roll_27",
                    )
                with smooth_cols[1]:
                    show_roll_81 = st.checkbox(
                        "81-day rolling mean" if axis_is_date else "81-sample rolling mean",
                        value=True,
                        key="val_roll_81",
                    )
                with smooth_cols[2]:
                    show_raw_pct_err = st.checkbox(
                        "Show raw percentage error",
                        value=True,
                        key="val_show_raw_err",
                    )

                smooth_df = compute_smoothed_error_frame(data, axis_is_date=axis_is_date)
                if not smooth_df.empty:
                    if axis_is_date and span_days < 27:
                        st.caption(
                            f"Selected window spans {span_days:.1f} day(s) (< 27 days); "
                            "rolling averages use available points inside the window."
                        )
                    smooth_layers = []
                    if show_raw_pct_err:
                        raw_layer = (
                            alt.Chart(smooth_df)
                            .mark_line(color="#b8b8d1", opacity=0.4, strokeWidth=1)
                            .encode(
                                x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                                y=alt.Y("ErrorPct:Q", title="Percentage error (%)"),
                                tooltip=[
                                    x_tooltip,
                                    alt.Tooltip("ErrorPct:Q", title="Raw error (%)", format="+.2f"),
                                ],
                            )
                        )
                        smooth_layers.append(raw_layer)

                    roll_series_map: dict[str, tuple[str, str]] = {}
                    label_27 = "27-day rolling mean" if axis_is_date else "27-sample rolling mean"
                    label_81 = "81-day rolling mean" if axis_is_date else "81-sample rolling mean"
                    if show_roll_27:
                        roll_series_map["Roll27"] = (label_27, "#1f77b4")
                    if show_roll_81:
                        roll_series_map["Roll81"] = (label_81, "#ff6b35")

                    if roll_series_map:
                        roll_plot = smooth_df[["_viewer_x", *roll_series_map.keys()]].rename(
                            columns={k: v[0] for k, v in roll_series_map.items()}
                        )
                        roll_long = roll_plot.melt(
                            id_vars="_viewer_x", var_name="Window", value_name="RollingErrorPct"
                        ).dropna()
                        roll_layer = (
                            alt.Chart(roll_long)
                            .mark_line(strokeWidth=2.5)
                            .encode(
                                x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                                y=alt.Y("RollingErrorPct:Q", title="Percentage error (%)"),
                                color=alt.Color(
                                    "Window:N",
                                    scale=alt.Scale(
                                        domain=[v[0] for v in roll_series_map.values()],
                                        range=[v[1] for v in roll_series_map.values()],
                                    ),
                                    title="Smoothing window",
                                ),
                                tooltip=[
                                    x_tooltip,
                                    alt.Tooltip("Window:N", title="Series"),
                                    alt.Tooltip("RollingErrorPct:Q", title="Smoothed error (%)", format="+.2f"),
                                ],
                            )
                        )
                        smooth_layers.append(roll_layer)

                    zero_rule_val = (
                        alt.Chart(pd.DataFrame({"y": [0.0]}))
                        .mark_rule(color="#444444", strokeDash=[5, 4], strokeWidth=1.5)
                        .encode(y="y:Q")
                    )
                    smooth_layers.append(zero_rule_val)

                    if len(smooth_layers) > 1:
                        smooth_chart = smooth_layers[0]
                        for layer in smooth_layers[1:]:
                            smooth_chart = smooth_chart + layer
                        st.altair_chart(
                            smooth_chart.properties(
                                height=340,
                                title=f"Smoothed Percentage Error Over Time (|error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%)",
                            ).interactive(),
                            width="stretch",
                        )
                    else:
                        st.info("Enable at least one error series above to display the smoothed error chart.")

                st.divider()

                # --- B. Error distribution histogram & C. Observed vs predicted density ---
                val_left, val_right = st.columns(2, gap="large")

                with val_left:
                    st.markdown("#### B. Error Distribution")
                    hist_opt_cols = st.columns([1.4, 1])
                    with hist_opt_cols[0]:
                        hist_metric = st.radio(
                            "Error metric",
                            ["Percentage error (%)", "Density error (kg/m³)"],
                            horizontal=True,
                            key="val_hist_metric",
                        )
                    with hist_opt_cols[1]:
                        hist_bins = st.slider("Histogram bins", min_value=15, max_value=100, value=50, step=5, key="val_hist_bins")

                    if hist_metric == "Percentage error (%)":
                        if PCT_ERROR_COL in val_cropped.columns:
                            err_series = pd.to_numeric(val_cropped[PCT_ERROR_COL], errors="coerce")
                        else:
                            obs_s = pd.to_numeric(val_cropped[OBS_DENSITY_COL], errors="coerce")
                            pred_s = pd.to_numeric(val_cropped[PRED_DENSITY_COL], errors="coerce")
                            err_series = ((pred_s - obs_s) / obs_s.where(obs_s > 0)) * 100.0
                        x_hist_title = "Percentage error (%)"
                        val_fmt = "+.2f"
                        unit_suffix = "%"
                    else:
                        obs_s = pd.to_numeric(val_cropped[OBS_DENSITY_COL], errors="coerce")
                        pred_s = pd.to_numeric(val_cropped[PRED_DENSITY_COL], errors="coerce")
                        err_series = pred_s - obs_s
                        x_hist_title = "Density error: Predicted − Observed (kg/m³)"
                        val_fmt = "+.3e"
                        unit_suffix = " kg/m³"

                    err_clean = err_series.replace([np.inf, -np.inf], np.nan).dropna()
                    hist_df = build_error_histogram_frame(err_clean, bins=hist_bins)
                    if not hist_df.empty:
                        mean_err = float(err_clean.mean())
                        median_err = float(err_clean.median())
                        std_err = float(err_clean.std()) if len(err_clean) > 1 else 0.0
                        pct_over = float((err_clean > 0).mean() * 100.0)
                        pct_under = float((err_clean < 0).mean() * 100.0)

                        bars = (
                            alt.Chart(hist_df)
                            .mark_bar(opacity=0.85, stroke="#ffffff", strokeWidth=0.4)
                            .encode(
                                x=alt.X("bin_start:Q", title=x_hist_title),
                                x2="bin_end:Q",
                                y=alt.Y("count:Q", title="Number of observations"),
                                color=alt.Color(
                                    "Direction:N",
                                    scale=alt.Scale(
                                        domain=["Underpredicting (< 0)", "Overpredicting (> 0)"],
                                        range=["#1f77b4", "#ff6b35"],
                                    ),
                                    title="Model bias",
                                ),
                                tooltip=[
                                    alt.Tooltip("bin_start:Q", title="Bin start", format=val_fmt),
                                    alt.Tooltip("bin_end:Q", title="Bin end", format=val_fmt),
                                    alt.Tooltip("count:Q", title="Count", format=","),
                                    alt.Tooltip("pct:Q", title="Share (%)", format=".2f"),
                                ],
                            )
                        )
                        ref_lines_df = pd.DataFrame({
                            "x": [0.0, mean_err, median_err],
                            "Marker": ["Zero (0)", "Mean", "Median"],
                        })
                        ref_rules = (
                            alt.Chart(ref_lines_df)
                            .mark_rule(strokeWidth=2, strokeDash=[5, 3])
                            .encode(
                                x="x:Q",
                                color=alt.Color(
                                    "Marker:N",
                                    scale=alt.Scale(
                                        domain=["Zero (0)", "Mean", "Median"],
                                        range=["#333333", "#d62728", "#2ca02c"],
                                    ),
                                    title="Reference",
                                ),
                                tooltip=[
                                    alt.Tooltip("Marker:N", title="Reference"),
                                    alt.Tooltip("x:Q", title="Value", format=val_fmt),
                                ],
                            )
                        )
                        st.altair_chart(
                            (bars + ref_rules)
                            .resolve_scale(color="independent")
                            .properties(height=360, title=f"Distribution of {hist_metric}")
                            .interactive(),
                            width="stretch",
                        )
                        bias_summary = (
                            "systematically underpredicting"
                            if mean_err < 0
                            else "systematically overpredicting"
                            if mean_err > 0
                            else "unbiased on average"
                        )
                        st.caption(
                            f"Mean: **{mean_err:{val_fmt}}{unit_suffix}** · "
                            f"Median: **{median_err:{val_fmt}}{unit_suffix}** · "
                            f"Std dev: **{std_err:{val_fmt.lstrip('+')}}{unit_suffix}** | "
                            f"Underpredicting (< 0): **{pct_under:.1f}%** · "
                            f"Overpredicting (> 0): **{pct_over:.1f}%** ({bias_summary})."
                        )

                with val_right:
                    st.markdown("#### C. Observed vs Predicted Density")
                    par_opt_cols = st.columns(3)
                    with par_opt_cols[0]:
                        val_log_axes = st.checkbox("Log–log scale", value=False, key="val_parity_log")
                    with par_opt_cols[1]:
                        show_25_band = st.checkbox("Show ±25% bounds", value=True, key="val_parity_25")
                    with par_opt_cols[2]:
                        show_ols_fit = st.checkbox("Show linear fit", value=True, key="val_parity_ols")

                    val_scatter, fit_stats = prepare_validation_scatter(data, max_points=4000)
                    if not val_scatter.empty:
                        plot_scatter = val_scatter.copy()
                        if val_log_axes:
                            plot_scatter = plot_scatter[(plot_scatter["CHAMP"] > 0) & (plot_scatter["Model"] > 0)]

                        if not plot_scatter.empty:
                            low_v = float(min(plot_scatter["CHAMP"].min(), plot_scatter["Model"].min()))
                            high_v = float(max(plot_scatter["CHAMP"].max(), plot_scatter["Model"].max()))
                            scale_type = "log" if val_log_axes else "linear"

                            has_alt_color = "AltitudeKm" in plot_scatter.columns and plot_scatter["AltitudeKm"].notna().any()
                            scatter_tooltips = [
                                alt.Tooltip("CHAMP:Q", title="Observed (kg/m³)", format=".4e"),
                                alt.Tooltip("Model:Q", title="Predicted (kg/m³)", format=".4e"),
                                alt.Tooltip("ErrorPct:Q", title="Error (%)", format="+.2f"),
                            ]
                            if has_alt_color:
                                scatter_tooltips.append(
                                    alt.Tooltip("AltitudeKm:Q", title="Altitude (km)", format=".1f")
                                )

                            scatter_enc = {
                                "x": alt.X(
                                    "CHAMP:Q",
                                    title="Observed CHAMP density (kg/m³)",
                                    scale=alt.Scale(type=scale_type, domain=[low_v, high_v], zero=False),
                                ),
                                "y": alt.Y(
                                    "Model:Q",
                                    title="Predicted model density (kg/m³)",
                                    scale=alt.Scale(type=scale_type, domain=[low_v, high_v], zero=False),
                                ),
                                "tooltip": scatter_tooltips,
                            }
                            if has_alt_color:
                                scatter_enc["color"] = alt.Color(
                                    "AltitudeKm:Q",
                                    title="Altitude (km)",
                                    scale=alt.Scale(scheme="viridis"),
                                )
                                pts_layer = alt.Chart(plot_scatter).mark_circle(size=24, opacity=0.5).encode(**scatter_enc)
                            else:
                                pts_layer = (
                                    alt.Chart(plot_scatter)
                                    .mark_circle(size=24, opacity=0.5, color="#1f77b4")
                                    .encode(**scatter_enc)
                                )

                            x_grid = np.geomspace(low_v, high_v, 60) if val_log_axes else np.linspace(low_v, high_v, 60)
                            ref_rows = [pd.DataFrame({"x": x_grid, "y": x_grid, "Line": "Ideal (y = x)"})]
                            line_domain = ["Ideal (y = x)"]
                            line_colors = ["#ff6b35"]

                            if show_25_band:
                                ref_rows.append(pd.DataFrame({"x": x_grid, "y": x_grid * 1.25, "Line": "+25% bound"}))
                                ref_rows.append(pd.DataFrame({"x": x_grid, "y": x_grid * 0.75, "Line": "-25% bound"}))
                                line_domain.extend(["+25% bound", "-25% bound"])
                                line_colors.extend(["#888888", "#888888"])

                            if show_ols_fit and np.isfinite(fit_stats.get("slope", np.nan)):
                                y_fit = fit_stats["slope"] * x_grid + fit_stats["intercept"]
                                fit_df = pd.DataFrame({"x": x_grid, "y": y_fit, "Line": "Linear fit"})
                                if val_log_axes:
                                    fit_df = fit_df[fit_df["y"] > 0]
                                if not fit_df.empty:
                                    ref_rows.append(fit_df)
                                    line_domain.append("Linear fit")
                                    line_colors.append("#d62728")

                            ref_df = pd.concat(ref_rows, ignore_index=True)
                            ref_df = ref_df[(ref_df["y"] >= low_v) & (ref_df["y"] <= high_v)]

                            ideal_layer = (
                                alt.Chart(ref_df[ref_df["Line"] == "Ideal (y = x)"])
                                .mark_line(color="#ff6b35", strokeWidth=2.4, strokeDash=[6, 4])
                                .encode(x="x:Q", y="y:Q")
                            )
                            val_chart = pts_layer + ideal_layer

                            if show_25_band:
                                bounds_df = ref_df[ref_df["Line"].isin(["+25% bound", "-25% bound"])]
                                bounds_layer = (
                                    alt.Chart(bounds_df)
                                    .mark_line(color="#777777", strokeWidth=1.2, strokeDash=[3, 3])
                                    .encode(x="x:Q", y="y:Q", detail="Line:N")
                                )
                                val_chart = val_chart + bounds_layer

                            if show_ols_fit and "Linear fit" in ref_df["Line"].values:
                                fit_layer = (
                                    alt.Chart(ref_df[ref_df["Line"] == "Linear fit"])
                                    .mark_line(color="#d62728", strokeWidth=2.0)
                                    .encode(x="x:Q", y="y:Q")
                                )
                                val_chart = val_chart + fit_layer

                            st.altair_chart(
                                val_chart.properties(
                                    height=360,
                                    title="Observed vs Predicted Density (dashed orange: y = x, red: linear fit)",
                                ).interactive(),
                                width="stretch",
                            )
                            slope_str = (
                                f"y = {fit_stats['slope']:.3f}x {fit_stats['intercept']:+.2e}"
                                if np.isfinite(fit_stats.get("slope", np.nan))
                                else "N/A"
                            )
                            st.caption(
                                f"Full-sample validation (n = {int(fit_stats['n']):,}, showing {len(plot_scatter):,} points): "
                                f"**r = {fit_stats['corr']:.3f}**, **R² = {fit_stats['r2']:.3f}**, "
                                f"fit `{slope_str}` | Within ±25%: **{fit_stats['within_25']:.1f}%**, "
                                f"within ±50%: **{fit_stats['within_50']:.1f}%**."
                            )

    if has_altitude_comparison:
        with tabs[tab_index]:
            tab_index += 1
            alt_opt_cols = st.columns(4)
            with alt_opt_cols[0]:
                resim_window = st.checkbox(
                    "Start altitude decay at selected window",
                    value=True,
                    key="alt_resim_window",
                    help="Re-integrates the altitude decay ODE from CHAMP's altitude at the beginning of the selected range.",
                )
            with alt_opt_cols[1]:
                show_orbit_avg = st.checkbox(
                    "Overlay CHAMP 1-orbit (~92 min) mean",
                    value=axis_is_date,
                    disabled=not axis_is_date,
                )
            with alt_opt_cols[2]:
                show_model_orbit_avg = st.checkbox(
                    "Overlay our model 1-orbit (~92 min) mean",
                    value=axis_is_date,
                    disabled=not axis_is_date,
                    key="alt_show_model_orbit_avg",
                )
            with alt_opt_cols[3]:
                show_champ_sim = st.checkbox(
                    "Show CHAMP-density simulated decay",
                    value=CHAMP_SIMULATED_ALTITUDE_COL in data.columns,
                    disabled=CHAMP_SIMULATED_ALTITUDE_COL not in data.columns and not resim_window,
                )
            show_only_means = st.checkbox(
                "Show 1-orbit means only (CHAMP & our model)",
                value=False,
                disabled=not axis_is_date,
                key="alt_show_only_means",
            )

            active_c_d = float(st.session_state.get("opt_champ_c_d", CHAMP_C_D))
            active_area = float(st.session_state.get("opt_champ_area", CHAMP_AREA))
            active_mass = float(st.session_state.get("opt_champ_mass", CHAMP_MASS))
            is_default_drag = (
                np.isclose(active_c_d, CHAMP_C_D)
                and np.isclose(active_area, CHAMP_AREA)
                and np.isclose(active_mass, CHAMP_MASS)
            )
            opt_cols = st.columns([1.2, 1.3, 1.1, 2.4])
            with opt_cols[0]:
                opt_target_label = st.selectbox(
                    "Constant to optimize",
                    ["CHAMP_C_D", "CHAMP_MASS", "CHAMP_AREA"],
                    index=0,
                    key="opt_target_select",
                )
            with opt_cols[1]:
                opt_clicked = st.button(
                    "Optimize selected constant",
                    type="primary",
                    key="btn_optimize_drag_params",
                )
            with opt_cols[2]:
                if st.button(
                    "Reset altitude constants",
                    key="btn_reset_drag_params",
                    disabled=is_default_drag,
                ):
                    st.session_state.pop("opt_champ_c_d", None)
                    st.session_state.pop("opt_champ_area", None)
                    st.session_state.pop("opt_champ_mass", None)
                    st.session_state.pop("opt_drag_result", None)
                    st.rerun()

            target_map = {
                "CHAMP_C_D": "c_d",
                "CHAMP_MASS": "mass",
                "CHAMP_AREA": "area",
            }
            if opt_clicked:
                opt_target = target_map[opt_target_label]
                progress_bar = st.progress(0.0, text=f"Optimizing {opt_target_label}…")
                try:
                    opt_result = optimize_drag_parameters(
                        data.drop(columns=["_viewer_x"], errors="ignore"),
                        target=opt_target,
                        c_d=active_c_d,
                        area=active_area,
                        mass=active_mass,
                        progress_callback=lambda step, total: progress_bar.progress(
                            step / max(total, 1),
                            text=f"Optimizing {opt_target_label}… ({step}/{total})",
                        ),
                    )
                    st.session_state["opt_champ_c_d"] = opt_result["best_c_d"]
                    st.session_state["opt_champ_area"] = opt_result["best_area"]
                    st.session_state["opt_champ_mass"] = opt_result["best_mass"]
                    st.session_state["opt_drag_result"] = opt_result
                    active_c_d = opt_result["best_c_d"]
                    active_area = opt_result["best_area"]
                    active_mass = opt_result["best_mass"]
                    is_default_drag = False
                    progress_bar.empty()
                    st.success(
                        f"Best `{opt_target_label} = {opt_result['best_value']:.5g}` — "
                        f"Active: `C_D = {active_c_d:.5g}`, "
                        f"`Area = {active_area:.5g} m²`, "
                        f"`Mass = {active_mass:.5g} kg` · "
                        f"RMSE {opt_result['best_rmse_m']:,.1f} m "
                        f"(baseline {opt_result['baseline_rmse_m']:,.1f} m)."
                    )
                except Exception as error:
                    progress_bar.empty()
                    st.error(f"Optimization failed: {error}")

            stored_opt = st.session_state.get("opt_drag_result")
            with opt_cols[3]:
                rmse_note = (
                    f" · RMSE {stored_opt['best_rmse_m']:,.1f} m"
                    if stored_opt is not None
                    else ""
                )
                st.caption(
                    f"Active: `C_D = {active_c_d:.5g}` · "
                    f"`Area = {active_area:.5g} m²` · "
                    f"`Mass = {active_mass:.5g} kg`{rmse_note}"
                )

            if stored_opt is not None and isinstance(stored_opt.get("results"), pd.DataFrame):
                with st.expander(f"Top 5 {stored_opt.get('target', 'c_d').upper()} optimization results", expanded=False):
                    st.dataframe(stored_opt["results"].head(5), hide_index=True, use_container_width=True)

            alt_source = data.copy()
            need_resim = (
                not is_default_drag
                or (resim_window and not is_full_dataset_window and not window_resim_applied)
            )
            if need_resim and len(alt_source) >= 2:
                try:
                    viewer_x = alt_source["_viewer_x"].copy()
                    alt_source = add_altitude_simulation(
                        alt_source.drop(columns=["_viewer_x"], errors="ignore"),
                        c_d=active_c_d,
                        area=active_area,
                        mass=active_mass,
                    )
                    alt_source["_viewer_x"] = viewer_x.to_numpy()
                except Exception:
                    pass
            if span_days > 60:
                st.caption(
                    "Note: CHAMP performed periodic altitude-raising orbital reboosts over its multi-year mission, "
                    "while the simulated curves model pure atmospheric drag decay without thruster manoeuvres. "
                    "Use the Quick time window or Date range slider to zoom into a reboost-free period."
                )

            if (show_orbit_avg or show_model_orbit_avg or show_only_means) and axis_is_date:
                alt_sorted = alt_source.sort_values("_viewer_x").copy()
                if show_orbit_avg or show_only_means:
                    alt_sorted["CHAMP orbit-mean altitude"] = compute_gap_safe_orbit_mean(
                        alt_sorted["_viewer_x"], alt_sorted[OBS_ALT_COL]
                    )
                if (show_model_orbit_avg or show_only_means) and SIMULATED_ALTITUDE_COL in alt_sorted.columns:
                    alt_sorted["Our model orbit-mean altitude"] = compute_gap_safe_orbit_mean(
                        alt_sorted["_viewer_x"], alt_sorted[SIMULATED_ALTITUDE_COL]
                    )
                alt_source = alt_sorted

            alt_chart_frame = sample_series_frame(
                alt_source, axis_is_date, interval_size, interval_unit, points_per_interval
            )

            if show_only_means and axis_is_date:
                series_map: dict[str, tuple[str, str]] = {}
                if "CHAMP orbit-mean altitude" in alt_chart_frame.columns:
                    series_map["CHAMP orbit-mean altitude"] = ("CHAMP 1-orbit mean", "#17becf")
                if "Our model orbit-mean altitude" in alt_chart_frame.columns:
                    series_map["Our model orbit-mean altitude"] = ("Our model 1-orbit mean", "#d62728")
            else:
                series_map = {
                    OBS_ALT_COL: ("CHAMP observed altitude", "#1f77b4"),
                }
                if show_orbit_avg and "CHAMP orbit-mean altitude" in alt_chart_frame.columns:
                    series_map["CHAMP orbit-mean altitude"] = ("CHAMP 1-orbit mean", "#17becf")
                if SIMULATED_ALTITUDE_COL in alt_chart_frame.columns:
                    series_map[SIMULATED_ALTITUDE_COL] = ("Our model simulated altitude", "#ff6b35")
                if show_model_orbit_avg and "Our model orbit-mean altitude" in alt_chart_frame.columns:
                    series_map["Our model orbit-mean altitude"] = ("Our model 1-orbit mean", "#d62728")
                if show_champ_sim and CHAMP_SIMULATED_ALTITUDE_COL in alt_chart_frame.columns:
                    series_map[CHAMP_SIMULATED_ALTITUDE_COL] = ("CHAMP-density simulated altitude", "#2ca02c")

            alt_km = pd.DataFrame({"_viewer_x": alt_chart_frame["_viewer_x"]})
            domain = []
            color_range = []
            for col_name, (label, color) in series_map.items():
                if col_name in alt_chart_frame.columns:
                    alt_km[label] = pd.to_numeric(alt_chart_frame[col_name], errors="coerce") / 1000.0
                    domain.append(label)
                    color_range.append(color)

            alt_long = alt_km.melt(
                id_vars="_viewer_x", var_name="Series", value_name="AltitudeKm"
            )

            alt_chart = (
                alt.Chart(alt_long)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                    y=alt.Y("AltitudeKm:Q", title="Altitude (km)", scale=alt.Scale(zero=False)),
                    color=alt.Color("Series:N", scale=alt.Scale(domain=domain, range=color_range), title="Series"),
                    tooltip=[
                        x_tooltip,
                        alt.Tooltip("Series:N", title="Series"),
                        alt.Tooltip("AltitudeKm:Q", title="Altitude (km)", format=".4f"),
                    ],
                )
                .properties(height=360, title="Orbital Altitude: CHAMP Observed vs Our Model Simulation")
                .interactive()
            )
            st.altair_chart(alt_chart, width="stretch")

            # Zoomed decay-from-start comparison in metres so subtle drag decay is clearly visible.
            decay_cols = [c for c in (SIMULATED_ALTITUDE_COL, CHAMP_SIMULATED_ALTITUDE_COL) if c in alt_chart_frame.columns]
            if decay_cols:
                decay_c_d = float(st.session_state.get("opt_decay_c_d", CHAMP_C_D))
                decay_area = float(st.session_state.get("opt_decay_area", CHAMP_AREA))
                decay_mass = float(st.session_state.get("opt_decay_mass", CHAMP_MASS))
                decay_is_default = (
                    np.isclose(decay_c_d, CHAMP_C_D)
                    and np.isclose(decay_area, CHAMP_AREA)
                    and np.isclose(decay_mass, CHAMP_MASS)
                )
                dc_row = st.columns([1.2, 1.3, 1.1, 2.4])
                with dc_row[0]:
                    decay_target_label = st.selectbox(
                        "Decay constant to optimize",
                        ["CHAMP_C_D", "CHAMP_MASS", "CHAMP_AREA"],
                        index=0,
                        key="opt_decay_target_select",
                    )
                with dc_row[1]:
                    decay_opt_clicked = st.button(
                        "Optimize cumulative decay",
                        type="primary",
                        key="btn_optimize_cum_decay",
                    )
                with dc_row[2]:
                    if st.button(
                        "Reset decay constants",
                        key="btn_reset_cum_decay",
                        disabled=decay_is_default,
                    ):
                        for key in ("opt_decay_c_d", "opt_decay_area", "opt_decay_mass", "opt_decay_result"):
                            st.session_state.pop(key, None)
                        st.rerun()

                if decay_opt_clicked:
                    decay_target = target_map[decay_target_label]
                    decay_bar = st.progress(0.0, text=f"Optimizing cumulative decay ({decay_target_label})…")
                    try:
                        decay_res = optimize_cumulative_decay(
                            data.drop(columns=["_viewer_x"], errors="ignore"),
                            target=decay_target,
                            c_d=decay_c_d,
                            area=decay_area,
                            mass=decay_mass,
                            progress_callback=lambda step, total: decay_bar.progress(
                                step / max(total, 1),
                                text=f"Optimizing cumulative decay ({decay_target_label})… ({step}/{total})",
                            ),
                        )
                        st.session_state["opt_decay_c_d"] = decay_res["best_c_d"]
                        st.session_state["opt_decay_area"] = decay_res["best_area"]
                        st.session_state["opt_decay_mass"] = decay_res["best_mass"]
                        st.session_state["opt_decay_result"] = decay_res
                        decay_c_d = decay_res["best_c_d"]
                        decay_area = decay_res["best_area"]
                        decay_mass = decay_res["best_mass"]
                        decay_is_default = False
                        decay_bar.empty()
                        st.success(
                            f"Best cumulative-decay `{decay_target_label} = {decay_res['best_value']:.5g}` — "
                            f"RMSE {decay_res['best_rmse_m']:,.1f} m "
                            f"(baseline {decay_res['baseline_rmse_m']:,.1f} m)."
                        )
                    except Exception as error:
                        decay_bar.empty()
                        st.error(f"Cumulative decay optimization failed: {error}")

                stored_decay = st.session_state.get("opt_decay_result")
                with dc_row[3]:
                    decay_rmse_note = (
                        f" · RMSE {stored_decay['best_rmse_m']:,.1f} m"
                        if stored_decay is not None
                        else ""
                    )
                    st.caption(
                        f"Active decay: `C_D = {decay_c_d:.5g}` · "
                        f"`Area = {decay_area:.5g} m²` · "
                        f"`Mass = {decay_mass:.5g} kg`{decay_rmse_note}"
                    )

                decay_chart_source = alt_chart_frame
                if not decay_is_default and len(data) >= 2:
                    try:
                        sim_custom = add_altitude_simulation(
                            data.drop(columns=["_viewer_x"], errors="ignore"),
                            c_d=decay_c_d,
                            area=decay_area,
                            mass=decay_mass,
                        )
                        sim_custom["_viewer_x"] = data["_viewer_x"].to_numpy()
                        if CHAMP_SIMULATED_ALTITUDE_COL in data.columns:
                            sim_custom[CHAMP_SIMULATED_ALTITUDE_COL] = data[CHAMP_SIMULATED_ALTITUDE_COL].to_numpy()
                        decay_chart_source = sample_series_frame(
                            sim_custom, axis_is_date, interval_size, interval_unit, points_per_interval
                        )
                    except Exception:
                        pass

                decay_df = pd.DataFrame({"_viewer_x": decay_chart_source["_viewer_x"]})
                decay_domain = []
                decay_colors = []
                if SIMULATED_ALTITUDE_COL in decay_chart_source.columns:
                    sim_vals = pd.to_numeric(decay_chart_source[SIMULATED_ALTITUDE_COL], errors="coerce")
                    first_sim = sim_vals.dropna().iloc[0] if sim_vals.notna().any() else np.nan
                    decay_df["Our model decay"] = sim_vals - first_sim
                    decay_domain.append("Our model decay")
                    decay_colors.append("#ff6b35")
                if CHAMP_SIMULATED_ALTITUDE_COL in decay_chart_source.columns:
                    champ_sim_vals = pd.to_numeric(decay_chart_source[CHAMP_SIMULATED_ALTITUDE_COL], errors="coerce")
                    first_cs = champ_sim_vals.dropna().iloc[0] if champ_sim_vals.notna().any() else np.nan
                    decay_df["CHAMP-density decay"] = champ_sim_vals - first_cs
                    decay_domain.append("CHAMP-density decay")
                    decay_colors.append("#2ca02c")

                decay_long = decay_df.melt(
                    id_vars="_viewer_x", var_name="Series", value_name="DeltaAltM"
                ).dropna(subset=["DeltaAltM"])
                decay_chart = (
                    alt.Chart(decay_long)
                    .mark_line(strokeWidth=2.2)
                    .encode(
                        x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                        y=alt.Y("DeltaAltM:Q", title="Cumulative altitude change (m)"),
                        color=alt.Color(
                            "Series:N",
                            scale=alt.Scale(domain=decay_domain, range=decay_colors),
                            title="Drag decay driver",
                        ),
                        tooltip=[
                            x_tooltip,
                            alt.Tooltip("Series:N", title="Series"),
                            alt.Tooltip("DeltaAltM:Q", title="Δh (m)", format="+.2f"),
                        ],
                    )
                    .properties(height=260, title="Cumulative Drag-Induced Altitude Decay (m)")
                    .interactive()
                )
                st.altair_chart(decay_chart, width="stretch")

    if has_drag_comparison:
        with tabs[tab_index]:
            tab_index += 1
            with st.expander("Drag constants (adjustable / resettable)", expanded=False):
                d_cols = st.columns(4)
                with d_cols[0]:
                    drag_c_d = st.number_input(
                        "C_D",
                        min_value=0.0,
                        max_value=10.0,
                        value=float(st.session_state.get("drag_c_d", CHAMP.C_D)),
                        step=0.05,
                        format="%.5g",
                        key="drag_c_d",
                    )
                with d_cols[1]:
                    drag_cax = st.number_input(
                        "CAX (m²)",
                        min_value=0.0,
                        max_value=10.0,
                        value=float(st.session_state.get("drag_cax", CHAMP.CAX)),
                        step=0.01,
                        format="%.4f",
                        key="drag_cax",
                    )
                with d_cols[2]:
                    drag_cay = st.number_input(
                        "CAY (m²)",
                        min_value=0.0,
                        max_value=10.0,
                        value=float(st.session_state.get("drag_cay", CHAMP.CAY)),
                        step=0.01,
                        format="%.4f",
                        key="drag_cay",
                    )
                with d_cols[3]:
                    drag_mass = st.number_input(
                        "Mass (kg)",
                        min_value=1.0,
                        max_value=2000.0,
                        value=float(st.session_state.get("drag_mass", CHAMP.MASS)),
                        step=1.0,
                        format="%.1f",
                        key="drag_mass",
                    )
                db_cols = st.columns([1.2, 1.2, 1.2, 1.4])
                with db_cols[0]:
                    if st.button("Optimize Drag C_D", type="primary", key="btn_drag_opt_cd"):
                        obs_d = pd.to_numeric(data[OBS_DRAG_COL], errors="coerce")
                        pred_d = pd.to_numeric(data[PRED_DRAG_COL], errors="coerce")
                        valid_d = obs_d.notna() & pred_d.notna() & (obs_d > 0) & (pred_d > 0)
                        if valid_d.any():
                            od = obs_d[valid_d].to_numpy(dtype=float)
                            pd_arr = pred_d[valid_d].to_numpy(dtype=float)
                            ratio = float(np.dot(pd_arr, od) / np.dot(pd_arr, pd_arr))
                            best_drag_cd = float(f"{CHAMP.C_D * ratio:.5g}")
                            st.session_state["drag_c_d"] = best_drag_cd
                            st.rerun()
                with db_cols[1]:
                    if st.button("Use Altitude tab C_D", key="btn_drag_sync_cd"):
                        st.session_state["drag_c_d"] = float(
                            st.session_state.get("opt_champ_c_d", CHAMP_C_D)
                        )
                        st.rerun()
                with db_cols[2]:
                    if st.button("Reset drag constants", key="btn_reset_drag_tab_constants"):
                        for key in ("drag_c_d", "drag_cax", "drag_cay", "drag_mass"):
                            st.session_state.pop(key, None)
                        st.rerun()

            drag_is_default = (
                np.isclose(drag_c_d, CHAMP.C_D)
                and np.isclose(drag_cax, CHAMP.CAX)
                and np.isclose(drag_cay, CHAMP.CAY)
                and np.isclose(drag_mass, CHAMP.MASS)
            )
            if drag_is_default:
                drag_data = data
                drag_chart_frame = chart_frame
            else:
                drag_data = add_drag_columns(
                    data,
                    c_d=drag_c_d,
                    cax=drag_cax,
                    cay=drag_cay,
                    mass=drag_mass,
                )
                drag_chart_frame = sample_series_frame(
                    drag_data, axis_is_date, interval_size, interval_unit, points_per_interval
                )

            drag_stats = compute_drag_statistics(drag_data, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)
            if drag_stats is not None and drag_stats["used_count"] > 0:
                drag_kpis = st.columns(4)
                drag_kpis[0].metric("CHAMP mean drag", f"{drag_stats['mean_obs']:.3e} m/s²")
                drag_kpis[1].metric(
                    "Our model mean drag",
                    f"{drag_stats['mean_pred']:.3e} m/s²",
                    delta=f"{drag_stats['bias_pct']:+.1f}%" if np.isfinite(drag_stats["bias_pct"]) else None,
                )
                drag_kpis[2].metric(
                    "Drag MAPE / RMSE",
                    f"{drag_stats['mape']:.1f}%",
                    delta=f"RMSE {drag_stats['rmse']:.2e}",
                    delta_color="off",
                )
                drag_kpis[3].metric(
                    "Drag correlation (r)",
                    f"{drag_stats['corr']:.3f}" if np.isfinite(drag_stats["corr"]) else "N/A",
                )
            drag_plot = drag_chart_frame[["_viewer_x", OBS_DRAG_COL, PRED_DRAG_COL]].rename(
                columns={
                    OBS_DRAG_COL: "CHAMP observed-density drag",
                    PRED_DRAG_COL: "Our model predicted-density drag",
                }
            )
            drag_long = drag_plot.melt(
                id_vars="_viewer_x", var_name="Series", value_name="DragAccel"
            ).dropna(subset=["DragAccel"])

            drag_chart = (
                alt.Chart(drag_long)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                    y=alt.Y("DragAccel:Q", title="Drag acceleration (m/s²)", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(
                            domain=["CHAMP observed-density drag", "Our model predicted-density drag"],
                            range=["#1f77b4", "#ff6b35"],
                        ),
                        title="Source",
                    ),
                    tooltip=[
                        x_tooltip,
                        alt.Tooltip("Series:N", title="Source"),
                        alt.Tooltip("DragAccel:Q", title="Drag (m/s²)", format=".4e"),
                    ],
                )
                .properties(height=360, title="Atmospheric Drag Acceleration: CHAMP vs Our Model")
                .interactive()
            )
            st.altair_chart(drag_chart, width="stretch")


# ---------------------------------------------------------------------------
# 3D Satellite View
# ---------------------------------------------------------------------------
st.divider()
st.subheader("3D satellite view")
exaggeration = st.slider("Altitude exaggeration", 1, 40, 12)
orbit_minutes = st.slider("3D orbit window (minutes)", 30, 360, 100, step=10)
orbit_data = data.copy()
if axis_is_date:
    orbit_start = orbit_data["_viewer_x"].min()
    orbit_data = orbit_data[orbit_data["_viewer_x"] <= orbit_start + pd.Timedelta(minutes=orbit_minutes)]
else:
    orbit_start = orbit_data["_viewer_x"].min()
    x_name = axis_column.casefold()
    if "second" in x_name or x_name.endswith("_s"):
        orbit_span = orbit_minutes * 60
    elif "hour" in x_name:
        orbit_span = orbit_minutes / 60
    elif "day" in x_name:
        orbit_span = orbit_minutes / (60 * 24)
    else:
        orbit_span = orbit_minutes
    orbit_data = orbit_data[orbit_data["_viewer_x"] <= orbit_start + orbit_span]
xyz = orbit_xyz(orbit_data)
if xyz is None:
    st.info("This CSV has no position X/Y/Z or latitude/longitude/altitude fields for a 3D orbit.")
else:
    radius = np.sqrt((xyz ** 2).sum(axis=1))
    view_radius = 6371.0 + (radius - 6371.0) * exaggeration
    xyz = xyz.mul(view_radius / radius, axis=0)
    if len(xyz) > 1500:
        xyz = xyz.iloc[np.linspace(0, len(xyz) - 1, 1500, dtype=int)]

    angle = np.linspace(0, 2 * np.pi, 48)
    lat_grid = np.linspace(-np.pi / 2, np.pi / 2, 24)
    earth_x = 6371 * np.outer(np.cos(angle), np.cos(lat_grid))
    earth_y = 6371 * np.outer(np.sin(angle), np.cos(lat_grid))
    earth_z = 6371 * np.outer(np.ones_like(angle), np.sin(lat_grid))
    figure = go.Figure()
    figure.add_trace(
        go.Surface(
            x=earth_x,
            y=earth_y,
            z=earth_z,
            colorscale=[[0, "#123b72"], [0.5, "#2468a0"], [1, "#83c5e8"]],
            showscale=False,
            opacity=0.72,
            name="Earth",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=xyz.x,
            y=xyz.y,
            z=xyz.z,
            mode="lines",
            line={"color": "#ff6b6b", "width": 5},
            name="Satellite path",
        )
    )
    figure.update_layout(
        height=500,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        scene={"xaxis_title": "X (km)", "yaxis_title": "Y (km)", "zaxis_title": "Z (km)", "aspectmode": "data"},
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
    st.caption(
        f"Showing up to {orbit_minutes} minutes of the path. Altitude is exaggerated "
        f"{exaggeration}×; Earth stays at scale."
    )


# ---------------------------------------------------------------------------
# General Multi-Field Readings Explorer
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Selected readings")
numeric_fields = [
    column for column in data.columns
    if column not in {axis_column, "_viewer_x"}
    and pd.api.types.is_numeric_dtype(data[column])
]
default_fields = [
    column for column in numeric_fields
    if column.casefold() in {
        "alt", "altitude", "altitude_km", "altitude (m)", "altitude (km)",
        "simulated_altitude", "simulated altitude (m)",
        "champ_simulated_altitude", "champ-density simulated altitude (m)",
        "altitude_error", "altitude error (m)",
        "density", "density_kg_m3", "neutral density (kg/m³)",
        "observed_density", "observed density (kg/m³)",
        "predicted_density", "predicted density (kg/m³)",
        "density_error", "density error (kg/m³)",
        "percentage_error", "percentage error (%)",
        "drag_accel_m_s2", "drag acceleration (m/s²)",
        "predicted_drag_accel_m_s2", "predicted drag acceleration (m/s²)",
        "velocity_m_s", "velocity magnitude (m/s)", "vx_m_s", "vy_m_s", "vz_m_s",
        "velocity x (m/s)", "velocity y (m/s)", "velocity z (m/s)",
        "speed_m_s", "speed (m/s)", "speed_km_s", "speed (km/s)",
        "solar_flux_f107", "solar flux f10.7",
        "daily_solar_flux", "daily solar flux f10.7", "average_solar_flux",
        "average solar flux f10.7", "f107a", "mlt", "magnetic local time (hours)",
        "merging_electric_field", "merging electric field (mv/m)",
    }
]
selected_fields = st.multiselect(
    "Readings to display",
    numeric_fields,
    default=default_fields[:8],
    format_func=friendly_name,
)

graph_column, information_column = st.columns([2, 1], gap="large")
chart_style = st.radio("Graph style", ["Line", "Area", "Scatter"], horizontal=True)

with graph_column:
    if not selected_fields:
        st.info("Select one or more numeric readings above.")
    else:
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf", "#8c564b", "#e377c2"]
        long_data = chart_frame[["_viewer_x", *selected_fields]].melt(
            id_vars="_viewer_x", var_name="Reading", value_name="Value"
        ).dropna(subset=["Value"])
        chart = alt.Chart(long_data)
        color_range = colors[:len(selected_fields)]
        if len(color_range) < len(selected_fields):
            color_range += ["#5254a3"] * (len(selected_fields) - len(color_range))
        encoding = {
            "x": alt.X(field="_viewer_x", type="temporal" if axis_is_date else "quantitative", title=axis_label),
            "y": alt.Y("Value:Q", title="Reading value"),
            "color": alt.Color("Reading:N", scale=alt.Scale(domain=selected_fields, range=color_range), title="Reading"),
            "tooltip": [
                alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label),
                alt.Tooltip("Reading:N"),
                alt.Tooltip("Value:Q", format=".6g"),
            ],
        }
        if chart_style == "Area":
            visual = chart.mark_area(opacity=0.4).encode(**encoding)
        elif chart_style == "Scatter":
            visual = chart.mark_circle(size=24).encode(**encoding)
        else:
            visual = chart.mark_line().encode(**encoding)
        st.altair_chart(visual.interactive(), width="stretch", height=420)

with information_column:
    st.metric("Rows in selected range", f"{len(data):,}")
    st.metric("Points shown in graphs", f"{len(chart_frame):,}")
    st.caption(f"Axis: {data['_viewer_x'].min()} to {data['_viewer_x'].max()}")
    if selected_fields:
        stats_source = filter_by_percentage_error(data, MAX_STATISTICS_PCT_ERROR) if has_density_comparison else data
        if not stats_source.empty:
            summary = stats_source[selected_fields].describe().T
            summary.index = [friendly_name(name) for name in summary.index]
            st.dataframe(summary[["mean", "min", "max"]], width="stretch", height=300)
            if has_density_comparison or (restrict_altitude_range and altitude_columns):
                notes = []
                if restrict_altitude_range and altitude_columns:
                    notes.append(f"altitude within {MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km")
                if has_density_comparison:
                    notes.append(f"|percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%")
                st.caption(f"Summary stats computed on rows with {' and '.join(notes)}.")
        else:
            st.info(f"No rows with |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}% for summary statistics.")
    export = data.drop(columns=["_viewer_x"], errors="ignore").copy()
    export = export.rename(columns={column: friendly_name(column) for column in export.columns})
    st.download_button(
        "Download filtered CSV",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(data_name).stem}_filtered.csv",
        mime="text/csv",
        width="stretch",
    )
    with st.expander("Data preview"):
        st.dataframe(export.head(30), width="stretch", hide_index=True)
