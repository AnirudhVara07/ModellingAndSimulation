"""Interactive Streamlit Satellite Data Explorer for CHAMP modelling & simulation."""

import sys
from datetime import date, datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from champ import config as cfg
from champ.altitude import add_altitude_simulation
from champ.charts import (
    TEMP_CONSTANT_KEYS,
    bake_session_constants_and_reload,
    recompute_and_save_all,
    render_altitude,
    render_density,
    render_drag,
    render_validation,
)
from champ.columns import (
    ALTITUDE_COL,
    ALTITUDE_ERROR_COL,
    AVERAGE_SOLAR_FLUX_COL,
    CHAMP_SIMULATED_ALTITUDE_COL,
    DAILY_SOLAR_FLUX_COL,
    ERROR_COL,
    MERGING_ELECTRIC_FIELD_COL,
    MLT_COL,
    OBSERVED_DENSITY_COL,
    OBSERVED_DRAG_COL,
    PERCENTAGE_ERROR_COL,
    PREDICTED_DENSITY_COL,
    PREDICTED_DRAG_COL,
    SIMULATED_ALTITUDE_COL,
    friendly_column_name,
    normalize_columns,
)
from champ.config import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_CSV,
    DEFAULT_RESULTS_CSV,
    EARTH_RADIUS_KM,
    MAX_STATISTICS_PCT_ERROR,
    MAX_VALID_ALTITUDE_KM,
    MAX_VALID_ALTITUDE_M,
    MIN_VALID_ALTITUDE_KM,
    MIN_VALID_ALTITUDE_M,
    PROJECT_ROOT,
)
from champ.drag import add_drag_columns
from champ.optimisation import apply_density_constants
from champ.pipeline import has_required_model_columns, run_models, select_model_fields
from champ.processing import extract_champ_data
from champ.simulation import (
    compute_density_statistics,
    filter_by_altitude_range,
    filter_by_percentage_error,
    find_altitude_columns,
)
from champ.view_data import (
    build_time_presets,
    default_sampling_for_span,
    find_date_columns,
    orbit_xyz,
    sample_series_frame,
)

DEFAULT_FILES = [DEFAULT_RESULTS_CSV, DEFAULT_PROCESSED_CSV, PROJECT_ROOT / "data" / "data.csv"]
if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
    DEFAULT_FILES = list(dict.fromkeys([Path(sys.argv[1]), *DEFAULT_FILES]))

PREFERRED_READINGS = {
    ALTITUDE_COL, SIMULATED_ALTITUDE_COL, CHAMP_SIMULATED_ALTITUDE_COL, ALTITUDE_ERROR_COL,
    OBSERVED_DENSITY_COL, PREDICTED_DENSITY_COL, ERROR_COL, PERCENTAGE_ERROR_COL,
    OBSERVED_DRAG_COL, PREDICTED_DRAG_COL, DAILY_SOLAR_FLUX_COL, AVERAGE_SOLAR_FLUX_COL,
    MLT_COL, MERGING_ELECTRIC_FIELD_COL,
}


@st.cache_data(show_spinner="Loading CSV dataset…")
def load_csv_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    return normalize_columns(pd.read_csv(path_str), density_alias=True)


def render_live_archive_extractor() -> tuple[pd.DataFrame | None, str | None]:
    """Optional expander to extract and run models directly from the local champ_data/ archive."""
    live_data = st.session_state.get("live_archive_frame")
    live_name = st.session_state.get("live_archive_name")
    if not DEFAULT_DATA_ROOT.is_dir():
        return live_data, live_name

    with st.expander("Extract custom date range directly from champ_data/", expanded=False):
        c1, c2, c3, c4 = st.columns([1, 1, 1.3, 1])
        custom_start = c1.date_input("Start date", value=date(2003, 10, 27), min_value=date(2002, 5, 1), max_value=date(2009, 7, 31), key="live_extract_start")
        custom_end = c2.date_input("End date", value=date(2003, 11, 2), min_value=date(2002, 5, 1), max_value=date(2009, 8, 1), key="live_extract_end")
        cadences = {"30 seconds (full resolution, ≤14 days)": 30, "5 minutes": 300, "15 minutes": 900, "30 minutes": 1800, "1 hour": 3600}
        cadence_label = c3.selectbox("Sampling cadence", list(cadences.keys()), index=0)
        c4.write("")
        if c4.button("Extract & run model", type="primary", width="stretch"):
            if custom_start >= custom_end:
                st.error("End date must be after start date.")
            else:
                cadence_sec = cadences[cadence_label]
                with st.spinner(f"Extracting {custom_start} → {custom_end} ({cadence_label})…"):
                    try:
                        raw = extract_champ_data(
                            DEFAULT_DATA_ROOT,
                            datetime.combine(custom_start, datetime.min.time()),
                            datetime.combine(custom_end, datetime.min.time()),
                            product="combined",
                            sample_every_seconds=cadence_sec,
                        )
                        modeled = run_models(select_model_fields(raw))
                        live_name = f"Live archive ({custom_start} to {custom_end}, {cadence_sec}s)"
                        st.session_state["live_archive_frame"] = modeled
                        st.session_state["live_archive_name"] = live_name
                        live_data = modeled
                        st.success(f"Loaded {len(modeled):,} modelled rows from local archive.")
                    except Exception as error:
                        st.error(f"Extraction/model failed: {error}")

        if live_data is not None and st.button("Return to full-mission dataset file", width="content"):
            st.session_state.pop("live_archive_frame", None)
            st.session_state.pop("live_archive_name", None)
            st.rerun()

    return live_data, live_name


def load_active_dataset(live_data: pd.DataFrame | None, live_name: str | None) -> tuple[pd.DataFrame, str, str]:
    """Load dataset from uploaded CSV, live archive extraction, or default CSV selector."""
    uploaded = st.file_uploader("Upload a CSV to view", type=["csv"])
    if uploaded is not None:
        try:
            return normalize_columns(pd.read_csv(uploaded), density_alias=True), uploaded.name, f"upload:{uploaded.name}:{uploaded.size}"
        except Exception as error:
            st.error(f"Could not read this CSV: {error}")
            st.stop()
    if live_data is not None:
        name = live_name or "Live CHAMP archive"
        return live_data.copy(), name, f"live:{name}:{len(live_data)}"

    available = [p for p in DEFAULT_FILES if p.is_file()]
    if not available:
        st.info("No processed CSV found. Run `python main.py` or `extract.py` first, or upload a CSV.")
        st.stop()
    selected = st.selectbox("Data file", available, format_func=lambda p: p.name)
    mtime_ns = selected.stat().st_mtime_ns
    return load_csv_cached(str(selected), mtime_ns).copy(), selected.name, f"file:{selected}:{mtime_ns}"


def ensure_model_outputs(data: pd.DataFrame, source_key: str) -> pd.DataFrame:
    """Allow running the model on raw processed CSVs and fill missing drag/altitude columns."""
    if PREDICTED_DENSITY_COL not in data.columns and has_required_model_columns(data):
        if st.session_state.get("explorer_model_source_key") == source_key and st.session_state.get("explorer_model_frame") is not None:
            data = st.session_state["explorer_model_frame"].copy()
            st.success("Showing live model simulation outputs alongside CHAMP observations.")
        else:
            c1, c2 = st.columns([1, 3])
            c2.caption("This CSV contains CHAMP observations and space-weather drivers. Click to run our models.")
            if c1.button("Run our model on this dataset", type="primary", width="stretch"):
                with st.spinner("Running density, drag, and altitude decay models…"):
                    try:
                        modeled = run_models(data)
                        DEFAULT_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
                        modeled.to_csv(DEFAULT_RESULTS_CSV, index=False)
                        st.session_state["explorer_model_source_key"] = source_key
                        st.session_state["explorer_model_frame"] = modeled
                        data = modeled.copy()
                        st.success("Model run complete and saved to density_results.csv.")
                    except Exception as error:
                        st.error(f"Could not run model on this dataset: {error}")

    if PREDICTED_DENSITY_COL in data.columns:
        drag_vals = pd.to_numeric(data[PREDICTED_DRAG_COL], errors="coerce").dropna() if PREDICTED_DRAG_COL in data.columns else pd.Series(dtype=float)
        if PREDICTED_DRAG_COL not in data.columns or (not drag_vals.empty and (drag_vals == 0).all()):
            data = add_drag_columns(data)
        if SIMULATED_ALTITUDE_COL not in data.columns and ALTITUDE_COL in data.columns:
            try:
                data = add_altitude_simulation(data)
            except Exception as error:
                st.warning(f"Could not update the comparison: {error}")
    return data


def select_x_window(data: pd.DataFrame, source_key: str):
    """Choose X axis and filter rows by date/time or numeric range."""
    date_columns = find_date_columns(data)
    numeric_cols = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    axis_options = [*date_columns.keys(), *(c for c in numeric_cols if c not in date_columns)]
    if not axis_options:
        data["Sample number"] = np.arange(len(data))
        axis_options = ["Sample number"]
    default_axis = next((n for n in axis_options if n.casefold() in {"date and time", "time", "timestamp"}), axis_options[0])
    axis_column = st.selectbox("Time / X axis", axis_options, index=axis_options.index(default_axis))

    span_days, is_full = 0.0, True
    if axis_column in date_columns:
        data["_viewer_x"] = date_columns[axis_column]
        data = data[data["_viewer_x"].notna()].copy()
        first, last = data["_viewer_x"].min().to_pydatetime(), data["_viewer_x"].max().to_pydatetime()
        if first < last:
            presets = build_time_presets(first, last)
            p_start, p_end = first, last
            if len(presets) > 1:
                chosen = st.selectbox("Quick time window", list(presets.keys()), index=0, key=f"preset_{source_key}")
                p_start, p_end = presets[chosen]
            c_start, c_end = st.slider("Date range", first, last, (p_start, p_end), format="YYYY-MM-DD HH:mm:ss", key=f"slider_{source_key}_{p_start.isoformat()}_{p_end.isoformat()}")
            is_full = c_start == first and c_end == last
            data = data[data["_viewer_x"].between(c_start, c_end)].copy()
            span_days = (c_end - c_start).total_seconds() / 86400.0
        axis_is_date = True
    else:
        data["_viewer_x"] = pd.to_numeric(data[axis_column], errors="coerce")
        data = data[data["_viewer_x"].notna()].copy()
        low, high = float(data["_viewer_x"].min()), float(data["_viewer_x"].max())
        if low < high:
            c_low, c_high = st.slider("X range", low, high, (low, high))
            is_full = c_low == low and c_high == high
            data = data[data["_viewer_x"].between(c_low, c_high)].copy()
        axis_is_date = False

    if data.empty:
        st.warning("No data falls inside the selected range.")
        st.stop()
    return data, axis_column, friendly_column_name(axis_column), axis_is_date, span_days, is_full


def apply_altitude_filter(data: pd.DataFrame, is_full: bool) -> tuple[pd.DataFrame, bool, bool, list]:
    """Optionally restrict rows to the valid 310–470 km CH-Therm-2018 altitude band."""
    alt_cols = find_altitude_columns(data)
    restrict = st.checkbox(
        f"Remove all data outside valid altitude range ({MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km)",
        value=False,
        key="restrict_altitude_range",
        disabled=not alt_cols,
    )
    window_resim = False
    if restrict and alt_cols:
        before = len(data)
        data, _, _ = filter_by_altitude_range(data, MIN_VALID_ALTITUDE_M, MAX_VALID_ALTITUDE_M, include_simulated=False)
        if ALTITUDE_COL in data.columns and SIMULATED_ALTITUDE_COL in data.columns and bool(st.session_state.get("alt_resim_window", True)) and not is_full and len(data) >= 2:
            try:
                vx = data["_viewer_x"].copy()
                data = add_altitude_simulation(data.drop(columns=["_viewer_x"], errors="ignore"))
                data["_viewer_x"] = vx.to_numpy()
                window_resim = True
            except Exception as error:
                st.warning(f"Could not update the comparison: {error}")
        data, _, checked = filter_by_altitude_range(data, MIN_VALID_ALTITUDE_M, MAX_VALID_ALTITUDE_M, include_simulated=True)
        if data.empty:
            st.warning(
                f"No data remains within {MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km "
                f"({before - len(data):,} row(s) removed)."
            )
            if not is_full and not bool(st.session_state.get("alt_resim_window", True)):
                if st.button("Re-enable 'Start altitude decay at selected window'", width="content"):
                    st.session_state["alt_resim_window"] = True
                    st.rerun()
            st.stop()
        st.caption(f"Altitude filter active: removed {before - len(data):,} row(s) across {', '.join(checked)} ({len(data):,} remaining).")
    return data, restrict, window_resim, alt_cols


def render_density_kpis(data: pd.DataFrame, restrict_alt: bool, alt_cols: list) -> None:
    stats = compute_density_statistics(data, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)
    if stats["used_count"] == 0:
        st.warning(f"No rows with |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}% for summary statistics.")
        return
    r1, r2 = st.columns(4), st.columns(4)
    r1[0].metric("CHAMP mean density", f"{stats['mean_obs']:.3e} kg/m³")
    r1[1].metric("Our model mean density", f"{stats['mean_pred']:.3e} kg/m³", delta=f"{stats['bias_pct']:+.1f}%" if np.isfinite(stats["bias_pct"]) else None)
    r1[2].metric("Density MAPE / RMSE", f"{stats['mape']:.1f}%", delta=f"RMSE {stats['rmse']:.2e}", delta_color="off")
    r1[3].metric("Density correlation (r)", f"{stats['corr']:.3f}" if np.isfinite(stats["corr"]) else "N/A")
    r2[0].metric("Density MAE", f"{stats['mae']:.3e} kg/m³")
    r2[1].metric("Mean error (bias)", f"{stats['bias']:+.3e} kg/m³", delta=f"MPE {stats['mpe']:+.1f}%", delta_color="off")
    r2[2].metric("Coefficient of determination (R²)", f"{stats['r2']:.3f}" if np.isfinite(stats["r2"]) else "N/A")
    r2[3].metric(f"Stats rows (|err| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%)", f"{stats['used_count']:,}", delta=f"{stats['excluded_count']:,} cropped", delta_color="off")
    alt_note = f" and altitude within {MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km" if (restrict_alt and alt_cols) else ""
    st.caption(f"Metrics computed with |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%{alt_note} ({stats['used_count']:,} of {stats['total_count']:,} valid rows).")


def render_3d_orbit(data: pd.DataFrame, axis_column: str, axis_is_date: bool) -> None:
    st.divider()
    st.subheader("3D satellite view")
    exaggeration = st.slider("Altitude exaggeration", 1, 40, 12)
    orbit_minutes = st.slider("3D orbit window (minutes)", 30, 360, 100, step=10)
    orbit_start = data["_viewer_x"].min()
    if axis_is_date:
        orbit_data = data[data["_viewer_x"] <= orbit_start + pd.Timedelta(minutes=orbit_minutes)]
    else:
        name = axis_column.casefold()
        span = orbit_minutes * 60 if ("second" in name or name.endswith("_s")) else orbit_minutes / 60 if "hour" in name else orbit_minutes / 1440 if "day" in name else orbit_minutes
        orbit_data = data[data["_viewer_x"] <= orbit_start + span]

    xyz = orbit_xyz(orbit_data)
    if xyz is None:
        st.info("This CSV has no position X/Y/Z or latitude/longitude/altitude fields for a 3D orbit.")
        return
    radius = np.sqrt((xyz**2).sum(axis=1))
    xyz = xyz.mul((EARTH_RADIUS_KM + (radius - EARTH_RADIUS_KM) * exaggeration) / radius, axis=0)
    if len(xyz) > 1500:
        xyz = xyz.iloc[np.linspace(0, len(xyz) - 1, 1500, dtype=int)]

    angle, lat_grid = np.linspace(0, 2 * np.pi, 48), np.linspace(-np.pi / 2, np.pi / 2, 24)
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=EARTH_RADIUS_KM * np.outer(np.cos(angle), np.cos(lat_grid)),
        y=EARTH_RADIUS_KM * np.outer(np.sin(angle), np.cos(lat_grid)),
        z=EARTH_RADIUS_KM * np.outer(np.ones_like(angle), np.sin(lat_grid)),
        colorscale=[[0, "#123b72"], [0.5, "#2468a0"], [1, "#83c5e8"]],
        showscale=False, opacity=0.72, name="Earth", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter3d(x=xyz.x, y=xyz.y, z=xyz.z, mode="lines", line={"color": "#ff6b6b", "width": 5}, name="Satellite path"))
    fig.update_layout(height=500, margin={"l": 0, "r": 0, "t": 0, "b": 0}, scene={"xaxis_title": "X (km)", "yaxis_title": "Y (km)", "zaxis_title": "Z (km)", "aspectmode": "data"})
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.caption(f"Showing up to {orbit_minutes} minutes of the path. Altitude is exaggerated {exaggeration}×; Earth stays at scale.")


def render_readings_explorer(data: pd.DataFrame, chart_frame: pd.DataFrame, data_name: str, axis_column: str, axis_label: str, axis_is_date: bool, has_density: bool) -> None:
    st.divider()
    st.subheader("Selected readings")
    numeric_fields = [c for c in data.columns if c not in {axis_column, "_viewer_x"} and pd.api.types.is_numeric_dtype(data[c])]
    defaults = [c for c in numeric_fields if c in PREFERRED_READINGS][:8]
    selected = st.multiselect("Readings to display", numeric_fields, default=defaults, format_func=friendly_column_name)
    graph_col, info_col = st.columns([2, 1], gap="large")
    style = st.radio("Graph style", ["Line", "Area", "Scatter"], horizontal=True)

    with graph_col:
        if not selected:
            st.info("Select one or more numeric readings above.")
        else:
            palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf", "#8c564b", "#e377c2"]
            colors = (palette + ["#5254a3"] * len(selected))[: len(selected)]
            long_df = chart_frame[["_viewer_x", *selected]].melt(id_vars="_viewer_x", var_name="Reading", value_name="Value").dropna(subset=["Value"])
            chart = alt.Chart(long_df)
            enc = {
                "x": alt.X(field="_viewer_x", type="temporal" if axis_is_date else "quantitative", title=axis_label),
                "y": alt.Y("Value:Q", title="Reading value"),
                "color": alt.Color("Reading:N", scale=alt.Scale(domain=selected, range=colors), title="Reading"),
                "tooltip": [alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label), alt.Tooltip("Reading:N"), alt.Tooltip("Value:Q", format=".6g")],
            }
            mark = chart.mark_area(opacity=0.4) if style == "Area" else chart.mark_circle(size=24) if style == "Scatter" else chart.mark_line()
            st.altair_chart(mark.encode(**enc).interactive(), width="stretch", height=420)

    with info_col:
        st.metric("Rows in selected range", f"{len(data):,}")
        st.metric("Points shown in graphs", f"{len(chart_frame):,}")
        st.caption(f"Axis: {data['_viewer_x'].min()} to {data['_viewer_x'].max()}")
        if selected:
            stats_src = filter_by_percentage_error(data, MAX_STATISTICS_PCT_ERROR) if has_density else data
            if not stats_src.empty:
                summary = stats_src[selected].describe().T
                summary.index = [friendly_column_name(n) for n in summary.index]
                st.dataframe(summary[["mean", "min", "max"]], width="stretch", height=300)
        export = data.drop(columns=["_viewer_x"], errors="ignore").rename(columns=friendly_column_name)
        st.download_button("Download filtered CSV", data=export.to_csv(index=False).encode("utf-8"), file_name=f"{Path(data_name).stem}_filtered.csv", mime="text/csv", width="stretch")
        with st.expander("Data preview"):
            st.dataframe(export.head(30), width="stretch", hide_index=True)


def main() -> None:
    alt.data_transformers.disable_max_rows()
    st.set_page_config(page_title="Satellite Data Explorer — Modelling and Simulation", layout="wide")
    st.title("Satellite Data Explorer")
    st.markdown("**Modelling and Simulation — Aryan, Joe & Sunny**")
    st.write(
        "Compare CH-Therm-2018 density, atmospheric drag (using A_eff = Cx cos α + Cy sin α), "
        "and orbital altitude decay against CHAMP observations."
    )

    live_data, live_name = render_live_archive_extractor()
    data, data_name, source_key = load_active_dataset(live_data, live_name)
    if data.empty:
        st.warning("This CSV has no rows.")
        st.stop()

    data = ensure_model_outputs(data, source_key)
    st.caption(f"Viewing {data_name}: {len(data):,} rows × {len(data.columns)} columns.")
    data, axis_column, axis_label, axis_is_date, span_days, is_full = select_x_window(data, source_key)
    data, restrict_alt, window_resim, alt_cols = apply_altitude_filter(data, is_full)

    auto_unit, auto_points = default_sampling_for_span(span_days) if axis_is_date else ("X units / samples", 12)
    bucket = f"{auto_unit}_{auto_points}"
    s1, s2, s3 = st.columns(3)
    interval_size = int(s1.number_input("Interval size", min_value=1, value=1, key=f"int_size_{bucket}"))
    units = ["Years", "Months", "Days", "Hours", "Minutes", "Seconds"] if axis_is_date else ["X units / samples"]
    interval_unit = s2.selectbox("Interval unit", units, index=units.index(auto_unit if auto_unit in units else units[0]), key=f"int_unit_{bucket}")
    points_per_interval = int(s3.number_input("Points per interval", min_value=1, value=auto_points, key=f"int_pts_{bucket}"))
    chart_frame = sample_series_frame(data, axis_is_date, interval_size, interval_unit, points_per_interval)

    has_density = OBSERVED_DENSITY_COL in data.columns and PREDICTED_DENSITY_COL in data.columns
    has_alt = ALTITUDE_COL in data.columns and SIMULATED_ALTITUDE_COL in data.columns
    has_drag = OBSERVED_DRAG_COL in data.columns and PREDICTED_DRAG_COL in data.columns

    if has_density or has_alt or has_drag:
        st.divider()
        header_col, bake_col, reset_col = st.columns([2.4, 1.3, 1.1])
        header_col.subheader("Our Model vs CHAMP Observations")
        if (notice := st.session_state.pop("bake_notice", None)):
            st.success(notice)
        if cfg.SHOW_OPTIMIZER_CONTROLS:
            any_custom = (
                not np.isclose(float(st.session_state.get("opt_density_scale", 1.0)), 1.0)
                or not np.isclose(float(st.session_state.get("opt_density_offset", 0.0)), 0.0)
                or not np.isclose(float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D)), cfg.CHAMP_C_D)
                or not np.isclose(float(st.session_state.get("opt_champ_area", cfg.CHAMP_CX)), cfg.CHAMP_CX)
                or not np.isclose(float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS)), cfg.CHAMP_MASS)
                or not np.isclose(float(st.session_state.get("opt_decay_c_d", cfg.CHAMP_C_D)), cfg.CHAMP_C_D)
                or not np.isclose(float(st.session_state.get("opt_decay_area", cfg.CHAMP_CX)), cfg.CHAMP_CX)
                or not np.isclose(float(st.session_state.get("opt_decay_mass", cfg.CHAMP_MASS)), cfg.CHAMP_MASS)
                or not np.isclose(float(st.session_state.get("drag_c_d", cfg.CHAMP.C_D)), cfg.CHAMP.C_D)
                or not np.isclose(float(st.session_state.get("drag_cax", cfg.CHAMP.CAX)), cfg.CHAMP.CAX)
                or not np.isclose(float(st.session_state.get("drag_cay", cfg.CHAMP.CAY)), cfg.CHAMP.CAY)
                or not np.isclose(float(st.session_state.get("drag_mass", cfg.CHAMP.MASS)), cfg.CHAMP.MASS)
                or st.session_state.get("opt_segment_params") is not None
            )
            differs_from_factory = (
                not np.isclose(cfg.DENSITY_SCALE, cfg.FACTORY_DEFAULTS["DENSITY_SCALE"])
                or not np.isclose(cfg.DENSITY_OFFSET, cfg.FACTORY_DEFAULTS["DENSITY_OFFSET"])
                or not np.isclose(cfg.CHAMP_C_D, cfg.FACTORY_DEFAULTS["CHAMP_C_D"])
                or not np.isclose(cfg.CHAMP_CX, cfg.FACTORY_DEFAULTS["CHAMP_CX"])
                or not np.isclose(cfg.CHAMP_CY, cfg.FACTORY_DEFAULTS["CHAMP_CY"])
                or not np.isclose(cfg.CHAMP_MASS, cfg.FACTORY_DEFAULTS["CHAMP_MASS"])
                or not np.isclose(cfg.CHAMP_ALTITUDE_OFFSET, cfg.FACTORY_DEFAULTS["CHAMP_ALTITUDE_OFFSET"])
                or cfg.CHAMP_SEGMENT_PARAMS is not None
                or not np.isclose(cfg.CHAMP.C_D, cfg.FACTORY_DEFAULTS["DRAG_C_D"])
                or not np.isclose(cfg.CHAMP.CAY, cfg.FACTORY_DEFAULTS["DRAG_CAY"])
            )
            if bake_col.button(
                "Bake optimised values permanently & reload",
                type="primary",
                disabled=not any_custom,
                help="Write active optimised constants into champ/config.py, recompute outputs/density_results.csv, and reload all metrics.",
                key="btn_bake_constants",
            ):
                bake_session_constants_and_reload()
            if any_custom:
                if reset_col.button("Reset all constants to defaults", key="btn_reset_all_constants"):
                    for k in TEMP_CONSTANT_KEYS:
                        st.session_state.pop(k, None)
                    st.rerun()
            elif differs_from_factory:
                if reset_col.button("Restore factory defaults", key="btn_restore_factory_defaults"):
                    with st.spinner("Restoring factory defaults in champ/config.py and recomputing…"):
                        cfg.save_config_constants(
                            density_scale=cfg.FACTORY_DEFAULTS["DENSITY_SCALE"],
                            density_offset=cfg.FACTORY_DEFAULTS["DENSITY_OFFSET"],
                            champ_c_d=cfg.FACTORY_DEFAULTS["CHAMP_C_D"],
                            champ_cx=cfg.FACTORY_DEFAULTS["CHAMP_CX"],
                            champ_cy=cfg.FACTORY_DEFAULTS["CHAMP_CY"],
                            champ_mass=cfg.FACTORY_DEFAULTS["CHAMP_MASS"],
                            altitude_offset=cfg.FACTORY_DEFAULTS["CHAMP_ALTITUDE_OFFSET"],
                            segment_params=cfg.FACTORY_DEFAULTS["CHAMP_SEGMENT_PARAMS"],
                            drag_c_d=cfg.FACTORY_DEFAULTS["DRAG_C_D"],
                        )
                        recompute_and_save_all()
                    for k in TEMP_CONSTANT_KEYS:
                        st.session_state.pop(k, None)
                    st.session_state["bake_notice"] = (
                        "Restored factory defaults in champ/config.py and recomputed outputs/density_results.csv."
                    )
                    st.rerun()

        raw_density_data = data
        d_scale = float(st.session_state.get("opt_density_scale", 1.0))
        d_offset = float(st.session_state.get("opt_density_offset", 0.0))
        if has_density and (not np.isclose(d_scale, 1.0) or not np.isclose(d_offset, 0.0)):
            data = apply_density_constants(data, d_scale, d_offset)
            if has_drag:
                data = add_drag_columns(data, c_d=cfg.CHAMP.C_D, cx=cfg.CHAMP_CX, cy=cfg.CHAMP_CY, mass=cfg.CHAMP.MASS)
            if has_alt:
                data = add_altitude_simulation(data, c_d=cfg.CHAMP_C_D, cx=cfg.CHAMP_CX, cy=cfg.CHAMP_CY, mass=cfg.CHAMP_MASS)
            chart_frame = sample_series_frame(data, axis_is_date, interval_size, interval_unit, points_per_interval)

        if has_density:
            render_density_kpis(data, restrict_alt, alt_cols)

        labels = []
        if has_density:
            labels.extend(["Neutral Density", "Model Validation"])
        if has_alt:
            labels.append("Orbital Altitude")
        if has_drag:
            labels.append("Atmospheric Drag")

        tabs = st.tabs(labels)
        idx, sampling = 0, (interval_size, interval_unit, points_per_interval)
        if has_density:
            with tabs[idx]:
                render_density(chart_frame, raw_density_data, axis_is_date, axis_label)
            with tabs[idx + 1]:
                render_validation(data, raw_density_data, span_days, axis_is_date, axis_label)
            idx += 2
        if has_alt:
            with tabs[idx]:
                render_altitude(data, span_days, is_full, window_resim, sampling, axis_is_date, axis_label)
            idx += 1
        if has_drag:
            with tabs[idx]:
                render_drag(data, chart_frame, sampling, axis_is_date, axis_label)

    render_3d_orbit(data, axis_column, axis_is_date)
    render_readings_explorer(data, chart_frame, data_name, axis_column, axis_label, axis_is_date, has_density)


if __name__ == "__main__":
    main()
