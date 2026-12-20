import sys
from datetime import date, datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
    OBSERVED_DENSITY_COL,
    OBSERVED_DRAG_COL,
    PREDICTED_DENSITY_COL,
    PREDICTED_DRAG_COL,
    SIMULATED_ALTITUDE_COL,
    friendly_column_name,
    normalize_columns,
)
from champ import config as cfg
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
from champ.optimisation import (
    apply_density_constants,
)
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

alt.data_transformers.disable_max_rows()
DEFAULT_FILES = [DEFAULT_RESULTS_CSV, DEFAULT_PROCESSED_CSV, PROJECT_ROOT / "data" / "data.csv"]
if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
    DEFAULT_FILES = list(dict.fromkeys([Path(sys.argv[1]), *DEFAULT_FILES]))
st.set_page_config(page_title="Satellite Data Explorer — Modelling and Simulation", layout="wide")
st.title("Satellite Data Explorer")
st.markdown("**Modelling and Simulation — Aryan, Joe & Sunny**")
st.write(
    "Compare our CH-Therm-2018 density, drag, and altitude decay model against CHAMP satellite observations. "
    "Filter the date range, inspect model vs CHAMP graphs, view the 3D orbit, and download filtered CSVs."
)


@st.cache_data(show_spinner="Loading CSV dataset…")
def load_csv_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    # Streamlit uses mtime_ns to invalidate cached data when the file changes.
    return normalize_columns(pd.read_csv(path_str), density_alias=True)


live_archive_data = st.session_state.get("live_archive_frame")
live_archive_name = st.session_state.get("live_archive_name")

if DEFAULT_DATA_ROOT.is_dir():
    with st.expander(
        "Extract custom date range / full 30s resolution directly from champ_data/", expanded=False
    ):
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
                with st.spinner(
                    f"Extracting {custom_start} → {custom_end} ({cadence_label}) and running models…"
                ):
                    try:
                        raw = extract_champ_data(
                            DEFAULT_DATA_ROOT,
                            datetime.combine(custom_start, datetime.min.time()),
                            datetime.combine(custom_end, datetime.min.time()),
                            product="combined",
                            sample_every_seconds=cadence_sec,
                        )
                        modeled = run_models(select_model_fields(raw))
                        st.session_state["live_archive_frame"] = modeled
                        st.session_state["live_archive_name"] = (
                            f"Live archive ({custom_start} to {custom_end}, {cadence_sec}s)"
                        )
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
        data = normalize_columns(pd.read_csv(uploaded), density_alias=True)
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
        st.info(
            "No processed CSV found. Run `python main.py` or `extract.py` first, or upload a CSV here."
        )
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
if PREDICTED_DENSITY_COL not in data.columns and has_required_model_columns(data):
    cached_key = st.session_state.get("explorer_model_source_key")
    cached_frame = st.session_state.get("explorer_model_frame")
    if cached_key == source_key and cached_frame is not None:
        data = cached_frame.copy()
        st.success("Showing live model simulation outputs alongside CHAMP observations.")
    else:
        run_col, info_col = st.columns([1, 3])
        with run_col:
            run_clicked = st.button(
                "Run our model on this dataset", type="primary", width="stretch"
            )
        with info_col:
            st.caption(
                "This CSV contains CHAMP observations and space-weather drivers. "
                "Click to run our CH-Therm-2018 density, drag, and altitude decay models."
            )
        if run_clicked:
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

# If a density-only results file is loaded (or drag is all-zero from legacy C_D=0), enrich on the fly.
if PREDICTED_DENSITY_COL in data.columns:
    drag_col_vals = (
        pd.to_numeric(data[PREDICTED_DRAG_COL], errors="coerce").dropna()
        if PREDICTED_DRAG_COL in data.columns
        else pd.Series(dtype=float)
    )
    needs_drag_recompute = PREDICTED_DRAG_COL not in data.columns or (
        not drag_col_vals.empty and (drag_col_vals == 0).all()
    )
    if needs_drag_recompute:
        data = add_drag_columns(data)
    if SIMULATED_ALTITUDE_COL not in data.columns and ALTITUDE_COL in data.columns:
        try:
            data = add_altitude_simulation(data)
        except Exception as error:
            st.warning(f"Could not update the comparison: {error}")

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
    (
        name
        for name in axis_options
        if name.casefold() in {"date", "elapsed time (minutes)", "time_min"}
    ),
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
    axis_label = friendly_column_name(axis_column)
    axis_is_date = True
else:
    data["_viewer_x"] = pd.to_numeric(data[axis_column], errors="coerce")
    data = data[data["_viewer_x"].notna()].copy()
    low, high = float(data["_viewer_x"].min()), float(data["_viewer_x"].max())
    if low < high:
        chosen_low, chosen_high = st.slider("X range", low, high, (low, high))
        is_full_dataset_window = chosen_low == low and chosen_high == high
        data = data[data["_viewer_x"].between(chosen_low, chosen_high)].copy()
    axis_label = friendly_column_name(axis_column)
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
        ALTITUDE_COL in data.columns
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
        except Exception as error:
            st.warning(f"Could not update the comparison: {error}")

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

auto_unit, auto_points = (
    default_sampling_for_span(span_days) if axis_is_date else ("X units / samples", 12)
)
span_bucket = f"{auto_unit}_{auto_points}"

interval_controls = st.columns(3)
with interval_controls[0]:
    interval_size = int(
        st.number_input("Interval size", min_value=1, value=1, key=f"int_size_{span_bucket}")
    )
with interval_controls[1]:
    interval_units = (
        ["Years", "Months", "Days", "Hours", "Minutes", "Seconds"]
        if axis_is_date
        else ["X units / samples"]
    )
    interval_default = auto_unit if auto_unit in interval_units else interval_units[0]
    interval_unit = st.selectbox(
        "Interval unit",
        interval_units,
        index=interval_units.index(interval_default),
        key=f"int_unit_{span_bucket}",
    )
with interval_controls[2]:
    points_per_interval = int(
        st.number_input(
            "Points per interval", min_value=1, value=auto_points, key=f"int_pts_{span_bucket}"
        )
    )

chart_frame = sample_series_frame(
    data, axis_is_date, interval_size, interval_unit, points_per_interval
)


# ---------------------------------------------------------------------------
# Dedicated Our Model vs CHAMP Comparison Graphs
# ---------------------------------------------------------------------------
has_density_comparison = (
    OBSERVED_DENSITY_COL in data.columns and PREDICTED_DENSITY_COL in data.columns
)
has_altitude_comparison = ALTITUDE_COL in data.columns and SIMULATED_ALTITUDE_COL in data.columns
has_drag_comparison = OBSERVED_DRAG_COL in data.columns and PREDICTED_DRAG_COL in data.columns

if has_density_comparison or has_altitude_comparison or has_drag_comparison:
    st.divider()
    header_col, bake_col, reset_all_col = st.columns([2.4, 1.3, 1.1])
    with header_col:
        st.subheader("Our Model vs CHAMP Observations")

    bake_notice = st.session_state.pop("bake_notice", None)
    if bake_notice:
        st.success(bake_notice)

    _temp_constant_keys = (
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
    )

    def _recompute_and_save_all() -> None:
        if DEFAULT_PROCESSED_CSV.is_file():
            modeled = run_models(pd.read_csv(DEFAULT_PROCESSED_CSV))
            DEFAULT_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
            modeled.to_csv(DEFAULT_RESULTS_CSV, index=False)
            if st.session_state.get("explorer_model_frame") is not None:
                st.session_state["explorer_model_frame"] = modeled
            st.cache_data.clear()
        if st.session_state.get("live_archive_frame") is not None:
            raw_live = st.session_state["live_archive_frame"]
            if has_required_model_columns(raw_live):
                st.session_state["live_archive_frame"] = run_models(select_model_fields(raw_live))

    any_custom_constants = (
        not np.isclose(float(st.session_state.get("opt_density_scale", 1.0)), 1.0)
        or not np.isclose(float(st.session_state.get("opt_density_offset", 0.0)), 0.0)
        or not np.isclose(float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D)), cfg.CHAMP_C_D)
        or not np.isclose(float(st.session_state.get("opt_champ_area", cfg.CHAMP_AREA)), cfg.CHAMP_AREA)
        or not np.isclose(float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS)), cfg.CHAMP_MASS)
        or not np.isclose(float(st.session_state.get("opt_decay_c_d", cfg.CHAMP_C_D)), cfg.CHAMP_C_D)
        or not np.isclose(float(st.session_state.get("opt_decay_area", cfg.CHAMP_AREA)), cfg.CHAMP_AREA)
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
        or not np.isclose(cfg.CHAMP_AREA, cfg.FACTORY_DEFAULTS["CHAMP_AREA"])
        or not np.isclose(cfg.CHAMP_MASS, cfg.FACTORY_DEFAULTS["CHAMP_MASS"])
        or not np.isclose(cfg.CHAMP_ALTITUDE_OFFSET, cfg.FACTORY_DEFAULTS["CHAMP_ALTITUDE_OFFSET"])
        or cfg.CHAMP_SEGMENT_PARAMS is not None
        or not np.isclose(cfg.CHAMP.C_D, cfg.FACTORY_DEFAULTS["DRAG_C_D"])
        or not np.isclose(cfg.CHAMP.CAY, cfg.FACTORY_DEFAULTS["DRAG_CAY"])
    )

    with bake_col:
        if cfg.SHOW_OPTIMIZER_CONTROLS:
            if st.button(
                "Bake optimised values permanently & reload",
                type="primary",
                disabled=not any_custom_constants,
                help="Write active optimised constants into champ/config.py, recompute outputs/density_results.csv, and reload all metrics.",
                key="btn_bake_constants",
            ):
                bake_session_constants_and_reload()

    with reset_all_col:
        if cfg.SHOW_OPTIMIZER_CONTROLS:
            if any_custom_constants:
                if st.button("Reset all constants to defaults", key="btn_reset_all_constants"):
                    for key in TEMP_CONSTANT_KEYS:
                        st.session_state.pop(key, None)
                    st.rerun()
            elif differs_from_factory:
                if st.button("Restore factory defaults", key="btn_restore_factory_defaults"):
                    with st.spinner("Restoring factory defaults in champ/config.py and recomputing…"):
                        cfg.save_config_constants(
                            density_scale=cfg.FACTORY_DEFAULTS["DENSITY_SCALE"],
                            density_offset=cfg.FACTORY_DEFAULTS["DENSITY_OFFSET"],
                            champ_c_d=cfg.FACTORY_DEFAULTS["CHAMP_C_D"],
                            champ_area=cfg.FACTORY_DEFAULTS["CHAMP_AREA"],
                            champ_mass=cfg.FACTORY_DEFAULTS["CHAMP_MASS"],
                            altitude_offset=cfg.FACTORY_DEFAULTS["CHAMP_ALTITUDE_OFFSET"],
                            segment_params=cfg.FACTORY_DEFAULTS["CHAMP_SEGMENT_PARAMS"],
                            drag_c_d=cfg.FACTORY_DEFAULTS["DRAG_C_D"],
                            drag_cay=cfg.FACTORY_DEFAULTS["DRAG_CAY"],
                        )
                        recompute_and_save_all()
                    for key in TEMP_CONSTANT_KEYS:
                        st.session_state.pop(key, None)
                    st.session_state["bake_notice"] = (
                        "Restored factory defaults in champ/config.py and recomputed outputs/density_results.csv."
                    )
                    st.rerun()

    raw_density_data = data
    active_density_scale = float(st.session_state.get("opt_density_scale", 1.0))
    active_density_offset = float(st.session_state.get("opt_density_offset", 0.0))
    if has_density_comparison and (
        not np.isclose(active_density_scale, 1.0) or not np.isclose(active_density_offset, 0.0)
    ):
        data = apply_density_constants(data, active_density_scale, active_density_offset)
        if has_drag_comparison:
            data = add_drag_columns(
                data,
                c_d=cfg.CHAMP.C_D,
                cax=cfg.CHAMP.CAX,
                cay=cfg.CHAMP.CAY,
                mass=cfg.CHAMP.MASS,
            )
        if has_altitude_comparison:
            data = add_altitude_simulation(
                data,
                c_d=cfg.CHAMP_C_D,
                area=cfg.CHAMP_AREA,
                mass=cfg.CHAMP_MASS,
            )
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
                delta=f"{stats['excluded_count']:,} cropped"
                if stats["excluded_count"] > 0
                else "0 cropped",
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
    sampling = (interval_size, interval_unit, points_per_interval)
    if has_density_comparison:
        with tabs[tab_index]:
            tab_index += 1
            render_density(chart_frame, raw_density_data, axis_is_date, axis_label)

        with tabs[tab_index]:
            tab_index += 1
            render_validation(data, raw_density_data, span_days, axis_is_date, axis_label)

    if has_altitude_comparison:
        with tabs[tab_index]:
            tab_index += 1
            render_altitude(
                data,
                span_days,
                is_full_dataset_window,
                window_resim_applied,
                sampling,
                axis_is_date,
                axis_label,
            )

    if has_drag_comparison:
        with tabs[tab_index]:
            tab_index += 1
            render_drag(data, chart_frame, sampling, axis_is_date, axis_label)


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
    orbit_data = orbit_data[
        orbit_data["_viewer_x"] <= orbit_start + pd.Timedelta(minutes=orbit_minutes)
    ]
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
    radius = np.sqrt((xyz**2).sum(axis=1))
    view_radius = EARTH_RADIUS_KM + (radius - EARTH_RADIUS_KM) * exaggeration
    xyz = xyz.mul(view_radius / radius, axis=0)
    if len(xyz) > 1500:
        xyz = xyz.iloc[np.linspace(0, len(xyz) - 1, 1500, dtype=int)]

    angle = np.linspace(0, 2 * np.pi, 48)
    lat_grid = np.linspace(-np.pi / 2, np.pi / 2, 24)
    earth_x = EARTH_RADIUS_KM * np.outer(np.cos(angle), np.cos(lat_grid))
    earth_y = EARTH_RADIUS_KM * np.outer(np.sin(angle), np.cos(lat_grid))
    earth_z = EARTH_RADIUS_KM * np.outer(np.ones_like(angle), np.sin(lat_grid))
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
        scene={
            "xaxis_title": "X (km)",
            "yaxis_title": "Y (km)",
            "zaxis_title": "Z (km)",
            "aspectmode": "data",
        },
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
    column
    for column in data.columns
    if column not in {axis_column, "_viewer_x"} and pd.api.types.is_numeric_dtype(data[column])
]
default_fields = [
    column
    for column in numeric_fields
    if column.casefold()
    in {
        "alt",
        "altitude",
        "altitude_km",
        "altitude (m)",
        "altitude (km)",
        "simulated_altitude",
        "simulated altitude (m)",
        "champ_simulated_altitude",
        "champ-density simulated altitude (m)",
        "altitude_error",
        "altitude error (m)",
        "density",
        "density_kg_m3",
        "neutral density (kg/m³)",
        "observed_density",
        "observed density (kg/m³)",
        "predicted_density",
        "predicted density (kg/m³)",
        "density_error",
        "density error (kg/m³)",
        "percentage_error",
        "percentage error (%)",
        "drag_accel_m_s2",
        "drag acceleration (m/s²)",
        "predicted_drag_accel_m_s2",
        "predicted drag acceleration (m/s²)",
        "velocity_m_s",
        "velocity magnitude (m/s)",
        "vx_m_s",
        "vy_m_s",
        "vz_m_s",
        "velocity x (m/s)",
        "velocity y (m/s)",
        "velocity z (m/s)",
        "speed_m_s",
        "speed (m/s)",
        "speed_km_s",
        "speed (km/s)",
        "solar_flux_f107",
        "solar flux f10.7",
        "daily_solar_flux",
        "daily solar flux f10.7",
        "average_solar_flux",
        "average solar flux f10.7",
        "f107a",
        "mlt",
        "magnetic local time (hours)",
        "merging_electric_field",
        "merging electric field (mv/m)",
    }
]
selected_fields = st.multiselect(
    "Readings to display",
    numeric_fields,
    default=default_fields[:8],
    format_func=friendly_column_name,
)

graph_column, information_column = st.columns([2, 1], gap="large")
chart_style = st.radio("Graph style", ["Line", "Area", "Scatter"], horizontal=True)

with graph_column:
    if not selected_fields:
        st.info("Select one or more numeric readings above.")
    else:
        colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#17becf",
            "#8c564b",
            "#e377c2",
        ]
        long_data = (
            chart_frame[["_viewer_x", *selected_fields]]
            .melt(id_vars="_viewer_x", var_name="Reading", value_name="Value")
            .dropna(subset=["Value"])
        )
        chart = alt.Chart(long_data)
        color_range = colors[: len(selected_fields)]
        if len(color_range) < len(selected_fields):
            color_range += ["#5254a3"] * (len(selected_fields) - len(color_range))
        encoding = {
            "x": alt.X(
                field="_viewer_x",
                type="temporal" if axis_is_date else "quantitative",
                title=axis_label,
            ),
            "y": alt.Y("Value:Q", title="Reading value"),
            "color": alt.Color(
                "Reading:N",
                scale=alt.Scale(domain=selected_fields, range=color_range),
                title="Reading",
            ),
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
        stats_source = (
            filter_by_percentage_error(data, MAX_STATISTICS_PCT_ERROR)
            if has_density_comparison
            else data
        )
        if not stats_source.empty:
            summary = stats_source[selected_fields].describe().T
            summary.index = [friendly_column_name(name) for name in summary.index]
            st.dataframe(summary[["mean", "min", "max"]], width="stretch", height=300)
            if has_density_comparison or (restrict_altitude_range and altitude_columns):
                notes = []
                if restrict_altitude_range and altitude_columns:
                    notes.append(
                        f"altitude within {MIN_VALID_ALTITUDE_KM:.0f}–{MAX_VALID_ALTITUDE_KM:.0f} km"
                    )
                if has_density_comparison:
                    notes.append(f"|percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%")
                st.caption(f"Summary stats computed on rows with {' and '.join(notes)}.")
        else:
            st.info(
                f"No rows with |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}% for summary statistics."
            )
    export = data.drop(columns=["_viewer_x"], errors="ignore").copy()
    export = export.rename(
        columns={column: friendly_column_name(column) for column in export.columns}
    )
    st.download_button(
        "Download filtered CSV",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(data_name).stem}_filtered.csv",
        mime="text/csv",
        width="stretch",
    )
    with st.expander("Data preview"):
        st.dataframe(export.head(30), width="stretch", hide_index=True)
