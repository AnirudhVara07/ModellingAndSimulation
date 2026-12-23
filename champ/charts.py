"""Streamlit comparison tabs using reusable Altair chart helpers."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from champ import config as cfg
from champ.altitude import add_altitude_simulation
from champ.columns import (
    ALTITUDE_COL,
    CHAMP_SIMULATED_ALTITUDE_COL,
    OBSERVED_DENSITY_COL,
    OBSERVED_DRAG_COL,
    PERCENTAGE_ERROR_COL,
    PREDICTED_DENSITY_COL,
    PREDICTED_DRAG_COL,
    SIMULATED_ALTITUDE_COL,
)
from champ.config import MAX_STATISTICS_PCT_ERROR
from champ.drag import add_drag_columns
from champ.optimisation import (
    optimize_altitude_ab_segments,
    optimize_cumulative_decay,
    optimize_density_constant,
    optimize_drag_parameters,
)
from champ.pipeline import has_required_model_columns, run_models, select_model_fields
from champ.simulation import (
    compute_altitude_statistics,
    compute_drag_statistics,
    filter_by_percentage_error,
)
from champ.view_data import (
    build_error_histogram_frame,
    compute_gap_safe_orbit_mean,
    compute_smoothed_error_frame,
    prepare_validation_scatter,
    sample_series_frame,
)

TEMP_CONSTANT_KEYS = (
    "opt_density_scale",
    "opt_density_offset",
    "opt_density_result",
    "opt_champ_c_d",
    "opt_champ_area",
    "opt_champ_mass",
    "opt_drag_result",
    "opt_segment_params",
    "opt_segment_result",
    "opt_decay_c_d",
    "opt_decay_area",
    "opt_decay_mass",
    "opt_decay_result",
    "drag_c_d",
    "drag_cax",
    "drag_cay",
    "drag_mass",
)

OPT_TARGET_MAP = {
    "CHAMP_C_D": "c_d",
    "CHAMP_MASS": "mass",
    "CHAMP_AREA": "area",
}


def _x_enc(axis_is_date: bool, axis_label: str) -> tuple[str, alt.Tooltip]:
    x_type = "temporal" if axis_is_date else "quantitative"
    x_tooltip = alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label)
    return x_type, x_tooltip


def zero_rule(color: str = "#666666", dash: list[int] | None = None, width: float = 1.0):
    """Return a dashed horizontal line at y = 0."""
    return (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(color=color, strokeDash=dash or [4, 4], strokeWidth=width)
        .encode(y="y:Q")
    )


def multi_line_chart(
    frame: pd.DataFrame,
    series_map: dict[str, tuple[str, str]],
    *,
    axis_is_date: bool,
    axis_label: str,
    y_title: str,
    title: str,
    height: int = 360,
    log_y: bool = False,
    value_fmt: str = ".4e",
    legend_title: str = "Series",
    stroke_width: float = 2.0,
    scale_factor: float = 1.0,
):
    """Build a styled Altair multi-series line chart from wide DataFrame columns."""
    x_type, x_tooltip = _x_enc(axis_is_date, axis_label)
    plot_df = pd.DataFrame({"_viewer_x": frame["_viewer_x"]})
    domain, colors = [], []
    for col, (label, color) in series_map.items():
        if col in frame.columns:
            plot_df[label] = pd.to_numeric(frame[col], errors="coerce") * scale_factor
            domain.append(label)
            colors.append(color)

    long_df = plot_df.melt(id_vars="_viewer_x", var_name="Series", value_name="Value").dropna(subset=["Value"])
    if log_y:
        long_df = long_df[long_df["Value"] > 0]

    return (
        alt.Chart(long_df)
        .mark_line(strokeWidth=stroke_width)
        .encode(
            x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
            y=alt.Y("Value:Q", title=y_title, scale=alt.Scale(type="log" if log_y else "linear", zero=False)),
            color=alt.Color("Series:N", scale=alt.Scale(domain=domain, range=colors), title=legend_title),
            tooltip=[
                x_tooltip,
                alt.Tooltip("Series:N", title=legend_title),
                alt.Tooltip("Value:Q", title=y_title, format=value_fmt),
            ],
        )
        .properties(height=height, title=title)
        .interactive()
    )


def _first_changed(default: float, *keys: str) -> float:
    for key in keys:
        val = float(st.session_state.get(key, default))
        if not np.isclose(val, default):
            return val
    return default


def recompute_and_save_all() -> None:
    """Re-run the full model pipeline with current champ.config values and clear cache."""
    if cfg.DEFAULT_PROCESSED_CSV.is_file():
        modeled = run_models(pd.read_csv(cfg.DEFAULT_PROCESSED_CSV))
        cfg.DEFAULT_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        modeled.to_csv(cfg.DEFAULT_RESULTS_CSV, index=False)
        if st.session_state.get("explorer_model_frame") is not None:
            st.session_state["explorer_model_frame"] = modeled
    if st.session_state.get("live_archive_frame") is not None:
        raw_live = st.session_state["live_archive_frame"]
        if has_required_model_columns(raw_live):
            st.session_state["live_archive_frame"] = run_models(select_model_fields(raw_live))
    st.cache_data.clear()


def bake_session_constants_and_reload() -> None:
    """Persist modified session constants to champ/config.py, recompute outputs, and rerun."""
    opt_scale = float(st.session_state.get("opt_density_scale", 1.0))
    opt_offset = float(st.session_state.get("opt_density_offset", 0.0))
    with st.spinner("Baking constants into champ/config.py and recomputing all metrics…"):
        updated = cfg.save_config_constants(
            density_scale=float(f"{cfg.DENSITY_SCALE * opt_scale:.5g}"),
            density_offset=cfg.DENSITY_OFFSET + opt_offset,
            champ_c_d=_first_changed(cfg.CHAMP_C_D, "opt_champ_c_d", "opt_decay_c_d"),
            champ_cx=_first_changed(cfg.CHAMP_CX, "opt_champ_area", "drag_cax", "opt_decay_area"),
            champ_cy=_first_changed(cfg.CHAMP_CY, "drag_cay"),
            champ_mass=_first_changed(cfg.CHAMP_MASS, "opt_champ_mass", "drag_mass", "opt_decay_mass"),
            drag_c_d=_first_changed(cfg.CHAMP.C_D, "drag_c_d"),
        )
        recompute_and_save_all()
    for key in TEMP_CONSTANT_KEYS:
        st.session_state.pop(key, None)
    summary = ", ".join(f"{k}={v:.5g}" for k, v in updated.items() if isinstance(v, (int, float)))
    st.session_state["bake_notice"] = f"Baked permanently into champ/config.py ({summary})."
    st.rerun()


def render_density_constant_fixer(section_key: str, source_df: pd.DataFrame) -> None:
    """Optional optimize/reset controls for predicted density scale and bias offset."""
    if not cfg.SHOW_OPTIMIZER_CONTROLS:
        return
    cur_scale = float(st.session_state.get("opt_density_scale", 1.0))
    cur_offset = float(st.session_state.get("opt_density_offset", 0.0))
    is_default = np.isclose(cur_scale, 1.0) and np.isclose(cur_offset, 0.0)
    with st.expander("Density constants (optimize / reset)", expanded=not is_default):
        dc_cols = st.columns([1.4, 1.2, 1.1, 2.3])
        choice = dc_cols[0].selectbox("Constant to optimize", ["Density scale factor", "Density bias offset (kg/m³)"], key=f"density_opt_target_{section_key}")
        opt_btn = dc_cols[1].button("Optimize density constant", type="primary", key=f"btn_opt_density_{section_key}")
        if dc_cols[2].button("Reset density constants", key=f"btn_reset_density_{section_key}", disabled=is_default):
            for key in ("opt_density_scale", "opt_density_offset", "opt_density_result"):
                st.session_state.pop(key, None)
            st.rerun()
        res = st.session_state.get("opt_density_result")
        rmse_txt = f" · RMSE {res['best_rmse']:.3e}" if res is not None else ""
        dc_cols[3].caption(f"Active: `Scale = {cur_scale:.5g}` · `Offset = {cur_offset:.5g} kg/m³`{rmse_txt}")
        if not is_default and st.button("Bake permanently & reload", type="primary", key=f"btn_bake_density_{section_key}"):
            bake_session_constants_and_reload()
        if opt_btn:
            try:
                tgt = "scale" if choice == "Density scale factor" else "offset"
                res = optimize_density_constant(source_df, target=tgt)
                st.session_state["opt_density_scale"] = res["best_value"] if tgt == "scale" else 1.0
                st.session_state["opt_density_offset"] = res["best_value"] if tgt == "offset" else 0.0
                st.session_state["opt_density_result"] = res
                st.rerun()
            except Exception as error:
                st.error(f"Density optimization failed: {error}")


def render_density(chart_frame: pd.DataFrame, raw_density_data: pd.DataFrame, axis_is_date: bool, axis_label: str) -> None:
    """Render the Neutral Density comparison tab."""
    x_type, x_tooltip = _x_enc(axis_is_date, axis_label)
    render_density_constant_fixer("neutral_density", raw_density_data)
    log_scale = st.checkbox("Logarithmic density Y-axis", value=False, key="density_log_scale")

    density_chart = multi_line_chart(
        chart_frame,
        {
            OBSERVED_DENSITY_COL: ("CHAMP observed", "#1f77b4"),
            PREDICTED_DENSITY_COL: ("Our model (CH-Therm-2018)", "#ff6b35"),
        },
        axis_is_date=axis_is_date,
        axis_label=axis_label,
        y_title=OBSERVED_DENSITY_COL,
        title="Thermospheric Neutral Density: CHAMP Observed vs Our Model",
        log_y=log_scale,
        legend_title="Model / Source",
    )
    st.altair_chart(density_chart, width="stretch")

    err_col, scatter_col = st.columns(2, gap="large")
    with err_col:
        if PERCENTAGE_ERROR_COL in chart_frame.columns:
            err_df = chart_frame[["_viewer_x", PERCENTAGE_ERROR_COL]].rename(columns={PERCENTAGE_ERROR_COL: "ErrorPct"}).dropna()
            err_df = err_df[err_df["ErrorPct"].abs() <= MAX_STATISTICS_PCT_ERROR]
            err_line = (
                alt.Chart(err_df)
                .mark_line(color="#9467bd", strokeWidth=1.8)
                .encode(
                    x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                    y=alt.Y("ErrorPct:Q", title=PERCENTAGE_ERROR_COL),
                    tooltip=[x_tooltip, alt.Tooltip("ErrorPct:Q", title="Error (%)", format="+.2f")],
                )
            )
            st.altair_chart(
                (err_line + zero_rule()).properties(height=280, title=f"Model Percentage Error Over Time (|error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%)").interactive(),
                width="stretch",
            )

    with scatter_col:
        scatter_df = chart_frame[[OBSERVED_DENSITY_COL, PREDICTED_DENSITY_COL]].rename(columns={OBSERVED_DENSITY_COL: "CHAMP", PREDICTED_DENSITY_COL: "Model"}).dropna()
        if not scatter_df.empty:
            low_val = float(min(scatter_df["CHAMP"].min(), scatter_df["Model"].min()))
            high_val = float(max(scatter_df["CHAMP"].max(), scatter_df["Model"].max()))
            points = (
                alt.Chart(scatter_df)
                .mark_circle(size=28, opacity=0.55, color="#1f77b4")
                .encode(
                    x=alt.X("CHAMP:Q", title="CHAMP observed density (kg/m³)", scale=alt.Scale(zero=False)),
                    y=alt.Y("Model:Q", title="Our model predicted density (kg/m³)", scale=alt.Scale(zero=False)),
                    tooltip=[alt.Tooltip("CHAMP:Q", title="CHAMP", format=".4e"), alt.Tooltip("Model:Q", title="Our model", format=".4e")],
                )
            )
            parity_line = alt.Chart(pd.DataFrame({"x": [low_val, high_val], "y": [low_val, high_val]})).mark_line(color="#ff6b35", strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q", y="y:Q")
            st.altair_chart((points + parity_line).properties(height=280, title="Our Model vs CHAMP Parity Plot (1:1 dashed)").interactive(), width="stretch")


def render_validation(data: pd.DataFrame, raw_density_data: pd.DataFrame, span_days: float, axis_is_date: bool, axis_label: str) -> None:
    """Render the Model Validation tab (altitude KPIs, smoothed error, histogram, parity)."""
    x_type, x_tooltip = _x_enc(axis_is_date, axis_label)

    if ALTITUDE_COL in data.columns and SIMULATED_ALTITUDE_COL in data.columns:
        st.markdown("#### Final Model Validation: Orbital Altitude Statistics")
        cur_cd = float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D))
        cur_cx = float(st.session_state.get("opt_champ_area", cfg.CHAMP_CX))
        cur_cy = float(st.session_state.get("drag_cay", cfg.CHAMP_CY))
        cur_mass = float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS))
        cur_segments = st.session_state.get("opt_segment_params", cfg.CHAMP_SEGMENT_PARAMS)
        if cur_segments is not None or not (np.isclose(cur_cd, cfg.CHAMP_C_D) and np.isclose(cur_cx, cfg.CHAMP_CX) and np.isclose(cur_cy, cfg.CHAMP_CY) and np.isclose(cur_mass, cfg.CHAMP_MASS)):
            alt_eval = add_altitude_simulation(data, c_d=cur_cd, cx=cur_cx, cy=cur_cy, mass=cur_mass, altitude_offset=cfg.CHAMP_ALTITUDE_OFFSET, segment_params=cur_segments)
        else:
            alt_eval = data

        alt_stats = compute_altitude_statistics(alt_eval)
        if alt_stats["count"] > 0:
            ak1, ak2 = st.columns(4), st.columns(4)
            ak1[0].metric("CHAMP mean altitude", f"{alt_stats['mean_obs_km']:.2f} km")
            ak1[1].metric("Our model mean altitude", f"{alt_stats['mean_pred_km']:.2f} km", delta=f"{alt_stats['bias_km']:+.2f} km")
            ak1[2].metric("Altitude RMSE / MAE", f"{alt_stats['rmse_km']:.2f} km", delta=f"MAE {alt_stats['mae_km']:.2f} km", delta_color="off")
            ak1[3].metric("Altitude correlation (r)", f"{alt_stats['corr']:.3f}" if np.isfinite(alt_stats["corr"]) else "N/A")
            ak2[0].metric("Altitude MAPE / MPE", f"{alt_stats['mape']:.2f}%" if np.isfinite(alt_stats["mape"]) else "N/A", delta=f"MPE {alt_stats['mpe']:+.2f}%" if np.isfinite(alt_stats["mpe"]) else None, delta_color="off")
            ak2[1].metric("Mean altitude error (bias)", f"{alt_stats['bias_m']:+.0f} m", delta=f"{alt_stats['bias_pct']:+.2f}%" if np.isfinite(alt_stats["bias_pct"]) else None, delta_color="off")
            ak2[2].metric("Coefficient of determination (R²)", f"{alt_stats['r2']:.3f}" if np.isfinite(alt_stats["r2"]) else "N/A")
            ak2[3].metric("Final altitude error", f"{alt_stats['end_error_km']:+.2f} km", delta=f"Decay {alt_stats['pred_decay_km']:+.1f} vs {alt_stats['obs_decay_km']:+.1f} km", delta_color="off")
            st.caption(f"Computed across {alt_stats['count']:,} valid paired rows using C_D = {cur_cd:.5g}, Cx = {cur_cx:.4f} m², Cy = {cur_cy:.4f} m², Mass = {cur_mass:.5g} kg.")
        st.divider()

    render_density_constant_fixer("model_validation", raw_density_data)
    val_cropped = filter_by_percentage_error(data, MAX_STATISTICS_PCT_ERROR)
    if val_cropped.empty:
        st.warning(f"No rows with |percentage error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}% are available for validation plots.")
        return

    st.markdown("#### A. Smoothed Percentage Error")
    smooth_cols = st.columns(3)
    show_roll_27 = smooth_cols[0].checkbox("27-day rolling mean" if axis_is_date else "27-sample rolling mean", value=True, key="val_roll_27")
    show_roll_81 = smooth_cols[1].checkbox("81-day rolling mean" if axis_is_date else "81-sample rolling mean", value=True, key="val_roll_81")
    show_raw = smooth_cols[2].checkbox("Show raw percentage error", value=True, key="val_show_raw_err")

    smooth_df = compute_smoothed_error_frame(data, axis_is_date=axis_is_date)
    if not smooth_df.empty:
        if axis_is_date and span_days < 27:
            st.caption(f"Selected window spans {span_days:.1f} day(s) (< 27 days); rolling averages use available points.")
        layers = []
        if show_raw:
            layers.append(
                alt.Chart(smooth_df).mark_line(color="#b8b8d1", opacity=0.4, strokeWidth=1).encode(
                    x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                    y=alt.Y("ErrorPct:Q", title="Percentage error (%)"),
                    tooltip=[x_tooltip, alt.Tooltip("ErrorPct:Q", title="Raw error (%)", format="+.2f")],
                )
            )
        roll_map = {}
        if show_roll_27:
            roll_map["Roll27"] = ("27-day rolling mean" if axis_is_date else "27-sample rolling mean", "#1f77b4")
        if show_roll_81:
            roll_map["Roll81"] = ("81-day rolling mean" if axis_is_date else "81-sample rolling mean", "#ff6b35")
        if roll_map:
            layers.append(
                multi_line_chart(
                    smooth_df, roll_map, axis_is_date=axis_is_date, axis_label=axis_label,
                    y_title="Percentage error (%)", title="", height=340, value_fmt="+.2f",
                    legend_title="Smoothing window", stroke_width=2.5,
                )
            )
        if layers:
            chart = alt.layer(*layers, zero_rule("#444444", [5, 4], 1.5))
            st.altair_chart(chart.properties(height=340, title=f"Smoothed Percentage Error Over Time (|error| ≤ {MAX_STATISTICS_PCT_ERROR:.0f}%)").interactive(), width="stretch")

    st.divider()
    val_left, val_right = st.columns(2, gap="large")
    with val_left:
        _render_error_histogram(val_cropped)
    with val_right:
        _render_validation_parity(data)


def _render_error_histogram(val_cropped: pd.DataFrame) -> None:
    st.markdown("#### B. Error Distribution")
    c1, c2 = st.columns([1.4, 1])
    hist_metric = c1.radio("Error metric", ["Percentage error (%)", "Density error (kg/m³)"], horizontal=True, key="val_hist_metric")
    hist_bins = c2.slider("Histogram bins", min_value=15, max_value=100, value=50, step=5, key="val_hist_bins")

    if hist_metric == "Percentage error (%)":
        if PERCENTAGE_ERROR_COL in val_cropped.columns:
            err_series = pd.to_numeric(val_cropped[PERCENTAGE_ERROR_COL], errors="coerce")
        else:
            obs_s = pd.to_numeric(val_cropped[OBSERVED_DENSITY_COL], errors="coerce")
            pred_s = pd.to_numeric(val_cropped[PREDICTED_DENSITY_COL], errors="coerce")
            err_series = ((pred_s - obs_s) / obs_s.where(obs_s > 0)) * 100.0
        x_title, val_fmt, unit = "Percentage error (%)", "+.2f", "%"
    else:
        err_series = pd.to_numeric(val_cropped[PREDICTED_DENSITY_COL], errors="coerce") - pd.to_numeric(val_cropped[OBSERVED_DENSITY_COL], errors="coerce")
        x_title, val_fmt, unit = "Density error: Predicted − Observed (kg/m³)", "+.3e", " kg/m³"

    err_clean = err_series.replace([np.inf, -np.inf], np.nan).dropna()
    hist_df = build_error_histogram_frame(err_clean, bins=hist_bins)
    if hist_df.empty:
        return
    mean_err, median_err, std_err = float(err_clean.mean()), float(err_clean.median()), float(err_clean.std()) if len(err_clean) > 1 else 0.0
    bars = alt.Chart(hist_df).mark_bar(opacity=0.85, stroke="#ffffff", strokeWidth=0.4).encode(
        x=alt.X("bin_start:Q", title=x_title), x2="bin_end:Q", y=alt.Y("count:Q", title="Number of observations"),
        color=alt.Color("Direction:N", scale=alt.Scale(domain=["Underpredicting (< 0)", "Overpredicting (> 0)"], range=["#1f77b4", "#ff6b35"]), title="Model bias"),
        tooltip=[alt.Tooltip("bin_start:Q", title="Bin start", format=val_fmt), alt.Tooltip("bin_end:Q", title="Bin end", format=val_fmt), alt.Tooltip("count:Q", title="Count", format=","), alt.Tooltip("pct:Q", title="Share (%)", format=".2f")],
    )
    refs = alt.Chart(pd.DataFrame({"x": [0.0, mean_err, median_err], "Marker": ["Zero (0)", "Mean", "Median"]})).mark_rule(strokeWidth=2, strokeDash=[5, 3]).encode(
        x="x:Q",
        color=alt.Color("Marker:N", scale=alt.Scale(domain=["Zero (0)", "Mean", "Median"], range=["#333333", "#d62728", "#2ca02c"]), title="Reference"),
        tooltip=[alt.Tooltip("Marker:N", title="Reference"), alt.Tooltip("x:Q", title="Value", format=val_fmt)],
    )
    st.altair_chart((bars + refs).resolve_scale(color="independent").properties(height=360, title=f"Distribution of {hist_metric}").interactive(), width="stretch")
    st.caption(
        f"Mean: **{mean_err:{val_fmt}}{unit}** · Median: **{median_err:{val_fmt}}{unit}** · Std dev: **{std_err:{val_fmt.lstrip('+')}}{unit}** | "
        f"Underpredicting: **{(err_clean < 0).mean() * 100.0:.1f}%** · Overpredicting: **{(err_clean > 0).mean() * 100.0:.1f}%**."
    )


def _render_validation_parity(data: pd.DataFrame) -> None:
    st.markdown("#### C. Observed vs Predicted Density")
    c1, c2, c3 = st.columns(3)
    log_axes = c1.checkbox("Log–log scale", value=False, key="val_parity_log")
    show_25 = c2.checkbox("Show ±25% bounds", value=True, key="val_parity_25")
    show_ols = c3.checkbox("Show linear fit", value=True, key="val_parity_ols")

    scatter, fit = prepare_validation_scatter(data, max_points=4000)
    if scatter.empty:
        return
    plot_df = scatter[(scatter["CHAMP"] > 0) & (scatter["Model"] > 0)] if log_axes else scatter
    if plot_df.empty:
        return
    low_v, high_v = float(min(plot_df["CHAMP"].min(), plot_df["Model"].min())), float(max(plot_df["CHAMP"].max(), plot_df["Model"].max()))
    scale_type = "log" if log_axes else "linear"
    tooltips = [alt.Tooltip("CHAMP:Q", title="Observed (kg/m³)", format=".4e"), alt.Tooltip("Model:Q", title="Predicted (kg/m³)", format=".4e"), alt.Tooltip("ErrorPct:Q", title="Error (%)", format="+.2f")]
    enc = {
        "x": alt.X("CHAMP:Q", title="Observed CHAMP density (kg/m³)", scale=alt.Scale(type=scale_type, domain=[low_v, high_v], zero=False)),
        "y": alt.Y("Model:Q", title="Predicted model density (kg/m³)", scale=alt.Scale(type=scale_type, domain=[low_v, high_v], zero=False)),
        "tooltip": tooltips,
    }
    if "AltitudeKm" in plot_df.columns and plot_df["AltitudeKm"].notna().any():
        tooltips.append(alt.Tooltip("AltitudeKm:Q", title="Altitude (km)", format=".1f"))
        enc["color"] = alt.Color("AltitudeKm:Q", title="Altitude (km)", scale=alt.Scale(scheme="viridis"))
        layers = [alt.Chart(plot_df).mark_circle(size=24, opacity=0.5).encode(**enc)]
    else:
        layers = [alt.Chart(plot_df).mark_circle(size=24, opacity=0.5, color="#1f77b4").encode(**enc)]

    x_grid = np.geomspace(low_v, high_v, 60) if log_axes else np.linspace(low_v, high_v, 60)
    layers.append(alt.Chart(pd.DataFrame({"x": x_grid, "y": x_grid})).mark_line(color="#ff6b35", strokeWidth=2.4, strokeDash=[6, 4]).encode(x="x:Q", y="y:Q"))
    if show_25:
        b_df = pd.concat([pd.DataFrame({"x": x_grid, "y": x_grid * 1.25, "Line": "+25%"}), pd.DataFrame({"x": x_grid, "y": x_grid * 0.75, "Line": "-25%"})], ignore_index=True)
        b_df = b_df[(b_df["y"] >= low_v) & (b_df["y"] <= high_v)]
        layers.append(alt.Chart(b_df).mark_line(color="#777777", strokeWidth=1.2, strokeDash=[3, 3]).encode(x="x:Q", y="y:Q", detail="Line:N"))
    if show_ols and np.isfinite(fit.get("slope", np.nan)):
        f_df = pd.DataFrame({"x": x_grid, "y": fit["slope"] * x_grid + fit["intercept"]})
        f_df = f_df[(f_df["y"] >= low_v) & (f_df["y"] <= high_v)]
        if not f_df.empty:
            layers.append(alt.Chart(f_df).mark_line(color="#d62728", strokeWidth=2.0).encode(x="x:Q", y="y:Q"))

    st.altair_chart(alt.layer(*layers).properties(height=360, title="Observed vs Predicted Density (dashed orange: y = x, red: linear fit)").interactive(), width="stretch")
    slope_str = f"y = {fit['slope']:.3f}x {fit['intercept']:+.2e}" if np.isfinite(fit.get("slope", np.nan)) else "N/A"
    st.caption(f"Full-sample validation (n = {int(fit['n']):,}, showing {len(plot_df):,} pts): **r = {fit['corr']:.3f}**, **R² = {fit['r2']:.3f}**, fit `{slope_str}` | Within ±25%: **{fit['within_25']:.1f}%**, ±50%: **{fit['within_50']:.1f}%**.")


def render_altitude(
    data: pd.DataFrame,
    span_days: float,
    is_full_dataset_window: bool,
    window_resim_applied: bool,
    sampling: tuple[int, str, int],
    axis_is_date: bool,
    axis_label: str,
) -> None:
    """Render the Orbital Altitude & Cumulative Decay comparison tab."""
    interval_size, interval_unit, points_per_interval = sampling
    c1, c2, c3, c4 = st.columns(4)
    resim_window = c1.checkbox("Start altitude decay at selected window", value=True, key="alt_resim_window")
    show_orbit_avg = c2.checkbox("Overlay CHAMP 1-orbit (~92 min) mean", value=axis_is_date, disabled=not axis_is_date)
    show_model_orbit_avg = c3.checkbox("Overlay our model 1-orbit (~92 min) mean", value=axis_is_date, disabled=not axis_is_date, key="alt_show_model_orbit_avg")
    show_champ_sim = c4.checkbox("Show CHAMP-density simulated decay", value=CHAMP_SIMULATED_ALTITUDE_COL in data.columns, disabled=CHAMP_SIMULATED_ALTITUDE_COL not in data.columns and not resim_window)
    show_only_means = st.checkbox("Show 1-orbit means only (CHAMP & our model)", value=False, disabled=not axis_is_date, key="alt_show_only_means")

    active_c_d = float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D))
    active_cx = float(st.session_state.get("opt_champ_area", cfg.CHAMP_CX))
    active_cy = float(st.session_state.get("drag_cay", cfg.CHAMP_CY))
    active_mass = float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS))
    is_default = np.isclose(active_c_d, cfg.CHAMP_C_D) and np.isclose(active_cx, cfg.CHAMP_CX) and np.isclose(active_cy, cfg.CHAMP_CY) and np.isclose(active_mass, cfg.CHAMP_MASS)
    active_segments = st.session_state.get("opt_segment_params", cfg.CHAMP_SEGMENT_PARAMS)

    if cfg.SHOW_OPTIMIZER_CONTROLS:
        active_c_d, active_cx, active_mass, is_default = _render_altitude_optimizer(data, active_c_d, active_cx, active_cy, active_mass, is_default, active_segments)

    if active_segments:
        with st.expander(f"Active sectional a (Cd) & b (altitude offset m) — {len(active_segments)} sections", expanded=False):
            seg_res = st.session_state.get("opt_segment_result")
            if seg_res is not None:
                st.caption(f"Overall stitched RMSE: **{seg_res['overall_rmse_m']:,.1f} m** (baseline: {seg_res['baseline_rmse_m']:,.1f} m).")
            st.dataframe(pd.DataFrame(active_segments), hide_index=True, width="stretch")

    alt_source = data.copy()
    if (not is_default or active_segments is not None or (resim_window and not is_full_dataset_window and not window_resim_applied)) and len(alt_source) >= 2:
        try:
            vx = alt_source["_viewer_x"].copy()
            alt_source = add_altitude_simulation(alt_source.drop(columns=["_viewer_x"], errors="ignore"), c_d=active_c_d, cx=active_cx, cy=active_cy, mass=active_mass, altitude_offset=cfg.CHAMP_ALTITUDE_OFFSET, segment_params=active_segments)
            alt_source["_viewer_x"] = vx.to_numpy()
        except Exception as error:
            st.warning(f"Could not update the comparison: {error}")

    if span_days > 60:
        st.caption("Note: the altitude solver includes four scheduled reboosts when their dates fall inside the window. Zoom in to inspect a reboost-free period.")

    if (show_orbit_avg or show_model_orbit_avg or show_only_means) and axis_is_date:
        alt_source = alt_source.sort_values("_viewer_x").copy()
        if show_orbit_avg or show_only_means:
            alt_source["CHAMP orbit-mean altitude"] = compute_gap_safe_orbit_mean(alt_source["_viewer_x"], alt_source[ALTITUDE_COL])
        if (show_model_orbit_avg or show_only_means) and SIMULATED_ALTITUDE_COL in alt_source.columns:
            alt_source["Our model orbit-mean altitude"] = compute_gap_safe_orbit_mean(alt_source["_viewer_x"], alt_source[SIMULATED_ALTITUDE_COL])

    alt_chart_frame = sample_series_frame(alt_source, axis_is_date, interval_size, interval_unit, points_per_interval)
    if show_only_means and axis_is_date:
        series_map = {
            "CHAMP orbit-mean altitude": ("CHAMP 1-orbit mean", "#17becf"),
            "Our model orbit-mean altitude": ("Our model 1-orbit mean", "#d62728"),
        }
    else:
        series_map = {ALTITUDE_COL: ("CHAMP observed altitude", "#1f77b4")}
        if show_orbit_avg:
            series_map["CHAMP orbit-mean altitude"] = ("CHAMP 1-orbit mean", "#17becf")
        series_map[SIMULATED_ALTITUDE_COL] = ("Our model simulated altitude", "#ff6b35")
        if show_model_orbit_avg:
            series_map["Our model orbit-mean altitude"] = ("Our model 1-orbit mean", "#d62728")
        if show_champ_sim:
            series_map[CHAMP_SIMULATED_ALTITUDE_COL] = ("CHAMP-density simulated altitude", "#2ca02c")

    st.altair_chart(
        multi_line_chart(
            alt_chart_frame, series_map, axis_is_date=axis_is_date, axis_label=axis_label,
            y_title="Altitude (km)", title="Orbital Altitude: CHAMP Observed vs Our Model Simulation",
            value_fmt=".4f", scale_factor=0.001,
        ),
        width="stretch",
    )

    if any(c in alt_chart_frame.columns for c in (SIMULATED_ALTITUDE_COL, CHAMP_SIMULATED_ALTITUDE_COL)):
        _render_cumulative_decay(data, alt_chart_frame, active_cy, sampling, axis_is_date, axis_label)


def _render_altitude_optimizer(data, active_c_d, active_cx, active_cy, active_mass, is_default, active_segments):
    opt_cols = st.columns([1.1, 1.2, 1.2, 1.0, 2.0])
    target_label = opt_cols[0].selectbox("Constant to optimize", ["CHAMP_C_D", "CHAMP_MASS", "CHAMP_AREA"], index=0, key="opt_target_select")
    opt_clicked = opt_cols[1].button("Optimize selected constant", type="primary", key="btn_optimize_drag_params")
    set_cd_clicked = opt_cols[2].button("Set Cd to optimal", type="primary", key="btn_set_cd_optimal")
    if opt_cols[3].button("Reset altitude constants", key="btn_reset_drag_params", disabled=is_default):
        for k in ("opt_champ_c_d", "opt_champ_area", "opt_champ_mass", "opt_drag_result"):
            st.session_state.pop(k, None)
        st.rerun()

    if opt_clicked:
        bar = st.progress(0.0, text=f"Optimizing {target_label}…")
        try:
            res = optimize_drag_parameters(
                data.drop(columns=["_viewer_x"], errors="ignore"),
                target=OPT_TARGET_MAP[target_label], c_d=active_c_d, cx=active_cx, cy=active_cy, mass=active_mass,
                progress_callback=lambda s, t: bar.progress(s / max(t, 1), text=f"Optimizing {target_label}… ({s}/{t})"),
            )
            st.session_state.update(opt_champ_c_d=res["best_c_d"], opt_champ_area=res["best_area"], opt_champ_mass=res["best_mass"], opt_drag_result=res)
            active_c_d, active_cx, active_mass, is_default = res["best_c_d"], res["best_area"], res["best_mass"], False
            bar.empty()
            st.success(f"Best `{target_label} = {res['best_value']:.5g}` · RMSE {res['best_rmse_m']:,.1f} m.")
        except Exception as error:
            bar.empty()
            st.error(f"Optimization failed: {error}")

    stored_opt = st.session_state.get("opt_drag_result")
    if set_cd_clicked:
        try:
            best_cd = float(stored_opt["best_c_d"]) if (stored_opt and stored_opt.get("target") == "c_d") else float(
                optimize_drag_parameters(data.drop(columns=["_viewer_x"], errors="ignore"), target="c_d", c_d=active_c_d, cx=active_cx, cy=active_cy, mass=active_mass)["best_c_d"]
            )
            with st.spinner(f"Setting Cd to {best_cd:.5g}…"):
                cfg.save_config_constants(champ_c_d=best_cd, drag_c_d=best_cd)
                recompute_and_save_all()
            for k in ("opt_champ_c_d", "opt_decay_c_d", "drag_c_d", "opt_drag_result", "opt_decay_result"):
                st.session_state.pop(k, None)
            st.session_state["bake_notice"] = f"Set Cd to optimal ({best_cd:.5g}) in champ/config.py."
            st.rerun()
        except Exception as error:
            st.error(f"Failed to set Cd to optimal: {error}")

    rmse_note = f" · RMSE {stored_opt['best_rmse_m']:,.1f} m" if stored_opt else ""
    opt_cols[4].caption(
        f"Active: `C_D = {active_c_d:.5g}` · `Cx = {active_cx:.4f} m²` · "
        f"`Cy = {active_cy:.4f} m²` · `Mass = {active_mass:.5g} kg`{rmse_note}"
    )

    if stored_opt is not None and isinstance(stored_opt.get("results"), pd.DataFrame):
        target_name = stored_opt.get("target", "c_d").upper()
        with st.expander(f"Top 5 {target_name} optimization results", expanded=False):
            st.dataframe(stored_opt["results"].head(5), hide_index=True, width="stretch")

    seg_cols = st.columns([1.8, 1.5, 1.1])
    if seg_cols[0].button("Optimize a (Cd) & b (offset) per maneuver section", type="primary", key="btn_opt_ab_segments"):
        bar = st.progress(0.0, text="Optimizing sectional a & b…")
        try:
            seg_res = optimize_altitude_ab_segments(data.drop(columns=["_viewer_x"], errors="ignore"), c_d=active_c_d, cx=active_cx, cy=active_cy, mass=active_mass, progress_callback=lambda s, t: bar.progress(s / max(t, 1)))
            st.session_state["opt_segment_params"] = seg_res["segments"]
            st.session_state["opt_segment_result"] = seg_res
            bar.empty()
            st.rerun()
        except Exception as error:
            bar.empty()
            st.error(f"Sectional optimization failed: {error}")
    if seg_cols[1].button("Set sectional a & b to optimal (bake)", type="primary", key="btn_bake_ab_segments", disabled=active_segments is None):
        with st.spinner("Baking sectional a & b…"):
            cfg.save_config_constants(segment_params=active_segments)
            recompute_and_save_all()
        st.session_state.pop("opt_segment_params", None)
        st.session_state.pop("opt_segment_result", None)
        st.session_state["bake_notice"] = f"Baked {len(active_segments)} maneuver sections into champ/config.py."
        st.rerun()
    if seg_cols[2].button("Reset sectional a & b", key="btn_reset_ab_segments", disabled=active_segments is None):
        st.session_state.pop("opt_segment_params", None)
        st.session_state.pop("opt_segment_result", None)
        st.rerun()
    return active_c_d, active_cx, active_mass, is_default


def _render_cumulative_decay(data, alt_chart_frame, active_cy, sampling, axis_is_date, axis_label):
    interval_size, interval_unit, points_per_interval = sampling
    decay_c_d = float(st.session_state.get("opt_decay_c_d", cfg.CHAMP_C_D))
    decay_cx = float(st.session_state.get("opt_decay_area", cfg.CHAMP_CX))
    decay_mass = float(st.session_state.get("opt_decay_mass", cfg.CHAMP_MASS))
    is_default = np.isclose(decay_c_d, cfg.CHAMP_C_D) and np.isclose(decay_cx, cfg.CHAMP_CX) and np.isclose(decay_mass, cfg.CHAMP_MASS)

    dc = st.columns([1.2, 1.3, 1.1, 2.4])
    decay_target_label = dc[0].selectbox("Decay constant to optimize", ["CHAMP_C_D", "CHAMP_MASS", "CHAMP_AREA"], index=0, key="opt_decay_target_select")
    decay_opt_clicked = dc[1].button("Optimize cumulative decay", type="primary", key="btn_optimize_cum_decay")
    if dc[2].button("Reset decay constants", key="btn_reset_cum_decay", disabled=is_default):
        for k in ("opt_decay_c_d", "opt_decay_area", "opt_decay_mass", "opt_decay_result"):
            st.session_state.pop(k, None)
        st.rerun()

    if decay_opt_clicked:
        bar = st.progress(0.0, text=f"Optimizing cumulative decay ({decay_target_label})…")
        try:
            res = optimize_cumulative_decay(
                data.drop(columns=["_viewer_x"], errors="ignore"),
                target=OPT_TARGET_MAP[decay_target_label], c_d=decay_c_d, cx=decay_cx, cy=active_cy, mass=decay_mass,
                progress_callback=lambda s, t: bar.progress(s / max(t, 1)),
            )
            st.session_state.update(opt_decay_c_d=res["best_c_d"], opt_decay_area=res["best_area"], opt_decay_mass=res["best_mass"], opt_decay_result=res)
            decay_c_d, decay_cx, decay_mass, is_default = res["best_c_d"], res["best_area"], res["best_mass"], False
            bar.empty()
            st.success(f"Best cumulative-decay `{decay_target_label} = {res['best_value']:.5g}` · RMSE {res['best_rmse_m']:,.1f} m.")
        except Exception as error:
            bar.empty()
            st.error(f"Cumulative decay optimization failed: {error}")

    stored = st.session_state.get("opt_decay_result")
    rmse_note = f" · RMSE {stored['best_rmse_m']:,.1f} m" if stored else ""
    dc[3].caption(f"Active decay: `C_D = {decay_c_d:.5g}` · `Cx = {decay_cx:.4f} m²` · `Cy = {active_cy:.4f} m²` · `Mass = {decay_mass:.5g} kg`{rmse_note}")

    source = alt_chart_frame
    if not is_default and len(data) >= 2:
        try:
            sim_custom = add_altitude_simulation(data.drop(columns=["_viewer_x"], errors="ignore"), c_d=decay_c_d, cx=decay_cx, cy=active_cy, mass=decay_mass)
            sim_custom["_viewer_x"] = data["_viewer_x"].to_numpy()
            if CHAMP_SIMULATED_ALTITUDE_COL in data.columns:
                sim_custom[CHAMP_SIMULATED_ALTITUDE_COL] = data[CHAMP_SIMULATED_ALTITUDE_COL].to_numpy()
            source = sample_series_frame(sim_custom, axis_is_date, interval_size, interval_unit, points_per_interval)
        except Exception as error:
            st.warning(f"Could not update the comparison: {error}")

    decay_df = pd.DataFrame({"_viewer_x": source["_viewer_x"]})
    series_map = {}
    for col, label, color in (
        (SIMULATED_ALTITUDE_COL, "Our model decay", "#ff6b35"),
        (CHAMP_SIMULATED_ALTITUDE_COL, "CHAMP-density decay", "#2ca02c"),
    ):
        if col in source.columns:
            vals = pd.to_numeric(source[col], errors="coerce")
            first_val = vals.dropna().iloc[0] if vals.notna().any() else np.nan
            decay_df[label] = vals - first_val
            series_map[label] = (label, color)

    st.altair_chart(
        multi_line_chart(
            decay_df, series_map, axis_is_date=axis_is_date, axis_label=axis_label,
            y_title="Cumulative altitude change (m)", title="Cumulative Drag-Induced Altitude Decay (m)",
            height=260, value_fmt="+.2f", legend_title="Drag decay driver", stroke_width=2.2,
        ),
        width="stretch",
    )


def render_drag(data: pd.DataFrame, chart_frame: pd.DataFrame, sampling: tuple[int, str, int], axis_is_date: bool, axis_label: str) -> None:
    """Render the Atmospheric Drag acceleration comparison tab."""
    interval_size, interval_unit, points_per_interval = sampling
    with st.expander("Drag constants (adjustable / resettable)", expanded=False):
        d_cols = st.columns(4)
        drag_c_d = d_cols[0].number_input("C_D", min_value=0.0, max_value=10.0, value=float(st.session_state.get("drag_c_d", cfg.CHAMP.C_D)), step=0.05, format="%.5g", key="drag_c_d")
        drag_cx = d_cols[1].number_input("Cx (m², frontal)", min_value=0.0, max_value=10.0, value=float(st.session_state.get("drag_cax", cfg.CHAMP_CX)), step=0.01, format="%.4f", key="drag_cax")
        drag_cy = d_cols[2].number_input("Cy (m², side)", min_value=0.0, max_value=10.0, value=float(st.session_state.get("drag_cay", cfg.CHAMP_CY)), step=0.01, format="%.4f", key="drag_cay")
        drag_mass = d_cols[3].number_input("Mass (kg)", min_value=1.0, max_value=2000.0, value=float(st.session_state.get("drag_mass", cfg.CHAMP.MASS)), step=1.0, format="%.1f", key="drag_mass")

        db_cols = st.columns([1.2, 1.2, 1.2, 1.4])
        if db_cols[0].button("Optimize Drag C_D", type="primary", key="btn_drag_opt_cd"):
            obs_d = pd.to_numeric(data[OBSERVED_DRAG_COL], errors="coerce")
            pred_d = pd.to_numeric(data[PREDICTED_DRAG_COL], errors="coerce")
            valid_d = obs_d.notna() & pred_d.notna() & (obs_d > 0) & (pred_d > 0)
            if valid_d.any():
                od, pd_arr = obs_d[valid_d].to_numpy(dtype=float), pred_d[valid_d].to_numpy(dtype=float)
                ratio = float(np.dot(pd_arr, od) / np.dot(pd_arr, pd_arr))
                st.session_state["drag_c_d"] = float(f"{cfg.CHAMP.C_D * ratio:.5g}")
                st.rerun()
        if db_cols[1].button("Use Altitude tab C_D", key="btn_drag_sync_cd"):
            st.session_state["drag_c_d"] = float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D))
            st.rerun()
        if db_cols[2].button("Reset drag constants", key="btn_reset_drag_tab_constants"):
            for key in ("drag_c_d", "drag_cax", "drag_cay", "drag_mass"):
                st.session_state.pop(key, None)
            st.rerun()

    is_default = (
        np.isclose(drag_c_d, cfg.CHAMP.C_D)
        and np.isclose(drag_cx, cfg.CHAMP_CX)
        and np.isclose(drag_cy, cfg.CHAMP_CY)
        and np.isclose(drag_mass, cfg.CHAMP.MASS)
    )
    drag_data = data if is_default else add_drag_columns(data, c_d=drag_c_d, cx=drag_cx, cy=drag_cy, mass=drag_mass)
    drag_chart_frame = chart_frame if is_default else sample_series_frame(drag_data, axis_is_date, interval_size, interval_unit, points_per_interval)

    drag_stats = compute_drag_statistics(drag_data, max_abs_pct_error=MAX_STATISTICS_PCT_ERROR)
    if drag_stats is not None and drag_stats["used_count"] > 0:
        kpis = st.columns(4)
        kpis[0].metric("CHAMP mean drag", f"{drag_stats['mean_obs']:.3e} m/s²")
        kpis[1].metric("Our model mean drag", f"{drag_stats['mean_pred']:.3e} m/s²", delta=f"{drag_stats['bias_pct']:+.1f}%" if np.isfinite(drag_stats["bias_pct"]) else None)
        kpis[2].metric("Drag MAPE / RMSE", f"{drag_stats['mape']:.1f}%", delta=f"RMSE {drag_stats['rmse']:.2e}", delta_color="off")
        kpis[3].metric("Drag correlation (r)", f"{drag_stats['corr']:.3f}" if np.isfinite(drag_stats["corr"]) else "N/A")

    st.altair_chart(
        multi_line_chart(
            drag_chart_frame,
            {
                OBSERVED_DRAG_COL: ("CHAMP observed-density drag", "#1f77b4"),
                PREDICTED_DRAG_COL: ("Our model predicted-density drag", "#ff6b35"),
            },
            axis_is_date=axis_is_date,
            axis_label=axis_label,
            y_title="Drag acceleration (m/s²)",
            title="Atmospheric Drag Acceleration: CHAMP vs Our Model",
            legend_title="Source",
        ),
        width="stretch",
    )
