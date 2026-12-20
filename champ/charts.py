"""Streamlit comparison tabs. Inputs have already been filtered by the explorer."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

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
from champ import config as cfg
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


def recompute_and_save_all() -> None:
    """Re-run the full model pipeline using current champ.config values and clear cache."""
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
    """Persist all modified session constants to champ/config.py, recompute outputs, and rerun."""
    opt_scale = float(st.session_state.get("opt_density_scale", 1.0))
    opt_offset = float(st.session_state.get("opt_density_offset", 0.0))
    new_density_scale = float(f"{cfg.DENSITY_SCALE * opt_scale:.5g}")
    new_density_offset = cfg.DENSITY_OFFSET + opt_offset

    alt_cd = float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D))
    dec_cd = float(st.session_state.get("opt_decay_c_d", cfg.CHAMP_C_D))
    new_champ_c_d = (
        alt_cd
        if not np.isclose(alt_cd, cfg.CHAMP_C_D)
        else dec_cd
        if not np.isclose(dec_cd, cfg.CHAMP_C_D)
        else cfg.CHAMP_C_D
    )

    alt_area = float(st.session_state.get("opt_champ_area", cfg.CHAMP_AREA))
    drg_cax = float(st.session_state.get("drag_cax", cfg.CHAMP.CAX))
    dec_area = float(st.session_state.get("opt_decay_area", cfg.CHAMP_AREA))
    new_champ_area = (
        alt_area
        if not np.isclose(alt_area, cfg.CHAMP_AREA)
        else drg_cax
        if not np.isclose(drg_cax, cfg.CHAMP.CAX)
        else dec_area
        if not np.isclose(dec_area, cfg.CHAMP_AREA)
        else cfg.CHAMP_AREA
    )

    alt_mass = float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS))
    drg_mass = float(st.session_state.get("drag_mass", cfg.CHAMP.MASS))
    dec_mass = float(st.session_state.get("opt_decay_mass", cfg.CHAMP_MASS))
    new_champ_mass = (
        alt_mass
        if not np.isclose(alt_mass, cfg.CHAMP_MASS)
        else drg_mass
        if not np.isclose(drg_mass, cfg.CHAMP.MASS)
        else dec_mass
        if not np.isclose(dec_mass, cfg.CHAMP_MASS)
        else cfg.CHAMP_MASS
    )

    drg_cd = float(st.session_state.get("drag_c_d", cfg.CHAMP.C_D))
    new_drag_c_d = drg_cd if not np.isclose(drg_cd, cfg.CHAMP.C_D) else cfg.CHAMP.C_D
    drg_cay = float(st.session_state.get("drag_cay", cfg.CHAMP.CAY))
    new_drag_cay = drg_cay if not np.isclose(drg_cay, cfg.CHAMP.CAY) else cfg.CHAMP.CAY

    with st.spinner("Baking constants into champ/config.py and recomputing all metrics…"):
        updated = cfg.save_config_constants(
            density_scale=new_density_scale,
            density_offset=new_density_offset,
            champ_c_d=new_champ_c_d,
            champ_area=new_champ_area,
            champ_mass=new_champ_mass,
            drag_c_d=new_drag_c_d,
            drag_cay=new_drag_cay,
        )
        recompute_and_save_all()
    for key in TEMP_CONSTANT_KEYS:
        st.session_state.pop(key, None)
    summary = ", ".join(f"{k}={v:.5g}" for k, v in updated.items())
    st.session_state["bake_notice"] = (
        f"Baked permanently into champ/config.py and reloaded outputs/density_results.csv ({summary})."
    )
    st.rerun()


def render_density_constant_fixer(section_key: str, source_df: pd.DataFrame) -> None:
    """Render shared optimize/reset controls for predicted density scale and bias offset."""
    if not cfg.SHOW_OPTIMIZER_CONTROLS:
        return
    cur_scale = float(st.session_state.get("opt_density_scale", 1.0))
    cur_offset = float(st.session_state.get("opt_density_offset", 0.0))
    is_default = np.isclose(cur_scale, 1.0) and np.isclose(cur_offset, 0.0)
    with st.expander("Density constants (optimize / reset)", expanded=not is_default):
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
        if not is_default:
            if st.button(
                "Bake permanently & reload",
                type="primary",
                key=f"btn_bake_density_{section_key}",
            ):
                bake_session_constants_and_reload()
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


def render_density(chart_frame, raw_density_data, axis_is_date, axis_label):
    x_type = "temporal" if axis_is_date else "quantitative"
    x_tooltip = alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label)
    render_density_constant_fixer("neutral_density", raw_density_data)
    log_scale = st.checkbox("Logarithmic density Y-axis", value=False, key="density_log_scale")

    density_plot = chart_frame[["_viewer_x", OBSERVED_DENSITY_COL, PREDICTED_DENSITY_COL]].rename(
        columns={
            OBSERVED_DENSITY_COL: "CHAMP observed",
            PREDICTED_DENSITY_COL: "Our model (CH-Therm-2018)",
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
                title=OBSERVED_DENSITY_COL,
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
        if PERCENTAGE_ERROR_COL in chart_frame.columns:
            err_df = (
                chart_frame[["_viewer_x", PERCENTAGE_ERROR_COL]]
                .rename(columns={PERCENTAGE_ERROR_COL: "ErrorPct"})
                .dropna()
            )
            err_df = err_df[err_df["ErrorPct"].abs() <= MAX_STATISTICS_PCT_ERROR]
            err_line = (
                alt.Chart(err_df)
                .mark_line(color="#9467bd", strokeWidth=1.8)
                .encode(
                    x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
                    y=alt.Y("ErrorPct:Q", title=PERCENTAGE_ERROR_COL),
                    tooltip=[
                        x_tooltip,
                        alt.Tooltip("ErrorPct:Q", title="Error (%)", format="+.2f"),
                    ],
                )
            )
            zero_rule = (
                alt.Chart(pd.DataFrame({"y": [0.0]}))
                .mark_rule(color="#666666", strokeDash=[4, 4])
                .encode(y="y:Q")
            )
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
        scatter_df = (
            chart_frame[[OBSERVED_DENSITY_COL, PREDICTED_DENSITY_COL]]
            .rename(columns={OBSERVED_DENSITY_COL: "CHAMP", PREDICTED_DENSITY_COL: "Model"})
            .dropna()
        )
        if not scatter_df.empty:
            low_val = float(min(scatter_df["CHAMP"].min(), scatter_df["Model"].min()))
            high_val = float(max(scatter_df["CHAMP"].max(), scatter_df["Model"].max()))
            parity = pd.DataFrame({"x": [low_val, high_val], "y": [low_val, high_val]})
            points = (
                alt.Chart(scatter_df)
                .mark_circle(size=28, opacity=0.55, color="#1f77b4")
                .encode(
                    x=alt.X(
                        "CHAMP:Q",
                        title="CHAMP observed density (kg/m³)",
                        scale=alt.Scale(zero=False),
                    ),
                    y=alt.Y(
                        "Model:Q",
                        title="Our model predicted density (kg/m³)",
                        scale=alt.Scale(zero=False),
                    ),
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


def render_validation(data, raw_density_data, span_days, axis_is_date, axis_label):
    x_type = "temporal" if axis_is_date else "quantitative"
    x_tooltip = alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label)

    if ALTITUDE_COL in data.columns and SIMULATED_ALTITUDE_COL in data.columns:
        st.markdown("#### Final Model Validation: Orbital Altitude Statistics")
        cur_cd = float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D))
        cur_area = float(st.session_state.get("opt_champ_area", cfg.CHAMP_AREA))
        cur_mass = float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS))
        cur_segments = st.session_state.get("opt_segment_params", cfg.CHAMP_SEGMENT_PARAMS)
        if (
            cur_segments is not None
            or not np.isclose(cur_cd, cfg.CHAMP_C_D)
            or not np.isclose(cur_area, cfg.CHAMP_AREA)
            or not np.isclose(cur_mass, cfg.CHAMP_MASS)
        ):
            alt_eval = add_altitude_simulation(
                data,
                c_d=cur_cd,
                area=cur_area,
                mass=cur_mass,
                altitude_offset=cfg.CHAMP_ALTITUDE_OFFSET,
                segment_params=cur_segments,
            )
        else:
            alt_eval = data

        alt_stats = compute_altitude_statistics(alt_eval)
        if alt_stats["count"] > 0:
            ak1 = st.columns(4)
            ak2 = st.columns(4)
            ak1[0].metric("CHAMP mean altitude", f"{alt_stats['mean_obs_km']:.2f} km")
            ak1[1].metric(
                "Our model mean altitude",
                f"{alt_stats['mean_pred_km']:.2f} km",
                delta=f"{alt_stats['bias_km']:+.2f} km",
            )
            ak1[2].metric(
                "Altitude RMSE / MAE",
                f"{alt_stats['rmse_km']:.2f} km",
                delta=f"MAE {alt_stats['mae_km']:.2f} km",
                delta_color="off",
            )
            ak1[3].metric(
                "Altitude correlation (r)",
                f"{alt_stats['corr']:.3f}" if np.isfinite(alt_stats["corr"]) else "N/A",
            )

            ak2[0].metric(
                "Altitude MAPE / MPE",
                f"{alt_stats['mape']:.2f}%" if np.isfinite(alt_stats["mape"]) else "N/A",
                delta=f"MPE {alt_stats['mpe']:+.2f}%" if np.isfinite(alt_stats["mpe"]) else None,
                delta_color="off",
            )
            ak2[1].metric(
                "Mean altitude error (bias)",
                f"{alt_stats['bias_m']:+.0f} m",
                delta=f"{alt_stats['bias_pct']:+.2f}%" if np.isfinite(alt_stats["bias_pct"]) else None,
                delta_color="off",
            )
            ak2[2].metric(
                "Coefficient of determination (R²)",
                f"{alt_stats['r2']:.3f}" if np.isfinite(alt_stats["r2"]) else "N/A",
            )
            ak2[3].metric(
                "Final altitude error",
                f"{alt_stats['end_error_km']:+.2f} km",
                delta=f"Decay {alt_stats['pred_decay_km']:+.1f} vs {alt_stats['obs_decay_km']:+.1f} km",
                delta_color="off",
            )
            st.caption(
                f"Computed across {alt_stats['count']:,} valid paired rows using "
                f"C_D = {cur_cd:.5g}, Area = {cur_area:.5g} m², Mass = {cur_mass:.5g} kg."
            )
        st.divider()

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
                            alt.Tooltip(
                                "RollingErrorPct:Q",
                                title="Smoothed error (%)",
                                format="+.2f",
                            ),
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
                st.info(
                    "Enable at least one error series above to display the smoothed error chart."
                )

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
                hist_bins = st.slider(
                    "Histogram bins",
                    min_value=15,
                    max_value=100,
                    value=50,
                    step=5,
                    key="val_hist_bins",
                )

            if hist_metric == "Percentage error (%)":
                if PERCENTAGE_ERROR_COL in val_cropped.columns:
                    err_series = pd.to_numeric(val_cropped[PERCENTAGE_ERROR_COL], errors="coerce")
                else:
                    obs_s = pd.to_numeric(val_cropped[OBSERVED_DENSITY_COL], errors="coerce")
                    pred_s = pd.to_numeric(val_cropped[PREDICTED_DENSITY_COL], errors="coerce")
                    err_series = ((pred_s - obs_s) / obs_s.where(obs_s > 0)) * 100.0
                x_hist_title = "Percentage error (%)"
                val_fmt = "+.2f"
                unit_suffix = "%"
            else:
                obs_s = pd.to_numeric(val_cropped[OBSERVED_DENSITY_COL], errors="coerce")
                pred_s = pd.to_numeric(val_cropped[PREDICTED_DENSITY_COL], errors="coerce")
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
                ref_lines_df = pd.DataFrame(
                    {
                        "x": [0.0, mean_err, median_err],
                        "Marker": ["Zero (0)", "Mean", "Median"],
                    }
                )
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
                    plot_scatter = plot_scatter[
                        (plot_scatter["CHAMP"] > 0) & (plot_scatter["Model"] > 0)
                    ]

                if not plot_scatter.empty:
                    low_v = float(min(plot_scatter["CHAMP"].min(), plot_scatter["Model"].min()))
                    high_v = float(max(plot_scatter["CHAMP"].max(), plot_scatter["Model"].max()))
                    scale_type = "log" if val_log_axes else "linear"

                    has_alt_color = (
                        "AltitudeKm" in plot_scatter.columns
                        and plot_scatter["AltitudeKm"].notna().any()
                    )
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
                        pts_layer = (
                            alt.Chart(plot_scatter)
                            .mark_circle(size=24, opacity=0.5)
                            .encode(**scatter_enc)
                        )
                    else:
                        pts_layer = (
                            alt.Chart(plot_scatter)
                            .mark_circle(size=24, opacity=0.5, color="#1f77b4")
                            .encode(**scatter_enc)
                        )

                    x_grid = (
                        np.geomspace(low_v, high_v, 60)
                        if val_log_axes
                        else np.linspace(low_v, high_v, 60)
                    )
                    ref_rows = [pd.DataFrame({"x": x_grid, "y": x_grid, "Line": "Ideal (y = x)"})]
                    line_domain = ["Ideal (y = x)"]
                    line_colors = ["#ff6b35"]

                    if show_25_band:
                        ref_rows.append(
                            pd.DataFrame({"x": x_grid, "y": x_grid * 1.25, "Line": "+25% bound"})
                        )
                        ref_rows.append(
                            pd.DataFrame({"x": x_grid, "y": x_grid * 0.75, "Line": "-25% bound"})
                        )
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


def render_altitude(
    data,
    span_days,
    is_full_dataset_window,
    window_resim_applied,
    sampling,
    axis_is_date,
    axis_label,
):
    x_type = "temporal" if axis_is_date else "quantitative"
    x_tooltip = alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label)
    interval_size, interval_unit, points_per_interval = sampling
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

    active_c_d = float(st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D))
    active_area = float(st.session_state.get("opt_champ_area", cfg.CHAMP_AREA))
    active_mass = float(st.session_state.get("opt_champ_mass", cfg.CHAMP_MASS))
    is_default_drag = (
        np.isclose(active_c_d, cfg.CHAMP_C_D)
        and np.isclose(active_area, cfg.CHAMP_AREA)
        and np.isclose(active_mass, cfg.CHAMP_MASS)
    )
    opt_clicked = False
    set_cd_clicked = False
    seg_opt_clicked = False
    seg_bake_clicked = False
    stored_opt = st.session_state.get("opt_drag_result")
    active_segments = st.session_state.get("opt_segment_params", cfg.CHAMP_SEGMENT_PARAMS)

    if cfg.SHOW_OPTIMIZER_CONTROLS:
        opt_cols = st.columns([1.1, 1.2, 1.2, 1.0, 2.0])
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
            set_cd_clicked = st.button(
                "Set Cd to optimal",
                type="primary",
                key="btn_set_cd_optimal",
                help="Optimise Cd on orbital altitude, save it permanently to champ/config.py, and recalculate all statistics and validation.",
            )
        with opt_cols[3]:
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
        if set_cd_clicked:
            try:
                if stored_opt is not None and stored_opt.get("target") == "c_d":
                    best_cd = float(stored_opt["best_c_d"])
                else:
                    progress_bar = st.progress(0.0, text="Optimizing CHAMP_C_D on orbital altitude…")
                    opt_result = optimize_drag_parameters(
                        data.drop(columns=["_viewer_x"], errors="ignore"),
                        target="c_d",
                        c_d=active_c_d,
                        area=active_area,
                        mass=active_mass,
                        progress_callback=lambda step, total: progress_bar.progress(
                            step / max(total, 1),
                            text=f"Optimizing CHAMP_C_D on orbital altitude… ({step}/{total})",
                        ),
                    )
                    progress_bar.empty()
                    best_cd = float(opt_result["best_c_d"])

                with st.spinner(
                    f"Setting Cd to {best_cd:.5g} in champ/config.py and recalculating all statistics and validation…"
                ):
                    cfg.save_config_constants(champ_c_d=best_cd, drag_c_d=best_cd)
                    recompute_and_save_all()
                for key in (
                    "opt_champ_c_d",
                    "opt_decay_c_d",
                    "drag_c_d",
                    "opt_drag_result",
                    "opt_decay_result",
                ):
                    st.session_state.pop(key, None)
                st.session_state["bake_notice"] = (
                    f"Set Cd to optimal ({best_cd:.5g}) in champ/config.py and recalculated all statistics and validation."
                )
                st.rerun()
            except Exception as error:
                st.error(f"Failed to set Cd to optimal: {error}")

        with opt_cols[4]:
            rmse_note = f" · RMSE {stored_opt['best_rmse_m']:,.1f} m" if stored_opt is not None else ""
            st.caption(
                f"Active: `C_D = {active_c_d:.5g}` · "
                f"`Area = {active_area:.5g} m²` · "
                f"`Mass = {active_mass:.5g} kg`{rmse_note}"
            )

        if stored_opt is not None and isinstance(stored_opt.get("results"), pd.DataFrame):
            with st.expander(
                f"Top 5 {stored_opt.get('target', 'c_d').upper()} optimization results",
                expanded=False,
            ):
                st.dataframe(stored_opt["results"].head(5), hide_index=True, width="stretch")

        # --- Per-maneuver-section a (C_D) & b (altitude offset m) optimizer ---
        seg_cols = st.columns([1.8, 1.5, 1.1])
        with seg_cols[0]:
            seg_opt_clicked = st.button(
                "Optimize a (Cd) & b (offset) per maneuver section",
                type="primary",
                key="btn_opt_ab_segments",
                help="Re-optimises a = CHAMP_C_D and b = altitude offset (m) separately for every section between CHAMP maneuvers.",
            )
        with seg_cols[1]:
            seg_bake_clicked = st.button(
                "Set sectional a & b to optimal (bake)",
                type="primary",
                key="btn_bake_ab_segments",
                disabled=active_segments is None,
                help="Saves the per-section a (Cd) and b (offset) values permanently to champ/config.py and recalculates all stats.",
            )
        with seg_cols[2]:
            if st.button(
                "Reset sectional a & b",
                key="btn_reset_ab_segments",
                disabled=active_segments is None,
            ):
                st.session_state.pop("opt_segment_params", None)
                st.session_state.pop("opt_segment_result", None)
                st.rerun()

        if seg_opt_clicked:
            progress_bar = st.progress(0.0, text="Optimizing a (Cd) & b (offset) per section…")
            try:
                seg_res = optimize_altitude_ab_segments(
                    data.drop(columns=["_viewer_x"], errors="ignore"),
                    c_d=active_c_d,
                    area=active_area,
                    mass=active_mass,
                    progress_callback=lambda step, total: progress_bar.progress(
                        step / max(total, 1),
                        text=f"Optimizing a (Cd) & b (offset) per section… ({step}/{total})",
                    ),
                )
                st.session_state["opt_segment_params"] = seg_res["segments"]
                st.session_state["opt_segment_result"] = seg_res
                progress_bar.empty()
                st.rerun()
            except Exception as error:
                progress_bar.empty()
                st.error(f"Sectional a & b optimization failed: {error}")

        if seg_bake_clicked and active_segments is not None:
            with st.spinner("Baking sectional a & b into champ/config.py and recomputing all metrics…"):
                cfg.save_config_constants(segment_params=active_segments)
                recompute_and_save_all()
            st.session_state.pop("opt_segment_params", None)
            st.session_state.pop("opt_segment_result", None)
            st.session_state["bake_notice"] = (
                f"Baked {len(active_segments)} maneuver sections (a = Cd, b = offset m) into champ/config.py and recalculated all stats."
            )
            st.rerun()

    if active_segments:
        with st.expander(
            f"Active sectional a (Cd) & b (altitude offset m) — {len(active_segments)} maneuver sections",
            expanded=False,
        ):
            seg_res = st.session_state.get("opt_segment_result")
            if seg_res is not None:
                st.caption(
                    f"Overall stitched RMSE: **{seg_res['overall_rmse_m']:,.1f} m** "
                    f"(baseline: {seg_res['baseline_rmse_m']:,.1f} m)."
                )
            st.dataframe(pd.DataFrame(active_segments), hide_index=True, width="stretch")

    alt_source = data.copy()
    need_resim = (
        not is_default_drag
        or active_segments is not None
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
                altitude_offset=cfg.CHAMP_ALTITUDE_OFFSET,
                segment_params=active_segments,
            )
            alt_source["_viewer_x"] = viewer_x.to_numpy()
        except Exception as error:
            st.warning(f"Could not update the comparison: {error}")
    if span_days > 60:
        st.caption(
            "Note: CHAMP performed periodic altitude-raising orbital reboosts over its multi-year mission, "
            "and the altitude solver includes four scheduled boosts when their dates fall within the simulation. "
            "Use the Quick time window or Date range slider to zoom into a reboost-free period."
        )

    if (show_orbit_avg or show_model_orbit_avg or show_only_means) and axis_is_date:
        alt_sorted = alt_source.sort_values("_viewer_x").copy()
        if show_orbit_avg or show_only_means:
            alt_sorted["CHAMP orbit-mean altitude"] = compute_gap_safe_orbit_mean(
                alt_sorted["_viewer_x"], alt_sorted[ALTITUDE_COL]
            )
        if (
            show_model_orbit_avg or show_only_means
        ) and SIMULATED_ALTITUDE_COL in alt_sorted.columns:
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
            series_map["Our model orbit-mean altitude"] = (
                "Our model 1-orbit mean",
                "#d62728",
            )
    else:
        series_map = {
            ALTITUDE_COL: ("CHAMP observed altitude", "#1f77b4"),
        }
        if show_orbit_avg and "CHAMP orbit-mean altitude" in alt_chart_frame.columns:
            series_map["CHAMP orbit-mean altitude"] = ("CHAMP 1-orbit mean", "#17becf")
        if SIMULATED_ALTITUDE_COL in alt_chart_frame.columns:
            series_map[SIMULATED_ALTITUDE_COL] = ("Our model simulated altitude", "#ff6b35")
        if show_model_orbit_avg and "Our model orbit-mean altitude" in alt_chart_frame.columns:
            series_map["Our model orbit-mean altitude"] = (
                "Our model 1-orbit mean",
                "#d62728",
            )
        if show_champ_sim and CHAMP_SIMULATED_ALTITUDE_COL in alt_chart_frame.columns:
            series_map[CHAMP_SIMULATED_ALTITUDE_COL] = (
                "CHAMP-density simulated altitude",
                "#2ca02c",
            )

    alt_km = pd.DataFrame({"_viewer_x": alt_chart_frame["_viewer_x"]})
    domain = []
    color_range = []
    for col_name, (label, color) in series_map.items():
        if col_name in alt_chart_frame.columns:
            alt_km[label] = pd.to_numeric(alt_chart_frame[col_name], errors="coerce") / 1000.0
            domain.append(label)
            color_range.append(color)

    alt_long = alt_km.melt(id_vars="_viewer_x", var_name="Series", value_name="AltitudeKm")

    alt_chart = (
        alt.Chart(alt_long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(field="_viewer_x", type=x_type, title=axis_label),
            y=alt.Y("AltitudeKm:Q", title="Altitude (km)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=domain, range=color_range),
                title="Series",
            ),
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
    decay_cols = [
        c
        for c in (SIMULATED_ALTITUDE_COL, CHAMP_SIMULATED_ALTITUDE_COL)
        if c in alt_chart_frame.columns
    ]
    if decay_cols:
        decay_c_d = float(st.session_state.get("opt_decay_c_d", cfg.CHAMP_C_D))
        decay_area = float(st.session_state.get("opt_decay_area", cfg.CHAMP_AREA))
        decay_mass = float(st.session_state.get("opt_decay_mass", cfg.CHAMP_MASS))
        decay_is_default = (
            np.isclose(decay_c_d, cfg.CHAMP_C_D)
            and np.isclose(decay_area, cfg.CHAMP_AREA)
            and np.isclose(decay_mass, cfg.CHAMP_MASS)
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
                for key in (
                    "opt_decay_c_d",
                    "opt_decay_area",
                    "opt_decay_mass",
                    "opt_decay_result",
                ):
                    st.session_state.pop(key, None)
                st.rerun()

        if decay_opt_clicked:
            decay_target = target_map[decay_target_label]
            decay_bar = st.progress(
                0.0, text=f"Optimizing cumulative decay ({decay_target_label})…"
            )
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
                f" · RMSE {stored_decay['best_rmse_m']:,.1f} m" if stored_decay is not None else ""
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
                    sim_custom[CHAMP_SIMULATED_ALTITUDE_COL] = data[
                        CHAMP_SIMULATED_ALTITUDE_COL
                    ].to_numpy()
                decay_chart_source = sample_series_frame(
                    sim_custom,
                    axis_is_date,
                    interval_size,
                    interval_unit,
                    points_per_interval,
                )
            except Exception as error:
                st.warning(f"Could not update the comparison: {error}")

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
            champ_sim_vals = pd.to_numeric(
                decay_chart_source[CHAMP_SIMULATED_ALTITUDE_COL], errors="coerce"
            )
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


def render_drag(data, chart_frame, sampling, axis_is_date, axis_label):
    x_type = "temporal" if axis_is_date else "quantitative"
    x_tooltip = alt.Tooltip("_viewer_x:T" if axis_is_date else "_viewer_x:Q", title=axis_label)
    interval_size, interval_unit, points_per_interval = sampling
    with st.expander("Drag constants (adjustable / resettable)", expanded=False):
        d_cols = st.columns(4)
        with d_cols[0]:
            drag_c_d = st.number_input(
                "C_D",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state.get("drag_c_d", cfg.CHAMP.C_D)),
                step=0.05,
                format="%.5g",
                key="drag_c_d",
            )
        with d_cols[1]:
            drag_cax = st.number_input(
                "CAX (m²)",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state.get("drag_cax", cfg.CHAMP.CAX)),
                step=0.01,
                format="%.4f",
                key="drag_cax",
            )
        with d_cols[2]:
            drag_cay = st.number_input(
                "CAY (m²)",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state.get("drag_cay", cfg.CHAMP.CAY)),
                step=0.01,
                format="%.4f",
                key="drag_cay",
            )
        with d_cols[3]:
            drag_mass = st.number_input(
                "Mass (kg)",
                min_value=1.0,
                max_value=2000.0,
                value=float(st.session_state.get("drag_mass", cfg.CHAMP.MASS)),
                step=1.0,
                format="%.1f",
                key="drag_mass",
            )
        db_cols = st.columns([1.2, 1.2, 1.2, 1.4])
        with db_cols[0]:
            if st.button("Optimize Drag C_D", type="primary", key="btn_drag_opt_cd"):
                obs_d = pd.to_numeric(data[OBSERVED_DRAG_COL], errors="coerce")
                pred_d = pd.to_numeric(data[PREDICTED_DRAG_COL], errors="coerce")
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
                    st.session_state.get("opt_champ_c_d", cfg.CHAMP_C_D)
                )
                st.rerun()
        with db_cols[2]:
            if st.button("Reset drag constants", key="btn_reset_drag_tab_constants"):
                for key in ("drag_c_d", "drag_cax", "drag_cay", "drag_mass"):
                    st.session_state.pop(key, None)
                st.rerun()

    drag_is_default = (
        np.isclose(drag_c_d, cfg.CHAMP.C_D)
        and np.isclose(drag_cax, cfg.CHAMP.CAX)
        and np.isclose(drag_cay, cfg.CHAMP.CAY)
        and np.isclose(drag_mass, cfg.CHAMP.MASS)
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
            delta=f"{drag_stats['bias_pct']:+.1f}%"
            if np.isfinite(drag_stats["bias_pct"])
            else None,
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
    drag_plot = drag_chart_frame[["_viewer_x", OBSERVED_DRAG_COL, PREDICTED_DRAG_COL]].rename(
        columns={
            OBSERVED_DRAG_COL: "CHAMP observed-density drag",
            PREDICTED_DRAG_COL: "Our model predicted-density drag",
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
                    domain=[
                        "CHAMP observed-density drag",
                        "Our model predicted-density drag",
                    ],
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
