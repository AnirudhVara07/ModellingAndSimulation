"""Parameter optimisation helpers for density, drag and orbital altitude decay."""

import numpy as np
import pandas as pd

from champ.altitude import integrate_mean_altitude, prepare_altitude_data, prepare_forcing
from champ.columns import (
    ALTITUDE_COL,
    ERROR_COL,
    OBSERVED_DENSITY_COL,
    PERCENTAGE_ERROR_COL,
    PREDICTED_DENSITY_COL,
    TIME_COL,
    friendly_column_name,
    normalize_columns,
)
from champ.config import (
    CHAMP_C_D,
    CHAMP_CX,
    CHAMP_CY,
    CHAMP_MANEUVERS,
    CHAMP_MASS,
    DEFAULT_SEED,
    DEFAULT_SIGMA,
    DEFAULT_TAU,
    MAX_STATISTICS_PCT_ERROR,
)


def _coarse_to_fine_search(
    evaluate_fn,
    low: float,
    high: float,
    n_passes: int = 6,
    points_per_pass: int = 15,
    progress_callback=None,
    step_offset: int = 0,
    total_steps: int | None = None,
) -> tuple[float, float, dict[float, dict]]:
    """Shared 6-pass x 15-point coarse-to-fine 1D search rounded to 5 significant figures."""
    bound_low, bound_high = float(low), float(high)
    total = total_steps if total_steps is not None else n_passes * points_per_pass
    step = step_offset
    seen: dict[float, dict] = {}
    best_val = float(f"{bound_low:.5g}")
    best_rmse = float("inf")

    for _ in range(n_passes):
        candidates = np.linspace(low, high, points_per_pass)
        pass_best_val = float(candidates[0])
        pass_best_rmse = float("inf")
        span = high - low

        for raw_val in candidates:
            val = float(f"{float(raw_val):.5g}")
            if val not in seen:
                seen[val] = evaluate_fn(val)
            rmse_m = seen[val]["rmse_m"]
            if rmse_m < pass_best_rmse:
                pass_best_rmse = rmse_m
                pass_best_val = val
            if rmse_m < best_rmse:
                best_rmse = rmse_m
                best_val = val
            step += 1
            if progress_callback is not None:
                progress_callback(min(step, total), total)

        half_width = max(span / (points_per_pass - 1) * 1.5, 1e-5)
        low = max(bound_low, pass_best_val - half_width)
        high = min(bound_high, pass_best_val + half_width)

    return best_val, best_rmse, seen


def optimize_drag_parameters(
    data: pd.DataFrame,
    target: str = "c_d",
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float | None = None,
    mass: float = CHAMP_MASS,
    density_column: str = PREDICTED_DENSITY_COL,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed=DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
    *,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
) -> dict:
    """Optimise one constant ('c_d', 'mass', or 'area'/'cx') minimizing altitude RMSE."""
    return _search(
        data, target, c_d, c_d_min, c_d_max,
        float(area if area is not None else cx), float(cy), mass,
        density_column, tau, sigma, seed, maneuvers, progress_callback,
        cumulative=False,
    )


def optimize_cumulative_decay(
    data: pd.DataFrame,
    target: str = "c_d",
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float | None = None,
    mass: float = CHAMP_MASS,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed=DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
    *,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
) -> dict:
    """Optimise one constant ('c_d', 'mass', or 'area'/'cx') matching cumulative decay vs CHAMP-density decay."""
    return _search(
        data, target, c_d, c_d_min, c_d_max,
        float(area if area is not None else cx), float(cy), mass,
        PREDICTED_DENSITY_COL, tau, sigma, seed, maneuvers, progress_callback,
        cumulative=True,
    )


def _search(
    data: pd.DataFrame,
    target: str,
    c_d: float,
    c_d_min: float,
    c_d_max: float,
    cx: float,
    cy: float,
    mass: float,
    density_column: str,
    tau: float,
    sigma: float,
    seed,
    maneuvers,
    progress_callback,
    *,
    cumulative: bool,
) -> dict:
    target_key = target.lower().strip()
    if target_key == "cx":
        target_key = "area"
    bounds_map = {"c_d": (float(c_d_min), float(c_d_max)), "mass": (450.0, 600.0), "area": (0.5, 1.5)}
    if target_key not in bounds_map:
        raise ValueError(f"Unsupported optimization target: {target!r}. Use 'c_d', 'mass', or 'area'.")

    prepared = normalize_columns(data)
    density_col = friendly_column_name(density_column)
    if cumulative:
        for col in (TIME_COL, ALTITUDE_COL, PREDICTED_DENSITY_COL, OBSERVED_DENSITY_COL):
            if col not in prepared:
                raise ValueError(f"Missing required column for cumulative decay optimization: {col}")
        valid = prepare_altitude_data(prepared, density_col, OBSERVED_DENSITY_COL)
    else:
        if density_col not in prepared and OBSERVED_DENSITY_COL in prepared:
            density_col = OBSERVED_DENSITY_COL
        valid = prepare_altitude_data(prepared, density_col)
    if len(valid) < 2:
        raise ValueError("Need at least two distinct timestamps to optimize.")

    if cumulative:
        observed = prepare_forcing(valid, OBSERVED_DENSITY_COL, tau, sigma, seed, maneuvers)
        h_ref = integrate_mean_altitude(observed, CHAMP_C_D, CHAMP_CX, CHAMP_MASS, cy=CHAMP_CY)
        reference = h_ref - h_ref[0]
    else:
        reference = valid[ALTITUDE_COL].to_numpy(dtype=float)

    forcing = prepare_forcing(valid, density_col, tau, sigma, seed, maneuvers) if seed is not None else None

    def residuals(cd_val: float, cx_val: float, mass_val: float) -> np.ndarray:
        inputs = forcing or prepare_forcing(valid, density_col, tau, sigma, seed, maneuvers)
        heights = integrate_mean_altitude(inputs, cd_val, cx_val, mass_val, cy=cy)
        return (heights - heights[0] - reference) if cumulative else (heights - reference)

    baseline_rmse_m = float(np.sqrt(np.mean(residuals(c_d, cx, mass) ** 2)))

    def evaluate(val: float) -> dict:
        cur_cd = val if target_key == "c_d" else float(c_d)
        cur_cx = val if target_key == "area" else float(cx)
        cur_mass = val if target_key == "mass" else float(mass)
        diff = residuals(cur_cd, cur_cx, cur_mass)
        return {
            "CHAMP_C_D": cur_cd,
            "CHAMP_AREA": cur_cx,
            "CHAMP_MASS": cur_mass,
            **({} if cumulative else {"C_D_x_Area": float(f"{cur_cd * cur_cx:.5g}")}),
            "rmse_m": float(np.sqrt(np.mean(diff**2))),
            "mae_m": float(np.mean(np.abs(diff))),
        }

    low, high = bounds_map[target_key]
    _, _, seen = _coarse_to_fine_search(evaluate, low, high, progress_callback=progress_callback)

    results = pd.DataFrame(list(seen.values())).sort_values("rmse_m", ascending=True).reset_index(drop=True)
    best = results.iloc[0]
    best_c_d = float(f"{float(best['CHAMP_C_D']):.5g}")
    best_area = float(f"{float(best['CHAMP_AREA']):.5g}")
    best_mass = float(f"{float(best['CHAMP_MASS']):.5g}")
    return {
        "target": target_key,
        "best_value": {"c_d": best_c_d, "area": best_area, "mass": best_mass}[target_key],
        "best_c_d": best_c_d,
        "best_area": best_area,
        "best_mass": best_mass,
        **({} if cumulative else {"fixed_area": best_area, "best_product": float(f"{best_c_d * best_area:.5g}")}),
        "best_rmse_m": float(best["rmse_m"]),
        "best_mae_m": float(best["mae_m"]),
        "baseline_rmse_m": baseline_rmse_m,
        "results": results,
    }


def apply_density_constants(frame: pd.DataFrame, scale: float, offset: float) -> pd.DataFrame:
    """Apply scale and bias offset to predicted density and recompute error columns."""
    out = frame.copy()
    if PREDICTED_DENSITY_COL not in out.columns:
        return out
    pred = pd.to_numeric(out[PREDICTED_DENSITY_COL], errors="coerce") * float(scale) + float(offset)
    out[PREDICTED_DENSITY_COL] = pred
    if OBSERVED_DENSITY_COL in out.columns:
        obs = pd.to_numeric(out[OBSERVED_DENSITY_COL], errors="coerce")
        err = pred - obs
        out[ERROR_COL] = err
        out[PERCENTAGE_ERROR_COL] = (err / obs.where(obs > 0)) * 100.0
    return out


def optimize_density_constant(frame: pd.DataFrame, target: str = "scale") -> dict:
    """Optimize either density scale factor or bias offset (to 5 s.f.) minimizing RMSE vs CHAMP."""
    obs = pd.to_numeric(frame[OBSERVED_DENSITY_COL], errors="coerce")
    pred = pd.to_numeric(frame[PREDICTED_DENSITY_COL], errors="coerce")
    pct_err = ((pred - obs.where(obs > 0)) / obs.where(obs > 0)) * 100.0
    mask = obs.notna() & pred.notna() & (obs > 0) & (pct_err.abs() <= MAX_STATISTICS_PCT_ERROR)
    o = obs[mask].to_numpy(dtype=float)
    p = pred[mask].to_numpy(dtype=float)
    if o.size == 0 or np.all(p == 0):
        raise ValueError("Not enough valid density rows to optimize.")

    baseline_rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    if target == "scale":
        best_val = float(f"{float(np.dot(p, o) / np.dot(p, p)):.5g}")
        best_rmse = float(np.sqrt(np.mean((p * best_val - o) ** 2)))
    else:
        best_val = float(f"{float(np.mean(o - p)):.5g}")
        best_rmse = float(np.sqrt(np.mean((p + best_val - o) ** 2)))
    return {"target": target, "best_value": best_val, "best_rmse": best_rmse, "baseline_rmse": baseline_rmse}


def optimize_altitude_ab_segments(
    data: pd.DataFrame,
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float | None = None,
    mass: float = CHAMP_MASS,
    density_column: str = PREDICTED_DENSITY_COL,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed=DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
    *,
    cx: float = CHAMP_CX,
    cy: float = CHAMP_CY,
) -> dict:
    """Re-optimise a = C_D and b = altitude offset (m) for each section between maneuvers."""
    use_cx = float(area if area is not None else cx)
    norm = normalize_columns(data)
    density_col = friendly_column_name(density_column)
    valid = prepare_altitude_data(norm, density_col)
    if len(valid) < 2:
        raise ValueError("Need at least two valid rows to optimize sectional a & b.")

    t_min, t_max = valid[TIME_COL].iloc[0], valid[TIME_COL].iloc[-1]
    cuts = sorted(pd.Timestamp(d) for d, _ in (maneuvers or ()) if t_min < pd.Timestamp(d) < t_max)
    boundaries = [t_min, *cuts, t_max]
    n_passes, n_pts = 6, 15
    total_steps = (len(boundaries) - 1) * n_passes * n_pts

    segments: list[dict] = []
    stitched_err_sq: list[np.ndarray] = []
    baseline_err_sq: list[np.ndarray] = []

    for idx in range(len(boundaries) - 1):
        t_start, t_end = boundaries[idx], boundaries[idx + 1]
        in_seg = (valid[TIME_COL] >= t_start) & (
            valid[TIME_COL] < t_end if idx < len(boundaries) - 2 else valid[TIME_COL] <= t_end
        )
        seg_df = valid[in_seg]
        if len(seg_df) < 2:
            continue

        seg_forcing = prepare_forcing(seg_df, density_col, tau, sigma, seed, ())
        h_obs = pd.to_numeric(seg_df[ALTITUDE_COL], errors="coerce").to_numpy(dtype=float)
        h_base = integrate_mean_altitude(seg_forcing, c_d, use_cx, mass, cy=cy)
        baseline_err_sq.append((h_base - h_obs) ** 2)

        def eval_seg(a_val: float) -> dict:
            h_ode = integrate_mean_altitude(seg_forcing, a_val, use_cx, mass, cy=cy)
            b_val = float(f"{float(np.mean(h_obs - h_ode)):.5g}")
            err_sq = (h_ode + b_val - h_obs) ** 2
            return {"a": a_val, "b": b_val, "rmse_m": float(np.sqrt(np.mean(err_sq))), "err_sq": err_sq}

        best_a, best_rmse, seen = _coarse_to_fine_search(
            eval_seg,
            c_d_min,
            c_d_max,
            n_passes=n_passes,
            points_per_pass=n_pts,
            progress_callback=progress_callback,
            step_offset=idx * n_passes * n_pts,
            total_steps=total_steps,
        )
        best_entry = seen[best_a]
        stitched_err_sq.append(best_entry["err_sq"])
        segments.append(
            {
                "label": f"Section {len(segments) + 1}",
                "start": str(seg_df[TIME_COL].iloc[0]),
                "end": str(seg_df[TIME_COL].iloc[-1]),
                "c_d": best_a,
                "offset_m": best_entry["b"],
                "rmse_m": best_rmse,
                "rows": int(len(seg_df)),
            }
        )

    if not segments:
        raise ValueError("No valid maneuver sections found in the selected range.")

    return {
        "segments": segments,
        "overall_rmse_m": float(np.sqrt(np.mean(np.concatenate(stitched_err_sq)))),
        "baseline_rmse_m": float(np.sqrt(np.mean(np.concatenate(baseline_err_sq)))),
        "summary_df": pd.DataFrame(segments),
    }
