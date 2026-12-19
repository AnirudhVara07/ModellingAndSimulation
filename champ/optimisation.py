import numpy as np
import pandas as pd

from champ.altitude import (
    integrate_mean_altitude,
    prepare_altitude_data,
    prepare_forcing,
)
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
    CHAMP_AREA,
    CHAMP_C_D,
    CHAMP_MANEUVERS,
    CHAMP_MASS,
    DEFAULT_SEED,
    DEFAULT_SIGMA,
    DEFAULT_TAU,
    MAX_STATISTICS_PCT_ERROR,
)


def optimize_drag_parameters(
    data: pd.DataFrame,
    target: str = "c_d",
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float = CHAMP_AREA,
    mass: float = CHAMP_MASS,
    density_column: str = PREDICTED_DENSITY_COL,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed: int = DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
) -> dict:
    """Coarse-to-fine search for one constant ('c_d', 'mass', or 'area') to 5 s.f. minimizing altitude RMSE."""
    return _search(
        data,
        target,
        c_d,
        c_d_min,
        c_d_max,
        area,
        mass,
        density_column,
        tau,
        sigma,
        seed,
        maneuvers,
        progress_callback,
        cumulative=False,
    )


def optimize_cumulative_decay(
    data: pd.DataFrame,
    target: str = "c_d",
    c_d: float = CHAMP_C_D,
    c_d_min: float = 0.5,
    c_d_max: float = 6.0,
    area: float = CHAMP_AREA,
    mass: float = CHAMP_MASS,
    tau: float = DEFAULT_TAU,
    sigma: float = DEFAULT_SIGMA,
    seed: int = DEFAULT_SEED,
    maneuvers=CHAMP_MANEUVERS,
    progress_callback=None,
) -> dict:
    """Coarse-to-fine search for one constant ('c_d', 'mass', or 'area') to 5 s.f. matching cumulative decay vs CHAMP-density decay."""
    return _search(
        data,
        target,
        c_d,
        c_d_min,
        c_d_max,
        area,
        mass,
        PREDICTED_DENSITY_COL,
        tau,
        sigma,
        seed,
        maneuvers,
        progress_callback,
        cumulative=True,
    )


def _search(
    data,
    target,
    c_d,
    c_d_min,
    c_d_max,
    area,
    mass,
    density_column,
    tau,
    sigma,
    seed,
    maneuvers,
    progress_callback,
    *,
    cumulative,
):
    """Search one parameter using the original six passes of 15 candidates."""
    target_key = target.lower().strip()
    bounds_map = {
        "c_d": (float(c_d_min), float(c_d_max)),
        "mass": (450.0, 600.0),
        "area": (0.5, 1.5),
    }
    if target_key not in bounds_map:
        raise ValueError(
            f"Unsupported optimization target: {target!r}. Use 'c_d', 'mass', or 'area'."
        )

    prepared = normalize_columns(data)
    density_col = friendly_column_name(density_column)
    if cumulative:
        for col in (TIME_COL, ALTITUDE_COL, PREDICTED_DENSITY_COL, OBSERVED_DENSITY_COL):
            if col not in prepared:
                raise ValueError(
                    f"Missing required column for cumulative decay optimization: {col}"
                )
        valid = prepare_altitude_data(prepared, density_col, OBSERVED_DENSITY_COL)
    else:
        if density_col not in prepared and OBSERVED_DENSITY_COL in prepared:
            density_col = OBSERVED_DENSITY_COL
        valid = prepare_altitude_data(prepared, density_col)
    if len(valid) < 2:
        raise ValueError("Need at least two distinct timestamps to optimize.")

    if cumulative:
        observed = prepare_forcing(valid, OBSERVED_DENSITY_COL, tau, sigma, seed, maneuvers)
        h_ref = integrate_mean_altitude(observed, CHAMP_C_D, CHAMP_AREA, CHAMP_MASS)
        reference = h_ref - h_ref[0]
    else:
        reference = valid[ALTITUDE_COL].to_numpy(dtype=float)

    # Each seeded candidate sees exactly the same noise and burn schedule.
    forcing = (
        prepare_forcing(valid, density_col, tau, sigma, seed, maneuvers)
        if seed is not None
        else None
    )

    def residuals(cd, area, mass):
        inputs = forcing or prepare_forcing(valid, density_col, tau, sigma, seed, maneuvers)
        heights = integrate_mean_altitude(inputs, cd, area, mass)
        if cumulative:
            heights = heights - heights[0]
        return heights - reference

    baseline_rmse_m = float(np.sqrt(np.mean(residuals(c_d, area, mass) ** 2)))
    n_passes = 6
    points_per_pass = 15
    total = n_passes * points_per_pass
    low, high = bounds_map[target_key]
    bound_low, bound_high = low, high
    seen: dict[float, dict] = {}
    step = 0

    for _ in range(n_passes):
        candidates = np.linspace(low, high, points_per_pass)
        pass_best_val = float(candidates[0])
        pass_best_rmse = float("inf")
        span = high - low

        for raw_val in candidates:
            val = float(f"{float(raw_val):.5g}")
            if val in seen:
                rmse_m = seen[val]["rmse_m"]
            else:
                cur_cd = val if target_key == "c_d" else float(c_d)
                cur_area = val if target_key == "area" else float(area)
                cur_mass = val if target_key == "mass" else float(mass)
                diff = residuals(cur_cd, cur_area, cur_mass)
                rmse_m = float(np.sqrt(np.mean(diff**2)))
                mae_m = float(np.mean(np.abs(diff)))
                seen[val] = {
                    "CHAMP_C_D": cur_cd,
                    "CHAMP_AREA": cur_area,
                    "CHAMP_MASS": cur_mass,
                    **({} if cumulative else {"C_D_x_Area": float(f"{cur_cd * cur_area:.5g}")}),
                    "rmse_m": rmse_m,
                    "mae_m": mae_m,
                }
            if rmse_m < pass_best_rmse:
                pass_best_rmse = rmse_m
                pass_best_val = val
            step += 1
            if progress_callback is not None:
                progress_callback(step, total)

        half_width = max(span / (points_per_pass - 1) * 1.5, 1e-5)
        low = max(bound_low, pass_best_val - half_width)
        high = min(bound_high, pass_best_val + half_width)

    results = (
        pd.DataFrame(list(seen.values()))
        .sort_values("rmse_m", ascending=True)
        .reset_index(drop=True)
    )
    best = results.iloc[0]
    best_c_d = float(f"{float(best['CHAMP_C_D']):.5g}")
    best_area = float(f"{float(best['CHAMP_AREA']):.5g}")
    best_mass = float(f"{float(best['CHAMP_MASS']):.5g}")
    best_value = {"c_d": best_c_d, "area": best_area, "mass": best_mass}[target_key]
    return {
        "target": target_key,
        "best_value": best_value,
        "best_c_d": best_c_d,
        "best_area": best_area,
        "best_mass": best_mass,
        **(
            {}
            if cumulative
            else {"fixed_area": best_area, "best_product": float(f"{best_c_d * best_area:.5g}")}
        ),
        "best_rmse_m": float(best["rmse_m"]),
        "best_mae_m": float(best["mae_m"]),
        "baseline_rmse_m": baseline_rmse_m,
        "results": results,
    }


def apply_density_constants(frame: pd.DataFrame, scale: float, offset: float) -> pd.DataFrame:
    """Apply scale and bias offset to predicted density and recompute density error columns."""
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
