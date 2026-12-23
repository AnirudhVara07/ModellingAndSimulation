"""Standalone residual error diagnostics for CH-Therm-2018 vs CHAMP neutral density.

Usage:
    python -m champ.diagnostics
    python -m champ.diagnostics --altitude-310-470
    python -m champ.diagnostics --input outputs/density_results.csv --output-dir outputs/diagnostics
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

from champ.columns import (
    ALTITUDE_COL,
    AVERAGE_SOLAR_FLUX_COL,
    DAILY_SOLAR_FLUX_COL,
    LATITUDE_COL,
    LONGITUDE_COL,
    MERGING_ELECTRIC_FIELD_COL,
    MLT_COL,
    OBSERVED_DENSITY_COL,
    PREDICTED_DENSITY_COL,
    TIME_COL,
    normalize_columns,
)
from champ.config import (
    DEFAULT_DIAGNOSTICS,
    DEFAULT_RESULTS_CSV,
    DEFAULT_SEED,
    DENSITY_SCALE,
    MAX_STATISTICS_PCT_ERROR,
    MAX_VALID_ALTITUDE_M,
    MIN_VALID_ALTITUDE_M,
    OVERLAP_END,
    OVERLAP_START,
    PROJECT_ROOT,
)
from champ.simulation import REQUIRED_COLUMNS, filter_by_altitude_range

KNOWN_CYCLES_DAYS: list[tuple[str, float]] = [
    ("Semidiurnal UT (12 h)", 0.5),
    ("Diurnal UT (24 h)", 1.0),
    ("Solar rotation 3rd harmonic (9 d)", 9.0),
    ("Solar rotation 2nd harmonic (13.5 d)", 13.5),
    ("Solar rotation / Carrington (27 d)", 27.0),
    ("Solar rotation 2nd cycle (54 d)", 54.0),
    ("Terannual (121.75 d)", 365.25 / 3.0),
    ("CHAMP MLT 12h precession (~131 d)", 131.0),
    ("Semiannual (182.6 d)", 365.25 / 2.0),
    ("CHAMP MLT 24h precession (~262 d)", 262.0),
    ("Annual (365.25 d)", 365.25),
    ("Biennial / multi-year (~730 d)", 730.5),
]


def _mape(series: pd.Series) -> float:
    return float(np.mean(np.abs(series))) if len(series) else float("nan")


def _bin_series(series: pd.Series, n_bins: int, equal_width: bool):
    if equal_width:
        edges = np.linspace(float(series.min()), float(series.max()), n_bins + 1)
        return pd.cut(series, bins=edges, include_lowest=True)
    return pd.qcut(series, q=n_bins, duplicates="drop")


def _ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Fast OLS with intercept returning (R^2, beta)."""
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xm, ym = X[mask], y[mask]
    if len(ym) < Xm.shape[1] + 5:
        return float("nan"), np.zeros(Xm.shape[1] + 1)
    design = np.column_stack([np.ones(len(ym)), Xm])
    beta, _, _, _ = np.linalg.lstsq(design, ym, rcond=None)
    ss_tot = float(np.sum((ym - ym.mean()) ** 2))
    r2 = 1.0 - float(np.sum((ym - design @ beta) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return float(r2), beta


def load_diagnostic_frame(
    input_path: Path,
    max_abs_pct_error: float = MAX_STATISTICS_PCT_ERROR,
    restrict_altitude: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load density_results.csv and compute derived diagnostic features."""
    df = normalize_columns(pd.read_csv(input_path), density_alias=True)
    required = [*REQUIRED_COLUMNS, PREDICTED_DENSITY_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Input CSV is missing required columns: {', '.join(missing)}")

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce").dt.tz_localize(None)
    for col in required:
        if col != TIME_COL:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required).sort_values(TIME_COL).reset_index(drop=True)
    df = df[(df[OBSERVED_DENSITY_COL] > 0) & (df[PREDICTED_DENSITY_COL] > 0)].copy()

    total_before = len(df)
    alt_removed = 0
    if restrict_altitude:
        df, alt_removed, _ = filter_by_altitude_range(df, MIN_VALID_ALTITUDE_M, MAX_VALID_ALTITUDE_M, include_simulated=True)

    df["pct_err"] = (df[PREDICTED_DENSITY_COL] - df[OBSERVED_DENSITY_COL]) / df[OBSERVED_DENSITY_COL] * 100.0
    df["log_ratio"] = np.log(df[PREDICTED_DENSITY_COL] / df[OBSERVED_DENSITY_COL])
    df["obs_over_pred"] = df[OBSERVED_DENSITY_COL] / df[PREDICTED_DENSITY_COL]

    pct_mask = np.isfinite(df["pct_err"]) & (df["pct_err"].abs() <= max_abs_pct_error)
    pct_excluded = int((~pct_mask).sum())
    df = df.loc[pct_mask].copy().reset_index(drop=True)

    times = pd.DatetimeIndex(df[TIME_COL])
    df["year"] = times.year
    df["ut_hours"] = times.hour + times.minute / 60.0 + times.second / 3600.0
    df["doy"] = times.dayofyear + df["ut_hours"] / 24.0
    df["days_since_start"] = (df[TIME_COL] - df[TIME_COL].iloc[0]).dt.total_seconds() / 86400.0
    df["altitude_km"] = df[ALTITUDE_COL] / 1000.0
    df["abs_lat"] = df[LATITUDE_COL].abs()
    df["p107"] = 0.5 * (df[DAILY_SOLAR_FLUX_COL] + df[AVERAGE_SOLAR_FLUX_COL])
    df["f107_spike"] = df[DAILY_SOLAR_FLUX_COL] - df[AVERAGE_SOLAR_FLUX_COL]
    df["lst_hours"] = (df["ut_hours"] + df[LONGITUDE_COL] / 15.0) % 24.0
    df["cal_period"] = np.where(
        df[TIME_COL] < OVERLAP_START,
        "Period 1 (2002-05 to 2004-07)",
        np.where(df[TIME_COL] < OVERLAP_END, "Overlap (2004-08 to 2005-07)", "Period 2 (2005-08 to 2009-07)"),
    )

    indexed = df.set_index(TIME_COL)[MERGING_ELECTRIC_FIELD_COL]
    for hours in (3, 6, 12, 24):
        df[f"em_roll_{hours}h"] = indexed.rolling(f"{hours}h", min_periods=1).mean().to_numpy()
    df["em_delta_3h"] = df[MERGING_ELECTRIC_FIELD_COL] - df["em_roll_3h"]
    df["em_delta_6h"] = df[MERGING_ELECTRIC_FIELD_COL] - df["em_roll_6h"]

    meta = {
        "input_path": str(input_path.relative_to(PROJECT_ROOT)) if input_path.is_relative_to(PROJECT_ROOT) else str(input_path),
        "total_before_filters": total_before,
        "alt_removed": alt_removed,
        "pct_excluded": pct_excluded,
        "used_rows": len(df),
        "max_abs_pct_error": max_abs_pct_error,
        "restrict_altitude": restrict_altitude,
        "start_time": str(df[TIME_COL].min()),
        "end_time": str(df[TIME_COL].max()),
        "mean_pct_err": float(df["pct_err"].mean()),
        "median_pct_err": float(df["pct_err"].median()),
        "std_pct_err": float(df["pct_err"].std()),
        "mape": float(df["pct_err"].abs().mean()),
        "mean_log_ratio": float(df["log_ratio"].mean()),
        "std_log_ratio": float(df["log_ratio"].std()),
        "implied_scale_multiplier": float(np.exp(-df["log_ratio"].mean())),
        "underpredict_frac": float((df["pct_err"] < 0).mean() * 100.0),
    }
    return df, meta


def analyze_periods_and_years(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def _agg(group_col: str) -> pd.DataFrame:
        rows = []
        for label, grp in df.groupby(group_col, sort=True):
            mean_lr = float(grp["log_ratio"].mean())
            rows.append({
                group_col: label,
                "n": int(len(grp)),
                "mean_pct_err": float(grp["pct_err"].mean()),
                "median_pct_err": float(grp["pct_err"].median()),
                "std_pct_err": float(grp["pct_err"].std()),
                "mape": _mape(grp["pct_err"]),
                "mean_log_ratio": mean_lr,
                "implied_scale_mult": float(np.exp(-mean_lr)),
                "effective_total_scale": float(DENSITY_SCALE * np.exp(-mean_lr)),
                "mean_alt_km": float(grp["altitude_km"].mean()),
                "mean_p107": float(grp["p107"].mean()),
                "mean_em": float(grp[MERGING_ELECTRIC_FIELD_COL].mean()),
            })
        return pd.DataFrame(rows)

    return _agg("cal_period"), _agg("year")


def analyze_spectral_cycles(df: pd.DataFrame):
    y_full = df["log_ratio"].to_numpy(dtype=float)
    t_full = df["days_since_start"].to_numpy(dtype=float)

    known_rows = []
    for name, period in KNOWN_CYCLES_DAYS:
        w = 2.0 * np.pi / period
        r2, beta = _ols_r2(np.column_stack([np.cos(w * t_full), np.sin(w * t_full)]), y_full)
        known_rows.append({"cycle": name, "period_days": period, "amplitude_pct": float((np.exp(np.hypot(beta[1], beta[2])) - 1.0) * 100.0), "r2_log_residual_pct": r2 * 100.0})
    known_df = pd.DataFrame(known_rows).sort_values("r2_log_residual_pct", ascending=False)

    daily = df.set_index(TIME_COL)[["log_ratio", "pct_err"]].resample("1D").mean().dropna()
    t_daily = (daily.index - daily.index[0]).total_seconds().to_numpy(dtype=float) / 86400.0
    y_daily = daily["log_ratio"].to_numpy(dtype=float)
    periods_long = np.geomspace(3.0, 750.0, 2500)
    power_long = signal.lombscargle(t_daily, y_daily - y_daily.mean(), 2.0 * np.pi / periods_long, precenter=True, normalize=True)

    bi_hourly = df.set_index(TIME_COL)[["log_ratio"]].resample("2h").mean().dropna()
    t_sub = (bi_hourly.index - bi_hourly.index[0]).total_seconds().to_numpy(dtype=float) / 86400.0
    y_sub = bi_hourly["log_ratio"].to_numpy(dtype=float)
    periods_short = np.geomspace(0.25, 10.0, 1500)
    power_short = signal.lombscargle(t_sub, y_sub - y_sub.mean(), 2.0 * np.pi / periods_short, precenter=True, normalize=True)

    peak_idx, _ = signal.find_peaks(power_long, distance=25, prominence=0.008)
    discovered_rows = []
    for idx in peak_idx[np.argsort(power_long[peak_idx])[::-1]][:10]:
        p = float(periods_long[idx])
        w = 2.0 * np.pi / p
        r2_full, beta = _ols_r2(np.column_stack([np.cos(w * t_full), np.sin(w * t_full)]), y_full)
        nearest = next((n for n, kp in KNOWN_CYCLES_DAYS if abs(p - kp) / kp <= 0.08), "Unmatched / multi-year or beat period")
        discovered_rows.append({"period_days": p, "daily_ls_power": float(power_long[idx]), "amplitude_pct": float((np.exp(np.hypot(beta[1], beta[2])) - 1.0) * 100.0), "r2_full_pct": r2_full * 100.0, "possible_match": nearest})
    discovered_df = pd.DataFrame(discovered_rows)

    coord_specs = [
        ("Day of Year (DOY)", df["doy"].to_numpy(), 365.25, 4),
        ("Magnetic Local Time (MLT)", df[MLT_COL].to_numpy(), 24.0, 4),
        ("Local Solar Time (LST)", df["lst_hours"].to_numpy(), 24.0, 4),
        ("Universal Time (UT)", df["ut_hours"].to_numpy(), 24.0, 4),
        ("Geographic Latitude", df[LATITUDE_COL].to_numpy(), 180.0, 6),
        ("Geographic Longitude", df[LONGITUDE_COL].to_numpy(), 360.0, 4),
    ]
    harmonic_rows = []
    for label, vals, period, max_k in coord_specs:
        cols, k_r2s = [], {}
        for k in range(1, max_k + 1):
            ang = 2.0 * np.pi * k * vals / period
            Xk = np.column_stack([np.cos(ang), np.sin(ang)])
            r2_k, beta_k = _ols_r2(Xk, y_full)
            k_r2s[k] = (r2_k * 100.0, float((np.exp(np.hypot(beta_k[1], beta_k[2])) - 1.0) * 100.0))
            cols.append(Xk)
        r2_all, _ = _ols_r2(np.hstack(cols), y_full)
        dom_k = max(k_r2s, key=lambda kk: k_r2s[kk][0])
        harmonic_rows.append({"coordinate": label, "period": period, "harmonics_tested": max_k, "total_r2_pct": r2_all * 100.0, "dominant_harmonic": f"k={dom_k} (period={period / dom_k:.2f})", "dominant_amp_pct": k_r2s[dom_k][1], "dominant_r2_pct": k_r2s[dom_k][0]})

    spectra = {"periods_long": periods_long, "power_long": power_long, "periods_short": periods_short, "power_short": power_short, "daily_dates": daily.index.to_numpy(), "daily_pct_err": daily["pct_err"].to_numpy(dtype=float), "daily_log_ratio": y_daily, "daily_t": t_daily}
    return known_df, discovered_df, spectra, pd.DataFrame(harmonic_rows).sort_values("total_r2_pct", ascending=False)


def analyze_single_factors(df: pd.DataFrame):
    equal_width_cols = {LATITUDE_COL, "abs_lat", MLT_COL, LONGITUDE_COL, "doy", "days_since_start"}
    specs = [
        ("Altitude (km)", "altitude_km", 12), ("Solar flux P10.7 (sfu)", "p107", 12),
        ("Daily F10.7 (sfu)", DAILY_SOLAR_FLUX_COL, 12), ("81-day avg F10.7 (sfu)", AVERAGE_SOLAR_FLUX_COL, 12),
        ("Short-term F10.7 spike (daily - 81d)", "f107_spike", 12), ("Merging electric field Em (mV/m)", MERGING_ELECTRIC_FIELD_COL, 12),
        ("Em 6h rolling mean (mV/m)", "em_roll_6h", 12), ("Em 12h rolling mean (mV/m)", "em_roll_12h", 12),
        ("Em change vs 6h mean (onset/recovery)", "em_delta_6h", 12), ("Geographic Latitude (deg)", LATITUDE_COL, 12),
        ("Absolute Latitude |lat| (deg)", "abs_lat", 10), ("Magnetic Local Time (h)", MLT_COL, 12),
        ("Geographic Longitude (deg)", LONGITUDE_COL, 12), ("Day of Year (DOY)", "doy", 12),
        ("Mission Time (days)", "days_since_start", 14),
    ]
    y, y_pct = df["log_ratio"].to_numpy(dtype=float), df["pct_err"].to_numpy(dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    rows, profiles = [], {}
    for label, col, n_bins in specs:
        x = df[col].to_numpy(dtype=float)
        bin_cat = _bin_series(df[col], n_bins, col in equal_width_cols)
        prof = df.groupby(bin_cat, observed=True).agg(
            n=("pct_err", "size"), x_mid=(col, "median"), mean_pct=("pct_err", "mean"),
            median_pct=("pct_err", "median"), q25_pct=("pct_err", lambda s: float(np.percentile(s, 25))),
            q75_pct=("pct_err", lambda s: float(np.percentile(s, 75))), mape=("pct_err", _mape), mean_log=("log_ratio", "mean"),
        ).reset_index(drop=True)
        profiles[label] = prof
        bin_means = df.groupby(bin_cat, observed=True)["log_ratio"].transform("mean").to_numpy()
        eta2_pct = (1.0 - float(np.sum((y - bin_means) ** 2)) / ss_tot) * 100.0 if ss_tot > 0 else float("nan")
        rows.append({
            "factor": label, "column": col, "pearson_r_log": float(stats.pearsonr(x, y)[0]),
            "spearman_rho_log": float(stats.spearmanr(x, y)[0]), "nonlinear_r2_pct": eta2_pct,
            "binned_bias_swing_pct": float(prof["mean_pct"].max() - prof["mean_pct"].min()),
            "min_bin_mean_pct": float(prof["mean_pct"].min()), "max_bin_mean_pct": float(prof["mean_pct"].max()),
            "max_bin_mape": float(prof["mape"].max()), "pearson_r_pct": float(stats.pearsonr(x, y_pct)[0]),
        })
    return pd.DataFrame(rows).sort_values("nonlinear_r2_pct", ascending=False), profiles


def analyze_geomagnetic_and_lags(df: pd.DataFrame):
    em_cat = pd.cut(
        df[MERGING_ELECTRIC_FIELD_COL],
        bins=[-np.inf, 0.5, 1.0, 2.0, 3.5, 6.0, 10.0, np.inf],
        labels=["Very Quiet (<0.5)", "Quiet (0.5-1.0)", "Moderate (1.0-2.0)", "Unsettled (2.0-3.5)", "Active (3.5-6.0)", "Storm (6.0-10.0)", "Severe Storm (>10)"],
    )
    regime_df = df.groupby(em_cat, observed=False).agg(
        n=("pct_err", "size"), mean_em=(MERGING_ELECTRIC_FIELD_COL, "mean"), mean_pct_err=("pct_err", "mean"),
        median_pct_err=("pct_err", "median"), std_pct_err=("pct_err", "std"), mape=("pct_err", _mape), mean_log_ratio=("log_ratio", "mean"),
    ).reset_index().rename(columns={MERGING_ELECTRIC_FIELD_COL: "regime"})

    grid = df.set_index(TIME_COL)[[MERGING_ELECTRIC_FIELD_COL, "log_ratio"]].resample("30min").mean()
    em_s, lr_s = grid[MERGING_ELECTRIC_FIELD_COL], grid["log_ratio"]
    lag_rows = []
    for lag_steps in range(-24, 97, 2):
        valid = pd.concat([em_s.shift(lag_steps), lr_s], axis=1).dropna()
        r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1])) if len(valid) > 100 else np.nan
        dist = valid[valid.iloc[:, 0] > 2.5]
        r_dist = float(dist.iloc[:, 0].corr(dist.iloc[:, 1])) if len(dist) > 50 else np.nan
        lag_rows.append({"lag_hours": lag_steps * 0.5, "corr_em_vs_log_ratio": r, "corr_disturbed_em_gt_2p5": r_dist})

    elevated = df[(df[MERGING_ELECTRIC_FIELD_COL] >= 2.5) | (df["em_roll_12h"] >= 2.5)].copy()
    elevated["storm_phase"] = np.where(
        elevated["em_delta_6h"] > 0.75, "Onset / Rising Em (Em > 6h mean + 0.75)",
        np.where(elevated["em_delta_6h"] < -0.75, "Recovery / Falling Em (Em < 6h mean - 0.75)", "Sustained / Peak (|Em - 6h mean| <= 0.75)"),
    )
    phase_df = elevated.groupby("storm_phase").agg(
        n=("pct_err", "size"), mean_em=(MERGING_ELECTRIC_FIELD_COL, "mean"), mean_em_6h=("em_roll_6h", "mean"),
        mean_pct_err=("pct_err", "mean"), median_pct_err=("pct_err", "median"), mape=("pct_err", _mape),
    ).reset_index()
    return regime_df, pd.DataFrame(lag_rows), phase_df


def analyze_interactions(df: pd.DataFrame):
    pair_specs = [
        ("Latitude x Day of Year (Hemisphere Season)", LATITUDE_COL, "doy", 10, 12, True, True),
        ("Altitude x Solar Flux P10.7 (Variable Scale Height)", "altitude_km", "p107", 8, 8, False, False),
        ("|Latitude| x Em (Auroral Heating Profile)", "abs_lat", MERGING_ELECTRIC_FIELD_COL, 8, 8, True, False),
        ("MLT x Latitude (Diurnal-Latitudinal Bulge)", MLT_COL, LATITUDE_COL, 12, 10, True, True),
        ("MLT x Solar Flux P10.7 (Diurnal Amplitude)", MLT_COL, "p107", 12, 8, True, False),
        ("Day of Year x Solar Flux P10.7 (Semiannual Scaling)", "doy", "p107", 12, 8, True, False),
        ("Altitude x Em (Storm Scale Height)", "altitude_km", MERGING_ELECTRIC_FIELD_COL, 8, 8, False, False),
        ("Mission Time x Altitude (Period Drift)", "days_since_start", "altitude_km", 10, 8, True, False),
        ("MLT x Day of Year (Seasonal Local Time)", MLT_COL, "doy", 12, 12, True, True),
        ("Em x Em 6h Rolling Mean (Storm Memory)", MERGING_ELECTRIC_FIELD_COL, "em_roll_6h", 8, 8, False, False),
    ]
    y = df["log_ratio"].to_numpy(dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    rows, grids = [], {}
    for name, c1, c2, n1, n2, eq1, eq2 in pair_specs:
        b1, b2 = _bin_series(df[c1], n1, eq1), _bin_series(df[c2], n2, eq2)
        d1, d2 = pd.get_dummies(b1, drop_first=True, dtype=float).to_numpy(), pd.get_dummies(b2, drop_first=True, dtype=float).to_numpy()
        r2_add, _ = _ols_r2(np.hstack([d1, d2]), y)
        cell_means = df.groupby([b1, b2], observed=True)["log_ratio"].transform("mean").to_numpy()
        r2_2d = 1.0 - float(np.sum((y - cell_means) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
        pivot = df.pivot_table(index=b1, columns=b2, values="pct_err", aggfunc="mean", observed=False)
        counts = df.pivot_table(index=b1, columns=b2, values="pct_err", aggfunc="size", observed=False)
        pivot = pivot.where(counts >= 25)
        grids[name] = pivot
        rows.append({"interaction": name, "r2_additive_pct": r2_add * 100.0, "r2_joint_2d_pct": r2_2d * 100.0, "pure_interaction_gain_pct": max(0.0, r2_2d - r2_add) * 100.0, "grid_bias_swing_pct": float(np.nanmax(pivot.to_numpy()) - np.nanmin(pivot.to_numpy()))})
    return pd.DataFrame(rows).sort_values("pure_interaction_gain_pct", ascending=False), grids


def analyze_worst_episodes(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    daily = df.set_index(TIME_COL).resample("1D").agg(
        n=("pct_err", "size"), mean_pct_err=("pct_err", "mean"), mape=("pct_err", _mape),
        mean_em=(MERGING_ELECTRIC_FIELD_COL, "mean"), max_em=(MERGING_ELECTRIC_FIELD_COL, "max"),
        mean_p107=("p107", "mean"), mean_f107_spike=("f107_spike", "mean"), mean_alt_km=("altitude_km", "mean"),
    ).dropna(subset=["mape"])
    daily = daily[daily["n"] >= 16].copy()
    flagged = daily[daily["mape"] >= float(daily["mape"].quantile(0.95))].copy()
    if flagged.empty:
        return pd.DataFrame()
    flagged["episode_id"] = (flagged.index.to_series().diff().dt.days.fillna(1) > 3).cumsum()
    episodes = []
    for _, grp in flagged.groupby("episode_id"):
        mean_em, max_em, mean_p107, mean_err = float(grp["mean_em"].mean()), float(grp["max_em"].max()), float(grp["mean_p107"].mean()), float(grp["mean_pct_err"].mean())
        tags = []
        if max_em >= 6.0 or mean_em >= 3.0:
            tags.append("Geomagnetic storm")
        if mean_p107 <= 75.0:
            tags.append("Deep solar minimum")
        elif mean_p107 >= 160.0:
            tags.append("High solar activity")
        if abs(float(grp["mean_f107_spike"].mean())) >= 25.0:
            tags.append("Sharp F10.7 spike/drop")
        episodes.append({
            "start_date": grp.index.min().strftime("%Y-%m-%d"), "end_date": grp.index.max().strftime("%Y-%m-%d"),
            "days": int(len(grp)), "peak_daily_mape": float(grp["mape"].max()), "mean_pct_err": mean_err,
            "direction": "Overpredict" if mean_err > 0 else "Underpredict", "max_em": max_em, "mean_em": mean_em,
            "mean_p107": mean_p107, "mean_alt_km": float(grp["mean_alt_km"].mean()),
            "likely_regime": "; ".join(tags) or "Quiet/moderate seasonal or calibration anomaly",
        })
    return pd.DataFrame(episodes).sort_values("peak_daily_mape", ascending=False).head(top_n).reset_index(drop=True)


def _fit_hgb(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray):
    model = HistGradientBoostingRegressor(max_iter=250, max_depth=7, learning_rate=0.06, min_samples_leaf=40, random_state=DEFAULT_SEED)
    model.fit(X_tr, y_tr)
    return model, model.predict(X_te)


def analyze_explainable_variance(df: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    feat_cols = [
        ("Altitude (km)", "altitude_km"), ("Solar flux P10.7", "p107"), ("F10.7 short-term spike", "f107_spike"),
        ("Merging E-field Em", MERGING_ELECTRIC_FIELD_COL), ("Em 6h rolling mean", "em_roll_6h"),
        ("Em 24h rolling mean", "em_roll_24h"), ("Em change (onset/recovery)", "em_delta_6h"),
        ("Latitude", LATITUDE_COL), ("Longitude", LONGITUDE_COL), ("Magnetic Local Time", MLT_COL),
        ("Day of Year", "doy"), ("Universal Time", "ut_hours"), ("Mission Time (trend/drift)", "days_since_start"),
    ]
    X, y = df[[c for _, c in feat_cols]].to_numpy(dtype=float), df["log_ratio"].to_numpy(dtype=float)
    block_ids = (df["days_since_start"].to_numpy() // 15.0).astype(int)
    test_mask = (block_ids % 5) == 0
    train_mask = ~test_mask

    model_full, pred_full = _fit_hgb(X[train_mask], y[train_mask], X[test_mask])
    _, pred_phys = _fit_hgb(X[train_mask, :-1], y[train_mask], X[test_mask, :-1])

    obs_te = df.loc[test_mask, OBSERVED_DENSITY_COL].to_numpy(dtype=float)
    orig_te = df.loc[test_mask, PREDICTED_DENSITY_COL].to_numpy(dtype=float)
    perm = permutation_importance(model_full, X[test_mask], y[test_mask], n_repeats=5, random_state=DEFAULT_SEED, scoring="r2")
    imp_df = pd.DataFrame({"feature": [l for l, _ in feat_cols], "importance_r2_drop_pct": perm.importances_mean * 100.0, "std_pct": perm.importances_std * 100.0}).sort_values("importance_r2_drop_pct", ascending=False).reset_index(drop=True)
    metrics = {
        "r2_full_blocked_pct": float(r2_score(y[test_mask], pred_full)) * 100.0,
        "r2_physics_only_blocked_pct": float(r2_score(y[test_mask], pred_phys)) * 100.0,
        "orig_test_mape": float(np.mean(np.abs((orig_te - obs_te) / obs_te) * 100.0)),
        "after_physics_correction_mape": float(np.mean(np.abs((orig_te * np.exp(-pred_phys) - obs_te) / obs_te) * 100.0)),
        "after_full_correction_mape": float(np.mean(np.abs((orig_te * np.exp(-pred_full) - obs_te) / obs_te) * 100.0)),
    }
    return metrics, imp_df


def _format_interval_labels(index_vals: pd.Index) -> list[str]:
    return [f"{i.left:.1f}..{i.right:.1f}" if hasattr(i, "left") else str(i) for i in index_vals]


def save_diagnostic_plots(output_dir: Path, period_df, spectra, discovered_df, binned_profiles, regime_df, lag_df, phase_df, inter_df, inter_grids, ml_metrics, imp_df) -> list[Path]:
    """Generate and save 5 publication-quality diagnostic figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9.5})
    saved: list[Path] = []

    # 1. Spectral cycles
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)
    for ax, periods, power, color, marks, title in (
        (axes[0], spectra["periods_long"], spectra["power_long"], "#1f77b4", [("9d", 9.0), ("13.5d", 13.5), ("27d", 27.0), ("131d", 131.0), ("182.6d", 182.625), ("365.25d", 365.25)], "A. Long-Term Residual Periodogram (3 to 750 Days)"),
        (axes[1], spectra["periods_short"], spectra["power_short"], "#2ca02c", [("12h", 0.5), ("24h", 1.0), ("9d", 9.0)], "B. Short-Term Residual Periodogram (6 Hours to 10 Days)"),
    ):
        ax.semilogx(periods, power, color=color, lw=1.3)
        ymax = float(np.max(power)) * 1.15
        for lbl, p in marks:
            ax.axvline(p, color="#d62728", ls="--", lw=0.9, alpha=0.65)
            ax.text(p * 1.03, ymax * 0.88, lbl, color="#a01c1c", fontsize=8, va="top")
        ax.set(ylim=(0, ymax), xlabel="Period (days, log scale)", ylabel="Normalized Lomb-Scargle Power", title=title)

    dates = pd.to_datetime(spectra["daily_dates"])
    daily_pct = pd.Series(spectra["daily_pct_err"], index=dates)
    axes[2].plot(dates, daily_pct, color="#bbbbbb", lw=0.6, alpha=0.7, label="Daily mean % error")
    axes[2].plot(dates, daily_pct.rolling(27, center=True, min_periods=10).mean(), color="#1f77b4", lw=1.8, label="27-day rolling mean")
    if not discovered_df.empty:
        top_p = discovered_df["period_days"].head(3).tolist()
        t_d = spectra["daily_t"]
        X_sin = np.column_stack([fn(2.0 * np.pi / p * t_d) for p in top_p for fn in (np.cos, np.sin)])
        r2_sin, beta_sin = _ols_r2(X_sin, spectra["daily_pct_err"])
        axes[2].plot(dates, np.column_stack([np.ones(len(t_d)), X_sin]) @ beta_sin, color="#d62728", lw=1.7, ls="--", label=f"Top 3 sinusoids (R²={r2_sin * 100:.1f}%)")
    axes[2].axhline(0, color="black", lw=0.9, ls=":")
    axes[2].set(ylabel="Percentage Error (%)", xlabel="Date", title="C. Daily Percentage Error vs Top Discovered Sinusoidal Cycles")
    axes[2].legend(loc="upper right", fontsize=8.5)
    p1 = output_dir / "01_spectral_cycles.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Single-factor residuals
    plot_factors = ["Altitude (km)", "Solar flux P10.7 (sfu)", "Short-term F10.7 spike (daily - 81d)", "Merging electric field Em (mV/m)", "Em 6h rolling mean (mV/m)", "Geographic Latitude (deg)", "Magnetic Local Time (h)", "Day of Year (DOY)", "Mission Time (days)"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    for ax, label in zip(axes.flat, plot_factors):
        prof = binned_profiles[label]
        ax.fill_between(prof["x_mid"], prof["q25_pct"], prof["q75_pct"], color="#9ecae1", alpha=0.45, label="IQR (25-75%)")
        ax.plot(prof["x_mid"], prof["mean_pct"], "o-", color="#08519c", lw=1.7, ms=4, label="Mean % err")
        ax.plot(prof["x_mid"], prof["median_pct"], "s--", color="#d62728", lw=1.1, ms=3, label="Median % err")
        ax.axhline(0, color="black", lw=0.9, ls=":")
        ax.set(title=label, ylabel="Pct Error (%)")
    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle("Single-Factor Residual Diagnostics", fontsize=12.5, fontweight="bold")
    p2 = output_dir / "02_factor_residuals.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. 2D interaction heatmaps
    heatmap_keys = ["Latitude x Day of Year (Hemisphere Season)", "Altitude x Solar Flux P10.7 (Variable Scale Height)", "|Latitude| x Em (Auroral Heating Profile)", "MLT x Latitude (Diurnal-Latitudinal Bulge)"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for ax, key in zip(axes.flat, heatmap_keys):
        piv = inter_grids[key]
        vals = piv.to_numpy(dtype=float)
        vmax = max(15.0, min(float(np.nanpercentile(np.abs(vals), 98)) if np.any(np.isfinite(vals)) else 30.0, 60.0))
        im = ax.imshow(vals, aspect="auto", origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(_format_interval_labels(piv.columns), rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(_format_interval_labels(piv.index), fontsize=7.5)
        ax.set_title(key, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85).set_label("Mean % Error (+ over / - under)")
    fig.suptitle("Missing 2D Physical Couplings", fontsize=12.5, fontweight="bold")
    p3 = output_dir / "03_interactions_heatmaps.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Geomagnetic regimes, lag, phase, periods
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    x_pos = np.arange(len(regime_df))
    axes[0, 0].bar(x_pos, regime_df["mean_pct_err"], color=["#2b8cbe" if v < 0 else "#e34a33" for v in regime_df["mean_pct_err"]], alpha=0.85, label="Mean % error")
    axes[0, 0].plot(x_pos, regime_df["mape"], "ko-", lw=1.5, label="MAPE (%)")
    axes[0, 0].axhline(0, color="black", lw=0.9)
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(regime_df["regime"], rotation=30, ha="right", fontsize=8)
    axes[0, 0].set(ylabel="Percentage Error / MAPE (%)", title="A. Error by Geomagnetic Activity Regime (Em)")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(lag_df["lag_hours"], lag_df["corr_em_vs_log_ratio"], color="#1f77b4", lw=1.8, label="All data")
    axes[0, 1].plot(lag_df["lag_hours"], lag_df["corr_disturbed_em_gt_2p5"], color="#d62728", lw=1.5, ls="--", label="Disturbed only (Em > 2.5)")
    axes[0, 1].axvline(0, color="black", lw=0.9, ls=":")
    axes[0, 1].axhline(0, color="black", lw=0.9, ls=":")
    axes[0, 1].set(xlabel="Lag (hours)", ylabel="r(Em(t-lag), ln(pred/obs))", title="B. Thermospheric Heating Delay / Lag Signature")
    axes[0, 1].legend(fontsize=8)

    for ax, frame, col, title in (
        (axes[1, 0], phase_df, "storm_phase", "C. Storm Onset vs Peak vs Recovery"),
        (axes[1, 1], period_df, "cal_period", "D. Error Across Calibration Periods"),
    ):
        xp = np.arange(len(frame))
        ax.bar(xp - 0.18, frame["mean_pct_err"], width=0.35, color="#3182bd", label="Mean % error")
        ax.bar(xp + 0.18, frame["mape"], width=0.35, color="#fd8d3c", label="MAPE (%)")
        ax.axhline(0, color="black", lw=0.9)
        ax.set_xticks(xp)
        ax.set_xticklabels(frame[col], rotation=18, ha="right", fontsize=8)
        ax.set(ylabel="Percentage (%)", title=title)
        ax.legend(fontsize=8)
    p4 = output_dir / "04_geomagnetic_and_periods.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Root-cause attribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    top_inter = inter_df.head(8).iloc[::-1]
    axes[0].barh(top_inter["interaction"], top_inter["pure_interaction_gain_pct"], color="#756bb1")
    axes[0].set(xlabel="Additional Log-Residual Variance Explained (%)", title="A. Strongest Missing 2D Physical Couplings")
    top_imp = imp_df.iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance_r2_drop_pct"], xerr=top_imp["std_pct"], color="#2ca25f", alpha=0.88)
    axes[1].set(xlabel="Held-Out R² Drop (%)", title=f"B. Top Drivers (R²={ml_metrics['r2_full_blocked_pct']:.1f}%, Physics-Only={ml_metrics['r2_physics_only_blocked_pct']:.1f}%)")
    p5 = output_dir / "05_root_cause_attribution.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)
    return saved


def _df_to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if df.empty:
        return "_No rows._"
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        cells = ["" if pd.isna(v) else format(float(v), floatfmt) if isinstance(v, (float, np.floating)) else f"{int(v)}" if isinstance(v, (int, np.integer)) else str(v).replace("|", "\\|") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_markdown_report(meta, period_df, year_df, known_cycles_df, discovered_df, harmonics_df, factor_df, regime_df, lag_df, phase_df, inter_df, episodes_df, ml_metrics, imp_df) -> str:
    best_all = lag_df.loc[lag_df["corr_em_vs_log_ratio"].abs().idxmax()]
    best_dist = lag_df.loc[lag_df["corr_disturbed_em_gt_2p5"].abs().idxmax()]
    return "\n".join([
        "# Residual Error Diagnostics Report (CH-Therm-2018 vs CHAMP)", "",
        "## 1. Dataset & Baseline Summary",
        f"- **Input file**: `{meta['input_path']}`",
        f"- **Time span**: `{meta['start_time']}` to `{meta['end_time']}`",
        f"- **Rows analyzed**: `{meta['used_rows']:,}` (MAPE `{meta['mape']:.2f}%`, mean `{meta['mean_pct_err']:+.2f}%`, implied scale `{meta['implied_scale_multiplier']:.4f}`)", "",
        "## 2. Calibration Period & Year Breakdown", _df_to_markdown(period_df), "", _df_to_markdown(year_df), "",
        "## 3. Missing Cycles & Harmonics", _df_to_markdown(discovered_df), "", _df_to_markdown(known_cycles_df), "", _df_to_markdown(harmonics_df), "",
        "## 4. Single-Factor Residual Drivers", _df_to_markdown(factor_df), "",
        "## 5. Geomagnetic Regimes & Lag",
        f"- Peak lag (all): `{best_all['lag_hours']:+.1f} h` (`r = {best_all['corr_em_vs_log_ratio']:+.3f}`); disturbed: `{best_dist['lag_hours']:+.1f} h` (`r = {best_dist['corr_disturbed_em_gt_2p5']:+.3f}`)", "",
        _df_to_markdown(regime_df), "", _df_to_markdown(phase_df), "",
        "## 6. Missing 2D Physical Couplings", _df_to_markdown(inter_df), "",
        "## 7. Worst Multi-Day Error Episodes", _df_to_markdown(episodes_df, floatfmt=".2f"), "",
        "## 8. Explainable Variance (Held-Out Blocks)",
        f"- Full R²: `{ml_metrics['r2_full_blocked_pct']:.1f}%` | Physics-only R²: `{ml_metrics['r2_physics_only_blocked_pct']:.1f}%`",
        f"- Test MAPE: `{ml_metrics['orig_test_mape']:.2f}%` -> `{ml_metrics['after_physics_correction_mape']:.2f}%` (physics) -> `{ml_metrics['after_full_correction_mape']:.2f}%` (full)", "",
        _df_to_markdown(imp_df), "",
    ])


def print_console_summary(
    meta,
    period_df,
    discovered_df,
    harmonics_df,
    factor_df,
    regime_df,
    lag_df,
    inter_df,
    episodes_df,
    ml_metrics,
    imp_df,
    output_dir: Path,
    saved_plots: list[Path],
) -> None:
    """Print the full 8-section residual diagnostics summary to stdout."""
    sep = "=" * 78
    print(sep)
    print("CH-THERM-2018 RESIDUAL ERROR DIAGNOSTICS")
    print(sep)
    print(
        f"Rows analyzed: {meta['used_rows']:,} ({meta['start_time']} -> {meta['end_time']})\n"
        f"Mean % err: {meta['mean_pct_err']:+.2f}% | Median: {meta['median_pct_err']:+.2f}% | "
        f"MAPE: {meta['mape']:.2f}% | Underpredicting: {meta['underpredict_frac']:.1f}%\n"
        f"Implied scale multiplier: {meta['implied_scale_multiplier']:.4f} "
        f"(effective total scale: {DENSITY_SCALE * meta['implied_scale_multiplier']:.4f} vs {DENSITY_SCALE:.4f})"
    )

    print("\n[1] CALIBRATION PERIOD BIAS")
    for _, r in period_df.iterrows():
        print(
            f"  - {r['cal_period']:<30s} n={int(r['n']):>6,} | "
            f"mean={r['mean_pct_err']:+6.2f}% | MAPE={r['mape']:5.2f}% | "
            f"implied scale={r['effective_total_scale']:.4f}"
        )

    print("\n[2] TOP DISCOVERED PERIODIC / SINUSOIDAL CYCLES (DAILY LOMB-SCARGLE)")
    for _, r in discovered_df.head(6).iterrows():
        print(
            f"  - Period {r['period_days']:6.1f} d | amp={r['amplitude_pct']:5.2f}% | "
            f"LS power={r['daily_ls_power']:.3f} | full R²={r['r2_full_pct']:4.2f}% | "
            f"{r['possible_match']}"
        )

    print("\n[3] RESIDUAL HARMONICS IN MODEL COORDINATES")
    for _, r in harmonics_df.iterrows():
        print(
            f"  - {r['coordinate']:<26s} total R²={r['total_r2_pct']:5.2f}% | "
            f"strongest {r['dominant_harmonic']} (amp={r['dominant_amp_pct']:.2f}%)"
        )

    print("\n[4] TOP SINGLE-FACTOR DRIVERS (NONLINEAR BINNED R²)")
    for _, r in factor_df.head(8).iterrows():
        print(
            f"  - {r['factor']:<38s} R²={r['nonlinear_r2_pct']:5.2f}% | "
            f"r={r['pearson_r_log']:+.3f} | swing={r['binned_bias_swing_pct']:5.1f}% "
            f"[{r['min_bin_mean_pct']:+.1f}%, {r['max_bin_mean_pct']:+.1f}%]"
        )

    print("\n[5] GEOMAGNETIC REGIMES & LAG")
    for _, r in regime_df.iterrows():
        print(
            f"  - {str(r['regime']):<22s} n={int(r['n']):>6,} | "
            f"mean={r['mean_pct_err']:+6.2f}% | MAPE={r['mape']:5.2f}%"
        )
    best_lag = lag_df.loc[lag_df["corr_em_vs_log_ratio"].abs().idxmax()]
    best_lag_d = lag_df.loc[lag_df["corr_disturbed_em_gt_2p5"].abs().idxmax()]
    print(f"  -> Peak lag correlation (all):       lag={best_lag['lag_hours']:+5.1f}h (r={best_lag['corr_em_vs_log_ratio']:+.3f})")
    print(f"  -> Peak lag correlation (Em > 2.5):  lag={best_lag_d['lag_hours']:+5.1f}h (r={best_lag_d['corr_disturbed_em_gt_2p5']:+.3f})")

    print("\n[6] STRONGEST MISSING 2D COUPLINGS (BEYOND SEPARABLE 1D+1D)")
    for _, r in inter_df.head(6).iterrows():
        print(
            f"  - {r['interaction']:<50s} +R²={r['pure_interaction_gain_pct']:5.2f}% "
            f"(2D R²={r['r2_joint_2d_pct']:5.2f}%, swing={r['grid_bias_swing_pct']:5.1f}%)"
        )

    print("\n[7] WORST MULTI-DAY EPISODES (TOP 5)")
    for _, r in episodes_df.head(5).iterrows():
        print(
            f"  - {r['start_date']}..{r['end_date']} ({int(r['days'])}d) | "
            f"peak MAPE={r['peak_daily_mape']:5.1f}% | mean={r['mean_pct_err']:+6.1f}% | "
            f"max Em={r['max_em']:5.1f} | P10.7={r['mean_p107']:5.1f} | {r['likely_regime']}"
        )

    print("\n[8] SYSTEMATIC EXPLAINABLE VARIANCE (BLOCKED HELD-OUT TEST)")
    print(
        f"  - Predictable share of remaining log-error variance: "
        f"{ml_metrics['r2_full_blocked_pct']:.1f}% (physics+lags only: "
        f"{ml_metrics['r2_physics_only_blocked_pct']:.1f}%)"
    )
    print(
        f"  - Held-out MAPE: {ml_metrics['orig_test_mape']:.2f}% -> "
        f"{ml_metrics['after_physics_correction_mape']:.2f}% (physics-only) -> "
        f"{ml_metrics['after_full_correction_mape']:.2f}% (full)"
    )
    print("  - Top permutation-importance features:")
    for _, r in imp_df.head(7).iterrows():
        print(
            f"      {r['feature']:<30s} R² drop = {r['importance_r2_drop_pct']:5.2f}% "
            f"(+/- {r['std_pct']:.2f}%)"
        )

    print(sep)
    print(f"Report & tables saved to: {output_dir}")
    if saved_plots:
        print(f"Generated {len(saved_plots)} diagnostic plots:")
        for p in saved_plots:
            print(f"  - {p.name}")
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose CH-Therm-2018 vs CHAMP residual errors.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument("--max-pct-error", type=float, default=MAX_STATISTICS_PCT_ERROR)
    parser.add_argument("--altitude-310-470", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    df, meta = load_diagnostic_frame(args.input, args.max_pct_error, args.altitude_310_470)
    period_df, year_df = analyze_periods_and_years(df)
    known_df, discovered_df, spectra, harmonics_df = analyze_spectral_cycles(df)
    factor_df, profiles = analyze_single_factors(df)
    regime_df, lag_df, phase_df = analyze_geomagnetic_and_lags(df)
    inter_df, inter_grids = analyze_interactions(df)
    episodes_df = analyze_worst_episodes(df)
    ml_metrics, imp_df = analyze_explainable_variance(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = [] if args.no_plots else save_diagnostic_plots(args.output_dir, period_df, spectra, discovered_df, profiles, regime_df, lag_df, phase_df, inter_df, inter_grids, ml_metrics, imp_df)

    report = build_markdown_report(meta, period_df, year_df, known_df, discovered_df, harmonics_df, factor_df, regime_df, lag_df, phase_df, inter_df, episodes_df, ml_metrics, imp_df)
    (args.output_dir / "residual_report.md").write_text(report, encoding="utf-8")
    discovered_df.to_csv(args.output_dir / "discovered_cycles.csv", index=False)
    factor_df.to_csv(args.output_dir / "single_factor_summary.csv", index=False)
    inter_df.to_csv(args.output_dir / "interaction_summary.csv", index=False)
    episodes_df.to_csv(args.output_dir / "worst_episodes.csv", index=False)
    imp_df.to_csv(args.output_dir / "feature_importance.csv", index=False)

    print_console_summary(
        meta,
        period_df,
        discovered_df,
        harmonics_df,
        factor_df,
        regime_df,
        lag_df,
        inter_df,
        episodes_df,
        ml_metrics,
        imp_df,
        args.output_dir,
        saved,
    )


if __name__ == "__main__":
    main()
