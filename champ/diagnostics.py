"""
Standalone residual error diagnostics for CH-Therm-2018 vs CHAMP neutral density.

This script does NOT modify any main project code or data files. It reads
`density_results.csv` (or any compatible CSV) and diagnoses what is causing the
remaining model error across six complementary dimensions:

1. Calibration period, year, and multiplicative scale-factor bias
2. Missing periodic cycles / sinusoidal patterns (Lomb-Scargle periodogram +
   harmonic fits in time, DOY, MLT, UT, latitude, and longitude)
3. Single-factor residual profiles (altitude, F10.7, short-term solar spikes,
   geomagnetic Em, latitude, MLT, longitude, DOY)
4. Geomagnetic storm regimes and thermospheric heating/recovery time lags
5. Missing 2D physical couplings (non-separable interactions such as
   Latitude x DOY hemisphere asymmetry, Altitude x F10.7 variable scale height,
   |Latitude| x Em auroral heating, and MLT x F10.7)
6. Worst error episodes and nonlinear explainable-variance attribution
   (permutation importance on held-out data)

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
    DENSITY_SCALE,
    MAX_STATISTICS_PCT_ERROR,
    MAX_VALID_ALTITUDE_M,
    MIN_VALID_ALTITUDE_M,
    OVERLAP_END,
    OVERLAP_START,
    PROJECT_ROOT,
)
from champ.simulation import REQUIRED_COLUMNS, filter_by_altitude_range

DEFAULT_INPUT = DEFAULT_RESULTS_CSV
DEFAULT_OUTPUT_DIR = DEFAULT_DIAGNOSTICS
# Well-known physical and orbital periods (in days) to explicitly test.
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

    total_before_filters = len(df)
    alt_removed = 0
    if restrict_altitude:
        df, alt_removed, _ = filter_by_altitude_range(
            df,
            min_alt_m=MIN_VALID_ALTITUDE_M,
            max_alt_m=MAX_VALID_ALTITUDE_M,
            include_simulated=True,
        )

    df["pct_err"] = (
        (df[PREDICTED_DENSITY_COL] - df[OBSERVED_DENSITY_COL]) / df[OBSERVED_DENSITY_COL] * 100.0
    )
    # Log-ratio residual: ln(pred / obs)
    # Positive => overpredicting; Negative => underpredicting.
    # For a multiplicative model rho_pred = prod(f_i), missing multiplicative factor g(x)
    # appears additively as -ln(g(x)) in log_ratio.
    df["log_ratio"] = np.log(df[PREDICTED_DENSITY_COL] / df[OBSERVED_DENSITY_COL])
    df["obs_over_pred"] = df[OBSERVED_DENSITY_COL] / df[PREDICTED_DENSITY_COL]

    pct_mask = np.isfinite(df["pct_err"]) & (df["pct_err"].abs() <= max_abs_pct_error)
    pct_excluded = int((~pct_mask).sum())
    df = df.loc[pct_mask].copy().reset_index(drop=True)

    # Derived physical and temporal variables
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
        np.where(
            df[TIME_COL] < OVERLAP_END,
            "Overlap (2004-08 to 2005-07)",
            "Period 2 (2005-08 to 2009-07)",
        ),
    )

    # Time-aware rolling / lagged geomagnetic activity (accounts for 30-min cadence and gaps)
    indexed = df.set_index(TIME_COL)[MERGING_ELECTRIC_FIELD_COL]
    df["em_roll_3h"] = indexed.rolling("3h", min_periods=1).mean().to_numpy()
    df["em_roll_6h"] = indexed.rolling("6h", min_periods=1).mean().to_numpy()
    df["em_roll_12h"] = indexed.rolling("12h", min_periods=1).mean().to_numpy()
    df["em_roll_24h"] = indexed.rolling("24h", min_periods=1).mean().to_numpy()
    df["em_delta_3h"] = df[MERGING_ELECTRIC_FIELD_COL] - df["em_roll_3h"]
    df["em_delta_6h"] = df[MERGING_ELECTRIC_FIELD_COL] - df["em_roll_6h"]

    meta = {
        "input_path": str(input_path.relative_to(PROJECT_ROOT))
        if input_path.is_relative_to(PROJECT_ROOT)
        else str(input_path),
        "total_before_filters": total_before_filters,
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


def _ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Fast OLS with intercept returning (R^2, beta)."""
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xm = X[mask]
    ym = y[mask]
    if len(ym) < Xm.shape[1] + 5:
        return float("nan"), np.zeros(Xm.shape[1] + 1)
    design = np.column_stack([np.ones(len(ym)), Xm])
    beta, _, _, _ = np.linalg.lstsq(design, ym, rcond=None)
    pred = design @ beta
    ss_res = float(np.sum((ym - pred) ** 2))
    ss_tot = float(np.sum((ym - ym.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(r2), beta


def analyze_periods_and_years(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare bias, spread, and implied scale factor by calibration period and year."""

    def _agg(group_col: str) -> pd.DataFrame:
        rows = []
        for label, grp in df.groupby(group_col, sort=True):
            mean_lr = float(grp["log_ratio"].mean())
            rows.append(
                {
                    group_col: label,
                    "n": int(len(grp)),
                    "mean_pct_err": float(grp["pct_err"].mean()),
                    "median_pct_err": float(grp["pct_err"].median()),
                    "std_pct_err": float(grp["pct_err"].std()),
                    "mape": float(grp["pct_err"].abs().mean()),
                    "mean_log_ratio": mean_lr,
                    "implied_scale_mult": float(np.exp(-mean_lr)),
                    "effective_total_scale": float(DENSITY_SCALE * np.exp(-mean_lr)),
                    "mean_alt_km": float(grp["altitude_km"].mean()),
                    "mean_p107": float(grp["p107"].mean()),
                    "mean_em": float(grp[MERGING_ELECTRIC_FIELD_COL].mean()),
                }
            )
        return pd.DataFrame(rows)

    return _agg("cal_period"), _agg("year")


def analyze_spectral_cycles(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """
    Search for missing periodic/sinusoidal patterns in the residuals:
    1. Daily Lomb-Scargle periodogram (3 days to 750 days)
    2. Sub-daily Lomb-Scargle periodogram (0.25 days to 10 days)
    3. Direct sinusoidal fits for known physical/orbital periods
    4. Harmonic (Fourier k=1..4) fits in DOY, MLT, UT, LST, Latitude, Longitude
    """
    y_full = df["log_ratio"].to_numpy(dtype=float)
    t_full = df["days_since_start"].to_numpy(dtype=float)

    # 1. Known physical/orbital cycle fits on full data
    known_rows = []
    for name, period in KNOWN_CYCLES_DAYS:
        omega = 2.0 * np.pi / period
        X = np.column_stack([np.cos(omega * t_full), np.sin(omega * t_full)])
        r2, beta = _ols_r2(X, y_full)
        amp_log = float(np.hypot(beta[1], beta[2]))
        amp_pct = float((np.exp(amp_log) - 1.0) * 100.0)
        known_rows.append(
            {
                "cycle": name,
                "period_days": period,
                "amplitude_pct": amp_pct,
                "r2_log_residual_pct": r2 * 100.0,
            }
        )
    known_df = pd.DataFrame(known_rows).sort_values("r2_log_residual_pct", ascending=False)

    # 2. Daily-averaged Lomb-Scargle (captures 3d - 750d cleanly without orbital aliasing)
    daily = df.set_index(TIME_COL)[["log_ratio", "pct_err"]].resample("1D").mean().dropna()
    t_daily = (daily.index - daily.index[0]).total_seconds().to_numpy(dtype=float) / 86400.0
    y_daily = daily["log_ratio"].to_numpy(dtype=float)
    y_daily_centered = y_daily - y_daily.mean()

    # Log-spaced period grid from 3 days to 750 days
    periods_long = np.geomspace(3.0, 750.0, 2500)
    freqs_long = 2.0 * np.pi / periods_long
    power_long = signal.lombscargle(
        t_daily, y_daily_centered, freqs_long, precenter=True, normalize=True
    )

    # Sub-daily periodogram on 2-hour resampled series (0.25d to 10d)
    bi_hourly = df.set_index(TIME_COL)[["log_ratio"]].resample("2h").mean().dropna()
    t_sub = (bi_hourly.index - bi_hourly.index[0]).total_seconds().to_numpy(dtype=float) / 86400.0
    y_sub = bi_hourly["log_ratio"].to_numpy(dtype=float)
    periods_short = np.geomspace(0.25, 10.0, 1500)
    freqs_short = 2.0 * np.pi / periods_short
    power_short = signal.lombscargle(
        t_sub, y_sub - y_sub.mean(), freqs_short, precenter=True, normalize=True
    )

    # Find top distinct peaks in long-period Lomb-Scargle
    peak_idx, _ = signal.find_peaks(power_long, distance=25, prominence=0.008)
    peak_order = peak_idx[np.argsort(power_long[peak_idx])[::-1]][:10]
    discovered_rows = []
    for idx in peak_order:
        p = float(periods_long[idx])
        omega = 2.0 * np.pi / p
        X = np.column_stack([np.cos(omega * t_full), np.sin(omega * t_full)])
        r2_full, beta = _ols_r2(X, y_full)
        amp_pct = float((np.exp(np.hypot(beta[1], beta[2])) - 1.0) * 100.0)
        # Label nearest known physical cycle if within 8%
        nearest = ""
        for k_name, k_p in KNOWN_CYCLES_DAYS:
            if abs(p - k_p) / k_p <= 0.08:
                nearest = k_name
                break
        discovered_rows.append(
            {
                "period_days": p,
                "daily_ls_power": float(power_long[idx]),
                "amplitude_pct": amp_pct,
                "r2_full_pct": r2_full * 100.0,
                "possible_match": nearest or "Unmatched / multi-year or beat period",
            }
        )
    discovered_df = pd.DataFrame(discovered_rows)

    # 3. Harmonic fits in model coordinates (checks if existing sinusoidal factors are incomplete)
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
        cols = []
        k_r2s = {}
        for k in range(1, max_k + 1):
            ang = 2.0 * np.pi * k * vals / period
            Xk = np.column_stack([np.cos(ang), np.sin(ang)])
            r2_k, beta_k = _ols_r2(Xk, y_full)
            amp_k = float((np.exp(np.hypot(beta_k[1], beta_k[2])) - 1.0) * 100.0)
            k_r2s[k] = (r2_k * 100.0, amp_k)
            cols.append(Xk)
        r2_all, _ = _ols_r2(np.hstack(cols), y_full)
        dominant_k = max(k_r2s, key=lambda kk: k_r2s[kk][0])
        harmonic_rows.append(
            {
                "coordinate": label,
                "period": period,
                "harmonics_tested": max_k,
                "total_r2_pct": r2_all * 100.0,
                "dominant_harmonic": f"k={dominant_k} (period={period / dominant_k:.2f})",
                "dominant_amp_pct": k_r2s[dominant_k][1],
                "dominant_r2_pct": k_r2s[dominant_k][0],
            }
        )
    harmonics_df = pd.DataFrame(harmonic_rows).sort_values("total_r2_pct", ascending=False)

    spectra = {
        "periods_long": periods_long,
        "power_long": power_long,
        "periods_short": periods_short,
        "power_short": power_short,
        "daily_dates": daily.index.to_numpy(),
        "daily_pct_err": daily["pct_err"].to_numpy(dtype=float),
        "daily_log_ratio": y_daily,
        "daily_t": t_daily,
    }
    return known_df, discovered_df, spectra, harmonics_df


def analyze_single_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute correlations, binned residual profiles, and 1D explainable variance for each factor."""
    factor_specs: list[tuple[str, str, int]] = [
        ("Altitude (km)", "altitude_km", 12),
        ("Solar flux P10.7 (sfu)", "p107", 12),
        ("Daily F10.7 (sfu)", DAILY_SOLAR_FLUX_COL, 12),
        ("81-day avg F10.7 (sfu)", AVERAGE_SOLAR_FLUX_COL, 12),
        ("Short-term F10.7 spike (daily - 81d)", "f107_spike", 12),
        ("Merging electric field Em (mV/m)", MERGING_ELECTRIC_FIELD_COL, 12),
        ("Em 6h rolling mean (mV/m)", "em_roll_6h", 12),
        ("Em 12h rolling mean (mV/m)", "em_roll_12h", 12),
        ("Em change vs 6h mean (onset/recovery)", "em_delta_6h", 12),
        ("Geographic Latitude (deg)", LATITUDE_COL, 12),
        ("Absolute Latitude |lat| (deg)", "abs_lat", 10),
        ("Magnetic Local Time (h)", MLT_COL, 12),
        ("Geographic Longitude (deg)", LONGITUDE_COL, 12),
        ("Day of Year (DOY)", "doy", 12),
        ("Mission Time (days)", "days_since_start", 14),
    ]

    summary_rows = []
    binned_profiles: dict[str, pd.DataFrame] = {}
    y = df["log_ratio"].to_numpy(dtype=float)
    y_pct = df["pct_err"].to_numpy(dtype=float)

    for label, col, n_bins in factor_specs:
        x = df[col].to_numpy(dtype=float)
        pearson_r, _ = stats.pearsonr(x, y)
        spearman_r, _ = stats.spearmanr(x, y)

        # Quantile-based bins for non-uniform distributions (like Em, F10.7);
        # equal-width bins for angular/cyclic coordinates
        if col in {LATITUDE_COL, "abs_lat", MLT_COL, LONGITUDE_COL, "doy", "days_since_start"}:
            edges = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), n_bins + 1)
            bin_cat = pd.cut(df[col], bins=edges, include_lowest=True)
        else:
            bin_cat = pd.qcut(df[col], q=n_bins, duplicates="drop")

        prof = (
            df.groupby(bin_cat, observed=True)
            .agg(
                n=("pct_err", "size"),
                x_mid=(col, "median"),
                mean_pct=("pct_err", "mean"),
                median_pct=("pct_err", "median"),
                q25_pct=("pct_err", lambda s: float(np.percentile(s, 25))),
                q75_pct=("pct_err", lambda s: float(np.percentile(s, 75))),
                mape=("pct_err", lambda s: float(np.mean(np.abs(s)))),
                mean_log=("log_ratio", "mean"),
            )
            .reset_index(drop=True)
        )
        binned_profiles[label] = prof

        # Compute binned variance explained (eta^2 = between-bin SS / total SS)
        # Measures how much log-residual variance this single variable explains nonlinearly!
        bin_means = df.groupby(bin_cat, observed=True)["log_ratio"].transform("mean").to_numpy()
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        ss_res = float(np.sum((y - bin_means) ** 2))
        eta2_pct = (1.0 - ss_res / ss_tot) * 100.0 if ss_tot > 0 else float("nan")

        bin_spread_pct = float(prof["mean_pct"].max() - prof["mean_pct"].min())
        summary_rows.append(
            {
                "factor": label,
                "column": col,
                "pearson_r_log": float(pearson_r),
                "spearman_rho_log": float(spearman_r),
                "nonlinear_r2_pct": eta2_pct,
                "binned_bias_swing_pct": bin_spread_pct,
                "min_bin_mean_pct": float(prof["mean_pct"].min()),
                "max_bin_mean_pct": float(prof["mean_pct"].max()),
                "max_bin_mape": float(prof["mape"].max()),
                "pearson_r_pct": float(stats.pearsonr(x, y_pct)[0]),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("nonlinear_r2_pct", ascending=False)
    return summary_df, binned_profiles


def analyze_geomagnetic_and_lags(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyze geomagnetic activity regimes, Em-residual lag cross-correlation, and storm phase."""
    # 1. Geomagnetic activity regimes
    bins = [-np.inf, 0.5, 1.0, 2.0, 3.5, 6.0, 10.0, np.inf]
    labels = [
        "Very Quiet (<0.5)",
        "Quiet (0.5-1.0)",
        "Moderate (1.0-2.0)",
        "Unsettled (2.0-3.5)",
        "Active (3.5-6.0)",
        "Storm (6.0-10.0)",
        "Severe Storm (>10)",
    ]
    em_cat = pd.cut(df[MERGING_ELECTRIC_FIELD_COL], bins=bins, labels=labels)
    regime_df = (
        df.groupby(em_cat, observed=False)
        .agg(
            n=("pct_err", "size"),
            mean_em=(MERGING_ELECTRIC_FIELD_COL, "mean"),
            mean_pct_err=("pct_err", "mean"),
            median_pct_err=("pct_err", "median"),
            std_pct_err=("pct_err", "std"),
            mape=("pct_err", lambda s: float(np.mean(np.abs(s))) if len(s) else np.nan),
            mean_log_ratio=("log_ratio", "mean"),
        )
        .reset_index()
        .rename(columns={MERGING_ELECTRIC_FIELD_COL: "regime"})
    )

    # 2. Lag cross-correlation on regular 30-min resampled grid (-24h to +48h)
    # Positive lag k means: Em(t - k) correlated with log_ratio(t)
    # i.e. earlier Em driving density error k hours later!
    grid = (
        df.set_index(TIME_COL)[[MERGING_ELECTRIC_FIELD_COL, "log_ratio", "pct_err"]]
        .resample("30min")
        .mean()
    )
    em_s = grid[MERGING_ELECTRIC_FIELD_COL]
    lr_s = grid["log_ratio"]

    lag_rows = []
    for lag_steps in range(-24, 97, 2):  # -12h to +48h in 1h steps
        shifted_em = em_s.shift(lag_steps)
        valid = pd.concat([shifted_em, lr_s], axis=1).dropna()
        if len(valid) > 100:
            r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
            # Also check correlation specifically during disturbed times (shifted Em > 2.5 mV/m)
            dist = valid[valid.iloc[:, 0] > 2.5]
            r_dist = float(dist.iloc[:, 0].corr(dist.iloc[:, 1])) if len(dist) > 50 else np.nan
        else:
            r, r_dist = np.nan, np.nan
        lag_rows.append(
            {
                "lag_hours": lag_steps * 0.5,
                "corr_em_vs_log_ratio": r,
                "corr_disturbed_em_gt_2p5": r_dist,
            }
        )
    lag_df = pd.DataFrame(lag_rows)

    # 3. Storm onset vs peak vs recovery breakdown (when recent 12h Em is elevated)
    elevated = df[(df[MERGING_ELECTRIC_FIELD_COL] >= 2.5) | (df["em_roll_12h"] >= 2.5)].copy()
    elevated["storm_phase"] = np.where(
        elevated["em_delta_6h"] > 0.75,
        "Onset / Rising Em (Em > 6h mean + 0.75)",
        np.where(
            elevated["em_delta_6h"] < -0.75,
            "Recovery / Falling Em (Em < 6h mean - 0.75)",
            "Sustained / Peak (|Em - 6h mean| <= 0.75)",
        ),
    )
    phase_df = (
        elevated.groupby("storm_phase")
        .agg(
            n=("pct_err", "size"),
            mean_em=(MERGING_ELECTRIC_FIELD_COL, "mean"),
            mean_em_6h=("em_roll_6h", "mean"),
            mean_pct_err=("pct_err", "mean"),
            median_pct_err=("pct_err", "median"),
            mape=("pct_err", lambda s: float(np.mean(np.abs(s)))),
        )
        .reset_index()
    )

    return regime_df, lag_df, phase_df


def analyze_interactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Quantify missing 2D coupling / non-separable interactions.
    Compares additive (1D + 1D) binned R^2 vs joint (2D grid) binned R^2:
    interaction_gain = R^2(2D) - R^2(additive 1D+1D).
    """
    pair_specs: list[tuple[str, str, str, int, int, bool, bool]] = [
        ("Latitude x Day of Year (Hemisphere Season)", LATITUDE_COL, "doy", 10, 12, True, True),
        (
            "Altitude x Solar Flux P10.7 (Variable Scale Height)",
            "altitude_km",
            "p107",
            8,
            8,
            False,
            False,
        ),
        (
            "|Latitude| x Em (Auroral Heating Profile)",
            "abs_lat",
            MERGING_ELECTRIC_FIELD_COL,
            8,
            8,
            True,
            False,
        ),
        ("MLT x Latitude (Diurnal-Latitudinal Bulge)", MLT_COL, LATITUDE_COL, 12, 10, True, True),
        ("MLT x Solar Flux P10.7 (Diurnal Amplitude)", MLT_COL, "p107", 12, 8, True, False),
        ("Day of Year x Solar Flux P10.7 (Semiannual Scaling)", "doy", "p107", 12, 8, True, False),
        (
            "Altitude x Em (Storm Scale Height)",
            "altitude_km",
            MERGING_ELECTRIC_FIELD_COL,
            8,
            8,
            False,
            False,
        ),
        (
            "Mission Time x Altitude (Period Drift)",
            "days_since_start",
            "altitude_km",
            10,
            8,
            True,
            False,
        ),
        ("MLT x Day of Year (Seasonal Local Time)", MLT_COL, "doy", 12, 12, True, True),
        (
            "Em x Em 6h Rolling Mean (Storm Memory)",
            MERGING_ELECTRIC_FIELD_COL,
            "em_roll_6h",
            8,
            8,
            False,
            False,
        ),
    ]

    y = df["log_ratio"].to_numpy(dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    rows = []
    grids: dict[str, pd.DataFrame] = {}

    for name, c1, c2, n1, n2, eq1, eq2 in pair_specs:
        b1 = (
            pd.cut(
                df[c1], bins=np.linspace(df[c1].min(), df[c1].max(), n1 + 1), include_lowest=True
            )
            if eq1
            else pd.qcut(df[c1], q=n1, duplicates="drop")
        )
        b2 = (
            pd.cut(
                df[c2], bins=np.linspace(df[c2].min(), df[c2].max(), n2 + 1), include_lowest=True
            )
            if eq2
            else pd.qcut(df[c2], q=n2, duplicates="drop")
        )

        # Additive (1D + 1D) fit via indicator regression
        d1 = pd.get_dummies(b1, drop_first=True, dtype=float).to_numpy()
        d2 = pd.get_dummies(b2, drop_first=True, dtype=float).to_numpy()
        r2_add, _ = _ols_r2(np.hstack([d1, d2]), y)

        # Joint 2D cell-mean fit
        cell_means = df.groupby([b1, b2], observed=True)["log_ratio"].transform("mean").to_numpy()
        r2_2d = 1.0 - float(np.sum((y - cell_means) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
        gain = max(0.0, r2_2d - r2_add)

        # Save pivot table of mean percentage error for plotting
        pivot = df.pivot_table(
            index=b1, columns=b2, values="pct_err", aggfunc="mean", observed=False
        )
        counts = df.pivot_table(
            index=b1, columns=b2, values="pct_err", aggfunc="size", observed=False
        )
        pivot = pivot.where(counts >= 25)
        grids[name] = pivot

        rows.append(
            {
                "interaction": name,
                "r2_additive_pct": r2_add * 100.0,
                "r2_joint_2d_pct": r2_2d * 100.0,
                "pure_interaction_gain_pct": gain * 100.0,
                "grid_bias_swing_pct": float(
                    np.nanmax(pivot.to_numpy()) - np.nanmin(pivot.to_numpy())
                ),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("pure_interaction_gain_pct", ascending=False)
    return summary_df, grids


def analyze_worst_episodes(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    """Identify the worst multi-day error episodes and characterize their space-weather drivers."""
    daily = (
        df.set_index(TIME_COL)
        .resample("1D")
        .agg(
            n=("pct_err", "size"),
            mean_pct_err=("pct_err", "mean"),
            mape=("pct_err", lambda s: float(np.mean(np.abs(s))) if len(s) else np.nan),
            mean_em=(MERGING_ELECTRIC_FIELD_COL, "mean"),
            max_em=(MERGING_ELECTRIC_FIELD_COL, "max"),
            mean_p107=("p107", "mean"),
            mean_f107_spike=("f107_spike", "mean"),
            mean_alt_km=("altitude_km", "mean"),
        )
        .dropna(subset=["mape"])
    )
    daily = daily[daily["n"] >= 16].copy()  # at least 8 hours of 30-min data

    # Flag high-error days (top 5% MAPE) and merge consecutive days into distinct episodes
    threshold = float(daily["mape"].quantile(0.95))
    flagged = daily[daily["mape"] >= threshold].copy()
    if flagged.empty:
        return pd.DataFrame()

    gap_days = flagged.index.to_series().diff().dt.days.fillna(1)
    episode_id = (gap_days > 3).cumsum()
    flagged["episode_id"] = episode_id

    episodes = []
    for _, grp in flagged.groupby("episode_id"):
        mean_em = float(grp["mean_em"].mean())
        max_em = float(grp["max_em"].max())
        mean_p107 = float(grp["mean_p107"].mean())
        mean_err = float(grp["mean_pct_err"].mean())
        # Heuristic physical tag
        tags = []
        if max_em >= 6.0 or mean_em >= 3.0:
            tags.append("Geomagnetic storm")
        if mean_p107 <= 75.0:
            tags.append("Deep solar minimum")
        elif mean_p107 >= 160.0:
            tags.append("High solar activity")
        if abs(float(grp["mean_f107_spike"].mean())) >= 25.0:
            tags.append("Sharp F10.7 spike/drop")
        if not tags:
            tags.append("Quiet/moderate seasonal or calibration anomaly")

        episodes.append(
            {
                "start_date": grp.index.min().strftime("%Y-%m-%d"),
                "end_date": grp.index.max().strftime("%Y-%m-%d"),
                "days": int(len(grp)),
                "peak_daily_mape": float(grp["mape"].max()),
                "mean_pct_err": mean_err,
                "direction": "Overpredict" if mean_err > 0 else "Underpredict",
                "max_em": max_em,
                "mean_em": mean_em,
                "mean_p107": mean_p107,
                "mean_alt_km": float(grp["mean_alt_km"].mean()),
                "likely_regime": "; ".join(tags),
            }
        )

    ep_df = (
        pd.DataFrame(episodes)
        .sort_values("peak_daily_mape", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return ep_df


def analyze_explainable_variance(df: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Use a held-out HistGradientBoostingRegressor on log_ratio to measure:
    1. What % of the remaining error variance is systematic (predictable from inputs,
       time, lags, and cycles) vs unpredictable noise / unmodeled physics.
    2. Permutation importance ranking of the individual drivers.
    """
    feat_cols = [
        ("Altitude (km)", "altitude_km"),
        ("Solar flux P10.7", "p107"),
        ("F10.7 short-term spike", "f107_spike"),
        ("Merging E-field Em", MERGING_ELECTRIC_FIELD_COL),
        ("Em 6h rolling mean", "em_roll_6h"),
        ("Em 24h rolling mean", "em_roll_24h"),
        ("Em change (onset/recovery)", "em_delta_6h"),
        ("Latitude", LATITUDE_COL),
        ("Longitude", LONGITUDE_COL),
        ("Magnetic Local Time", MLT_COL),
        ("Day of Year", "doy"),
        ("Universal Time", "ut_hours"),
        ("Mission Time (trend/drift)", "days_since_start"),
    ]

    X = df[[c for _, c in feat_cols]].to_numpy(dtype=float)
    y = df["log_ratio"].to_numpy(dtype=float)

    # Blocked split by 15-day chunks (avoids 30-min autocorrelation leakage between train & test!)
    block_ids = (df["days_since_start"].to_numpy() // 15.0).astype(int)
    test_mask = (block_ids % 5) == 0
    train_mask = ~test_mask

    # Full model (including mission time) vs physics-only model (excluding mission time)
    model_full = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=7,
        learning_rate=0.06,
        min_samples_leaf=40,
        random_state=42,
    )
    model_full.fit(X[train_mask], y[train_mask])
    pred_full = model_full.predict(X[test_mask])
    r2_full_blocked = float(r2_score(y[test_mask], pred_full))

    # Physics-only model (no raw mission time — tests whether physical state alone explains error)
    model_phys = HistGradientBoostingRegressor(
        max_iter=250,
        max_depth=7,
        learning_rate=0.06,
        min_samples_leaf=40,
        random_state=42,
    )
    model_phys.fit(X[train_mask, :-1], y[train_mask])
    pred_phys = model_phys.predict(X[test_mask, :-1])
    r2_phys_blocked = float(r2_score(y[test_mask], pred_phys))

    # Compute residual MAPE if the systematic pattern were corrected
    obs_test = df.loc[test_mask, OBSERVED_DENSITY_COL].to_numpy(dtype=float)
    pred_orig_test = df.loc[test_mask, PREDICTED_DENSITY_COL].to_numpy(dtype=float)
    pred_corr_phys = pred_orig_test * np.exp(-pred_phys)
    pred_corr_full = pred_orig_test * np.exp(-pred_full)
    orig_mape_test = float(np.mean(np.abs((pred_orig_test - obs_test) / obs_test) * 100.0))
    phys_mape_test = float(np.mean(np.abs((pred_corr_phys - obs_test) / obs_test) * 100.0))
    full_mape_test = float(np.mean(np.abs((pred_corr_full - obs_test) / obs_test) * 100.0))

    # Permutation importance on held-out test blocks
    perm = permutation_importance(
        model_full,
        X[test_mask],
        y[test_mask],
        n_repeats=5,
        random_state=42,
        scoring="r2",
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": [label for label, _ in feat_cols],
                "importance_r2_drop_pct": perm.importances_mean * 100.0,
                "std_pct": perm.importances_std * 100.0,
            }
        )
        .sort_values("importance_r2_drop_pct", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "r2_full_blocked_pct": r2_full_blocked * 100.0,
        "r2_physics_only_blocked_pct": r2_phys_blocked * 100.0,
        "orig_test_mape": orig_mape_test,
        "after_physics_correction_mape": phys_mape_test,
        "after_full_correction_mape": full_mape_test,
    }
    return metrics, imp_df


def _format_interval_labels(index_vals: pd.Index) -> list[str]:
    labels = []
    for item in index_vals:
        if hasattr(item, "left") and hasattr(item, "right"):
            labels.append(f"{item.left:.1f}..{item.right:.1f}")
        else:
            labels.append(str(item))
    return labels


def save_diagnostic_plots(
    df: pd.DataFrame,
    output_dir: Path,
    period_df: pd.DataFrame,
    spectra: dict[str, np.ndarray],
    discovered_df: pd.DataFrame,
    binned_profiles: dict[str, pd.DataFrame],
    regime_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    inter_grids: dict[str, pd.DataFrame],
    ml_metrics: dict[str, float],
    imp_df: pd.DataFrame,
) -> list[Path]:
    """Generate and save 5 publication-quality diagnostic figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9.5})

    # ------------------------------------------------------------------
    # Figure 1: Spectral / Missing Cycles & Sinusoidal Patterns
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)

    # Panel A: Long-period Lomb-Scargle (3d - 750d)
    ax = axes[0]
    ax.semilogx(spectra["periods_long"], spectra["power_long"], color="#1f77b4", lw=1.3)
    markers = [
        ("9d", 9.0),
        ("13.5d", 13.5),
        ("27d", 27.0),
        ("131d\n(MLT prec.)", 131.0),
        ("182.6d\n(Semiann.)", 182.625),
        ("365.25d\n(Annual)", 365.25),
    ]
    ymax = float(np.max(spectra["power_long"])) * 1.15
    for lbl, p in markers:
        ax.axvline(p, color="#d62728", ls="--", lw=0.9, alpha=0.65)
        ax.text(p * 1.03, ymax * 0.88, lbl, color="#a01c1c", fontsize=8, va="top")
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Period (days, log scale)")
    ax.set_ylabel("Normalized Lomb-Scargle Power")
    ax.set_title("A. Long-Term Residual Periodogram (Daily Mean Log-Ratio, 3 to 750 Days)")

    # Panel B: Short-period Lomb-Scargle (0.25d - 10d)
    ax = axes[1]
    ax.semilogx(spectra["periods_short"], spectra["power_short"], color="#2ca02c", lw=1.2)
    ymax_s = float(np.max(spectra["power_short"])) * 1.18
    for lbl, p in [("12h", 0.5), ("24h (Diurnal)", 1.0), ("9d", 9.0)]:
        ax.axvline(p, color="#d62728", ls="--", lw=0.9, alpha=0.65)
        ax.text(p * 1.03, ymax_s * 0.88, lbl, color="#a01c1c", fontsize=8, va="top")
    ax.set_ylim(0, ymax_s)
    ax.set_xlabel("Period (days, log scale)")
    ax.set_ylabel("Normalized Lomb-Scargle Power")
    ax.set_title("B. Short-Term Residual Periodogram (2-Hour Mean Log-Ratio, 6 Hours to 10 Days)")

    # Panel C: Daily residual with top 3 discovered sinusoidal periods reconstructed
    ax = axes[2]
    dates = pd.to_datetime(spectra["daily_dates"])
    daily_pct = pd.Series(spectra["daily_pct_err"], index=dates)
    ax.plot(dates, daily_pct, color="#bbbbbb", lw=0.6, alpha=0.7, label="Daily mean % error")
    ax.plot(
        dates,
        daily_pct.rolling(27, center=True, min_periods=10).mean(),
        color="#1f77b4",
        lw=1.8,
        label="27-day rolling mean",
    )
    if not discovered_df.empty:
        top_periods = discovered_df["period_days"].head(3).tolist()
        t_d = spectra["daily_t"]
        cols = []
        for p in top_periods:
            w = 2.0 * np.pi / p
            cols.extend([np.cos(w * t_d), np.sin(w * t_d)])
        X_sin = np.column_stack(cols)
        r2_sin, beta_sin = _ols_r2(X_sin, spectra["daily_pct_err"])
        fit_sin = np.column_stack([np.ones(len(t_d)), X_sin]) @ beta_sin
        p_str = ", ".join(f"{p:.0f}d" for p in top_periods)
        ax.plot(
            dates,
            fit_sin,
            color="#d62728",
            lw=1.7,
            ls="--",
            label=f"Top 3 sinusoids ({p_str}; daily R²={r2_sin * 100:.1f}%)",
        )
    ax.axhline(0, color="black", lw=0.9, ls=":")
    ax.set_ylabel("Percentage Error (%)")
    ax.set_xlabel("Date")
    ax.set_title("C. Daily Percentage Error vs Top Discovered Sinusoidal Cycles")
    ax.legend(loc="upper right", fontsize=8.5)

    p1 = output_dir / "01_spectral_cycles.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Single-Factor Binned Residual Profiles (3x3 Grid)
    # ------------------------------------------------------------------
    plot_factors = [
        "Altitude (km)",
        "Solar flux P10.7 (sfu)",
        "Short-term F10.7 spike (daily - 81d)",
        "Merging electric field Em (mV/m)",
        "Em 6h rolling mean (mV/m)",
        "Geographic Latitude (deg)",
        "Magnetic Local Time (h)",
        "Day of Year (DOY)",
        "Mission Time (days)",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    for ax, label in zip(axes.flat, plot_factors):
        prof = binned_profiles[label]
        ax.fill_between(
            prof["x_mid"],
            prof["q25_pct"],
            prof["q75_pct"],
            color="#9ecae1",
            alpha=0.45,
            label="IQR (25-75%)",
        )
        ax.plot(
            prof["x_mid"], prof["mean_pct"], "o-", color="#08519c", lw=1.7, ms=4, label="Mean % err"
        )
        ax.plot(
            prof["x_mid"],
            prof["median_pct"],
            "s--",
            color="#d62728",
            lw=1.1,
            ms=3,
            label="Median % err",
        )
        ax.axhline(0, color="black", lw=0.9, ls=":")
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Pct Error (%)")
    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle(
        "Single-Factor Residual Diagnostics (Mean, Median, and IQR Percentage Error)",
        fontsize=12.5,
        fontweight="bold",
    )
    p2 = output_dir / "02_factor_residuals.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: 2D Coupling / Missing Interaction Heatmaps (2x2)
    # ------------------------------------------------------------------
    heatmap_keys = [
        "Latitude x Day of Year (Hemisphere Season)",
        "Altitude x Solar Flux P10.7 (Variable Scale Height)",
        "|Latitude| x Em (Auroral Heating Profile)",
        "MLT x Latitude (Diurnal-Latitudinal Bulge)",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for ax, key in zip(axes.flat, heatmap_keys):
        piv = inter_grids[key]
        vals = piv.to_numpy(dtype=float)
        vmax = float(np.nanpercentile(np.abs(vals), 98)) if np.any(np.isfinite(vals)) else 30.0
        vmax = max(15.0, min(vmax, 60.0))
        im = ax.imshow(vals, aspect="auto", origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(
            _format_interval_labels(piv.columns), rotation=45, ha="right", fontsize=7.5
        )
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(_format_interval_labels(piv.index), fontsize=7.5)
        ax.set_title(key, fontsize=10)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label("Mean % Error (+ over / - under)")
    fig.suptitle(
        "Missing 2D Physical Couplings (Non-Separable Residual Patterns)",
        fontsize=12.5,
        fontweight="bold",
    )
    p3 = output_dir / "03_interactions_heatmaps.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Figure 4: Geomagnetic Storm Regimes, Time Lag, and Calibration Periods
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    # Panel A: Error by Em regime
    ax = axes[0, 0]
    x_pos = np.arange(len(regime_df))
    colors = ["#2b8cbe" if v < 0 else "#e34a33" for v in regime_df["mean_pct_err"]]
    ax.bar(x_pos, regime_df["mean_pct_err"], color=colors, alpha=0.85, label="Mean % error")
    ax.plot(x_pos, regime_df["mape"], "ko-", lw=1.5, label="MAPE (%)")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(regime_df["regime"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Percentage Error / MAPE (%)")
    ax.set_title("A. Error by Geomagnetic Activity Regime (Em)")
    ax.legend(fontsize=8)

    # Panel B: Lag cross-correlation
    ax = axes[0, 1]
    ax.plot(
        lag_df["lag_hours"],
        lag_df["corr_em_vs_log_ratio"],
        color="#1f77b4",
        lw=1.8,
        label="All data",
    )
    ax.plot(
        lag_df["lag_hours"],
        lag_df["corr_disturbed_em_gt_2p5"],
        color="#d62728",
        lw=1.5,
        ls="--",
        label="Disturbed only (Em > 2.5 mV/m)",
    )
    ax.axvline(0, color="black", lw=0.9, ls=":")
    ax.axhline(0, color="black", lw=0.9, ls=":")
    ax.set_xlabel("Lag (hours; +lag = earlier Em affecting later density error)")
    ax.set_ylabel("Correlation r(Em(t-lag), ln(pred/obs))")
    ax.set_title("B. Thermospheric Heating Delay / Lag Signature")
    ax.legend(fontsize=8)

    # Panel C: Storm phase (Onset vs Sustained vs Recovery)
    ax = axes[1, 0]
    xp = np.arange(len(phase_df))
    ax.bar(xp - 0.18, phase_df["mean_pct_err"], width=0.35, color="#3182bd", label="Mean % error")
    ax.bar(xp + 0.18, phase_df["mape"], width=0.35, color="#fd8d3c", label="MAPE (%)")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(xp)
    ax.set_xticklabels(phase_df["storm_phase"], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Disturbed Periods: Storm Onset vs Peak vs Recovery")
    ax.legend(fontsize=8)

    # Panel D: Calibration Period Comparison
    ax = axes[1, 1]
    xc = np.arange(len(period_df))
    ax.bar(xc - 0.18, period_df["mean_pct_err"], width=0.35, color="#6baed6", label="Mean % error")
    ax.bar(xc + 0.18, period_df["mape"], width=0.35, color="#fb6a4a", label="MAPE (%)")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(period_df["cal_period"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("D. Error Across CH-Therm-2018 Calibration Periods")
    ax.legend(fontsize=8)

    p4 = output_dir / "04_geomagnetic_and_periods.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # Figure 5: Root-Cause Attribution (Interactions + ML Feature Importance)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # Left: Pure 2D interaction R^2 gain
    ax = axes[0]
    top_inter = inter_df.head(8).iloc[::-1]
    ax.barh(top_inter["interaction"], top_inter["pure_interaction_gain_pct"], color="#756bb1")
    ax.set_xlabel("Additional Log-Residual Variance Explained Beyond 1D+1D (%)")
    ax.set_title("A. Strongest Missing 2D Physical Couplings")

    # Right: Permutation importance of held-out nonlinear residual predictor
    ax = axes[1]
    top_imp = imp_df.iloc[::-1]
    ax.barh(
        top_imp["feature"],
        top_imp["importance_r2_drop_pct"],
        xerr=top_imp["std_pct"],
        color="#2ca25f",
        alpha=0.88,
    )
    ax.set_xlabel("Held-Out R² Drop When Feature Shuffled (%)")
    ax.set_title(
        f"B. Top Drivers of Remaining Error\n"
        f"(Blocked Held-Out R²={ml_metrics['r2_full_blocked_pct']:.1f}%, "
        f"Physics-Only R²={ml_metrics['r2_physics_only_blocked_pct']:.1f}%)"
    )

    p5 = output_dir / "05_root_cause_attribution.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    return saved


def _df_to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    if df.empty:
        return "_No rows._"
    headers = [str(col) for col in df.columns]
    rows: list[list[str]] = []
    for _, row in df.iterrows():
        cells: list[str] = []
        for val in row:
            if pd.isna(val):
                cells.append("")
            elif isinstance(val, (float, np.floating)):
                cells.append(format(float(val), floatfmt))
            elif isinstance(val, (int, np.integer)):
                cells.append(f"{int(val)}")
            else:
                cells.append(str(val).replace("|", "\\|"))
        rows.append(cells)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_markdown_report(
    meta: dict[str, Any],
    period_df: pd.DataFrame,
    year_df: pd.DataFrame,
    known_cycles_df: pd.DataFrame,
    discovered_df: pd.DataFrame,
    harmonics_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    ml_metrics: dict[str, float],
    imp_df: pd.DataFrame,
) -> str:
    """Create a structured Markdown diagnostic report."""
    best_lag_all = lag_df.loc[lag_df["corr_em_vs_log_ratio"].abs().idxmax()]
    best_lag_dist = lag_df.loc[lag_df["corr_disturbed_em_gt_2p5"].abs().idxmax()]

    lines = [
        "# Residual Error Diagnostics Report (CH-Therm-2018 vs CHAMP)",
        "",
        "## 1. Dataset & Baseline Summary",
        f"- **Input file**: `{meta['input_path']}`",
        f"- **Time span**: `{meta['start_time']}` to `{meta['end_time']}`",
        f"- **Rows analyzed**: `{meta['used_rows']:,}` (from `{meta['total_before_filters']:,}`; "
        f"altitude filter removed `{meta['alt_removed']:,}`; |% error| > {meta['max_abs_pct_error']:.0f}% excluded `{meta['pct_excluded']:,}`)",
        f"- **Mean % error**: `{meta['mean_pct_err']:+.2f}%` | **Median % error**: `{meta['median_pct_err']:+.2f}%` | **Std**: `{meta['std_pct_err']:.2f}%` | **MAPE**: `{meta['mape']:.2f}%`",
        f"- **Underpredicting share**: `{meta['underpredict_frac']:.1f}%` of points",
        f"- **Implied global scale adjustment**: multiplying predicted density by `{meta['implied_scale_multiplier']:.4f}` "
        f"(effective scaling `{DENSITY_SCALE * meta['implied_scale_multiplier']:.4f}` vs published `{DENSITY_SCALE:.4f}`) centers the log-ratio at zero.",
        "",
        "## 2. Calibration Period & Year Breakdown",
        _df_to_markdown(period_df, floatfmt=".3f"),
        "",
        "### Year-by-Year Summary",
        _df_to_markdown(year_df, floatfmt=".3f"),
        "",
        "## 3. Missing Cycles & Sinusoidal Patterns",
        "### A. Top Discovered Time-Series Periods (Daily Lomb-Scargle)",
        _df_to_markdown(discovered_df, floatfmt=".3f"),
        "",
        "### B. Known Physical & Orbital Cycles Tested",
        _df_to_markdown(known_cycles_df, floatfmt=".3f"),
        "",
        "### C. Residual Harmonics in Model Coordinates (DOY, MLT, LST, UT, Lat, Lon)",
        _df_to_markdown(harmonics_df, floatfmt=".3f"),
        "",
        "## 4. Single-Factor Residual Drivers",
        _df_to_markdown(
            factor_df[
                [
                    "factor",
                    "pearson_r_log",
                    "spearman_rho_log",
                    "nonlinear_r2_pct",
                    "binned_bias_swing_pct",
                    "min_bin_mean_pct",
                    "max_bin_mean_pct",
                    "max_bin_mape",
                ]
            ],
            floatfmt=".3f",
        ),
        "",
        "## 5. Geomagnetic Regimes & Heating Delay / Lag",
        f"- **Strongest lag correlation (all data)**: lag = `{best_lag_all['lag_hours']:+.1f} h`, `r = {best_lag_all['corr_em_vs_log_ratio']:+.3f}`",
        f"- **Strongest lag correlation (Em > 2.5 mV/m)**: lag = `{best_lag_dist['lag_hours']:+.1f} h`, `r = {best_lag_dist['corr_disturbed_em_gt_2p5']:+.3f}`",
        "",
        "### A. By Geomagnetic Activity Regime",
        _df_to_markdown(regime_df, floatfmt=".3f"),
        "",
        "### B. Storm Onset vs Peak vs Recovery",
        _df_to_markdown(phase_df, floatfmt=".3f"),
        "",
        "## 6. Missing 2D Physical Couplings (Non-Separable Effects)",
        "CH-Therm-2018 multiplies independent 1D factors $f_1(h) f_2(P_{10.7}) f_3(\\text{DOY}) f_4(\\text{MLT}) f_5(\\text{lat}) f_6(\\text{lon}) f_7(E_m)$. "
        "`pure_interaction_gain_pct` measures variance explained purely by 2D coupling beyond what both 1D factors explain separately.",
        "",
        _df_to_markdown(inter_df, floatfmt=".3f"),
        "",
        "## 7. Worst Multi-Day Error Episodes",
        _df_to_markdown(episodes_df, floatfmt=".2f"),
        "",
        "## 8. How Much of the Remaining Error is Systematic vs Noise?",
        f"- **Blocked held-out R² (all features incl. mission time)**: `{ml_metrics['r2_full_blocked_pct']:.1f}%` of remaining log-error variance is systematic/predictable.",
        f"- **Blocked held-out R² (physical state & lags only, no raw time)**: `{ml_metrics['r2_physics_only_blocked_pct']:.1f}%`.",
        f"- **Test-set MAPE**: `{ml_metrics['orig_test_mape']:.2f}%` raw -> `{ml_metrics['after_physics_correction_mape']:.2f}%` with physics-only residual model -> `{ml_metrics['after_full_correction_mape']:.2f}%` with full residual model.",
        "",
        "### Feature Permutation Importance (Held-Out Blocks)",
        _df_to_markdown(imp_df, floatfmt=".3f"),
        "",
    ]
    return "\n".join(lines)


def print_console_summary(
    meta: dict[str, Any],
    period_df: pd.DataFrame,
    discovered_df: pd.DataFrame,
    harmonics_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    ml_metrics: dict[str, float],
    imp_df: pd.DataFrame,
    output_dir: Path,
    saved_plots: list[Path],
) -> None:
    """Print a concise, readable summary to stdout."""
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
    print(
        f"  -> Peak lag correlation (all):       lag={best_lag['lag_hours']:+5.1f}h "
        f"(r={best_lag['corr_em_vs_log_ratio']:+.3f})"
    )
    print(
        f"  -> Peak lag correlation (Em > 2.5):  lag={best_lag_d['lag_hours']:+5.1f}h "
        f"(r={best_lag_d['corr_disturbed_em_gt_2p5']:+.3f})"
    )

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose root causes of remaining CH-Therm-2018 vs CHAMP density errors."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to density_results.csv (default: density_results.csv in outputs/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write report, CSV tables, and diagnostic PNG plots.",
    )
    parser.add_argument(
        "--max-pct-error",
        type=float,
        default=MAX_STATISTICS_PCT_ERROR,
        help="Crop |percentage error| at this threshold (default: 150.0).",
    )
    parser.add_argument(
        "--altitude-310-470",
        action="store_true",
        help="Also remove rows where any altitude column (observed or simulated) is outside 310-470 km.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG plots (still prints summary and writes report/CSVs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, meta = load_diagnostic_frame(
        input_path=args.input,
        max_abs_pct_error=args.max_pct_error,
        restrict_altitude=args.altitude_310_470,
    )

    period_df, year_df = analyze_periods_and_years(df)
    known_cycles_df, discovered_df, spectra, harmonics_df = analyze_spectral_cycles(df)
    factor_df, binned_profiles = analyze_single_factors(df)
    regime_df, lag_df, phase_df = analyze_geomagnetic_and_lags(df)
    inter_df, inter_grids = analyze_interactions(df)
    episodes_df = analyze_worst_episodes(df)
    ml_metrics, imp_df = analyze_explainable_variance(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved_plots: list[Path] = []
    if not args.no_plots:
        saved_plots = save_diagnostic_plots(
            df=df,
            output_dir=args.output_dir,
            period_df=period_df,
            spectra=spectra,
            discovered_df=discovered_df,
            binned_profiles=binned_profiles,
            regime_df=regime_df,
            lag_df=lag_df,
            phase_df=phase_df,
            inter_df=inter_df,
            inter_grids=inter_grids,
            ml_metrics=ml_metrics,
            imp_df=imp_df,
        )

    # Save report and key summary tables
    report_text = build_markdown_report(
        meta=meta,
        period_df=period_df,
        year_df=year_df,
        known_cycles_df=known_cycles_df,
        discovered_df=discovered_df,
        harmonics_df=harmonics_df,
        factor_df=factor_df,
        regime_df=regime_df,
        lag_df=lag_df,
        phase_df=phase_df,
        inter_df=inter_df,
        episodes_df=episodes_df,
        ml_metrics=ml_metrics,
        imp_df=imp_df,
    )
    (args.output_dir / "residual_report.md").write_text(report_text, encoding="utf-8")
    discovered_df.to_csv(args.output_dir / "discovered_cycles.csv", index=False)
    factor_df.to_csv(args.output_dir / "single_factor_summary.csv", index=False)
    inter_df.to_csv(args.output_dir / "interaction_summary.csv", index=False)
    episodes_df.to_csv(args.output_dir / "worst_episodes.csv", index=False)
    imp_df.to_csv(args.output_dir / "feature_importance.csv", index=False)

    print_console_summary(
        meta=meta,
        period_df=period_df,
        discovered_df=discovered_df,
        harmonics_df=harmonics_df,
        factor_df=factor_df,
        regime_df=regime_df,
        lag_df=lag_df,
        inter_df=inter_df,
        episodes_df=episodes_df,
        ml_metrics=ml_metrics,
        imp_df=imp_df,
        output_dir=args.output_dir,
        saved_plots=saved_plots,
    )


if __name__ == "__main__":
    main()
