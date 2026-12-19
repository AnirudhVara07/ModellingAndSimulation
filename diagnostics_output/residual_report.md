# Residual Error Diagnostics Report (CH-Therm-2018 vs CHAMP)

## 1. Dataset & Baseline Summary
- **Input file**: `F:\modelling and sim\density_results.csv`
- **Time span**: `2002-05-01 00:00:00` to `2009-07-31 23:30:00`
- **Rows analyzed**: `118,263` (from `118,701`; altitude filter removed `0`; |% error| > 150% excluded `438`)
- **Mean % error**: `-6.71%` | **Median % error**: `-10.29%` | **Std**: `28.99%` | **MAPE**: `23.43%`
- **Underpredicting share**: `65.1%` of points
- **Implied global scale adjustment**: multiplying predicted density by `1.1238` (effective scaling `1.4239` vs published `1.2670`) centers the log-ratio at zero.

## 2. Calibration Period & Year Breakdown
| cal_period | n | mean_pct_err | median_pct_err | std_pct_err | mape | mean_log_ratio | implied_scale_mult | effective_total_scale | mean_alt_km | mean_p107 | mean_em |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overlap (2004-08 to 2005-07) | 16410 | -11.341 | -14.132 | 26.823 | 23.558 | -0.167 | 1.182 | 1.498 | 376.004 | 99.612 | 1.347 |
| Period 1 (2002-05 to 2004-07) | 37441 | -10.206 | -13.649 | 28.131 | 23.897 | -0.155 | 1.168 | 1.480 | 404.980 | 135.242 | 1.573 |
| Period 2 (2005-08 to 2009-07) | 64412 | -3.493 | -7.322 | 29.608 | 23.133 | -0.081 | 1.085 | 1.374 | 350.665 | 74.735 | 0.922 |

### Year-by-Year Summary
| year | n | mean_pct_err | median_pct_err | std_pct_err | mape | mean_log_ratio | implied_scale_mult | effective_total_scale | mean_alt_km | mean_p107 | mean_em |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2002.000 | 10992.000 | -21.679 | -24.043 | 21.880 | 26.486 | -0.283 | 1.327 | 1.681 | 413.156 | 170.700 | 1.438 |
| 2003.000 | 16748.000 | -8.911 | -10.513 | 24.638 | 21.008 | -0.131 | 1.140 | 1.445 | 407.646 | 128.017 | 1.720 |
| 2004.000 | 16736.000 | -3.635 | -7.824 | 31.512 | 24.317 | -0.089 | 1.093 | 1.385 | 387.391 | 106.775 | 1.369 |
| 2005.000 | 16383.000 | -14.260 | -16.620 | 25.755 | 23.994 | -0.200 | 1.222 | 1.548 | 367.038 | 91.342 | 1.356 |
| 2006.000 | 16132.000 | 1.831 | -1.971 | 31.632 | 24.191 | -0.030 | 1.030 | 1.305 | 364.063 | 79.984 | 0.991 |
| 2007.000 | 16708.000 | 1.440 | -1.871 | 30.212 | 23.153 | -0.030 | 1.031 | 1.306 | 354.467 | 73.008 | 0.898 |
| 2008.000 | 16365.000 | -5.785 | -10.094 | 28.813 | 22.816 | -0.104 | 1.109 | 1.405 | 339.498 | 68.952 | 0.849 |
| 2009.000 | 8199.000 | -8.553 | -11.508 | 25.952 | 21.690 | -0.129 | 1.137 | 1.441 | 329.739 | 69.493 | 0.705 |

## 3. Missing Cycles & Sinusoidal Patterns
### A. Top Discovered Time-Series Periods (Daily Lomb-Scargle)
| period_days | daily_ls_power | amplitude_pct | r2_full_pct | possible_match |
| --- | --- | --- | --- | --- |
| 26.442 | 0.048 | 5.698 | 1.586 | Solar rotation / Carrington (27 d) |
| 393.432 | 0.040 | 5.236 | 1.318 | Annual (365.25 d) |
| 9.015 | 0.031 | 4.737 | 1.103 | Solar rotation 3rd harmonic (9 d) |
| 245.744 | 0.021 | 3.612 | 0.646 | CHAMP MLT 24h precession (~262 d) |
| 281.823 | 0.016 | 3.332 | 0.553 | CHAMP MLT 24h precession (~262 d) |
| 326.067 | 0.013 | 2.862 | 0.408 | Unmatched / multi-year or beat period |
| 571.525 | 0.012 | 2.657 | 0.353 | Unmatched / multi-year or beat period |
| 21.200 | 0.011 | 2.688 | 0.366 | Unmatched / multi-year or beat period |
| 13.538 | 0.011 | 2.799 | 0.392 | Solar rotation 2nd harmonic (13.5 d) |
| 24.528 | 0.009 | 2.455 | 0.303 | Unmatched / multi-year or beat period |

### B. Known Physical & Orbital Cycles Tested
| cycle | period_days | amplitude_pct | r2_log_residual_pct |
| --- | --- | --- | --- |
| Solar rotation 3rd harmonic (9 d) | 9.000 | 4.049 | 0.812 |
| Annual (365.25 d) | 365.250 | 2.873 | 0.419 |
| Biennial / multi-year (~730 d) | 730.500 | 2.647 | 0.347 |
| Solar rotation 2nd harmonic (13.5 d) | 13.500 | 2.411 | 0.292 |
| Solar rotation / Carrington (27 d) | 27.000 | 2.365 | 0.284 |
| Terannual (121.75 d) | 121.750 | 1.770 | 0.157 |
| Semiannual (182.6 d) | 182.625 | 1.691 | 0.147 |
| CHAMP MLT 12h precession (~131 d) | 131.000 | 1.632 | 0.133 |
| CHAMP MLT 24h precession (~262 d) | 262.000 | 0.783 | 0.032 |
| Semidiurnal UT (12 h) | 0.500 | 0.618 | 0.020 |
| Diurnal UT (24 h) | 1.000 | 0.476 | 0.012 |
| Solar rotation 2nd cycle (54 d) | 54.000 | 0.292 | 0.004 |

### C. Residual Harmonics in Model Coordinates (DOY, MLT, LST, UT, Lat, Lon)
| coordinate | period | harmonics_tested | total_r2_pct | dominant_harmonic | dominant_amp_pct | dominant_r2_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Geographic Latitude | 180.000 | 6 | 9.690 | k=1 (period=180.00) | 13.677 | 8.439 |
| Day of Year (DOY) | 365.250 | 4 | 0.739 | k=1 (period=365.25) | 2.873 | 0.419 |
| Magnetic Local Time (MLT) | 24.000 | 4 | 0.633 | k=1 (period=24.00) | 3.372 | 0.560 |
| Local Solar Time (LST) | 24.000 | 4 | 0.262 | k=1 (period=24.00) | 1.718 | 0.152 |
| Geographic Longitude | 360.000 | 4 | 0.037 | k=1 (period=360.00) | 0.572 | 0.017 |
| Universal Time (UT) | 24.000 | 4 | 0.032 | k=2 (period=12.00) | 0.618 | 0.020 |

## 4. Single-Factor Residual Drivers
| factor | pearson_r_log | spearman_rho_log | nonlinear_r2_pct | binned_bias_swing_pct | min_bin_mean_pct | max_bin_mean_pct | max_bin_mape |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Geographic Latitude (deg) | -0.117 | -0.116 | 9.583 | 23.969 | -22.777 | 1.192 | 31.267 |
| Em 12h rolling mean (mV/m) | -0.291 | -0.284 | 8.615 | 27.048 | -23.146 | 3.902 | 28.795 |
| Absolute Latitude \|lat\| (deg) | -0.277 | -0.266 | 8.353 | 17.917 | -17.624 | 0.293 | 31.989 |
| Mission Time (days) | 0.126 | 0.126 | 6.099 | 29.326 | -20.812 | 8.515 | 26.872 |
| Em change vs 6h mean (onset/recovery) | 0.200 | 0.203 | 5.632 | 21.438 | -23.066 | -1.627 | 28.525 |
| 81-day avg F10.7 (sfu) | -0.162 | -0.127 | 5.566 | 26.113 | -21.236 | 4.877 | 26.349 |
| Em 6h rolling mean (mV/m) | -0.221 | -0.205 | 4.740 | 19.714 | -19.238 | 0.476 | 27.435 |
| Solar flux P10.7 (sfu) | -0.170 | -0.135 | 3.929 | 23.551 | -20.407 | 3.144 | 25.891 |
| Daily F10.7 (sfu) | -0.170 | -0.141 | 3.207 | 19.300 | -20.027 | -0.728 | 25.343 |
| Altitude (km) | -0.122 | -0.120 | 2.584 | 15.103 | -15.274 | -0.170 | 26.623 |
| Short-term F10.7 spike (daily - 81d) | -0.058 | -0.060 | 0.923 | 10.117 | -14.196 | -4.079 | 25.547 |
| Day of Year (DOY) | -0.044 | -0.046 | 0.812 | 10.922 | -11.107 | -0.185 | 27.341 |
| Magnetic Local Time (h) | 0.044 | 0.029 | 0.623 | 5.808 | -9.004 | -3.196 | 27.111 |
| Merging electric field Em (mV/m) | -0.065 | -0.037 | 0.416 | 5.914 | -10.615 | -4.701 | 24.968 |
| Geographic Longitude (deg) | -0.008 | -0.009 | 0.037 | 2.390 | -7.915 | -5.525 | 24.066 |

## 5. Geomagnetic Regimes & Heating Delay / Lag
- **Strongest lag correlation (all data)**: lag = `+8.0 h`, `r = -0.276`
- **Strongest lag correlation (Em > 2.5 mV/m)**: lag = `+7.0 h`, `r = -0.255`

### A. By Geomagnetic Activity Regime
| regime | n | mean_em | mean_pct_err | median_pct_err | std_pct_err | mape | mean_log_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Very Quiet (<0.5) | 37725 | 0.228 | -6.164 | -10.153 | 28.988 | 23.372 | -0.110 |
| Quiet (0.5-1.0) | 27593 | 0.737 | -4.890 | -8.816 | 29.574 | 23.435 | -0.097 |
| Moderate (1.0-2.0) | 32099 | 1.430 | -6.914 | -10.406 | 28.474 | 23.149 | -0.117 |
| Unsettled (2.0-3.5) | 15925 | 2.578 | -9.284 | -11.867 | 27.692 | 23.104 | -0.144 |
| Active (3.5-6.0) | 4184 | 4.263 | -9.600 | -12.462 | 31.184 | 25.591 | -0.161 |
| Storm (6.0-10.0) | 581 | 7.263 | -22.015 | -26.828 | 31.215 | 32.378 | -0.325 |
| Severe Storm (>10) | 156 | 15.838 | -19.129 | -31.773 | 41.587 | 39.335 | -0.331 |

### B. Storm Onset vs Peak vs Recovery
| storm_phase | n | mean_em | mean_em_6h | mean_pct_err | median_pct_err | mape |
| --- | --- | --- | --- | --- | --- | --- |
| Onset / Rising Em (Em > 6h mean + 0.75) | 6839 | 3.940 | 2.280 | -3.760 | -6.556 | 23.433 |
| Recovery / Falling Em (Em < 6h mean - 0.75) | 3047 | 2.050 | 3.790 | -30.952 | -33.332 | 34.228 |
| Sustained / Peak (\|Em - 6h mean\| <= 0.75) | 6418 | 3.076 | 2.995 | -17.388 | -19.240 | 25.178 |

## 6. Missing 2D Physical Couplings (Non-Separable Effects)
CH-Therm-2018 multiplies independent 1D factors $f_1(h) f_2(P_{10.7}) f_3(\text{DOY}) f_4(\text{MLT}) f_5(\text{lat}) f_6(\text{lon}) f_7(E_m)$. `pure_interaction_gain_pct` measures variance explained purely by 2D coupling beyond what both 1D factors explain separately.

| interaction | r2_additive_pct | r2_joint_2d_pct | pure_interaction_gain_pct | grid_bias_swing_pct |
| --- | --- | --- | --- | --- |
| Latitude x Day of Year (Hemisphere Season) | 10.298 | 24.927 | 14.630 | 59.113 |
| MLT x Latitude (Diurnal-Latitudinal Bulge) | 10.146 | 19.289 | 9.142 | 54.090 |
| Day of Year x Solar Flux P10.7 (Semiannual Scaling) | 4.215 | 8.025 | 3.810 | 44.077 |
| Mission Time x Altitude (Period Drift) | 6.106 | 8.597 | 2.491 | 46.468 |
| MLT x Day of Year (Seasonal Local Time) | 1.431 | 3.538 | 2.107 | 33.856 |
| Altitude x Solar Flux P10.7 (Variable Scale Height) | 3.908 | 5.276 | 1.368 | 38.908 |
| MLT x Solar Flux P10.7 (Diurnal Amplitude) | 3.987 | 5.047 | 1.060 | 28.983 |
| Em x Em 6h Rolling Mean (Storm Memory) | 6.972 | 7.166 | 0.194 | 39.860 |
| \|Latitude\| x Em (Auroral Heating Profile) | 8.711 | 8.888 | 0.177 | 24.934 |
| Altitude x Em (Storm Scale Height) | 2.557 | 2.718 | 0.161 | 18.879 |

## 7. Worst Multi-Day Error Episodes
| start_date | end_date | days | peak_daily_mape | mean_pct_err | direction | max_em | mean_em | mean_p107 | mean_alt_km | likely_regime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2008-08-25 | 2008-08-26 | 2 | 74.81 | 67.91 | Overpredict | 0.96 | 0.37 | 67.99 | 335.34 | Deep solar minimum |
| 2008-09-13 | 2008-09-14 | 2 | 64.72 | 59.44 | Overpredict | 2.17 | 0.49 | 67.71 | 335.64 | Deep solar minimum |
| 2006-08-10 | 2006-08-17 | 8 | 63.09 | 45.37 | Overpredict | 2.72 | 0.64 | 84.26 | 367.09 | Quiet/moderate seasonal or calibration anomaly |
| 2004-01-04 | 2004-01-29 | 24 | 55.12 | 10.52 | Overpredict | 10.32 | 2.11 | 110.48 | 396.09 | Geomagnetic storm |
| 2005-05-15 | 2005-05-15 | 1 | 55.08 | -34.55 | Underpredict | 29.06 | 6.02 | 100.79 | 369.39 | Geomagnetic storm |
| 2008-07-02 | 2008-07-04 | 2 | 55.05 | 22.48 | Overpredict | 1.37 | 0.32 | 67.98 | 339.56 | Deep solar minimum |
| 2006-07-18 | 2006-07-24 | 7 | 54.87 | 40.18 | Overpredict | 2.40 | 0.51 | 77.68 | 367.66 | Quiet/moderate seasonal or calibration anomaly |
| 2008-06-11 | 2008-06-14 | 3 | 53.04 | 34.04 | Overpredict | 5.42 | 0.69 | 68.68 | 340.30 | Deep solar minimum |
| 2005-08-24 | 2005-08-25 | 2 | 48.33 | -38.83 | Underpredict | 19.63 | 3.12 | 94.06 | 364.34 | Geomagnetic storm |
| 2004-07-25 | 2004-07-27 | 2 | 47.90 | -43.40 | Underpredict | 21.75 | 10.11 | 123.82 | 386.45 | Geomagnetic storm |
| 2008-07-09 | 2008-07-11 | 2 | 47.50 | 31.35 | Overpredict | 2.13 | 0.50 | 67.99 | 339.12 | Deep solar minimum |
| 2005-09-01 | 2005-09-01 | 1 | 47.00 | -47.00 | Underpredict | 2.74 | 0.99 | 85.71 | 363.71 | Quiet/moderate seasonal or calibration anomaly |

## 8. How Much of the Remaining Error is Systematic vs Noise?
- **Blocked held-out R² (all features incl. mission time)**: `60.7%` of remaining log-error variance is systematic/predictable.
- **Blocked held-out R² (physical state & lags only, no raw time)**: `58.4%`.
- **Test-set MAPE**: `23.78%` raw -> `15.92%` with physics-only residual model -> `15.60%` with full residual model.

### Feature Permutation Importance (Held-Out Blocks)
| feature | importance_r2_drop_pct | std_pct |
| --- | --- | --- |
| Latitude | 61.384 | 0.725 |
| Em 24h rolling mean | 36.670 | 0.409 |
| Day of Year | 28.406 | 0.313 |
| Mission Time (trend/drift) | 15.295 | 0.232 |
| Magnetic Local Time | 13.876 | 0.227 |
| Em change (onset/recovery) | 3.932 | 0.070 |
| Universal Time | 2.954 | 0.075 |
| Solar flux P10.7 | 2.138 | 0.087 |
| Merging E-field Em | 1.470 | 0.059 |
| Altitude (km) | 1.082 | 0.035 |
| Longitude | 0.920 | 0.040 |
| F10.7 short-term spike | 0.675 | 0.090 |
| Em 6h rolling mean | 0.587 | 0.049 |
