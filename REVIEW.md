# CHAMP refactoring and verification

The default simulation reproduced all 118,701 rows and 24 columns of a fresh run of the uploaded Python code byte for byte. This establishes reproducibility on the tested environment. Physical validity requires separate assessment.

## Structure before and after

The original root contained the scripts, all three CSVs, installation notes and an output folder. The table maps every original file or group to its new location. All paths are relative to the project root.

| Before | After | Reason |
|---|---|---|
| main.py | main.py and champ/pipeline.py | Keep CLI flags and launching separate from model execution. The explorer now calls the same run_models function as the CLI. |
| champ_data_loader.py | champ/loader.py | NetCDF and SP3 reading and inventory. Skip finite-difference speed when velocity vectors are supplied. |
| champ_data_processing.py | champ/processing.py and champ/columns.py | Separate archive merging, weather and sampling from CSV labels and aliases. |
| density_model.py | champ/density.py | Keep empirical parameter tables with their equations. Share the seven factors, domain limits and period evaluation. |
| density_simulation.py | champ/simulation.py and champ/plots.py | Group filtering, error metrics and comparisons. Move standalone plotting behind --plots. |
| calculate_drag.py | champ/drag.py | Share atmosphere-relative velocity and projected area between scalar and batch calculations. Remove debug array prints. |
| altitude_decay.py | champ/altitude.py, champ/optimisation.py and champ/plots.py | Separate preparation, noise, integration, oscillations, parameter fitting and plotting. |
| error_diagnostics.py | champ/diagnostics.py | Keep optional analysis independent of normal runs. Run with python -m champ.diagnostics. |
| streamlit_test.py | explorer.py, champ/charts.py, champ/view_data.py and champ/optimisation.py | Separate dashboard controls, four comparison tabs, chart preparation and density fitting. |
| streamlit_test - Copy.py | catalogue.py | Retain the distinct archive inventory and source preview app. |
| streamlit_extract.py | extract.py | Keep the archive extraction app and shared field defaults. |
| Repeated definitions in several scripts | champ/config.py and champ/columns.py | One source for paths, dates, SI constants, bounds, manoeuvres, noise defaults and CSV schema. |
| processed_champ_data.csv and data.csv | data/ | Both inputs copied unchanged. |
| density_results.csv and diagnostics_output/ | outputs/density_results.csv and outputs/diagnostics/ | Regenerated from the included processed mission. Historical outputs remain in the uploaded ZIP. |
| requirements_streamlit.txt | requirements.txt | Record the nine tested direct dependency versions, including previously omitted SciPy, Matplotlib and scikit-learn. |
| README.md and .gitignore | README.md and .gitignore | Update commands, paths and generated-file exclusions. |
| New files | champ/__init__.py, tests/test_simulation.py, tests/baseline_samples.csv and REVIEW.md | Importable package, regression checks and comparison record. |

The top level now has four launchers, documentation and installation files. The folders are champ/ for reusable Python, data/ for inputs, outputs/ for results and tests/ for regression checks. Optional champ_data/ still sits alongside main.py. Old script paths and Python imports need updating according to the table.

## Consolidated work

- run_full_pipeline now calls run_models. Both extraction paths call select_model_fields. The viewer and extractor share sampling within each interval.
- The original nested SDE became log_density_error. It generates the same normal draws in order, vectorises the independent coefficients and retains the sequential recurrence. prepare_altitude_data filters and sorts once per required set of density columns. The two density series may have different missing samples.
- Both public optimisation functions use one six-pass search with 15 candidates per pass. Each seeded search reuses its time grid, perturbed density and manoeuvres. The original separate reference curves, five-significant-figure rounding, output keys and progress callbacks remain. Unseeded searches still draw fresh noise.
- Removed the overwritten scaling adjustment, unused constant_term and imports, redundant dataframe copies and the friendly_name wrapper. The effective density multiplier remains 1.267. Shared empty-statistics handling retains the original keys.
- The explorer reports failed optional comparisons instead of silently suppressing them. Its reboost caption now describes the existing scheduled boosts. CLI progress tracks model stages. The default model, initialisation windows, integration method and solver settings are unchanged.

## Numerical comparison

Python 3.12.16 on Linux, default seed 42, tau 300 s and sigma 0.05. The original command was `python main.py --no-ui --output ../baseline.csv` from the extracted source folder. The refactored command was `python main.py --no-ui --plots --diagnostics` with a non-interactive plotting backend. Both used the same 126,449-row processed input. The run spans 1 May 2002 00:00 through 31 July 2009 23:30 UTC.

| Quantity | Original run | Refactored run |
|---|---:|---:|
| Modelled rows | 118,701 | 118,701 |
| Rows in summary | 118,263 | 118,263 |
| Mean observed density (kg/m³) | 3.059e-12 | 3.059e-12 |
| Mean predicted density (kg/m³) | 2.595e-12 | 2.595e-12 |
| Density RMSE (kg/m³) | 1.238e-12 | 1.238e-12 |
| Density MAPE | 23.43% | 23.43% |
| Density R² | 0.524 | 0.524 |
| Drag RMSE (m/s²) | 1.307e-07 | 1.307e-07 |
| Observed final altitude (km) | 322.811 | 322.811 |
| Final altitude with predicted density (km) | 360.504 | 360.504 |
| Final altitude with observed density (km) | 336.948 | 336.948 |
| Model altitude change (m) | −39,363.6 | −39,363.6 |

The values above use the console precision. A binary comparison of the complete CSVs found zero differences. Both files had SHA-256 digest `0f7ae20dc0d5c10fd676f1a6edccf3a06e16148cdcbdb0ec1b00fe457a5f0de0`. Line endings and floating-point implementations can differ across platforms.

**Historical output warning.** The CSV originally inside the upload differs from a fresh execution of its own source. The maximum absolute row-wise difference in model altitude was about 25.30 km and in the observed-density trajectory about 38.13 km. The cause is unconfirmed. Use the fresh original execution as the reference for code changes. Keep the upload if coursework figures used those historical results.

## Verification coverage

- The five diagnostic PNGs and five CSV tables matched the original rerun byte for byte. Only the input pathname changed in the Markdown report.
- All six combinations of altitude and cumulative-decay objectives with area, mass and drag coefficient produced identical candidate tables, summary values and progress callbacks on the first 150 baseline rows. Scalar density checks covered both calibration periods and their overlap. Checks also covered scalar drag, duplicate and unsorted timestamps, a custom burn, noise settings and oscillations on and off.
- Four included unittest cases check mission dimensions and 14 original reference rows, optimiser behaviour, seed repeatability, duplicates and invalid correlation time. They use the included mission CSV. After a deliberate change to inputs or physics, review the reference before updating any expectations.
- Streamlit tests loaded the explorer, four tabs, ten Vega-Lite charts and one Plotly chart. The altitude filter and optimiser were exercised. The launcher returned a healthy server response. Plotting was run headlessly. An interactive visual review of every control on Windows was outside this test.
- The original raw archive was absent. A synthetic test used 36 TND observations, 12 SP3 epochs and hourly OMNI2 inputs. The original and refactored CLI produced identical processed and modelled CSVs. Catalogue and extraction app checks passed with these files. Constant synthetic values made correlation undefined, as expected. Real archive extraction remains unverified.
- Compilation, import and unused-name checks passed. The dependency list resolved against the installed environment. A fresh Windows installation was not tested. No speedup factor was measured.

## Modelling questions left unchanged

1. The directional drag calculation uses C_D = 2.2 with projected area. The altitude ODE uses C_D = 2.5 with fixed area 0.7425 m². Confirm whether the two calibrations are intentional. The observed-density drag series is calculated from measured density and the same drag law, so it is not an independent accelerometer validation.
2. The density model uses observed altitude, and the oscillation model uses observed latitude when available. The simulation therefore depends on measured trajectory inputs. The mean initial height also uses the first day or first 5,600 seconds, so the plotted start can differ from the first measurement.
3. Check the four assumed reboost dates and heights against mission records. Eccentricity relaxation restarts at the beginning of each selected window. A window rerun can legitimately differ from a slice of the full trajectory.
4. The altitude optimiser compares mean simulated height with instantaneous observed altitude. The cumulative optimiser uses a separate observed-density reference. Only the ratio C_D times area divided by mass enters the mean decay equation, so fitting one parameter does not independently establish all three.
5. The viewer tests density offsets against zero using NumPy's default absolute tolerance. An offset of order 1e-12 kg/m³ can be treated as zero. Changing this would affect displayed results. The default run uses zero offset.
6. The 150% cutoff excludes 438 rows from summary metrics. Retain that qualification when quoting the errors. The adaptive solver also retains its default tolerances and no explicit maximum step. A separate convergence study could assess sensitivity to short density variations.
