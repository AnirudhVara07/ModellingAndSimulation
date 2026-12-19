# CHAMP satellite modelling and simulation

Aryan, Joe & Sunny

This project compares CH-Therm-2018 neutral density, atmospheric drag and orbital altitude with CHAMP observations. The processed mission data is included. See [REVIEW.md](REVIEW.md) for file moves, verification and modelling questions.

## Run on Windows

Unzip the project and open PowerShell in the CHAMP folder containing main.py. These commands use a separate Python 3.12 environment and need no activation script.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The console shows stage progress, saves outputs/density_results.csv and opens the explorer. Press Ctrl+C in the terminal to stop Streamlit. The percentages mark stages and do not estimate time remaining.

## Other commands

Use the environment's Python for each command below. On Windows you can substitute .\.venv\Scripts\python.exe for python. On Linux or macOS create a virtual environment with python3.12 -m venv .venv, activate it with source .venv/bin/activate and run python -m pip install -r requirements.txt.

| Command | Purpose |
|---|---|
| `python main.py --no-ui` | Run the models and print a summary |
| `python main.py --no-ui --diagnostics --plots` | Also rebuild the five diagnostic plots, five tables and report, then display the two original Matplotlib plots |
| `python main.py --help` | See extraction, path, port and stochastic options |
| `python -m streamlit run explorer.py` | View a saved run, upload a CSV, filter, optimise and export |
| `python -m champ.diagnostics --help` | Analyse existing results with optional error and altitude filters |
| `python -m unittest discover -s tests -v` | Check the included full mission and short-window cases |

The optional diagnostics use a spectral search and machine learning and can take longer than the simulation. For the comparison run we set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. On PowerShell use `$env:OMP_NUM_THREADS="1"` and `$env:OPENBLAS_NUM_THREADS="1"` before launching Python.

## Data and model flow

1. Load data/processed_champ_data.csv. The small data/data.csv file only demonstrates the viewer.
2. Filter invalid records and evaluate CH-Therm-2018 with both calibration periods and their overlap. Inputs include altitude in metres, UTC, magnetic local time in hours, angles in degrees, F10.7 and its centred 81-day mean in sfu, and the merging field in mV/m.
3. Compute drag magnitude in m/s² with SP3 positions converted from km to metres and velocities in m/s. With no orbit vectors, this step adds no drag columns.
4. Integrate the mean altitude twice using predicted and observed density in kg/m³. Apply the original boosts, eccentricity, oblateness and J2 terms. The default log-density noise uses a 300 s correlation time, standard deviation 0.05 and seed 42.
5. Save all modelled rows. The summary excludes absolute density percentage errors above 150%. Generated outputs are ignored by Git but included in this download.

For a separate run, use `python main.py --no-ui --seed 17 --output outputs/seed17.csv`. The default viewer opens the requested output first. The diagnostics directory is shared across runs. Use `python -m champ.diagnostics --input outputs/seed17.csv --output-dir outputs/seed17` to keep a separate report.

## Optional raw archive

Only extraction requires the separately downloaded archive. Place monthly .nc files under champ_data/TND_IGG_NetCDF/, uncompressed .sp3 files under champ_data/Orbit_SP3_L06/ and yearly omni2_YYYY.dat files under champ_data/space_weather/OMNI2_hourly/. Use `python -m streamlit run catalogue.py` for inventory and previews and `python -m streamlit run extract.py` to choose files or download a processed CSV.

The flags --extract, --start, --end and --cadence trigger extraction and write to the input path. Use a separate input path to protect the included full mission and keep the regression tests reproducible.

```sh
python main.py --start 2003-10-27 --end 2003-11-02 --input data/window.csv --output outputs/window.csv --no-ui
```

The default extraction spans 2002-05-01 to 2009-08-01 at 1,800 seconds. Windows of 14 days or less default to 30 seconds. TND samples are averaged in 30-second bins with a circular longitude mean, then combined with SP3 epochs. OMNI2 supplies solar flux, solar wind speed and IMF By/Bz for the weighted merging field.

Original project sources include [Xiong et al. (2018)](https://angeo.copernicus.org/articles/36/1141/2018/), [NASA OMNI2](https://omniweb.gsfc.nasa.gov/html/ow_data.html) and the [OMNI2 record format](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text).
