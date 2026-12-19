# Modelling and Simulation

**Aryan, Joe & Sunny** are modelling how thermospheric density and atmospheric drag affect CHAMP's altitude and orbital motion.

The project separates data preparation, modelling, and visualization, with `main.py` orchestrating everything:

- `main.py` runs the full pipeline end-to-end (extracts CHAMP + NASA OMNI2 data if needed, runs the CH-Therm-2018 density model, computes atmospheric drag acceleration and orbital altitude decay, saves `density_results.csv`, and launches the Satellite Data Explorer).
- `champ_data_processing.py` contains reusable CHAMP extraction, SP3/TND merging, and readable CSV helpers. It does not use Streamlit.
- `density_model.py`, `density_simulation.py`, `calculate_drag.py`, and `altitude_decay.py` implement the thermospheric density, drag acceleration, and stochastic orbital altitude decay models.
- `streamlit_extract.py` selects a product and date range, calls the processing functions, and downloads or saves a processed CSV.
- `streamlit_test.py` (Satellite Data Explorer) reads `density_results.csv`, `processed_champ_data.csv`, or `data.csv` to compare our model against CHAMP observations (density, altitude decay, drag acceleration), inspect a 3D orbit, and export filtered CSVs.

## Install

```powershell
python -m pip install -r requirements_streamlit.txt
```

## Run everything (`main.py`)

```powershell
python main.py
```

Optional arguments:

- `python main.py --extract` — force fresh extraction of the full usable CHAMP + CH-Therm-2018 mission (`2002-05-01` to `2009-08-01`, 30-minute cadence).
- `python main.py --start 2003-10-27 --end 2003-11-02` — extract and simulate a specific window (automatically uses full 30-second resolution for spans ≤ 14 days).
- `python main.py --cadence 900` — override sampling cadence in seconds (e.g. `30`, `900`, `1800`, `3600`).
- `python main.py --no-ui` — run the full simulation pipeline and save `density_results.csv` without opening Streamlit.

## Extract and merge CHAMP data

Put the downloaded archive in `champ_data/`, beside these scripts. Start the extraction app:

```powershell
python -m streamlit run streamlit_extract.py
```

Choose TND, SP3, or combined data, set the date range, and the app automatically uses every source file overlapping the chosen range. The default output fields are selected for you. Keep original resolution or choose a points-per-interval sampling rate in seconds, minutes, hours, days, months, or years. Then download the CSV or save `processed_champ_data.csv` beside the scripts for the viewer.

Extraction groups TND readings into 30-second intervals by averaging the numeric values in each interval. Combined extraction joins each average to the SP3 position and velocity record in the same interval. TND-only extraction uses the same 30-second averages; SP3-only extraction keeps the SP3 30-second records. TND's magnetic local time is included. Daily F10.7 and its centered 81-day average come from NASA OMNI2. The merging electric field is derived from OMNI2's hourly solar-wind speed and GSM IMF By/Bz using the CH-Therm-2018 coupling formula and its preceding 3-hour weighted average. These inputs are joined automatically when the yearly files are present in `champ_data/space_weather/OMNI2_hourly/`. CSV headings are made readable.

The downloaded OMNI2 files cover 2000–2010 and occupy about 30.16 MiB (0.032 GB). NASA OMNI2 source and record-format documentation: https://omniweb.gsfc.nasa.gov/html/ow_data.html and https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text. The merging-field equation and averaging method follow Xiong et al. (2018): https://angeo.copernicus.org/articles/36/1141/2018/.

## View processed data

Start the viewer separately:

```powershell
python -m streamlit run streamlit_test.py
```

It opens `processed_champ_data.csv` automatically when present, otherwise it uses the included `data.csv` sample. You can also upload another CSV. The viewer provides range filters, interval sampling, selected-reading graphs, statistics, CSV download, and a 3D view when position fields are available.

The raw CHAMP archive is local and is not stored in Git.



