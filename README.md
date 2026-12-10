# CHAMP orbit and density explorer

This project includes a Streamlit app for browsing CHAMP archive files and exploring TND-IGG density/position data and L06 SP3 orbit position/velocity data.

## Run locally

Install the app dependencies:

```powershell
python -m pip install -r requirements_streamlit.txt
```

Place the CHAMP data folder beside the app files using this layout:

```text
champ_data/
  TND_IGG_NetCDF/
  Orbit_SP3_L06/
```

Then start Streamlit from this project folder:

```powershell
python -m streamlit run streamlit_test.py
```

The app combines the monthly TND files covered by the chosen date range. For SP3, it reads the position and velocity records. Velocity components are graphed in m/s, and overall speed is calculated from the components. Selected data can be previewed as a pandas DataFrame and downloaded as CSV.

The CHAMP archive itself is not included in this Git repository; it is large and should remain in the local `champ_data` folder. `data.csv` is a small sample simulation dataset.
