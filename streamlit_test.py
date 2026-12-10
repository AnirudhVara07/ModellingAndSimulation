from calendar import monthrange
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st

from champ_data_loader import (
    build_inventory,
    load_sp3_dataframe,
    load_tnd_dataframe,
    summarize_inventory,
)


DEFAULT_DATA_ROOT = Path(__file__).parent / "champ_data"

st.set_page_config(page_title="CHAMP data explorer", layout="wide")
st.title("CHAMP data explorer")
st.caption("Browse CHAMP files and explore their data as a pandas DataFrame, CSV, and graphs.")


@st.cache_data(ttl=60, show_spinner="Scanning CHAMP data folders…")
def load_inventory(folder: str, include_extras: bool) -> pd.DataFrame:
    return build_inventory(folder, include_extras)


@st.cache_data(show_spinner="Reading TND month…")
def read_tnd_month(file_path: str) -> pd.DataFrame:
    return load_tnd_dataframe(file_path)


@st.cache_data(show_spinner="Reading SP3 file…")
def read_sp3_file(file_path: str) -> pd.DataFrame:
    return load_sp3_dataframe(file_path)


def get_tnd_month(path: Path):
    """Get the year and month from a filename such as ..._2002-05.nc."""
    match = re.search(r"(\d{4})-(\d{2})\.nc$", path.name, re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1)


def month_end(year: int, month: int) -> datetime:
    last_day = monthrange(year, month)[1]
    return datetime(year, month, last_day, 23, 59, 59)


with st.sidebar:
    st.header("Data location")
    data_root_text = st.text_input("CHAMP data folder", str(DEFAULT_DATA_ROOT))
    include_extra = st.checkbox(
        "Include files from the interrupted full GFZ mirror",
        value=False,
    )
    refresh = st.button("Refresh file inventory")


if "champ_inventory_refresh" not in st.session_state:
    st.session_state.champ_inventory_refresh = 0

if refresh:
    st.session_state.champ_inventory_refresh += 1


root = Path(data_root_text).expanduser()

if not root.is_dir():
    st.error(f"Data folder not found: {root}")
    st.info("Choose the folder containing TND_IGG_NetCDF and Orbit_SP3_L06.")
    st.stop()


# File inventory
inventory = load_inventory(str(root), include_extra)

if inventory.empty:
    st.warning("No CHAMP files were found in this folder.")
    st.stop()

summary = summarize_inventory(inventory)

st.subheader("Dataset summary")
st.dataframe(summary, width="stretch", hide_index=True)

with st.expander("Coverage notes"):
    st.markdown(
        """
        - **TND-IGG:** Density, altitude, and position at 10-second intervals.
        - **L06 SP3:** Satellite orbit position records at 30-second intervals.
        - **MR:** 1 Hz GPS occultation observations; these are not the orbit velocity series.
        - Files marked `.part` are incomplete and should not be processed.
        """
    )


# Filter and display the file list
st.subheader("Files")

products = ["All products", *summary["product"].tolist()]
selected_product = st.selectbox("Filter files by product", products)
search = st.text_input("Search file name or path")

if selected_product == "All products":
    file_view = inventory
else:
    file_view = inventory[inventory["product"] == selected_product]

if search.strip():
    query = search.strip().casefold()
    file_view = file_view[
        file_view["file"].str.casefold().str.contains(query, na=False)
        | file_view["path"].str.casefold().str.contains(query, na=False)
    ]

st.caption(f"{len(file_view):,} matching files")
st.dataframe(file_view.head(1000), width="stretch", hide_index=True, height=400)

st.download_button(
    "Download file list as CSV",
    data=file_view.to_csv(index=False).encode("utf-8"),
    file_name="champ_file_inventory.csv",
    mime="text/csv",
)


# Science data explorer
st.divider()
st.header("Science data explorer")

tnd_folder = root / "TND_IGG_NetCDF"
sp3_folder = root / "Orbit_SP3_L06"

tnd_files = sorted(tnd_folder.glob("*.nc")) if tnd_folder.is_dir() else []
sp3_files = sorted(sp3_folder.glob("*.sp3")) if sp3_folder.is_dir() else []

data_sources = []

if tnd_files:
    data_sources.append("TND density and position")

if sp3_files:
    data_sources.append("SP3 orbit position")

if not data_sources:
    st.warning("No TND NetCDF or extracted SP3 files were found.")
    st.stop()

data_source = st.radio("Data source", data_sources, horizontal=True)


# TND: choose a date range spanning all available monthly files,
# then combine the monthly files that overlap that range.
if data_source == "TND density and position":
    dated_files = [
        (path, get_tnd_month(path))
        for path in tnd_files
    ]
    dated_files = [
        (path, year_month)
        for path, year_month in dated_files
        if year_month is not None
    ]

    if not dated_files:
        st.error("Could not find YYYY-MM dates in the TND filenames.")
        st.stop()

    first_year, first_month = dated_files[0][1]
    last_year, last_month = dated_files[-1][1]

    min_date = month_start(first_year, first_month)
    max_date = month_end(last_year, last_month)

    if min_date < max_date:
        start_time, end_time = st.slider(
            "TND date range across available months",
            min_value=min_date,
            max_value=max_date,
            value=(min_date, max_date),
            format="YYYY-MM-DD",
        )
    else:
        start_time, end_time = min_date, max_date
        st.caption(f"Only one TND month is available: {min_date:%Y-%m}")

    files_in_range = []
    for path, (year, month) in dated_files:
        file_start = month_start(year, month)
        file_end = month_end(year, month)

        if file_start <= end_time and file_end >= start_time:
            files_in_range.append(path)

    if not files_in_range:
        st.warning("No TND monthly files overlap the selected date range.")
        st.stop()

    st.caption(f"Combining {len(files_in_range)} monthly TND file(s).")

    try:
        monthly_frames = [
            read_tnd_month(str(path))
            for path in files_in_range
        ]
        science = pd.concat(monthly_frames, ignore_index=True)
    except Exception as error:
        st.error(f"Could not read the TND files: {error}")
        st.stop()

    csv_name = "champ_tnd_selected_data.csv"


# SP3: select one orbit file.
else:
    selected_file = st.selectbox(
        "SP3 orbit file",
        sp3_files,
        format_func=lambda path: path.name,
    )

    try:
        science = read_sp3_file(str(selected_file))
    except Exception as error:
        st.error(f"Could not read the SP3 file: {error}")
        st.stop()

    csv_name = f"{selected_file.stem}_selected.csv"


if science.empty:
    st.warning("The selected date range contains no readable data.")
    st.stop()


# Use comparable timestamps for both sources.
science["time"] = pd.to_datetime(
    science["time"],
    utc=True,
).dt.tz_localize(None)

science = science.sort_values("time").reset_index(drop=True)

# Apply the date range to the combined TND data.
if data_source == "TND density and position":
    filtered = science[
        science["time"].between(start_time, end_time)
    ].copy()
else:
    first_time = science["time"].min().to_pydatetime()
    last_time = science["time"].max().to_pydatetime()

    if first_time < last_time:
        start_time, end_time = st.slider(
            "SP3 file time range",
            min_value=first_time,
            max_value=last_time,
            value=(first_time, last_time),
            format="YYYY-MM-DD HH:mm:ss",
        )
        filtered = science[
            science["time"].between(start_time, end_time)
        ].copy()
    else:
        filtered = science.copy()


if filtered.empty:
    st.warning("There are no data rows in the selected time range.")
    st.stop()

st.caption(f"Combined DataFrame: {len(filtered):,} rows and {len(filtered.columns)} columns.")

# Limit the points used in the table, charts, and CSV. Even spacing keeps the
# whole selected date range represented when fewer points are requested.
number_of_points = st.number_input(
    "Number of points to show, graph, and download",
    min_value=1,
    max_value=len(filtered),
    value=min(1000, len(filtered)),
    step=min(100, len(filtered)),
)
point_count = int(number_of_points)
if point_count < len(filtered):
    positions = np.linspace(0, len(filtered) - 1, num=point_count, dtype=int)
    display_data = filtered.iloc[positions].copy()
else:
    display_data = filtered.copy()

numeric_columns = [
    column for column in display_data.columns
    if column != "time" and pd.api.types.is_numeric_dtype(display_data[column])
]
default_columns = (
    [name for name in ("alt", "density") if name in numeric_columns]
    if data_source == "TND density and position"
    else [
        name for name in (
            "altitude_km",
            "vx_m_s",
            "vy_m_s",
            "vz_m_s",
            "speed_m_s",
        )
        if name in numeric_columns
    ]
)

graphs_column, details_column = st.columns([2, 1], gap="large")

with graphs_column:
    st.subheader("Graphs")
    selected_columns = st.multiselect(
        "Variables to graph",
        numeric_columns,
        default=default_columns,
    )
    if selected_columns:
        for column in selected_columns:
            st.markdown(f"**{column}**")
            chart_data = display_data.set_index("time")[[column]]
            st.line_chart(chart_data, width="stretch", height=250)
    else:
        st.info("Choose one or more variables to display their graphs here.")

with details_column:
    st.subheader("Data details")
    st.metric("Rows in selected date range", f"{len(filtered):,}")
    st.metric("Points shown / exported", f"{len(display_data):,}")
    st.caption(f"From {filtered['time'].min()} to {filtered['time'].max()}")

    if {"vx_m_s", "vy_m_s", "vz_m_s"}.issubset(display_data.columns):
        st.caption("SP3 velocity components are in m/s; speed is calculated from those components.")
        st.caption("Position and altitude are in km. Derived speed is also available in km/s.")
    elif data_source == "TND density and position":
        st.caption("TND values retain the units recorded in the source NetCDF file.")

    st.markdown("**DataFrame preview**")
    st.dataframe(display_data.head(15), width="stretch", hide_index=True, height=330)
    st.download_button(
        "Download selected data as CSV",
        data=display_data.to_csv(index=False).encode("utf-8"),
        file_name=csv_name,
        mime="text/csv",
        width="stretch",
    )


# Show the dataset README, if present.
readme_path = root / "README.txt"

if readme_path.is_file():
    with st.expander("CHAMP data README"):
        st.text(readme_path.read_text(encoding="utf-8", errors="replace"))
