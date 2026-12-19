from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from champ_data_processing import (
    available_date_range,
    extract_champ_data,
    fields_for_product,
    files_for_date_range,
    friendly_column_name,
    make_readable_csv,
    sample_by_interval,
)


DEFAULT_DATA_ROOT = Path(__file__).parent / "champ_data"
OUTPUT_PATH = Path(__file__).parent / "processed_champ_data.csv"

st.set_page_config(page_title="CHAMP data extraction", layout="wide")
st.title("CHAMP data extraction")
st.caption("Choose a date range, then extract selected fields into a readable CSV at the chosen sampling rate.")

with st.sidebar:
    st.header("Extraction settings")
    root_text = st.text_input("CHAMP data folder", str(DEFAULT_DATA_ROOT))
    product_label = st.selectbox(
        "Data to extract",
        ["Combined TND + SP3", "TND density / position only", "SP3 position / velocity only"],
    )

product = {
    "Combined TND + SP3": "combined",
    "TND density / position only": "tnd",
    "SP3 position / velocity only": "sp3",
}[product_label]
root = Path(root_text).expanduser()

if not root.is_dir():
    st.error(f"CHAMP data folder not found: {root}")
    st.stop()

space_weather_dir = root / "space_weather" / "OMNI2_hourly"
if not any(space_weather_dir.glob("omni2_*.dat")):
    st.warning(
        "NASA OMNI2 driver files were not found under champ_data/space_weather/OMNI2_hourly. "
        "The extraction will still work, but solar flux and merging electric field will be missing."
    )

try:
    min_date, max_date = available_date_range(root, product)
except Exception as error:
    st.error(f"Could not find the selected CHAMP product: {error}")
    st.stop()

with st.sidebar:
    default_start = max(min_date, max_date - timedelta(days=1))
    start_time, end_time = st.slider(
        "Date and time range",
        min_value=min_date,
        max_value=max_date,
        value=(default_start, max_date),
        format="YYYY-MM-DD HH:mm:ss",
        key=f"extract_dates_{product}",
    )

candidates = files_for_date_range(root, start_time, end_time)
tnd_candidates = candidates["tnd"]
sp3_candidates = candidates["sp3"]

with st.sidebar:
    all_fields = fields_for_product(product)
    if product == "tnd":
        default_fields = ["time", "alt", "density", "lat", "lon", "mlt"]
    elif product == "sp3":
        default_fields = ["time", "altitude_km", "x_km", "y_km", "z_km", "vx_m_s", "vy_m_s", "vz_m_s"]
    else:
        default_fields = ["time", "alt", "density", "lat", "lon", "mlt", "x_km", "y_km", "z_km", "vx_m_s", "vy_m_s", "vz_m_s"]
    default_fields += ["daily_solar_flux", "average_solar_flux", "merging_electric_field"]
    selected_fields = st.multiselect(
        "Fields to keep in the CSV",
        all_fields,
        default=[field for field in default_fields if field in all_fields],
        format_func=friendly_column_name,
        help="Time is always kept. Solar flux and merging electric field come from the NASA OMNI2 files in champ_data/space_weather/OMNI2_hourly; magnetic local time comes from TND.",
    )
    sampling_mode = st.selectbox("Sampling rate", ["Original resolution", "Limit points per interval"])
    if sampling_mode == "Limit points per interval":
        interval_size = st.number_input("Interval size", min_value=1, value=1, step=1)
        interval_unit = st.selectbox("Interval unit", ["Seconds", "Minutes", "Hours", "Days", "Months", "Years"])
        points_per_interval = st.number_input("Points to keep per interval", min_value=1, value=10, step=1)
    else:
        interval_size, interval_unit, points_per_interval = 1, "Seconds", 1
    extract_clicked = st.button("Extract selected files", type="primary", width="stretch")


@st.cache_data(max_entries=2, show_spinner="Reading and merging selected CHAMP files…")
def extract_cached(
    root_path: str,
    start: datetime,
    end: datetime,
    selected_product: str,
    tnd_paths: tuple[str, ...],
    sp3_paths: tuple[str, ...],
) -> pd.DataFrame:
    return extract_champ_data(
        root_path,
        start,
        end,
        selected_product,
        selected_tnd_files=list(tnd_paths),
        selected_sp3_files=list(sp3_paths),
    )


if extract_clicked:
    if product == "combined" and (not tnd_candidates or not sp3_candidates):
        st.error("Combined extraction needs TND and SP3 files overlapping the selected range.")
    elif product == "tnd" and not tnd_candidates:
        st.error("No TND monthly files overlap the selected range.")
    elif product == "sp3" and not sp3_candidates:
        st.error("No SP3 orbit files overlap the selected range.")
    else:
        try:
            extracted = extract_cached(
                str(root),
                start_time,
                end_time,
                product,
                tuple(str(path) for path in tnd_candidates),
                tuple(str(path) for path in sp3_candidates),
            )
            rows_before_sampling = len(extracted)
            fields_to_export = ["time", *[field for field in selected_fields if field != "time"]]
            fields_to_export = [field for field in fields_to_export if field in extracted.columns]
            extracted = extracted[fields_to_export].copy()
            if sampling_mode == "Limit points per interval":
                extracted = sample_by_interval(
                    extracted,
                    int(interval_size),
                    interval_unit,
                    int(points_per_interval),
                )
            st.session_state["champ_extracted_frame"] = extracted
            st.session_state["champ_extracted_source_rows"] = rows_before_sampling
            st.session_state["champ_extracted_sampling"] = (
                sampling_mode,
                int(interval_size),
                interval_unit,
                int(points_per_interval),
            )
            st.session_state["champ_extracted_product"] = product_label
            st.session_state["champ_extracted_range"] = (start_time, end_time)
            st.session_state["champ_extracted_files"] = (len(tnd_candidates), len(sp3_candidates))
        except Exception as error:
            st.error(f"Extraction failed: {error}")


extracted = st.session_state.get("champ_extracted_frame")
if extracted is None:
    st.info("Choose files in the left sidebar, then select **Extract selected files**.")
elif extracted.empty:
    st.warning("No rows were found. Adjust the date range or source file selection and extract again.")
else:
    display_frame = make_readable_csv(extracted)
    source_rows = st.session_state.get("champ_extracted_source_rows", len(extracted))
    sampling_config = st.session_state.get("champ_extracted_sampling", ("Original resolution", 1, "Seconds", 1))
    tnd_count, sp3_count = st.session_state.get("champ_extracted_files", (0, 0))
    st.success(
        f"Prepared {len(extracted):,} rows from {st.session_state['champ_extracted_product']} "
        f"({tnd_count} TND file(s), {sp3_count} SP3 file(s))."
    )
    if sampling_config[0] == "Limit points per interval":
        st.caption(
            f"Sampling kept up to {sampling_config[3]} point(s) per "
            f"{sampling_config[1]} {sampling_config[2].lower()} interval; "
            f"source range contained {source_rows:,} rows."
        )
    else:
        st.caption(f"Original resolution retained ({source_rows:,} source rows).")
    old_start, old_end = st.session_state["champ_extracted_range"]
    st.caption(f"Extracted interval: {old_start} to {old_end}")

    st.subheader("CSV preview")
    st.dataframe(display_frame.head(100), width="stretch", hide_index=True, height=360)

    download_column, save_column = st.columns(2)
    with download_column:
        st.download_button(
            "Download extracted CSV",
            data=display_frame.to_csv(index=False).encode("utf-8"),
            file_name="processed_champ_data.csv",
            mime="text/csv",
            width="stretch",
        )
    with save_column:
        if st.button("Save for viewer app", width="stretch"):
            display_frame.to_csv(OUTPUT_PATH, index=False)
            st.success(f"Saved to {OUTPUT_PATH}")

    st.info(
        "TND readings are averaged into 30-second intervals. Combined output joins those "
        "averages to the SP3 position X/Y/Z and velocity X/Y/Z record for the same interval. "
        "TND-only and SP3-only output also use a 30-second cadence. Solar drivers are "
        "joined from the local NASA OMNI2 archive; magnetic local time is taken from TND."
    )
