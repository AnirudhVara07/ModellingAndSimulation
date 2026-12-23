"""Streamlit app to extract selected CHAMP + OMNI2 fields into a CSV."""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from champ.columns import friendly_column_name, make_readable_csv
from champ.config import DEFAULT_COMBINED_FIELDS, DEFAULT_DATA_ROOT, DEFAULT_PROCESSED_CSV
from champ.processing import (
    available_date_range,
    extract_champ_data,
    fields_for_product,
    files_for_date_range,
    sample_by_interval,
)

st.set_page_config(page_title="CHAMP data extraction", layout="wide")
st.title("CHAMP data extraction")
st.caption("Choose a date range and extract selected fields into a readable CSV.")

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

if not any((root / "space_weather" / "OMNI2_hourly").glob("omni2_*.dat")):
    st.warning("NASA OMNI2 driver files were not found; solar flux and Em will be missing.")

try:
    min_date, max_date = available_date_range(root, product)
except Exception as error:
    st.error(f"Could not find the selected CHAMP product: {error}")
    st.stop()

with st.sidebar:
    start_time, end_time = st.slider(
        "Date and time range",
        min_value=min_date,
        max_value=max_date,
        value=(max(min_date, max_date - timedelta(days=1)), max_date),
        format="YYYY-MM-DD HH:mm:ss",
        key=f"extract_dates_{product}",
    )
    all_fields = fields_for_product(product)
    default_fields = ["time", "altitude_km", *DEFAULT_COMBINED_FIELDS[6:]] if product == "sp3" else DEFAULT_COMBINED_FIELDS
    selected_fields = st.multiselect(
        "Fields to keep in the CSV",
        all_fields,
        default=[f for f in default_fields if f in all_fields],
        format_func=friendly_column_name,
    )
    sampling_mode = st.selectbox("Sampling rate", ["Original resolution", "Limit points per interval"])
    if sampling_mode == "Limit points per interval":
        interval_size = st.number_input("Interval size", min_value=1, value=1, step=1)
        interval_unit = st.selectbox("Interval unit", ["Seconds", "Minutes", "Hours", "Days", "Months", "Years"])
        points_per_interval = st.number_input("Points to keep per interval", min_value=1, value=10, step=1)
    else:
        interval_size, interval_unit, points_per_interval = 1, "Seconds", 1
    extract_clicked = st.button("Extract selected files", type="primary", width="stretch")

candidates = files_for_date_range(root, start_time, end_time)


@st.cache_data(max_entries=2, show_spinner="Reading and merging selected CHAMP files…")
def extract_cached(root_path: str, start: datetime, end: datetime, prod: str, tnd: tuple[str, ...], sp3: tuple[str, ...]) -> pd.DataFrame:
    return extract_champ_data(root_path, start, end, prod, selected_tnd_files=list(tnd), selected_sp3_files=list(sp3))


if extract_clicked:
    tnd_c, sp3_c = candidates["tnd"], candidates["sp3"]
    if product == "combined" and (not tnd_c or not sp3_c):
        st.error("Combined extraction needs TND and SP3 files overlapping the selected range.")
    elif product == "tnd" and not tnd_c:
        st.error("No TND monthly files overlap the selected range.")
    elif product == "sp3" and not sp3_c:
        st.error("No SP3 orbit files overlap the selected range.")
    else:
        try:
            extracted = extract_cached(str(root), start_time, end_time, product, tuple(map(str, tnd_c)), tuple(map(str, sp3_c)))
            raw_rows = len(extracted)
            keep = [f for f in ("time", *[c for c in selected_fields if c != "time"]) if f in extracted.columns]
            extracted = extracted[keep].copy()
            if sampling_mode == "Limit points per interval":
                extracted = sample_by_interval(extracted, int(interval_size), interval_unit, int(points_per_interval))
            st.session_state.update(
                champ_extracted_frame=extracted,
                champ_extracted_source_rows=raw_rows,
                champ_extracted_sampling=(
                    sampling_mode,
                    int(interval_size),
                    interval_unit,
                    int(points_per_interval),
                ),
                champ_extracted_product=product_label,
                champ_extracted_range=(start_time, end_time),
                champ_extracted_files=(len(tnd_c), len(sp3_c)),
            )
        except Exception as error:
            st.error(f"Extraction failed: {error}")

extracted = st.session_state.get("champ_extracted_frame")
if extracted is None:
    st.info("Choose settings in the sidebar, then select **Extract selected files**.")
elif extracted.empty:
    st.warning("No rows were found for the selected range.")
else:
    display = make_readable_csv(extracted)
    source_rows = st.session_state.get("champ_extracted_source_rows", len(extracted))
    sampling_cfg = st.session_state.get(
        "champ_extracted_sampling", ("Original resolution", 1, "Seconds", 1)
    )
    tnd_n, sp3_n = st.session_state.get("champ_extracted_files", (0, 0))
    st.success(f"Prepared {len(extracted):,} rows ({tnd_n} TND, {sp3_n} SP3 files).")
    if sampling_cfg[0] == "Limit points per interval":
        st.caption(
            f"Sampling kept up to {sampling_cfg[3]} point(s) per "
            f"{sampling_cfg[1]} {sampling_cfg[2].lower()} interval; "
            f"source range contained {source_rows:,} rows."
        )
    else:
        st.caption(f"Original resolution retained ({source_rows:,} source rows).")
    old_start, old_end = st.session_state["champ_extracted_range"]
    st.caption(f"Extracted interval: {old_start} to {old_end}")

    st.dataframe(display.head(100), width="stretch", hide_index=True, height=360)
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download extracted CSV",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="processed_champ_data.csv",
        mime="text/csv",
        width="stretch",
    )
    if c2.button("Save for viewer app", width="stretch"):
        DEFAULT_PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        display.to_csv(DEFAULT_PROCESSED_CSV, index=False)
        st.success(f"Saved to {DEFAULT_PROCESSED_CSV}")

    st.info(
        "TND readings are averaged into 30-second intervals. Combined output joins those "
        "averages to the SP3 position X/Y/Z and velocity X/Y/Z record for the same interval. "
        "TND-only and SP3-only output also use a 30-second cadence. Solar drivers are "
        "joined from the local NASA OMNI2 archive; magnetic local time is taken from TND."
    )
