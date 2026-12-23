"""Streamlit app to catalogue local CHAMP archive files and preview single files."""

from pathlib import Path

import pandas as pd
import streamlit as st

from champ.columns import FIELD_LABELS, make_readable_csv
from champ.config import DEFAULT_DATA_ROOT
from champ.loader import build_inventory, load_sp3_dataframe, load_tnd_dataframe, summarize_inventory

st.set_page_config(page_title="CHAMP data files", layout="wide")
st.title("CHAMP data file catalogue")
st.caption("Inventory of local CHAMP datasets without loading full science archives into memory.")

with st.sidebar:
    st.header("Data location")
    data_root_text = st.text_input("CHAMP data folder", str(DEFAULT_DATA_ROOT))
    include_extra = st.checkbox("Include files from the interrupted full GFZ mirror", value=False)
    refresh = st.button("Refresh file inventory")

st.session_state["champ_inventory_refresh"] = st.session_state.get("champ_inventory_refresh", 0) + int(refresh)


@st.cache_data(ttl=60, show_spinner="Scanning CHAMP data folders…")
def load_inventory(folder: str, include_extras: bool, refresh_key: int) -> pd.DataFrame:
    return build_inventory(folder, include_extras)


root = Path(data_root_text).expanduser()
if not root.is_dir():
    st.error(f"Data folder not found: {root}")
    st.stop()

inventory = load_inventory(str(root), include_extra, st.session_state["champ_inventory_refresh"])
if inventory.empty:
    st.warning("No CHAMP files were found under this folder.")
    st.stop()

summary = summarize_inventory(inventory)
mr_rows = inventory[inventory["product"] == "CH-AI-1-MR GPS-SST"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Core density files", int((inventory["product"] == "TND-IGG density and position").sum()))
m2.metric("Extracted SP3 orbit files", int(((inventory["product"] == "GFZ L06 RSO orbit") & (inventory["format"] == "sp3")).sum()))
m3.metric("1 Hz MR source files", int((mr_rows["format"] == "zip").sum()))
m4.metric("Incomplete / malformed", int(inventory["status"].str.startswith(("Incomplete", "Malformed")).sum()))

st.subheader("Dataset summary")
st.dataframe(summary, width="stretch", hide_index=True)

with st.expander("Coverage and quality notes", expanded=True):
    st.markdown(
        """
        - **TND-IGG:** 10-second neutral density, altitude, and position; the local set has 100 months and is missing **August 2009**.
        - **L06 RSO:** SP3 position and velocity at 30-second spacing; available through **5 September 2010**.
        - **MR:** 1 Hz GPS occultation observations, not the satellite orbit-velocity series. One listed MR ZIP is malformed.
        - **Partial files:** Anything marked `.part` is from the interrupted full-archive mirror and should not be processed.
        """
    )

selected_product = st.selectbox("Product", ["All indexed products", *summary["product"].tolist()])
search = st.text_input("Search file name or path")
view = inventory if selected_product == "All indexed products" else inventory[inventory["product"] == selected_product]
if search.strip():
    q = search.strip().casefold()
    view = view[view["file"].str.casefold().str.contains(q, na=False) | view["path"].str.casefold().str.contains(q, na=False)]
st.caption(f"{len(view):,} matching files")
st.dataframe(view.head(1000), width="stretch", hide_index=True, height=450)
st.download_button("Download this file list as CSV", data=view.to_csv(index=False).encode("utf-8"), file_name="champ_file_inventory.csv", mime="text/csv", width="stretch")

st.divider()
st.header("CHAMP science data explorer")
tnd_files = sorted((root / "TND_IGG_NetCDF").glob("*.nc")) if (root / "TND_IGG_NetCDF").is_dir() else []
sp3_files = sorted((root / "Orbit_SP3_L06").glob("*.sp3")) if (root / "Orbit_SP3_L06").is_dir() else []
sources = (["TND-IGG (10-second density and position)"] if tnd_files else []) + (["L06 SP3 (30-second orbit position)"] if sp3_files else [])
if not sources:
    st.info("No readable TND NetCDF or extracted SP3 files found.")
else:
    source_type = st.radio("Science data source", sources, horizontal=True)
    selected_file = st.selectbox("Source file", tnd_files if source_type.startswith("TND") else sp3_files, format_func=lambda p: p.name)
    try:
        science = load_tnd_dataframe(str(selected_file)) if source_type.startswith("TND") else load_sp3_dataframe(str(selected_file))
    except Exception as exc:
        st.error(f"Could not read this file: {exc}")
        science = pd.DataFrame()
    if not science.empty:
        science = make_readable_csv(science)
        time_col = FIELD_LABELS["time"]
        st.success(f"{len(science):,} rows × {len(science.columns)} columns")
        preview_rows = st.slider(
            "Rows to show in the table",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100,
        )
        st.dataframe(science.head(preview_rows), width="stretch", hide_index=True, height=350)
        st.download_button(
            "Download selected file as CSV",
            data=science.to_csv(index=False).encode("utf-8"),
            file_name=selected_file.stem + ".csv",
            mime="text/csv",
            width="stretch",
        )
        numeric_cols = [
            col
            for col in science.columns
            if col not in {FIELD_LABELS["date"], time_col}
            and pd.api.types.is_numeric_dtype(science[col])
        ]
        default_cols = [
            col
            for col in (
                FIELD_LABELS["alt"],
                FIELD_LABELS["density"],
                FIELD_LABELS["altitude_km"],
                FIELD_LABELS["speed_km_s"],
            )
            if col in numeric_cols
        ][:2]
        chosen = st.multiselect("Variables to graph", numeric_cols, default=default_cols)
        graph_limit = st.slider(
            "Maximum graph points",
            min_value=500,
            max_value=10000,
            value=3000,
            step=500,
        )
        if chosen:
            stride = max(1, (len(science) + graph_limit - 1) // graph_limit)
            plotted = science.iloc[::stride].set_index(time_col)[chosen]
            for col in chosen:
                st.subheader(col)
                st.line_chart(plotted[[col]], width="stretch", height=230)
            if stride > 1:
                st.caption(
                    f"Graphs show every {stride}th row ({len(plotted):,} plotted points); "
                    "CSV contains all rows."
                )

readme = root / "README.txt"
if readme.is_file():
    with st.expander("README and source notes"):
        st.text(readme.read_text(encoding="utf-8", errors="replace"))
