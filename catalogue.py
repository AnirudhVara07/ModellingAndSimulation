from pathlib import Path

import pandas as pd
import streamlit as st

from champ.columns import (
    FIELD_LABELS,
    make_readable_csv,
)
from champ.config import (
    DEFAULT_DATA_ROOT,
)
from champ.loader import (
    build_inventory,
    load_sp3_dataframe,
    load_tnd_dataframe,
    summarize_inventory,
)

st.set_page_config(page_title="CHAMP data files", layout="wide")
st.title("CHAMP data file catalogue")
st.caption(
    "Inventory of local CHAMP datasets. This page indexes files without loading the large science datasets into memory."
)

with st.sidebar:
    st.header("Data location")
    data_root_text = st.text_input("CHAMP data folder", str(DEFAULT_DATA_ROOT))
    include_extra = st.checkbox("Include files from the interrupted full GFZ mirror", value=False)
    refresh = st.button("Refresh file inventory")

if "champ_inventory_refresh" not in st.session_state:
    st.session_state.champ_inventory_refresh = 0
if refresh:
    st.session_state.champ_inventory_refresh += 1


@st.cache_data(ttl=60, show_spinner="Scanning CHAMP data folders…")
def load_inventory(folder: str, include_extras: bool, refresh_key: int) -> pd.DataFrame:
    return build_inventory(folder, include_extras)


root = Path(data_root_text).expanduser()
if not root.is_dir():
    st.error(f"Data folder not found: {root}")
    st.info(
        "Set the folder to the location containing TND_IGG_NetCDF, Orbit_SP3_L06, and the other CHAMP folders."
    )
    st.stop()

inventory = load_inventory(str(root), include_extra, st.session_state.champ_inventory_refresh)
if inventory.empty:
    st.warning("No CHAMP files were found under this folder.")
    st.stop()

summary = summarize_inventory(inventory)
core_files = inventory[
    inventory["product"].isin(["TND-IGG density and position", "GFZ L06 RSO orbit"])
]
core_size = core_files["size_mb"].sum() / 1024
mr_rows = inventory[inventory["product"] == "CH-AI-1-MR GPS-SST"]
part_count = int(inventory["status"].str.startswith("Incomplete").sum())
malformed_count = int(inventory["status"].str.startswith("Malformed").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Core density files", int((inventory["product"] == "TND-IGG density and position").sum()))
m2.metric(
    "Extracted SP3 orbit files",
    int(((inventory["product"] == "GFZ L06 RSO orbit") & (inventory["format"] == "sp3")).sum()),
)
m3.metric("1 Hz MR source files", int((mr_rows["format"] == "zip").sum()))
m4.metric("Incomplete / malformed", part_count + malformed_count)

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

st.subheader("Files")
products = ["All indexed products", *summary["product"].tolist()]
selected_product = st.selectbox("Product", products)
search = st.text_input("Search file name or path")
view = (
    inventory
    if selected_product == "All indexed products"
    else inventory[inventory["product"] == selected_product]
)
if search.strip():
    q = search.strip().casefold()
    view = view[
        view["file"].str.casefold().str.contains(q, na=False)
        | view["path"].str.casefold().str.contains(q, na=False)
    ]
st.caption(f"{len(view):,} matching files")
preview_limit = 1000
st.dataframe(view.head(preview_limit), width="stretch", hide_index=True, height=500)
if len(view) > preview_limit:
    st.caption(
        f"Showing the first {preview_limit:,} rows here. Download the full filtered table below."
    )
st.download_button(
    "Download this file list as CSV",
    data=view.to_csv(index=False).encode("utf-8"),
    file_name="champ_file_inventory.csv",
    mime="text/csv",
    width="stretch",
)

st.divider()
st.header("CHAMP science data explorer")
st.caption(
    "Load one source file into pandas, inspect a manageable preview, download its CSV, and graph selected variables."
)

tnd_folder = root / "TND_IGG_NetCDF"
sp3_folder = root / "Orbit_SP3_L06"
tnd_files = sorted(tnd_folder.glob("*.nc")) if tnd_folder.is_dir() else []
sp3_files = sorted(sp3_folder.glob("*.sp3")) if sp3_folder.is_dir() else []
source_options = []
if tnd_files:
    source_options.append("TND-IGG (10-second density and position)")
if sp3_files:
    source_options.append("L06 SP3 (30-second orbit position)")

if not source_options:
    st.info("No readable TND NetCDF or extracted SP3 files were found in this data folder.")
else:
    source_type = st.radio("Science data source", source_options, horizontal=True)
    selected_file = None
    if source_type.startswith("TND"):
        selected_file = st.selectbox(
            "TND month",
            tnd_files,
            format_func=lambda path: path.name,
            help="Only one monthly file is loaded at a time.",
        )
        csv_name = selected_file.stem + ".csv"
    else:
        selected_file = st.selectbox(
            "SP3 orbit file",
            sp3_files,
            format_func=lambda path: path.name,
            help="Each file contains a short section of the 30-second orbit series.",
        )
        csv_name = selected_file.stem + ".csv"

    @st.cache_data(show_spinner="Reading source data into pandas…")
    def load_science_file(path_text: str, kind: str) -> pd.DataFrame:
        return load_tnd_dataframe(path_text) if kind == "tnd" else load_sp3_dataframe(path_text)

    try:
        science = load_science_file(
            str(selected_file), "tnd" if source_type.startswith("TND") else "sp3"
        )
    except Exception as exc:
        st.error(f"Could not read this file: {exc}")
        science = pd.DataFrame()

    if science.empty:
        st.warning("This file did not contain readable data rows.")
    else:
        science = make_readable_csv(science)
        time_column = FIELD_LABELS["time"]
        st.success(f"Pandas DataFrame: {len(science):,} rows × {len(science.columns)} columns")
        preview_rows = st.slider(
            "Rows to show in the table", min_value=100, max_value=5000, value=1000, step=100
        )
        st.dataframe(science.head(preview_rows), width="stretch", hide_index=True, height=350)
        st.download_button(
            "Download the complete selected file as CSV",
            data=science.to_csv(index=False).encode("utf-8"),
            file_name=csv_name,
            mime="text/csv",
            width="stretch",
        )

        graph_columns = [
            column
            for column in science.columns
            if column not in {FIELD_LABELS["date"], time_column}
            and pd.api.types.is_numeric_dtype(science[column])
        ]
        if graph_columns:
            selected_columns = st.multiselect(
                "Variables to graph",
                graph_columns,
                default=[
                    c
                    for c in (
                        FIELD_LABELS["alt"],
                        FIELD_LABELS["density"],
                        FIELD_LABELS["altitude_km"],
                        FIELD_LABELS["speed_km_s"],
                    )
                    if c in graph_columns
                ][:2],
            )
            graph_limit = st.slider(
                "Maximum graph points", min_value=500, max_value=10000, value=3000, step=500
            )
            if selected_columns:
                stride = max(1, (len(science) + graph_limit - 1) // graph_limit)
                plotted = science.iloc[::stride].set_index(time_column)[selected_columns]
                for column in selected_columns:
                    st.subheader(column)
                    st.line_chart(plotted[[column]], width="stretch", height=230)
                if stride > 1:
                    st.caption(
                        f"Graphs show every {stride}th row ({len(plotted):,} plotted points); CSV contains all rows."
                    )
        else:
            st.info("No numeric variables are available to graph in this file.")

readme = root / "README.txt"
if readme.is_file():
    with st.expander("README and source notes"):
        st.text(readme.read_text(encoding="utf-8", errors="replace"))
