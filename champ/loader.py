from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from champ.config import EARTH_RADIUS_KM


def load_tnd_dataframe(file_path: str | Path) -> pd.DataFrame:
    """Load one 10-second TND-IGG NetCDF month into a pandas DataFrame."""
    try:
        from netCDF4 import Dataset, num2date
    except ImportError as exc:
        raise ImportError(
            "Install the app dependencies with: python -m pip install -r requirements.txt"
        ) from exc

    with Dataset(file_path, "r") as dataset:
        if "time" not in dataset.variables:
            raise ValueError("This NetCDF file has no 'time' variable.")
        time_var = dataset.variables["time"]
        dates = num2date(
            time_var[:],
            units=time_var.units,
            calendar=getattr(time_var, "calendar", "standard"),
            only_use_cftime_datetimes=False,
        )
        values: dict[str, object] = {"time": pd.to_datetime(dates)}
        for name, variable in dataset.variables.items():
            if name == "time" or variable.ndim != 1 or variable.shape[0] != len(dates):
                continue
            column = variable[:]
            if hasattr(column, "filled"):
                column = column.filled(float("nan"))
            values[name] = column
        frame = pd.DataFrame(values)
        frame.attrs["source"] = str(file_path)
        return frame


def load_sp3_dataframe(
    file_path: str | Path,
    sample_every_seconds: int | None = None,
) -> pd.DataFrame:
    """Read L06 SP3 position and velocity records into a DataFrame."""
    import gzip
    import math
    from datetime import datetime, timedelta, timezone

    path = Path(file_path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    records: dict[datetime, dict] = {}
    epoch = None
    step = int(sample_every_seconds) if sample_every_seconds and sample_every_seconds > 30 else None
    fast_subhour_step = step is not None and (3600 % step) == 0
    with opener(path, "rt", encoding="ascii", errors="replace") as stream:
        for line in stream:
            if line.startswith("*"):
                fields = line.split()
                try:
                    if fast_subhour_step:
                        minute_sec = int(float(fields[5])) * 60 + int(round(float(fields[6])))
                        if (minute_sec % step) != 0:
                            epoch = None
                            continue
                    candidate = datetime(
                        int(fields[1]),
                        int(fields[2]),
                        int(fields[3]),
                        int(fields[4]),
                        int(float(fields[5])),
                        tzinfo=timezone.utc,
                    )
                    candidate += timedelta(seconds=float(fields[6]))
                    if (
                        step is not None
                        and not fast_subhour_step
                        and (int(round(candidate.timestamp())) % step) != 0
                    ):
                        epoch = None
                    else:
                        epoch = candidate
                except (ValueError, IndexError):
                    epoch = None
                continue
            if epoch is None:
                continue
            if line.startswith("PL06"):
                fields = line.split()
                try:
                    x, y, z = (float(v) for v in fields[1:4])  # SP3 positions are kilometres.
                    if all(math.isfinite(v) and abs(v) < 999999 for v in (x, y, z)):
                        records.setdefault(epoch, {"time": epoch}).update(
                            {"x_km": x, "y_km": y, "z_km": z}
                        )
                except (ValueError, IndexError):
                    continue
            elif line.startswith("VL06"):
                fields = line.split()
                try:
                    # SP3 velocity components are in decimetres/second; convert to m/s.
                    vx, vy, vz = (float(v) * 0.1 for v in fields[1:4])
                    if all(math.isfinite(v) and abs(v) < 999999 for v in (vx, vy, vz)):
                        records.setdefault(epoch, {"time": epoch}).update(
                            {"vx_m_s": vx, "vy_m_s": vy, "vz_m_s": vz}
                        )
                except (ValueError, IndexError):
                    continue
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records.values()).sort_values("time").reset_index(drop=True)
    if not frame.empty:
        frame["altitude_km"] = (
            frame["x_km"] ** 2 + frame["y_km"] ** 2 + frame["z_km"] ** 2
        ) ** 0.5 - EARTH_RADIUS_KM
        if {"vx_m_s", "vy_m_s", "vz_m_s"}.issubset(frame.columns):
            frame["speed_m_s"] = (
                frame["vx_m_s"] ** 2 + frame["vy_m_s"] ** 2 + frame["vz_m_s"] ** 2
            ) ** 0.5
            frame["speed_km_s"] = frame["speed_m_s"] / 1000.0
        else:
            frame["speed_km_s"] = (
                frame["x_km"].diff() ** 2 + frame["y_km"].diff() ** 2 + frame["z_km"].diff() ** 2
            ) ** 0.5 / frame["time"].diff().dt.total_seconds()
            frame["speed_m_s"] = frame["speed_km_s"] * 1000.0
        frame["velocity_m_s"] = frame["speed_m_s"]
        frame.attrs["source"] = str(path)
    return frame


def load_sp3_files_dataframe(
    file_paths: Iterable[str | Path],
    sample_every_seconds: int | None = None,
) -> pd.DataFrame:
    """Combine multiple SP3 files into one time-ordered orbit/velocity DataFrame."""
    frames = [
        load_sp3_dataframe(path, sample_every_seconds=sample_every_seconds) for path in file_paths
    ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(
            columns=[
                "time",
                "x_km",
                "y_km",
                "z_km",
                "altitude_km",
                "vx_m_s",
                "vy_m_s",
                "vz_m_s",
                "speed_m_s",
                "speed_km_s",
                "velocity_m_s",
            ]
        )
    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.sort_values("time")
        .drop_duplicates(subset="time", keep="first")
        .reset_index(drop=True)
    )
    return combined


PRODUCTS = [
    {
        "product": "TND-IGG density and position",
        "folder": "TND_IGG_NetCDF",
        "use": "Core",
        "sampling": "10 seconds",
        "description": "Neutral density, altitude, geodetic position, time, and quality flags.",
    },
    {
        "product": "GFZ L06 RSO orbit",
        "folder": "Orbit_SP3_L06",
        "use": "Core",
        "sampling": "30 seconds",
        "description": "SP3 orbit position (P) and velocity (V) records.",
    },
    {
        "product": "CH-AI-1-MR GPS-SST",
        "folder": "CHAMP_GFZ_FULL/AI/Level1/MR",
        "use": "Optional for orbit display",
        "sampling": "1 Hz",
        "description": "GPS code/carrier-phase occultation observations; not the orbit velocity series.",
    },
    {
        "product": "Sutton 3-degree density",
        "folder": "Sutton_CHAMP_edge_years",
        "use": "Optional, lower resolution",
        "sampling": "Latitude-binned",
        "description": "Supplemental daily density estimates in ASCII files.",
    },
]

_COLUMNS = [
    "product",
    "use",
    "sampling",
    "file",
    "format",
    "size_mb",
    "status",
    "path",
]


def _files(folder: Path) -> Iterable[Path]:
    if not folder.is_dir():
        return ()
    try:
        return (p for p in folder.rglob("*") if p.is_file())
    except OSError:
        return ()


def _status(path: Path, product: str) -> str:
    name = path.name.lower()
    if name.endswith(".part"):
        return "Incomplete transfer — do not process"
    if name == "ch-ai-1-mr+2005_008_00_m.9.zip":
        return "Malformed ZIP — GFZ source did not validate"
    if product == "GFZ L06 RSO orbit" and name.endswith(".sp3.gz"):
        return "Compressed source copy"
    if product == "CH-AI-1-MR GPS-SST" and name.endswith(".zip"):
        return "Original ZIP archive"
    if product == "Sutton 3-degree density" and name.endswith((".tar.gz", ".gz")):
        return "Compressed source copy"
    return "Available"


def _record(path: Path, root: Path, product: str, use: str, sampling: str) -> dict:
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    try:
        rel = str(path.relative_to(root))
    except ValueError:
        rel = str(path)
    return {
        "product": product,
        "use": use,
        "sampling": sampling,
        "file": path.name,
        "format": path.suffix.lstrip(".").lower() or "no extension",
        "size_mb": round(size / (1024 * 1024), 3),
        "status": _status(path, product),
        "path": rel,
    }


def build_inventory(data_root: str | Path, include_extra_archive: bool = False) -> pd.DataFrame:
    """Index the locally downloaded CHAMP files without loading their full contents."""
    root = Path(data_root).expanduser()
    rows: list[dict] = []
    seen: set[Path] = set()

    for spec in PRODUCTS:
        folder = root / spec["folder"]
        for path in _files(folder):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            rows.append(_record(path, root, spec["product"], spec["use"], spec["sampling"]))

    if include_extra_archive:
        archive = root / "CHAMP_GFZ_FULL"
        for path in _files(archive):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if path.name.endswith(".part"):
                status = "Incomplete transfer — do not process"
            else:
                status = "Extra product from interrupted full-archive mirror"
            row = _record(
                path,
                root,
                "Other GFZ archive product",
                "Not required for orbit/density display",
                "Varies",
            )
            row["status"] = status
            rows.append(row)

    # Include root-level documentation and transfer logs in the inventory.
    for path in root.iterdir() if root.is_dir() else ():
        if not path.is_file() or path.resolve() in seen:
            continue
        if path.suffix.lower() in {".txt", ".csv", ".md"}:
            rows.append(_record(path, root, "Documentation / transfer log", "Reference", "N/A"))
        elif path.name in {"_sample.sp3.gz", "_write_test.txt"}:
            row = _record(path, root, "Scratch file", "Not needed", "N/A")
            row["status"] = "Scratch file — safe to ignore"
            rows.append(row)

    return pd.DataFrame(rows, columns=_COLUMNS)


def summarize_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    if inventory.empty:
        return pd.DataFrame(columns=["product", "files", "size_gb", "status"])
    summary = (
        inventory.groupby("product", dropna=False)
        .agg(files=("file", "count"), size_mb=("size_mb", "sum"))
        .reset_index()
    )
    summary["size_gb"] = (summary.pop("size_mb") / 1024).round(2)

    def status_for(product: str) -> str:
        rows = inventory[inventory["product"] == product]
        if rows.empty:
            return "Not found"
        if rows["status"].str.startswith("Incomplete").any():
            return "Contains incomplete files"
        if rows["status"].str.startswith("Malformed").any():
            return "Contains one malformed archive"
        return "Indexed"

    summary["status"] = summary["product"].map(status_for)
    return summary[["product", "files", "size_gb", "status"]]
