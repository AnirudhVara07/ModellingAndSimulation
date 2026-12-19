"""CSV labels shared by the models, archive readers and visualisations."""

import pandas as pd

FIELD_LABELS = {
    "date": "Date",
    "time": "Date and time",
    "timestamp": "Date and time",
    "time_min": "Elapsed time (minutes)",
    "alt": "Altitude (m)",
    "altitude": "Altitude (m)",
    "altitude_km": "Altitude (km)",
    "simulated_altitude": "Simulated altitude (m)",
    "simulated_altitude_km": "Simulated altitude (km)",
    "champ_simulated_altitude": "CHAMP-density simulated altitude (m)",
    "altitude_error": "Altitude error (m)",
    "density": "Neutral density (kg/m³)",
    "density_kg_m3": "Neutral density (kg/m³)",
    "observed_density": "Observed density (kg/m³)",
    "predicted_density": "Predicted density (kg/m³)",
    "error": "Density error (kg/m³)",
    "density_error": "Density error (kg/m³)",
    "percentage_error": "Percentage error (%)",
    "x_km": "Position X (km)",
    "y_km": "Position Y (km)",
    "z_km": "Position Z (km)",
    "x": "Position X (km)",
    "y": "Position Y (km)",
    "z": "Position Z (km)",
    "vx_m_s": "Velocity X (m/s)",
    "vy_m_s": "Velocity Y (m/s)",
    "vz_m_s": "Velocity Z (m/s)",
    "velocity_m_s": "Velocity magnitude (m/s)",
    "speed_m_s": "Speed (m/s)",
    "speed_km_s": "Speed (km/s)",
    "lat": "Latitude (°)",
    "latitude": "Latitude (°)",
    "lon": "Longitude (°)",
    "long": "Longitude (°)",
    "longitude": "Longitude (°)",
    "solar_flux_f107": "Solar flux F10.7",
    "daily_solar_flux": "Daily solar flux F10.7",
    "average_solar_flux": "Average solar flux F10.7",
    "average_solar_flux_f107": "Average solar flux F10.7",
    "f107": "Solar flux F10.7",
    "f107a": "Average solar flux F10.7",
    "merging_electric_field": "Merging electric field (mV/m)",
    "geomag_ap": "Geomagnetic Ap index",
    "drag_accel_m_s2": "Drag acceleration (m/s²)",
    "observed_drag_accel_m_s2": "Drag acceleration (m/s²)",
    "predicted_drag_accel_m_s2": "Predicted drag acceleration (m/s²)",
    "arglat": "Argument of latitude (°)",
    "mlat": "Magnetic latitude (°)",
    "mlt": "Magnetic local time (hours)",
    "magnetic_local_time": "Magnetic local time (hours)",
    "lst": "Local solar time (hours)",
    "shadow": "Shadow",
}

_CANONICAL_LABELS = {label.casefold(): label for label in FIELD_LABELS.values()}


def friendly_column_name(name: str) -> str:
    """Map raw or already-formatted column names to canonical CSV headings."""
    key = str(name).strip().casefold()
    if key in FIELD_LABELS:
        return FIELD_LABELS[key]
    if key in _CANONICAL_LABELS:
        return _CANONICAL_LABELS[key]
    return str(name).replace("_", " ").strip().title()


def make_readable_csv(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with friendly CSV headings and a separate calendar-date field."""
    output = data.copy()
    has_date = any(str(column).casefold() == "date" for column in output.columns)
    time_column = next(
        (
            column
            for column in output.columns
            if str(column).casefold() in {"time", "date and time", "timestamp"}
        ),
        None,
    )
    if time_column is not None and not has_date:
        times = pd.to_datetime(output[time_column], errors="coerce")
        output.insert(0, "date", times.dt.strftime("%Y-%m-%d"))
    rename = {name: friendly_column_name(name) for name in output.columns}
    output.rename(columns=rename, inplace=True)
    return output


TIME_COL = FIELD_LABELS["time"]
ALTITUDE_COL = FIELD_LABELS["alt"]
LATITUDE_COL = FIELD_LABELS["lat"]
LONGITUDE_COL = FIELD_LABELS["lon"]
MLT_COL = FIELD_LABELS["mlt"]
DAILY_SOLAR_FLUX_COL = FIELD_LABELS["daily_solar_flux"]
AVERAGE_SOLAR_FLUX_COL = FIELD_LABELS["average_solar_flux"]
MERGING_ELECTRIC_FIELD_COL = FIELD_LABELS["merging_electric_field"]
OBSERVED_DENSITY_COL = FIELD_LABELS["density"]
PREDICTED_DENSITY_COL = FIELD_LABELS["predicted_density"]
ERROR_COL = FIELD_LABELS["density_error"]
PERCENTAGE_ERROR_COL = FIELD_LABELS["percentage_error"]
OBSERVED_DRAG_COL = FIELD_LABELS["drag_accel_m_s2"]
PREDICTED_DRAG_COL = FIELD_LABELS["predicted_drag_accel_m_s2"]

SIMULATED_ALTITUDE_COL = FIELD_LABELS["simulated_altitude"]
CHAMP_SIMULATED_ALTITUDE_COL = FIELD_LABELS["champ_simulated_altitude"]
ALTITUDE_ERROR_COL = FIELD_LABELS["altitude_error"]


def normalize_columns(frame, *, density_alias=False):
    """Copy a frame with canonical headings and optionally accept observed-density aliases."""
    renamed = frame.rename(columns=friendly_column_name)
    alias = FIELD_LABELS["observed_density"]
    if density_alias and OBSERVED_DENSITY_COL not in renamed and alias in renamed:
        renamed.rename(columns={alias: OBSERVED_DENSITY_COL}, inplace=True)
    return renamed
